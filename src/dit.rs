//! DiT flow-matching head + Aggregator projector (1024-wide, 8+8 pre-norm
//! blocks) reusing the M1 kernel family, plus the CFM Euler sampler.

use crate::gpu::{BufRef, Gpu};
use crate::ops::{Lin, Ops, RopeTables};
use crate::weights::Weights;
use anyhow::{bail, Result};
use std::rc::Rc;
use wgpu::Buffer;

pub const XH: usize = 1024; // transformer width
pub const ZC: usize = 64; // latent channels
pub const XHEADS: usize = 16;
pub const XFF: usize = 4096;
/// KV cache capacity per head for the DiT. One token per block is all the
/// sampler ever puts there, so this is headroom, not a requirement; it is now
/// a kernel parameter instead of a literal inside the shader.
pub const STEPS: usize = 10;

/// Persistent activation scratch for the DiT/aggregator.
///
/// Every CFM step has identical tensor shapes and the GPU executes recorded
/// dispatches in order, so one buffer set is enough for the whole sample.
/// Stable addresses also let kernels cache bind groups instead of rebuilding
/// ~150 of them per forward.
struct Scratch {
    h: [Buffer; 2],
    qkv: Buffer,
    attn: Buffer,
    g: Buffer,
    seq: Buffer,
    // Per-step CFM constants/precompute and final-layer rows 2 & 5.
    ce_c: Buffer,
    xh: Buffer,
    xn: Buffer,
    y_c: Buffer,
    fin2: Buffer,
    pair2: Buffer,
    agg_xn: Buffer,
    agg_fin1: Buffer,
    sde_zero: Buffer,
    sde_all: Buffer,
    // Host-facing aggregator output only.
    agg_out: Buffer,
}

const S_Z: u64 = 12;
const S_CE_C: u64 = 13;
const S_HIST: u64 = 14;
const S_XH: u64 = 15;
const S_LAT: u64 = 16;
const S_XN: u64 = 17;
const S_FIN2: u64 = 18;
const S_PAIR2: u64 = 19;
const S_AGG_XN: u64 = 20;
const S_AGG_FIN1: u64 = 21;
const S_LLM_X0: u64 = 22;
const KEY_FIN_RMS: u64 = 0xA001;
const KEY_AGG_RMS: u64 = 0xA002;
const KEY_AGG_PACK: u64 = 0xA003;

struct XBlock {
    qkv: Lin,
    o: Lin,
    ff_in: Lin,
    ff_out: Lin,
    n1: Buffer,
    n2: Buffer,
}

/// The six stage tensors `dit_forward_bisect` returns, in pipeline order.
pub struct DitEngine {
    gpu: Gpu,
    // timestep embedder
    t_mlp1: Lin, // 256 -> 1024
    t_mlp2: Lin, // 1024 -> 1024
    x_emb: Lin,  // 64 -> 1024
    c_emb: Lin,  // 896 -> 1024
    blocks: Vec<XBlock>,
    fin_norm: Buffer,
    fin_lin: Lin, // 1024 -> 64
    // aggregator
    agg_word: Buffer, // [1024] cls embedding
    agg_x_emb: Lin,   // 64 -> 1024
    agg_blocks: Vec<XBlock>,
    agg_fin_norm: Buffer,
    agg_fin_lin: Lin, // 1024 -> 896
    rope: RopeTables,
    ones_1024: Buffer,
    zero_c: Buffer, // 896 zeros: the CFG "null" conditioning branch
    // One KV scratch pair shared by every block and every call. The old code
    // allocated 2 MB per block per forward, which is 640 MB of live buffers
    // per decode step now that dispatches are batched (the GPU cannot recycle
    // a buffer while a recording references it) -- that is what ran the card
    // out of memory. Only one block is ever in flight, so one pair suffices.
    scratch: Scratch,
    tm2_steps: Option<[Buffer; STEPS]>,
    y_null_steps: Option<[Buffer; STEPS]>,
    ops: Rc<Ops>,
}

/// EPSS timesteps and Euler steps for n=10, sway coef -1.0 (f32 math like
/// torch). Kept in one place so the host reference and the GPU precompute
/// cannot drift apart.
pub(crate) fn epss_steps() -> ([f32; STEPS + 1], [f32; STEPS]) {
    let idx = [0usize, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32];
    let dtv = 1.0f32 / 32.0;
    let mut tv = [0f32; STEPS + 1];
    for (i, &ix) in idx.iter().enumerate() {
        tv[i] = dtv * ix as f32;
    }
    for v in tv.iter_mut() {
        *v += -((std::f32::consts::PI / 2.0 * *v).cos() - 1.0 + *v);
    }
    let mut dt = [0f32; STEPS];
    for (i, d) in dt.iter_mut().enumerate() {
        *d = tv[i + 1] - tv[i];
    }
    (tv, dt)
}

/// Elementwise add of two equal-length slices (diagnostic paths only).
impl DitEngine {
    pub fn load(gpu: Gpu, ops: Rc<Ops>, w: &Weights) -> Result<Self> {
        let p = |name: &str| w.get(name);
        let lin = |base: &str, rows: usize, inf: usize| -> Result<Lin> {
            Lin::load(&gpu, w, base, rows, inf)
        };
        let nrm = |base: &str| -> Result<Buffer> {
            Ok(gpu.upload_f32(&p(&format!("{base}.weight"))?.to_f32()?, "xnorm"))
        };
        let blocks = (0..8)
            .map(|i| {
                let b = format!("flowloss.cfm.model.blocks.{i}");
                Ok(XBlock {
                    qkv: Lin::load_concat(
                        &gpu,
                        w,
                        &[
                            (&format!("{b}.attn.to_q"), XH),
                            (&format!("{b}.attn.to_k"), XH),
                            (&format!("{b}.attn.to_v"), XH),
                        ],
                        XH,
                    )?,
                    o: lin(&format!("{b}.attn.to_out.0"), XH, XH)?,
                    ff_in: lin(&format!("{b}.mlp.ff.0.0"), XFF, XH)?,
                    ff_out: lin(&format!("{b}.mlp.ff.2"), XH, XFF)?,
                    n1: nrm(&format!("{b}.norm1"))?,
                    n2: nrm(&format!("{b}.norm2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let agg_blocks = (0..8)
            .map(|i| {
                let b = format!("linear_proj_audio.blocks.{i}");
                Ok(XBlock {
                    qkv: Lin::load_concat(
                        &gpu,
                        w,
                        &[
                            (&format!("{b}.attn.to_q"), XH),
                            (&format!("{b}.attn.to_k"), XH),
                            (&format!("{b}.attn.to_v"), XH),
                        ],
                        XH,
                    )?,
                    o: lin(&format!("{b}.attn.to_out.0"), XH, XH)?,
                    ff_in: lin(&format!("{b}.mlp.ff.0.0"), XFF, XH)?,
                    ff_out: lin(&format!("{b}.mlp.ff.2"), XH, XFF)?,
                    n1: nrm(&format!("{b}.norm1"))?,
                    n2: nrm(&format!("{b}.norm2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // The 1024-wide blocks rotate with the checkpoint's own inv_freq buffer,
        // not with theta=1e4. x_transformers registers inv_freq as a buffer, so
        // the trained model carries it, and it is NOT `1e4 ** (-2i/64)`: the two
        // differ by ~1.4e-4 relative (the stored one is a bf16-rounded schedule
        // whose ratio to 1e4 drifts per index). Feeding the wrong base is the
        // single largest error source inside a DiT block: q is exact to 1.8e-7
        // before rope and 8.1e-5 after it, which then shows up as 1.1e-4 in
        // attention and 2.3e-5 at the block output. Same buffer serves the
        // aggregator (the checkpoint's two inv_freq tensors are identical).
        let inv_freq = p("flowloss.cfm.model.rotary_embed.inv_freq")?.to_f32()?;
        if inv_freq.len() * 2 != 64 {
            bail!(
                "DiT rotary inv_freq has {} entries, expected 32 (head_dim 64)",
                inv_freq.len()
            );
        }
        let rope = RopeTables::from_inv_freq(&gpu, &inv_freq, 512);
        let scratch = {
            let mk = |bytes: usize, label: &str| gpu.storage((bytes * 4) as u64, label);
            Scratch {
                h: [mk(6 * XH, "scratch.h0"), mk(6 * XH, "scratch.h1")],
                qkv: mk(6 * 3 * XH, "scratch.qkv"),
                attn: mk(6 * XH, "scratch.attn"),
                g: mk(6 * XFF, "scratch.g"),
                seq: mk(6 * XH, "scratch.seq"),
                ce_c: mk(XH, "scratch.ce_c"),
                xh: mk(XH, "scratch.xh"),
                xn: mk(XH, "scratch.xn"),
                y_c: mk(XH, "scratch.y_c"),
                fin2: mk(2 * XH, "scratch.fin2"),
                pair2: mk(2 * ZC, "scratch.pair2"),
                agg_xn: mk(XH, "scratch.agg_xn"),
                agg_fin1: mk(XH, "scratch.agg_fin1"),
                sde_zero: mk(ZC, "scratch.sde_zero"),
                sde_all: mk(STEPS * ZC, "scratch.sde_all"),
                agg_out: mk(896, "scratch.agg_out"),
            }
        };
        Ok(Self {
            t_mlp1: lin("flowloss.cfm.model.t_embedder.time_mlp.0", XH, 256)?,
            t_mlp2: lin("flowloss.cfm.model.t_embedder.time_mlp.2", XH, XH)?,
            x_emb: lin("flowloss.cfm.model.x_embedder", XH, ZC)?,
            c_emb: lin("flowloss.cfm.model.c_embedder.cond_embedder", XH, 896)?,
            blocks,
            fin_norm: nrm("flowloss.cfm.model.final_layer.norm_final")?,
            fin_lin: lin("flowloss.cfm.model.final_layer.linear", ZC, XH)?,
            agg_word: gpu.upload_f32(
                &p("linear_proj_audio.word_embedder.weight")?.to_f32()?,
                "agg.cls",
            ),
            agg_x_emb: lin("linear_proj_audio.x_embedder", XH, ZC)?,
            agg_blocks,
            agg_fin_norm: nrm("linear_proj_audio.final_layer.norm_final")?,
            agg_fin_lin: lin("linear_proj_audio.final_layer.linear", 896, XH)?,
            rope,
            ones_1024: gpu.upload_f32(&vec![1.0; XH], "ones"),
            zero_c: gpu.upload_f32(&vec![0.0; 896], "zero_c"),
            scratch,
            tm2_steps: None,
            y_null_steps: None,
            ops,
            gpu,
        })
    }

    fn rms(&self, x: &Buffer, w: &Buffer, rows: usize) -> BufRef {
        self.ops.rms(x, w, rows, XH)
    }

    fn mrow(&self, lin: &Lin, x: &Buffer, t: usize) -> Result<BufRef> {
        self.ops.linear_big(lin, x, t)
    }

    fn silu_mul(&self, g: &Buffer, u: &Buffer, n: usize) -> BufRef {
        self.ops.silu_mul(g, u, n)
    }

    fn add(&self, a: &Buffer, b: &Buffer, n: usize) -> BufRef {
        self.ops.add(a, b, n)
    }

    fn gelu(&self, x: &Buffer, n: usize) -> BufRef {
        self.ops.gelu(x, n)
    }

    /// `group` = 0 for one sequence, or n for n independent n-token sequences
    /// packed back to back (the (cond, null) batch). Every row still goes
    /// through exactly the same arithmetic, so a grouped pass is bit-identical
    /// to running the groups one at a time.
    fn blocks_forward(
        &self,
        blocks: &[XBlock],
        seq: &Buffer,
        t: usize,
        group: usize,
    ) -> Result<BufRef> {
        // A fused norm+QKV+attention kernel (one 128-thread workgroup per head,
        // Q/K/V for all six tokens from the shared bf16 weights, then the
        // RoPE+softmax+AV with the original 8-lane and 32-lane reductions) was
        // implemented and measured on an M4: bit-identical PCM, `dit` 1.2755 s
        // against 1.2617 s (median of five each), i.e. slightly slower. The
        // block streams ~206 MB of weights per step at 70-92 GB/s against this
        // GPU's ~90 GB/s GEMV ceiling, so merging dispatches cannot help; it
        // was reverted rather than kept as dead weight.
        //
        // Per-dispatch split, measured by replaying one dispatch at a time
        // (identical inputs and outputs, so the PCM stays bit-identical) and
        // taking the `dit` delta over the 490 calls of one utterance:
        // norm+QKV 0.383 s, attend 0.04 s, GEMV+residual 0.103 s (o) and
        // 0.406 s (ff_out), norm+FF+GELU 0.474 s. Per weight byte that is
        // 64-70 GB/s for the two norm+GEMV kernels and 80-81 GB/s for the
        // plain GEMV+residual ones, against this GPU's ~90 GB/s GEMV ceiling.
        // Three workgroup A/Bs on the norm kernels: a 256-thread workgroup
        // (64 rows per RMS norm instead of 32) left `dit` at 1.44 s, four
        // unrolled granules made it 1.47 s, and a 64-thread workgroup (16 rows)
        // made it 1.49-1.52 s *and moved the PCM* (c5811b3a against 798e3e71):
        // the norm's 64-lane reduction tree is part of the output, so the
        // 128-thread form is both the fastest and the only order-preserving
        // one. The 64-70 GB/s gap to the plain GEMV+residual kernels (80-81)
        // is the norm kernel's extra loads and multiplies, not a tuning knob.
        // Splitting the norm out was implemented too: one 128-thread workgroup
        // writes the per-token `inv_rms`, then a GEMV variant reads it instead
        // of repeating the loop in every 32-row group. It is bit-exact
        // (`798e3e71`) but consistently ~1% slower -- 1.485-1.495 s against
        // 1.464-1.482 s over five interleaved pairs -- because the two extra
        // latency-bound single-workgroup dispatches per block cost more than
        // the norm loop they remove. The fused form stays.
        // Keeping the norm accumulation before the GEMV but deferring its
        // reduction and barriers until after the weight loop is bit-exact too,
        // and slower: 1.497 s against 1.470 s (median of five interleaved
        // pairs), because six `sq` registers stay live across the GEMV and
        // cost more than the prologue barriers they hide.
        // A 128-thread / 32-row tile of the plain GEMV+residual kernels (same
        // per-row arithmetic and 8-lane reduction, just twice the lane groups)
        // was built and measured next: PCM stays 798e3e71, but it is neutral
        // to slightly slower -- 1.4406 s against 1.4388 s median over twelve
        // interleaved pairs, winning 5/12 -- so the 64-thread / 16-row form
        // stays. The plain GEMV is already at 80-81 GB/s of the ~90 GB/s GEMV
        // ceiling; the 32-row group only changes launch geometry.
        // Five cached dispatches per block for every production DiT/Agg call:
        // norm+QKV, grouped RoPE+Attend, GEMV+residual, norm+FF+GELU,
        // GEMV+residual. `group == 0` is the aggregator's single group of 2.
        if std::env::var_os("MING_PROFILE").is_some() {
            eprintln!("  blocks_forward t={t} group={group}");
        }
        if (t == 6 && group == 3) || (t == 2 && (group == 0 || group == 2)) {
            let s = &self.scratch;
            let g = if group == 0 { 2 } else { group };
            let tag = if std::ptr::eq(blocks.as_ptr(), self.blocks.as_ptr()) {
                0
            } else {
                0x8000
            };
            let mut h = BufRef::Owned(seq.clone());
            for (bi, b) in blocks.iter().enumerate() {
                let kb = tag | ((bi as u64) << 8);
                let (h_tmp, h_out) = (&s.h[1], &s.h[0]);
                self.ops.rmsnorm_gemv_into_cached(
                    &h, &b.n1, &b.qkv, &s.qkv, t, XH, kb | 0x10,
                );
                self.ops.small_group_rope_attend_into_cached(
                    &s.qkv, &self.rope.cos, &self.rope.sin, &s.attn, t, g, XHEADS,
                    0xA70 + kb,
                );
                self.ops.gemv_add_into_cached(
                    &s.attn, &b.o, &h, h_tmp, t, XH, kb | 0x12,
                );
                self.ops.rmsnorm_gemv_gelu_into_cached(
                    h_tmp, &b.n2, &b.ff_in, &s.g, t, XH, kb | 0x11,
                );
                self.ops.gemv_add_into_cached(
                    &s.g, &b.ff_out, h_tmp, h_out, t, XFF, kb | 0x13,
                );
                h = BufRef::Owned(h_out.clone());
            }
            return Ok(h);
        }

        // Grouped fallback for longer sequences: same 100% GPU path, no
        // host round-trip. Applies whenever rows split into equal groups.
        let g = group.max(2);
        if !t.is_multiple_of(g) {
            bail!("unsupported sequence length {t} for group {group}");
        }
        let mut h = BufRef::Owned(seq.clone());
        for b in blocks {
            let a = self.rms(&h, &b.n1, t);
            let qkv = self.mrow(&b.qkv, &a, t)?;
            let attn = BufRef::Pooled(self.gpu.alloc_scratch((t * XH * 4) as u64, "x.attn"));
            self.ops.small_group_rope_attend_into(
                &qkv, &self.rope.cos, &self.rope.sin, &attn, t, g, XHEADS,
            );
            let o = self.mrow(&b.o, &attn, t)?;
            h = self.add(&h, &o, t * XH);
            let a2 = self.rms(&h, &b.n2, t);
            let fi = self.mrow(&b.ff_in, &a2, t)?;
            let g_act = self.gelu(&fi, t * XFF);
            let fo = self.mrow(&b.ff_out, &g_act, t)?;
            h = self.add(&h, &fo, t * XH);
        }
        Ok(h)
    }

    /// Precompute the 10 timestep-MLP constants and their CFG-null sums on
    /// the GPU, once after the bulk weight upload has closed.
    pub fn precompute_constants(&mut self) -> Result<()> {
        let (tv, _) = epss_steps();
        let ce_n = self.mrow(&self.c_emb, &self.zero_c, 1)?;
        let mut tm2_steps = Vec::with_capacity(STEPS);
        let mut y_null_steps = Vec::with_capacity(STEPS);
        for &tv_step in tv[..STEPS].iter() {
            // Dedicated owned buffers: a cloned pooled BufRef would be
            // recycled immediately and its contents overwritten by the next
            // precompute dispatch.
            let tm2 = self.gpu.storage((XH * 4) as u64, "dit.tm2_step");
            let yn = self.gpu.storage((XH * 4) as u64, "dit.y_null_step");
            let temb = self.gpu.upload_f32(&Self::timestep_embedding(tv_step), "temb");
            let tm1 = self.mrow(&self.t_mlp1, &temb, 1)?;
            let sil = self.silu_mul(&tm1, &self.ones_1024, XH);
            self.ops.linear_into(&self.t_mlp2, &sil, &tm2, 1);
            self.ops.add_into(&tm2, &ce_n, &yn, XH);
            tm2_steps.push(tm2);
            y_null_steps.push(yn);
        }
        self.gpu.flush_wait();
        self.tm2_steps = Some(tm2_steps.try_into().expect("STEPS entries"));
        self.y_null_steps = Some(y_null_steps.try_into().expect("STEPS entries"));
        Ok(())
    }

    /// Upload the stochastic noise table for all 10 Euler steps.
    pub fn write_sde(&self, sde: &[f32]) {
        self.gpu.write_f32(&self.scratch.sde_all, sde);
    }

    /// Sinusoidal timestep embedding: 256 wide, scale 1000, half = 128,
    /// freqs = exp(arange(128) * -log(10000)/127), sin then cos.
    fn timestep_embedding(t: f32) -> Vec<f32> {
        let mut temb = vec![0f32; 256];
        for j in 0..128 {
            let e = ((j as f32) * -(10000f32.ln()) / 127.0).exp();
            let v = 1000.0 * t * e;
            temb[j] = v.sin();
            temb[128 + j] = v.cos();
        }
        temb
    }

    #[allow(dead_code)] // retained host-side reference for parity diagnostics
    /// One DiT forward for a single (cond or null) branch, fully on the device.
    /// x/c/lh are device buffers ([64] / [896] / [64]); the result is [3, 64]
    /// with the prediction in row 2 -- callers read from offset 2 * ZC.
    /// Production uses [`Self::dit_forward_pair_dev`]; this one is the reference
    /// the pair is tested against.
    /// One DiT forward for the (cond, null) pair: rows 0..2 are the conditional
    /// branch, rows 3..5 the null one, sharing every weight read.
    ///
    /// This is the same decomposition the reference gets from batching
    /// `forward_with_cfg` (batch 2). Each row runs exactly the arithmetic it ran
    /// when the two branches were separate forwards, so the result is identical
    /// up to whatever the batched GEMM path does with its reduction order.
    pub fn dit_forward_pair_dev(
        &self,
        x: &Buffer,
        t: f32,
        c: &Buffer,
        lh: &Buffer,
    ) -> Result<BufRef> {
        let temb = self.gpu.upload_f32(&Self::timestep_embedding(t), "temb");
        let tm1 = self.mrow(&self.t_mlp1, &temb, 1)?;
        let sil = self.silu_mul(&tm1, &self.ones_1024, XH);
        let tm2 = self.mrow(&self.t_mlp2, &sil, 1)?;
        let xn = self.mrow(&self.x_emb, x, 1)?;
        let xh = self.mrow(&self.x_emb, lh, 1)?;
        let ce_c = self.mrow(&self.c_emb, c, 1)?;
        let ce_n = self.mrow(&self.c_emb, &self.zero_c, 1)?;
        let y_c = self.add(&tm2, &ce_c, XH);
        let y_n = self.add(&tm2, &ce_n, XH);
        self.ops
            .pack6_into(&y_c, &xh, &xn, &y_n, &self.scratch.seq, XH);
        let h = self.blocks_forward(&self.blocks, &self.scratch.seq, 6, 3)?;
        let fin = self.rms(&h, &self.fin_norm, 6);
        self.mrow(&self.fin_lin, &fin, 6)
    }

    /// Host-facing variant: same maths, one round-trip for the prediction.
    /// Diagnostic: every sub-operator of block 0, for bisecting where the error
    /// inside one DiT block comes from (see tools/dump_dit_block0.py).
    /// Aggregator: latent [64] -> projected llm cond [896].
    pub fn agg_forward(&self, latent: &[f32]) -> Result<Vec<f32>> {
        let xb = self.gpu.upload_f32(latent, "agg.latent");
        self.agg_forward_dev(&xb, &self.scratch.agg_out)?;
        self.gpu.read_f32(&self.scratch.agg_out, 896)
    }

    /// Batch of `n` aggregator forwards with one device upload and one readback.
    pub fn agg_forward_batch(&self, latents: &[f32], n: usize) -> Result<Vec<f32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 {
            return self.agg_forward(latents);
        }
        if latents.len() != n * ZC {
            bail!("agg batch expects {} latents, got {}", n * ZC, latents.len());
        }
        let lat_buf = self.gpu.upload_f32(latents, "agg.batch.lat");
        let xn = self.mrow(&self.agg_x_emb, &lat_buf, n)?;
        let seq = self.ops.pack_agg_batch(&self.agg_word, &xn, n, XH);
        let h = self.blocks_forward(&self.agg_blocks, &seq, 2 * n, 2)?;
        let even = self.ops.extract_strided_rows(&h, n, XH, 2, 0);
        let z = self.rms(&even, &self.agg_fin_norm, n);
        let out = self.mrow(&self.agg_fin_lin, &z, n)?;
        self.gpu.read_f32(&out, n * 896)
    }

    /// Stage-by-stage bisect variant of dit_forward (parity diagnostics).
    /// CFM Euler integration (epss timesteps + sway), replicating CFM.sample.
    /// With `trace` set, records the y vector fed to each euler fn call.
    #[allow(dead_code, clippy::too_many_arguments)] // retained host-side reference for parity diagnostics
    pub fn flow_sample_full(
        &self,
        z: &[f32],
        lh: &[f32],
        noise: &[f32],
        sde: &[f32],
        cfg: f32,
        sigma: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        // epss timesteps for n=10, sway coef -1.0 (f32 math like torch)
        let (tv, _) = epss_steps();
        // Everything below stays on the device: the Euler loop used to read
        // the prediction back to the host twice per step, and each readback
        // is a full device sync (~ms under WDDM), which is what made the port
        // two orders of magnitude slower than it should be.
        let zb = self.gpu.upload_f32(z, "cfm.z");
        let lhb = self.gpu.upload_f32(lh, "cfm.lh");
        let y = self.gpu.upload_f32(noise, "cfm.y");
        let sde_zero = self.gpu.upload_f32(&[0f32; ZC], "cfm.sde0");
        let mut out = Vec::with_capacity(ZC);
        for step in 0..STEPS {
            let dt = tv[step + 1] - tv[step];
            // One batched pass for both CFG branches: the weights are read once
            // instead of twice, and the per-row maths is unchanged.
            let pair = self.dit_forward_pair_dev(&y, tv[step], &zb, &lhb)?;
            let k = if temperature > 0.0 {
                sigma * temperature.sqrt() * dt.abs().sqrt()
            } else {
                0.0
            };
            let sde_buf = if k != 0.0 {
                let base = step * ZC;
                let end = (base + ZC).min(sde.len());
                self.gpu.upload_f32(&sde[base.min(sde.len())..end], "cfm.sde")
            } else {
                sde_zero.clone()
            };
            self.ops.cfm_step(&crate::ops::CfmStep {
            pred: &pair,
            null: &pair,
            sde: &sde_buf,
            y: &y,
            cfg,
            dt,
            k,
            off: 2 * ZC,
            off_null: 5 * ZC,
            sde_off: 0,
            n: ZC,
        });
        }
        out.extend_from_slice(&self.gpu.read_f32(&y, ZC)?);
        Ok(out)
    }

    fn _zero_c_host(&self) -> Vec<f32> {
        vec![0.0; 896]
    }
}

impl DitEngine {
    /// Flow sampler on persistent device buffers. `z` supplies the static
    /// conditioning, `hist` the history and `lat` is the evolving latent.
    /// Every dispatch uses a cached bind group; there are no allocations or
    /// readbacks in the ten-step loop.
    #[allow(clippy::too_many_arguments)] // sampler parameters are orthogonal
    pub fn flow_sample_dev(
        &self,
        z_buf: &Buffer,
        hist_buf: &Buffer,
        lat_buf: &Buffer,
        cfg: f32,
        sigma: f32,
        temperature: f32,
    ) -> Result<()> {
        let (tv, dt) = epss_steps();
        let tm2 = self.tm2_steps.as_ref().ok_or_else(|| {
            anyhow::anyhow!("DitEngine::precompute_constants must run before flow_sample_dev")
        })?;
        let yn = self.y_null_steps.as_ref().ok_or_else(|| {
            anyhow::anyhow!("DitEngine::precompute_constants must run before flow_sample_dev")
        })?;
        let s = &self.scratch;
        self.ops
            .linear_into_cached(&self.c_emb, z_buf, &s.ce_c, 1, S_Z, S_CE_C);
        self.ops
            .linear_into_cached(&self.x_emb, hist_buf, &s.xh, 1, S_HIST, S_XH);
        for step in 0..STEPS {
            let dt_v = dt[step];
            let k = if temperature > 0.0 {
                sigma * temperature.sqrt() * dt_v.abs().sqrt()
            } else {
                0.0
            };
            let sde_buf = if k != 0.0 { &s.sde_all } else { &s.sde_zero };
            let sde_off = if k != 0.0 { step * ZC } else { 0 };
            let key_yc = 0x1000 + step as u64;
            let key_pack6 = 0x2000 + step as u64;
            let key_cfm = 0x3000 + step as u64;
            self.ops.add_into_cached(&tm2[step], &s.ce_c, &s.y_c, XH, key_yc);
            self.ops
                .linear_into_cached(&self.x_emb, lat_buf, &s.xn, 1, S_LAT, S_XN);
            self.ops.pack6_into_cached(
                &s.y_c, &s.xh, &s.xn, &yn[step], &s.seq, XH, key_pack6,
            );
            let h = self.blocks_forward(&self.blocks, &s.seq, 6, 3)?;
            self.ops.rms_two_rows_into_cached(
                &h, &self.fin_norm, &s.fin2, XH, 2, 5, KEY_FIN_RMS,
            );
            self.ops.linear_into_cached(
                &self.fin_lin, &s.fin2, &s.pair2, 2, S_FIN2, S_PAIR2,
            );
            self.ops.cfm_step_cached(&crate::ops::CfmStep {
                pred: &s.pair2,
                null: &s.pair2,
                sde: sde_buf,
                y: lat_buf,
                cfg,
                dt: dt_v,
                k,
                off: 0,
                off_null: ZC,
                sde_off,
                n: ZC,
            }, key_cfm);
            let _ = tv;
        }
        Ok(())
    }

    /// Aggregator forward fully on device, with the final projection written
    /// directly into the LLM's persistent first-token buffer.
    pub fn agg_forward_dev(&self, lat_buf: &Buffer, out_896: &Buffer) -> Result<()> {
        let s = &self.scratch;
        self.ops
            .linear_into_cached(&self.agg_x_emb, lat_buf, &s.agg_xn, 1, S_LAT, S_AGG_XN);
        self.ops.pack3_into_cached(
            &self.agg_word, &s.agg_xn, &s.agg_xn, &s.seq, XH, 2, KEY_AGG_PACK,
        );
        let h = self.blocks_forward(&self.agg_blocks, &s.seq, 2, 0)?;
        self.ops.rms_row_offset_into_cached(
            &h, &self.agg_fin_norm, &s.agg_fin1, 1, XH, 0, KEY_AGG_RMS,
        );
        self.ops.linear_into_cached(
            &self.agg_fin_lin, &s.agg_fin1, out_896, 1, S_AGG_FIN1, S_LLM_X0,
        );
        Ok(())
    }

    /// CFM.sample including the stochastic term:
    ///   y += sigma * sqrt(temperature) * sqrt(|dt|) * sde_noise[step]
    /// The term is identically zero at temperature 0, which is why the M2
    /// goldens were reproducible with no RNG at all.
    #[allow(dead_code, clippy::too_many_arguments)] // retained host-side reference for parity diagnostics
    pub fn flow_sample_stoch(
        &self,
        z: &[f32],
        lh: &[f32],
        noise: &[f32],
        sde: &[f32],
        cfg: f32,
        sigma: f32,
        temperature: f32,
    ) -> Result<Vec<f32>> {
        self.flow_sample_full(z, lh, noise, sde, cfg, sigma, temperature)
    }
}
