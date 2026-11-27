//! Device-level primitives shared by every model stage.
//!
//! Before this module existed, `qwen_lm`, `dit`, `vae` and `vae_dec` each
//! carried their own copy of `Lin`, `uni1/uni2`, `rms`, `mrow`, `add`,
//! `silu_mul` and their own kernel handles. Four copies of anything that
//! touches the hot path is exactly what makes an RTF pass expensive, so the
//! plumbing lives here now and the model modules only keep their own
//! architecture (residual stacks, samplers, front ends).

use crate::gpu::{BufRef, Gpu};
use crate::nn::{kernel, kernel_rw};
use crate::shaders;
use crate::weights::{bf16_bytes_to_f16_checked, Weights};
use anyhow::{bail, Result};
use wgpu::Buffer;

/// rms_norm epsilon used by both Qwen2 stacks and the DiT blocks.
pub const RMS_EPS: f32 = 1e-6;

pub fn uni1(a: u32) -> [u8; 16] {
    uni2(a, 0)
}

pub fn uni2(a: u32, b: u32) -> [u8; 16] {
    let mut u = [0u8; 16];
    u[0..4].copy_from_slice(&a.to_le_bytes());
    u[4..8].copy_from_slice(&b.to_le_bytes());
    u
}

pub fn uni4(a: u32, b: u32, c: u32, d: u32) -> [u8; 16] {
    let mut u = [0u8; 16];
    u[0..4].copy_from_slice(&a.to_le_bytes());
    u[4..8].copy_from_slice(&b.to_le_bytes());
    u[8..12].copy_from_slice(&c.to_le_bytes());
    u[12..16].copy_from_slice(&d.to_le_bytes());
    u
}

/// A bias-ful linear layer with bf16 weights kept packed 2-per-u32.
pub struct Lin {
    pub w: Buffer,
    /// Checked binary16 weights for the read-only f16 GEMM path. Only set by
    /// `load_with_f16` / `load_concat_with_f16` on capable adapters; absent
    /// everywhere else, so no extra buffer is allocated.
    pub w_f16: Option<Buffer>,
    pub b: Buffer,
    pub rows: usize,
    pub in_features: usize,
    /// Stable id for bind-group caching. Zero means "not cacheable" (test and
    /// one-off layers constructed by hand).
    pub id: u64,
}

impl Lin {
    /// Load `<base>.weight` (bf16, packed) and `<base>.bias` (zeros when
    /// absent -- the audio encoder's fc1 legitimately has no bias).
    pub fn load(
        gpu: &Gpu,
        w: &Weights,
        base: &str,
        rows: usize,
        in_features: usize,
    ) -> Result<Self> {
        let wt = w.get(&format!("{base}.weight"))?;
        if wt.shape.iter().product::<usize>() != rows * in_features {
            bail!(
                "{base}.weight has shape {:?}, expected [{rows}, {in_features}]",
                wt.shape
            );
        }
        let wbuf = gpu.upload_bf16_bytes(wt.bf16_raw_bytes()?, "lin.w");
        let bbuf = match w.get(&format!("{base}.bias")) {
            Ok(bt) => gpu.upload_f32(&bt.to_f32()?, "lin.b"),
            Err(_) => gpu.upload_f32(&vec![0.0; rows], "lin.b0"),
        };
        Ok(Self {
            w: wbuf,
            w_f16: None,
            b: bbuf,
            rows,
            in_features,
            id: Self::next_id(),
        })
    }

    /// Load a linear with an additional checked f16 weight copy for the
    /// weights-only GEMM. Anything outside f16 range simply leaves `w_f16`
    /// unset; the caller falls back to the bf16 path.
    pub fn load_with_f16(
        gpu: &Gpu,
        w: &Weights,
        base: &str,
        rows: usize,
        in_features: usize,
        enable_f16: bool,
    ) -> Result<Self> {
        let mut lin = Self::load(gpu, w, base, rows, in_features)?;
        if enable_f16 && in_features.is_multiple_of(16) {
            let raw = w.get(&format!("{base}.weight"))?.bf16_raw_bytes()?;
            lin.w_f16 = Self::upload_checked_f16(gpu, raw, in_features);
        }
        Ok(lin)
    }

    /// Concatenated variant of [`Self::load_with_f16`].
    pub fn load_concat_with_f16(
        gpu: &Gpu,
        w: &Weights,
        parts: &[(&str, usize)],
        in_features: usize,
        enable_f16: bool,
    ) -> Result<Self> {
        let mut lin = Self::load_concat(gpu, w, parts, in_features)?;
        if enable_f16 && in_features.is_multiple_of(16) {
            let mut raw = Vec::with_capacity(lin.rows * in_features * 2);
            for (base, _) in parts {
                raw.extend_from_slice(w.get(&format!("{base}.weight"))?.bf16_raw_bytes()?);
            }
            lin.w_f16 = Self::upload_checked_f16(gpu, &raw, in_features);
        }
        Ok(lin)
    }

    fn upload_checked_f16(gpu: &Gpu, raw: &[u8], in_features: usize) -> Option<Buffer> {
        if !in_features.is_multiple_of(16) {
            return None;
        }
        bf16_bytes_to_f16_checked(raw).map(|bytes| gpu.upload_bf16_bytes(&bytes, "lin.w.f16"))
    }

    /// Concatenate several same-width linears into one layer. Used by the
    /// fused DiT/Aggregator blocks, whose Q/K/V projections are dispatched as
    /// one batched GEMV.
    pub fn load_concat(
        gpu: &Gpu,
        w: &Weights,
        parts: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Self> {
        let rows: usize = parts.iter().map(|(_, n)| n).sum();
        let mut wbytes = Vec::with_capacity(rows * in_features * 2);
        let mut bias = Vec::with_capacity(rows);
        for (base, part_rows) in parts {
            let wt = w.get(&format!("{base}.weight"))?;
            if wt.shape.iter().product::<usize>() != part_rows * in_features {
                bail!(
                    "{base}.weight has shape {:?}, expected [{part_rows}, {in_features}]",
                    wt.shape
                );
            }
            wbytes.extend_from_slice(wt.bf16_raw_bytes()?);
            match w.get(&format!("{base}.bias")) {
                Ok(bt) => {
                    let v = bt.to_f32()?;
                    if v.len() != *part_rows {
                        bail!("{base}.bias has {} entries, expected {part_rows}", v.len());
                    }
                    bias.extend_from_slice(&v);
                }
                Err(_) => bias.resize(bias.len() + *part_rows, 0.0),
            }
        }
        Ok(Self {
            w: gpu.upload_bf16_bytes(&wbytes, "lin.concat.w"),
            w_f16: None,
            b: gpu.upload_f32(&bias, "lin.concat.b"),
            rows,
            in_features,
            id: Self::next_id(),
        })
    }

    fn next_id() -> u64 {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

/// One pre-norm transformer layer of a Qwen2-family stack.
pub struct QwenLayer {
    pub qkv: Lin,
    pub o: Lin,
    pub gate_up: Lin,
    pub down: Lin,
    pub n1: Buffer,
    pub n2: Buffer,
}

/// Rotary tables in the layout the ROPE kernel expects: [cap, dim/4] angles.
pub struct RopeTables {
    pub cos: Buffer,
    pub sin: Buffer,
}

impl RopeTables {
    /// Tables from the usual `theta ** (-2i / head_dim)` schedule.
    ///
    /// Only correct when the reference really uses that formula. The DiT does
    /// NOT: its checkpoint carries the inv_freq buffer the model was trained
    /// with, and that buffer is not `1e4 ** (-2i/64)` (it differs by ~1.4e-4
    /// relative, which is 450x the f32 noise on q after one rope). Anything
    /// whose module state_dict has an `inv_freq` tensor must go through
    /// [`RopeTables::from_inv_freq`] instead of guessing a base.
    pub fn new(gpu: &Gpu, theta: f64, head_dim: usize, cap: usize) -> Self {
        let inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|i| theta.powf((2 * i) as f64 / head_dim as f64).recip() as f32)
            .collect();
        Self::from_inv_freq(gpu, &inv_freq, cap)
    }

    /// Tables straight from a checkpoint `inv_freq` buffer (`theta ** (-2i/d)`
    /// for a plain schedule, but stored per-model, in the model's own dtype).
    /// Angles are accumulated in f64 and only the cos/sin pairs are rounded to
    /// f32, which is what the reference does before its rope multiply.
    pub fn from_inv_freq(gpu: &Gpu, inv_freq: &[f32], cap: usize) -> Self {
        let half = inv_freq.len();
        let (mut cos, mut sin) = (vec![0f32; cap * half], vec![0f32; cap * half]);
        for pos in 0..cap {
            for (i, &f) in inv_freq.iter().enumerate() {
                let ang = pos as f64 * f as f64;
                cos[pos * half + i] = ang.cos() as f32;
                sin[pos * half + i] = ang.sin() as f32;
            }
        }
        Self {
            cos: gpu.upload_f32(&cos, "rope.cos"),
            sin: gpu.upload_f32(&sin, "rope.sin"),
        }
    }
}

/// K/V scratch plus the matching rope table for a stack pass over `cap`
/// positions.
///
/// The LLM can live with the checkpoint's 512-position decode window, but the
/// VAE encoder/decoder see the whole waveform in one call, so their length is
/// unbounded: [`KvCache::ensure`] grows the buffers when a longer utterance
/// arrives. Sizing those caches from the LLM's window silently overflowed both
/// the K/V buffers and the rope table for anything longer than 6.4 s of audio.
pub struct KvCache {
    pub k: Buffer,
    pub v: Buffer,
    pub rope: RopeTables,
    pub cap: usize,
}

impl KvCache {
    pub fn new(gpu: &Gpu, n_kv: usize, head_dim: usize, theta: f64, cap: usize) -> Self {
        let bytes = (n_kv * cap * head_dim * 4) as u64;
        Self {
            k: gpu.storage(bytes, "kv.k"),
            v: gpu.storage(bytes, "kv.v"),
            rope: RopeTables::new(gpu, theta, head_dim, cap),
            cap,
        }
    }

    /// Grow (never shrink) so `t` positions fit; rebuilds the rope table too.
    /// `floor` keeps the first allocation at the historical size so short
    /// utterances do not allocate anything extra.
    pub fn ensure(
        &mut self,
        gpu: &Gpu,
        n_kv: usize,
        head_dim: usize,
        theta: f64,
        t: usize,
        floor: usize,
    ) {
        if t <= self.cap {
            return;
        }
        *self = KvCache::new(gpu, n_kv, head_dim, theta, t.next_power_of_two().max(floor));
    }
}

/// Attention kernel arguments (mirrors the flash-attention Params struct).
#[derive(Clone, Copy)]
pub struct AttendParams {
    pub t_q: usize,
    pub q_pos_base: usize,
    pub heads_per_kv: usize,
    pub scale: f32,
    pub full: bool,
    pub qpos_max: usize,
    pub stride: usize,
    /// 0 = plain causal from position 0; n = keep the last n positions.
    pub window: usize,
    /// KV cache capacity per head, in tokens.
    pub cap: usize,
    /// 0 = one sequence. n = the t_q rows are n independent n-token sequences
    /// packed back to back, each attending only its own slice. This is how the
    /// (cond, null) branches share one DiT pass.
    pub group: usize,
}

impl AttendParams {
    /// Causal, no sliding window (the LLM's attention).
    pub fn causal(
        t_q: usize,
        q_pos_base: usize,
        heads_per_kv: usize,
        head_dim: usize,
        stride: usize,
        cap: usize,
    ) -> Self {
        Self {
            t_q,
            q_pos_base,
            heads_per_kv,
            scale: 1.0 / (head_dim as f32).sqrt(),
            full: false,
            qpos_max: 0,
            stride,
            window: 0,
            cap,
            group: 0,
        }
    }

    /// Bidirectional over the whole sequence (the DiT's attention: no GQA,
    /// every query head owns its own k/v head).
    pub fn full(t_q: usize, head_dim: usize, stride: usize, cap: usize) -> Self {
        Self {
            t_q,
            q_pos_base: 0,
            heads_per_kv: 1,
            scale: 1.0 / (head_dim as f32).sqrt(),
            full: true,
            qpos_max: t_q.saturating_sub(1),
            stride,
            window: 0,
            cap,
            group: 0,
        }
    }

    /// Rows are `n` independent `n`-token sequences (CFG batching).
    pub fn with_group(mut self, n: usize) -> Self {
        self.group = n;
        self
    }

    pub fn with_window(mut self, window: usize) -> Self {
        self.window = window;
        self
    }
}

/// All compute kernels, compiled once and shared by every stage on one device.
/// Arguments of one CFM Euler step (see [`Ops::cfm_step`]).
pub struct CfmStep<'a> {
    /// Conditional prediction buffer; the null prediction may live in the same
    /// buffer at `off_null` (the batched CFG path).
    pub pred: &'a Buffer,
    pub null: &'a Buffer,
    pub sde: &'a Buffer,
    /// Output (updated in place).
    pub y: &'a Buffer,
    pub cfg: f32,
    pub dt: f32,
    pub k: f32,
    /// Offset of the conditional prediction inside `pred`.
    pub off: usize,
    /// Offset of the null prediction inside `null` (or `pred` when shared).
    pub off_null: usize,
    /// Offset of this step's noise inside the persistent `sde` buffer.
    pub sde_off: usize,
    pub n: usize,
}

pub struct Ops {
    pub gpu: Gpu,
    k_rms: crate::nn::Kernel,
    k_rms_two: crate::nn::Kernel,
    k_stop_head: crate::nn::Kernel,
    k_append: crate::nn::Kernel,
    k_linear: crate::nn::Kernel,
    k_linear_t4: crate::nn::Kernel,
    k_linear_t8: crate::nn::Kernel,
    /// Single-token decode: vec4 weight loads, 32 rows per workgroup.
    k_linear_t1: crate::nn::Kernel,
    k_linear_v4t6: crate::nn::Kernel,
    /// Six-token DiT batch: 8 lanes per row, two rows per lane group, two
    /// granules unrolled. One tuning for every adapter -- see PROGRESS 0.16 for
    /// why the warp-per-row tuning (10.7% faster on a discrete card) is not
    /// the default.
    k_linear_t6: crate::nn::Kernel,
    /// Twelve-token window variant of the vectorised kernel: same micro-kernel,
    /// twice the weight reuse. Used for t > 8 (VAE decode, long prompts).
    k_linear_t12win: crate::nn::Kernel,
    // Fused DiT/Aggregator kernels. Only the portable or subgroup variant of
    // each pair is compiled, according to the adapter's capabilities.
    k_rmsnorm_gemv_t6: crate::nn::Kernel,
    k_rmsnorm_gemv_t6_gelu: crate::nn::Kernel,
    k_rmsnorm_gemv_t6_gelu_stable: crate::nn::Kernel,
    k_rmsnorm_gemv_t2: crate::nn::Kernel,
    k_rmsnorm_gemv_t2_gelu: crate::nn::Kernel,
    k_rmsnorm_gemv_t2_gelu_stable: crate::nn::Kernel,
    k_gemv_add_t6: crate::nn::Kernel,
    k_gemv_add_t2: crate::nn::Kernel,
    k_small_group_rope_attend: crate::nn::Kernel,
    // Stage 2C single-token LLM decode kernels.
    k_rmsnorm_gemv_t1: crate::nn::Kernel,
    k_rope_kv_attend_gqa_t1: crate::nn::Kernel,
    k_gemv_t1_add: crate::nn::Kernel,
    k_silu_down_add_t1: crate::nn::Kernel,
    k_split_qkv: crate::nn::Kernel,
    k_silu_mul_packed: crate::nn::Kernel,
    k_prefill_tile: crate::nn::Kernel,
    /// Native f16-weight GEMM, compiled only when the device advertises it.
    k_gemm_f16w_64x64: Option<crate::nn::Kernel>,
    use_f16: bool,
    /// Tile allowed for post-hoc (decoder) linears: discrete GPUs only.
    prefill_tiled: bool,
    k_rope: crate::nn::Kernel,
    k_attend: crate::nn::Kernel,
    /// Reduction-free attention for software adapters (see ATTEND_SIMPLE).
    k_attend_simple: crate::nn::Kernel,
    cpu_attend: bool,
    k_kv_write: crate::nn::Kernel,
    k_silu: crate::nn::Kernel,
    k_gelu: crate::nn::Kernel,
    /// Overflow-free GELU for software adapters (see GELU_TANH_STABLE).
    k_gelu_stable: crate::nn::Kernel,
    cpu_ops: bool,
    k_add: crate::nn::Kernel,
    k_pack3: crate::nn::Kernel,
    k_pack6: crate::nn::Kernel,
    k_linear_upsample: crate::nn::Kernel,
    k_pack_cls_rows: crate::nn::Kernel,
    k_extract_strided_rows: crate::nn::Kernel,
    k_pack_agg_batch: crate::nn::Kernel,
    k_cfm: crate::nn::Kernel,
}

impl Ops {
    pub fn new(gpu: Gpu) -> Self {
        // Never compile subgroup modules when the adapter/feature is
        // unavailable (MING_NO_SUBGROUP=1 or a non-subgroup backend).
        let use_subgroup = gpu.caps.has_subgroup && gpu.caps.subgroup_min_size >= 8;
        let use_f16 = gpu.caps.has_f16 && std::env::var_os("MING_NO_F16").is_none();
        let attend_wgsl = if use_subgroup {
            shaders::flash_attention_sg_f32()
        } else {
            shaders::flash_attention_f32(false)
        };
        Self {
            k_rms: kernel_rw(
                &gpu,
                if use_subgroup {
                    shaders::RMSNORM_SG
                } else {
                    shaders::RMSNORM
                },
                2,
                1,
            ),
            k_rms_two: kernel_rw(
                &gpu,
                if use_subgroup {
                    shaders::RMSNORM_TWO_ROWS_SG
                } else {
                    shaders::RMSNORM_TWO_ROWS
                },
                2,
                1,
            ),
            k_stop_head: kernel_rw(
                &gpu,
                if use_subgroup {
                    shaders::STOP_HEAD_F32_SG
                } else {
                    shaders::STOP_HEAD_F32
                },
                3,
                1,
            ),
            k_append: kernel_rw(&gpu, shaders::APPEND_LATENT_HIST, 1, 2),
            k_linear: kernel(&gpu, shaders::GEMV_MROW, 3),
            k_linear_t4: kernel(&gpu, shaders::GEMV_MROW_T4, 3),
            k_linear_t8: kernel(&gpu, shaders::GEMV_MROW_T8, 3),
            k_linear_t1: kernel(&gpu, &shaders::gemv_t1_vec4_sg(8, 128, 2, use_subgroup), 3),
            k_linear_v4t6: kernel(&gpu, shaders::GEMV_V4_T6, 3),
            // 8 lanes per row, 2 rows per lane group, 2 granules unrolled.
            k_linear_t6: kernel(
                &gpu,
                &shaders::gemv_t6_vec4_sg(8, 128, 2, 2, false, 6, use_subgroup),
                3,
            ),
            // Same shape as the default, but able to slide its token window
            // across a long prompt (prefill, VAE batch).
            k_linear_t12win: kernel(
                &gpu,
                &shaders::gemv_t6_vec4_sg(8, 128, 2, 2, true, 12, use_subgroup),
                3,
            ),
            k_rmsnorm_gemv_t6: kernel_rw(
                &gpu,
                &shaders::rmsnorm_gemv_vec4(6, "none", use_subgroup),
                4,
                1,
            ),
            k_rmsnorm_gemv_t6_gelu: kernel_rw(
                &gpu,
                &shaders::rmsnorm_gemv_vec4(
                    6,
                    if gpu.device_type == wgpu::DeviceType::Cpu {
                        "gelu_stable"
                    } else {
                        "gelu"
                    },
                    use_subgroup,
                ),
                4,
                1,
            ),
            k_rmsnorm_gemv_t6_gelu_stable: kernel_rw(
                &gpu,
                &shaders::rmsnorm_gemv_vec4(6, "gelu_stable", use_subgroup),
                4,
                1,
            ),
            k_rmsnorm_gemv_t2: kernel_rw(
                &gpu,
                &shaders::rmsnorm_gemv_vec4(2, "none", use_subgroup),
                4,
                1,
            ),
            k_rmsnorm_gemv_t2_gelu: kernel_rw(
                &gpu,
                &shaders::rmsnorm_gemv_vec4(
                    2,
                    if gpu.device_type == wgpu::DeviceType::Cpu {
                        "gelu_stable"
                    } else {
                        "gelu"
                    },
                    use_subgroup,
                ),
                4,
                1,
            ),
            k_rmsnorm_gemv_t2_gelu_stable: kernel_rw(
                &gpu,
                &shaders::rmsnorm_gemv_vec4(2, "gelu_stable", use_subgroup),
                4,
                1,
            ),
            k_gemv_add_t6: kernel_rw(&gpu, &shaders::gemv_add_vec4(6, use_subgroup), 4, 1),
            k_gemv_add_t2: kernel_rw(&gpu, &shaders::gemv_add_vec4(2, use_subgroup), 4, 1),
            k_small_group_rope_attend: kernel_rw(
                &gpu,
                &shaders::small_group_rope_attend(use_subgroup),
                3,
                1,
            ),
            k_rmsnorm_gemv_t1: kernel_rw(&gpu, &shaders::rmsnorm_gemv_t1_vec4(use_subgroup), 4, 1),
            k_rope_kv_attend_gqa_t1: kernel_rw(
                &gpu,
                &shaders::rope_kv_attend_gqa_t1(use_subgroup),
                3,
                3,
            ),
            k_gemv_t1_add: kernel_rw(&gpu, &shaders::gemv_t1_add_vec4(use_subgroup), 4, 1),
            k_silu_down_add_t1: kernel_rw(
                &gpu,
                &shaders::silu_down_add_t1_vec4(use_subgroup),
                4,
                1,
            ),
            k_split_qkv: kernel_rw(&gpu, shaders::SPLIT_QKV, 1, 3),
            k_silu_mul_packed: kernel_rw(&gpu, shaders::SILU_MUL_PACKED, 1, 1),
            k_prefill_tile: kernel(&gpu, shaders::GEMM_BF16_64X64, 3),
            k_gemm_f16w_64x64: use_f16.then(|| kernel(&gpu, shaders::GEMM_F16W_64X64, 3)),
            use_f16,
            // Large-t strategy follows the adapter class, because the two
            // kernels are bound by different things: the 64x64 tile is compute
            // bound and needs a discrete GPU's FP32 throughput, while the
            // register-window kernel is bandwidth bound and wins on integrated
            // ones (measured: tile is 2x faster on a P104, 1.6x slower on an
            // Intel UHD). `MING_PREFILL=base` forces the window kernel.
            prefill_tiled: match std::env::var("MING_PREFILL").ok().as_deref() {
                Some("base") => false,
                Some("tile") => true,
                _ => gpu.device_type == wgpu::DeviceType::DiscreteGpu || gpu.backend == "metal",
            },
            k_rope: kernel(&gpu, shaders::ROPE, 2),
            k_attend: kernel(&gpu, &attend_wgsl, 3),
            k_attend_simple: kernel(&gpu, shaders::ATTEND_SIMPLE, 3),
            cpu_attend: gpu.device_type == wgpu::DeviceType::Cpu,
            k_kv_write: kernel(&gpu, shaders::KV_WRITE, 1),
            k_silu: kernel(&gpu, shaders::SILU_MUL, 2),
            k_gelu: kernel(&gpu, shaders::GELU_TANH, 1),
            k_gelu_stable: kernel(&gpu, shaders::GELU_TANH_STABLE, 1),
            cpu_ops: gpu.device_type == wgpu::DeviceType::Cpu,
            k_add: kernel(&gpu, shaders::ADD, 2),
            k_pack3: kernel(&gpu, shaders::PACK3, 3),
            k_pack6: kernel(&gpu, shaders::PACK6, 4),
            k_linear_upsample: kernel(&gpu, shaders::LINEAR_UPSAMPLE, 1),
            k_pack_cls_rows: kernel(&gpu, shaders::PACK_CLS_ROWS, 2),
            k_extract_strided_rows: kernel(&gpu, shaders::EXTRACT_STRIDED_ROWS, 1),
            k_pack_agg_batch: kernel(&gpu, shaders::PACK_AGG_BATCH, 2),
            k_cfm: kernel(&gpu, shaders::CFM_STEP, 3),
            gpu,
        }
    }

    /// y = rmsnorm(x) * w over `rows` rows of width `dim`.
    pub fn rms(&self, x: &Buffer, w: &Buffer, rows: usize, dim: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((rows * dim * 4) as u64, "rms.y"));
        self.rms_row_offset_into(x, w, &y, rows, dim, 0);
        y
    }

    /// Non-cached RMSNorm with a source row offset; use for transient pooled
    /// scratch buffers (prefill `h` is one of those).
    #[allow(clippy::too_many_arguments)] // orthogonal shape/offset arguments
    pub fn rms_row_offset_into(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        rows: usize,
        dim: usize,
        row_offset: usize,
    ) {
        self.k_rms.run(
            &self.gpu,
            &uni4(dim as u32, RMS_EPS.to_bits(), row_offset as u32, 0),
            &[x, w],
            y,
            rows as u32,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/offset/cache arguments
    pub fn rms_row_offset_into_cached(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        rows: usize,
        dim: usize,
        row_offset: usize,
        key: u64,
    ) {
        self.k_rms.run_cached(
            &self.gpu,
            key,
            &uni4(dim as u32, RMS_EPS.to_bits(), row_offset as u32, 0),
            &[x, w],
            y,
            rows as u32,
            1,
        );
    }

    pub fn rms_two_rows(&self, x: &Buffer, w: &Buffer, dim: usize, r0: usize, r1: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((2 * dim * 4) as u64, "rms2.y"));
        self.rms_two_rows_into(x, w, &y, dim, r0, r1);
        y
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/offset arguments
    pub fn rms_two_rows_into(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        dim: usize,
        r0: usize,
        r1: usize,
    ) {
        self.k_rms_two.run(
            &self.gpu,
            &uni4(dim as u32, RMS_EPS.to_bits(), r0 as u32, r1 as u32),
            &[x, w],
            y,
            2,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/offset/cache arguments
    pub fn rms_two_rows_into_cached(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        dim: usize,
        r0: usize,
        r1: usize,
        key: u64,
    ) {
        self.k_rms_two.run_cached(
            &self.gpu,
            key,
            &uni4(dim as u32, RMS_EPS.to_bits(), r0 as u32, r1 as u32),
            &[x, w],
            y,
            2,
            1,
        );
    }

    pub fn stop_head_into(&self, z: &Buffer, w: &Buffer, b: &Buffer, out: &Buffer, dim: usize) {
        self.k_stop_head
            .run(&self.gpu, &uni1(dim as u32), &[z, w, b], out, 2, 1);
    }

    pub fn stop_head_into_cached(
        &self,
        z: &Buffer,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        dim: usize,
        key: u64,
    ) {
        self.k_stop_head
            .run_cached(&self.gpu, key, &uni1(dim as u32), &[z, w, b], out, 2, 1);
    }

    /// Whether native f16-weight kernels are enabled on this adapter.
    pub fn use_f16(&self) -> bool {
        self.use_f16
    }

    /// Which large-t (VAE decode/encode, long prefill) kernel the adapter got:
    /// the 64x64 tile on discrete GPUs, the register window elsewhere.
    pub fn large_t_tile(&self) -> bool {
        self.prefill_tiled
    }

    /// y = W x + b for `t` rows. Batches of up to 4 use the weight-reuse
    /// kernel; the DiT only ever runs 1-3 rows, which is where it matters.
    pub fn linear(&self, lin: &Lin, x: &Buffer, t: usize) -> Result<BufRef> {
        let y = BufRef::Pooled(
            self.gpu
                .alloc_scratch((t * lin.rows * 4) as u64, "linear.y"),
        );
        self.linear_into(lin, x, &y, t);
        Ok(y)
    }

    /// Six-token batch (the DiT). The vec4 kernel reads 16 B weight granules,
    /// so it needs whole 256-wide K; anything else falls back to
    /// [`Self::k_linear_v4t6`].
    fn t6_plan(&self, lin: &Lin) -> Option<(&crate::nn::Kernel, usize)> {
        if !lin.in_features.is_multiple_of(256) {
            return None;
        }
        Some((&self.k_linear_t6, 32))
    }

    /// Same dispatch as [`Self::linear_into`], but for callers that keep the
    /// activation and output buffers alive for the whole model. `x_slot` and
    /// `y_slot` must identify those buffers; the layer's own id disambiguates
    /// the weights.
    pub fn linear_into_cached(
        &self,
        lin: &Lin,
        x: &Buffer,
        y: &Buffer,
        t: usize,
        x_slot: u64,
        y_slot: u64,
    ) {
        if t == 6 {
            if let Some((k, per_wg)) = self.t6_plan(lin) {
                let key = lin.id.rotate_left(24) ^ x_slot.rotate_left(12) ^ y_slot;
                k.run_cached(
                    &self.gpu,
                    key,
                    &uni4(lin.rows as u32, (lin.in_features / 2) as u32, 6, 0),
                    &[&lin.w, x, &lin.b],
                    y,
                    lin.rows.div_ceil(per_wg) as u32,
                    1,
                );
                return;
            }
        }
        if t == 2 && lin.id != 0 {
            let key = lin.id.rotate_left(24) ^ x_slot.rotate_left(12) ^ y_slot;
            self.k_linear_t4.run_cached(
                &self.gpu,
                key,
                &uni4(lin.rows as u32, (lin.in_features / 2) as u32, 2, 0),
                &[&lin.w, x, &lin.b],
                y,
                lin.rows.div_ceil(8) as u32,
                1,
            );
            return;
        }
        if t == 1 && lin.in_features.is_multiple_of(8) && lin.rows.is_multiple_of(8) {
            let key = lin.id.rotate_left(24) ^ x_slot.rotate_left(12) ^ y_slot;
            self.k_linear_t1.run_cached(
                &self.gpu,
                key,
                &uni2(lin.rows as u32, (lin.in_features / 8) as u32),
                &[&lin.w, x, &lin.b],
                y,
                lin.rows.div_ceil(32) as u32,
                1,
            );
            return;
        }
        self.linear_into(lin, x, y, t);
    }

    /// Large-t linear. The 64x64 tile is one 2D dispatch over any rows and
    /// token count; its f32 reduction order can feed the autoregressive loop
    /// only when the smoke tests confirm the stop step is unchanged.
    pub fn linear_big(&self, lin: &Lin, x: &Buffer, t: usize) -> Result<BufRef> {
        // Weights-only f16: activations, biases and outputs stay f32. This
        // path is deliberately tested through the same entry point used by
        // the VAE decoder, so gpu_check exercises production dispatch.
        if t > 8 && lin.in_features.is_multiple_of(16) {
            if let (Some(k_f16), Some(w_f16)) = (&self.k_gemm_f16w_64x64, &lin.w_f16) {
                if std::env::var("MING_PREFILL").ok().as_deref() != Some("base") {
                    let y = BufRef::Pooled(
                        self.gpu
                            .alloc_scratch((t * lin.rows * 4) as u64, "linear.f16w.y"),
                    );
                    k_f16.run(
                        &self.gpu,
                        &uni4(lin.rows as u32, lin.in_features as u32, t as u32, 0),
                        &[w_f16, x, &lin.b],
                        &y,
                        lin.rows.div_ceil(64) as u32,
                        t.div_ceil(64) as u32,
                    );
                    return Ok(y);
                }
            }
        }
        if t > 8 && self.prefill_tiled && lin.in_features.is_multiple_of(16) {
            let y = BufRef::Pooled(
                self.gpu
                    .alloc_scratch((t * lin.rows * 4) as u64, "linear.y"),
            );
            self.k_prefill_tile.run(
                &self.gpu,
                &uni4(
                    lin.rows as u32,
                    lin.in_features as u32,
                    t as u32,
                    (lin.in_features / 8) as u32,
                ),
                &[&lin.w, x, &lin.b],
                &y,
                lin.rows.div_ceil(64) as u32,
                t.div_ceil(64) as u32,
            );
            return Ok(y);
        }
        self.linear(lin, x, t)
    }

    pub fn linear_into(&self, lin: &Lin, x: &Buffer, y: &Buffer, t: usize) {
        // t > 8 (VAE decode/encode, long prefill): walk the batch in windows of
        // 12 tokens instead of 6. Same micro-kernel and register blocking, but
        // each weight read feeds twice as many tokens -- this halves the weight
        // traffic of the VAE decoder (t=252: 42 passes -> 21) without the
        // shared-memory transpose the tiled kernel needs.
        if t > 8 && lin.in_features.is_multiple_of(128) {
            let per_wg = 32;
            let mut tok0 = 0usize;
            while tok0 < t {
                let n = (t - tok0).min(12);
                self.k_linear_t12win.run(
                    &self.gpu,
                    &uni4(
                        lin.rows as u32,
                        (lin.in_features / 2) as u32,
                        n as u32,
                        tok0 as u32,
                    ),
                    &[&lin.w, x, &lin.b],
                    y,
                    lin.rows.div_ceil(per_wg) as u32,
                    1,
                );
                tok0 += n;
            }
            return;
        }
        // Long prompts / VAE batch are handled by the tiled path above; odd
        // shapes fall through to the generic kernel below.
        if t == 6 {
            if let Some((k, per_wg)) = self.t6_plan(lin) {
                k.run(
                    &self.gpu,
                    &uni4(lin.rows as u32, (lin.in_features / 2) as u32, 6, 0),
                    &[&lin.w, x, &lin.b],
                    y,
                    lin.rows.div_ceil(per_wg) as u32,
                    1,
                );
                return;
            }
        }
        // Six-token DiT batch: vec4 weight loads, six accumulator groups.
        if t == 6 && lin.in_features.is_multiple_of(8) && lin.rows.is_multiple_of(8) {
            self.k_linear_v4t6.run(
                &self.gpu,
                &uni2(lin.rows as u32, (lin.in_features / 8) as u32),
                &[&lin.w, x, &lin.b],
                y,
                (lin.rows / 8) as u32,
                1,
            );
            return;
        }
        // Single-token decode: vec4 (16 B) weight loads instead of one u32.
        if t == 1 && lin.in_features.is_multiple_of(8) && lin.rows.is_multiple_of(8) {
            self.k_linear_t1.run(
                &self.gpu,
                &uni2(lin.rows as u32, (lin.in_features / 8) as u32),
                &[&lin.w, x, &lin.b],
                y,
                lin.rows.div_ceil(32) as u32,
                1,
            );
            return;
        }
        let kt = if t <= 4 {
            Some(&self.k_linear_t4)
        } else if t <= 8 {
            Some(&self.k_linear_t8)
        } else {
            None
        };
        if let Some(k) = kt {
            k.run(
                &self.gpu,
                &uni4(lin.rows as u32, (lin.in_features / 2) as u32, t as u32, 0),
                &[&lin.w, x, &lin.b],
                y,
                lin.rows.div_ceil(8) as u32,
                1,
            );
        } else {
            self.k_linear.run(
                &self.gpu,
                &uni2(lin.rows as u32, (lin.in_features / 2) as u32),
                &[&lin.w, x, &lin.b],
                y,
                lin.rows.div_ceil(8) as u32,
                t as u32,
            );
        }
    }

    pub fn rms_into_cached(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        rows: usize,
        dim: usize,
        key: u64,
    ) {
        self.rms_row_offset_into_cached(x, w, y, rows, dim, 0, key);
    }

    pub fn add(&self, a: &Buffer, b: &Buffer, n: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((n * 4) as u64, "add.y"));
        self.add_into(a, b, &y, n);
        y
    }

    pub fn add_into(&self, a: &Buffer, b: &Buffer, y: &Buffer, n: usize) {
        self.k_add.run(
            &self.gpu,
            &uni1(n as u32),
            &[a, b],
            y,
            n.div_ceil(256) as u32,
            1,
        );
    }

    pub fn add_into_cached(&self, a: &Buffer, b: &Buffer, y: &Buffer, n: usize, key: u64) {
        self.k_add.run_cached(
            &self.gpu,
            key,
            &uni1(n as u32),
            &[a, b],
            y,
            n.div_ceil(256) as u32,
            1,
        );
    }

    pub fn silu_mul(&self, g: &Buffer, u: &Buffer, n: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((n * 4) as u64, "silu.y"));
        self.k_silu.run(
            &self.gpu,
            &uni1(n as u32),
            &[g, u],
            &y,
            n.div_ceil(256) as u32,
            1,
        );
        y
    }

    pub fn silu_mul_into_cached(&self, g: &Buffer, u: &Buffer, y: &Buffer, n: usize, key: u64) {
        self.k_silu.run_cached(
            &self.gpu,
            key,
            &uni1(n as u32),
            &[g, u],
            y,
            n.div_ceil(256) as u32,
            1,
        );
    }

    pub fn gelu(&self, x: &Buffer, n: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((n * 4) as u64, "gelu.y"));
        self.gelu_into(x, &y, n);
        y
    }

    /// Force the overflow-free GELU variant (used by `gpu_check`).
    pub fn gelu_stable_for_check(&self, x: &Buffer, n: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((n * 4) as u64, "gelu.stable.y"));
        self.k_gelu_stable.run(
            &self.gpu,
            &uni1(n as u32),
            &[x],
            &y,
            n.div_ceil(256) as u32,
            1,
        );
        y
    }

    pub fn gelu_into(&self, x: &Buffer, y: &Buffer, n: usize) {
        let k = if self.cpu_ops {
            &self.k_gelu_stable
        } else {
            &self.k_gelu
        };
        k.run(
            &self.gpu,
            &uni1(n as u32),
            &[x],
            y,
            n.div_ceil(256) as u32,
            1,
        );
    }

    pub fn gelu_into_cached(&self, x: &Buffer, y: &Buffer, n: usize, key: u64) {
        let k = if self.cpu_ops {
            &self.k_gelu_stable
        } else {
            &self.k_gelu
        };
        k.run_cached(
            &self.gpu,
            key,
            &uni1(n as u32),
            &[x],
            y,
            n.div_ceil(256) as u32,
            1,
        );
    }

    /// Rotary embedding, in place. interleaved: 0 = Qwen2 rotate-half,
    /// 1 = x_transformers GPT-J style.
    pub fn rope(
        &self,
        tables: &RopeTables,
        buf: &Buffer,
        n_heads: usize,
        interleaved: u32,
        pos_base: usize,
        tokens: usize,
    ) {
        self.rope_rows(tables, buf, n_heads, interleaved, pos_base, tokens, 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_cached(
        &self,
        key: u64,
        tables: &RopeTables,
        buf: &Buffer,
        n_heads: usize,
        interleaved: u32,
        pos_base: usize,
        tokens: usize,
        row_base: usize,
    ) {
        let mut u = [0u8; 16];
        u[0..4].copy_from_slice(&(n_heads as u32).to_le_bytes());
        u[4..8].copy_from_slice(&(pos_base as u32).to_le_bytes());
        u[8..12].copy_from_slice(&interleaved.to_le_bytes());
        u[12..16].copy_from_slice(&(row_base as u32).to_le_bytes());
        self.k_rope.run_cached(
            &self.gpu,
            key,
            &u,
            &[&tables.cos, &tables.sin],
            buf,
            tokens as u32,
            1,
        );
    }

    /// Same rotation, but written to rows `row_base .. row_base + tokens`, with
    /// positions still starting at `pos_base`. Batched branches need this: the
    /// null branch sits at rows 3..6 but must rotate with positions 0..3.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_rows(
        &self,
        tables: &RopeTables,
        buf: &Buffer,
        n_heads: usize,
        interleaved: u32,
        pos_base: usize,
        tokens: usize,
        row_base: usize,
    ) {
        let mut u = [0u8; 16];
        u[0..4].copy_from_slice(&(n_heads as u32).to_le_bytes());
        u[4..8].copy_from_slice(&(pos_base as u32).to_le_bytes());
        u[8..12].copy_from_slice(&interleaved.to_le_bytes());
        u[12..16].copy_from_slice(&(row_base as u32).to_le_bytes());
        self.k_rope.run(
            &self.gpu,
            &u,
            &[&tables.cos, &tables.sin],
            buf,
            tokens as u32,
            1,
        );
    }

    /// Copy `tokens` rows of an activation into a head-major KV cache.
    pub fn kv_write(
        &self,
        src: &Buffer,
        cache: &Buffer,
        tokens: usize,
        pos_base: usize,
        cap: usize,
        n_kv: usize,
    ) {
        let mut u = [0u8; 16];
        u[0..4].copy_from_slice(&(pos_base as u32).to_le_bytes());
        u[4..8].copy_from_slice(&(cap as u32).to_le_bytes());
        u[8..12].copy_from_slice(&(n_kv as u32).to_le_bytes());
        self.k_kv_write
            .run(&self.gpu, &u, &[src], cache, tokens as u32, 1);
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
    pub fn kv_write_cached(
        &self,
        key: u64,
        src: &Buffer,
        cache: &Buffer,
        tokens: usize,
        pos_base: usize,
        cap: usize,
        n_kv: usize,
    ) {
        let mut u = [0u8; 16];
        u[0..4].copy_from_slice(&(pos_base as u32).to_le_bytes());
        u[4..8].copy_from_slice(&(cap as u32).to_le_bytes());
        u[8..12].copy_from_slice(&(n_kv as u32).to_le_bytes());
        self.k_kv_write
            .run_cached(&self.gpu, key, &u, &[src], cache, tokens as u32, 1);
    }

    fn attend_uniform(p: &AttendParams) -> [u8; 48] {
        let mut u = [0u8; 48];
        u[0..4].copy_from_slice(&(p.t_q as u32).to_le_bytes());
        u[4..8].copy_from_slice(&(p.q_pos_base as u32).to_le_bytes());
        u[8..12].copy_from_slice(&(p.heads_per_kv as u32).to_le_bytes());
        u[12..16].copy_from_slice(&p.scale.to_le_bytes());
        u[16..20].copy_from_slice(&(p.full as u32).to_le_bytes());
        u[20..24].copy_from_slice(&(p.qpos_max as u32).to_le_bytes());
        u[24..28].copy_from_slice(&(p.stride as u32).to_le_bytes());
        u[28..32].copy_from_slice(&(p.window as u32).to_le_bytes());
        u[32..36].copy_from_slice(&(p.cap as u32).to_le_bytes());
        u[36..40].copy_from_slice(&(p.group as u32).to_le_bytes());
        u
    }

    /// Software adapters get the reduction-free variant (see ATTEND_SIMPLE).
    fn attend_kernel(&self) -> &crate::nn::Kernel {
        if self.cpu_attend {
            &self.k_attend_simple
        } else {
            &self.k_attend
        }
    }

    pub fn attend(
        &self,
        p: &AttendParams,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        n_q_heads: usize,
    ) -> BufRef {
        let y = BufRef::Pooled(
            self.gpu
                .alloc_scratch((p.t_q * p.stride * 4) as u64, "attn.y"),
        );
        self.attend_into(p, q, kc, vc, &y, n_q_heads);
        y
    }

    pub fn attend_into(
        &self,
        p: &AttendParams,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        y: &Buffer,
        n_q_heads: usize,
    ) {
        let u = Self::attend_uniform(p);
        self.attend_kernel().run(
            &self.gpu,
            &u,
            &[q, kc, vc],
            y,
            n_q_heads as u32,
            p.t_q as u32,
        );
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
    pub fn attend_into_cached(
        &self,
        p: &AttendParams,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        y: &Buffer,
        n_q_heads: usize,
        key: u64,
    ) {
        let u = Self::attend_uniform(p);
        self.attend_kernel().run_cached(
            &self.gpu,
            key,
            &u,
            &[q, kc, vc],
            y,
            n_q_heads as u32,
            p.t_q as u32,
        );
    }

    pub fn pack3_into(
        &self,
        a: &Buffer,
        b: &Buffer,
        c: &Buffer,
        y: &Buffer,
        dim: usize,
        rows: usize,
    ) {
        self.k_pack3.run(
            &self.gpu,
            &uni1(dim as u32),
            &[a, b, c],
            y,
            (rows * dim).div_ceil(256) as u32,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)] // three row sources plus shape/cache arguments
    pub fn pack3_into_cached(
        &self,
        a: &Buffer,
        b: &Buffer,
        c: &Buffer,
        y: &Buffer,
        dim: usize,
        rows: usize,
        key: u64,
    ) {
        self.k_pack3.run_cached(
            &self.gpu,
            key,
            &uni1(dim as u32),
            &[a, b, c],
            y,
            (rows * dim).div_ceil(256) as u32,
            1,
        );
    }

    pub fn pack6_into(
        &self,
        y_cond: &Buffer,
        x_hist: &Buffer,
        x_now: &Buffer,
        y_null: &Buffer,
        y: &Buffer,
        dim: usize,
    ) {
        self.pack6_into_cached(y_cond, x_hist, x_now, y_null, y, dim, 0);
    }

    #[allow(clippy::too_many_arguments)] // four row sources plus shape/cache arguments
    pub fn pack6_into_cached(
        &self,
        y_cond: &Buffer,
        x_hist: &Buffer,
        x_now: &Buffer,
        y_null: &Buffer,
        y: &Buffer,
        dim: usize,
        key: u64,
    ) {
        let rows = 6;
        self.k_pack6.run_cached(
            &self.gpu,
            key,
            &uni1(dim as u32),
            &[y_cond, x_hist, x_now, y_null],
            y,
            (rows * dim).div_ceil(256) as u32,
            1,
        );
    }

    /// Linear interpolation of [t_in, ch] to [t_in * scale, ch], all on device.
    pub fn linear_upsample(&self, x: &Buffer, t_in: usize, ch: usize, scale: usize) -> BufRef {
        let t_out = t_in * scale;
        let total = t_out * ch;
        let y = BufRef::Pooled(self.gpu.alloc_scratch((total * 4) as u64, "upsample.y"));
        self.k_linear_upsample.run(
            &self.gpu,
            &uni4(t_in as u32, ch as u32, scale as u32, 0),
            &[x],
            &y,
            total.div_ceil(256) as u32,
            1,
        );
        y
    }

    /// Assemble [p_count * (patch + 1), dim] from frame rows + broadcast cls.
    pub fn pack_cls_rows(
        &self,
        h: &Buffer,
        cls: &Buffer,
        t_frames: usize,
        p_count: usize,
        dim: usize,
        patch: usize,
    ) -> BufRef {
        let total = p_count * (patch + 1) * dim;
        let y = BufRef::Pooled(self.gpu.alloc_scratch((total * 4) as u64, "cls.seq.y"));
        self.k_pack_cls_rows.run(
            &self.gpu,
            &uni4(t_frames as u32, p_count as u32, dim as u32, patch as u32),
            &[h, cls],
            &y,
            total.div_ceil(256) as u32,
            1,
        );
        y
    }

    /// Extract strided rows `x[r * stride + offset, :]` into a compact buffer.
    pub fn extract_strided_rows(
        &self,
        x: &Buffer,
        count: usize,
        dim: usize,
        stride: usize,
        offset: usize,
    ) -> BufRef {
        let total = count * dim;
        let y = BufRef::Pooled(self.gpu.alloc_scratch((total * 4) as u64, "strided.y"));
        self.k_extract_strided_rows.run(
            &self.gpu,
            &uni4(count as u32, dim as u32, stride as u32, offset as u32),
            &[x],
            &y,
            total.div_ceil(256) as u32,
            1,
        );
        y
    }

    /// Pack [word, x[0], word, x[1], ...] for the batched aggregator.
    pub fn pack_agg_batch(&self, word: &Buffer, x: &Buffer, n: usize, dim: usize) -> BufRef {
        let total = 2 * n * dim;
        let y = BufRef::Pooled(self.gpu.alloc_scratch((total * 4) as u64, "agg.batch.seq"));
        self.k_pack_agg_batch.run(
            &self.gpu,
            &uni2(n as u32, dim as u32),
            &[word, x],
            &y,
            total.div_ceil(256) as u32,
            1,
        );
        y
    }

    /// One CFM Euler step, on device: y += (pred + (pred-null)*cfg)*dt + k*sde.
    /// `off` / `off_null` locate the two predictions inside their buffers (the
    /// batched path keeps both in one).
    pub fn cfm_step(&self, p: &CfmStep<'_>) {
        let mut u = [0u8; 32];
        u[0..4].copy_from_slice(&(p.n as u32).to_le_bytes());
        u[4..8].copy_from_slice(&p.dt.to_le_bytes());
        u[8..12].copy_from_slice(&p.cfg.to_le_bytes());
        u[12..16].copy_from_slice(&p.k.to_le_bytes());
        u[16..20].copy_from_slice(&(p.off as u32).to_le_bytes());
        u[20..24].copy_from_slice(&(p.off_null as u32).to_le_bytes());
        u[24..28].copy_from_slice(&(p.sde_off as u32).to_le_bytes());
        self.k_cfm.run(
            &self.gpu,
            &u,
            &[p.pred, p.null, p.sde],
            p.y,
            p.n.div_ceil(256) as u32,
            1,
        );
    }

    /// Fused RMSNorm + batched GEMV for DiT/Agg blocks. `w` is a packed
    /// `[q, k, v]` or `[ff_in]` layer; `nw` is the matching norm weight.
    #[allow(clippy::too_many_arguments)] // shape/cache arguments are orthogonal
    pub fn rmsnorm_gemv_into(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        tok: usize,
        in_features: usize,
    ) {
        self.rmsnorm_gemv_into_impl(x, nw, w, y, tok, in_features, false, false, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_into_cached(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        tok: usize,
        in_features: usize,
        key: u64,
    ) {
        self.rmsnorm_gemv_into_impl(x, nw, w, y, tok, in_features, false, true, Some(key));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_gelu_into(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        tok: usize,
        in_features: usize,
    ) {
        self.rmsnorm_gemv_into_impl(x, nw, w, y, tok, in_features, true, false, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_gelu_into_cached(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        tok: usize,
        in_features: usize,
        key: u64,
    ) {
        self.rmsnorm_gemv_into_impl(x, nw, w, y, tok, in_features, true, true, Some(key));
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_gemv_into_impl(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        tok: usize,
        in_features: usize,
        gelu: bool,
        cached: bool,
        key: Option<u64>,
    ) {
        let k = if gelu {
            match tok {
                2 => &self.k_rmsnorm_gemv_t2_gelu,
                6 => &self.k_rmsnorm_gemv_t6_gelu,
                _ => panic!("fused rmsnorm GEMV supports t=2 or t=6, got {tok}"),
            }
        } else {
            match tok {
                2 => &self.k_rmsnorm_gemv_t2,
                6 => &self.k_rmsnorm_gemv_t6,
                _ => panic!("fused rmsnorm GEMV supports t=2 or t=6, got {tok}"),
            }
        };
        let u = uni4(
            w.rows as u32,
            (in_features / 8) as u32,
            RMS_EPS.to_bits(),
            0,
        );
        let ro = [&w.w, x, nw, &w.b];
        let wgs = w.rows.div_ceil(32) as u32;
        if cached {
            k.run_cached(&self.gpu, key.unwrap(), &u, &ro, y, wgs, 1);
        } else {
            k.run(&self.gpu, &u, &ro, y, wgs, 1);
        }
    }

    /// Force the overflow-free fused GELU variant (used by `gpu_check`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_gelu_stable_into(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        tok: usize,
        in_features: usize,
    ) {
        let k = match tok {
            2 => &self.k_rmsnorm_gemv_t2_gelu_stable,
            6 => &self.k_rmsnorm_gemv_t6_gelu_stable,
            _ => panic!("fused rmsnorm GEMV supports t=2 or t=6, got {tok}"),
        };
        k.run(
            &self.gpu,
            &uni4(
                w.rows as u32,
                (in_features / 8) as u32,
                RMS_EPS.to_bits(),
                0,
            ),
            &[&w.w, x, nw, &w.b],
            y,
            w.rows.div_ceil(32) as u32,
            1,
        );
    }

    /// Fused GEMV + residual add for DiT/Agg blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_add_into(
        &self,
        x: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        tok: usize,
        in_features: usize,
    ) {
        self.gemv_add_into_impl(x, w, res, y, tok, in_features, false, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_add_into_cached(
        &self,
        x: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        tok: usize,
        in_features: usize,
        key: u64,
    ) {
        self.gemv_add_into_impl(x, w, res, y, tok, in_features, true, Some(key));
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_add_into_impl(
        &self,
        x: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        tok: usize,
        in_features: usize,
        cached: bool,
        key: Option<u64>,
    ) {
        let k = match tok {
            2 => &self.k_gemv_add_t2,
            6 => &self.k_gemv_add_t6,
            _ => panic!("fused GEMV-add supports t=2 or t=6, got {tok}"),
        };
        let u = uni2(w.rows as u32, (in_features / 8) as u32);
        let ro = [&w.w, x, &w.b, res];
        let wgs = w.rows.div_ceil(16) as u32;
        if cached {
            k.run_cached(&self.gpu, key.unwrap(), &u, &ro, y, wgs, 1);
        } else {
            k.run(&self.gpu, &u, &ro, y, wgs, 1);
        }
    }

    /// Fused grouped RoPE + attention, no KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn small_group_rope_attend_into(
        &self,
        qkv: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        attn: &Buffer,
        tok: usize,
        group: usize,
        n_heads: usize,
    ) {
        self.small_group_rope_attend_into_impl(qkv, cos, sin, attn, tok, group, n_heads, false, 0);
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
    pub fn small_group_rope_attend_into_cached(
        &self,
        qkv: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        attn: &Buffer,
        tok: usize,
        group: usize,
        n_heads: usize,
        key: u64,
    ) {
        self.small_group_rope_attend_into_impl(qkv, cos, sin, attn, tok, group, n_heads, true, key);
    }

    #[allow(clippy::too_many_arguments)]
    fn small_group_rope_attend_into_impl(
        &self,
        qkv: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        attn: &Buffer,
        tok: usize,
        group: usize,
        n_heads: usize,
        cached: bool,
        key: u64,
    ) {
        let u = uni4(
            group as u32,
            n_heads as u32,
            (64f32).sqrt().recip().to_bits(),
            0,
        );
        let ro = [qkv, cos, sin];
        if cached {
            self.k_small_group_rope_attend.run_cached(
                &self.gpu,
                key,
                &u,
                &ro,
                attn,
                n_heads as u32,
                tok as u32,
            );
        } else {
            self.k_small_group_rope_attend.run(
                &self.gpu,
                &u,
                &ro,
                attn,
                n_heads as u32,
                tok as u32,
            );
        }
    }

    pub fn cfm_step_cached(&self, p: &CfmStep<'_>, key: u64) {
        let mut u = [0u8; 32];
        u[0..4].copy_from_slice(&(p.n as u32).to_le_bytes());
        u[4..8].copy_from_slice(&p.dt.to_le_bytes());
        u[8..12].copy_from_slice(&p.cfg.to_le_bytes());
        u[12..16].copy_from_slice(&p.k.to_le_bytes());
        u[16..20].copy_from_slice(&(p.off as u32).to_le_bytes());
        u[20..24].copy_from_slice(&(p.off_null as u32).to_le_bytes());
        u[24..28].copy_from_slice(&(p.sde_off as u32).to_le_bytes());
        self.k_cfm.run_cached(
            &self.gpu,
            key,
            &u,
            &[p.pred, p.null, p.sde],
            p.y,
            p.n.div_ceil(256) as u32,
            1,
        );
    }

    /// Copy a latent patch into the ring buffer and the history buffer in one
    /// dispatch. `lat` is read-only; ring and history are both read_write.
    pub fn append_latent_and_hist(
        &self,
        lat: &Buffer,
        ring: &Buffer,
        hist: &Buffer,
        step: usize,
        dim: usize,
    ) {
        self.k_append.run_rw(
            &self.gpu,
            &uni2(step as u32, dim as u32),
            &[lat],
            &[ring, hist],
            dim.div_ceil(64) as u32,
            1,
        );
    }

    pub fn append_latent_and_hist_cached(
        &self,
        lat: &Buffer,
        ring: &Buffer,
        hist: &Buffer,
        step: usize,
        dim: usize,
        key: u64,
    ) {
        self.k_append.run_cached_rw(
            &self.gpu,
            key,
            &uni2(step as u32, dim as u32),
            &[lat],
            &[ring, hist],
            dim.div_ceil(64) as u32,
            1,
        );
    }

    /// Stage 2C: fused RMSNorm + single-token BF16 GEMV (qkv or gate_up).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_t1_into(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        in_features: usize,
    ) {
        self.rmsnorm_gemv_t1_impl(x, nw, w, y, in_features, false, 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_t1_into_cached(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        in_features: usize,
        key: u64,
    ) {
        self.rmsnorm_gemv_t1_impl(x, nw, w, y, in_features, true, key);
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_gemv_t1_impl(
        &self,
        x: &Buffer,
        nw: &Buffer,
        w: &Lin,
        y: &Buffer,
        in_features: usize,
        cached: bool,
        key: u64,
    ) {
        let u = uni4(
            w.rows as u32,
            (in_features / 8) as u32,
            RMS_EPS.to_bits(),
            0,
        );
        let ro = [&w.w, x, nw, &w.b];
        let wgs = w.rows.div_ceil(32) as u32;
        if cached {
            self.k_rmsnorm_gemv_t1
                .run_cached(&self.gpu, key, &u, &ro, y, wgs, 1);
        } else {
            self.k_rmsnorm_gemv_t1.run(&self.gpu, &u, &ro, y, wgs, 1);
        }
    }

    fn rope_kv_uniform(
        pos: usize,
        heads_per_kv: usize,
        q_dim: usize,
        kv_dim: usize,
        cap: usize,
    ) -> [u8; 32] {
        let mut u = [0u8; 32];
        u[0..4].copy_from_slice(&(pos as u32).to_le_bytes());
        u[4..8].copy_from_slice(&(heads_per_kv as u32).to_le_bytes());
        u[8..12].copy_from_slice(&(q_dim as u32).to_le_bytes());
        u[12..16].copy_from_slice(&(kv_dim as u32).to_le_bytes());
        u[16..20].copy_from_slice(&(cap as u32).to_le_bytes());
        u[20..24].copy_from_slice(&(1.0f32 / (64f32).sqrt()).to_le_bytes());
        u
    }

    /// Stage 2C: RoPE(Q,K), race-free KV write, and GQA attention in one dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv_attend_gqa_t1_into(
        &self,
        qkv: &Buffer,
        rope: &RopeTables,
        kc: &Buffer,
        vc: &Buffer,
        attn: &Buffer,
        pos: usize,
        q_heads: usize,
        kv_heads: usize,
        cap: usize,
    ) {
        let q_dim = q_heads * 64;
        let kv_dim = kv_heads * 64;
        let u = Self::rope_kv_uniform(pos, q_heads / kv_heads, q_dim, kv_dim, cap);
        self.k_rope_kv_attend_gqa_t1.run_rw(
            &self.gpu,
            &u,
            &[qkv, &rope.cos, &rope.sin],
            &[kc, vc, attn],
            q_heads as u32,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv_attend_gqa_t1_into_cached(
        &self,
        qkv: &Buffer,
        rope: &RopeTables,
        kc: &Buffer,
        vc: &Buffer,
        attn: &Buffer,
        pos: usize,
        q_heads: usize,
        kv_heads: usize,
        cap: usize,
        key: u64,
    ) {
        let q_dim = q_heads * 64;
        let kv_dim = kv_heads * 64;
        let u = Self::rope_kv_uniform(pos, q_heads / kv_heads, q_dim, kv_dim, cap);
        self.k_rope_kv_attend_gqa_t1.run_cached_rw(
            &self.gpu,
            key,
            &u,
            &[qkv, &rope.cos, &rope.sin],
            &[kc, vc, attn],
            q_heads as u32,
            1,
        );
    }

    /// Stage 2C: fused single-token GEMV + residual add (o_proj).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_t1_add_into(
        &self,
        x: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        in_features: usize,
    ) {
        self.gemv_t1_add_impl(x, w, res, y, in_features, false, 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_t1_add_into_cached(
        &self,
        x: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        in_features: usize,
        key: u64,
    ) {
        self.gemv_t1_add_impl(x, w, res, y, in_features, true, key);
    }

    #[allow(clippy::too_many_arguments)] // orthogonal shape/cache arguments
    fn gemv_t1_add_impl(
        &self,
        x: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        in_features: usize,
        cached: bool,
        key: u64,
    ) {
        let u = uni2(w.rows as u32, (in_features / 8) as u32);
        let ro = [&w.w, x, &w.b, res];
        let wgs = w.rows.div_ceil(16) as u32;
        if cached {
            self.k_gemv_t1_add
                .run_cached(&self.gpu, key, &u, &ro, y, wgs, 1);
        } else {
            self.k_gemv_t1_add.run(&self.gpu, &u, &ro, y, wgs, 1);
        }
    }

    /// Stage 2C: fused SiLU(gate,up) + down projection + residual add.
    #[allow(clippy::too_many_arguments)]
    pub fn silu_down_add_t1_into(
        &self,
        gu: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        in_features: usize,
    ) {
        self.silu_down_add_t1_impl(gu, w, res, y, in_features, false, 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn silu_down_add_t1_into_cached(
        &self,
        gu: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        in_features: usize,
        key: u64,
    ) {
        self.silu_down_add_t1_impl(gu, w, res, y, in_features, true, key);
    }

    #[allow(clippy::too_many_arguments)]
    fn silu_down_add_t1_impl(
        &self,
        gu: &Buffer,
        w: &Lin,
        res: &Buffer,
        y: &Buffer,
        in_features: usize,
        cached: bool,
        key: u64,
    ) {
        let u = uni2(w.rows as u32, (in_features / 8) as u32);
        let ro = [&w.w, gu, &w.b, res];
        let wgs = w.rows.div_ceil(16) as u32;
        if cached {
            self.k_silu_down_add_t1
                .run_cached(&self.gpu, key, &u, &ro, y, wgs, 1);
        } else {
            self.k_silu_down_add_t1.run(&self.gpu, &u, &ro, y, wgs, 1);
        }
    }

    /// Split a packed `[Q | K | V]` prefill activation into three buffers.
    pub fn split_qkv(
        &self,
        qkv: &Buffer,
        t: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> (BufRef, BufRef, BufRef) {
        let q = BufRef::Pooled(self.gpu.alloc_scratch((t * q_dim * 4) as u64, "split.q"));
        let k = BufRef::Pooled(self.gpu.alloc_scratch((t * kv_dim * 4) as u64, "split.k"));
        let v = BufRef::Pooled(self.gpu.alloc_scratch((t * kv_dim * 4) as u64, "split.v"));
        self.k_split_qkv.run_rw(
            &self.gpu,
            &uni4(t as u32, q_dim as u32, kv_dim as u32, 0),
            &[qkv],
            &[&q, &k, &v],
            (t * (q_dim + 2 * kv_dim)).div_ceil(256) as u32,
            1,
        );
        (q, k, v)
    }

    /// SiLU(gate * up) for a packed `[gate | up]` prefill activation.
    pub fn silu_mul_packed(&self, gu: &Buffer, t: usize, ff: usize) -> BufRef {
        let y = BufRef::Pooled(self.gpu.alloc_scratch((t * ff * 4) as u64, "silu.packed.y"));
        self.k_silu_mul_packed.run(
            &self.gpu,
            &uni2(t as u32, ff as u32),
            &[gu],
            &y,
            (t * ff).div_ceil(256) as u32,
            1,
        );
        y
    }

    /// Cached single/batched SiLU(gate * up) over packed `[gate | up]` into `y`.
    pub fn silu_mul_packed_into_cached(
        &self,
        gu: &Buffer,
        y: &Buffer,
        t: usize,
        ff: usize,
        key: u64,
    ) {
        self.k_silu_mul_packed.run_cached(
            &self.gpu,
            key,
            &uni2(t as u32, ff as u32),
            &[gu],
            y,
            (t * ff).div_ceil(256) as u32,
            1,
        );
    }
}
