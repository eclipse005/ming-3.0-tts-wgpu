//! VAE audio encoder on wgpu: frame frontend + 24-layer causal Qwen2 stack +
//! patch/cls frontend + 4-layer aggregator + diagonal-gaussian parameters.
//! Same geometry as the LLM (896, GQA 14/2, rope theta 1e6) so the M1 kernel
//! family is reused directly.

// Parts of this module are exercised only by the parity tests (they read
// goldens) or kept as public API; the release binary does not call them.

use crate::gpu::{BufRef, Gpu};
use crate::ops::{AttendParams, KvCache, Lin, Ops, QwenLayer};
use crate::qwen_lm::{HEAD_DIM, HIDDEN, KV_CAP, KV_HEADS, Q_HEADS, ROPE_THETA};
use crate::weights::Weights;
use anyhow::Result;
use std::cell::RefCell;
use std::rc::Rc;
use wgpu::Buffer;

const IN_DIM: usize = 882;
const HOP: usize = 882;
const ENC_LAYERS: usize = 24;
const AGG_LAYERS: usize = 4;
const PATCH: usize = 4;

pub struct VaeEncoder {
    gpu: Gpu,
    fc1: Lin,
    fc2: Lin,
    enc: Vec<QwenLayer>,
    agg: Vec<QwenLayer>,
    cls: Buffer,
    fc3: Lin,
    enc_norm: Buffer,
    agg_norm: Buffer,
    kv: RefCell<KvCache>,
    ops: Rc<Ops>,
}

impl VaeEncoder {
    pub fn load(gpu: Gpu, ops: Rc<Ops>, w: &Weights) -> Result<Self> {
        let p = |name: &str| w.get(name);
        let lin = |base: &str, rows: usize, inf: usize| -> Result<Lin> {
            Lin::load(&gpu, w, base, rows, inf)
        };
        let qlayer = |base: &str| -> Result<QwenLayer> {
            Ok(QwenLayer {
                qkv: Lin::load_concat(
                    &gpu,
                    w,
                    &[
                        (&format!("{base}.self_attn.q_proj"), HIDDEN),
                        (&format!("{base}.self_attn.k_proj"), KV_HEADS * HEAD_DIM),
                        (&format!("{base}.self_attn.v_proj"), KV_HEADS * HEAD_DIM),
                    ],
                    HIDDEN,
                )?,
                o: lin(&format!("{base}.self_attn.o_proj"), HIDDEN, HIDDEN)?,
                gate_up: Lin::load_concat(
                    &gpu,
                    w,
                    &[
                        (&format!("{base}.mlp.gate_proj"), 4864),
                        (&format!("{base}.mlp.up_proj"), 4864),
                    ],
                    HIDDEN,
                )?,
                down: lin(&format!("{base}.mlp.down_proj"), HIDDEN, 4864)?,
                n1: gpu.upload_f32(&p(&format!("{base}.input_layernorm.weight"))?.to_f32()?, "n1"),
                n2: gpu.upload_f32(&p(&format!("{base}.post_attention_layernorm.weight"))?.to_f32()?, "n2"),
            })
        };
        let enc = (0..ENC_LAYERS)
            .map(|i| qlayer(&format!("audio.encoder.encoder.layers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let agg = (0..AGG_LAYERS)
            .map(|i| qlayer(&format!("audio.encoder.aggregator.layers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let kv = RefCell::new(KvCache::new(&gpu, KV_HEADS, HEAD_DIM, ROPE_THETA, KV_CAP));
        Ok(Self {
            fc1: lin("audio.encoder.fc1", HIDDEN, IN_DIM)?,
            fc2: lin("audio.encoder.fc2", HIDDEN, HIDDEN)?,
            enc,
            agg,
            cls: gpu.upload_f32(&p("audio.encoder.cls_embed")?.to_f32()?, "cls"),
            enc_norm: gpu.upload_f32(&p("audio.encoder.encoder.norm.weight")?.to_f32()?, "enorm"),
            agg_norm: gpu.upload_f32(&p("audio.encoder.aggregator.norm.weight")?.to_f32()?, "agnorm"),
            fc3: lin("audio.encoder.fc3", 128, HIDDEN)?,
            kv,
            ops,
            gpu,
        })
    }

    fn rms(&self, x: &Buffer, w: &Buffer, rows: usize) -> BufRef {
        self.ops.rms(x, w, rows, HIDDEN)
    }

    fn mrow(&self, lin: &Lin, x: &Buffer, t: usize) -> Result<BufRef> {
        self.ops.linear_big(lin, x, t)
    }

    fn add(&self, a: &Buffer, b: &Buffer, n: usize) -> BufRef {
        self.ops.add(a, b, n)
    }

    /// Causal Qwen2 stack over `t` tokens at positions 0..t.
    fn stack(&self, layers: &[QwenLayer], x: BufRef, t: usize) -> Result<BufRef> {
        let mut h = x;
        let mut kv = self.kv.borrow_mut();
        kv.ensure(&self.gpu, KV_HEADS, HEAD_DIM, ROPE_THETA, t, KV_CAP);
        let cap = kv.cap;
        for layer in layers {
            let a = self.rms(&h, &layer.n1, t);
            let qkv = self.mrow(&layer.qkv, &a, t)?;
            let (q, k, v) = self.ops.split_qkv(&qkv, t, HIDDEN, KV_HEADS * HEAD_DIM);
            // Qwen2 rotate-half; the audio encoder runs causal + a 64-token window
            self.ops.rope(&kv.rope, &q, Q_HEADS, 0, 0, t);
            self.ops.rope(&kv.rope, &k, KV_HEADS, 0, 0, t);
            let kc = &kv.k;
            let vc = &kv.v;
            self.ops.kv_write(&k, kc, t, 0, cap, KV_HEADS);
            self.ops.kv_write(&v, vc, t, 0, cap, KV_HEADS);
            let attn = self.ops.attend(
                &AttendParams::causal(t, 0, Q_HEADS / KV_HEADS, HEAD_DIM, HIDDEN, cap)
                    .with_window(64),
                &q,
                kc,
                vc,
                Q_HEADS,
            );
            let o = self.mrow(&layer.o, &attn, t)?;
            h = self.add(&h, &o, t * HIDDEN);
            let a2 = self.rms(&h, &layer.n2, t);
            let gu = self.mrow(&layer.gate_up, &a2, t)?;
            let sil = self.ops.silu_mul_packed(&gu, t, 4864);
            let d = self.mrow(&layer.down, &sil, t)?;
            h = self.add(&h, &d, t * HIDDEN);
        }
        Ok(h)
    }

    /// waveform -> (mean, std) gaussian parameters, shape [T_patch, 64] each.
    pub fn encode_params(&self, waveform: &[f32]) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        let n = waveform.len();
        let t_frames = n.div_ceil(HOP);
        let mut frames = vec![0f32; t_frames * IN_DIM];
        for t in 0..t_frames {
            let start = t * HOP;
            let end = (start + IN_DIM).min(n);
            frames[t * IN_DIM..t * IN_DIM + (end - start)]
                .copy_from_slice(&waveform[start..end]);
        }
        let x = self.gpu.upload_f32(&frames, "v.frames");
        let e1 = self.mrow(&self.fc1, &x, t_frames)?;
        let e2 = self.mrow(&self.fc2, &e1, t_frames)?;
        let h_raw = self.stack(&self.enc, e2, t_frames)?;
        let h = self.rms(&h_raw, &self.enc_norm, t_frames);

        // patch + cls frontend: [p_count * (PATCH + 1), HIDDEN], all on device.
        let p_count = t_frames.div_ceil(PATCH);
        let seq_buf = self.ops.pack_cls_rows(&h, &self.cls, t_frames, p_count, HIDDEN, PATCH);
        let a_raw = self.stack(&self.agg, seq_buf, p_count * (PATCH + 1))?;
        let a = self.rms(&a_raw, &self.agg_norm, p_count * (PATCH + 1));
        let cr = self.ops.extract_strided_rows(&a, p_count, HIDDEN, PATCH + 1, PATCH);
        let out = self.mrow(&self.fc3, &cr, p_count)?;
        let flat = self.gpu.read_f32(&out, p_count * 128)?;
        // diffusers OobleckDiagonalGaussianDistribution: mean = chunk 0,
        // std = softplus(chunk 1) + 1e-4 -- NOT exp(0.5 * logvar).
        // PyTorch softplus switches to the identity above threshold = 20.
        let mut mean = vec![0f32; p_count * 64];
        let mut std = vec![0f32; p_count * 64];
        for i in 0..p_count * 64 {
            let row = i / 64;
            let ch = i % 64;
            mean[i] = flat[row * 128 + ch];
            let scale = flat[row * 128 + 64 + ch];
            let sp = if scale > 20.0 { scale } else { (scale.exp() + 1.0).ln() };
            std[i] = sp + 1e-4;
        }
        Ok((mean, std, p_count))
    }
}

