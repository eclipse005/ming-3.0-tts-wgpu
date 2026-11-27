//! Shared CPU reference and buffers for the Stage 2B fused-kernel checks.
//! Kept in a separate module so `gpu_check` and `tests/gpu_ops` exercise the
//! exact same arithmetic rather than two drifting copies.

use ming_tts_wgpu::gpu::Gpu;
use ming_tts_wgpu::ops::Lin;

fn bf16_f32(bytes: &[u8], i: usize) -> f32 {
    let bits = (bytes[2 * i] as u32) | ((bytes[2 * i + 1] as u32) << 8);
    f32::from_bits(bits << 16)
}

/// Reference for `rmsnorm_gemv_vec4` (including the bias-first epilogue).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_gemv_cpu(
    x: &[f32],
    w: &[u8],
    nw: &[f32],
    b: &[f32],
    rows: usize,
    k: usize,
    tok: usize,
    gelu: bool,
    stable: bool,
) -> Vec<f32> {
    let mut y = vec![0.0; tok * rows];
    let scales: Vec<f32> = (0..tok)
        .map(|t| {
            let ss = x[t * k..(t + 1) * k].iter().map(|v| v * v).sum::<f32>() / k as f32;
            1.0 / (ss + 1e-6).sqrt()
        })
        .collect();
    for t in 0..tok {
        for r in 0..rows {
            let mut s = b[r];
            for i in 0..k {
                let xv = x[t * k + i] * nw[i] * scales[t];
                s += bf16_f32(w, r * k + i) * xv;
            }
            y[t * rows + r] = if gelu {
                let a = s * 0.797_884_6 * (1.0 + s * s * 0.044715);
                let th = if stable {
                    let e = (-2.0 * a.abs()).exp();
                    let v = (1.0 - e) / (1.0 + e);
                    if a >= 0.0 {
                        v
                    } else {
                        -v
                    }
                } else {
                    a.tanh()
                };
                0.5 * s * (1.0 + th)
            } else {
                s
            };
        }
    }
    y
}

/// Reference for `gemv_add_vec4`.
pub fn gemv_add_cpu(
    x: &[f32],
    w: &[u8],
    b: &[f32],
    res: &[f32],
    rows: usize,
    k: usize,
    tok: usize,
) -> Vec<f32> {
    let mut y = vec![0.0; tok * rows];
    for t in 0..tok {
        for r in 0..rows {
            let mut s = b[r];
            for i in 0..k {
                s += bf16_f32(w, r * k + i) * x[t * k + i];
            }
            y[t * rows + r] = res[t * rows + r] + s;
        }
    }
    y
}

/// Reference for `small_group_rope_attend`: GPT-J interleaved RoPE over the
/// packed `[Q; K; V]` rows, group-local full attention.
pub fn rope_attend_cpu(
    qkv: &[f32],
    cos: &[f32],
    sin: &[f32],
    t: usize,
    group: usize,
    heads: usize,
) -> Vec<f32> {
    let dim = 64;
    let hstride = heads * dim;
    let stride = 3 * hstride;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut q = vec![0.0; t * stride];
    for r in 0..t {
        let pos = (r % group) * 32;
        for h in 0..heads {
            for i in 0..32 {
                let a = r * stride + h * dim + 2 * i;
                let c = cos[pos + i];
                let s = sin[pos + i];
                let x0 = qkv[a];
                let x1 = qkv[a + 1];
                q[a] = x0 * c - x1 * s;
                q[a + 1] = x1 * c + x0 * s;
            }
        }
    }
    let mut y = vec![0.0; t * hstride];
    for r in 0..t {
        let gbase = (r / group) * group;
        for h in 0..heads {
            let mut scores = vec![0.0; group];
            for kp in 0..group {
                let kr = gbase + kp;
                let qb = r * stride + h * dim;
                let kb = kr * stride + hstride + h * dim;
                let mut s = 0.0;
                for i in 0..32 {
                    let d = 2 * i;
                    let c = cos[kp * 32 + i];
                    let sn = sin[kp * 32 + i];
                    let k0 = qkv[kb + d];
                    let k1 = qkv[kb + d + 1];
                    let k0r = k0 * c - k1 * sn;
                    let k1r = k1 * c + k0 * sn;
                    s += q[qb + d] * k0r + q[qb + d + 1] * k1r;
                }
                scores[kp] = s * scale;
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let den: f32 = ex.iter().sum();
            for d in 0..dim {
                let mut acc = 0.0;
                for (kp, wv) in ex.iter().enumerate() {
                    let kr = gbase + kp;
                    let vb = kr * stride + 2 * hstride + h * dim + d;
                    acc += *wv * qkv[vb] / den;
                }
                y[r * hstride + h * dim + d] = acc;
            }
        }
    }
    y
}

/// Deterministic test weights as raw bf16, one row per output at `rows x k`.
pub fn make_lin(
    gpu: &Gpu,
    rows: usize,
    k: usize,
    id: u64,
    label: &str,
) -> (Lin, Vec<u8>, Vec<f32>) {
    let mut w = Vec::with_capacity(rows * k);
    for i in 0..rows * k {
        let v = (((i % 53) as f32) * 0.003 + 0.02) * (if i % 7 < 4 { 1.0 } else { -1.0 });
        w.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    let b: Vec<f32> = (0..rows).map(|i| (i as f32) * 0.01 - 0.2).collect();
    let lin = Lin {
        w: gpu.upload_bf16_bytes(&w, &format!("{label}.w")),
        w_f16: None,
        b: gpu.upload_f32(&b, &format!("{label}.b")),
        rows,
        in_features: k,
        id,
    };
    (lin, w, b)
}

pub fn test_tokens(k: usize, tok: usize) -> Vec<f32> {
    (0..tok * k)
        .map(|i| ((i as f32 * 0.017).sin()) * 0.5 + 0.1)
        .collect()
}

pub fn test_norm(k: usize) -> Vec<f32> {
    (0..k).map(|i| 1.0 + (i % 11) as f32 * 0.07).collect()
}

/// Stage 2C: CPU reference for `rmsnorm_gemv_t1_vec4`. The activation is
/// normalised before every dot, matching the shader's f32 arithmetic order.
pub fn rmsnorm_gemv_t1_cpu(
    x: &[f32],
    w: &[u8],
    nw: &[f32],
    b: &[f32],
    rows: usize,
    k: usize,
) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let scale = 1.0 / ((ss / k as f64) as f32 + 1e-6).sqrt();
    let mut y = Vec::with_capacity(rows);
    for (r, bias) in b.iter().enumerate().take(rows) {
        let mut sum = 0.0f32;
        for i in 0..k {
            let xv = x[i] * (nw[i] * scale);
            sum += bf16_f32(w, r * k + i) * xv;
        }
        y.push(sum + bias);
    }
    y
}

/// Stage 2C: CPU reference for `silu_down_add_t1_vec4`.
pub fn silu_down_add_t1_cpu(
    gu: &[f32],
    w: &[u8],
    b: &[f32],
    res: &[f32],
    rows: usize,
    ff: usize,
) -> Vec<f32> {
    let mut y = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut sum = 0.0f32;
        for i in 0..ff {
            let gate = gu[i];
            let act = (gate / (1.0 + (-gate).exp())) * gu[ff + i];
            sum += bf16_f32(w, r * ff + i) * act;
        }
        y.push(res[r] + sum + b[r]);
    }
    y
}

/// Stage 2C: CPU reference for `rope_kv_attend_gqa_t1` at one decode step.
/// `kc/vc` are head-major `[kv_heads, cap, 64]`, committed up to `pos - 1`.
#[allow(clippy::too_many_arguments)]
pub fn rope_kv_attend_gqa_t1_cpu(
    qkv: &[f32],
    cos: &[f32],
    sin: &[f32],
    kc: &[f32],
    vc: &[f32],
    q_heads: usize,
    kv_heads: usize,
    cap: usize,
    pos: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = 64;
    let q_dim = q_heads * dim;
    let kv_dim = kv_heads * dim;
    let group = q_heads / kv_heads;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut new_kc = kc.to_vec();
    let mut new_vc = vc.to_vec();
    let mut attn = vec![0.0f32; q_dim];
    for head in 0..q_heads {
        let kvh = head / group;
        let qb = head * dim;
        let kb = q_dim + kvh * dim;
        let vb = q_dim + kv_dim + kvh * dim;
        let mut q = vec![0.0f32; dim];
        let mut k = vec![0.0f32; dim];
        for i in 0..32 {
            let c = cos[pos * 32 + i];
            let s = sin[pos * 32 + i];
            let q0 = qkv[qb + i];
            let q1 = qkv[qb + i + 32];
            q[i] = q0 * c - q1 * s;
            q[i + 32] = q1 * c + q0 * s;
            let k0 = qkv[kb + i];
            let k1 = qkv[kb + i + 32];
            k[i] = k0 * c - k1 * s;
            k[i + 32] = k1 * c + k0 * s;
        }
        let v = qkv[vb..vb + dim].to_vec();
        if head % group == 0 {
            for d in 0..dim {
                new_kc[(kvh * cap + pos) * dim + d] = k[d];
                new_vc[(kvh * cap + pos) * dim + d] = v[d];
            }
        }
        let mut m = f32::NEG_INFINITY;
        let mut scores: Vec<f32> = Vec::with_capacity(pos + 1);
        for t in 0..pos {
            let base = (kvh * cap + t) * dim;
            let s: f32 = (0..dim).map(|d| q[d] * kc[base + d]).sum::<f32>() * scale;
            m = m.max(s);
            scores.push(s);
        }
        let scur: f32 = (0..dim).map(|d| q[d] * k[d]).sum::<f32>() * scale;
        m = m.max(scur);
        let mut den = 0.0f32;
        for &s in &scores {
            den += (s - m).exp();
        }
        den += (scur - m).exp();
        let mut acc = vec![0.0f32; dim];
        for (t, &s) in scores.iter().enumerate() {
            let wv = (s - m).exp();
            let base = (kvh * cap + t) * dim;
            for d in 0..dim {
                acc[d] += wv * vc[base + d];
            }
        }
        let wv = (scur - m).exp();
        for d in 0..dim {
            attn[qb + d] = (acc[d] + wv * v[d]) / den;
        }
    }
    (attn, new_kc, new_vc)
}
