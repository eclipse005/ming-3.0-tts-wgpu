//! Static shader validation plus GPU-vs-CPU parity checks for Stage 1.
//!
//! The shader registry runs on any machine; `--device` selects an adapter for
//! the operator checks. A machine with no usable adapter prints a clear error
//! for the operator section while still validating every shader.

use anyhow::{bail, Context, Result};
use ming_tts_wgpu::gpu::{self, DevicePref};
use ming_tts_wgpu::ops::{self, AttendParams, CfmStep, Lin, RopeTables};
use ming_tts_wgpu::shaders;
use ming_tts_wgpu::weights::{bf16_bytes_to_f16_checked, f16_to_f32};
use std::process::ExitCode;

mod fused_common;
use fused_common as fc;

fn parse_args() -> Result<String> {
    let mut device = "auto".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => device = args.next().context("--device needs a value")?,
            other => bail!("unknown argument {other:?}: usage: gpu_check [--device SPEC]"),
        }
    }
    Ok(device)
}

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "comparison length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            if !x.is_finite() || !y.is_finite() {
                return f64::INFINITY;
            }
            let d = (*x as f64 - *y as f64).abs();
            let scale = (*x as f64).abs().max((*y as f64).abs()).max(1e-5);
            d / scale
        })
        .fold(0.0f64, |acc, v| acc.max(v))
}

fn check(name: &str, got: &[f32], want: &[f32], failures: &mut usize) {
    if got.iter().any(|x| !x.is_finite()) || want.iter().any(|x| !x.is_finite()) {
        eprintln!("FAIL {name}: non-finite value");
        *failures += 1;
        return;
    }
    let err = max_rel(got, want);
    if err < 1e-4 {
        println!("PASS {name:34} max_rel={err:.3e}");
    } else {
        eprintln!("FAIL {name:34} max_rel={err:.3e}");
        *failures += 1;
    }
}

fn rms_cpu(x: &[f32], w: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    rms_cpu_offset(x, w, rows, dim, 0)
}

fn rms_cpu_offset(x: &[f32], w: &[f32], rows: usize, dim: usize, row_offset: usize) -> Vec<f32> {
    let mut y = vec![0.0; rows * dim];
    for r in 0..rows {
        let base = (r + row_offset) * dim;
        let ss = x[base..base + dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (ss + 1e-6).sqrt();
        for d in 0..dim {
            y[r * dim + d] = x[base + d] * scale * w[d];
        }
    }
    y
}

fn rms_cpu_rows(x: &[f32], w: &[f32], dim: usize, r0: usize, r1: usize) -> Vec<f32> {
    let mut y = vec![0.0; 2 * dim];
    for (out, row) in [r0, r1].into_iter().enumerate() {
        let base = row * dim;
        let ss = x[base..base + dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (ss + 1e-6).sqrt();
        for d in 0..dim {
            y[out * dim + d] = x[base + d] * scale * w[d];
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn linear_cpu(
    x: &[f32],
    w: &[u8],
    b: &[f32],
    rows: usize,
    k: usize,
    tokens: usize,
    transposed: bool,
    x_stride: usize,
) -> Vec<f32> {
    let mut y = vec![0.0; tokens * rows];
    for tok in 0..tokens {
        for r in 0..rows {
            let mut s = b[r];
            for i in 0..k {
                let byte = 2 * (r * k + i);
                let lo = w[byte] as u32;
                let hi = w[byte + 1] as u32;
                s += f32::from_bits((lo | (hi << 8)) << 16) * x[tok * x_stride + i];
            }
            if transposed {
                y[r * tokens + tok] = s;
            } else {
                y[tok * rows + r] = s;
            }
        }
    }
    y
}

fn bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// CPU reference using the exact f16 values the GPU shader loads.
fn linear_cpu_f16w(
    x: &[f32],
    w_bf16: &[u8],
    b: &[f32],
    rows: usize,
    k: usize,
    tokens: usize,
) -> Vec<f32> {
    let w_f16 = bf16_bytes_to_f16_checked(w_bf16).expect("test weights fit in f16");
    let mut y = vec![0.0; tokens * rows];
    for tok in 0..tokens {
        for r in 0..rows {
            let mut s = b[r];
            for i in 0..k {
                let byte = 2 * (r * k + i);
                let bits = u16::from_le_bytes([w_f16[byte], w_f16[byte + 1]]);
                s += f16_to_f32(bits) * x[tok * k + i];
            }
            y[tok * rows + r] = s;
        }
    }
    y
}

fn rope_tables(gpu: &ming_tts_wgpu::gpu::Gpu, theta: f64, dim: usize, cap: usize) -> RopeTables {
    let inv = (0..dim / 2)
        .map(|i| theta.powf((2 * i) as f64 / dim as f64).recip() as f32)
        .collect::<Vec<_>>();
    RopeTables::from_inv_freq(gpu, &inv, cap)
}

#[allow(clippy::too_many_arguments)]
fn rope_cpu(
    buf: &mut [f32],
    n_heads: usize,
    dim: usize,
    interleaved: u32,
    pos_base: usize,
    tokens: usize,
    row_base: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = dim / 2;
    for t in 0..tokens {
        let row = row_base + t;
        for h in 0..n_heads {
            for d in 0..half {
                let (i1, i2) = if interleaved == 0 {
                    (d, d + half)
                } else {
                    (2 * d, 2 * d + 1)
                };
                let off = row * n_heads * dim + h * dim;
                let x1 = buf[off + i1];
                let x2 = buf[off + i2];
                let c = cos[(pos_base + t) * half + d];
                let s = sin[(pos_base + t) * half + d];
                buf[off + i1] = x1 * c - x2 * s;
                buf[off + i2] = x2 * c + x1 * s;
            }
        }
    }
}

fn attention_cpu(
    p: &AttendParams,
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    n_q: usize,
    n_kv: usize,
) -> Vec<f32> {
    let dim = p.stride / n_q;
    let mut y = vec![0.0; p.t_q * p.stride];
    for head in 0..n_q {
        let kv = head / p.heads_per_kv;
        for t in 0..p.t_q {
            let mut qpos = p.q_pos_base + t;
            if p.full {
                qpos = p.qpos_max;
            }
            let mut lo = if p.window > 0 {
                qpos.saturating_sub(p.window - 1)
            } else {
                0
            };
            if let Some(g) = (p.group > 0).then(|| t / p.group) {
                lo = g * p.group;
                qpos = lo + p.group - 1;
            }
            let mut scores = Vec::with_capacity(qpos - lo + 1);
            for pos in lo..=qpos {
                let mut s = 0.0;
                for d in 0..dim {
                    s += q[t * p.stride + head * dim + d] * kc[(kv * p.cap + pos) * dim + d];
                }
                scores.push(s * p.scale);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let den = scores.iter().map(|s| (s - m).exp()).sum::<f32>();
            for d in 0..dim {
                let mut acc = 0.0;
                for (j, s) in scores.iter().enumerate() {
                    let pos = lo + j;
                    acc += ((s - m).exp() / den) * vc[(kv * p.cap + pos) * dim + d];
                }
                y[t * p.stride + head * dim + d] = acc;
            }
        }
    }
    let _ = n_kv;
    y
}

fn run_op_checks(gpu: ming_tts_wgpu::gpu::Gpu, failures: &mut usize) -> Result<()> {
    let ops = ops::Ops::new(gpu.clone());
    println!("adapter: {}", gpu.describe());

    // RMSNorm.
    let rows = 3;
    let dim = 256;
    let x = (0..rows * dim)
        .map(|i| i as f32 * 0.013 - 4.0)
        .collect::<Vec<_>>();
    let w = (0..dim)
        .map(|i| 1.0 + (i % 7) as f32 * 0.1)
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "check.x");
    let wb = gpu.upload_f32(&w, "check.w");
    let rms = ops.rms(&xb, &wb, rows, dim);
    let rms = gpu.read_f32(&rms, x.len())?;
    check("rmsnorm", &rms, &rms_cpu(&x, &w, rows, dim), failures);

    // Non-zero source row, 896 wide, with a 7.44e4 outlier channel.
    let (dim, row_offset) = (896usize, 2usize);
    let x = (0..4 * dim)
        .map(|i| ((i % 31) as f32) * 0.01)
        .collect::<Vec<_>>();
    let mut w = (0..dim)
        .map(|i| 1.0 + (i % 7) as f32 * 0.1)
        .collect::<Vec<_>>();
    w[3] = 7.44e4;
    let xb = gpu.upload_f32(&x, "check.ro.x");
    let wb = gpu.upload_f32(&w, "check.ro.w");
    let yb = gpu.storage((dim * 4) as u64, "check.ro.y");
    ops.rms_row_offset_into(&xb, &wb, &yb, 1, dim, row_offset);
    let got = gpu.read_f32(&yb, dim)?;
    check(
        "rmsnorm_row_offset",
        &got,
        &rms_cpu_offset(&x, &w, 1, dim, row_offset),
        failures,
    );

    // Two named source rows into rows 0 and 1 of the output.
    let (dim, r0, r1) = (1024usize, 2usize, 5usize);
    let x = (0..8 * dim)
        .map(|i| (i as f32 * 0.017).sin())
        .collect::<Vec<_>>();
    let w = (0..dim)
        .map(|i| 1.0 + (i % 13) as f32 * 0.07)
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "check.r2.x");
    let wb = gpu.upload_f32(&w, "check.r2.w");
    let got = gpu.read_f32(&ops.rms_two_rows(&xb, &wb, dim, r0, r1), 2 * dim)?;
    check(
        "rmsnorm_two_rows",
        &got,
        &rms_cpu_rows(&x, &w, dim, r0, r1),
        failures,
    );

    // Exact two-row stop head dot product + bias.
    let dim = 896usize;
    let z = (0..dim)
        .map(|i| (i as f32 * 0.013).sin())
        .collect::<Vec<_>>();
    let w = (0..2 * dim)
        .map(|i| 0.01 + (i % 11) as f32 * 0.002)
        .collect::<Vec<_>>();
    let b = [0.5f32, -0.25f32];
    let zb = gpu.upload_f32(&z, "check.stop.z");
    let wb = gpu.upload_f32(&w, "check.stop.w");
    let bb = gpu.upload_f32(&b, "check.stop.b");
    let ob = gpu.storage(8, "check.stop.out");
    ops.stop_head_into(&zb, &wb, &bb, &ob, dim);
    let got = gpu.read_f32(&ob, 2)?;
    let want = (0..2)
        .map(|r| b[r] + (0..dim).map(|i| z[i] * w[r * dim + i]).sum::<f32>())
        .collect::<Vec<_>>();
    check("stop_head_f32", &got, &want, failures);

    // Linear kernel variants.
    let cases = [
        ("gemv_t1", 1usize, 256usize, 64usize),
        ("gemv_mrow_t4", 3, 64, 32),
        ("gemv_mrow_t8", 7, 64, 32),
        ("gemv_t6", 6, 1024, 64),
        ("gemv_v4_t6", 6, 192, 64),
        ("gemv_t12win", 17, 128, 32),
    ];
    for (name, t, k, rows) in cases {
        let out_tokens = t;
        let x_k = k;
        let x_len = out_tokens * x_k;
        let x = (0..x_len)
            .map(|i| 0.05 + ((i % 23) as f32) * 0.004)
            .collect::<Vec<_>>();
        let w = {
            let values = (0..rows * k)
                .map(|i| 0.02 + ((i % 41) as f32) * 0.002)
                .collect::<Vec<_>>();
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for v in values {
                let bits = bf16_bits(v);
                bytes.push(bits as u8);
                bytes.push((bits >> 8) as u8);
            }
            bytes
        };
        let b = (0..rows).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
        let xb = gpu.upload_f32(&x, "check.x");
        let wbuf = gpu.upload_bf16_bytes(&w, "check.w");
        let bb = gpu.upload_f32(&b, "check.b");
        let lin = Lin {
            w: wbuf,
            w_f16: None,
            b: bb,
            rows,
            in_features: k,
            id: 0,
        };
        let yb = ops.linear(&lin, &xb, t)?;
        let got = gpu.read_f32(&yb, out_tokens * rows)?;
        check(
            name,
            &got,
            &linear_cpu(&x, &w, &b, rows, k, out_tokens, false, x_k),
            failures,
        );
    }

    // Tiled prefill path: aligned and non-multiple-of-64 row tails.
    for (name, t, k, rows) in [
        ("gemm_bf16_64x64", 65usize, 256usize, 128usize),
        ("gemm_bf16_64x64_tail", 73, 144, 130),
    ] {
        let values = (0..rows * k)
            .map(|i| 0.02 + ((i % 41) as f32) * 0.002)
            .collect::<Vec<_>>();
        let mut w = Vec::with_capacity(values.len() * 2);
        for v in values {
            let bits = bf16_bits(v);
            w.push(bits as u8);
            w.push((bits >> 8) as u8);
        }
        let b = (0..rows).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
        let x = (0..t * k)
            .map(|i| 0.05 + ((i % 23) as f32) * 0.004)
            .collect::<Vec<_>>();
        let xb = gpu.upload_f32(&x, "check.x");
        let wbuf = gpu.upload_bf16_bytes(&w, "check.w");
        let bb = gpu.upload_f32(&b, "check.b");
        let lin = Lin {
            w: wbuf,
            w_f16: None,
            b: bb,
            rows,
            in_features: k,
            id: 0,
        };
        let yb = ops.linear_big(&lin, &xb, t)?;
        let got = gpu.read_f32(&yb, t * rows)?;
        check(
            name,
            &got,
            &linear_cpu(&x, &w, &b, rows, k, t, false, k),
            failures,
        );
    }

    // Weights-only f16 path: real production dispatch, f32 activations/output.
    if ops.use_f16() {
        for (name, t, k, rows) in [
            ("gemm_f16w_64x64", 65usize, 256usize, 128usize),
            ("gemm_f16w_64x64_tail", 73, 144, 130),
        ] {
            let values = (0..rows * k)
                .map(|i| 0.02 + ((i % 41) as f32) * 0.002)
                .collect::<Vec<_>>();
            let mut w = Vec::with_capacity(values.len() * 2);
            for v in values {
                w.extend_from_slice(&bf16_bits(v).to_le_bytes());
            }
            let b = (0..rows).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
            let x = (0..t * k)
                .map(|i| 0.05 + ((i % 23) as f32) * 0.004)
                .collect::<Vec<_>>();
            let xb = gpu.upload_f32(&x, "check.f16w.x");
            let bb = gpu.upload_f32(&b, "check.f16w.b");
            let w_f16 = bf16_bytes_to_f16_checked(&w).expect("f16 check weights");
            let lin = Lin {
                w: gpu.upload_bf16_bytes(&w, "check.f16w.w"),
                w_f16: Some(gpu.upload_bf16_bytes(&w_f16, "check.f16w.w.f16")),
                b: bb,
                rows,
                in_features: k,
                id: 0,
            };
            let yb = ops.linear_big(&lin, &xb, t)?;
            let got = gpu.read_f32(&yb, t * rows)?;
            check(
                name,
                &got,
                &linear_cpu_f16w(&x, &w, &b, rows, k, t),
                failures,
            );
        }
    } else {
        println!("SKIP gemm_f16w_64x64 (f16 disabled/unsupported)");
        println!("SKIP gemm_f16w_64x64_tail (f16 disabled/unsupported)");
    }

    // RoPE: split-half, GPT-J interleaved, and a non-zero row base.
    let dim = 64;
    let tables = rope_tables(&gpu, 1e6, dim, 64);
    for (name, heads, interleaved, tokens, row_base) in [
        ("rope_split_half", 14u32, 0u32, 5usize, 0usize),
        ("rope_gptj", 7, 1, 5, 0),
        ("rope_row_base", 7, 0, 5, 11),
    ] {
        let mut x = (0..(row_base + tokens) * heads as usize * dim)
            .map(|i| (i as f32 * 0.019).sin())
            .collect::<Vec<_>>();
        let want = {
            let mut v = x.clone();
            let inv = (0..dim / 2)
                .map(|i| 1e6f64.powf((2 * i) as f64 / dim as f64).recip() as f32)
                .collect::<Vec<_>>();
            let c = (0..64)
                .flat_map(|p| {
                    (0..dim / 2)
                        .map(|i| (p as f64 * inv[i] as f64).cos() as f32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let s = (0..64)
                .flat_map(|p| {
                    (0..dim / 2)
                        .map(|i| (p as f64 * inv[i] as f64).sin() as f32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            rope_cpu(
                &mut v,
                heads as usize,
                dim,
                interleaved,
                0,
                tokens,
                row_base,
                &c,
                &s,
            );
            v
        };
        let buf = gpu.upload_f32(&x, "check.rope");
        ops.rope_rows(
            &tables,
            &buf,
            heads as usize,
            interleaved,
            0,
            tokens,
            row_base,
        );
        x = gpu.read_f32(&buf, x.len())?;
        check(name, &x, &want, failures);
    }

    // KV write.
    {
        let (n_kv, cap, dim, tokens) = (2usize, 64usize, 64usize, 3usize);
        let src = (0..tokens * n_kv * dim)
            .map(|i| i as f32 * 0.01)
            .collect::<Vec<_>>();
        let sb = gpu.upload_f32(&src, "check.kvsrc");
        let cache = gpu.storage((n_kv * cap * dim * 4) as u64, "check.kv");
        ops.kv_write(&sb, &cache, tokens, 7, cap, n_kv);
        let got = gpu.read_f32(&cache, n_kv * cap * dim)?;
        let mut want = vec![0.0; got.len()];
        for t in 0..tokens {
            for i in 0..n_kv * dim {
                want[(i / dim * cap + 7 + t) * dim + i % dim] = src[t * n_kv * dim + i];
            }
        }
        check("kv_write", &got, &want, failures);
    }

    // Attention variants.
    let q_heads = 14;
    let kv_heads = 2;
    let dim = 64;
    let stride = q_heads * dim;
    let cap = 64;
    let attn_cases: [(&str, AttendParams, usize, usize); 6] = [
        (
            "attend_causal",
            AttendParams::causal(5, 0, 7, dim, stride, cap),
            q_heads,
            kv_heads,
        ),
        (
            "attend_window",
            AttendParams::causal(17, 0, 7, dim, stride, cap).with_window(64),
            q_heads,
            kv_heads,
        ),
        (
            "attend_full",
            AttendParams::full(5, dim, stride, cap),
            q_heads,
            kv_heads,
        ),
        (
            "attend_group",
            AttendParams::full(6, dim, stride, cap).with_group(3),
            q_heads,
            kv_heads,
        ),
        (
            "attend_gqa_7to1",
            AttendParams::causal(5, 0, 7, dim, stride, cap),
            q_heads,
            2,
        ),
        (
            "attend_long_540",
            AttendParams::causal(540, 0, 7, dim, stride, 540),
            q_heads,
            kv_heads,
        ),
    ];
    for (name, p, nq, nkv) in attn_cases {
        let q = (0..p.t_q * stride)
            .map(|i| ((i % 97) as f32) * 0.01)
            .collect::<Vec<_>>();
        let kc = (0..(nq / p.heads_per_kv) * p.cap * dim)
            .map(|i| ((i % 89) as f32) * 0.01)
            .collect::<Vec<_>>();
        let vc = (0..kc.len())
            .map(|i| ((i % 83) as f32) * 0.01)
            .collect::<Vec<_>>();
        let qb = gpu.upload_f32(&q, "check.q");
        let kb = gpu.upload_f32(&kc, "check.kc");
        let vb = gpu.upload_f32(&vc, "check.vc");
        let yb = ops.attend(&p, &qb, &kb, &vb, nq);
        let got = gpu.read_f32(&yb, p.t_q * stride)?;
        check(
            name,
            &got,
            &attention_cpu(&p, &q, &kc, &vc, nq, nkv),
            failures,
        );
    }

    // Elementwise kernels.
    let n = 777;
    let a = (0..n).map(|i| (i as f32 * 0.07).sin()).collect::<Vec<_>>();
    let b = (0..n).map(|i| (i as f32 * 0.11).cos()).collect::<Vec<_>>();
    let ab = gpu.upload_f32(&a, "check.a");
    let bb = gpu.upload_f32(&b, "check.b");
    let got = gpu.read_f32(&ops.add(&ab, &bb, n), n)?;
    let want = a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<_>>();
    check("add", &got, &want, failures);
    let got = gpu.read_f32(&ops.silu_mul(&ab, &bb, n), n)?;
    let want = a
        .iter()
        .zip(&b)
        .map(|(x, y)| x / (1.0 + (-x).exp()) * y)
        .collect::<Vec<_>>();
    check("silu_mul", &got, &want, failures);
    let gelu = |v: f32| {
        let beta = 0.797_884_6_f32;
        0.5 * v * (1.0 + (v * beta * (1.0 + 0.044715 * v * v)).tanh())
    };
    let got = gpu.read_f32(&ops.gelu(&ab, n), n)?;
    let want = a.iter().copied().map(gelu).collect::<Vec<_>>();
    check("gelu_tanh", &got, &want, failures);
    let stable = |v: f32| {
        let arg = v * 0.797_884_6 * (1.0 + 0.044715 * v * v);
        let e = (-2.0 * arg.abs()).exp();
        let t = (1.0 - e) / (1.0 + e);
        let t = if arg >= 0.0 { t } else { -t };
        0.5 * v * (1.0 + t)
    };
    let got = gpu.read_f32(&ops.gelu_stable_for_check(&ab, n), n)?;
    let want = a.iter().copied().map(stable).collect::<Vec<_>>();
    check("gelu_tanh_stable", &got, &want, failures);
    let large = vec![-50.0f32, -20.0, 0.0, 20.0, 50.0];
    let lb = gpu.upload_f32(&large, "check.large");
    let got = gpu.read_f32(&ops.gelu(&lb, large.len()), large.len())?;
    let want: Vec<f32> = large.iter().copied().map(gelu).collect();
    check("gelu_tanh_large", &got, &want, failures);
    let got = gpu.read_f32(&ops.gelu_stable_for_check(&lb, large.len()), large.len())?;
    let want: Vec<f32> = large.iter().copied().map(stable).collect();
    check("gelu_tanh_stable_large", &got, &want, failures);

    // Packing kernels.
    let dim = 768;
    let x = (0..dim).map(|i| i as f32 * 0.01).collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "check.x");
    let yb = gpu.storage((2 * dim * 4) as u64, "check.pack3");
    ops.pack3_into(&xb, &xb, &xb, &yb, dim, 2);
    let got = gpu.read_f32(&yb, 2 * dim)?;
    let want = x.iter().chain(&x).copied().collect::<Vec<_>>();
    check("pack3", &got, &want, failures);
    let yb = gpu.storage((6 * dim * 4) as u64, "check.pack6");
    ops.pack6_into(&xb, &xb, &xb, &xb, &yb, dim);
    let got = gpu.read_f32(&yb, 6 * dim)?;
    let want = x.iter().cycle().take(6 * dim).copied().collect::<Vec<_>>();
    check("pack6", &got, &want, failures);

    // Linear upsample (align_corners=false)
    let (t_in, ch, scale) = (7usize, 32usize, 4usize);
    let x = (0..t_in * ch)
        .map(|i| (i as f32 * 0.017).sin())
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "check.upsample.x");
    let t_out = t_in * scale;
    let got = gpu.read_f32(&ops.linear_upsample(&xb, t_in, ch, scale), t_out * ch)?;
    let ratio = t_in as f32 / t_out as f32;
    let mut want = vec![0.0; t_out * ch];
    for d in 0..t_out {
        let src = (ratio * (d as f32 + 0.5) - 0.5).max(0.0);
        let i0 = (src.floor() as usize).min(t_in - 1);
        let i1 = (i0 + 1).min(t_in - 1);
        let l1 = src - i0 as f32;
        let l0 = 1.0 - l1;
        for c in 0..ch {
            want[d * ch + c] = x[i0 * ch + c] * l0 + x[i1 * ch + c] * l1;
        }
    }
    // The interpolation crosses zero here; compare absolutely because a
    // relative metric would amplify sub-ULP driver differences near zero.
    let upsample_max_abs = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if upsample_max_abs < 5e-7 {
        println!("PASS linear_upsample                max_abs={upsample_max_abs:.3e}");
    } else {
        eprintln!("FAIL linear_upsample                max_abs={upsample_max_abs:.3e}");
        *failures += 1;
    }

    // Pack frame rows + broadcast CLS (non-multiple-of-4 t_frames).
    let (t_frames, dim, patch) = (13usize, 32usize, 4usize);
    let p_count = t_frames.div_ceil(patch);
    let h = (0..t_frames * dim)
        .map(|i| i as f32 * 0.013 - 2.0)
        .collect::<Vec<_>>();
    let cls = (0..dim).map(|i| i as f32 * -0.021).collect::<Vec<_>>();
    let hb = gpu.upload_f32(&h, "check.cls.h");
    let cb = gpu.upload_f32(&cls, "check.cls.cls");
    let got = gpu.read_f32(
        &ops.pack_cls_rows(&hb, &cb, t_frames, p_count, dim, patch),
        p_count * (patch + 1) * dim,
    )?;
    let mut want = vec![0.0f32; p_count * (patch + 1) * dim];
    for p in 0..p_count {
        for r in 0..patch {
            let src = p * patch + r;
            if src < t_frames {
                want[(p * (patch + 1) + r) * dim..(p * (patch + 1) + r + 1) * dim]
                    .copy_from_slice(&h[src * dim..(src + 1) * dim]);
            }
        }
        want[(p * (patch + 1) + patch) * dim..(p * (patch + 1) + patch + 1) * dim]
            .copy_from_slice(&cls);
    }
    check("pack_cls_rows", &got, &want, failures);

    // Strided row extraction: VAE encoder (5,4) and batched aggregator (2,0).
    let (count, dim, stride, offset) = (7usize, 32usize, 5usize, 4usize);
    let x = (0..(count * stride + offset) * dim)
        .map(|i| i as f32 * 0.011)
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "check.strided.x");
    let got = gpu.read_f32(
        &ops.extract_strided_rows(&xb, count, dim, stride, offset),
        count * dim,
    )?;
    let want: Vec<f32> = (0..count)
        .flat_map(|r| x[(r * stride + offset) * dim..(r * stride + offset + 1) * dim].to_vec())
        .collect();
    check("extract_strided_rows_vae", &got, &want, failures);
    let (count, dim, stride, offset) = (7usize, 32usize, 2usize, 0usize);
    let xb = gpu.upload_f32(&x, "check.strided2.x");
    let got = gpu.read_f32(
        &ops.extract_strided_rows(&xb, count, dim, stride, offset),
        count * dim,
    )?;
    let want: Vec<f32> = (0..count)
        .flat_map(|r| x[(r * stride + offset) * dim..(r * stride + offset + 1) * dim].to_vec())
        .collect();
    check("extract_strided_rows_agg", &got, &want, failures);

    // Pack interleaved [word, x[i]] rows.
    let (n, dim) = (5usize, 32usize);
    let word = (0..dim).map(|i| i as f32 * 0.031).collect::<Vec<_>>();
    let x = (0..n * dim)
        .map(|i| i as f32 * -0.019 + 1.0)
        .collect::<Vec<_>>();
    let wb = gpu.upload_f32(&word, "check.agg.word");
    let xb = gpu.upload_f32(&x, "check.agg.x");
    let got = gpu.read_f32(&ops.pack_agg_batch(&wb, &xb, n, dim), 2 * n * dim)?;
    let want: Vec<f32> = (0..2 * n)
        .flat_map(|r| {
            if r % 2 == 0 {
                word.clone()
            } else {
                x[(r / 2) * dim..(r / 2 + 1) * dim].to_vec()
            }
        })
        .collect();
    check("pack_agg_batch", &got, &want, failures);

    // CFM Euler step.
    let n = 64;
    let pred = vec![1.0f32; n];
    let null = vec![0.5f32; n];
    let sde = vec![0.25f32; n];
    let y = vec![0.0f32; n];
    let pb = gpu.upload_f32(&pred, "check.pred");
    let nb = gpu.upload_f32(&null, "check.null");
    let sb = gpu.upload_f32(&sde, "check.sde");
    let yb = gpu.storage((n * 4) as u64, "check.y");
    gpu.write_f32(&yb, &y);
    ops.cfm_step(&CfmStep {
        pred: &pb,
        null: &nb,
        sde: &sb,
        y: &yb,
        cfg: 2.0,
        dt: 0.5,
        k: 0.25,
        off: 0,
        off_null: 0,
        sde_off: 0,
        n,
    });
    let got = gpu.read_f32(&yb, n)?;
    let want = vec![(1.0 + (1.0 - 0.5) * 2.0) * 0.5 + 0.25 * 0.25; n];
    check("cfm_step", &got, &want, failures);

    // CFM step indexing a persistent noise table at a non-zero offset.
    let (n, sde_off) = (64usize, 128usize);
    let pred: Vec<f32> = (0..n).map(|i| 1.0 + i as f32 * 0.01).collect();
    let null: Vec<f32> = (0..n).map(|i| 0.5 - i as f32 * 0.003).collect();
    let sde: Vec<f32> = (0..sde_off + n).map(|i| i as f32 * 0.001).collect();
    let pb = gpu.upload_f32(&pred, "check.pred2");
    let nb = gpu.upload_f32(&null, "check.null2");
    let sb = gpu.upload_f32(&sde, "check.sde2");
    let yb = gpu.storage((n * 4) as u64, "check.y2");
    gpu.write_f32(&yb, &vec![0.0f32; n]);
    ops.cfm_step(&CfmStep {
        pred: &pb,
        null: &nb,
        sde: &sb,
        y: &yb,
        cfg: 1.5,
        dt: 0.25,
        k: 0.5,
        off: 0,
        off_null: 0,
        sde_off,
        n,
    });
    let got = gpu.read_f32(&yb, n)?;
    let want = (0..n)
        .map(|i| (pred[i] + (pred[i] - null[i]) * 1.5) * 0.25 + 0.5 * sde[sde_off + i])
        .collect::<Vec<_>>();
    check("cfm_step_sde_off", &got, &want, failures);

    // One dispatch copies a latent into both a ring slot and the history.
    let (step, dim) = (5usize, 64usize);
    let lat: Vec<f32> = (0..dim).map(|i| i as f32 * 0.125).collect();
    let lb = gpu.upload_f32(&lat, "check.append.lat");
    let ring = gpu.storage((16 * dim * 4) as u64, "check.append.ring");
    let hist = gpu.storage((dim * 4) as u64, "check.append.hist");
    ops.append_latent_and_hist(&lb, &ring, &hist, step, dim);
    let ring_got = gpu.read_f32(&ring, 16 * dim)?;
    let hist_got = gpu.read_f32(&hist, dim)?;
    let mut want = vec![0.0f32; 16 * dim];
    want[step * dim..(step + 1) * dim].copy_from_slice(&lat);
    check("append_latent_hist_ring", &ring_got, &want, failures);
    check("append_latent_hist_hist", &hist_got, &lat, failures);

    // Stage 2B fused kernels. Every variant is checked against the same f32
    // CPU reference used by the integration test.
    for &(tok, k, rows) in &[
        (6usize, 1024usize, 3072usize),
        (2usize, 1024usize, 3072usize),
    ] {
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "check.fused.rms");
        let x = fc::test_tokens(k, tok);
        let nw = fc::test_norm(k);
        let xb = gpu.upload_f32(&x, "check.fused.x");
        let nwb = gpu.upload_f32(&nw, "check.fused.nw");
        let yb = gpu.storage((tok * rows * 4) as u64, "check.fused.y");
        let tag = format!("rmsnorm_gemv_t{tok}");
        ops.rmsnorm_gemv_into(&xb, &nwb, &lin, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        let want = fc::rmsnorm_gemv_cpu(&x, &wb, &nw, &bias, rows, k, tok, false, false);
        check(&tag, &got, &want, failures);

        ops.rmsnorm_gemv_gelu_into(&xb, &nwb, &lin, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        check(
            &format!("{tag}_gelu"),
            &got,
            &fc::rmsnorm_gemv_cpu(&x, &wb, &nw, &bias, rows, k, tok, true, false),
            failures,
        );

        ops.rmsnorm_gemv_gelu_stable_into(&xb, &nwb, &lin, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        check(
            &format!("{tag}_gelu_stable"),
            &got,
            &fc::rmsnorm_gemv_cpu(&x, &wb, &nw, &bias, rows, k, tok, true, true),
            failures,
        );

        let (lin2, wb2, bias2) = fc::make_lin(&gpu, rows, k, 0, "check.fused.add");
        let res = fc::test_tokens(rows, tok);
        let rb = gpu.upload_f32(&res, "check.fused.res");
        ops.gemv_add_into(&xb, &lin2, &rb, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        let want = fc::gemv_add_cpu(&x, &wb2, &bias2, &res, rows, k, tok);
        check(&format!("gemv_t{tok}_add"), &got, &want, failures);
    }
    // K=4096 residual path (the DiT feed-forward out-projection).
    let (k, tok, rows) = (4096usize, 6usize, 1024usize);
    let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "check.fused.add4096");
    let x = fc::test_tokens(k, tok);
    let xb = gpu.upload_f32(&x, "check.fused.x4096");
    let res = fc::test_tokens(rows, tok);
    let rb = gpu.upload_f32(&res, "check.fused.res4096");
    let yb = gpu.storage((tok * rows * 4) as u64, "check.fused.y4096");
    ops.gemv_add_into(&xb, &lin, &rb, &yb, tok, k);
    let got = gpu.read_f32(&yb, tok * rows)?;
    check(
        "gemv_t6_add_K4096",
        &got,
        &fc::gemv_add_cpu(&x, &wb, &bias, &res, rows, k, tok),
        failures,
    );
    // t=2 K=4096 case uses the same kernel width but a two-row batch.
    let tok = 2usize;
    let x = fc::test_tokens(k, tok);
    let xb = gpu.upload_f32(&x, "check.fused.x4096t2");
    let res = fc::test_tokens(rows, tok);
    let rb = gpu.upload_f32(&res, "check.fused.res4096t2");
    ops.gemv_add_into(&xb, &lin, &rb, &yb, tok, k);
    let got = gpu.read_f32(&yb, tok * rows)?;
    check(
        "gemv_t2_add_K4096",
        &got,
        &fc::gemv_add_cpu(&x, &wb, &bias, &res, rows, k, tok),
        failures,
    );

    // Stage 2C fused LLM decode kernels. Each is checked against the shared
    // f32 CPU reference used by the integration test.
    {
        let (k, rows) = (896usize, 1152usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "check.llm.rmsnorm");
        let x = fc::test_tokens(k, 1);
        let nw = fc::test_norm(k);
        let xb = gpu.upload_f32(&x, "check.llm.rmsnorm.x");
        let nwb = gpu.upload_f32(&nw, "check.llm.rmsnorm.nw");
        let yb = gpu.storage((rows * 4) as u64, "check.llm.rmsnorm.y");
        ops.rmsnorm_gemv_t1_into(&xb, &nwb, &lin, &yb, k);
        let got = gpu.read_f32(&yb, rows)?;
        let want = fc::rmsnorm_gemv_t1_cpu(&x, &wb, &nw, &bias, rows, k);
        check("rmsnorm_gemv_t1", &got, &want, failures);
    }
    {
        // Ming layer-3 stress test: one activation channel at 7.44e4 must be
        // normalised before the dot product; no f16 anywhere in the path.
        let (k, rows) = (896usize, 1152usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "check.llm.outlier");
        let mut x = fc::test_tokens(k, 1);
        x[37] = 7.44e4;
        let nw = fc::test_norm(k);
        let xb = gpu.upload_f32(&x, "check.llm.outlier.x");
        let nwb = gpu.upload_f32(&nw, "check.llm.outlier.nw");
        let yb = gpu.storage((rows * 4) as u64, "check.llm.outlier.y");
        ops.rmsnorm_gemv_t1_into(&xb, &nwb, &lin, &yb, k);
        let got = gpu.read_f32(&yb, rows)?;
        let want = fc::rmsnorm_gemv_t1_cpu(&x, &wb, &nw, &bias, rows, k);
        let finite = got.iter().all(|v| v.is_finite());
        let err = max_rel(&got, &want);
        if finite && err < 1e-4 {
            println!(
                "PASS {:34} max_rel={err:.3e}",
                "rmsnorm_gemv_t1_outlier_74400"
            );
        } else {
            eprintln!(
                "FAIL {:34} max_rel={err:.3e} finite={finite}",
                "rmsnorm_gemv_t1_outlier_74400"
            );
            *failures += 1;
        }
    }
    {
        let (k, rows) = (896usize, 896usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "check.llm.gemvadd");
        let x = fc::test_tokens(k, 1);
        let res = fc::test_tokens(rows, 1);
        let xb = gpu.upload_f32(&x, "check.llm.gemvadd.x");
        let rb = gpu.upload_f32(&res, "check.llm.gemvadd.res");
        let yb = gpu.storage((rows * 4) as u64, "check.llm.gemvadd.y");
        ops.gemv_t1_add_into(&xb, &lin, &rb, &yb, k);
        let got = gpu.read_f32(&yb, rows)?;
        check(
            "gemv_t1_add",
            &got,
            &fc::gemv_add_cpu(&x, &wb, &bias, &res, rows, k, 1),
            failures,
        );
    }
    {
        let (ff, rows) = (4864usize, 896usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, ff, 0, "check.llm.siludown");
        let mut gu = fc::test_tokens(2 * ff, 1);
        for i in 0..ff {
            gu[ff + i] = ((i as f32) * 0.013).cos() * 0.7;
        }
        let res = fc::test_tokens(rows, 1);
        let gub = gpu.upload_f32(&gu, "check.llm.siludown.gu");
        let rb = gpu.upload_f32(&res, "check.llm.siludown.res");
        let yb = gpu.storage((rows * 4) as u64, "check.llm.siludown.y");
        ops.silu_down_add_t1_into(&gub, &lin, &rb, &yb, ff);
        let got = gpu.read_f32(&yb, rows)?;
        check(
            "silu_down_add_t1",
            &got,
            &fc::silu_down_add_t1_cpu(&gu, &wb, &bias, &res, rows, ff),
            failures,
        );
    }
    {
        // Multi-step GQA: every position 0..=37 is committed sequentially,
        // and both attn and the new kc/vc slot are compared to the CPU.
        let (q_heads, kv_heads, cap, dim) = (14usize, 2usize, 64usize, 64usize);
        let q_dim = q_heads * dim;
        let kv_dim = kv_heads * dim;
        let inv = (0..32)
            .map(|i| 1e6f64.powf((2 * i) as f64 / 64.0).recip() as f32)
            .collect::<Vec<_>>();
        let rope = RopeTables::from_inv_freq(&gpu, &inv, cap);
        let cos_cpu = gpu.read_f32(&rope.cos, cap * 32)?;
        let sin_cpu = gpu.read_f32(&rope.sin, cap * 32)?;
        let kc = gpu.storage((kv_heads * cap * dim * 4) as u64, "check.llm.gqa.kc");
        let vc = gpu.storage((kv_heads * cap * dim * 4) as u64, "check.llm.gqa.vc");
        let mut kc_cpu = vec![0.0f32; kv_heads * cap * dim];
        let mut vc_cpu = vec![0.0f32; kv_heads * cap * dim];
        for pos in 0..=37usize {
            let qkv: Vec<f32> = (0..q_dim + 2 * kv_dim)
                .map(|i| ((i as f32 + pos as f32 * 7.0) * 0.031).sin() * 0.6)
                .collect();
            let qb = gpu.upload_f32(&qkv, "check.llm.gqa.qkv");
            let yb = gpu.storage((q_dim * 4) as u64, "check.llm.gqa.attn");
            ops.rope_kv_attend_gqa_t1_into(&qb, &rope, &kc, &vc, &yb, pos, q_heads, kv_heads, cap);
            let got_attn = gpu.read_f32(&yb, q_dim)?;
            let got_kc = gpu.read_f32(&kc, kv_heads * cap * dim)?;
            let got_vc = gpu.read_f32(&vc, kv_heads * cap * dim)?;
            let (want_attn, want_kc, want_vc) = fc::rope_kv_attend_gqa_t1_cpu(
                &qkv, &cos_cpu, &sin_cpu, &kc_cpu, &vc_cpu, q_heads, kv_heads, cap, pos,
            );
            if [0, 1, 16, 37].contains(&pos) {
                let tag = format!("rope_kv_attend_gqa_t1_pos{pos}");
                let max_abs = got_attn
                    .iter()
                    .zip(&want_attn)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let rel = max_rel(&got_attn, &want_attn);
                let finite = got_attn.iter().all(|v| v.is_finite());
                if finite && max_abs < 1e-5 && rel < 5e-4 {
                    println!("PASS {:34} max_abs={max_abs:.3e} max_rel={rel:.3e}", tag);
                } else {
                    eprintln!(
                        "FAIL {:34} max_abs={max_abs:.3e} max_rel={rel:.3e} finite={finite}",
                        tag
                    );
                    *failures += 1;
                }
                check(&format!("gqa_kc_pos{pos}"), &got_kc, &want_kc, failures);
                check(&format!("gqa_vc_pos{pos}"), &got_vc, &want_vc, failures);
            }
            kc_cpu = want_kc;
            vc_cpu = want_vc;
        }
    }
    {
        // Prefill helpers for the packed qkv / gate_up layouts.
        let (t, q_dim, kv_dim) = (5usize, 896usize, 128usize);
        let stride = q_dim + 2 * kv_dim;
        let qkv: Vec<f32> = (0..t * stride).map(|i| i as f32 * 0.01).collect();
        let qb = gpu.upload_f32(&qkv, "check.llm.split.qkv");
        let (q, k, v) = ops.split_qkv(&qb, t, q_dim, kv_dim);
        let gq = gpu.read_f32(&q, t * q_dim)?;
        let ck = gpu.read_f32(&k, t * kv_dim)?;
        let cv = gpu.read_f32(&v, t * kv_dim)?;
        let mut wq = Vec::new();
        let mut wk = Vec::new();
        let mut wv = Vec::new();
        for row in 0..t {
            let base = row * stride;
            wq.extend_from_slice(&qkv[base..base + q_dim]);
            wk.extend_from_slice(&qkv[base + q_dim..base + q_dim + kv_dim]);
            wv.extend_from_slice(&qkv[base + q_dim + kv_dim..base + stride]);
        }
        check("split_qkv_q", &gq, &wq, failures);
        check("split_qkv_k", &ck, &wk, failures);
        check("split_qkv_v", &cv, &wv, failures);

        let (t, ff) = (5usize, 256usize);
        let gu: Vec<f32> = (0..2 * t * ff)
            .map(|i| ((i as f32) * 0.013).sin() * 0.8)
            .collect();
        let gub = gpu.upload_f32(&gu, "check.llm.silupacked.gu");
        let y = ops.silu_mul_packed(&gub, t, ff);
        let got = gpu.read_f32(&y, t * ff)?;
        let want: Vec<f32> = (0..t)
            .flat_map(|r| {
                let gur = &gu[r * 2 * ff..(r + 1) * 2 * ff];
                (0..ff).map(move |c| {
                    let g = gur[c];
                    (g / (1.0 + (-g).exp())) * gur[ff + c]
                })
            })
            .collect();
        check("silu_mul_packed", &got, &want, failures);
    }

    for &(tok, group) in &[(6usize, 3usize), (2usize, 2usize)] {
        let heads = 16usize;
        let dim = 64usize;
        let hstride = heads * dim;
        let qkv: Vec<f32> = (0..tok * 3 * hstride)
            .map(|i| (i as f32 * 0.031).sin() * 0.4)
            .collect();
        let inv = (0..32)
            .map(|i| 10000f64.powf(-(2 * i) as f64 / 64.0) as f32)
            .collect::<Vec<_>>();
        let rope = RopeTables::from_inv_freq(&gpu, &inv, 8);
        let qb = gpu.upload_f32(&qkv, "check.fused.qkv");
        let yb = gpu.storage((tok * hstride * 4) as u64, "check.fused.attn");
        ops.small_group_rope_attend_into(&qb, &rope.cos, &rope.sin, &yb, tok, group, heads);
        let got = gpu.read_f32(&yb, tok * hstride)?;
        // Read the published tables back so the CPU reference is byte-for-byte
        // identical to the shader's cos/sin inputs.
        let cos_cpu = gpu.read_f32(&rope.cos, 8 * 32)?;
        let sin_cpu = gpu.read_f32(&rope.sin, 8 * 32)?;
        let want = fc::rope_attend_cpu(&qkv, &cos_cpu, &sin_cpu, tok, group, heads);
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_err < 2e-6 {
            println!(
                "PASS {:34} max_abs={max_err:.3e}",
                format!("group_rope_attend_t{tok}_g{group}")
            );
        } else {
            check(
                &format!("group_rope_attend_t{tok}_g{group}"),
                &got,
                &want,
                failures,
            );
        }
    }
    gpu.save_pipeline_cache();
    Ok(())
}

fn main() -> ExitCode {
    let device = match parse_args() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    let mut failures = 0usize;
    println!("== static shader validation ==");
    for spec in shaders::all_shaders() {
        match shaders::validate_shader_wgsl(&spec) {
            Ok(bytes) => println!("PASS {:34} wg_shm={bytes} B", spec.name),
            Err(e) => {
                eprintln!("FAIL {}: {e:#}", spec.name);
                failures += 1;
            }
        }
    }
    println!("== adapters ==");
    for line in gpu::list_adapters() {
        println!("{line}");
    }
    println!("== operator checks (device {device:?}) ==");
    let pref = match DevicePref::parse(&device) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    match gpu::Gpu::with_pref(pref) {
        Ok(gpu) => {
            if let Err(e) = run_op_checks(gpu, &mut failures) {
                eprintln!("error: {e:#}");
                failures += 1;
            }
            // gpu_check owns the only Gpu here; save inside run_op_checks would
            // require sharing it, so the pipeline save path covers persistence.
        }
        Err(e) => {
            eprintln!("error: no usable adapter for operator checks: {e:#}");
            failures += 1;
        }
    }
    if failures == 0 {
        println!("ALL CHECKS PASSED");
        ExitCode::SUCCESS
    } else {
        eprintln!("{failures} CHECK(S) FAILED");
        ExitCode::FAILURE
    }
}
