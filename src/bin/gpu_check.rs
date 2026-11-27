//! Static shader validation plus GPU-vs-CPU parity checks for Stage 1.
//!
//! The shader registry runs on any machine; `--device` selects an adapter for
//! the operator checks. A machine with no usable adapter prints a clear error
//! for the operator section while still validating every shader.

use anyhow::{bail, Context, Result};
use ming_tts_wgpu::gpu::{self, DevicePref};
use ming_tts_wgpu::ops::{self, AttendParams, CfmStep, Lin, RopeTables};
use ming_tts_wgpu::shaders;
use std::process::ExitCode;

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
    let mut y = vec![0.0; x.len()];
    for r in 0..rows {
        let base = r * dim;
        let ss = x[base..base + dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (ss + 1e-6).sqrt();
        for d in 0..dim {
            y[base + d] = x[base + d] * scale * w[d];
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
            let mut m = f32::NEG_INFINITY;
            for pos in lo..=qpos {
                let mut s = 0.0;
                for d in 0..dim {
                    s += q[t * p.stride + head * dim + d]
                        * kc[(kv * p.cap + pos) * dim + d];
                }
                m = m.max(s * p.scale);
            }
            let mut den = 0.0;
            for pos in lo..=qpos {
                let mut s = 0.0;
                for d in 0..dim {
                    s += q[t * p.stride + head * dim + d]
                        * kc[(kv * p.cap + pos) * dim + d];
                }
                den += (s * p.scale - m).exp();
            }
            for d in 0..dim {
                let mut acc = 0.0;
                for pos in lo..=qpos {
                    let mut s = 0.0;
                    for dd in 0..dim {
                        s += q[t * p.stride + head * dim + dd]
                            * kc[(kv * p.cap + pos) * dim + dd];
                    }
                    acc += ((s * p.scale - m).exp() / den)
                        * vc[(kv * p.cap + pos) * dim + d];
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
    println!("caps: {:?}", gpu.caps);

    // RMSNorm.
    let rows = 3;
    let dim = 256;
    let x = (0..rows * dim).map(|i| i as f32 * 0.013 - 4.0).collect::<Vec<_>>();
    let w = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.1).collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "check.x");
    let wb = gpu.upload_f32(&w, "check.w");
    let rms = ops.rms(&xb, &wb, rows, dim);
    let rms = gpu.read_f32(&rms, x.len())?;
    check("rmsnorm", &rms, &rms_cpu(&x, &w, rows, dim), failures);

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
        let lin = Lin { w: wbuf, b: bb, rows, in_features: k, id: 0 };
        let yb = ops.linear(&lin, &xb, t)?;
        let got = gpu.read_f32(&yb, out_tokens * rows)?;
        check(
            name,
            &got,
            &linear_cpu(&x, &w, &b, rows, k, out_tokens, false, x_k),
            failures,
        );
    }

    // Tiled prefill path.
    {
        let (t, k, rows) = (65usize, 256usize, 128usize);
        let values = (0..rows * k)
            .map(|i| 0.02 + ((i % 41) as f32) * 0.002)
            .collect::<Vec<_>>();
        let mut w = Vec::with_capacity(values.len() * 2);
        for v in values {
            let bits = bf16_bits(v);
            w.push(bits as u8);
            w.push((bits >> 8) as u8);
        }
        let b = vec![0.0f32; rows];
        let x = (0..t * k)
            .map(|i| 0.05 + ((i % 23) as f32) * 0.004)
            .collect::<Vec<_>>();
        let xb = gpu.upload_f32(&x, "check.x");
        let wbuf = gpu.upload_bf16_bytes(&w, "check.w");
        let bb = gpu.upload_f32(&b, "check.b");
        let lin = Lin { w: wbuf, b: bb, rows, in_features: k, id: 0 };
        let yb = ops.linear_big(&lin, &xb, t)?;
        let got = gpu.read_f32(&yb, t * rows)?;
        check(
            "gemm_prefill_48x64",
            &got,
            &linear_cpu(&x, &w, &b, rows, k, t, false, k),
            failures,
        );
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
                    (0..dim / 2).map(|i| (p as f64 * inv[i] as f64).cos() as f32).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let s = (0..64)
                .flat_map(|p| {
                    (0..dim / 2).map(|i| (p as f64 * inv[i] as f64).sin() as f32).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            rope_cpu(&mut v, heads as usize, dim, interleaved, 0, tokens, row_base, &c, &s);
            v
        };
        let buf = gpu.upload_f32(&x, "check.rope");
        ops.rope_rows(&tables, &buf, heads as usize, interleaved, 0, tokens, row_base);
        x = gpu.read_f32(&buf, x.len())?;
        check(name, &x, &want, failures);
    }

    // KV write.
    {
        let (n_kv, cap, dim, tokens) = (2usize, 64usize, 64usize, 3usize);
        let src = (0..tokens * n_kv * dim).map(|i| i as f32 * 0.01).collect::<Vec<_>>();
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
    let attn_cases: [(&str, AttendParams, usize, usize); 5] = [
        ("attend_causal", AttendParams::causal(5, 0, 7, dim, stride, cap), q_heads, kv_heads),
        ("attend_window", AttendParams::causal(17, 0, 7, dim, stride, cap).with_window(64), q_heads, kv_heads),
        ("attend_full", AttendParams::full(5, dim, stride, cap), q_heads, kv_heads),
        ("attend_group", AttendParams::full(6, dim, stride, cap).with_group(3), q_heads, kv_heads),
        ("attend_gqa_7to1", AttendParams::causal(5, 0, 7, dim, stride, cap), q_heads, 2),
    ];
    for (name, p, nq, nkv) in attn_cases {
        let q = (0..p.t_q * stride).map(|i| ((i % 97) as f32) * 0.01).collect::<Vec<_>>();
        let kc = (0..(nq / p.heads_per_kv) * cap * dim)
            .map(|i| ((i % 89) as f32) * 0.01)
            .collect::<Vec<_>>();
        let vc = (0..kc.len()).map(|i| ((i % 83) as f32) * 0.01).collect::<Vec<_>>();
        let qb = gpu.upload_f32(&q, "check.q");
        let kb = gpu.upload_f32(&kc, "check.kc");
        let vb = gpu.upload_f32(&vc, "check.vc");
        let yb = ops.attend(&p, &qb, &kb, &vb, nq);
        let got = gpu.read_f32(&yb, p.t_q * stride)?;
        check(name, &got, &attention_cpu(&p, &q, &kc, &vc, nq, nkv), failures);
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
    let want = a.iter().zip(&b).map(|(x, y)| x / (1.0 + (-x).exp()) * y).collect::<Vec<_>>();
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
        n,
    });
    let got = gpu.read_f32(&yb, n)?;
    let want = vec![(1.0 + (1.0 - 0.5) * 2.0) * 0.5 + 0.25 * 0.25; n];
    check("cfm_step", &got, &want, failures);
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
