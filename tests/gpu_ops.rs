//! GPU operator tests. All tests in this binary share one process-wide lock:
//! this machine has a single physical GPU and must never run two GPU tests at
//! once. On a headless machine the GPU tests skip cleanly.

use anyhow::Result;
use ming_tts_wgpu::gpu::{DevicePref, Gpu};
use ming_tts_wgpu::ops::{self, AttendParams, Lin};
use ming_tts_wgpu::weights::{bf16_bytes_to_f16_checked, f16_to_f32};
use std::sync::Mutex;

mod fused_common;
use fused_common as fc;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn try_gpu() -> Option<Gpu> {
    let pref = std::env::var("MING_DEVICE")
        .ok()
        .and_then(|s| DevicePref::parse(&s).ok())
        .unwrap_or(DevicePref::Auto);
    match Gpu::with_pref(pref) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            println!("[skip] no GPU adapter: {e:#}");
            None
        }
    }
}

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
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
        .fold(0.0f64, f64::max)
}

fn bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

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

fn linear_cpu(x: &[f32], w: &[u8], b: &[f32], rows: usize, k: usize, tokens: usize) -> Vec<f32> {
    let mut y = vec![0.0; tokens * rows];
    for tok in 0..tokens {
        for r in 0..rows {
            let mut s = b[r];
            for i in 0..k {
                let byte = 2 * (r * k + i);
                let bits = (w[byte] as u32) | ((w[byte + 1] as u32) << 8);
                s += f32::from_bits(bits << 16) * x[tok * k + i];
            }
            y[tok * rows + r] = s;
        }
    }
    y
}

fn attention_cpu(p: &AttendParams, q: &[f32], kc: &[f32], vc: &[f32], n_q: usize) -> Vec<f32> {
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
            let qrow = &q[t * p.stride + head * dim..t * p.stride + (head + 1) * dim];
            let mut scores = Vec::new();
            for pos in lo..=qpos {
                let mut s = 0.0;
                for d in 0..dim {
                    s += qrow[d] * kc[(kv * p.cap + pos) * dim + d];
                }
                scores.push(s * p.scale);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let den = scores.iter().map(|s| (s - m).exp()).sum::<f32>();
            for d in 0..dim {
                let mut acc = 0.0;
                for (j, s) in scores.iter().enumerate() {
                    acc += ((s - m).exp() / den) * vc[(kv * p.cap + lo + j) * dim + d];
                }
                y[t * p.stride + head * dim + d] = acc;
            }
        }
    }
    y
}

#[test]
fn core_operator_gpu_cpu_parity() -> Result<()> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = try_gpu() else { return Ok(()) };
    let ops = ops::Ops::new(gpu.clone());

    let n = 1024;
    let x = (0..n).map(|i| ((i % 23) as f32) * 0.01).collect::<Vec<_>>();
    let w = (0..n)
        .map(|i| 1.0 + ((i % 7) as f32) * 0.1)
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "test.x");
    let wb = gpu.upload_f32(&w, "test.w");
    let y = gpu.read_f32(&ops.rms(&xb, &wb, 4, 256), n)?;
    let want: Vec<f32> = (0..n)
        .map(|i| {
            let row = i / 256;
            let ss = x[row * 256..(row + 1) * 256]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                / 256.0;
            let scale = 1.0 / (ss + 1e-6).sqrt();
            x[i] * scale * w[i % 256]
        })
        .collect();
    assert!(max_rel(&y, &want) < 1e-4, "rmsnorm {}", max_rel(&y, &want));

    // Non-zero source row, 896 wide, with a 7.44e4 outlier channel.
    let dim = 896usize;
    let x = (0..4 * dim)
        .map(|i| ((i % 31) as f32) * 0.01)
        .collect::<Vec<_>>();
    let mut w = (0..dim)
        .map(|i| 1.0 + (i % 7) as f32 * 0.1)
        .collect::<Vec<_>>();
    w[3] = 7.44e4;
    let xb = gpu.upload_f32(&x, "test.ro.x");
    let wb = gpu.upload_f32(&w, "test.ro.w");
    let yb = gpu.storage((dim * 4) as u64, "test.ro.y");
    ops.rms_row_offset_into(&xb, &wb, &yb, 1, dim, 2);
    let got = gpu.read_f32(&yb, dim)?;
    let ss = x[2 * dim..3 * dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
    let scale = 1.0 / (ss + 1e-6).sqrt();
    let want = (0..dim)
        .map(|i| x[2 * dim + i] * scale * w[i])
        .collect::<Vec<_>>();
    assert!(
        max_rel(&got, &want) < 1e-4,
        "rmsnorm_row_offset {}",
        max_rel(&got, &want)
    );

    // Two named source rows into rows 0 and 1 of the output.
    let dim = 1024usize;
    let x = (0..8 * dim)
        .map(|i| (i as f32 * 0.017).sin())
        .collect::<Vec<_>>();
    let w = (0..dim)
        .map(|i| 1.0 + (i % 13) as f32 * 0.07)
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "test.r2.x");
    let wb = gpu.upload_f32(&w, "test.r2.w");
    let got = gpu.read_f32(&ops.rms_two_rows(&xb, &wb, dim, 2, 5), 2 * dim)?;
    let mut want = Vec::with_capacity(2 * dim);
    for r in [2usize, 5usize] {
        let ss = x[r * dim..(r + 1) * dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (ss + 1e-6).sqrt();
        want.extend((0..dim).map(|i| x[r * dim + i] * scale * w[i]));
    }
    assert!(
        max_rel(&got, &want) < 1e-4,
        "rmsnorm_two_rows {}",
        max_rel(&got, &want)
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
    let zb = gpu.upload_f32(&z, "test.stop.z");
    let wb = gpu.upload_f32(&w, "test.stop.w");
    let bb = gpu.upload_f32(&b, "test.stop.b");
    let ob = gpu.storage(8, "test.stop.out");
    ops.stop_head_into(&zb, &wb, &bb, &ob, dim);
    let got = gpu.read_f32(&ob, 2)?;
    let want = (0..2)
        .map(|r| b[r] + (0..dim).map(|i| z[i] * w[r * dim + i]).sum::<f32>())
        .collect::<Vec<_>>();
    assert!(
        max_rel(&got, &want) < 1e-4,
        "stop_head_f32 {}",
        max_rel(&got, &want)
    );

    // CFM step with a non-zero offset into the persistent noise table.
    let n = 64usize;
    let sde_off = 128usize;
    let pred = (0..n).map(|i| 1.0 + i as f32 * 0.01).collect::<Vec<_>>();
    let null = (0..n).map(|i| 0.5 - i as f32 * 0.003).collect::<Vec<_>>();
    let sde = (0..sde_off + n)
        .map(|i| i as f32 * 0.001)
        .collect::<Vec<_>>();
    let pb = gpu.upload_f32(&pred, "test.pred2");
    let nb = gpu.upload_f32(&null, "test.null2");
    let sb = gpu.upload_f32(&sde, "test.sde2");
    let yb = gpu.storage((n * 4) as u64, "test.y2");
    gpu.write_f32(&yb, &vec![0.0f32; n]);
    ops.cfm_step(&ops::CfmStep {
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
    assert!(
        max_rel(&got, &want) < 1e-4,
        "cfm_step_sde_off {}",
        max_rel(&got, &want)
    );

    // One dispatch appends the latent to a ring slot and to the history.
    let (step, dim) = (5usize, 64usize);
    let lat = (0..dim).map(|i| i as f32 * 0.125).collect::<Vec<_>>();
    let lb = gpu.upload_f32(&lat, "test.append.lat");
    let ring = gpu.storage((16 * dim * 4) as u64, "test.append.ring");
    let hist = gpu.storage((dim * 4) as u64, "test.append.hist");
    ops.append_latent_and_hist(&lb, &ring, &hist, step, dim);
    let ring_got = gpu.read_f32(&ring, 16 * dim)?;
    let hist_got = gpu.read_f32(&hist, dim)?;
    let mut want = vec![0.0f32; 16 * dim];
    want[step * dim..(step + 1) * dim].copy_from_slice(&lat);
    assert!(
        max_rel(&ring_got, &want) < 1e-4,
        "append_ring {}",
        max_rel(&ring_got, &want)
    );
    assert!(
        max_rel(&hist_got, &lat) < 1e-4,
        "append_hist {}",
        max_rel(&hist_got, &lat)
    );

    // Stage 2B fused kernels, checked on both adapters and subgroup settings.
    for &(tok, k, rows) in &[
        (6usize, 1024usize, 3072usize),
        (2usize, 1024usize, 3072usize),
    ] {
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "test.fused.rms");
        let x = fc::test_tokens(k, tok);
        let nw = fc::test_norm(k);
        let xb = gpu.upload_f32(&x, "test.fused.x");
        let nwb = gpu.upload_f32(&nw, "test.fused.nw");
        let yb = gpu.storage((tok * rows * 4) as u64, "test.fused.y");
        ops.rmsnorm_gemv_into(&xb, &nwb, &lin, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        let want = fc::rmsnorm_gemv_cpu(&x, &wb, &nw, &bias, rows, k, tok, false, false);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "rmsnorm_gemv_t{tok} {}",
            max_rel(&got, &want)
        );

        ops.rmsnorm_gemv_gelu_into(&xb, &nwb, &lin, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        let want = fc::rmsnorm_gemv_cpu(&x, &wb, &nw, &bias, rows, k, tok, true, false);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "rmsnorm_gemv_t{tok}_gelu {}",
            max_rel(&got, &want)
        );

        ops.rmsnorm_gemv_gelu_stable_into(&xb, &nwb, &lin, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        let want = fc::rmsnorm_gemv_cpu(&x, &wb, &nw, &bias, rows, k, tok, true, true);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "rmsnorm_gemv_t{tok}_stable {}",
            max_rel(&got, &want)
        );

        let (lin2, wb2, bias2) = fc::make_lin(&gpu, rows, k, 0, "test.fused.add");
        let res = fc::test_tokens(rows, tok);
        let rb = gpu.upload_f32(&res, "test.fused.res");
        ops.gemv_add_into(&xb, &lin2, &rb, &yb, tok, k);
        let got = gpu.read_f32(&yb, tok * rows)?;
        let want = fc::gemv_add_cpu(&x, &wb2, &bias2, &res, rows, k, tok);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "gemv_add_t{tok}_K{k} {}",
            max_rel(&got, &want)
        );
    }
    {
        // Guard against native tanh overflow (inf/inf -> NaN on Metal / WARP).
        let large = vec![-50.0f32, -20.0, 0.0, 20.0, 50.0];
        let lb = gpu.upload_f32(&large, "test.gelu.large");
        let got = gpu.read_f32(&ops.gelu(&lb, large.len()), large.len())?;
        let want: Vec<f32> = large
            .iter()
            .copied()
            .map(|v| 0.5 * v * (1.0 + (v * 0.797_884_6 * (1.0 + 0.044715 * v * v)).tanh()))
            .collect();
        assert!(
            max_rel(&got, &want) < 1e-4,
            "gelu_large {}",
            max_rel(&got, &want)
        );
    }
    // The feed-forward out-projection uses K=4096.
    let (k, tok, rows) = (4096usize, 6usize, 1024usize);
    let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "test.fused.add4096");
    let x = fc::test_tokens(k, tok);
    let xb = gpu.upload_f32(&x, "test.fused.x4096");
    let res = fc::test_tokens(rows, tok);
    let rb = gpu.upload_f32(&res, "test.fused.res4096");
    let yb = gpu.storage((tok * rows * 4) as u64, "test.fused.y4096");
    ops.gemv_add_into(&xb, &lin, &rb, &yb, tok, k);
    let got = gpu.read_f32(&yb, tok * rows)?;
    let want = fc::gemv_add_cpu(&x, &wb, &bias, &res, rows, k, tok);
    assert!(
        max_rel(&got, &want) < 1e-4,
        "gemv_add_t6_K4096 {}",
        max_rel(&got, &want)
    );
    let tok = 2usize;
    let x = fc::test_tokens(k, tok);
    let xb = gpu.upload_f32(&x, "test.fused.x4096t2");
    let res = fc::test_tokens(rows, tok);
    let rb = gpu.upload_f32(&res, "test.fused.res4096t2");
    ops.gemv_add_into(&xb, &lin, &rb, &yb, tok, k);
    let got = gpu.read_f32(&yb, tok * rows)?;
    let want = fc::gemv_add_cpu(&x, &wb, &bias, &res, rows, k, tok);
    assert!(
        max_rel(&got, &want) < 1e-4,
        "gemv_add_t2_K4096 {}",
        max_rel(&got, &want)
    );

    // Stage 2C fused LLM decode kernels. Each is checked against the same
    // f32 CPU reference used by gpu_check.
    {
        let (k, rows) = (896usize, 1152usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "test.llm.rmsnorm");
        let x = fc::test_tokens(k, 1);
        let nw = fc::test_norm(k);
        let xb = gpu.upload_f32(&x, "test.llm.rmsnorm.x");
        let nwb = gpu.upload_f32(&nw, "test.llm.rmsnorm.nw");
        let yb = gpu.storage((rows * 4) as u64, "test.llm.rmsnorm.y");
        ops.rmsnorm_gemv_t1_into(&xb, &nwb, &lin, &yb, k);
        let got = gpu.read_f32(&yb, rows)?;
        let want = fc::rmsnorm_gemv_t1_cpu(&x, &wb, &nw, &bias, rows, k);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "rmsnorm_gemv_t1 {}",
            max_rel(&got, &want)
        );
    }
    {
        // Ming layer-3 stress test: one activation channel at 7.44e4.
        let (k, rows) = (896usize, 1152usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "test.llm.outlier");
        let mut x = fc::test_tokens(k, 1);
        x[37] = 7.44e4;
        let nw = fc::test_norm(k);
        let xb = gpu.upload_f32(&x, "test.llm.outlier.x");
        let nwb = gpu.upload_f32(&nw, "test.llm.outlier.nw");
        let yb = gpu.storage((rows * 4) as u64, "test.llm.outlier.y");
        ops.rmsnorm_gemv_t1_into(&xb, &nwb, &lin, &yb, k);
        let got = gpu.read_f32(&yb, rows)?;
        let want = fc::rmsnorm_gemv_t1_cpu(&x, &wb, &nw, &bias, rows, k);
        assert!(
            got.iter().all(|v| v.is_finite()),
            "rmsnorm_gemv_t1_outlier_74400 produced non-finite output"
        );
        assert!(
            max_rel(&got, &want) < 1e-4,
            "rmsnorm_gemv_t1_outlier_74400 {}",
            max_rel(&got, &want)
        );
    }
    {
        let (k, rows) = (896usize, 896usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, k, 0, "test.llm.gemvadd");
        let x = fc::test_tokens(k, 1);
        let res = fc::test_tokens(rows, 1);
        let xb = gpu.upload_f32(&x, "test.llm.gemvadd.x");
        let rb = gpu.upload_f32(&res, "test.llm.gemvadd.res");
        let yb = gpu.storage((rows * 4) as u64, "test.llm.gemvadd.y");
        ops.gemv_t1_add_into(&xb, &lin, &rb, &yb, k);
        let got = gpu.read_f32(&yb, rows)?;
        let want = fc::gemv_add_cpu(&x, &wb, &bias, &res, rows, k, 1);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "gemv_t1_add {}",
            max_rel(&got, &want)
        );
    }
    {
        let (ff, rows) = (4864usize, 896usize);
        let (lin, wb, bias) = fc::make_lin(&gpu, rows, ff, 0, "test.llm.siludown");
        let mut gu = fc::test_tokens(2 * ff, 1);
        for i in 0..ff {
            gu[ff + i] = ((i as f32) * 0.013).cos() * 0.7;
        }
        let res = fc::test_tokens(rows, 1);
        let gub = gpu.upload_f32(&gu, "test.llm.siludown.gu");
        let rb = gpu.upload_f32(&res, "test.llm.siludown.res");
        let yb = gpu.storage((rows * 4) as u64, "test.llm.siludown.y");
        ops.silu_down_add_t1_into(&gub, &lin, &rb, &yb, ff);
        let got = gpu.read_f32(&yb, rows)?;
        let want = fc::silu_down_add_t1_cpu(&gu, &wb, &bias, &res, rows, ff);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "silu_down_add_t1 {}",
            max_rel(&got, &want)
        );
    }
    {
        let (q_heads, kv_heads, cap, dim) = (14usize, 2usize, 64usize, 64usize);
        let q_dim = q_heads * dim;
        let kv_dim = kv_heads * dim;
        let inv = (0..32)
            .map(|i| 1e6f64.powf((2 * i) as f64 / 64.0).recip() as f32)
            .collect::<Vec<_>>();
        let rope = ops::RopeTables::from_inv_freq(&gpu, &inv, cap);
        let cos_cpu = gpu.read_f32(&rope.cos, cap * 32)?;
        let sin_cpu = gpu.read_f32(&rope.sin, cap * 32)?;
        let kc = gpu.storage((kv_heads * cap * dim * 4) as u64, "test.llm.gqa.kc");
        let vc = gpu.storage((kv_heads * cap * dim * 4) as u64, "test.llm.gqa.vc");
        let mut kc_cpu = vec![0.0f32; kv_heads * cap * dim];
        let mut vc_cpu = vec![0.0f32; kv_heads * cap * dim];
        for pos in 0..=37usize {
            let qkv: Vec<f32> = (0..q_dim + 2 * kv_dim)
                .map(|i| ((i as f32 + pos as f32 * 7.0) * 0.031).sin() * 0.6)
                .collect();
            let qb = gpu.upload_f32(&qkv, "test.llm.gqa.qkv");
            let yb = gpu.storage((q_dim * 4) as u64, "test.llm.gqa.attn");
            ops.rope_kv_attend_gqa_t1_into(&qb, &rope, &kc, &vc, &yb, pos, q_heads, kv_heads, cap);
            let got_attn = gpu.read_f32(&yb, q_dim)?;
            let got_kc = gpu.read_f32(&kc, kv_heads * cap * dim)?;
            let got_vc = gpu.read_f32(&vc, kv_heads * cap * dim)?;
            let (want_attn, want_kc, want_vc) = fc::rope_kv_attend_gqa_t1_cpu(
                &qkv, &cos_cpu, &sin_cpu, &kc_cpu, &vc_cpu, q_heads, kv_heads, cap, pos,
            );
            if [0, 1, 16, 37].contains(&pos) {
                let max_abs = got_attn
                    .iter()
                    .zip(&want_attn)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    got_attn.iter().all(|v| v.is_finite()),
                    "gqa pos{pos} produced non-finite attn"
                );
                assert!(max_abs < 1e-5, "gqa pos{pos} attn max_abs={max_abs}");
                // Signed sin() V-sums cancel near zero on a few channels, so a
                // ~2e-7 (2-ULP) Metal/GPU exp/FMA difference can reach ~1.2e-4
                // relative while max_abs stays well below 1e-5.
                assert!(
                    max_rel(&got_attn, &want_attn) < 5e-4,
                    "gqa pos{pos} attn {}",
                    max_rel(&got_attn, &want_attn)
                );
                assert!(
                    max_rel(&got_kc, &want_kc) < 1e-4,
                    "gqa pos{pos} kc {}",
                    max_rel(&got_kc, &want_kc)
                );
                assert!(
                    max_rel(&got_vc, &want_vc) < 1e-4,
                    "gqa pos{pos} vc {}",
                    max_rel(&got_vc, &want_vc)
                );
            }
            kc_cpu = want_kc;
            vc_cpu = want_vc;
        }
    }
    {
        let (t, q_dim, kv_dim) = (5usize, 896usize, 128usize);
        let stride = q_dim + 2 * kv_dim;
        let qkv: Vec<f32> = (0..t * stride).map(|i| i as f32 * 0.01).collect();
        let qb = gpu.upload_f32(&qkv, "test.llm.split.qkv");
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
        assert!(
            max_rel(&gq, &wq) < 1e-4,
            "split_qkv_q {}",
            max_rel(&gq, &wq)
        );
        assert!(
            max_rel(&ck, &wk) < 1e-4,
            "split_qkv_k {}",
            max_rel(&ck, &wk)
        );
        assert!(
            max_rel(&cv, &wv) < 1e-4,
            "split_qkv_v {}",
            max_rel(&cv, &wv)
        );

        let (t, ff) = (5usize, 256usize);
        let gu: Vec<f32> = (0..2 * t * ff)
            .map(|i| ((i as f32) * 0.013).sin() * 0.8)
            .collect();
        let gub = gpu.upload_f32(&gu, "test.llm.silupacked.gu");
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
        assert!(
            max_rel(&got, &want) < 1e-4,
            "silu_mul_packed {}",
            max_rel(&got, &want)
        );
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
        let rope = ops::RopeTables::from_inv_freq(&gpu, &inv, 8);
        let qb = gpu.upload_f32(&qkv, "test.fused.qkv");
        let yb = gpu.storage((tok * hstride * 4) as u64, "test.fused.attn");
        ops.small_group_rope_attend_into(&qb, &rope.cos, &rope.sin, &yb, tok, group, heads);
        let got = gpu.read_f32(&yb, tok * hstride)?;
        let cos_cpu = gpu.read_f32(&rope.cos, 8 * 32)?;
        let sin_cpu = gpu.read_f32(&rope.sin, 8 * 32)?;
        let want = fc::rope_attend_cpu(&qkv, &cos_cpu, &sin_cpu, tok, group, heads);
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 2e-6,
            "group_rope_attend_t{tok}_g{group} max_abs={max_abs}"
        );
    }

    // Linear upsample, row packing and strided extraction.
    let (t_in, ch, scale) = (7usize, 32usize, 4usize);
    let x = (0..t_in * ch)
        .map(|i| (i as f32 * 0.017).sin())
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "test.upsample.x");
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
    assert!(max_rel(&got, &want) < 1e-4, "linear_upsample");

    let (t_frames, dim, patch) = (13usize, 32usize, 4usize);
    let p_count = t_frames.div_ceil(patch);
    let h = (0..t_frames * dim)
        .map(|i| i as f32 * 0.013 - 2.0)
        .collect::<Vec<_>>();
    let cls = (0..dim).map(|i| i as f32 * -0.021).collect::<Vec<_>>();
    let hb = gpu.upload_f32(&h, "test.cls.h");
    let cb = gpu.upload_f32(&cls, "test.cls.cls");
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
    assert!(max_rel(&got, &want) < 1e-4, "pack_cls_rows");

    let (count, dim, stride, offset) = (7usize, 32usize, 5usize, 4usize);
    let x = (0..(count * stride + offset) * dim)
        .map(|i| i as f32 * 0.011)
        .collect::<Vec<_>>();
    let xb = gpu.upload_f32(&x, "test.strided.x");
    let got = gpu.read_f32(
        &ops.extract_strided_rows(&xb, count, dim, stride, offset),
        count * dim,
    )?;
    let want: Vec<f32> = (0..count)
        .flat_map(|r| x[(r * stride + offset) * dim..(r * stride + offset + 1) * dim].to_vec())
        .collect();
    assert!(max_rel(&got, &want) < 1e-4, "extract_strided_rows_vae");
    let (count, dim, stride, offset) = (7usize, 32usize, 2usize, 0usize);
    let xb = gpu.upload_f32(&x, "test.strided2.x");
    let got = gpu.read_f32(
        &ops.extract_strided_rows(&xb, count, dim, stride, offset),
        count * dim,
    )?;
    let want: Vec<f32> = (0..count)
        .flat_map(|r| x[(r * stride + offset) * dim..(r * stride + offset + 1) * dim].to_vec())
        .collect();
    assert!(max_rel(&got, &want) < 1e-4, "extract_strided_rows_agg");

    let (n, dim) = (5usize, 32usize);
    let word = (0..dim).map(|i| i as f32 * 0.031).collect::<Vec<_>>();
    let x = (0..n * dim)
        .map(|i| i as f32 * -0.019 + 1.0)
        .collect::<Vec<_>>();
    let wb = gpu.upload_f32(&word, "test.agg.word");
    let xb = gpu.upload_f32(&x, "test.agg.x");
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
    assert!(max_rel(&got, &want) < 1e-4, "pack_agg_batch");

    // General vec4 GEMM: aligned and row-tail shapes.
    for (name, t, k, rows) in [
        ("gemm_bf16_64x64", 65usize, 256usize, 128usize),
        ("gemm_bf16_64x64_tail", 73, 144, 130),
    ] {
        let values = (0..rows * k)
            .map(|i| 0.02 + (i % 41) as f32 * 0.002)
            .collect::<Vec<_>>();
        let mut w = Vec::with_capacity(values.len() * 2);
        for v in values {
            let bits = bf16_bits(v);
            w.extend_from_slice(&bits.to_le_bytes());
        }
        let b = (0..rows).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
        let x = (0..t * k)
            .map(|i| 0.05 + (i % 23) as f32 * 0.004)
            .collect::<Vec<_>>();
        let xb = gpu.upload_f32(&x, "test.gemm.x");
        let wbuf = gpu.upload_bf16_bytes(&w, "test.gemm.w");
        let bb = gpu.upload_f32(&b, "test.gemm.b");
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
        let want = linear_cpu(&x, &w, &b, rows, k, t);
        assert!(
            max_rel(&got, &want) < 1e-4,
            "{name} {}",
            max_rel(&got, &want)
        );
    }

    // Weights-only f16 GEMM: use the same production `linear_big` dispatch.
    if ops.use_f16() {
        for (name, t, k, rows) in [
            ("gemm_f16w_64x64", 65usize, 256usize, 128usize),
            ("gemm_f16w_64x64_tail", 73, 144, 130),
        ] {
            let values = (0..rows * k)
                .map(|i| 0.02 + (i % 41) as f32 * 0.002)
                .collect::<Vec<_>>();
            let mut w = Vec::with_capacity(values.len() * 2);
            for v in values {
                w.extend_from_slice(&bf16_bits(v).to_le_bytes());
            }
            let b = (0..rows).map(|i| i as f32 * 0.001).collect::<Vec<_>>();
            let x = (0..t * k)
                .map(|i| 0.05 + (i % 23) as f32 * 0.004)
                .collect::<Vec<_>>();
            let xb = gpu.upload_f32(&x, "test.f16w.x");
            let bb = gpu.upload_f32(&b, "test.f16w.b");
            let w_f16 = bf16_bytes_to_f16_checked(&w).expect("f16 test weights");
            let lin = Lin {
                w: gpu.upload_bf16_bytes(&w, "test.f16w.w"),
                w_f16: Some(gpu.upload_bf16_bytes(&w_f16, "test.f16w.w.f16")),
                b: bb,
                rows,
                in_features: k,
                id: 0,
            };
            let yb = ops.linear_big(&lin, &xb, t)?;
            let got = gpu.read_f32(&yb, t * rows)?;
            let want = linear_cpu_f16w(&x, &w, &b, rows, k, t);
            assert!(
                max_rel(&got, &want) < 1e-4,
                "{name} {}",
                max_rel(&got, &want)
            );
        }
    } else {
        println!("SKIP gemm_f16w_64x64 (f16 disabled/unsupported)");
        println!("SKIP gemm_f16w_64x64_tail (f16 disabled/unsupported)");
    }

    // Online softmax beyond the old 512-token scratch limit.
    {
        let (t_q, q_heads, kv_heads, dim, cap) = (540usize, 14usize, 2usize, 64usize, 540usize);
        let stride = q_heads * dim;
        let p = AttendParams::causal(t_q, 0, q_heads / kv_heads, dim, stride, cap);
        let q = (0..p.t_q * stride)
            .map(|i| ((i % 97) as f32) * 0.01)
            .collect::<Vec<_>>();
        let kv_len = (q_heads / p.heads_per_kv) * cap * dim;
        let kc = (0..kv_len)
            .map(|i| ((i % 89) as f32) * 0.01)
            .collect::<Vec<_>>();
        let vc = (0..kv_len)
            .map(|i| ((i % 83) as f32) * 0.01)
            .collect::<Vec<_>>();
        let qb = gpu.upload_f32(&q, "test.attn540.q");
        let kb = gpu.upload_f32(&kc, "test.attn540.kc");
        let vb = gpu.upload_f32(&vc, "test.attn540.vc");
        let got = gpu.read_f32(&ops.attend(&p, &qb, &kb, &vb, q_heads), t_q * stride)?;
        let err = max_rel(&got, &attention_cpu(&p, &q, &kc, &vc, q_heads));
        assert!(err < 1e-4, "attend_long_540 {err}");
    }

    // A representative linear case (single-token vec4 path).
    let (k, rows) = (256usize, 64usize);
    let x = (0..k).map(|i| 0.05 + i as f32 * 0.001).collect::<Vec<_>>();
    let mut w = Vec::new();
    for i in 0..k * rows {
        let bits = (((i % 41) as f32 * 0.002 + 0.02).to_bits() >> 16) as u16;
        w.extend_from_slice(&bits.to_le_bytes());
    }
    let b = vec![0.0f32; rows];
    let xb = gpu.upload_f32(&x, "test.x");
    let wbuf = gpu.upload_bf16_bytes(&w, "test.w");
    let bb = gpu.upload_f32(&b, "test.b");
    let lin = Lin {
        w: wbuf,
        w_f16: None,
        b: bb,
        rows,
        in_features: k,
        id: 0,
    };
    let yb = ops.linear(&lin, &xb, 1)?;
    let got = gpu.read_f32(&yb, rows)?;
    let want: Vec<f32> = (0..rows)
        .map(|r| {
            (0..k)
                .map(|i| {
                    let bits = u16::from_le_bytes([w[2 * (r * k + i)], w[2 * (r * k + i) + 1]]);
                    f32::from_bits((bits as u32) << 16) * x[i]
                })
                .sum()
        })
        .collect();
    assert!(
        max_rel(&got, &want) < 1e-4,
        "linear {}",
        max_rel(&got, &want)
    );
    Ok(())
}

#[test]
fn cached_bind_refreshes_on_buffer_identity_change() -> Result<()> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = try_gpu() else { return Ok(()) };
    let ops = ops::Ops::new(gpu.clone());
    let n = 64;
    let mut w = Vec::with_capacity(n * n * 2);
    for _ in 0..n * n {
        w.extend_from_slice(&0x3f80u16.to_le_bytes()); // bf16 1.0
    }
    let wb = gpu.upload_bf16_bytes(&w, "test.w");
    let bb = gpu.upload_f32(&vec![0.0f32; n], "test.b");
    let lin = Lin {
        w: wb,
        w_f16: None,
        b: bb,
        rows: n,
        in_features: n,
        id: 123,
    };
    let x1 = gpu.upload_f32(&vec![1.0f32; n], "test.x1");
    let x2 = gpu.upload_f32(&vec![2.0f32; n], "test.x2");
    let y = gpu.storage((n * 4) as u64, "test.y");
    // Deliberately pass the SAME (lin.id, x_slot=1, y_slot=2) cache key while
    // swapping the input buffer x1 -> x2 so run_cached MUST refresh the bind group.
    ops.linear_into_cached(&lin, &x1, &y, 1, 1, 2);
    let y1 = gpu.read_f32(&y, n)?;
    ops.linear_into_cached(&lin, &x2, &y, 1, 1, 2);
    let y2 = gpu.read_f32(&y, n)?;
    assert!(
        (y1[0] - n as f32).abs() < 1e-2,
        "unexpected y1[0]={}",
        y1[0]
    );
    assert!(
        (y2[0] - 2.0 * y1[0]).abs() < 1e-2,
        "stale cached bind: y1={} vs y2={}",
        y1[0],
        y2[0]
    );
    Ok(())
}

#[test]
fn nested_bulk_upload_roundtrip() -> Result<()> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = try_gpu() else { return Ok(()) };
    gpu.begin_bulk_upload();
    gpu.begin_bulk_upload();
    let a = gpu.upload_f32(&[1.0, 2.0, 3.0, 4.0], "test.a");
    let _b = gpu.upload_u32(&[7, 8], "test.b");
    gpu.end_bulk_upload();
    // Still nested: no flush should have happened yet.
    gpu.end_bulk_upload();
    assert_eq!(gpu.read_f32(&a, 4)?, vec![1.0, 2.0, 3.0, 4.0]);
    let raw = gpu.read_f32(&_b, 1)?;
    let bytes: [u8; 4] = bytemuck::cast(raw[0].to_bits());
    let value = u32::from_le_bytes(bytes);
    assert_eq!(value, 7);
    Ok(())
}

#[test]
fn scratch_pool_reuse_is_correct() -> Result<()> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = try_gpu() else { return Ok(()) };
    let ops = ops::Ops::new(gpu.clone());
    let before = gpu.counters().0;
    let a = gpu.upload_f32(&vec![1.0f32; 1024], "test.pool.a");
    let b = gpu.upload_f32(&vec![2.0f32; 1024], "test.pool.b");
    {
        let y = gpu.alloc_scratch(4096, "test.scratch1");
        ops.add_into(&a, &b, &y, 1024);
        let got = gpu.read_f32(&y, 4)?;
        assert_eq!(got, vec![3.0; 4]);
    }
    {
        let y = gpu.alloc_scratch(4096, "test.scratch2");
        ops.add_into(&a, &b, &y, 1024);
        let got = gpu.read_f32(&y, 4)?;
        assert_eq!(got, vec![3.0; 4]);
    }
    let after = gpu.counters().0;
    assert!(after - before <= 4, "pool did not reuse scratch buffer");
    Ok(())
}
