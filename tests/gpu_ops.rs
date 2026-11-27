//! GPU operator tests. All tests in this binary share one process-wide lock:
//! this machine has a single physical GPU and must never run two GPU tests at
//! once. On a headless machine the GPU tests skip cleanly.

use anyhow::Result;
use ming_tts_wgpu::gpu::{DevicePref, Gpu};
use ming_tts_wgpu::ops::{self, Lin};
use std::sync::Mutex;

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

#[test]
fn core_operator_gpu_cpu_parity() -> Result<()> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = try_gpu() else { return Ok(()) };
    let ops = ops::Ops::new(gpu.clone());

    let n = 1024;
    let x = (0..n).map(|i| ((i % 23) as f32) * 0.01).collect::<Vec<_>>();
    let w = (0..n).map(|i| 1.0 + ((i % 7) as f32) * 0.1).collect::<Vec<_>>();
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
    let lin = Lin { w: wbuf, b: bb, rows, in_features: k, id: 0 };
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
    assert!(max_rel(&got, &want) < 1e-4, "linear {}", max_rel(&got, &want));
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
    let lin = Lin { w: wb, b: bb, rows: n, in_features: n, id: 123 };
    let x1 = gpu.upload_f32(&vec![1.0f32; n], "test.x1");
    let x2 = gpu.upload_f32(&vec![2.0f32; n], "test.x2");
    let y = gpu.storage((n * 4) as u64, "test.y");
    // Deliberately pass the SAME (lin.id, x_slot=1, y_slot=2) cache key while
    // swapping the input buffer x1 -> x2 so run_cached MUST refresh the bind group.
    ops.linear_into_cached(&lin, &x1, &y, 1, 1, 2);
    let y1 = gpu.read_f32(&y, n)?;
    ops.linear_into_cached(&lin, &x2, &y, 1, 1, 2);
    let y2 = gpu.read_f32(&y, n)?;
    assert!((y1[0] - n as f32).abs() < 1e-2, "unexpected y1[0]={}", y1[0]);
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
