//! ISTFT head (CPU side): irfft(n_fft) -> Hann window -> overlap-add ->
//! envelope normalisation with padding="same" -- a faithful port of
//! audio_tokenizer/istft.py (ISTFT.forward, non-streaming branch).
//!
//! Only ~12.5 frames per second of audio, so a CPU rustfft is far cheaper than
//! shipping an FFT kernel to Vulkan.

use rayon::prelude::*;
use rustfft::{num_complex::Complex32, FftPlanner};

pub struct Istft {
    n_fft: usize,
    hop: usize,
    win: Vec<f32>,
    pad: usize,
    plan: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl Istft {
    pub fn new(n_fft: usize, hop: usize, win: Vec<f32>) -> Self {
        assert_eq!(win.len(), n_fft, "window length must equal n_fft");
        let mut planner = FftPlanner::new();
        Self {
            n_fft,
            hop,
            win,
            pad: (n_fft - hop) / 2,
            plan: planner.plan_fft_inverse(n_fft),
        }
    }

    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// spec is row-major [t_frames][n_bins] as Complex32 (re, im): the layout
    /// torch gets after mag * (cos + j sin) and permute(0, 2, 1).
    /// Returns the trimmed waveform, length (T-1)*hop + win - 2*pad.
    pub fn forward(&self, spec: &[Complex32], t_frames: usize) -> Vec<f32> {
        let n = self.n_fft;
        let bins = self.n_bins();
        assert_eq!(spec.len(), t_frames * bins, "spec size mismatch");

        let out_len = (t_frames - 1) * self.hop + n;
        let mut y = vec![0f32; out_len];
        let mut env = vec![0f32; out_len];
        for t in 0..t_frames {
            let base = t * self.hop;
            for i in 0..n {
                let w = self.win[i];
                env[base + i] += w * w;
            }
        }

        let scratch_len = self.plan.get_inplace_scratch_len();
        let win = &self.win;
        let plan = &self.plan;
        let inv = 1.0 / n as f32;
        let frames: Vec<Vec<f32>> = (0..t_frames)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![Complex32::new(0.0, 0.0); n],
                        vec![Complex32::new(0.0, 0.0); scratch_len],
                    )
                },
                |(buf, scratch), t| {
                    let row = &spec[t * bins..(t + 1) * bins];
                    // Hermitian extension; torch.fft.irfft reads only .real of bin 0
                    // and of the Nyquist bin.
                    buf[0] = Complex32::new(row[0].re, 0.0);
                    buf[n / 2] = Complex32::new(row[n / 2].re, 0.0);
                    for k in 1..n / 2 {
                        let v = row[k];
                        buf[k] = v;
                        buf[n - k] = v.conj();
                    }
                    plan.process_with_scratch(buf, scratch);
                    (0..n).map(|i| buf[i].re * inv * win[i]).collect()
                },
            )
            .collect();
        // Deterministic serial overlap-add keeps the accumulation order
        // bit-for-bit identical to the original single-threaded path.
        for (t, frame) in frames.iter().enumerate() {
            let base = t * self.hop;
            for i in 0..n {
                y[base + i] += frame[i];
            }
        }

        let start = self.pad;
        let end = out_len - self.pad;
        let mut out = Vec::with_capacity(end - start);
        for i in start..end {
            out.push(y[i] / env[i]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_forward_matches_serial_reference() {
        let (n_fft, hop, t_frames) = (64usize, 16usize, 11usize);
        let win = (0..n_fft)
            .map(|i| (std::f32::consts::PI * i as f32 / n_fft as f32).sin().powi(2))
            .collect::<Vec<_>>();
        let bins = n_fft / 2 + 1;
        let spec: Vec<Complex32> = (0..t_frames * bins)
            .map(|i| {
                Complex32::new(
                    (i as f32 * 0.031).sin() * 0.8,
                    (i as f32 * 0.017).cos() * 0.4,
                )
            })
            .collect();
        let istft = Istft::new(n_fft, hop, win.clone());
        let got = istft.forward(&spec, t_frames);

        let mut planner = FftPlanner::new();
        let plan = planner.plan_fft_inverse(n_fft);
        let out_len = (t_frames - 1) * hop + n_fft;
        let mut y = vec![0f32; out_len];
        let mut env = vec![0f32; out_len];
        for t in 0..t_frames {
            let base = t * hop;
            for i in 0..n_fft {
                env[base + i] += win[i] * win[i];
            }
        }
        let mut buf = vec![Complex32::new(0.0, 0.0); n_fft];
        for t in 0..t_frames {
            let row = &spec[t * bins..(t + 1) * bins];
            buf[0] = Complex32::new(row[0].re, 0.0);
            buf[n_fft / 2] = Complex32::new(row[n_fft / 2].re, 0.0);
            for k in 1..n_fft / 2 {
                buf[k] = row[k];
                buf[n_fft - k] = row[k].conj();
            }
            plan.process(&mut buf);
            let base = t * hop;
            for i in 0..n_fft {
                y[base + i] += buf[i].re / n_fft as f32 * win[i];
            }
        }
        let pad = (n_fft - hop) / 2;
        let want: Vec<f32> = (pad..out_len - pad).map(|i| y[i] / env[i]).collect();
        assert_eq!(got.len(), want.len());
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 1e-6, "max_abs={max_abs}");
    }
}
