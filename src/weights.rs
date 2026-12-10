//! safetensors loader keeping weights as raw bf16 (zero-copy mmap views).
//!
//! The checkpoint stores bf16. We never convert to f16 (ASR project style):
//! bf16 -> f32 is a lossless 16-bit shift, done inside shaders, so the math
//! matches the Python fp32 path exactly while halving bus traffic.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Bf16,
    I64,
    Other,
}

impl DType {
    fn parse(descr: safetensors::tensor::Dtype) -> Self {
        use safetensors::tensor::Dtype as S;
        match descr {
            S::F32 => DType::F32,
            S::F16 => DType::F16,
            S::BF16 => DType::Bf16,
            S::I64 => DType::I64,
            _ => DType::Other,
        }
    }
}

#[derive(Clone, Debug)]
struct TensorMeta {
    shape: Vec<usize>,
    dtype: DType,
    offset: usize,
    len: usize,
}

/// A borrowed view into the mmap-backed checkpoint. No tensor bytes are copied
/// out of the file; GPU uploads read this slice directly.
#[derive(Clone, Copy)]
pub struct TensorView<'a> {
    pub shape: &'a [usize],
    pub dtype: DType,
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// bf16 -> f32 lossless widen; f32 passthrough.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        match self.dtype {
            DType::F32 => Ok(self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            DType::Bf16 => Ok(self.bf16_iter().collect()),
            DType::F16 => bail!("f16 weights are not used by this port (bf16 checkpoint)"),
            _ => bail!("unsupported dtype {:?} for f32 conversion", self.dtype),
        }
    }

    /// Raw bf16 bit patterns, for a backend that widens at use instead of at
    /// load. Widening `(bits as u32) << 16` is exact, so this is the same value
    /// `to_f32` yields — it just keeps the weight at two bytes in memory.
    pub fn to_bf16_bits(&self) -> Result<Vec<u16>> {
        if self.dtype != DType::Bf16 {
            bail!("bf16 bits requested for {:?}", self.dtype);
        }
        Ok(self
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    pub fn bf16_iter(&self) -> impl Iterator<Item = f32> + '_ {
        self.data.as_chunks::<2>().0.iter().map(|c| {
            let bits = (c[0] as u32) | ((c[1] as u32) << 8);
            f32::from_bits(bits << 16)
        })
    }

    /// Pack bf16 pairs into u32: low half = even column, high half = odd column.
    /// Odd element count is zero-padded (callers pad the activation to match).
    pub fn to_bf16_packed_u32(&self) -> Result<Vec<u32>> {
        if self.dtype != DType::Bf16 {
            bail!("packed u32 accessor requires bf16 weights");
        }
        let (words, rem) = self.data.as_chunks::<4>();
        let mut out = Vec::with_capacity(words.len() + usize::from(!rem.is_empty()));
        for c in words {
            out.push(
                (c[0] as u32)
                    | ((c[1] as u32) << 8)
                    | ((c[2] as u32) << 16)
                    | ((c[3] as u32) << 24),
            );
        }
        match rem {
            [] => {}
            [lo, hi] => out.push((*lo as u32) | ((*hi as u32) << 8)),
            _ => bail!(
                "bf16 data length {} is not a multiple of 2",
                self.data.len()
            ),
        }
        Ok(out)
    }

    /// Raw little-endian bf16 bytes, exactly as stored in the checkpoint.
    pub fn bf16_raw_bytes(&self) -> Result<&'a [u8]> {
        if self.dtype != DType::Bf16 {
            bail!("raw bf16 accessor requires bf16 weights");
        }
        if !self.data.len().is_multiple_of(2) {
            bail!(
                "bf16 data length {} is not a multiple of 2",
                self.data.len()
            );
        }
        Ok(self.data)
    }
}

pub struct Weights {
    #[allow(dead_code)] // keeps the mapping alive for every TensorView
    mmap: Arc<Mmap>,
    map: HashMap<String, TensorMeta>,
}

impl Weights {
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let st = SafeTensors::deserialize(&mmap).context("parse safetensors")?;
        let mut map = HashMap::new();
        for (name, view) in st.iter() {
            map.insert(
                name.to_string(),
                TensorMeta {
                    shape: view.shape().to_vec(),
                    dtype: DType::parse(view.dtype()),
                    offset: view.data().as_ptr() as usize - mmap.as_ptr() as usize,
                    len: view.data().len(),
                },
            );
        }
        Ok(Self { mmap, map })
    }

    pub fn get(&self, name: &str) -> Result<TensorView<'_>> {
        let meta = self
            .map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(TensorView {
            shape: &meta.shape,
            dtype: meta.dtype,
            data: &self.mmap[meta.offset..meta.offset + meta.len],
        })
    }
}

/// bf16 bit widen used everywhere (single source of truth for the semantics).
#[inline]
pub fn bf16_widen(u: u32) -> f32 {
    f32::from_bits(u << 16)
}

/// Checked IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
///
/// Returns `None` for non-finite inputs and for any magnitude above the f16
/// maximum (65504). Weights are the only values allowed through this path;
/// activations and accumulators stay f32.
pub fn f32_to_f16_checked(v: f32) -> Option<u16> {
    if !v.is_finite() || v.abs() > 65504.0 {
        return None;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    // Binary32 subnormal values (|v| < 2^-126) are far below the f16
    // subnormal range; they round to signed zero.
    if exp == 0 {
        return Some(sign);
    }
    let sig = 0x0080_0000u32 | (bits & 0x007f_ffff);
    let unbiased = exp - 127;

    if unbiased >= -14 {
        // Normal f16: keep the leading 1 implicit and round the 13 mantissa
        // bits thrown away, with ties to even.
        let frac_bits = sig & 0x007f_ffff;
        let half = (frac_bits >> 12) & 1;
        let sticky = frac_bits & 0x0fff != 0;
        let mut frac = frac_bits >> 13;
        if half != 0 && (sticky || frac & 1 != 0) {
            frac += 1;
        }
        let mut exp16 = (unbiased + 15) as u32;
        if frac == 0x400 {
            frac = 0;
            exp16 += 1;
        }
        if exp16 >= 31 {
            return None;
        }
        Some(sign | ((exp16 << 10) as u16) | frac as u16)
    } else {
        // Subnormal f16: value = sig * 2^(unbiased-23), one f16 ulp is
        // 2^-24, so the encoded significand is sig * 2^(unbiased+1).
        let shift = (-unbiased - 1) as u32;
        if shift > 24 {
            return Some(sign);
        }
        let half = (sig >> (shift - 1)) & 1;
        let sticky = sig & ((1u32 << (shift - 1)) - 1) != 0;
        let mut mant = sig >> shift;
        if half != 0 && (sticky || mant & 1 != 0) {
            mant += 1;
        }
        Some(sign | mant as u16)
    }
}

/// IEEE-754 binary16 -> binary32 decode (used by CPU reference checks).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    let mag = match exp {
        0 => (frac as f32) * 2f32.powi(-24),
        31 => {
            let payload = f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
            return if frac == 0 {
                payload
            } else {
                payload + f32::from_bits(frac << 13)
            };
        }
        _ => ((0x400u32 | frac) as f32) * 2f32.powi(exp - 25),
    };
    f32::from_bits(sign | mag.to_bits())
}

/// Convert raw little-endian BF16 weights to little-endian F16 bytes.
/// Returns `None` as soon as one element is non-finite or exceeds f16 range.
pub fn bf16_bytes_to_f16_checked(bf16_bytes: &[u8]) -> Option<Vec<u8>> {
    if !bf16_bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(bf16_bytes.len());
    for pair in bf16_bytes.as_chunks::<2>().0 {
        let u = (pair[0] as u32) | ((pair[1] as u32) << 8);
        let bits = f32_to_f16_checked(bf16_widen(u))?;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for &v in values {
            out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        out
    }

    #[test]
    fn f32_to_f16_exact_and_rejected_values() {
        assert_eq!(f32_to_f16_checked(0.0), Some(0x0000));
        assert_eq!(f32_to_f16_checked(-0.0), Some(0x8000));
        assert_eq!(f32_to_f16_checked(1.0), Some(0x3c00));
        assert_eq!(f32_to_f16_checked(-1.5), Some(0xbe00));
        assert_eq!(f32_to_f16_checked(f32::from_bits(1)), Some(0x0000));
        assert_eq!(f32_to_f16_checked(65504.0), Some(0x7bff));
        assert_eq!(f32_to_f16_checked(-65504.0), Some(0xfbff));
        for v in [65504.004f32, 65520.0, 7.44e4, f32::INFINITY, f32::NAN] {
            assert_eq!(f32_to_f16_checked(v), None, "value {v:?}");
            assert_eq!(f32_to_f16_checked(-v), None, "negative {v:?}");
        }
    }

    #[test]
    fn f32_to_f16_subnormals_and_ties() {
        assert_eq!(f32_to_f16_checked(2f32.powi(-14)), Some(0x0400));
        assert_eq!(f32_to_f16_checked(2f32.powi(-15)), Some(0x0200));
        assert_eq!(f32_to_f16_checked(2f32.powi(-23)), Some(0x0002));
        assert_eq!(f32_to_f16_checked(2f32.powi(-24)), Some(0x0001));
        assert_eq!(f32_to_f16_checked(-2f32.powi(-24)), Some(0x8001));
        assert_eq!(f32_to_f16_checked(2f32.powi(-25)), Some(0x0000));
        // Tie between 1.0 and 1+2^-9: round to even (1.0).
        assert_eq!(f32_to_f16_checked(1.0 + 2f32.powi(-11)), Some(0x3c00));
        // Tie between 1+2^-10 and 1+2*2^-10: round to even (the latter).
        assert_eq!(f32_to_f16_checked(1.0 + 3.0 * 2f32.powi(-11)), Some(0x3c02));
        // A subnormal tie: 1.5 * 2^-24 rounds to the even 2 * 2^-24.
        assert_eq!(f32_to_f16_checked(1.5 * 2f32.powi(-24)), Some(0x0002));
    }

    #[test]
    fn f16_roundtrip_and_bf16_conversion() {
        for bits in [
            0x0000u16, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbe00, 0x7bff, 0xfbff,
        ] {
            let v = f16_to_f32(bits);
            assert_eq!(f32_to_f16_checked(v), Some(bits));
        }
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0xfc00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());

        let values = [
            0.0f32,
            -1.5,
            1.0,
            214.0,
            -214.0,
            2f32.powi(-14),
            0.02 + 41.0 * 0.002,
        ];
        let bytes = bf16_bytes(&values);
        let f16 = bf16_bytes_to_f16_checked(&bytes).expect("normal bf16 weights");
        assert_eq!(f16.len(), bytes.len());
        for (i, &v) in values.iter().enumerate() {
            let bits = u16::from_le_bytes([f16[2 * i], f16[2 * i + 1]]);
            assert_eq!(f16_to_f32(bits), bf16_widen((v.to_bits() >> 16) & 0xffff));
        }
        assert_eq!(bf16_bytes_to_f16_checked(&[1u8]), None);
        let mut bad = bf16_bytes(&[1.0]);
        bad.extend_from_slice(&bf16_bytes(&[7.44e4]));
        assert_eq!(bf16_bytes_to_f16_checked(&bad), None);
    }
}
