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
            _ => bail!("bf16 data length {} is not a multiple of 2", self.data.len()),
        }
        Ok(out)
    }

    /// Raw little-endian bf16 bytes, exactly as stored in the checkpoint.
    pub fn bf16_raw_bytes(&self) -> Result<&'a [u8]> {
        if self.dtype != DType::Bf16 {
            bail!("raw bf16 accessor requires bf16 weights");
        }
        if !self.data.len().is_multiple_of(2) {
            bail!("bf16 data length {} is not a multiple of 2", self.data.len());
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
        let file = std::fs::File::open(path)
            .with_context(|| format!("open {}", path.display()))?;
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
