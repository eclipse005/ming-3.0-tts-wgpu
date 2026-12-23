//! Pure-Rust CAMPlus inference directly from `campplus.onnx`.
//!
//! The torch exporter already folded several BatchNorm layers into the
//! preceding Conv (`head.*`, `tdnn`/nonlinear, each layer's `nonlinear2` and
//! `transit3`/out_nonlinear), so those weights are applied as plain biased
//! Convs. The remaining 56 BatchNormalization nodes (52 `nonlinear1`,
//! `transit1..3`, `dense`) and the 52 CAMLayer segment pools are applied
//! explicitly, with their parameters read from the graph.
//!
//! Forward layout is channel-major (`[channels, time]`) throughout, matching
//! the ONNX graph's internal NCHW/NCL tensors. All shape, kernel, padding,
//! epsilon and segment-length values come from the ONNX attributes and are
//! validated at load time, so a graph that does not match this topology is
//! rejected instead of silently producing a different embedding.

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::path::Path;

use super::onnx::{Attribute, Graph, Node};

const FEAT_DIM: usize = 80;
const EMBED_DIM: usize = 192;
/// `linear1` output width: bn_size (4) * growth_rate (32).
const BN_CHANNELS: usize = 128;

// ---------------------------------------------------------------- helpers

fn op<'a>(graph: &'a Graph, name: &str, op_type: &str) -> Result<&'a Node> {
    let node = graph
        .node(name)
        .with_context(|| format!("campplus.onnx: missing node {name}"))?;
    ensure!(
        node.op_type == op_type,
        "campplus.onnx: node {name} is {}, expected {op_type}",
        node.op_type
    );
    Ok(node)
}

fn require_bias(graph: &Graph, name: &str) -> Result<()> {
    let node = graph
        .node(name)
        .with_context(|| format!("campplus.onnx: missing node {name}"))?;
    ensure!(
        node.input.get(2).is_some_and(|s| !s.is_empty()),
        "campplus.onnx: {name}: expected a folded bias input"
    );
    Ok(())
}

fn attr_int(node: &Node, name: &str, what: &str) -> Result<i64> {
    node.attr(name)
        .and_then(Attribute::int)
        .with_context(|| format!("{what}: missing integer attribute {name}"))
}

fn attr_ints(node: &Node, name: &str, what: &str) -> Result<Vec<i64>> {
    let attr = node
        .attr(name)
        .with_context(|| format!("{what}: missing attribute {name}"))?;
    ensure!(!attr.ints.is_empty(), "{what}: attribute {name} is empty");
    Ok(attr.ints.clone())
}

// ---------------------------------------------------------------- layers

/// Eval-mode BatchNormalization folded into a per-channel affine transform.
#[derive(Debug)]
struct Bn {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Bn {
    fn load(graph: &Graph, name: &str) -> Result<Self> {
        let node = op(graph, name, "BatchNormalization")?;
        ensure!(
            node.input.len() >= 5,
            "{name}: expected scale, bias, mean and variance inputs"
        );
        let eps = node
            .attr("epsilon")
            .and_then(Attribute::float)
            .unwrap_or(1e-5);
        let gamma = graph.f32_tensor(&node.input[1])?;
        let beta = graph.f32_tensor(&node.input[2])?;
        let mean = graph.f32_tensor(&node.input[3])?;
        let var = graph.f32_tensor(&node.input[4])?;
        let channels = gamma.len();
        ensure!(
            channels > 0
                && beta.len() == channels
                && mean.len() == channels
                && var.len() == channels,
            "{name}: inconsistent BN parameter lengths {channels}, {}, {}, {}",
            beta.len(),
            mean.len(),
            var.len()
        );
        let mut scale = Vec::with_capacity(channels);
        let mut shift = Vec::with_capacity(channels);
        for c in 0..channels {
            let s = gamma[c] / (var[c] + eps).sqrt();
            scale.push(s);
            shift.push(beta[c] - mean[c] * s);
        }
        Ok(Self { scale, shift })
    }

    fn channels(&self) -> usize {
        self.scale.len()
    }

    /// Apply in place to a `[channels, time]` buffer.
    fn apply(&self, x: &mut [f32], time: usize) {
        debug_assert_eq!(x.len(), self.scale.len() * time);
        x.par_chunks_mut(time).enumerate().for_each(|(c, row)| {
            let s = self.scale[c];
            let b = self.shift[c];
            for v in row {
                *v = *v * s + b;
            }
        });
    }

    /// BatchNorm followed by ReLU in one pass.
    fn apply_relu(&self, x: &mut [f32], time: usize) {
        debug_assert_eq!(x.len(), self.scale.len() * time);
        x.par_chunks_mut(time).enumerate().for_each(|(c, row)| {
            let s = self.scale[c];
            let b = self.shift[c];
            for v in row {
                let y = *v * s + b;
                *v = if y < 0.0 { 0.0 } else { y };
            }
        });
    }
}

fn relu(x: &mut [f32]) {
    x.par_iter_mut().for_each(|v| {
        if *v < 0.0 {
            *v = 0.0;
        }
    });
}

/// `out[t] += w * src[t * stride + offset]` over the positions whose source
/// index lands inside `src` and `out`.
#[inline]
fn axpy_strided(out: &mut [f32], src: &[f32], w: f32, stride: usize, offset: isize) {
    let t_out = out.len();
    let t_in = src.len();
    let lo = if offset < 0 {
        ((-offset) as usize).div_ceil(stride)
    } else {
        0
    };
    let lo = lo.min(t_out);
    let hi = if t_in as isize - 1 - offset < 0 {
        0
    } else {
        (((t_in as isize - 1 - offset) as usize) / stride + 1).min(t_out)
    };
    if lo >= hi {
        return;
    }
    if stride == 1 {
        let src_lo = (lo as isize + offset) as usize;
        for (dst, &s) in out[lo..hi].iter_mut().zip(&src[src_lo..src_lo + (hi - lo)]) {
            *dst += w * s;
        }
    } else {
        for (offset_t, dst) in out[lo..hi].iter_mut().enumerate() {
            let src_idx = ((lo + offset_t) * stride) as isize + offset;
            *dst += w * src[src_idx as usize];
        }
    }
}

#[derive(Debug)]
struct Conv1d {
    weight: Vec<f32>, // [cout, cin, kernel]
    bias: Vec<f32>,   // [cout]
    cin: usize,
    cout: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
}

impl Conv1d {
    fn load(graph: &Graph, name: &str) -> Result<Self> {
        let node = op(graph, name, "Conv")?;
        let kernel = attr_ints(node, "kernel_shape", name)?;
        let strides = attr_ints(node, "strides", name)?;
        let dilations = attr_ints(node, "dilations", name)?;
        let pads = attr_ints(node, "pads", name)?;
        ensure!(
            kernel.len() == 1 && strides.len() == 1 && dilations.len() == 1 && pads.len() == 2,
            "{name}: expected 1-D Conv attributes"
        );
        ensure!(pads[0] == pads[1], "{name}: asymmetric padding {pads:?}");
        let group = node.attr("group").and_then(Attribute::int).unwrap_or(1);
        ensure!(
            group == 1,
            "{name}: grouped Conv (group={group}) is not supported"
        );
        ensure!(node.input.len() >= 2, "{name}: Conv has no weight input");
        let dims = graph.tensor_dims(&node.input[1])?;
        ensure!(
            dims.len() == 3,
            "{name}: expected a [cout, cin, kernel] weight, got {dims:?}"
        );
        let (cout, cin, k) = (dims[0], dims[1], dims[2]);
        ensure!(
            k == kernel[0] as usize,
            "{name}: weight kernel {k} != kernel_shape {}",
            kernel[0]
        );
        let weight = graph.f32_tensor(&node.input[1])?;
        ensure!(
            weight.len() == cout * cin * k,
            "{name}: weight has {} values, expected {}",
            weight.len(),
            cout * cin * k
        );
        let bias = match node.input.get(2) {
            Some(tensor) if !tensor.is_empty() => {
                let bias = graph.f32_tensor(tensor)?;
                ensure!(
                    bias.len() == cout,
                    "{name}: bias has {} values, expected {cout}",
                    bias.len()
                );
                bias
            }
            _ => vec![0.0; cout],
        };
        let stride = strides[0] as usize;
        let dilation = dilations[0] as usize;
        let pad = pads[0] as usize;
        ensure!(stride > 0 && dilation > 0, "{name}: zero stride or dilation");
        Ok(Self {
            weight,
            bias,
            cin,
            cout,
            kernel: k,
            stride,
            dilation,
            pad,
        })
    }

    fn out_len(&self, t_in: usize) -> usize {
        let span = self.dilation * (self.kernel - 1) + 1;
        if t_in + 2 * self.pad < span {
            0
        } else {
            (t_in + 2 * self.pad - span) / self.stride + 1
        }
    }

    /// `[cin, t_in]` -> `[cout, out_len(t_in)]`.
    fn forward(&self, x: &[f32], t_in: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cin * t_in);
        let t_out = self.out_len(t_in);
        let mut y = vec![0.0f32; self.cout * t_out];
        y.par_chunks_mut(t_out).enumerate().for_each(|(co, out)| {
            out.fill(self.bias[co]);
            for ci in 0..self.cin {
                let src = &x[ci * t_in..(ci + 1) * t_in];
                let weights =
                    &self.weight[(co * self.cin + ci) * self.kernel..][..self.kernel];
                for (k, &w) in weights.iter().enumerate() {
                    let offset = (k * self.dilation) as isize - self.pad as isize;
                    axpy_strided(out, src, w, self.stride, offset);
                }
            }
        });
        y
    }
}

#[derive(Debug)]
struct Conv2d {
    weight: Vec<f32>, // [cout, cin, kh, kw]
    bias: Vec<f32>,   // [cout]
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
}

impl Conv2d {
    fn load(graph: &Graph, name: &str) -> Result<Self> {
        let node = op(graph, name, "Conv")?;
        let kernel = attr_ints(node, "kernel_shape", name)?;
        let strides = attr_ints(node, "strides", name)?;
        let dilations = attr_ints(node, "dilations", name)?;
        let pads = attr_ints(node, "pads", name)?;
        ensure!(
            kernel.len() == 2 && strides.len() == 2 && dilations.len() == 2 && pads.len() == 4,
            "{name}: expected 2-D Conv attributes"
        );
        ensure!(dilations == [1, 1], "{name}: dilated 2-D Conv is not supported");
        ensure!(
            pads[0] == pads[2] && pads[1] == pads[3],
            "{name}: asymmetric padding {pads:?}"
        );
        let group = node.attr("group").and_then(Attribute::int).unwrap_or(1);
        ensure!(
            group == 1,
            "{name}: grouped Conv (group={group}) is not supported"
        );
        ensure!(node.input.len() >= 2, "{name}: Conv has no weight input");
        let dims = graph.tensor_dims(&node.input[1])?;
        ensure!(
            dims.len() == 4,
            "{name}: expected a [cout, cin, kh, kw] weight, got {dims:?}"
        );
        let (cout, cin, kh, kw) = (dims[0], dims[1], dims[2], dims[3]);
        ensure!(
            kh == kernel[0] as usize && kw == kernel[1] as usize,
            "{name}: weight kernel {kh}x{kw} != kernel_shape {kernel:?}"
        );
        let weight = graph.f32_tensor(&node.input[1])?;
        ensure!(
            weight.len() == cout * cin * kh * kw,
            "{name}: weight has {} values, expected {}",
            weight.len(),
            cout * cin * kh * kw
        );
        let bias = match node.input.get(2) {
            Some(tensor) if !tensor.is_empty() => {
                let bias = graph.f32_tensor(tensor)?;
                ensure!(
                    bias.len() == cout,
                    "{name}: bias has {} values, expected {cout}",
                    bias.len()
                );
                bias
            }
            _ => vec![0.0; cout],
        };
        let stride_h = strides[0] as usize;
        let stride_w = strides[1] as usize;
        ensure!(stride_h > 0 && stride_w > 0, "{name}: zero stride");
        Ok(Self {
            weight,
            bias,
            cin,
            cout,
            kh,
            kw,
            stride_h,
            stride_w,
            pad_h: pads[0] as usize,
            pad_w: pads[1] as usize,
        })
    }

    fn out_hw(&self, h_in: usize, w_in: usize) -> (usize, usize) {
        let h_out = if h_in + 2 * self.pad_h < self.kh {
            0
        } else {
            (h_in + 2 * self.pad_h - self.kh) / self.stride_h + 1
        };
        let w_out = if w_in + 2 * self.pad_w < self.kw {
            0
        } else {
            (w_in + 2 * self.pad_w - self.kw) / self.stride_w + 1
        };
        (h_out, w_out)
    }

    /// `[cin, h_in, w_in]` -> `[cout, h_out, w_out]`.
    fn forward(&self, x: &[f32], h_in: usize, w_in: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cin * h_in * w_in);
        let (h_out, w_out) = self.out_hw(h_in, w_in);
        let in_plane = h_in * w_in;
        let out_plane = h_out * w_out;
        let mut y = vec![0.0f32; self.cout * out_plane];
        y.par_chunks_mut(out_plane)
            .enumerate()
            .for_each(|(co, out)| {
                out.fill(self.bias[co]);
                for ci in 0..self.cin {
                    let src = &x[ci * in_plane..(ci + 1) * in_plane];
                    for kh in 0..self.kh {
                        let h_offset = kh as isize - self.pad_h as isize;
                        let oh_lo = if h_offset < 0 {
                            ((-h_offset) as usize).div_ceil(self.stride_h)
                        } else {
                            0
                        };
                        let oh_lo = oh_lo.min(h_out);
                        let oh_hi = if h_in as isize - 1 - h_offset < 0 {
                            0
                        } else {
                            (((h_in as isize - 1 - h_offset) as usize) / self.stride_h + 1)
                                .min(h_out)
                        };
                        for oh in oh_lo..oh_hi {
                            let ih = (oh * self.stride_h) as isize + h_offset;
                            let src_row =
                                &src[ih as usize * w_in..(ih as usize + 1) * w_in];
                            let dst_row = &mut out[oh * w_out..(oh + 1) * w_out];
                            let w_base = ((co * self.cin + ci) * self.kh + kh) * self.kw;
                            for kw in 0..self.kw {
                                axpy_strided(
                                    dst_row,
                                    src_row,
                                    self.weight[w_base + kw],
                                    self.stride_w,
                                    kw as isize - self.pad_w as isize,
                                );
                            }
                        }
                    }
                }
            });
        y
    }
}

/// CAMLayer context: the global mean over time plus the mean of the
/// 100-frame segment containing each frame. The reference pads the time axis
/// with zeros to a multiple of `seg_len` before averaging each segment, so a
/// partial tail segment divides by `seg_len` (its out-of-range frames count
/// as zeros); this matches the default optimized `Pad+AveragePool` path of
/// the reference `campplus.onnx` runtime.
fn segment_context(x: &[f32], channels: usize, time: usize, seg_len: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), channels * time);
    let mut context = vec![0.0f32; channels * time];
    context
        .par_chunks_mut(time)
        .enumerate()
        .for_each(|(c, dst)| {
            let src = &x[c * time..(c + 1) * time];
            let mean = src.iter().sum::<f32>() / time as f32;
            let mut start = 0;
            while start < time {
                let end = (start + seg_len).min(time);
                let segment = src[start..end].iter().sum::<f32>() / seg_len as f32;
                dst[start..end].fill(mean + segment);
                start = end;
            }
        });
    context
}

// ---------------------------------------------------------------- head

#[derive(Debug)]
struct ResBlock {
    conv1: Conv2d,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl ResBlock {
    fn load(graph: &Graph, prefix: &str, in_planes: usize) -> Result<Self> {
        let conv1_name = format!("{prefix}/conv1/Conv");
        let conv2_name = format!("{prefix}/conv2/Conv");
        let conv1 = Conv2d::load(graph, &conv1_name)?;
        let conv2 = Conv2d::load(graph, &conv2_name)?;
        require_bias(graph, &conv1_name)?;
        require_bias(graph, &conv2_name)?;
        ensure!(
            conv1.cin == in_planes,
            "{prefix}: conv1 expects {} inputs, previous stage produces {in_planes}",
            conv1.cin
        );
        ensure!(
            conv2.cin == conv1.cout && conv2.cout == conv1.cout,
            "{prefix}: conv2 channels {} -> {} do not match conv1 output {}",
            conv2.cin,
            conv2.cout,
            conv1.cout
        );
        ensure!(
            conv1.kh == 3 && conv1.kw == 3 && conv1.pad_h == 1 && conv1.pad_w == 1,
            "{prefix}: conv1 is not a 3x3 same-padded Conv"
        );
        ensure!(
            conv2.kh == 3 && conv2.kw == 3 && conv2.pad_h == 1 && conv2.pad_w == 1,
            "{prefix}: conv2 is not a 3x3 same-padded Conv"
        );
        ensure!(
            conv1.stride_w == 1 && conv2.stride_h == 1 && conv2.stride_w == 1,
            "{prefix}: unexpected stride"
        );
        let shortcut_name = format!("{prefix}/shortcut/shortcut.0/Conv");
        let shortcut = if graph.node(&shortcut_name).is_some() {
            let conv = Conv2d::load(graph, &shortcut_name)?;
            require_bias(graph, &shortcut_name)?;
            ensure!(
                conv.cin == in_planes
                    && conv.cout == conv1.cout
                    && conv.kh == 1
                    && conv.kw == 1
                    && conv.pad_h == 0
                    && conv.pad_w == 0
                    && conv.stride_h == conv1.stride_h
                    && conv.stride_w == 1,
                "{prefix}: shortcut does not match the main branch"
            );
            Some(conv)
        } else {
            ensure!(
                conv1.stride_h == 1 && conv1.cout == in_planes,
                "{prefix}: no shortcut but the main branch changes shape"
            );
            None
        };
        Ok(Self {
            conv1,
            conv2,
            shortcut,
        })
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut y = self.conv1.forward(x, h, w);
        relu(&mut y);
        let (h1, _) = self.conv1.out_hw(h, w);
        let mut y = self.conv2.forward(&y, h1, w);
        let skip = match &self.shortcut {
            Some(conv) => conv.forward(x, h, w),
            None => x.to_vec(),
        };
        debug_assert_eq!(y.len(), skip.len());
        y.par_iter_mut()
            .zip(&skip)
            .for_each(|(dst, &src)| *dst += src);
        relu(&mut y);
        y
    }
}

#[derive(Debug)]
struct Fcm {
    conv1: Conv2d,
    layer1: Vec<ResBlock>,
    layer2: Vec<ResBlock>,
    conv2: Conv2d,
}

impl Fcm {
    fn load(graph: &Graph) -> Result<Self> {
        let conv1_name = "/head/conv1/Conv";
        let conv1 = Conv2d::load(graph, conv1_name)?;
        require_bias(graph, conv1_name)?;
        ensure!(conv1.cin == 1, "/head/conv1: expected 1 input channel, got {}", conv1.cin);
        ensure!(
            conv1.kh == 3 && conv1.kw == 3 && conv1.pad_h == 1 && conv1.pad_w == 1 && conv1.stride_w == 1,
            "/head/conv1: expected a 3x3 same-padded Conv"
        );
        op(graph, "/head/Relu", "Relu")?;

        let mut planes = conv1.cout;
        let mut layer1 = Vec::with_capacity(2);
        let mut layer2 = Vec::with_capacity(2);
        for prefix in [
            "/head/layer1/layer1.0",
            "/head/layer1/layer1.1",
            "/head/layer2/layer2.0",
            "/head/layer2/layer2.1",
        ] {
            let block = ResBlock::load(graph, prefix, planes)?;
            planes = block.conv1.cout;
            if prefix.starts_with("/head/layer1/") {
                layer1.push(block);
            } else {
                layer2.push(block);
            }
        }

        let conv2_name = "/head/conv2/Conv";
        let conv2 = Conv2d::load(graph, conv2_name)?;
        require_bias(graph, conv2_name)?;
        ensure!(
            conv2.cin == planes,
            "/head/conv2: expects {} inputs, layer2 produces {planes}",
            conv2.cin
        );
        ensure!(
            conv2.kh == 3 && conv2.kw == 3 && conv2.pad_h == 1 && conv2.pad_w == 1 && conv2.stride_w == 1,
            "/head/conv2: expected a 3x3 same-padded Conv"
        );
        Ok(Self {
            conv1,
            layer1,
            layer2,
            conv2,
        })
    }

    /// `(frames, 80)` row-major features -> `[32 * h_out, frames]` channel-major.
    fn forward(&self, features: &[f32], frames: usize) -> Vec<f32> {
        // ONNX: Transpose(input, [0, 2, 1]) + Unsqueeze -> [1, 1, 80, frames].
        let mut x = vec![0.0f32; FEAT_DIM * frames];
        for t in 0..frames {
            let row = &features[t * FEAT_DIM..(t + 1) * FEAT_DIM];
            for f in 0..FEAT_DIM {
                x[f * frames + t] = row[f];
            }
        }
        let mut h = FEAT_DIM;
        let mut y = self.conv1.forward(&x, h, frames);
        relu(&mut y);
        h = self.conv1.out_hw(h, frames).0;
        for block in self.layer1.iter().chain(&self.layer2) {
            y = block.forward(&y, h, frames);
            h = block.conv1.out_hw(h, frames).0;
        }
        let mut y = self.conv2.forward(&y, h, frames);
        relu(&mut y);
        // NCHW `[32, h_out, frames]` row-major is already `[32 * h_out, frames]`.
        y
    }

    fn out_height(&self, mut h: usize) -> usize {
        h = self.conv1.out_hw(h, 1).0;
        for block in self.layer1.iter().chain(&self.layer2) {
            h = block.conv1.out_hw(h, 1).0;
        }
        self.conv2.out_hw(h, 1).0
    }
}

// ---------------------------------------------------------------- xvector

#[derive(Debug)]
struct CamDenseLayer {
    bn1: Bn,
    linear1: Conv1d,
    linear_local: Conv1d,
    cam1: Conv1d,
    cam2: Conv1d,
    out_channels: usize,
}

impl CamDenseLayer {
    fn load(graph: &Graph, prefix: &str, in_channels: usize, seg_len: &mut Option<usize>) -> Result<Self> {
        let bn1 = Bn::load(graph, &format!("{prefix}/nonlinear1/batchnorm/BatchNormalization"))?;
        ensure!(
            bn1.channels() == in_channels,
            "{prefix}: nonlinear1 BN has {} channels, expected {in_channels}",
            bn1.channels()
        );
        op(graph, &format!("{prefix}/nonlinear1/relu/Relu"), "Relu")?;

        let linear1_name = format!("{prefix}/linear1/Conv");
        let linear1 = Conv1d::load(graph, &linear1_name)?;
        // nonlinear2's BatchNorm is folded into linear1's Conv weights + bias.
        require_bias(graph, &linear1_name)?;
        op(graph, &format!("{prefix}/nonlinear2/relu/Relu"), "Relu")?;
        ensure!(
            linear1.cin == in_channels && linear1.cout == BN_CHANNELS,
            "{prefix}: linear1 is {} -> {}, expected {in_channels} -> {BN_CHANNELS}",
            linear1.cin,
            linear1.cout
        );
        ensure!(
            linear1.kernel == 1 && linear1.pad == 0 && linear1.stride == 1 && linear1.dilation == 1,
            "{prefix}: linear1 is not a 1x1 Conv"
        );

        let linear_local = Conv1d::load(graph, &format!("{prefix}/cam_layer/linear_local/Conv"))?;
        ensure!(
            linear_local.cin == BN_CHANNELS,
            "{prefix}: linear_local expects {} inputs, expected {BN_CHANNELS}",
            linear_local.cin
        );
        ensure!(
            linear_local.kernel == 3 && linear_local.pad == linear_local.dilation && linear_local.stride == 1,
            "{prefix}: linear_local is not a same-padded k=3 Conv"
        );
        let out_channels = linear_local.cout;

        // Verify the CAMLayer context subgraph this implementation reproduces:
        // ReduceMean(axis=-1, keepdims=1), zero Pad, AveragePool(ceil_mode=1,
        // kernel == stride) and Add -> Slice. Shape math is handled directly.
        let reduce = op(graph, &format!("{prefix}/cam_layer/ReduceMean"), "ReduceMean")?;
        ensure!(
            reduce.attr("axes").map(|a| a.ints.as_slice()) == Some(&[-1][..])
                && attr_int(reduce, "keepdims", prefix)? == 1,
            "{prefix}: unexpected CAMLayer ReduceMean attributes"
        );
        let pad = op(graph, &format!("{prefix}/cam_layer/Pad"), "Pad")?;
        ensure!(
            pad.input.len() >= 2 && pad.attr("mode").and_then(Attribute::string) == Some("constant"),
            "{prefix}: unexpected CAMLayer Pad"
        );
        let pad_values = graph.i64_tensor(&pad.input[1])?;
        ensure!(
            pad_values.iter().all(|&v| v == 0),
            "{prefix}: CAMLayer Pad is not a zero no-op: {pad_values:?}"
        );
        let pool = op(graph, &format!("{prefix}/cam_layer/AveragePool"), "AveragePool")?;
        let kernel = attr_ints(pool, "kernel_shape", prefix)?;
        let strides = attr_ints(pool, "strides", prefix)?;
        let pads = attr_ints(pool, "pads", prefix)?;
        let ceil_mode = pool.attr("ceil_mode").and_then(Attribute::int).unwrap_or(0);
        ensure!(
            kernel.len() == 1
                && strides.len() == 1
                && pads == [0, 0]
                && kernel[0] > 0
                && kernel[0] == strides[0]
                && ceil_mode == 1,
            "{prefix}: unexpected CAMLayer AveragePool attributes"
        );
        let layer_seg_len = kernel[0] as usize;
        match seg_len {
            Some(existing) => ensure!(
                *existing == layer_seg_len,
                "{prefix}: CAMLayer segment length {layer_seg_len} != {existing}"
            ),
            None => *seg_len = Some(layer_seg_len),
        }
        op(graph, &format!("{prefix}/cam_layer/Add"), "Add")?;
        op(graph, &format!("{prefix}/cam_layer/Mul_1"), "Mul")?;

        let cam1 = Conv1d::load(graph, &format!("{prefix}/cam_layer/linear1/Conv"))?;
        ensure!(
            cam1.cin == BN_CHANNELS && cam1.kernel == 1 && cam1.pad == 0 && cam1.stride == 1,
            "{prefix}: cam linear1 is not a 1x1 Conv from {BN_CHANNELS} channels"
        );
        let cam2 = Conv1d::load(graph, &format!("{prefix}/cam_layer/linear2/Conv"))?;
        ensure!(
            cam2.cin == cam1.cout
                && cam2.cout == out_channels
                && cam2.kernel == 1
                && cam2.pad == 0
                && cam2.stride == 1,
            "{prefix}: cam linear2 is not a 1x1 Conv {} -> {out_channels}",
            cam2.cin
        );

        Ok(Self {
            bn1,
            linear1,
            linear_local,
            cam1,
            cam2,
            out_channels,
        })
    }

    fn forward(&self, x: &[f32], time: usize, seg_len: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        self.bn1.apply_relu(&mut h, time);
        let mut h = self.linear1.forward(&h, time);
        relu(&mut h);

        let mut y = self.linear_local.forward(&h, time);
        let context = segment_context(&h, BN_CHANNELS, time, seg_len);
        let mut cam = self.cam1.forward(&context, time);
        relu(&mut cam);
        let mut mask = self.cam2.forward(&cam, time);
        mask.par_iter_mut()
            .for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
        y.par_iter_mut().zip(&mask).for_each(|(v, &m)| *v *= m);
        y
    }
}

#[derive(Debug)]
struct CamDenseBlock {
    layers: Vec<CamDenseLayer>,
    out_channels: usize,
}

impl CamDenseBlock {
    fn load(graph: &Graph, block_idx: usize, in_channels: usize, seg_len: &mut Option<usize>) -> Result<Self> {
        let mut layers = Vec::new();
        let mut channels = in_channels;
        let mut layer_idx = 1;
        loop {
            let prefix = format!("/xvector/block{block_idx}/tdnnd{layer_idx}");
            if graph
                .node(&format!("{prefix}/nonlinear1/batchnorm/BatchNormalization"))
                .is_none()
            {
                break;
            }
            let layer = CamDenseLayer::load(graph, &prefix, channels, seg_len)?;
            channels += layer.out_channels;
            layers.push(layer);
            layer_idx += 1;
        }
        ensure!(!layers.is_empty(), "campplus.onnx: block{block_idx} has no layers");
        Ok(Self {
            layers,
            out_channels: channels,
        })
    }

    /// Dense concatenation along channels: each layer appends its output.
    fn forward(&self, x: &[f32], in_channels: usize, time: usize, seg_len: usize) -> Vec<f32> {
        let mut out = x.to_vec();
        let mut channels = in_channels;
        for layer in &self.layers {
            let y = layer.forward(&out, time, seg_len);
            let mut next = Vec::with_capacity((channels + layer.out_channels) * time);
            next.extend_from_slice(&out);
            next.extend_from_slice(&y);
            out = next;
            channels += layer.out_channels;
        }
        debug_assert_eq!(channels, self.out_channels);
        out
    }
}

#[derive(Debug)]
struct Transit {
    bn: Bn,
    linear: Conv1d,
}

impl Transit {
    fn load(graph: &Graph, index: usize, in_channels: usize) -> Result<Self> {
        let prefix = format!("/xvector/transit{index}");
        let bn = Bn::load(graph, &format!("{prefix}/nonlinear/batchnorm/BatchNormalization"))?;
        ensure!(
            bn.channels() == in_channels,
            "{prefix}: nonlinear BN has {} channels, expected {in_channels}",
            bn.channels()
        );
        op(graph, &format!("{prefix}/nonlinear/relu/Relu"), "Relu")?;
        let linear = Conv1d::load(graph, &format!("{prefix}/linear/Conv"))?;
        ensure!(
            linear.cin == in_channels && linear.cout == in_channels / 2,
            "{prefix}: linear is {} -> {}, expected {in_channels} -> {}",
            linear.cin,
            linear.cout,
            in_channels / 2
        );
        ensure!(
            linear.kernel == 1 && linear.pad == 0 && linear.stride == 1 && linear.dilation == 1,
            "{prefix}: linear is not a 1x1 Conv"
        );
        Ok(Self { bn, linear })
    }

    fn forward(&self, x: &[f32], time: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        self.bn.apply_relu(&mut h, time);
        self.linear.forward(&h, time)
    }
}

/// StatsPool: per-channel mean and unbiased std (`mean_sq * T / (T - 1)`),
/// concatenated as `[means..., stds...]`.
fn stats_pool(x: &[f32], channels: usize, time: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), channels * time);
    let mut stats = vec![0.0f32; channels * 2];
    let (means, stds) = stats.split_at_mut(channels);
    means
        .par_iter_mut()
        .zip(stds.par_iter_mut())
        .enumerate()
        .for_each(|(c, (mean_out, std_out))| {
            let row = &x[c * time..(c + 1) * time];
            let mean = row.iter().sum::<f32>() / time as f32;
            let mean_sq = row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / time as f32;
            *mean_out = mean;
            *std_out = (mean_sq * time as f32 / (time - 1) as f32).sqrt();
        });
    stats
}

// ---------------------------------------------------------------- model

/// Pure-Rust CAMPlus speaker encoder loaded from `campplus.onnx`.
#[derive(Debug)]
pub struct CampPlus {
    fcm: Fcm,
    tdnn: Conv1d,
    blocks: Vec<CamDenseBlock>,
    transits: Vec<Transit>,
    dense: Conv1d,
    dense_bn: Bn,
    seg_len: usize,
    channels: usize,
}

impl CampPlus {
    pub fn load(path: &Path) -> Result<Self> {
        let graph = {
            let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            super::onnx::parse_model(&bytes)
                .with_context(|| format!("parse ONNX model {}", path.display()))?
        };
        Self::from_graph(&graph).with_context(|| format!("load CAMPlus from {}", path.display()))
    }

    fn from_graph(graph: &Graph) -> Result<Self> {
        let fcm = Fcm::load(graph)?;

        let tdnn_name = "/xvector/tdnn/linear/Conv";
        let tdnn = Conv1d::load(graph, tdnn_name)?;
        // tdnn's nonlinear BatchNorm is folded into the Conv (bias present).
        ensure!(
            graph
                .node("/xvector/tdnn/nonlinear/batchnorm/BatchNormalization")
                .is_none(),
            "campplus.onnx: unexpected unfused TDNN BatchNormalization"
        );
        require_bias(graph, tdnn_name)?;
        op(graph, "/xvector/tdnn/nonlinear/relu/Relu", "Relu")?;
        ensure!(
            tdnn.kernel == 5 && tdnn.stride == 2 && tdnn.pad == 2 && tdnn.dilation == 1,
            "campplus.onnx: unexpected TDNN Conv attributes"
        );
        let head_height = fcm.out_height(FEAT_DIM);
        let head_channels = fcm.conv2.cout * head_height;
        ensure!(
            tdnn.cin == head_channels,
            "campplus.onnx: FCM outputs {head_channels} channels, tdnn expects {}",
            tdnn.cin
        );

        let mut channels = tdnn.cout;
        let mut seg_len = None;
        let mut blocks = Vec::new();
        let mut transits = Vec::new();
        let mut index = 1;
        loop {
            let block_marker =
                format!("/xvector/block{index}/tdnnd1/nonlinear1/batchnorm/BatchNormalization");
            let transit_marker =
                format!("/xvector/transit{index}/nonlinear/batchnorm/BatchNormalization");
            if graph.node(&block_marker).is_none() {
                ensure!(
                    graph.node(&transit_marker).is_none(),
                    "campplus.onnx: transit{index} without block{index}"
                );
                break;
            }
            let block = CamDenseBlock::load(graph, index, channels, &mut seg_len)?;
            channels = block.out_channels;
            blocks.push(block);
            let transit = Transit::load(graph, index, channels)?;
            channels = transit.linear.cout;
            transits.push(transit);
            index += 1;
        }
        ensure!(!blocks.is_empty(), "campplus.onnx: no DTDNN blocks found");
        let seg_len = seg_len.context("campplus.onnx: no CAMLayer AveragePool found")?;

        // out_nonlinear's BatchNorm is folded into the last transit's Conv.
        op(graph, "/xvector/out_nonlinear/relu/Relu", "Relu")?;
        ensure!(
            graph
                .node("/xvector/out_nonlinear/batchnorm/BatchNormalization")
                .is_none(),
            "campplus.onnx: unexpected unfused out_nonlinear BatchNormalization"
        );
        require_bias(graph, &format!("/xvector/transit{}/linear/Conv", transits.len()))?;

        let dense_name = "/xvector/dense/linear/Conv";
        let dense = Conv1d::load(graph, dense_name)?;
        ensure!(
            dense.cin == channels * 2,
            "campplus.onnx: dense expects {} inputs, stats pool produces {}",
            dense.cin,
            channels * 2
        );
        ensure!(
            dense.cout == EMBED_DIM,
            "campplus.onnx: dense outputs {}, expected {EMBED_DIM}",
            dense.cout
        );
        ensure!(
            dense.kernel == 1 && dense.pad == 0 && dense.stride == 1 && dense.dilation == 1,
            "campplus.onnx: dense is not a 1x1 Conv"
        );
        let dense_bn = Bn::load(graph, "/xvector/dense/nonlinear/batchnorm/BatchNormalization")?;
        ensure!(
            dense_bn.channels() == EMBED_DIM,
            "campplus.onnx: dense BN has {} channels, expected {EMBED_DIM}",
            dense_bn.channels()
        );

        // Every Conv, BatchNormalization and AveragePool in the graph must be
        // accounted for by the layers above.
        let layers: usize = blocks.iter().map(|b| b.layers.len()).sum();
        let conv_count = graph.nodes.iter().filter(|n| n.op_type == "Conv").count();
        let bn_count = graph
            .nodes
            .iter()
            .filter(|n| n.op_type == "BatchNormalization")
            .count();
        let pool_count = graph
            .nodes
            .iter()
            .filter(|n| n.op_type == "AveragePool")
            .count();
        let expected_convs = 12 + 1 + layers * 4 + transits.len() + 1;
        let expected_bns = layers + transits.len() + 1;
        ensure!(
            conv_count == expected_convs,
            "campplus.onnx: graph has {conv_count} Conv nodes, the loader accounts for {expected_convs}"
        );
        ensure!(
            bn_count == expected_bns,
            "campplus.onnx: graph has {bn_count} BatchNormalization nodes, the loader accounts for {expected_bns}"
        );
        ensure!(
            pool_count == layers,
            "campplus.onnx: graph has {pool_count} AveragePool nodes, expected {layers}"
        );

        Ok(Self {
            fcm,
            tdnn,
            blocks,
            transits,
            dense,
            dense_bn,
            seg_len,
            channels,
        })
    }

    /// Mean-centred Kaldi fbank `(frames, 80)` -> raw 192-dim speaker embedding.
    pub fn forward(&self, features: &[f32], frames: usize) -> Result<Vec<f32>> {
        ensure!(frames > 0, "campplus: no frames");
        ensure!(
            features.len() == frames * FEAT_DIM,
            "campplus: expected {} features, got {}",
            frames * FEAT_DIM,
            features.len()
        );

        let head = self.fcm.forward(features, frames);
        ensure!(
            head.len() == self.tdnn.cin * frames,
            "campplus: FCM produced {} values, expected {}",
            head.len(),
            self.tdnn.cin * frames
        );
        let mut x = self.tdnn.forward(&head, frames);
        let time = self.tdnn.out_len(frames);
        relu(&mut x);

        let mut channels = self.tdnn.cout;
        for (block, transit) in self.blocks.iter().zip(&self.transits) {
            x = block.forward(&x, channels, time, self.seg_len);
            x = transit.forward(&x, time);
            channels = transit.linear.cout;
        }
        debug_assert_eq!(channels, self.channels);
        ensure!(
            x.len() == channels * time,
            "campplus: xvector produced {} values, expected {}",
            x.len(),
            channels * time
        );
        relu(&mut x);

        let stats = stats_pool(&x, channels, time);
        let mut out = self.dense.forward(&stats, 1);
        ensure!(
            out.len() == EMBED_DIM,
            "campplus: expected {EMBED_DIM}-dim embedding, got {}",
            out.len()
        );
        self.dense_bn.apply(&mut out, 1);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_context_pads_tail_with_zeros() {
        // x = 0, 1, ..., T-1 with a single channel.
        for t in [50usize, 51, 100, 101, 150, 200, 201, 250] {
            let x: Vec<f32> = (0..t).map(|i| i as f32).collect();
            let ctx = segment_context(&x, 1, t, 100);
            let mean: f32 = x.iter().sum::<f32>() / t as f32;
            for (i, &v) in ctx.iter().enumerate() {
                let start = (i / 100) * 100;
                let end = (start + 100).min(t);
                // A partial tail is divided by seg_len, i.e. zero padded.
                let seg = x[start..end].iter().sum::<f32>() / 100.0;
                assert!(
                    (v - (mean + seg)).abs() < 1e-4,
                    "t={t} i={i}: {v} != {}",
                    mean + seg
                );
            }
        }
        // Exact boundary: T=200 has two full 100-frame segments.
        let x: Vec<f32> = (0..200).map(|i| i as f32).collect();
        let ctx = segment_context(&x, 1, 200, 100);
        let mean = x.iter().sum::<f32>() / 200.0;
        assert!((ctx[0] - (mean + 49.5)).abs() < 1e-4);
        assert!((ctx[100] - (mean + 149.5)).abs() < 1e-4);
        // T=101: tail segment has one frame and 99 zero-padded frames.
        let x: Vec<f32> = (0..101).map(|i| i as f32).collect();
        let ctx = segment_context(&x, 1, 101, 100);
        let mean = x.iter().sum::<f32>() / 101.0;
        assert!((ctx[100] - (mean + 1.0)).abs() < 1e-4);
    }

    #[test]
    fn conv1d_matches_direct_definition() {
        let (cin, cout, kernel, stride, dilation, pad) = (2usize, 3usize, 3usize, 2usize, 2usize, 2usize);
        let t_in = 11usize;
        let weight: Vec<f32> = (0..cout * cin * kernel)
            .map(|i| ((i * 37) % 23) as f32 / 23.0 - 0.5)
            .collect();
        let bias: Vec<f32> = vec![0.1, -0.2, 0.3];
        let x: Vec<f32> = (0..cin * t_in).map(|i| ((i * 13) % 17) as f32 / 17.0).collect();
        let conv = Conv1d {
            weight: weight.clone(),
            bias: bias.clone(),
            cin,
            cout,
            kernel,
            stride,
            dilation,
            pad,
        };
        let y = conv.forward(&x, t_in);
        let t_out = conv.out_len(t_in);
        assert_eq!(y.len(), cout * t_out);
        for co in 0..cout {
            for t in 0..t_out {
                let mut expected = bias[co];
                for ci in 0..cin {
                    for k in 0..kernel {
                        let idx = t as isize * stride as isize + (k * dilation) as isize - pad as isize;
                        if idx >= 0 && (idx as usize) < t_in {
                            expected += weight[(co * cin + ci) * kernel + k] * x[ci * t_in + idx as usize];
                        }
                    }
                }
                let got = y[co * t_out + t];
                assert!((got - expected).abs() < 1e-5, "co={co} t={t}: {got} != {expected}");
            }
        }
    }

    #[test]
    fn conv2d_matches_direct_definition() {
        let (cin, cout, kh, kw) = (2usize, 2usize, 3usize, 3usize);
        let (h_in, w_in) = (7usize, 9usize);
        let (stride_h, pad) = (2usize, 1usize);
        let weight: Vec<f32> = (0..cout * cin * kh * kw)
            .map(|i| ((i * 29) % 19) as f32 / 19.0 - 0.5)
            .collect();
        let bias: Vec<f32> = vec![0.05, -0.1];
        let x: Vec<f32> = (0..cin * h_in * w_in)
            .map(|i| ((i * 11) % 13) as f32 / 13.0)
            .collect();
        let conv = Conv2d {
            weight: weight.clone(),
            bias: bias.clone(),
            cin,
            cout,
            kh,
            kw,
            stride_h,
            stride_w: 1,
            pad_h: pad,
            pad_w: pad,
        };
        let (h_out, w_out) = conv.out_hw(h_in, w_in);
        let y = conv.forward(&x, h_in, w_in);
        assert_eq!(y.len(), cout * h_out * w_out);
        for co in 0..cout {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut expected = bias[co];
                    for ci in 0..cin {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let ih = oh as isize * stride_h as isize + ky as isize - pad as isize;
                                let iw = ow as isize + kx as isize - pad as isize;
                                if ih >= 0 && ih < h_in as isize && iw >= 0 && iw < w_in as isize {
                                    let w = weight[((co * cin + ci) * kh + ky) * kw + kx];
                                    let v = x[(ci * h_in + ih as usize) * w_in + iw as usize];
                                    expected += w * v;
                                }
                            }
                        }
                    }
                    let got = y[(co * h_out + oh) * w_out + ow];
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "co={co} oh={oh} ow={ow}: {got} != {expected}"
                    );
                }
            }
        }
    }
}
