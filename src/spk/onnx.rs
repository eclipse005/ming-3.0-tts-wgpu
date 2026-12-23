//! Minimal ONNX protobuf reader for `campplus.onnx`.
//!
//! Only the fields the CAMPlus loader reads are decoded: `ModelProto.graph`,
//! `GraphProto.{node, initializer}`, `NodeProto.{op_type, name, input, output,
//! attribute}`, `AttributeProto.{name, i, f, s, ints, floats, t}` and
//! `TensorProto.{name, dims, data_type, raw_data, float_data, int64_data}`.
//! Unknown fields are skipped by wire type, so fields the loader does not use
//! stay readable.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;

const WIRE_VARINT: u32 = 0;
const WIRE_I64: u32 = 1;
const WIRE_LEN: u32 = 2;
const WIRE_I32: u32 = 5;

const DATA_TYPE_FLOAT: i32 = 1;
const DATA_TYPE_INT64: i32 = 7;

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            bail!("truncated protobuf message at byte {}", self.pos);
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.take(1)?[0];
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("malformed protobuf varint at byte {}", self.pos);
    }

    fn tag(&mut self) -> Result<(u32, u32)> {
        let tag = self.varint()?;
        Ok(((tag >> 3) as u32, (tag & 7) as u32))
    }

    fn len_delimited(&mut self) -> Result<&'a [u8]> {
        let len = self.varint()? as usize;
        self.take(len)
    }

    fn f32(&mut self) -> Result<f32> {
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(self.take(4)?);
        Ok(f32::from_le_bytes(bytes))
    }

    fn skip(&mut self, wire: u32) -> Result<()> {
        match wire {
            WIRE_VARINT => {
                self.varint()?;
            }
            WIRE_I64 => {
                self.take(8)?;
            }
            WIRE_LEN => {
                self.len_delimited()?;
            }
            WIRE_I32 => {
                self.take(4)?;
            }
            other => bail!("unsupported protobuf wire type {other} at byte {}", self.pos),
        }
        Ok(())
    }
}

fn parse_string(bytes: &[u8]) -> Result<String> {
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .context("protobuf string is not UTF-8")
}

#[derive(Debug, Clone, Default)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data_type: i32,
    pub raw_data: Vec<u8>,
    pub float_data: Vec<f32>,
    pub int64_data: Vec<i64>,
}

impl Tensor {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product()
    }

    /// FLOAT tensor payload, from either `raw_data` or `float_data`.
    pub fn f32_values(&self) -> Result<Vec<f32>> {
        if self.data_type != DATA_TYPE_FLOAT {
            bail!(
                "tensor {}: data_type {} is not FLOAT",
                self.name,
                self.data_type
            );
        }
        let count = self.num_elements();
        if !self.raw_data.is_empty() {
            if self.raw_data.len() != count * 4 {
                bail!(
                    "tensor {}: raw_data has {} bytes, expected {} for {:?}",
                    self.name,
                    self.raw_data.len(),
                    count * 4,
                    self.dims
                );
            }
            Ok(self
                .raw_data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        } else if self.float_data.len() == count {
            Ok(self.float_data.clone())
        } else {
            bail!(
                "tensor {}: float_data has {} values, expected {count} for {:?}",
                self.name,
                self.float_data.len(),
                self.dims
            );
        }
    }

    /// INT64 tensor payload, from either `raw_data` or `int64_data`.
    pub fn i64_values(&self) -> Result<Vec<i64>> {
        if self.data_type != DATA_TYPE_INT64 {
            bail!(
                "tensor {}: data_type {} is not INT64",
                self.name,
                self.data_type
            );
        }
        let count = self.num_elements();
        if !self.raw_data.is_empty() {
            if self.raw_data.len() != count * 8 {
                bail!(
                    "tensor {}: raw_data has {} bytes, expected {} for {:?}",
                    self.name,
                    self.raw_data.len(),
                    count * 8,
                    self.dims
                );
            }
            Ok(self
                .raw_data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect())
        } else if self.int64_data.len() == count {
            Ok(self.int64_data.clone())
        } else {
            bail!(
                "tensor {}: int64_data has {} values, expected {count} for {:?}",
                self.name,
                self.int64_data.len(),
                self.dims
            );
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Attribute {
    pub name: String,
    pub i: Option<i64>,
    pub f: Option<f32>,
    pub s: Option<Vec<u8>>,
    pub ints: Vec<i64>,
    pub floats: Vec<f32>,
    pub t: Option<Tensor>,
}

impl Attribute {
    pub fn int(&self) -> Option<i64> {
        self.i
    }

    pub fn float(&self) -> Option<f32> {
        self.f
    }

    pub fn string(&self) -> Option<&str> {
        self.s.as_deref().and_then(|b| std::str::from_utf8(b).ok())
    }
}

#[derive(Debug, Clone, Default)]
pub struct Node {
    pub op_type: String,
    pub name: String,
    pub input: Vec<String>,
    pub output: Vec<String>,
    pub attribute: Vec<Attribute>,
}

impl Node {
    pub fn attr(&self, name: &str) -> Option<&Attribute> {
        self.attribute.iter().find(|a| a.name == name)
    }
}

#[derive(Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
    constants: HashMap<String, Tensor>,
    node_index: HashMap<String, usize>,
}

impl Graph {
    pub fn node(&self, name: &str) -> Option<&Node> {
        self.node_index.get(name).map(|&i| &self.nodes[i])
    }

    /// Tensor by value name: an initializer, or the output of a `Constant` node.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.initializers
            .get(name)
            .or_else(|| self.constants.get(name))
    }

    pub fn f32_tensor(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self
            .tensor(name)
            .with_context(|| format!("campplus.onnx: missing tensor {name}"))?;
        tensor
            .f32_values()
            .with_context(|| format!("campplus.onnx: tensor {name}"))
    }

    pub fn i64_tensor(&self, name: &str) -> Result<Vec<i64>> {
        let tensor = self
            .tensor(name)
            .with_context(|| format!("campplus.onnx: missing tensor {name}"))?;
        tensor
            .i64_values()
            .with_context(|| format!("campplus.onnx: tensor {name}"))
    }

    pub fn tensor_dims(&self, name: &str) -> Result<Vec<usize>> {
        let tensor = self
            .tensor(name)
            .with_context(|| format!("campplus.onnx: missing tensor {name}"))?;
        Ok(tensor.dims.clone())
    }
}

fn parse_tensor(buf: &[u8]) -> Result<Tensor> {
    let mut r = Reader::new(buf);
    let mut tensor = Tensor::default();
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, WIRE_LEN) => {
                let mut packed = Reader::new(r.len_delimited()?);
                while packed.remaining() > 0 {
                    tensor.dims.push(packed.varint()? as usize);
                }
            }
            (1, WIRE_VARINT) => tensor.dims.push(r.varint()? as usize),
            (2, WIRE_VARINT) => tensor.data_type = r.varint()? as i32,
            (4, WIRE_LEN) => {
                let mut packed = Reader::new(r.len_delimited()?);
                while packed.remaining() > 0 {
                    tensor.float_data.push(packed.f32()?);
                }
            }
            (4, WIRE_I32) => tensor.float_data.push(r.f32()?),
            (7, WIRE_LEN) => {
                let mut packed = Reader::new(r.len_delimited()?);
                while packed.remaining() > 0 {
                    tensor.int64_data.push(packed.varint()? as i64);
                }
            }
            (7, WIRE_VARINT) => tensor.int64_data.push(r.varint()? as i64),
            (8, WIRE_LEN) => tensor.name = parse_string(r.len_delimited()?)?,
            (9, WIRE_LEN) => tensor.raw_data = r.len_delimited()?.to_vec(),
            // data_location: 0 = DEFAULT (inline), 1 = EXTERNAL.
            (14, WIRE_VARINT) => {
                let location = r.varint()?;
                if location != 0 {
                    bail!("tensor {}: external data is not supported", tensor.name);
                }
            }
            (_, w) => r.skip(w)?,
        }
    }
    Ok(tensor)
}

fn parse_attribute(buf: &[u8]) -> Result<Attribute> {
    let mut r = Reader::new(buf);
    let mut attr = Attribute::default();
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, WIRE_LEN) => attr.name = parse_string(r.len_delimited()?)?,
            (2, WIRE_I32) => attr.f = Some(r.f32()?),
            (3, WIRE_VARINT) => attr.i = Some(r.varint()? as i64),
            (4, WIRE_LEN) => attr.s = Some(r.len_delimited()?.to_vec()),
            (5, WIRE_LEN) => attr.t = Some(parse_tensor(r.len_delimited()?)?),
            (7, WIRE_LEN) => {
                let mut packed = Reader::new(r.len_delimited()?);
                while packed.remaining() > 0 {
                    attr.floats.push(packed.f32()?);
                }
            }
            (7, WIRE_I32) => attr.floats.push(r.f32()?),
            (8, WIRE_LEN) => {
                let mut packed = Reader::new(r.len_delimited()?);
                while packed.remaining() > 0 {
                    attr.ints.push(packed.varint()? as i64);
                }
            }
            (8, WIRE_VARINT) => attr.ints.push(r.varint()? as i64),
            (_, w) => r.skip(w)?,
        }
    }
    Ok(attr)
}

fn parse_node(buf: &[u8]) -> Result<Node> {
    let mut r = Reader::new(buf);
    let mut node = Node::default();
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, WIRE_LEN) => node.input.push(parse_string(r.len_delimited()?)?),
            (2, WIRE_LEN) => node.output.push(parse_string(r.len_delimited()?)?),
            (3, WIRE_LEN) => node.name = parse_string(r.len_delimited()?)?,
            (4, WIRE_LEN) => node.op_type = parse_string(r.len_delimited()?)?,
            (5, WIRE_LEN) => node.attribute.push(parse_attribute(r.len_delimited()?)?),
            (_, w) => r.skip(w)?,
        }
    }
    Ok(node)
}

fn parse_graph(buf: &[u8]) -> Result<Graph> {
    let mut r = Reader::new(buf);
    let mut graph = Graph::default();
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, WIRE_LEN) => graph.nodes.push(parse_node(r.len_delimited()?)?),
            (5, WIRE_LEN) => {
                let tensor = parse_tensor(r.len_delimited()?)?;
                if tensor.name.is_empty() {
                    bail!("campplus.onnx: initializer without a name");
                }
                graph.initializers.insert(tensor.name.clone(), tensor);
            }
            (_, w) => r.skip(w)?,
        }
    }
    for (index, node) in graph.nodes.iter().enumerate() {
        if !node.name.is_empty()
            && graph
                .node_index
                .insert(node.name.clone(), index)
                .is_some()
        {
            bail!("campplus.onnx: duplicate node name {}", node.name);
        }
        if node.op_type == "Constant" {
            let value = node
                .attr("value")
                .and_then(|a| a.t.clone())
                .with_context(|| format!("campplus.onnx: Constant {} has no tensor value", node.name))?;
            for output in &node.output {
                graph.constants.insert(output.clone(), value.clone());
            }
        }
    }
    Ok(graph)
}

/// Decode an ONNX `ModelProto` and return its graph.
pub fn parse_model(bytes: &[u8]) -> Result<Graph> {
    let mut r = Reader::new(bytes);
    let mut graph = None;
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            // ModelProto.graph = 7
            (7, WIRE_LEN) => {
                if graph.is_some() {
                    bail!("campplus.onnx: ModelProto has more than one graph");
                }
                graph = Some(parse_graph(r.len_delimited()?)?);
            }
            (_, w) => r.skip(w)?,
        }
    }
    graph.context("campplus.onnx: ModelProto has no graph")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn field_varint(field: u32, value: u64, out: &mut Vec<u8>) {
        varint(u64::from(field) << 3, out);
        varint(value, out);
    }

    fn field_bytes(field: u32, bytes: &[u8], out: &mut Vec<u8>) {
        varint((u64::from(field) << 3) | 2, out);
        varint(bytes.len() as u64, out);
        out.extend_from_slice(bytes);
    }

    fn field_f32(field: u32, value: f32, out: &mut Vec<u8>) {
        varint((u64::from(field) << 3) | 5, out);
        out.extend_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn parses_model_graph_nodes_and_initializers() {
        // TensorProto: name = "w", dims = [2, 1], data_type = 1, raw_data = [1.0, -2.5]
        let mut raw = Vec::new();
        raw.extend_from_slice(&1.0f32.to_le_bytes());
        raw.extend_from_slice(&(-2.5f32).to_le_bytes());
        let mut tensor = Vec::new();
        field_bytes(1, &[2, 1], &mut tensor); // packed dims
        field_varint(2, 1, &mut tensor); // FLOAT
        field_bytes(8, b"w", &mut tensor);
        field_bytes(9, &raw, &mut tensor);

        // AttributeProto: name = "kernel_shape", ints = [3], i = 7, f = 0.5, s = "x"
        let mut attr = Vec::new();
        field_bytes(1, b"kernel_shape", &mut attr);
        field_bytes(8, &[3], &mut attr);
        field_varint(3, 7, &mut attr);
        field_f32(2, 0.5, &mut attr);
        field_bytes(4, b"x", &mut attr);

        // NodeProto: op_type = "Conv", name = "n", input = ["in", "w"], output = ["out"], attribute
        let mut node = Vec::new();
        field_bytes(1, b"in", &mut node);
        field_bytes(1, b"w", &mut node);
        field_bytes(2, b"out", &mut node);
        field_bytes(3, b"n", &mut node);
        field_bytes(4, b"Conv", &mut node);
        field_bytes(5, &attr, &mut node);

        // GraphProto: node + initializer
        let mut graph = Vec::new();
        field_bytes(1, &node, &mut graph);
        field_bytes(5, &tensor, &mut graph);

        // ModelProto: graph = 7 (plus an unknown field to exercise skipping)
        let mut model = Vec::new();
        field_varint(3, 42, &mut model); // unknown varint field
        field_bytes(7, &graph, &mut model);

        let parsed = parse_model(&model).unwrap();
        assert_eq!(parsed.nodes.len(), 1);
        let n = parsed.node("n").unwrap();
        assert_eq!(n.op_type, "Conv");
        assert_eq!(n.input, ["in", "w"]);
        assert_eq!(n.output, ["out"]);
        let a = n.attr("kernel_shape").unwrap();
        assert_eq!(a.ints, [3]);
        assert_eq!(a.int(), Some(7));
        assert_eq!(a.float(), Some(0.5));
        assert_eq!(a.string(), Some("x"));

        let w = parsed.tensor("w").unwrap();
        assert_eq!(w.dims, [2, 1]);
        assert_eq!(w.f32_values().unwrap(), [1.0, -2.5]);
    }
}
