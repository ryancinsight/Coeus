//! Protobuf graph fixtures for the public ONNX executor.
fn pb_varint_raw(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
    out
}

fn pb_key(field: u32, wire: u8) -> Vec<u8> {
    pb_varint_raw((u64::from(field) << 3) | u64::from(wire))
}

fn pb_varint(field: u32, v: u64) -> Vec<u8> {
    let mut out = pb_key(field, 0);
    out.extend(pb_varint_raw(v));
    out
}

fn pb_bytes(field: u32, data: &[u8]) -> Vec<u8> {
    let mut out = pb_key(field, 2);
    out.extend(pb_varint_raw(data.len() as u64));
    out.extend_from_slice(data);
    out
}

pub(super) fn pb_attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    a.extend(pb_varint(3, v as u64));
    a.extend(pb_varint(20, 2));
    a
}

pub(super) fn pb_attr_str(name: &str, v: &str) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    a.extend(pb_bytes(4, v.as_bytes()));
    a.extend(pb_varint(20, 3));
    a
}

pub(super) fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    for &v in vals {
        a.extend(pb_varint(8, v as u64));
    }
    a.extend(pb_varint(20, 7));
    a
}

pub(super) fn pb_attr_graph(name: &str, graph: &[u8]) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    a.extend(pb_bytes(6, graph));
    a.extend(pb_varint(20, 5));
    a
}

pub(super) trait Initializer: Copy {
    const DATA_TYPE: u64;
    fn encode(self, raw: &mut Vec<u8>);
}

impl Initializer for f32 {
    const DATA_TYPE: u64 = 1;
    fn encode(self, raw: &mut Vec<u8>) {
        raw.extend_from_slice(&self.to_le_bytes());
    }
}

impl Initializer for i64 {
    const DATA_TYPE: u64 = 7;
    fn encode(self, raw: &mut Vec<u8>) {
        raw.extend_from_slice(&self.to_le_bytes());
    }
}

pub(super) fn pb_tensor<T: Initializer>(name: &str, dims: &[u64], vals: &[T]) -> Vec<u8> {
    let mut tensor = Vec::new();
    for &dim in dims {
        tensor.extend(pb_varint(1, dim));
    }
    tensor.extend(pb_varint(2, T::DATA_TYPE));
    if !name.is_empty() {
        tensor.extend(pb_bytes(8, name.as_bytes()));
    }
    let mut raw = Vec::with_capacity(size_of_val(vals));
    for &value in vals {
        value.encode(&mut raw);
    }
    tensor.extend(pb_bytes(9, &raw));
    tensor
}

pub(super) fn pb_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        n.extend(pb_bytes(1, i.as_bytes()));
    }
    for o in outputs {
        n.extend(pb_bytes(2, o.as_bytes()));
    }
    n.extend(pb_bytes(3, op.as_bytes()));
    n.extend(pb_bytes(4, op.as_bytes()));
    for a in attrs {
        n.extend(pb_bytes(5, a));
    }
    n
}

pub(super) fn pb_graph(
    nodes: &[Vec<u8>],
    inits: &[Vec<u8>],
    inputs: &[&str],
    outputs: &[&str],
) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        g.extend(pb_bytes(1, n));
    }
    for init in inits {
        g.extend(pb_bytes(5, init));
    }
    for i in inputs {
        g.extend(pb_bytes(11, &pb_bytes(1, i.as_bytes())));
    }
    for o in outputs {
        g.extend(pb_bytes(12, &pb_bytes(1, o.as_bytes())));
    }
    g
}

pub(super) fn build_model(
    nodes: &[Vec<u8>],
    inits: &[Vec<u8>],
    inputs: &[&str],
    outputs: &[&str],
) -> Vec<u8> {
    let g = pb_graph(nodes, inits, inputs, outputs);
    let mut m = pb_varint(1, 8);
    m.extend(pb_bytes(7, &g));
    m
}
