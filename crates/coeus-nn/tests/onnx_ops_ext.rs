#![cfg(feature = "onnx")]
#![allow(clippy::unwrap_used)]
//! Comprehensive unit tests for extended ONNX operators in `coeus-nn::onnx::ops_ext`.

use coeus_core::SequentialBackend;
use coeus_nn::onnx::{OnnxModel, OnnxValue};
use coeus_tensor::Tensor;
use consus_onnx::ParseLimits;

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

fn pb_attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    a.extend(pb_varint(3, v as u64));
    a.extend(pb_varint(20, 2));
    a
}

fn pb_attr_str(name: &str, v: &str) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    a.extend(pb_bytes(4, v.as_bytes()));
    a.extend(pb_varint(20, 3));
    a
}

fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    for &v in vals {
        a.extend(pb_varint(8, v as u64));
    }
    a.extend(pb_varint(20, 7));
    a
}

fn pb_attr_graph(name: &str, graph: &[u8]) -> Vec<u8> {
    let mut a = pb_bytes(1, name.as_bytes());
    a.extend(pb_bytes(6, graph));
    a.extend(pb_varint(20, 5));
    a
}

fn pb_tensor_f32(name: &str, dims: &[u64], vals: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        t.extend(pb_varint(1, d));
    }
    t.extend(pb_varint(2, 1));
    if !name.is_empty() {
        t.extend(pb_bytes(8, name.as_bytes()));
    }
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    t.extend(pb_bytes(9, &raw));
    t
}

fn pb_tensor_i64(name: &str, dims: &[u64], vals: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        t.extend(pb_varint(1, d));
    }
    t.extend(pb_varint(2, 7));
    if !name.is_empty() {
        t.extend(pb_bytes(8, name.as_bytes()));
    }
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    t.extend(pb_bytes(9, &raw));
    t
}

fn pb_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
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

fn pb_graph(nodes: &[Vec<u8>], inits: &[Vec<u8>], inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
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

fn build_model(nodes: &[Vec<u8>], inits: &[Vec<u8>], inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let g = pb_graph(nodes, inits, inputs, outputs);
    let mut m = pb_varint(1, 8);
    m.extend(pb_bytes(7, &g));
    m
}

fn run_f32(
    nodes: &[Vec<u8>],
    inits: &[Vec<u8>],
    inputs: &[(&str, &[usize], &[f32])],
    outputs: &[&str],
) -> Vec<(String, OnnxValue<SequentialBackend>)> {
    let b = SequentialBackend;
    let in_names: Vec<&str> = inputs.iter().map(|&(n, _, _)| n).collect();
    let bytes = build_model(nodes, inits, &in_names, outputs);
    let model =
        OnnxModel::<SequentialBackend>::from_bytes_with_limits(&bytes, ParseLimits::default(), &b)
            .expect("load model");
    let feed: Vec<(&str, OnnxValue<SequentialBackend>)> = inputs
        .iter()
        .map(|&(n, sh, d)| {
            (
                n,
                OnnxValue::Float(Tensor::from_slice_on(sh, d, &b).unwrap()),
            )
        })
        .collect();
    model.run(&feed, &b).expect("run model")
}

#[test]
fn unary_math_and_pow() {
    let b = SequentialBackend;
    let x = [-4.0_f32, 0.0, 1.0, 4.0];
    for (op, expected) in [
        ("Abs", [4.0, 0.0, 1.0, 4.0]),
        ("Neg", [4.0, 0.0, -1.0, -4.0]),
        ("Exp", [(-4.0_f32).exp(), 1.0, 1.0_f32.exp(), 4.0_f32.exp()]),
        ("Sin", [(-4.0_f32).sin(), 0.0, 1.0_f32.sin(), 4.0_f32.sin()]),
        ("Cos", [(-4.0_f32).cos(), 1.0, 1.0_f32.cos(), 4.0_f32.cos()]),
        ("Erf", [-0.99999994, 0.0, 0.8427008, 0.99999994]),
    ] {
        let out = run_f32(
            &[pb_node(op, &["x"], &["y"], &[])],
            &[],
            &[("x", &[4], &x)],
            &["y"],
        );
        let y = out[0].1.to_f32_vec(&b).unwrap();
        for (a, e) in y.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5, "{op}: got {a}, expected {e}");
        }
    }
    let out = run_f32(
        &[
            pb_node("Abs", &["x"], &["a"], &[]),
            pb_node("Sqrt", &["a"], &["s"], &[]),
            pb_node("Pow", &["s", "e"], &["p"], &[]),
        ],
        &[pb_tensor_f32("e", &[1], &[2.0])],
        &[("x", &[4], &x)],
        &["p"],
    );
    let p = out[0].1.to_f32_vec(&b).unwrap();
    for (a, e) in p.iter().zip([4.0_f32, 0.0, 1.0, 4.0].iter()) {
        assert!((a - e).abs() < 1e-5);
    }
}

#[test]
fn comparisons_booleans_and_where() {
    let b = SequentialBackend;
    let out = run_f32(
        &[
            pb_node("Greater", &["x", "z"], &["gt"], &[]),
            pb_node("LessOrEqual", &["x", "t"], &["le"], &[]),
            pb_node("And", &["gt", "le"], &["mask"], &[]),
            pb_node("Not", &["mask"], &["inv"], &[]),
            pb_node("Where", &["mask", "x", "z"], &["y"], &[]),
        ],
        &[
            pb_tensor_f32("z", &[1], &[0.0]),
            pb_tensor_f32("t", &[1], &[2.0]),
        ],
        &[("x", &[4], &[-1.0, 1.0, 2.0, 3.0])],
        &["y", "inv"],
    );
    assert_eq!(out[0].1.to_f32_vec(&b).unwrap(), vec![0.0, 1.0, 2.0, 0.0]);
    assert_eq!(out[1].1.to_i64_vec(&b).unwrap(), vec![1, 0, 0, 1]);
}

#[test]
fn reductions_log_softmax_and_instance_norm() {
    let b = SequentialBackend;
    let x = [3.0_f32, 4.0, 0.0, 5.0];
    for (op, expected) in [
        ("ReduceSum", vec![7.0_f32, 5.0]),
        ("ReduceMean", vec![3.5, 2.5]),
        ("ReduceMax", vec![4.0, 5.0]),
        ("ReduceL2", vec![5.0, 5.0]),
    ] {
        let out = run_f32(
            &[pb_node(
                op,
                &["x"],
                &["y"],
                &[pb_attr_ints("axes", &[1]), pb_attr_int("keepdims", 0)],
            )],
            &[],
            &[("x", &[2, 2], &x)],
            &["y"],
        );
        assert_eq!(out[0].1.shape(), &[2]);
        let y = out[0].1.to_f32_vec(&b).unwrap();
        for (a, e) in y.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5, "{op}: {a} vs {e}");
        }
    }

    let ls = run_f32(
        &[pb_node(
            "LogSoftmax",
            &["x"],
            &["y"],
            &[pb_attr_int("axis", -1)],
        )],
        &[],
        &[("x", &[1, 2], &[0.0, 0.0])],
        &["y"],
    );
    let lsv = ls[0].1.to_f32_vec(&b).unwrap();
    assert!((lsv[0] - (-(2.0_f32.ln()))).abs() < 1e-6);

    let inn = run_f32(
        &[pb_node(
            "InstanceNormalization",
            &["x", "s", "b"],
            &["y"],
            &[],
        )],
        &[
            pb_tensor_f32("s", &[1], &[2.0]),
            pb_tensor_f32("b", &[1], &[1.0]),
        ],
        &[("x", &[1, 1, 1, 2], &[0.0, 2.0])],
        &["y"],
    );
    let inv = inn[0].1.to_f32_vec(&b).unwrap();
    assert!((inv[0] - (-1.0)).abs() < 1e-4 && (inv[1] - 3.0).abs() < 1e-4);
}

#[test]
fn gather_scatter_expand_split_range_nonzero_argmax_topk() {
    let b = SequentialBackend;
    // GatherND + ScatterND
    let out = run_f32(
        &[
            pb_node("GatherND", &["x", "idx"], &["g"], &[]),
            pb_node("ScatterND", &["x", "idx", "upd"], &["s"], &[]),
        ],
        &[
            pb_tensor_i64("idx", &[2, 2], &[0, 1, 1, 0]),
            pb_tensor_f32("upd", &[2], &[9.0, 8.0]),
        ],
        &[("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
        &["g", "s"],
    );
    assert_eq!(out[0].1.to_f32_vec(&b).unwrap(), vec![2.0, 3.0]);
    assert_eq!(out[1].1.to_f32_vec(&b).unwrap(), vec![1.0, 9.0, 8.0, 4.0]);

    // Gather + GatherElements + ArgMax + TopK
    let out2 = run_f32(
        &[
            pb_node("Gather", &["x", "gi"], &["g"], &[pb_attr_int("axis", 0)]),
            pb_node(
                "GatherElements",
                &["x", "ge"],
                &["gel"],
                &[pb_attr_int("axis", 1)],
            ),
            pb_node(
                "ArgMax",
                &["x"],
                &["am"],
                &[pb_attr_int("axis", 1), pb_attr_int("keepdims", 0)],
            ),
            pb_node(
                "TopK",
                &["x", "k"],
                &["tv", "ti"],
                &[pb_attr_int("axis", 1), pb_attr_int("largest", 1)],
            ),
        ],
        &[
            pb_tensor_i64("gi", &[1], &[-1]),
            pb_tensor_i64("ge", &[2, 1], &[1, 0]),
            pb_tensor_i64("k", &[1], &[1]),
        ],
        &[("x", &[2, 2], &[1.0, 5.0, 7.0, 2.0])],
        &["g", "gel", "am", "tv", "ti"],
    );
    assert_eq!(out2[0].1.to_f32_vec(&b).unwrap(), vec![7.0, 2.0]);
    assert_eq!(out2[1].1.to_f32_vec(&b).unwrap(), vec![5.0, 7.0]);
    assert_eq!(out2[2].1.to_i64_vec(&b).unwrap(), vec![1, 0]);
    assert_eq!(out2[3].1.to_f32_vec(&b).unwrap(), vec![5.0, 7.0]);
    assert_eq!(out2[4].1.to_i64_vec(&b).unwrap(), vec![1, 0]);

    // Expand + Split + NonZero + Range
    let out3 = run_f32(
        &[
            pb_node("Expand", &["v", "sh"], &["e"], &[]),
            pb_node("Split", &["e"], &["s0", "s1"], &[pb_attr_int("axis", 0)]),
            pb_node("NonZero", &["m"], &["nz"], &[]),
            pb_node("Range", &["r0", "r1", "rs"], &["rg"], &[]),
        ],
        &[
            pb_tensor_i64("sh", &[2], &[2, 2]),
            pb_tensor_i64("m", &[2, 2], &[0, 1, 1, 0]),
            pb_tensor_i64("r0", &[], &[0]),
            pb_tensor_i64("r1", &[], &[5]),
            pb_tensor_i64("rs", &[], &[2]),
        ],
        &[("v", &[1, 2], &[3.0, 4.0])],
        &["s0", "s1", "nz", "rg"],
    );
    assert_eq!(out3[0].1.to_f32_vec(&b).unwrap(), vec![3.0, 4.0]);
    assert_eq!(out3[1].1.to_f32_vec(&b).unwrap(), vec![3.0, 4.0]);
    assert_eq!(out3[2].1.shape(), &[2, 2]);
    assert_eq!(out3[2].1.to_i64_vec(&b).unwrap(), vec![0, 1, 1, 0]);
    assert_eq!(out3[3].1.to_i64_vec(&b).unwrap(), vec![0, 2, 4]);
}

#[test]
fn grid_sample_nearest_ties_even_and_bilinear_and_bicubic() {
    let b = SequentialBackend;
    // With W=2, H=2, align_corners=0: grid=-1.0 maps to pixel coord -0.5.
    // IEEE round-to-even maps -0.5 -> 0 (matching PyTorch/ONNX Runtime).
    let x = [10.0_f32, 20.0, 30.0, 40.0];
    let g = [-1.0_f32, -1.0, 0.0, 0.0];
    let out_nn = run_f32(
        &[pb_node(
            "GridSample",
            &["x", "g"],
            &["y"],
            &[
                pb_attr_str("mode", "nearest"),
                pb_attr_str("padding_mode", "zeros"),
                pb_attr_int("align_corners", 0),
            ],
        )],
        &[],
        &[("x", &[1, 1, 2, 2], &x), ("g", &[1, 1, 2, 2], &g)],
        &["y"],
    );
    let y_nn = out_nn[0].1.to_f32_vec(&b).unwrap();
    assert_eq!(y_nn[0], 10.0, "nearest(-0.5) must round_ties_even to 0");

    // Bilinear at center (0, 0) with align_corners=1 -> average of 4 corners = 25.0
    let out_bl = run_f32(
        &[pb_node(
            "GridSample",
            &["x", "g"],
            &["y"],
            &[
                pb_attr_str("mode", "bilinear"),
                pb_attr_int("align_corners", 1),
            ],
        )],
        &[],
        &[("x", &[1, 1, 2, 2], &x), ("g", &[1, 1, 1, 2], &[0.0, 0.0])],
        &["y"],
    );
    assert!((out_bl[0].1.to_f32_vec(&b).unwrap()[0] - 25.0).abs() < 1e-5);

    // Bicubic smoke + border padding
    let out_bc = run_f32(
        &[pb_node(
            "GridSample",
            &["x", "g"],
            &["y"],
            &[
                pb_attr_str("mode", "bicubic"),
                pb_attr_str("padding_mode", "border"),
                pb_attr_int("align_corners", 0),
            ],
        )],
        &[],
        &[("x", &[1, 1, 2, 2], &x), ("g", &[1, 1, 1, 2], &[0.0, 0.0])],
        &["y"],
    );
    assert!(out_bc[0].1.to_f32_vec(&b).unwrap()[0].is_finite());
}

#[test]
fn einsum_lightglue_fast_paths_and_general_fallback() {
    let b = SequentialBackend;
    // bmd,bnd->bmn with [1,2,3] x [1,2,3]
    let a = [1.0_f32, 0.0, 0.0, 0.0, 2.0, 0.0];
    let c = [3.0_f32, 0.0, 0.0, 0.0, 4.0, 0.0];
    let out = run_f32(
        &[pb_node(
            "Einsum",
            &["a", "b"],
            &["y"],
            &[pb_attr_str("equation", "bmd,bnd->bmn")],
        )],
        &[],
        &[("a", &[1, 2, 3], &a), ("b", &[1, 2, 3], &c)],
        &["y"],
    );
    assert_eq!(out[0].1.shape(), &[1, 2, 2]);
    assert_eq!(out[0].1.to_f32_vec(&b).unwrap(), vec![3.0, 0.0, 0.0, 8.0]);

    // General fallback: ij,jk->ik
    let out_gen = run_f32(
        &[pb_node(
            "Einsum",
            &["a", "b"],
            &["y"],
            &[pb_attr_str("equation", "ij,jk->ik")],
        )],
        &[],
        &[
            ("a", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            ("b", &[2, 2], &[2.0, 0.0, 0.0, 3.0]),
        ],
        &["y"],
    );
    assert_eq!(
        out_gen[0].1.to_f32_vec(&b).unwrap(),
        vec![2.0, 6.0, 6.0, 12.0]
    );
}

#[test]
fn if_branch_captures_outer_scope_activation() {
    let b = SequentialBackend;
    let then_g = pb_graph(
        &[pb_node("Add", &["h", "one"], &["t_out"], &[])],
        &[pb_tensor_f32("one", &[1], &[1.0])],
        &[],
        &["t_out"],
    );
    let else_g = pb_graph(
        &[pb_node("Neg", &["h"], &["e_out"], &[])],
        &[],
        &[],
        &["e_out"],
    );
    let nodes = [
        pb_node("Mul", &["x", "two"], &["h"], &[]),
        pb_node(
            "If",
            &["cond"],
            &["y"],
            &[
                pb_attr_graph("then_branch", &then_g),
                pb_attr_graph("else_branch", &else_g),
            ],
        ),
    ];
    let inits = [pb_tensor_f32("two", &[1], &[2.0])];
    let bytes = build_model(&nodes, &inits, &["x", "cond"], &["y"]);
    let model =
        OnnxModel::<SequentialBackend>::from_bytes_with_limits(&bytes, ParseLimits::default(), &b)
            .unwrap();

    let x_t = Tensor::from_slice_on([2], &[3.0_f32, 4.0], &b).unwrap();
    let out_t = model
        .run(
            &[
                ("x", OnnxValue::Float(x_t.clone())),
                (
                    "cond",
                    OnnxValue::Int64 {
                        data: vec![1],
                        shape: vec![],
                    },
                ),
            ],
            &b,
        )
        .unwrap();
    assert_eq!(out_t[0].1.to_f32_vec(&b).unwrap(), vec![7.0, 9.0]);

    let out_f = model
        .run(
            &[
                ("x", OnnxValue::Float(x_t)),
                (
                    "cond",
                    OnnxValue::Int64 {
                        data: vec![0],
                        shape: vec![],
                    },
                ),
            ],
            &b,
        )
        .unwrap();
    assert_eq!(out_f[0].1.to_f32_vec(&b).unwrap(), vec![-6.0, -8.0]);
}
