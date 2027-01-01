#![cfg(feature = "onnx")]
#![allow(clippy::unwrap_used)]
//! Comprehensive unit tests for extended ONNX operators in `coeus-nn::onnx::ops_ext`.

use coeus_core::SequentialBackend;
use coeus_nn::onnx::{OnnxModel, OnnxValue};
use coeus_tensor::Tensor;
use consus_onnx::ParseLimits;

#[path = "onnx_ops_ext/graph.rs"]
mod graph;
#[path = "onnx_ops_ext/input.rs"]
mod input;
use graph::{
    build_model, pb_attr_graph, pb_attr_int, pb_attr_ints, pb_attr_str, pb_graph, pb_node,
    pb_tensor,
};

fn run_float_graph(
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
        let out = run_float_graph(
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
    let out = run_float_graph(
        &[
            pb_node("Abs", &["x"], &["a"], &[]),
            pb_node("Sqrt", &["a"], &["s"], &[]),
            pb_node("Pow", &["s", "e"], &["p"], &[]),
        ],
        &[pb_tensor::<f32>("e", &[1], &[2.0])],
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
    let out = run_float_graph(
        &[
            pb_node("Greater", &["x", "z"], &["gt"], &[]),
            pb_node("LessOrEqual", &["x", "t"], &["le"], &[]),
            pb_node("And", &["gt", "le"], &["mask"], &[]),
            pb_node("Not", &["mask"], &["inv"], &[]),
            pb_node("Where", &["mask", "x", "z"], &["y"], &[]),
        ],
        &[
            pb_tensor::<f32>("z", &[1], &[0.0]),
            pb_tensor::<f32>("t", &[1], &[2.0]),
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
        let out = run_float_graph(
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

    let ls = run_float_graph(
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

    let inn = run_float_graph(
        &[pb_node(
            "InstanceNormalization",
            &["x", "s", "b"],
            &["y"],
            &[],
        )],
        &[
            pb_tensor::<f32>("s", &[1], &[2.0]),
            pb_tensor::<f32>("b", &[1], &[1.0]),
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
    let out = run_float_graph(
        &[
            pb_node("GatherND", &["x", "idx"], &["g"], &[]),
            pb_node("ScatterND", &["x", "idx", "upd"], &["s"], &[]),
        ],
        &[
            pb_tensor::<i64>("idx", &[2, 2], &[0, 1, 1, 0]),
            pb_tensor::<f32>("upd", &[2], &[9.0, 8.0]),
        ],
        &[("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
        &["g", "s"],
    );
    assert_eq!(out[0].1.to_f32_vec(&b).unwrap(), vec![2.0, 3.0]);
    assert_eq!(out[1].1.to_f32_vec(&b).unwrap(), vec![1.0, 9.0, 8.0, 4.0]);

    // Gather + GatherElements + ArgMax + TopK
    let out2 = run_float_graph(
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
            pb_tensor::<i64>("gi", &[1], &[-1]),
            pb_tensor::<i64>("ge", &[2, 1], &[1, 0]),
            pb_tensor::<i64>("k", &[1], &[1]),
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
    let out3 = run_float_graph(
        &[
            pb_node("Expand", &["v", "sh"], &["e"], &[]),
            pb_node("Split", &["e"], &["s0", "s1"], &[pb_attr_int("axis", 0)]),
            pb_node("NonZero", &["m"], &["nz"], &[]),
            pb_node("Range", &["r0", "r1", "rs"], &["rg"], &[]),
        ],
        &[
            pb_tensor::<i64>("sh", &[2], &[2, 2]),
            pb_tensor::<i64>("m", &[2, 2], &[0, 1, 1, 0]),
            pb_tensor::<i64>("r0", &[], &[0]),
            pb_tensor::<i64>("r1", &[], &[5]),
            pb_tensor::<i64>("rs", &[], &[2]),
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
    let out_nn = run_float_graph(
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
    let out_bl = run_float_graph(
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
    let out_bc = run_float_graph(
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
    let out = run_float_graph(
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
    let out_gen = run_float_graph(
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
        &[pb_tensor::<f32>("one", &[1], &[1.0])],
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
    let inits = [pb_tensor::<f32>("two", &[1], &[2.0])];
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
