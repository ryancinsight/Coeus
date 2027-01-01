//! Real graph regressions for a saturated workspace.
use super::{
    build_model, measure, model, pb_node, trace, Input, Model, OnnxValue, OnnxWorkspace,
    SequentialBackend,
};
use tracing::info_span;

fn shape_cost(graph: &Model, ws: &mut OnnxWorkspace, rows: usize) -> (usize, usize) {
    let feed = info_span!("arrange", rows).in_scope(|| {
        let tensor = Input::from_slice_on([rows, 2], &vec![-3.; rows * 2], &SequentialBackend)
            .expect("matrix");
        [("x", OnnxValue::Float(tensor))]
    });
    let (dims, cost) = info_span!("act", rows).in_scope(|| {
        measure(|| {
            let output = graph
                .run_with_workspace(&feed, &SequentialBackend, ws)
                .expect("Shape");
            let OnnxValue::Int64 { data, .. } = &output[0].1 else {
                panic!("integer shape")
            };
            <[i64; 2]>::try_from(data.as_slice()).expect("rank two")
        })
    });
    let _assert = info_span!("assert", rows).entered();
    assert_eq!(dims, [i64::try_from(rows).expect("rows"), 2]);
    tracing::info!(?cost);
    (cost.bytes_allocated, cost.bytes_deallocated)
}

#[test]
fn full_pool_admits_growth_and_preserves_recent_sizes() {
    let _guard = trace();
    let graph = info_span!("arrange").in_scope(|| model("Shape"));
    let mut ws = OnnxWorkspace::new();
    for rows in 1..=24 {
        shape_cost(&graph, &mut ws, rows);
    }
    // Refresh the oldest entry. The next eviction must now be row count two.
    let metadata = shape_cost(&graph, &mut ws, 1);
    let cold = shape_cost(&graph, &mut ws, 8192);
    let warm = shape_cost(&graph, &mut ws, 8192);
    let recent = shape_cost(&graph, &mut ws, 1);
    let again = shape_cost(&graph, &mut ws, 8192);
    let _assert = info_span!("assert").entered();
    assert_eq!(warm, metadata);
    assert_eq!(recent, metadata);
    assert_eq!(again, metadata);
    assert_eq!(cold.0, metadata.0 + 16384 * size_of::<f32>());
    assert_eq!(cold.1, metadata.1 + 4 * size_of::<f32>());
}

#[test]
fn oversized_spares_do_not_prevent_small_admission() {
    let _guard = trace();
    let graph = info_span!("arrange").in_scope(|| model("Shape"));
    let mut ws = OnnxWorkspace::new();
    for rows in 2049..=2072 {
        shape_cost(&graph, &mut ws, rows);
    }
    // All capacities exceed the 4096-element cutoff for a tiny request.
    let metadata = shape_cost(&graph, &mut ws, 2072);
    let cold = shape_cost(&graph, &mut ws, 2);
    let warm = shape_cost(&graph, &mut ws, 2);
    let _assert = info_span!("assert").entered();
    assert_eq!(cold.0, metadata.0 + 4 * size_of::<f32>());
    assert_eq!(warm, metadata);
    assert_eq!(cold.1, metadata.1 + 4098 * size_of::<f32>());
}

#[test]
fn saturated_pool_recovers_after_missing_operand_and_reuses_both_inputs() {
    let _guard = trace();
    let (graph, shape, feed) = info_span!("arrange").in_scope(|| {
        let bytes = build_model(
            &[pb_node("Add", &["a", "b"], &["y"], &[])],
            &[],
            &["a", "b"],
            &["y"],
        );
        let matrix = |pair: [f32; 2]| {
            OnnxValue::Float(
                Input::from_slice_on([4096, 2], &pair.repeat(4096), &SequentialBackend)
                    .expect("matrix"),
            )
        };
        (
            Model::from_bytes(&bytes).expect("Add"),
            model("Shape"),
            [("a", matrix([3., -4.])), ("b", matrix([-8., 6.]))],
        )
    });
    let mut ws = OnnxWorkspace::new();
    for rows in 1..=24 {
        shape_cost(&shape, &mut ws, rows);
    }
    let failure = info_span!("act")
        .in_scope(|| graph.run_with_workspace(&feed[..1], &SequentialBackend, &mut ws));
    info_span!("assert").in_scope(|| assert!(failure.is_err()));
    let mut run = || {
        let (output, cost) = info_span!("act").in_scope(|| {
            measure(|| {
                graph
                    .run_with_workspace(&feed, &SequentialBackend, &mut ws)
                    .expect("Add")
            })
        });
        let _assert = info_span!("assert").entered();
        let result = output[0].1.as_float().expect("float");
        assert_eq!(result.shape(), [4096, 2]);
        assert_eq!(result.as_slice(), [-5., 2.].repeat(4096));
        cost.bytes_allocated
    };
    let cold = run();
    let warm = run();
    let repeat = run();
    let _assert = info_span!("assert").entered();
    assert_eq!(warm, repeat);
    assert!(cold >= warm + 8192 * size_of::<f32>());
}
