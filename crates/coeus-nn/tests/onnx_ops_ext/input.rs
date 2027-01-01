//! Exercise real graph input binding independently of output payload size.
use super::graph::{build_model, pb_node};
use coeus_core::SequentialBackend;
use coeus_nn::onnx::{OnnxModel, OnnxValue, OnnxWorkspace};
use coeus_tensor::Tensor;
use mnemosyne::counting::{measure, CountingAllocator};
use tracing::info_span;

#[global_allocator]
static ALLOCATOR: CountingAllocator<mnemosyne::Mnemosyne> =
    CountingAllocator::new(mnemosyne::Mnemosyne);

type Input = Tensor<f32, SequentialBackend>;
type Model = OnnxModel<SequentialBackend>;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn model(op: &str) -> Model {
    let bytes = build_model(&[pb_node(op, &["x"], &["y"], &[])], &[], &["x"], &["y"]);
    Model::from_bytes(&bytes).expect("compile graph")
}

fn storage(model: &Model, rows: usize, transpose: bool) -> (usize, usize) {
    let (feed, expected, materialized) = info_span!("arrange", rows, transpose).in_scope(|| {
        let data: Vec<_> = (0..rows * 2)
            .map(|i| f32::from(u16::try_from(i).expect("exact integer")))
            .collect();
        let tensor = Input::from_slice_on([rows, 2], &data, &SequentialBackend).expect("matrix");
        let view = if transpose { tensor.t() } else { tensor };
        let ((), cost) = measure(|| drop(view.host_cow_on(&SequentialBackend).expect("host read")));
        let n = i64::try_from(rows).expect("row count");
        (
            [("x", OnnxValue::Float(view))],
            if transpose { [2, n] } else { [n, 2] },
            cost.bytes_allocated,
        )
    });
    let mut ws = OnnxWorkspace::new();
    let mut run = || {
        model
            .run_with_workspace(&feed, &SequentialBackend, &mut ws)
            .expect("Shape")
    };
    let (outputs, cold) = info_span!("act").in_scope(|| measure(&mut run));
    let cold_guard = info_span!("assert").entered();
    assert_eq!(
        outputs[0]
            .1
            .to_i64_vec(&SequentialBackend)
            .expect("dimensions"),
        expected
    );
    drop(cold_guard);
    let ((), warm) = info_span!("act").in_scope(|| measure(|| drop(run())));
    let _assert = info_span!("assert").entered();
    tracing::info!(rows, transpose, materialized, ?cold, ?warm, "input storage");
    assert_eq!(
        warm.bytes_allocated, warm.bytes_deallocated,
        "steady shape must not grow the pool"
    );
    (
        cold.bytes_allocated - materialized,
        warm.bytes_allocated - materialized,
    )
}

#[test]
fn contiguous_input_has_no_temporary_payload_after_warmup() {
    let _guard = trace();
    let graph = info_span!("arrange").in_scope(|| model("Shape"));
    // Both inputs have rank two. Only the retained activation scales with
    // cardinality. Shape emits two integers for either input.
    let (small_cold, small_warm) = storage(&graph, 2, false);
    let (large_cold, large_warm) = storage(&graph, 4096, false);
    let _assert = info_span!("assert").entered();
    assert_eq!(large_warm, small_warm);
    assert_eq!(large_cold - small_cold, (4096 - 2) * 2 * size_of::<f32>());
}

#[test]
fn transpose_moves_the_materialized_vector_without_retaining_spares() {
    let _guard = trace();
    let graph = info_span!("arrange").in_scope(|| model("Shape"));
    // Removing Tensor's independently measured strided read leaves only
    // graph metadata, for both cold and warmed workspaces.
    let small = storage(&graph, 2, true);
    let large = storage(&graph, 4096, true);
    info_span!("assert").in_scope(|| assert_eq!(small, large));
}

#[test]
fn reused_inputs_preserve_offset_order_and_caller_storage() {
    let _guard = trace();
    let (graph, base) = info_span!("arrange").in_scope(|| {
        (
            model("Neg"),
            Input::from_slice_on(
                [4, 3],
                &[91., 92., 93., -1., 2., -3., 4., -5., 6., 81., 82., 83.],
                &SequentialBackend,
            )
            .expect("matrix"),
        )
    });
    let view = base.slice(&[(1, 3), (0, 3)]);
    let mut ws = OnnxWorkspace::new();
    for (tensor, shape, expected) in [
        (view.clone(), [2, 3], [1., -2., 3., -4., 5., -6.]),
        (view.t(), [3, 2], [1., -4., -2., 5., 3., -6.]),
        (view, [2, 3], [1., -2., 3., -4., 5., -6.]),
    ] {
        let output = info_span!("act").in_scope(|| {
            graph
                .run_with_workspace(
                    &[("x", OnnxValue::Float(tensor))],
                    &SequentialBackend,
                    &mut ws,
                )
                .expect("Neg")
        });
        let _assert = info_span!("assert").entered();
        assert_eq!(output[0].1.shape(), shape);
        assert_eq!(output[0].1.as_float().expect("float").as_slice(), expected);
        assert_eq!(
            base.as_slice(),
            [91., 92., 93., -1., 2., -3., 4., -5., 6., 81., 82., 83.]
        );
    }
}

#[test]
fn smaller_transpose_preserves_larger_contiguous_capacity() {
    let _guard = trace();
    let (graph, big, small) = info_span!("arrange").in_scope(|| {
        let matrix =
            Input::from_slice_on([4096, 2], &vec![1.; 8192], &SequentialBackend).expect("matrix");
        let view = matrix.slice(&[(0, 2048), (0, 2)]).t();
        (
            model("Shape"),
            [("x", OnnxValue::Float(matrix))],
            [("x", OnnxValue::Float(view))],
        )
    });
    let mut ws = OnnxWorkspace::new();
    let mut run = |feed: &[(&str, OnnxValue<SequentialBackend>)]| {
        graph
            .run_with_workspace(feed, &SequentialBackend, &mut ws)
            .expect("Shape")
    };
    let act_guard = info_span!("act").entered();
    drop(run(&big));
    let ((), warm) = measure(|| drop(run(&big)));
    let middle = run(&small);
    let (last, after) = measure(|| run(&big));
    drop(act_guard);
    let _assert = info_span!("assert").entered();
    assert_eq!(
        middle[0]
            .1
            .to_i64_vec(&SequentialBackend)
            .expect("transpose"),
        [2, 2048]
    );
    assert_eq!(
        last[0].1.to_i64_vec(&SequentialBackend).expect("matrix"),
        [4096, 2]
    );
    assert_eq!(after.bytes_allocated, warm.bytes_allocated);
}

#[test]
fn descending_transposes_leave_room_for_larger_feeds() {
    let _guard = trace();
    let (graph, matrix) = info_span!("arrange").in_scope(|| {
        (
            model("Shape"),
            Input::from_slice_on([8192, 2], &vec![1.; 16384], &SequentialBackend).expect("matrix"),
        )
    });
    let mut ws = OnnxWorkspace::new();
    let mut run = |feed: &[(&str, OnnxValue<SequentialBackend>)]| {
        graph
            .run_with_workspace(feed, &SequentialBackend, &mut ws)
            .expect("Shape")
    };
    // Visit as many distinct compatible capacities as there are pool entries.
    for rows in (4073..=4096).rev() {
        let view = matrix.slice(&[(0, rows), (0, 2)]).t();
        let feed = [("x", OnnxValue::Float(view))];
        let output = info_span!("act", rows).in_scope(|| run(&feed));
        let _assert = info_span!("assert").entered();
        assert_eq!(
            output[0].1.to_i64_vec(&SequentialBackend).expect("shape"),
            [2, i64::try_from(rows).expect("rows")]
        );
    }
    let feed = [("x", OnnxValue::Float(matrix))];
    let (cold, warm) = info_span!("act").in_scope(|| {
        let ((), cold) = measure(|| drop(run(&feed)));
        let ((), warm) = measure(|| drop(run(&feed)));
        (cold, warm)
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(
            cold.bytes_allocated,
            warm.bytes_allocated + 16384 * size_of::<f32>()
        )
    });
}
#[path = "input/admission.rs"]
mod admission;
