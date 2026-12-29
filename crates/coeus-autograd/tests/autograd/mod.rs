mod attention;
mod embedding;
mod exp_log;
mod float16;
mod grad_mode;
mod gradcheck;
mod index_put;
mod input_tracking;
mod linalg;
mod losses;
mod minmax;
mod nn_conv;
mod ops_overloads;
mod prelu;
mod reduce_broadcast;
mod reductions;
mod remainder;
mod scatter_add;
mod shape_ops;
mod sparse;
mod unary_failure;
mod unary_math;

mod gammaln;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}
