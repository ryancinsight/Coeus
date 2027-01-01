//! Opt-in real-model ONNX parity and latency benchmark against `cv2.dnn` reference fixtures.
//!
//! Run with:
//! ```text
//! COEUS_ONNX_MODELS_DIR=/tmp/opensdt-theia-coeus/assets/models/facial \
//! COEUS_ONNX_REF_DIR=/tmp/coeus-onnx-bench \
//! cargo +1.97.0 test --release -p coeus-nn --features onnx --test onnx_real_models -- --ignored --nocapture
//! ```

#[cfg(feature = "onnx")]
#[path = "onnx_real_models/inference.rs"]
mod inference;

#[path = "onnx_real_models/contracts.rs"]
mod contracts;
#[path = "onnx_real_models/fixture.rs"]
mod fixture;
#[path = "onnx_real_models/parity.rs"]
mod parity;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}
