pub(crate) mod gather;
mod index_put;
mod index_select;
mod offsets;
mod scatter;
mod selection;

pub use gather::gather;
pub use index_put::index_put;
pub use index_select::index_select;
pub use scatter::scatter_add;
pub use selection::{masked_select, one_hot};

/// Decode the scalar representation used by the existing indexing API.
#[inline]
fn checked_index<T: coeus_core::Scalar>(value: T, extent: usize, operation: &'static str) -> usize {
    let selected = value.to_f64() as usize;
    assert!(
        selected < extent,
        "{operation}: index {selected} out of bounds for extent {extent}"
    );
    selected
}
