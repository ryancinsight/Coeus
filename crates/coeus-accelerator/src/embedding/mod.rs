mod dispatch;
mod implementation;
mod provider;

pub use dispatch::{embedding_gather, embedding_scatter_add};
pub use provider::EmbeddingProvider;
