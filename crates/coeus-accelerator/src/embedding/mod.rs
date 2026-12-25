mod dispatch;
mod implementation;
mod provider;

pub use dispatch::{
    embedding_gather, embedding_gather_unchecked, embedding_scatter_add,
    embedding_scatter_add_unchecked,
};
pub use provider::EmbeddingProvider;
