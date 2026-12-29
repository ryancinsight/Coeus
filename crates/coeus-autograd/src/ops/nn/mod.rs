// ── Tracked neural network and loss operations module ──

/// Scaled dot-product attention and masking types.
pub mod attention;
/// Convolution layers (1D, 2D, 3D, transpose).
pub mod conv;
/// Dropout layer with tracked random masking.
pub mod dropout;
/// Log-softmax operation.
pub mod log_softmax;
/// Loss functions (BCE, cross-entropy, NLL, Huber, cosine embedding).
pub mod loss;
/// Masked and causal softmax operations.
pub mod masked_softmax;
/// Normalization layers (batchnorm, layernorm, rmsnorm).
pub mod normalization;
/// Pooling layers (max-pool, avg-pool 1D/2D/3D).
pub mod pool;
/// Softmax operation.
pub mod softmax;

pub use attention::{sdp_attention, AttentionMask, CausalMask, NullMask};
pub use conv::{
    conv1d, conv2d, conv3d, conv_transpose1d, conv_transpose2d, conv_transpose3d, fold1d, fold2d,
    unfold1d, unfold2d,
};
pub use dropout::dropout;
pub use log_softmax::log_softmax;
pub use loss::{
    bce_with_logits, binary_cross_entropy, cosine_embedding_loss, cosine_similarity,
    cross_entropy_loss, ctc_loss, distillation_kl_loss_dense, distillation_kl_loss_sparse_topk,
    huber_loss, kl_divergence, l1_loss, margin_ranking_loss, masked_cross_entropy_loss,
    multi_label_margin_loss, multi_margin, nll_loss, pairwise_distance, poisson_nll,
    smooth_l1_loss, soft_margin, token_unlikelihood_loss, token_unlikelihood_loss_device,
    DivergenceKind,
};
pub use masked_softmax::{causal_softmax, masked_softmax};
pub use normalization::{
    batchnorm1d, batchnorm2d, batchnorm3d, batchnorm_nd, layernorm, rmsnorm, BatchNormArgs,
};
pub use pool::{
    adaptive_max_pool1d, avg_pool1d, avg_pool2d, avg_pool3d, max_pool1d, max_pool2d, max_pool3d,
};
pub use softmax::{softmax, softmin};
