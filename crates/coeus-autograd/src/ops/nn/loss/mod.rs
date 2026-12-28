/// Binary cross-entropy loss.
pub mod bce;
/// Binary cross-entropy from logits (numerically stable).
pub mod bce_with_logits;
/// Cosine embedding loss.
pub mod cosine;
/// Row-wise cosine similarity (PyTorch `F.cosine_similarity`).
pub mod cosine_similarity;
/// Cross-entropy loss.
pub mod cross_entropy;
/// CTC (Connectionist Temporal Classification) loss.
pub mod ctc;
/// Masked cross-entropy and knowledge-distillation divergence losses.
pub mod distill;
/// Huber loss.
pub mod huber;
/// KL divergence loss.
pub mod kl_div;
/// L1 (mean absolute error) loss.
pub mod l1;
/// Margin ranking loss.
pub mod margin_ranking;
/// Multi-label margin loss.
pub mod multi_label_margin;
/// Multi-class margin loss.
pub mod multi_margin;
/// Negative log-likelihood loss.
pub mod nll;
/// Row-wise p-norm pairwise distance.
pub mod pairwise_distance;
/// Poisson negative-log-likelihood loss.
pub mod poisson_nll;
/// Smooth L1 (Huber-β) loss.
pub mod smooth_l1;
/// Soft-margin (logistic) loss.
pub mod soft_margin;
/// Smooth `C^∞` token-level unlikelihood loss.
pub mod unlikelihood;

pub use bce::{binary_cross_entropy, BinaryCrossEntropyNode};
pub use bce_with_logits::{bce_with_logits, BceWithLogitsNode};
pub use cosine::{cosine_embedding_loss, CosineEmbeddingLossNode};
pub use cosine_similarity::{cosine_similarity, CosineSimilarityNode};
pub use cross_entropy::{cross_entropy_loss, CrossEntropyLossNode};
pub use ctc::{ctc_loss, CtcLossNode};
pub use distill::{
    distillation_kl_loss_dense, distillation_kl_loss_sparse_topk, masked_cross_entropy_loss,
    DivergenceKind,
};
pub use huber::{huber_loss, HuberLossNode};
pub use kl_div::{kl_divergence, KlDivLossNode};
pub use l1::{l1_loss, L1LossNode};
pub use margin_ranking::{margin_ranking_loss, MarginRankingLossNode};
pub use multi_label_margin::{multi_label_margin_loss, MultiLabelMarginLossNode};
pub use multi_margin::{multi_margin, MultiMarginNode};
pub use nll::{nll_loss, NllLossNode};
pub use pairwise_distance::{pairwise_distance, PairwiseDistanceNode};
pub use poisson_nll::{poisson_nll, PoissonNllNode};
pub use smooth_l1::{smooth_l1_loss, SmoothL1LossNode};
pub use soft_margin::{soft_margin, SoftMarginNode};
pub use unlikelihood::{token_unlikelihood_loss, token_unlikelihood_loss_device};
