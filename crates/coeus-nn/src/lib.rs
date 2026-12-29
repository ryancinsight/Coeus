//! Neural network layer module system built on [`coeus_autograd`].
//!
//! # Module trait
//! [`Module<T, B>`](module::Module) is the core abstraction. Its `forward`
//! method returns a typed [`ModuleError`] so backend, input-contract, and
//! module-state failures cannot be reported as successful execution.
//!
//! # Layer families
//! - **Linear** — [`Linear`], weight + optional bias, Xavier/Kaiming init via [`init`].
//! - **Convolution** — [`Conv1d`], [`Conv2d`], [`Conv3d`] with stride/padding/dilation.
//! - **Normalization** — [`LayerNorm`], [`RMSNorm`], [`BatchNorm1d/2d/3d`](BatchNorm2d), [`GroupNorm`], [`InstanceNorm1d`], [`InstanceNorm2d`], [`InstanceNorm3d`].
//! - **Pooling** — [`MaxPool2d`], [`AvgPool2d`], [`MaxPool3d`], [`AvgPool3d`].
//! - **Attention** — [`MultiHeadAttention`], [`ScaledDotProductAttention`] with [`CausalMask`] / [`NullMask`].
//! - **Transformer** — [`TransformerEncoder`], [`TransformerDecoder`], [`FeedForward`] blocks.
//! - **Positional** — [`SinusoidalEncoding`], [`RotaryEmbedding`].
//! - **Composites** — [`Sequential`], [`StaticSeq`], [`Dropout`], [`Embedding`], [`Softmax`].

// ── Coeus NN ──
// Neural network building blocks.
#![deny(missing_docs)]

/// Activation functions (ReLU, GeLU, SiLU, etc.).
pub mod activation;
/// Attention mechanisms (MHA, SDP, masks).
pub mod attention;
/// Bilinear interaction layer.
pub mod bilinear;
/// Convolution layers (1D/2D/3D and transposed variants).
pub mod conv;
/// Dropout regularization layer.
pub mod dropout;
/// Embedding lookup layer.
pub mod embedding;
/// EmbeddingBag aggregation layer.
pub mod embeddingbag;
/// Weight initialization utilities (Xavier, Kaiming).
pub mod init;
/// Spatial interpolation operations.
pub mod interpolate;
/// Fully-connected linear layer.
pub mod linear;
/// Low-Rank Adaptation (LoRA) wrapper for linear layers.
pub mod lora;
/// Loss functions (cross-entropy, MSE, etc.).
pub mod loss;
/// Core `Module` trait for neural network layers.
pub mod module;
/// Stability-focused Sparse Mixture of Experts (MoE) feed-forward layers.
pub mod moe;
/// Normalization layers (LayerNorm, BatchNorm, GroupNorm, etc.).
pub mod normalization;
/// Pure-Rust ONNX inference graph executor backed by `consus-onnx` and `coeus-ops`.
#[cfg(feature = "onnx")]
pub mod onnx;
/// Learnable parameter wrapper.
/// Pooling layers (max, average, global).
pub mod pool;
/// Positional encoding layers (sinusoidal, RoPE).
pub mod positional;
/// Regularization layers (AlphaDropout, FeatureAlphaDropout, GaussianNoise, LocalResponseNorm).
pub mod regularization;
/// Recurrent layers (LSTM, GRU).
pub mod rnn;
/// Shared stabilized sparse top-K routing primitives (MoH + MoE).
pub mod routing;
/// Sequential and static-sequence module containers.
pub mod sequential;
/// Softmax layer and functional softmax.
pub mod softmax;
/// SwiGLU gated feed-forward unit.
pub mod swiglu;
/// Transformer encoder, decoder, and sub-layers.
pub mod transformer;

pub use activation::{
    celu, elu, gelu, gelu_tanh, glu, hardshrink, hardsigmoid, hardswish, hardtanh, leaky_relu,
    log_sigmoid, mish, prelu, relu, sigmoid, silu, softplus, softshrink, softsign, tanh,
    tanhshrink, threshold, Celu, CeluOp, GeLU, GeLUTanh, Hardshrink, HardshrinkOp, Hardsigmoid,
    HardsigmoidOp, Hardswish, HardswishOp, Hardtanh, HardtanhOp, LeakyReLU, LogSigmoid, Mish,
    PReLU, ReLU, SiLU, Sigmoid, Softplus, Softshrink, SoftshrinkOp, Softsign, SoftsignOp, Tanh,
    Tanhshrink, Threshold, ThresholdNode, ELU, GLU,
};
pub use attention::{
    build_block_bidirectional_attention_mask, build_head_tiered_attention_mask,
    log_length_attention_scale, multi_head_attention_cross, quest_upper_bound_dot,
    score_blocks_quest_host, score_blocks_quest_stacked_host, select_top_k_blocks,
    sparse_shared_kv_single_token_decode, sparse_shared_kv_single_token_decode_tiered,
    AttentionMask, BlockSummary, CausalMask, GatedDeltaNet, GatedLinearAttention,
    GroupedQueryAttention, KvBlock, KvCache, KvCachePolicy, MhaProjectionParams,
    MixtureOfHeadsAttention, MixtureOfHeadsConfig, MohHeadDecision, MohHeadGate, MohOutput,
    MultiHeadAttention, NullMask, RecurrentState, ScaledDotProductAttention, SdpAttentionDispatch,
    SinkRopeMode, KV_BLOCK_SIZE, LINEAR_ATTN_CHUNK_SIZE,
};
pub use bilinear::{bilinear, Bilinear};
pub use conv::{
    Conv, Conv1d, Conv2d, Conv3d, ConvDim, ConvTranspose, ConvTranspose1d, ConvTranspose2d,
    ConvTranspose3d, DepthwiseConv3d, Dim1D, Dim2D, Dim3D, Fold1d, Fold2d, Unfold1d, Unfold2d,
};
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use embeddingbag::{EmbeddingBag, EmbeddingBagMode};
pub use init::{kaiming_uniform, xavier_uniform};
pub use interpolate::{interpolate_1d, interpolate_2d, ResizeMode};
pub use linear::Linear;
pub use lora::{LoraConfig, LoraLinear};
pub use loss::{
    bce_with_logits, binary_cross_entropy, cosine_embedding_loss, cosine_similarity,
    cross_entropy_loss, ctc_loss, distillation_kl_loss_dense, distillation_kl_loss_sparse_topk,
    gaussian_nll_loss, hinge_embedding_loss, huber_loss, kl_divergence, l1_loss,
    margin_ranking_loss, masked_cross_entropy_loss, mse_loss, multi_label_soft_margin_loss,
    multi_margin, nanmean, nansum, nll_loss, pairwise_distance, poisson_nll, smooth_l1_loss,
    soft_margin, triplet_margin_loss, triplet_margin_with_distance_loss, DivergenceKind,
};
pub use module::{Module, ModuleError, ModuleResult, ParameterLoadError};
pub use moe::{MoeConfig, MoeMemoryStats, MoeOutput, MoeUpcycleStrategy, SparseMoe, SwiGluExpert};
pub use normalization::{
    group_norm, layer_norm, rms_norm, BatchNorm1d, BatchNorm2d, BatchNorm3d, GroupNorm,
    InstanceNorm1d, InstanceNorm2d, InstanceNorm3d, LayerNorm, NormalizedShape, RMSNorm,
};
pub use pool::{
    AdaptiveAvgPool1d, AdaptiveAvgPool2d, AdaptiveMaxPool1d, AdaptiveMaxPool2d, AvgPool1d,
    AvgPool2d, AvgPool3d, GlobalAvgPool1d, GlobalAvgPool2d, GlobalAvgPool3d, GlobalMaxPool2d,
    GlobalMaxPool3d, MaxPool1d, MaxPool2d, MaxPool3d,
};
pub use positional::{dca_relative_distance, RopeScaling, RotaryEmbedding, SinusoidalEncoding};
pub use regularization::{AlphaDropout, FeatureAlphaDropout, GaussianNoise, LocalResponseNorm};
pub use rnn::{Bidirectional, GRUCell, Gru, LSTMCell, Lstm, RNNCell, Rnn, RnnNonlinearity};
pub use routing::{
    select_top_k_slots_host, RouterConfig, RouterScoreKind, RouterStabilityMetrics,
    RoutingDecision, SparseRouter, TopKSelectionResult,
};
pub use sequential::{ModuleExt, Sequential, StaticSeq};
pub use softmax::{softmax, Softmax};
pub use swiglu::{swiglu_activate, SwiGlu};
pub use transformer::{
    feed_forward, transformer_decoder_layer, transformer_encoder_layer, FeedForward, Transformer,
    TransformerDecoder, TransformerDecoderLayer, TransformerDecoderLayerParams, TransformerEncoder,
    TransformerEncoderLayer, TransformerEncoderLayerParams,
};
