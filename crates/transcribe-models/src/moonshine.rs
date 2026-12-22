//! Moonshine offline ASR family (encoder-decoder over raw 16 kHz PCM).
//!
//! Port of `transcribe.cpp/src/arch/moonshine/`:
//! - Encoder: 3-layer Conv1d stem (k=127 s=64 no-bias -> tanh -> GroupNorm(1);
//!   k=7 s=3 -> GELU; k=3 s=2 -> GELU), `enc_n_layers` pre-LN bidirectional
//!   partial-RoPE (interleaved, factor 0.9) transformer blocks + GELU MLP,
//!   final bias-less LayerNorm.
//! - Decoder: tied token embedding, `dec_n_layers` pre-LN blocks (causal
//!   partial-RoPE self-attn with KV cache, unrotated cross-attn with cached
//!   encoder K/V, SwiGLU MLP `silu(gate) * x_proj`), final bias-less LN,
//!   tied logits head, greedy decoding with repetition guard.

use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::Mm;
use crate::fast_ops::{gelu, silu, softmax};
use transcribe_core::backend::Backend;
use transcribe_core::backend::Cpu;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Int, Tensor, TensorData};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MoonshineHParams {
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_n_kv_heads: usize,
    pub enc_ffn_dim: usize,
    pub enc_activation: String,

    pub dec_n_layers: usize,
    pub dec_d_model: usize,
    pub dec_n_heads: usize,
    pub dec_n_kv_heads: usize,
    pub dec_ffn_dim: usize,
    pub dec_max_position_embeddings: usize,
    pub dec_vocab_size: usize,
    pub dec_activation: String,
    pub dec_tie_word_embeddings: bool,

    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub decoder_start_token_id: i32,

    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub attention_bias: bool,
    pub pad_head_dim_multiple: usize,

    pub conv_channels: Vec<usize>,
    pub conv_kernel_sizes: Vec<usize>,
    pub conv_strides: Vec<usize>,
    pub conv_groupnorm_num_groups: usize,
    pub conv_groupnorm_eps: f32,

    pub fe_type: String,
    pub fe_sample_rate: usize,
}

impl MoonshineHParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("moonshine: missing KV {k}")))
        };
        let req_i32 = |k: &str| -> Result<i32, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as i32)
                .or_else(|| gguf.get_i32(k))
                .ok_or_else(|| SessionError::Other(format!("moonshine: missing KV {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("moonshine: missing KV {k}")))
        };
        let req_u32_arr = |k: &str| -> Result<Vec<usize>, SessionError> {
            gguf.get_uint_array(k)
                .map(|v| v.into_iter().map(|x| x as usize).collect())
                .ok_or_else(|| SessionError::Other(format!("moonshine: missing array KV {k}")))
        };

        let enc_n_layers = req_u32("stt.moonshine.encoder.n_layers")?;
        let enc_d_model = req_u32("stt.moonshine.encoder.d_model")?;
        let enc_n_heads = req_u32("stt.moonshine.encoder.n_heads")?;
        let enc_n_kv_heads = gguf
            .get_u32("stt.moonshine.encoder.n_kv_heads")
            .map(|v| v as usize)
            .unwrap_or(enc_n_heads);
        let enc_ffn_dim = req_u32("stt.moonshine.encoder.ffn_dim")?;
        let enc_activation = req_str("stt.moonshine.encoder.activation")?;

        let dec_n_layers = req_u32("stt.moonshine.decoder.n_layers")?;
        let dec_d_model = req_u32("stt.moonshine.decoder.d_model")?;
        let dec_n_heads = req_u32("stt.moonshine.decoder.n_heads")?;
        let dec_n_kv_heads = gguf
            .get_u32("stt.moonshine.decoder.n_kv_heads")
            .map(|v| v as usize)
            .unwrap_or(dec_n_heads);
        let dec_ffn_dim = req_u32("stt.moonshine.decoder.ffn_dim")?;
        let dec_activation = req_str("stt.moonshine.decoder.activation")?;
        let dec_vocab_size = req_u32("stt.moonshine.decoder.vocab_size")?;
        let dec_max_position_embeddings =
            req_u32("stt.moonshine.decoder.max_position_embeddings")?;
        let dec_tie_word_embeddings = gguf
            .get_bool("stt.moonshine.decoder.tie_word_embeddings")
            .unwrap_or(true);

        let bos_token_id = req_i32("stt.moonshine.bos_token_id")?;
        let eos_token_id = req_i32("stt.moonshine.eos_token_id")?;
        let pad_token_id = req_i32("stt.moonshine.pad_token_id")?;
        let decoder_start_token_id = req_i32("stt.moonshine.decoder_start_token_id")?;

        let partial_rotary_factor = gguf
            .get_f32("stt.moonshine.partial_rotary_factor")
            .unwrap_or(0.9);
        let rope_theta = gguf.get_f32("stt.moonshine.rope_theta").unwrap_or(10000.0);
        let attention_bias = gguf.get_bool("stt.moonshine.attention_bias").unwrap_or(false);
        let pad_head_dim_multiple = gguf
            .get_u32("stt.moonshine.pad_head_dim_to_multiple_of")
            .unwrap_or(0) as usize;

        let conv_channels = req_u32_arr("stt.moonshine.conv_stem.channels")?;
        let conv_kernel_sizes = req_u32_arr("stt.moonshine.conv_stem.kernel_sizes")?;
        let conv_strides = req_u32_arr("stt.moonshine.conv_stem.strides")?;
        let conv_groupnorm_num_groups = gguf
            .get_u32("stt.moonshine.conv_stem.groupnorm_num_groups")
            .unwrap_or(1) as usize;
        let conv_groupnorm_eps = gguf
            .get_f32("stt.moonshine.conv_stem.groupnorm_eps")
            .unwrap_or(1e-5);

        let fe_type = req_str("stt.frontend.type")?;
        let fe_sample_rate = req_u32("stt.frontend.sample_rate")?;

        // Cross-field invariants (mirroring weights.cpp)
        if enc_n_layers == 0 || enc_d_model == 0 || enc_n_heads == 0 || enc_ffn_dim == 0 {
            return Err(SessionError::Other(
                "moonshine: encoder hparams must be positive".into(),
            ));
        }
        if enc_d_model % enc_n_heads != 0 {
            return Err(SessionError::Other(format!(
                "moonshine: enc d_model ({enc_d_model}) not divisible by n_heads ({enc_n_heads})"
            )));
        }
        if dec_n_layers == 0
            || dec_d_model == 0
            || dec_n_heads == 0
            || dec_ffn_dim == 0
            || dec_max_position_embeddings == 0
            || dec_vocab_size == 0
        {
            return Err(SessionError::Other(
                "moonshine: decoder hparams must be positive".into(),
            ));
        }
        if dec_d_model % dec_n_heads != 0 {
            return Err(SessionError::Other(format!(
                "moonshine: dec d_model ({dec_d_model}) not divisible by n_heads ({dec_n_heads})"
            )));
        }
        if enc_d_model != dec_d_model {
            return Err(SessionError::Other(format!(
                "moonshine: encoder d_model ({enc_d_model}) != decoder d_model ({dec_d_model})"
            )));
        }
        if enc_activation != "gelu" {
            return Err(SessionError::Other(format!(
                "moonshine: unsupported encoder activation '{enc_activation}' (only 'gelu')"
            )));
        }
        if dec_activation != "silu" {
            return Err(SessionError::Other(format!(
                "moonshine: unsupported decoder activation '{dec_activation}' (only 'silu')"
            )));
        }
        if !dec_tie_word_embeddings {
            return Err(SessionError::Other(
                "moonshine: tie_word_embeddings=false is not supported".into(),
            ));
        }
        if attention_bias {
            return Err(SessionError::Other(
                "moonshine: attention_bias=true is not supported".into(),
            ));
        }
        if partial_rotary_factor <= 0.0 || partial_rotary_factor > 1.0 {
            return Err(SessionError::Other(format!(
                "moonshine: invalid partial_rotary_factor={partial_rotary_factor}"
            )));
        }
        if fe_type != "raw" {
            return Err(SessionError::Other(format!(
                "moonshine: unsupported frontend type '{fe_type}' (only 'raw')"
            )));
        }
        if fe_sample_rate != 16000 {
            return Err(SessionError::Other(format!(
                "moonshine: unsupported sample_rate={fe_sample_rate} (only 16000)"
            )));
        }
        if conv_channels.len() != 3 || conv_kernel_sizes.len() != 3 || conv_strides.len() != 3 {
            return Err(SessionError::Other(
                "moonshine: conv stem expected 3 entries each".into(),
            ));
        }
        if conv_channels[0] != enc_d_model || conv_channels[2] != enc_d_model {
            return Err(SessionError::Other(
                "moonshine: conv stem channels disagree with enc_d_model".into(),
            ));
        }
        if conv_groupnorm_num_groups != 1 {
            return Err(SessionError::Other(format!(
                "moonshine: only num_groups=1 GroupNorm is supported (got {conv_groupnorm_num_groups})"
            )));
        }
        if bos_token_id < 0 || eos_token_id < 0 || pad_token_id < 0 || decoder_start_token_id < 0 {
            return Err(SessionError::Other(
                "moonshine: special token IDs must be non-negative".into(),
            ));
        }

        Ok(Self {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_n_kv_heads,
            enc_ffn_dim,
            enc_activation,
            dec_n_layers,
            dec_d_model,
            dec_n_heads,
            dec_n_kv_heads,
            dec_ffn_dim,
            dec_max_position_embeddings,
            dec_vocab_size,
            dec_activation,
            dec_tie_word_embeddings,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            decoder_start_token_id,
            partial_rotary_factor,
            rope_theta,
            attention_bias,
            pad_head_dim_multiple,
            conv_channels,
            conv_kernel_sizes,
            conv_strides,
            conv_groupnorm_num_groups,
            conv_groupnorm_eps,
            fe_type,
            fe_sample_rate,
        })
    }

    pub fn enc_head_dim(&self) -> usize {
        self.enc_d_model / self.enc_n_heads
    }

    pub fn dec_head_dim(&self) -> usize {
        self.dec_d_model / self.dec_n_heads
    }

    pub fn enc_head_dim_rot(&self) -> usize {
        let r = (self.enc_head_dim() as f32 * self.partial_rotary_factor) as usize;
        r & !1usize
    }

    pub fn dec_head_dim_rot(&self) -> usize {
        let r = (self.dec_head_dim() as f32 * self.partial_rotary_factor) as usize;
        r & !1usize
    }
}

/// Compute the encoder output frame count for `n_samples` raw PCM samples.
pub fn encoder_t_enc(hp: &MoonshineHParams, n_samples: usize) -> usize {
    if n_samples == 0 || hp.conv_kernel_sizes.len() < 3 || hp.conv_strides.len() < 3 {
        return 0;
    }
    let conv_out = |t_in: usize, k: usize, s: usize| -> usize {
        if t_in < k {
            0
        } else {
            (t_in - k) / s + 1
        }
    };
    let t1 = conv_out(n_samples, hp.conv_kernel_sizes[0], hp.conv_strides[0]);
    if t1 == 0 {
        return 0;
    }
    let t2 = conv_out(t1, hp.conv_kernel_sizes[1], hp.conv_strides[1]);
    if t2 == 0 {
        return 0;
    }
    conv_out(t2, hp.conv_kernel_sizes[2], hp.conv_strides[2])
}

// ---------------------------------------------------------------------------
// Tensor loading helpers
// ---------------------------------------------------------------------------

fn load_1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    expected: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != expected {
        return Err(SessionError::Other(format!(
            "moonshine: tensor {name} len {} != expected {expected}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [expected]), device))
}

/// Load a 2D linear weight stored in GGUF as `[in_dim, out_dim]` (row-major `[out_dim, in_dim]`)
/// and transpose to `[in_dim, out_dim]` for `x.mm(w_t)`.
fn load_linear_t<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

/// Load a 3D Conv1d weight stored in GGUF as `[K, in_ch, out_ch]` (row-major `[out_ch, in_ch, K]`).
fn load_conv1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    out_ch: usize,
    in_ch: usize,
    k: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != out_ch * in_ch * k {
        return Err(SessionError::Other(format!(
            "moonshine: tensor {name} len {} != expected {out_ch}x{in_ch}x{k}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(
        TensorData::new(data, [out_ch, in_ch, k]),
        device,
    ))
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct EncStem<B: Backend> {
    conv0_w: Tensor<B, 3>,
    conv1_w: Tensor<B, 3>,
    conv1_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 3>,
    conv2_b: Tensor<B, 1>,
    gn_w: Tensor<B, 1>,
    gn_b: Tensor<B, 1>,
}

struct EncBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    attn_q_t: FastLinear<B>,
    attn_k_t: FastLinear<B>,
    attn_v_t: FastLinear<B>,
    attn_out_t: FastLinear<B>,
    norm_ffn_w: Tensor<B, 1>,
    ffn_fc1_t: FastLinear<B>,
    ffn_fc1_b: Tensor<B, 1>,
    ffn_fc2_t: FastLinear<B>,
    ffn_fc2_b: Tensor<B, 1>,
}

struct DecBlock<B: Backend> {
    norm_self_w: Tensor<B, 1>,
    self_q: crate::fast_linear::FastLinear<B>,
    self_k: crate::fast_linear::FastLinear<B>,
    self_v: crate::fast_linear::FastLinear<B>,
    self_out: crate::fast_linear::FastLinear<B>,

    norm_cross_w: Tensor<B, 1>,
    cross_q: crate::fast_linear::FastLinear<B>,
    cross_k_t: FastLinear<B>,
    cross_v_t: FastLinear<B>,
    cross_out: crate::fast_linear::FastLinear<B>,

    norm_ffn_w: Tensor<B, 1>,
    ffn_fc1: crate::fast_linear::FastLinear<B>,
    ffn_fc2: crate::fast_linear::FastLinear<B>,
}

/// Encoder weights live on `B`; decoder weights on `D` (the host backend in
/// practice, see [`crate::to_backend`]).
struct MoonshineWeights<B: Backend, D: Backend> {
    enc_stem: EncStem<B>,
    enc_blocks: Vec<EncBlock<B>>,
    enc_final_norm_w: Tensor<B, 1>,
    /// `[vocab_size, d_model]`
    token_embd_w: Tensor<D, 2>,
    /// Tied lm_head (`FastLinear`)
    lm_head_t: crate::fast_linear::FastLinear<D>,
    dec_blocks: Vec<DecBlock<D>>,
    dec_final_norm_w: Tensor<D, 1>,
}

impl<B: Backend, D: Backend> MoonshineWeights<B, D> {
    fn load(
        gguf: &GgufFile,
        hp: &MoonshineHParams,
        device: &B::Device,
        dec_device: &D::Device,
    ) -> Result<Self, SessionError> {
        let d = hp.enc_d_model;
        let enc_ff = hp.enc_ffn_dim;
        let dec_h = hp.dec_d_model;
        let dec_ff = hp.dec_ffn_dim;
        let vocab = hp.dec_vocab_size;

        let c0 = hp.conv_channels[0];
        let c1 = hp.conv_channels[1];
        let c2 = hp.conv_channels[2];
        let k0 = hp.conv_kernel_sizes[0];
        let k1 = hp.conv_kernel_sizes[1];
        let k2 = hp.conv_kernel_sizes[2];

        let enc_stem = EncStem {
            conv0_w: load_conv1d(gguf, "enc.conv.0.weight", c0, 1, k0, device)?,
            conv1_w: load_conv1d(gguf, "enc.conv.1.weight", c1, c0, k1, device)?,
            conv1_b: load_1d(gguf, "enc.conv.1.bias", c1, device)?,
            conv2_w: load_conv1d(gguf, "enc.conv.2.weight", c2, c1, k2, device)?,
            conv2_b: load_1d(gguf, "enc.conv.2.bias", c2, device)?,
            gn_w: load_1d(gguf, "enc.conv.norm.weight", d, device)?,
            gn_b: load_1d(gguf, "enc.conv.norm.bias", d, device)?,
        };

        let enc_final_norm_w = load_1d(gguf, "enc.final_norm.weight", d, device)?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), d, device)?,
                attn_q_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.q.weight"), d, d, device)?,
                attn_k_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.k.weight"), d, d, device)?,
                attn_v_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.v.weight"), d, d, device)?,
                attn_out_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.out.weight"), d, d, device)?,
                norm_ffn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.weight"), d, device)?,
                ffn_fc1_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.fc1.weight"), d, enc_ff, device)?,
                ffn_fc1_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.fc1.bias"), enc_ff, device)?,
                ffn_fc2_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.fc2.weight"), enc_ff, d, device)?,
                ffn_fc2_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.fc2.bias"), d, device)?,
            });
        }

        let emb_data = gguf.load_f32("dec.token_embd.weight")?;
        if emb_data.len() != vocab * dec_h {
            return Err(SessionError::Other(format!(
                "moonshine: dec.token_embd.weight len {} != expected {vocab}x{dec_h}",
                emb_data.len()
            )));
        }
        let lm_head_t = crate::fast_linear::FastLinear::from_row_major(&emb_data, None, dec_h, vocab, dec_device);
        let token_embd_w =
            Tensor::<D, 2>::from_data(TensorData::new(emb_data, [vocab, dec_h]), dec_device);
        let dec_final_norm_w = load_1d(gguf, "dec.final_norm.weight", dec_h, dec_device)?;

        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(DecBlock {
                norm_self_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_self.weight"), dec_h, dec_device)?,
                self_q: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.self_attn.q.weight"), None, dec_h, dec_h, dec_device)?,
                self_k: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.self_attn.k.weight"), None, dec_h, dec_h, dec_device)?,
                self_v: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.self_attn.v.weight"), None, dec_h, dec_h, dec_device)?,
                self_out: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.self_attn.out.weight"), None, dec_h, dec_h, dec_device)?,
                norm_cross_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_cross.weight"), dec_h, dec_device)?,
                cross_q: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.cross_attn.q.weight"), None, dec_h, dec_h, dec_device)?,
                cross_k_t: load_linear_t(gguf, &format!("dec.blocks.{i}.cross_attn.k.weight"), dec_h, dec_h, dec_device)?,
                cross_v_t: load_linear_t(gguf, &format!("dec.blocks.{i}.cross_attn.v.weight"), dec_h, dec_h, dec_device)?,
                cross_out: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.cross_attn.out.weight"), None, dec_h, dec_h, dec_device)?,
                norm_ffn_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_ffn.weight"), dec_h, dec_device)?,
                ffn_fc1: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.ffn.fc1.weight"), Some(&format!("dec.blocks.{i}.ffn.fc1.bias")), dec_h, 2 * dec_ff, dec_device)?,
                ffn_fc2: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.ffn.fc2.weight"), Some(&format!("dec.blocks.{i}.ffn.fc2.bias")), dec_ff, dec_h, dec_device)?,
            });
        }

        Ok(Self {
            enc_stem,
            enc_blocks,
            enc_final_norm_w,
            token_embd_w,
            lm_head_t,
            dec_blocks,
            dec_final_norm_w,
        })
    }
}

// ---------------------------------------------------------------------------
// Math primitives
// ---------------------------------------------------------------------------

/// Bias-less LayerNorm over the last dim of `[T, D]`.
fn layer_norm_no_bias<B: Backend>(
    x: Tensor<B, 2>,
    weight: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(weight), None, eps, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    let normed = centered / (var + eps).sqrt();
    normed * weight.clone().unsqueeze_dim(0)
}

/// GroupNorm with `num_groups = 1` over `[1, C, T]` (normalizes jointly over `(C, T)`),
/// then applies per-channel affine `gn_w * y + gn_b`.
fn group_norm_1<B: Backend>(
    x: Tensor<B, 3>,
    w: &Tensor<B, 1>,
    b: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 3> {
    let [batch, c, t] = x.dims();
    let flat = x.reshape([batch, c * t]);
    let mean = flat.clone().mean_dim(1);
    let centered = flat - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    let normed = (centered / (var + eps).sqrt()).reshape([batch, c, t]);
    let w = w.clone().reshape([1, c, 1]);
    let b = b.clone().reshape([1, c, 1]);
    normed * w + b
}

/// Interleaved (GPT-J / `GGML_ROPE_TYPE_NORMAL`) partial RoPE.
/// `x` has shape `[n_heads, T, head_dim]`; `pos_offset` is the starting position.
/// Rotates the leading `rot_dim` (even) channels; leaves `[rot_dim..head_dim]` untouched.
pub(crate) fn apply_partial_rope<B: Backend>(
    x: Tensor<B, 3>,
    pos_offset: usize,
    rot_dim: usize,
    rope_theta: f32,
    device: &B::Device,
) -> Tensor<B, 3> {
    let [n_heads, t, head_dim] = x.dims();
    if rot_dim == 0 {
        return x;
    }
    let half = rot_dim / 2;
    let mut cos_vals = Vec::with_capacity(t * half);
    let mut sin_vals = Vec::with_capacity(t * half);
    let inv_freqs: Vec<f32> = (0..half)
        .map(|i| rope_theta.powf(-2.0 * (i as f32) / (rot_dim as f32)))
        .collect();
    for p in 0..t {
        let pos = (pos_offset + p) as f32;
        for &freq in &inv_freqs {
            let angle = pos * freq;
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }
    let cos = Tensor::<B, 3>::from_data(TensorData::new(cos_vals, [1, t, half]), device);
    let sin = Tensor::<B, 3>::from_data(TensorData::new(sin_vals, [1, t, half]), device);

    let x_rot = x.clone().slice([0..n_heads, 0..t, 0..rot_dim]);
    let pairs = x_rot.reshape([n_heads, t, half, 2]);
    let x_even = pairs
        .clone()
        .slice([0..n_heads, 0..t, 0..half, 0..1])
        .reshape([n_heads, t, half]);
    let x_odd = pairs
        .slice([0..n_heads, 0..t, 0..half, 1..2])
        .reshape([n_heads, t, half]);

    let out_even = x_even.clone() * cos.clone() - x_odd.clone() * sin.clone();
    let out_odd = x_even * sin + x_odd * cos;

    let rotated = Tensor::cat(
        vec![out_even.unsqueeze_dim::<4>(3), out_odd.unsqueeze_dim::<4>(3)],
        3,
    )
    .reshape([n_heads, t, rot_dim]);

    if rot_dim < head_dim {
        let x_pass = x.slice([0..n_heads, 0..t, rot_dim..head_dim]);
        Tensor::cat(vec![rotated, x_pass], 2)
    } else {
        rotated
    }
}

// ---------------------------------------------------------------------------
// Repetition guard (port of transcribe-repetition-guard.h)
// ---------------------------------------------------------------------------

struct RepeatBar {
    max_block: usize,
    copies: usize,
    min_tokens: usize,
    max_tokens: usize,
    min_copies: usize,
}

const STOP_BAR: RepeatBar = RepeatBar {
    max_block: 128,
    copies: 8,
    min_tokens: 64,
    max_tokens: 192,
    min_copies: 4,
};

const BUDGET_TRIM_BAR: RepeatBar = RepeatBar {
    max_block: 256,
    copies: 3,
    min_tokens: 32,
    max_tokens: 256 * 3,
    min_copies: 3,
};

fn repeat_copies_needed(bar: &RepeatBar, block: usize) -> usize {
    let span = (bar.copies * block).max(bar.min_tokens).min(bar.max_tokens);
    bar.min_copies.max((span + block - 1) / block)
}

fn repeating_tail_block(ids: &[i32], bar: &RepeatBar) -> usize {
    let n = ids.len();
    for block in 1..=bar.max_block {
        let copies = repeat_copies_needed(bar, block);
        let span = block * copies;
        if span > n {
            continue;
        }
        let mut periodic = true;
        for i in (n - span + block..n).rev() {
            if ids[i] != ids[i - block] {
                periodic = false;
                break;
            }
        }
        if periodic {
            return block;
        }
    }
    0
}

fn trim_repeating_tail(ids: &mut Vec<i32>, block: usize) {
    let mut n = ids.len();
    while block > 0 && n >= 2 * block && ids[n - block..n] == ids[n - 2 * block..n - block] {
        n -= block;
    }
    ids.truncate(n);
}

pub(crate) fn stop_on_repetition(ids: &mut Vec<i32>) -> bool {
    let block = repeating_tail_block(ids, &STOP_BAR);
    if block > 0 {
        trim_repeating_tail(ids, block);
        true
    } else {
        false
    }
}

pub(crate) fn trim_repetition_at_budget_stop(ids: &mut Vec<i32>) {
    let block = repeating_tail_block(ids, &BUDGET_TRIM_BAR);
    if block > 0 {
        trim_repeating_tail(ids, block);
    }
}

// ---------------------------------------------------------------------------
// Moonshine session
// ---------------------------------------------------------------------------

/// Encoder output `[t_enc, d_model]` of one clip.
fn encode_audio<B: Backend, D: Backend>(
    hp: &MoonshineHParams,
    w: &MoonshineWeights<B, D>,
    audio: &[f32],
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    let n_samples = audio.len();
    let t_enc = encoder_t_enc(&hp, n_samples);
    if t_enc == 0 {
        return Err(SessionError::Other(format!(
            "moonshine encoder: input too short (n_samples={n_samples} produces T_enc=0)"
        )));
    }

    let x = Tensor::<B, 3>::from_data(
        TensorData::new(audio.to_vec(), [1, 1, n_samples]),
        device,
    );

    // Conv0: k=127, s=64, no bias -> tanh -> GroupNorm(1)
    let x = conv1d(
        x,
        w.enc_stem.conv0_w.clone(),
        None,
        ConvOptions::new([hp.conv_strides[0]], [0], [1], 1),
    );
    let x = x.tanh();
    let x = group_norm_1(
        x,
        &w.enc_stem.gn_w,
        &w.enc_stem.gn_b,
        hp.conv_groupnorm_eps,
    );

    // Conv1: k=7, s=3, bias -> gelu
    let x = conv1d(
        x,
        w.enc_stem.conv1_w.clone(),
        Some(w.enc_stem.conv1_b.clone()),
        ConvOptions::new([hp.conv_strides[1]], [0], [1], 1),
    );
    let x = gelu(x);

    // Conv2: k=3, s=2, bias -> gelu
    let x = conv1d(
        x,
        w.enc_stem.conv2_w.clone(),
        Some(w.enc_stem.conv2_b.clone()),
        ConvOptions::new([hp.conv_strides[2]], [0], [1], 1),
    );
    let x = gelu(x);

    let [_, d_model, t] = x.dims();
    let mut h = x.reshape([d_model, t]).transpose();

    let n_heads = hp.enc_n_heads;
    let head_dim = hp.enc_head_dim();
    let rot_dim = hp.enc_head_dim_rot();
    let scale = 1.0 / (head_dim as f32).sqrt();

    for blk in &w.enc_blocks {
        let y = layer_norm_no_bias(h.clone(), &blk.norm_attn_w, 1e-5);
        let q = y
            .clone()
            .lin(&blk.attn_q_t)
            .reshape([t, n_heads, head_dim])
            .swap_dims(0, 1);
        let k = y
            .clone()
            .lin(&blk.attn_k_t)
            .reshape([t, n_heads, head_dim])
            .swap_dims(0, 1);
        let v = y
            .lin(&blk.attn_v_t)
            .reshape([t, n_heads, head_dim])
            .swap_dims(0, 1);

        let q = apply_partial_rope(q, 0, rot_dim, hp.rope_theta, device);
        let k = apply_partial_rope(k, 0, rot_dim, hp.rope_theta, device);

        let ctx = crate::fast_ops::attention_heads(q, k, v, scale)
            .lin(&blk.attn_out_t);
        h = h + ctx;

        let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
        let ff = gelu(y.lin(&blk.ffn_fc1_t) + blk.ffn_fc1_b.clone().unsqueeze_dim(0))
            .lin(&blk.ffn_fc2_t)
            + blk.ffn_fc2_b.clone().unsqueeze_dim(0);
        h = h + ff;
    }

    Ok(layer_norm_no_bias(h, &w.enc_final_norm_w, 1e-5))
}

pub struct Moonshine<B: Backend> {
    hp: MoonshineHParams,
    weights: MoonshineWeights<B, Cpu>,
    dec_device: <Cpu as Backend>::Device,
    tok: Tokenizer,
    device: B::Device,
}

impl<B: Backend> Moonshine<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = MoonshineHParams::from_gguf(gguf)?;
        let dec_device = <Cpu as Backend>::Device::default();
        let weights = MoonshineWeights::load(gguf, &hp, device, &dec_device)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        Ok(Self {
            hp,
            weights,
            dec_device,
            tok,
            device: device.clone(),
        })
    }

    fn encode(&self, audio: &[f32]) -> Result<Tensor<B, 2>, SessionError> {
        transcribe_core::timing::encode(|| {
            encode_audio(&self.hp, &self.weights, audio, &self.device)
        })
    }

    fn decode_greedy(
        &self,
        enc_out: Tensor<B, 2>,
        max_tokens_override: Option<usize>,
        temperature: f32,
        abort: Option<&transcribe_core::session::AbortHook>,
    ) -> Result<(Vec<i32>, bool), SessionError> {
        let enc_out = crate::to_backend::<2, B, Cpu>(enc_out, &self.dec_device);
        let [t_enc, _] = enc_out.dims();
        let n_layers = self.hp.dec_n_layers;
        let d_model = self.hp.dec_d_model;
        let n_heads = self.hp.dec_n_heads;
        let head_dim = self.hp.dec_head_dim();
        let rot_dim = self.hp.dec_head_dim_rot();
        let ffn_dim = self.hp.dec_ffn_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut cross_k_cache = Vec::with_capacity(n_layers);
        let mut cross_v_cache = Vec::with_capacity(n_layers);
        for blk in &self.weights.dec_blocks {
            let ck = enc_out
                .clone()
                .lin(&blk.cross_k_t)
                .reshape([t_enc, n_heads, head_dim])
                .swap_dims(0, 1);
            let cv = enc_out
                .clone()
                .lin(&blk.cross_v_t)
                .reshape([t_enc, n_heads, head_dim])
                .swap_dims(0, 1);
            // Stored as K^T, compacted once: the per-token matmul reuses it as-is.
            cross_k_cache.push(crate::contiguous(ck.swap_dims(1, 2)));
            cross_v_cache.push(crate::contiguous(cv));
        }

        let mut self_k_cache: Vec<Option<Tensor<Cpu, 3>>> = vec![None; n_layers];
        let mut self_v_cache: Vec<Option<Tensor<Cpu, 3>>> = vec![None; n_layers];

        let max_pos = match max_tokens_override {
            Some(m) if m > 0 => m.min(self.hp.dec_max_position_embeddings),
            _ => self.hp.dec_max_position_embeddings,
        };
        let eos = self.hp.eos_token_id;
        let mut cur_token = self.hp.decoder_start_token_id;
        let mut generated_ids: Vec<i32> = Vec::new();
        let mut repeating = false;
        let mut aborted = false;
        let mut rng = crate::SampleRng::new(0x4d4f_4f4e_5301);

        for pos in 0..max_pos {
            if abort.is_some_and(|a| a.fired()) {
                aborted = true;
                break;
            }
            let idx = Tensor::<Cpu, 1, Int>::from_data(TensorData::new(vec![cur_token], [1]), &self.dec_device);
            let mut h = self.weights.token_embd_w.clone().select(0, idx);

            for (il, blk) in self.weights.dec_blocks.iter().enumerate() {
                // 1. Pre-LN causal self-attention with partial RoPE + KV cache
                let y = layer_norm_no_bias(h.clone(), &blk.norm_self_w, 1e-5);
                let q = blk.self_q.forward(y.clone())
                    .reshape([1, n_heads, head_dim])
                    .swap_dims(0, 1);
                let k_new = blk.self_k.forward(y.clone())
                    .reshape([1, n_heads, head_dim])
                    .swap_dims(0, 1);
                let v_new = blk.self_v.forward(y)
                    .reshape([1, n_heads, head_dim])
                    .swap_dims(0, 1);

                let q = apply_partial_rope(q, pos, rot_dim, self.hp.rope_theta, &self.dec_device);
                let k_new = apply_partial_rope(k_new, pos, rot_dim, self.hp.rope_theta, &self.dec_device);

                let k_all = match self_k_cache[il].take() {
                    Some(prev) => Tensor::cat(vec![prev, k_new], 1),
                    None => k_new,
                };
                let v_all = match self_v_cache[il].take() {
                    Some(prev) => Tensor::cat(vec![prev, v_new], 1),
                    None => v_new,
                };
                let scores = q.mm_scaled(k_all.clone().swap_dims(1, 2), scale);
                let attn = softmax(scores, 2);
                let ctx = blk.self_out.forward(
                    attn.mm(v_all.clone())
                        .swap_dims(0, 1)
                        .reshape([1, d_model]),
                );
                self_k_cache[il] = Some(k_all);
                self_v_cache[il] = Some(v_all);
                h = h + ctx;

                // 2. Pre-LN cross-attention (no RoPE)
                let y = layer_norm_no_bias(h.clone(), &blk.norm_cross_w, 1e-5);
                let q = blk.cross_q.forward(y)
                    .reshape([1, n_heads, head_dim])
                    .swap_dims(0, 1);
                let scores = q.mm_scaled(cross_k_cache[il].clone(), scale);
                let attn = softmax(scores, 2);
                let ctx = blk.cross_out.forward(
                    attn.mm(cross_v_cache[il].clone())
                        .swap_dims(0, 1)
                        .reshape([1, d_model]),
                );
                h = h + ctx;

                // 3. Pre-LN SwiGLU MLP: fc1 -> [x_proj, gate], silu(gate) * x_proj -> fc2
                let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
                let fc1 = blk.ffn_fc1.forward(y);
                let x_proj = fc1.clone().slice([0..1, 0..ffn_dim]);
                let gate = fc1.slice([0..1, ffn_dim..2 * ffn_dim]);
                let ff = blk.ffn_fc2.forward(silu(gate) * x_proj);
                h = h + ff;
            }

            let h = layer_norm_no_bias(h, &self.weights.dec_final_norm_w, 1e-5);
            let logits = self.weights.lm_head_t.forward(h);
            let logits_host = crate::host_vec(&logits);
            let next_token = crate::sample_f32(&logits_host, temperature, &mut rng);

            if next_token == eos {
                cur_token = eos;
                break;
            }
            generated_ids.push(next_token);
            cur_token = next_token;
            if stop_on_repetition(&mut generated_ids) {
                repeating = true;
                break;
            }
        }

        if !repeating && !aborted && cur_token != eos {
            trim_repetition_at_budget_stop(&mut generated_ids);
        }

        Ok((generated_ids, aborted))
    }

    /// Lockstep greedy decoding for multiple clips: linears, norms, MLP and
    /// tied lm_head run once over `[active, d]` per step while self/cross
    /// attention runs per sequence against its own caches.
    fn decode_greedy_batch(
        &self,
        enc_outs: Vec<Tensor<B, 2>>,
        max_tokens_override: Option<usize>,
        temperature: f32,
        abort: Option<&transcribe_core::session::AbortHook>,
    ) -> Vec<(Vec<i32>, bool)> {
        let n_seq = enc_outs.len();
        if n_seq == 0 {
            return Vec::new();
        }
        let n_layers = self.hp.dec_n_layers;
        let d_model = self.hp.dec_d_model;
        let n_heads = self.hp.dec_n_heads;
        let head_dim = self.hp.dec_head_dim();
        let rot_dim = self.hp.dec_head_dim_rot();
        let ffn_dim = self.hp.dec_ffn_dim;
        let vocab = self.hp.dec_vocab_size;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut cross_k_caches: Vec<Vec<Tensor<Cpu, 3>>> = Vec::with_capacity(n_seq);
        let mut cross_v_caches: Vec<Vec<Tensor<Cpu, 3>>> = Vec::with_capacity(n_seq);
        for enc_out in enc_outs {
            let enc_out = crate::to_backend::<2, B, Cpu>(enc_out, &self.dec_device);
            let [t_enc, _] = enc_out.dims();
            let mut cks = Vec::with_capacity(n_layers);
            let mut cvs = Vec::with_capacity(n_layers);
            for blk in &self.weights.dec_blocks {
                let ck = enc_out
                    .clone()
                    .lin(&blk.cross_k_t)
                    .reshape([t_enc, n_heads, head_dim])
                    .swap_dims(0, 1);
                let cv = enc_out
                    .clone()
                    .lin(&blk.cross_v_t)
                    .reshape([t_enc, n_heads, head_dim])
                    .swap_dims(0, 1);
                cks.push(crate::contiguous(ck.swap_dims(1, 2)));
                cvs.push(crate::contiguous(cv));
            }
            cross_k_caches.push(cks);
            cross_v_caches.push(cvs);
        }

        let mut self_k_caches: Vec<Vec<Option<Tensor<Cpu, 3>>>> =
            (0..n_seq).map(|_| vec![None; n_layers]).collect();
        let mut self_v_caches: Vec<Vec<Option<Tensor<Cpu, 3>>>> =
            (0..n_seq).map(|_| vec![None; n_layers]).collect();

        let max_pos = match max_tokens_override {
            Some(m) if m > 0 => m.min(self.hp.dec_max_position_embeddings),
            _ => self.hp.dec_max_position_embeddings,
        };
        let eos = self.hp.eos_token_id;
        let mut cur_tokens = vec![self.hp.decoder_start_token_id; n_seq];
        let mut rngs: Vec<crate::SampleRng> = (0..n_seq)
            .map(|i| crate::SampleRng::new(0x4d4f_4f4e_5302 ^ (i as u64 + 1)))
            .collect();
        let mut generated: Vec<Vec<i32>> = vec![Vec::new(); n_seq];
        let mut repeating = vec![false; n_seq];
        let mut aborted = vec![false; n_seq];
        let mut active: Vec<usize> = (0..n_seq).collect();

        for pos in 0..max_pos {
            if active.is_empty() {
                break;
            }
            if abort.is_some_and(|a| a.fired()) {
                for &s in &active {
                    aborted[s] = true;
                }
                break;
            }
            let nb = active.len();
            let tok_ids: Vec<i32> = active.iter().map(|&s| cur_tokens[s]).collect();
            let idx = Tensor::<Cpu, 1, Int>::from_data(TensorData::new(tok_ids, [nb]), &self.dec_device);
            let mut h = self.weights.token_embd_w.clone().select(0, idx);

            for (il, blk) in self.weights.dec_blocks.iter().enumerate() {
                // 1. Pre-LN causal self-attention with partial RoPE + per-seq KV cache
                let y = layer_norm_no_bias(h.clone(), &blk.norm_self_w, 1e-5);
                let q_all = blk.self_q.forward(y.clone());
                let k_all_new = blk.self_k.forward(y.clone());
                let v_all_new = blk.self_v.forward(y);
                let mut self_rows = Vec::with_capacity(nb);
                for (bi, &s) in active.iter().enumerate() {
                    let q = q_all
                        .clone()
                        .slice([bi..bi + 1, 0..d_model])
                        .reshape([1, n_heads, head_dim])
                        .swap_dims(0, 1);
                    let k_new = k_all_new
                        .clone()
                        .slice([bi..bi + 1, 0..d_model])
                        .reshape([1, n_heads, head_dim])
                        .swap_dims(0, 1);
                    let v_new = v_all_new
                        .clone()
                        .slice([bi..bi + 1, 0..d_model])
                        .reshape([1, n_heads, head_dim])
                        .swap_dims(0, 1);
                    let q = apply_partial_rope(q, pos, rot_dim, self.hp.rope_theta, &self.dec_device);
                    let k_new = apply_partial_rope(k_new, pos, rot_dim, self.hp.rope_theta, &self.dec_device);
                    let k_all = match self_k_caches[s][il].take() {
                        Some(prev) => Tensor::cat(vec![prev, k_new], 1),
                        None => k_new,
                    };
                    let v_all = match self_v_caches[s][il].take() {
                        Some(prev) => Tensor::cat(vec![prev, v_new], 1),
                        None => v_new,
                    };
                    let scores = q.mm_scaled(k_all.clone().swap_dims(1, 2), scale);
                    let attn = softmax(scores, 2);
                    let row = attn
                        .mm(v_all.clone())
                        .swap_dims(0, 1)
                        .reshape([1, d_model]);
                    self_k_caches[s][il] = Some(k_all);
                    self_v_caches[s][il] = Some(v_all);
                    self_rows.push(row);
                }
                h = h + blk.self_out.forward(Tensor::cat(self_rows, 0));

                // 2. Pre-LN cross-attention
                let y = layer_norm_no_bias(h.clone(), &blk.norm_cross_w, 1e-5);
                let q_all = blk.cross_q.forward(y);
                let mut cross_rows = Vec::with_capacity(nb);
                for (bi, &s) in active.iter().enumerate() {
                    let q = q_all
                        .clone()
                        .slice([bi..bi + 1, 0..d_model])
                        .reshape([1, n_heads, head_dim])
                        .swap_dims(0, 1);
                    let scores = q.mm_scaled(cross_k_caches[s][il].clone(), scale);
                    let attn = softmax(scores, 2);
                    let row = attn
                        .mm(cross_v_caches[s][il].clone())
                        .swap_dims(0, 1)
                        .reshape([1, d_model]);
                    cross_rows.push(row);
                }
                h = h + blk.cross_out.forward(Tensor::cat(cross_rows, 0));

                // 3. Pre-LN SwiGLU MLP
                let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
                let fc1 = blk.ffn_fc1.forward(y);
                let x_proj = fc1.clone().slice([0..nb, 0..ffn_dim]);
                let gate = fc1.slice([0..nb, ffn_dim..2 * ffn_dim]);
                h = h + blk.ffn_fc2.forward(silu(gate) * x_proj);
            }

            let h = layer_norm_no_bias(h, &self.weights.dec_final_norm_w, 1e-5);
            let logits = self.weights.lm_head_t.forward(h);
            let logits_host = crate::host_vec(&logits);

            let mut next_active = Vec::with_capacity(nb);
            for (bi, &s) in active.iter().enumerate() {
                let row = &logits_host[bi * vocab..(bi + 1) * vocab];
                let next_token = crate::sample_f32(row, temperature, &mut rngs[s]);
                if next_token == eos {
                    cur_tokens[s] = eos;
                    continue;
                }
                generated[s].push(next_token);
                cur_tokens[s] = next_token;
                if stop_on_repetition(&mut generated[s]) {
                    repeating[s] = true;
                    continue;
                }
                next_active.push(s);
            }
            active = next_active;
        }

        for s in 0..n_seq {
            if !repeating[s] && !aborted[s] && cur_tokens[s] != eos {
                trim_repetition_at_budget_stop(&mut generated[s]);
            }
        }
        generated.into_iter().zip(aborted).collect()
    }
}

impl<B: Backend, D: Backend> MoonshineWeights<B, D> {
    /// Encoder and decoder linears with their GGUF weight names (LoRA
    /// training; the tied embedding/head is not offered).
    fn linears_mut(&mut self) -> (Vec<(String, &mut FastLinear<B>)>, Vec<(String, &mut FastLinear<D>)>) {
        let mut enc = Vec::new();
        for (i, b) in self.enc_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            enc.push((p("attn.q"), &mut b.attn_q_t));
            enc.push((p("attn.k"), &mut b.attn_k_t));
            enc.push((p("attn.v"), &mut b.attn_v_t));
            enc.push((p("attn.out"), &mut b.attn_out_t));
            enc.push((p("ffn.fc1"), &mut b.ffn_fc1_t));
            enc.push((p("ffn.fc2"), &mut b.ffn_fc2_t));
        }
        let mut dec = Vec::new();
        for (i, b) in self.dec_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("dec.blocks.{i}.{s}.weight");
            dec.push((p("self_attn.q"), &mut b.self_q));
            dec.push((p("self_attn.k"), &mut b.self_k));
            dec.push((p("self_attn.v"), &mut b.self_v));
            dec.push((p("self_attn.out"), &mut b.self_out));
            dec.push((p("cross_attn.q"), &mut b.cross_q));
            dec.push((p("cross_attn.k"), &mut b.cross_k_t));
            dec.push((p("cross_attn.v"), &mut b.cross_v_t));
            dec.push((p("cross_attn.out"), &mut b.cross_out));
            dec.push((p("ffn.fc1"), &mut b.ffn_fc1));
            dec.push((p("ffn.fc2"), &mut b.ffn_fc2));
        }
        (enc, dec)
    }
}

/// Decoder logits `[n, vocab]` for every position of `ids` (teacher
/// forcing from position 0: causal self-attention over the whole sequence).
/// Same ops as the greedy step loop.
fn decode_all<D: Backend>(
    hp: &MoonshineHParams,
    w: &MoonshineWeights<D, D>,
    ids: &[i32],
    enc_out: Tensor<D, 2>,
    device: &D::Device,
) -> Tensor<D, 2> {
    let n = ids.len();
    let [t_enc, _] = enc_out.dims();
    let d_model = hp.dec_d_model;
    let n_heads = hp.dec_n_heads;
    let head_dim = hp.dec_head_dim();
    let rot_dim = hp.dec_head_dim_rot();
    let ffn_dim = hp.dec_ffn_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut mask = vec![0.0f32; n * n];
    for i in 0..n {
        for j in i + 1..n {
            mask[i * n + j] = f32::NEG_INFINITY;
        }
    }
    let mask = Tensor::<D, 3>::from_data(TensorData::new(mask, [1, n, n]), device);
    let heads = |x: Tensor<D, 2>, t: usize| x.reshape([t, n_heads, head_dim]).swap_dims(0, 1);
    let idx = Tensor::<D, 1, Int>::from_data(TensorData::new(ids.to_vec(), [n]), device);
    let mut h = w.token_embd_w.clone().select(0, idx);
    for blk in &w.dec_blocks {
        let y = layer_norm_no_bias(h.clone(), &blk.norm_self_w, 1e-5);
        let q = apply_partial_rope(heads(blk.self_q.forward(y.clone()), n), 0, rot_dim, hp.rope_theta, device);
        let k = apply_partial_rope(heads(blk.self_k.forward(y.clone()), n), 0, rot_dim, hp.rope_theta, device);
        let v = heads(blk.self_v.forward(y), n);
        let attn = softmax(q.mm_scaled(k.swap_dims(1, 2), scale) + mask.clone(), 2);
        h = h + blk.self_out.forward(attn.mm(v).swap_dims(0, 1).reshape([n, d_model]));

        let y = layer_norm_no_bias(h.clone(), &blk.norm_cross_w, 1e-5);
        let q = heads(blk.cross_q.forward(y), n);
        let ck = heads(enc_out.clone().lin(&blk.cross_k_t), t_enc);
        let cv = heads(enc_out.clone().lin(&blk.cross_v_t), t_enc);
        let attn = softmax(q.mm_scaled(ck.swap_dims(1, 2), scale), 2);
        h = h + blk.cross_out.forward(attn.mm(cv).swap_dims(0, 1).reshape([n, d_model]));

        let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
        let fc1 = blk.ffn_fc1.forward(y);
        let x_proj = fc1.clone().slice([0..n, 0..ffn_dim]);
        let gate = fc1.slice([0..n, ffn_dim..2 * ffn_dim]);
        h = h + blk.ffn_fc2.forward(silu(gate) * x_proj);
    }
    let h = layer_norm_no_bias(h, &w.dec_final_norm_w, 1e-5);
    w.lm_head_t.forward(h)
}

/// LoRA training: encoder and decoder in the CPU autodiff graph, weights in
/// their GGUF storage.
pub(crate) struct MoonshineTrainer {
    hp: MoonshineHParams,
    weights: MoonshineWeights<crate::qlora::Ad, crate::qlora::Ad>,
    tok: Tokenizer,
}

impl MoonshineTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        let hp = MoonshineHParams::from_gguf(gguf)?;
        let dev = Default::default();
        let weights = MoonshineWeights::load(gguf, &hp, &dev, &dev)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        Ok(MoonshineTrainer { hp, weights, tok })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for MoonshineTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        let (mut enc, dec) = self.weights.linears_mut();
        enc.extend(dec);
        enc
    }

    /// Cross-entropy of `text` + EOS after the start token (English only:
    /// the model takes no language).
    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let mut seq = vec![self.hp.decoder_start_token_id];
        // SentencePiece BPE: the dummy-prefix ▁ is the leading space the
        // transcript decodes with (dropped on output).
        let text_ids = self.tok.encode_sentencepiece_bpe(text.trim(), 0, -1, true);
        if text_ids.is_empty() {
            return Err(SessionError::Other("moonshine: empty training transcript".into()));
        }
        seq.extend(text_ids);
        seq.push(self.hp.eos_token_id);
        if seq.len() > self.hp.dec_max_position_embeddings {
            return Err(SessionError::Other(format!("moonshine: transcript of {} tokens exceeds {}", seq.len(), self.hp.dec_max_position_embeddings)));
        }
        let dev = Default::default();
        let enc = encode_audio(&self.hp, &self.weights, audio, &dev)?;
        let n_in = seq.len() - 1;
        let logits = decode_all(&self.hp, &self.weights, &seq[..n_in], enc, &dev);
        Ok(crate::lora_train::target_xent(logits, 0, &seq[1..], &dev))
    }
}

impl<B: Backend> Session for Moonshine<B> {
    fn arch(&self) -> &'static str {
        "moonshine"
    }

    fn supports(&self, _feature: Feature) -> bool {
        false
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        let t0 = std::time::Instant::now();
        let enc_out = self.encode(audio)?;
        let (ids, aborted) = self.decode_greedy(enc_out, params.max_tokens, params.temperature, params.abort.as_ref())?;
        let decode_secs = t0.elapsed().as_secs_f64();
        let mut tr = if ids.is_empty() {
            Transcript::new(String::new())
        } else {
            let mut full = self.tok.decode(&ids);
            if full.starts_with(' ') {
                full.remove(0);
            }
            let seg = Segment {
                start: 0.0,
                end: 0.0,
                text: full.clone(),
                words: Vec::new(),
                speaker: None,
            };
            let mut tr = Transcript::new(full);
            tr.segments.push(seg);
            tr
        };
        tr.decode_secs = decode_secs;
        if decode_secs > 0.0 {
            tr.tokens_per_second = ids.len() as f64 / decode_secs;
        }
        transcribe_core::session::partial(Ok(tr), aborted)
    }

    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        if audios.len() <= 1 {
            return audios.iter().map(|a| self.run(a, params)).collect();
        }
        let t0 = std::time::Instant::now();
        let mut slots: Vec<Option<Result<Transcript, SessionError>>> = (0..audios.len()).map(|_| None).collect();
        let mut ok_indices = Vec::with_capacity(audios.len());
        let mut enc_outs = Vec::with_capacity(audios.len());
        for (i, audio) in audios.iter().enumerate() {
            if params.aborted() {
                slots[i] = Some(Err(SessionError::aborted_empty()));
                continue;
            }
            match self.encode(audio) {
                Ok(enc) => {
                    ok_indices.push(i);
                    enc_outs.push(enc);
                }
                Err(e) => slots[i] = Some(Err(e)),
            }
        }
        let decoded = self.decode_greedy_batch(enc_outs, params.max_tokens, params.temperature, params.abort.as_ref());
        let decode_secs = t0.elapsed().as_secs_f64();
        for (i, (ids, aborted)) in ok_indices.into_iter().zip(decoded) {
            let mut tr = if ids.is_empty() {
                Transcript::new(String::new())
            } else {
                let mut full = self.tok.decode(&ids);
                if full.starts_with(' ') {
                    full.remove(0);
                }
                let seg = Segment {
                    start: 0.0,
                    end: 0.0,
                    text: full.clone(),
                    words: Vec::new(),
                    speaker: None,
                };
                let mut tr = Transcript::new(full);
                tr.segments.push(seg);
                tr
            };
            tr.decode_secs = decode_secs;
            if decode_secs > 0.0 {
                tr.tokens_per_second = ids.len() as f64 / decode_secs;
            }
            slots[i] = Some(transcribe_core::session::partial(Ok(tr), aborted));
        }
        slots.into_iter().map(|s| s.unwrap()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    fn tiny_hp() -> MoonshineHParams {
        MoonshineHParams {
            enc_n_layers: 6,
            enc_d_model: 288,
            enc_n_heads: 8,
            enc_n_kv_heads: 8,
            enc_ffn_dim: 1152,
            enc_activation: "gelu".into(),
            dec_n_layers: 6,
            dec_d_model: 288,
            dec_n_heads: 8,
            dec_n_kv_heads: 8,
            dec_ffn_dim: 1152,
            dec_max_position_embeddings: 194,
            dec_vocab_size: 32768,
            dec_activation: "silu".into(),
            dec_tie_word_embeddings: true,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 2,
            decoder_start_token_id: 1,
            partial_rotary_factor: 0.9,
            rope_theta: 10000.0,
            attention_bias: false,
            pad_head_dim_multiple: 8,
            conv_channels: vec![288, 576, 288],
            conv_kernel_sizes: vec![127, 7, 3],
            conv_strides: vec![64, 3, 2],
            conv_groupnorm_num_groups: 1,
            conv_groupnorm_eps: 1e-5,
            fe_type: "raw".into(),
            fe_sample_rate: 16000,
        }
    }

    #[test]
    fn test_encoder_t_enc_formula() {
        let hp = tiny_hp();
        assert_eq!(hp.enc_head_dim(), 36);
        assert_eq!(hp.enc_head_dim_rot(), 32);
        assert_eq!(encoder_t_enc(&hp, 0), 0);
        assert_eq!(encoder_t_enc(&hp, 100), 0);
        assert_eq!(encoder_t_enc(&hp, 16000), 40);
    }

    #[test]
    fn test_partial_rope_leaves_tail_unchanged() {
        let device = <Cpu as Backend>::Device::default();
        let x = Tensor::<Cpu, 3>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 2.0, 3.0, 4.0, 5.0], [1, 1, 6]),
            &device,
        );
        let y = apply_partial_rope(x, 1, 4, 10000.0, &device);
        let vals: Vec<f32> = y.to_data().to_vec().unwrap();
        assert!((vals[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((vals[1] - 1.0f32.sin()).abs() < 1e-5);
        assert!((vals[4] - 4.0).abs() < 1e-6);
        assert!((vals[5] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_repetition_guard_stops_and_trims() {
        let mut ids: Vec<i32> = vec![10, 20];
        for _ in 0..8 {
            ids.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        assert!(stop_on_repetition(&mut ids));
        assert_eq!(ids, vec![10, 20, 1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
