//! Moonshine-Streaming ASR family (sliding-window encoder + adapter + AR decoder).
//!
//! Port of `transcribe.cpp/src/arch/moonshine_streaming/`:
//! - Encoder embedder: frame reshape `[T_frames, frame_len]` -> CMVN (eps=1e-6)
//!   -> `asinh(exp(log_k) * x)` -> linear (no bias) + SiLU -> 2x causal Conv1d
//!   (left-pad k-1=4, k=5, s=2; conv1 + bias + SiLU, conv2 + bias only).
//! - Encoder blocks: `enc_n_layers` pre-LN blocks with per-layer `(L, R)`
//!   sliding-window attention (no RoPE) + GELU MLP, final bias-less LN.
//! - Adapter: learned positional embedding `pos_emb[pos]` + optional linear proj.
//! - Decoder: untied `token_embd` and `lm_head`, `dec_n_layers` pre-LN blocks
//!   (causal partial-RoPE self-attn with KV cache, unrotated cross-attn,
//!   SwiGLU MLP), final bias-less LN, greedy decoding with repetition guard.
//! - Implements both `Session` (one-shot) and `StreamSession` (`feed`/`flush`).

use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::Mm;
use crate::fast_ops::{gelu, silu, softmax};
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Int, Tensor, TensorData};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, StreamSession, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

use crate::moonshine::{
    apply_partial_rope, stop_on_repetition, trim_repetition_at_budget_stop,
};

const FRONTEND_PAD_ENC_FRAMES: usize = 4;

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MoonshineStreamingHParams {
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_n_kv_heads: usize,
    pub enc_head_dim: usize,
    pub enc_ffn_dim: usize,
    pub enc_activation: String,
    pub enc_frame_ms: f32,
    pub enc_frame_len: usize,
    pub enc_sliding_windows: Vec<usize>,

    pub dec_n_layers: usize,
    pub dec_d_model: usize,
    pub dec_n_heads: usize,
    pub dec_n_kv_heads: usize,
    pub dec_head_dim: usize,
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
    pub cmvn_eps: f32,

    pub encoder_hidden_size: usize,
    pub adapter_has_proj: bool,

    pub fe_type: String,
    pub fe_sample_rate: usize,
}

impl MoonshineStreamingHParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("moonshine_streaming: missing KV {k}")))
        };
        let req_i32 = |k: &str| -> Result<i32, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as i32)
                .or_else(|| gguf.get_i32(k))
                .ok_or_else(|| SessionError::Other(format!("moonshine_streaming: missing KV {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Other(format!("moonshine_streaming: missing KV {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("moonshine_streaming: missing KV {k}")))
        };
        let req_u32_arr = |k: &str| -> Result<Vec<usize>, SessionError> {
            gguf.get_uint_array(k)
                .map(|v| v.into_iter().map(|x| x as usize).collect())
                .ok_or_else(|| {
                    SessionError::Other(format!("moonshine_streaming: missing array KV {k}"))
                })
        };

        let enc_n_layers = req_u32("stt.moonshine_streaming.encoder.n_layers")?;
        let enc_d_model = req_u32("stt.moonshine_streaming.encoder.d_model")?;
        let enc_n_heads = req_u32("stt.moonshine_streaming.encoder.n_heads")?;
        let enc_n_kv_heads = gguf
            .get_u32("stt.moonshine_streaming.encoder.n_kv_heads")
            .map(|v| v as usize)
            .unwrap_or(enc_n_heads);
        let enc_head_dim = req_u32("stt.moonshine_streaming.encoder.head_dim")?;
        let enc_ffn_dim = req_u32("stt.moonshine_streaming.encoder.ffn_dim")?;
        let enc_activation = req_str("stt.moonshine_streaming.encoder.activation")?;
        let enc_frame_ms = req_f32("stt.moonshine_streaming.encoder.frame_ms")?;
        let enc_frame_len = req_u32("stt.moonshine_streaming.encoder.frame_len")?;
        let enc_sliding_windows = req_u32_arr("stt.moonshine_streaming.encoder.sliding_windows")?;

        let dec_n_layers = req_u32("stt.moonshine_streaming.decoder.n_layers")?;
        let dec_d_model = req_u32("stt.moonshine_streaming.decoder.d_model")?;
        let dec_n_heads = req_u32("stt.moonshine_streaming.decoder.n_heads")?;
        let dec_n_kv_heads = gguf
            .get_u32("stt.moonshine_streaming.decoder.n_kv_heads")
            .map(|v| v as usize)
            .unwrap_or(dec_n_heads);
        let dec_head_dim = req_u32("stt.moonshine_streaming.decoder.head_dim")?;
        let dec_ffn_dim = req_u32("stt.moonshine_streaming.decoder.ffn_dim")?;
        let dec_activation = req_str("stt.moonshine_streaming.decoder.activation")?;
        let dec_vocab_size = req_u32("stt.moonshine_streaming.decoder.vocab_size")?;
        let dec_max_position_embeddings =
            req_u32("stt.moonshine_streaming.decoder.max_position_embeddings")?;
        let dec_tie_word_embeddings = gguf
            .get_bool("stt.moonshine_streaming.decoder.tie_word_embeddings")
            .unwrap_or(false);

        let bos_token_id = req_i32("stt.moonshine_streaming.bos_token_id")?;
        let eos_token_id = req_i32("stt.moonshine_streaming.eos_token_id")?;
        let pad_token_id = req_i32("stt.moonshine_streaming.pad_token_id")?;
        let decoder_start_token_id = req_i32("stt.moonshine_streaming.decoder_start_token_id")?;

        let partial_rotary_factor = gguf
            .get_f32("stt.moonshine_streaming.partial_rotary_factor")
            .unwrap_or(0.8);
        let rope_theta = gguf
            .get_f32("stt.moonshine_streaming.rope_theta")
            .unwrap_or(10000.0);
        let attention_bias = gguf
            .get_bool("stt.moonshine_streaming.attention_bias")
            .unwrap_or(false);
        let pad_head_dim_multiple = gguf
            .get_u32("stt.moonshine_streaming.pad_head_dim_to_multiple_of")
            .unwrap_or(0) as usize;
        let cmvn_eps = gguf
            .get_f32("stt.moonshine_streaming.cmvn_eps")
            .unwrap_or(1e-6);

        let encoder_hidden_size = gguf
            .get_u32("stt.moonshine_streaming.encoder_hidden_size")
            .map(|v| v as usize)
            .unwrap_or(enc_d_model);
        let adapter_has_proj = gguf
            .get_bool("stt.moonshine_streaming.adapter_has_proj")
            .unwrap_or(false);

        let fe_type = req_str("stt.frontend.type")?;
        let fe_sample_rate = req_u32("stt.frontend.sample_rate")?;

        // Cross-field invariants
        if enc_n_layers == 0
            || enc_d_model == 0
            || enc_n_heads == 0
            || enc_head_dim == 0
            || enc_ffn_dim == 0
        {
            return Err(SessionError::Other(
                "moonshine_streaming: encoder hparams must be positive".into(),
            ));
        }
        if enc_d_model < enc_n_heads * enc_head_dim {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: enc d_model ({enc_d_model}) < n_heads*head_dim ({})",
                enc_n_heads * enc_head_dim
            )));
        }
        if dec_n_layers == 0
            || dec_d_model == 0
            || dec_n_heads == 0
            || dec_head_dim == 0
            || dec_ffn_dim == 0
            || dec_max_position_embeddings == 0
            || dec_vocab_size == 0
        {
            return Err(SessionError::Other(
                "moonshine_streaming: decoder hparams must be positive".into(),
            ));
        }
        if dec_d_model != dec_n_heads * dec_head_dim {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: dec d_model ({dec_d_model}) != n_heads*head_dim ({})",
                dec_n_heads * dec_head_dim
            )));
        }
        if enc_activation != "gelu" {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: unsupported encoder activation '{enc_activation}'"
            )));
        }
        if dec_activation != "silu" {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: unsupported decoder activation '{dec_activation}'"
            )));
        }
        if dec_tie_word_embeddings {
            return Err(SessionError::Other(
                "moonshine_streaming: tie_word_embeddings=true is not supported".into(),
            ));
        }
        if attention_bias {
            return Err(SessionError::Other(
                "moonshine_streaming: attention_bias=true is not supported".into(),
            ));
        }
        if partial_rotary_factor <= 0.0 || partial_rotary_factor > 1.0 {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: invalid partial_rotary_factor={partial_rotary_factor}"
            )));
        }
        if fe_type != "raw" || fe_sample_rate != 16000 {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: unsupported frontend {fe_type}@{fe_sample_rate}"
            )));
        }
        if enc_frame_len == 0 {
            return Err(SessionError::Other(
                "moonshine_streaming: invalid encoder frame_len=0".into(),
            ));
        }
        if enc_sliding_windows.len() != enc_n_layers * 2 {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: sliding_windows len {} != 2 * n_layers ({})",
                enc_sliding_windows.len(),
                enc_n_layers * 2
            )));
        }
        if encoder_hidden_size != enc_d_model {
            return Err(SessionError::Other(
                "moonshine_streaming: encoder_hidden_size disagrees with encoder.d_model".into(),
            ));
        }
        if bos_token_id < 0 || eos_token_id < 0 || pad_token_id < 0 || decoder_start_token_id < 0 {
            return Err(SessionError::Other(
                "moonshine_streaming: special token IDs must be non-negative".into(),
            ));
        }

        Ok(Self {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_n_kv_heads,
            enc_head_dim,
            enc_ffn_dim,
            enc_activation,
            enc_frame_ms,
            enc_frame_len,
            enc_sliding_windows,
            dec_n_layers,
            dec_d_model,
            dec_n_heads,
            dec_n_kv_heads,
            dec_head_dim,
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
            cmvn_eps,
            encoder_hidden_size,
            adapter_has_proj,
            fe_type,
            fe_sample_rate,
        })
    }

    pub fn enc_attn_dim(&self) -> usize {
        self.enc_n_heads * self.enc_head_dim
    }

    pub fn dec_head_dim_rot(&self) -> usize {
        let r = (self.dec_head_dim as f32 * self.partial_rotary_factor) as usize;
        r & !1usize
    }

    pub fn cumulative_left_context(&self) -> usize {
        let mut total = 0usize;
        for i in 0..self.enc_n_layers {
            let l = self.enc_sliding_windows[2 * i];
            if l > 1 {
                total += l - 1;
            }
        }
        total
    }

    pub fn cumulative_right_context(&self) -> usize {
        let mut total = 0usize;
        for i in 0..self.enc_n_layers {
            let r = self.enc_sliding_windows[2 * i + 1];
            if r > 0 {
                total += r - 1;
            }
        }
        total
    }
}

pub fn encoder_t_enc(hp: &MoonshineStreamingHParams, n_samples: usize) -> usize {
    if n_samples == 0 || hp.enc_frame_len == 0 {
        return 0;
    }
    let t_frames = n_samples / hp.enc_frame_len;
    if t_frames == 0 {
        return 0;
    }
    let t1 = (t_frames + 1) / 2;
    (t1 + 1) / 2
}

pub fn build_sliding_window_mask(t_enc: usize, left_window: usize, right_window: usize) -> Vec<f32> {
    let mut mask = vec![f32::NEG_INFINITY; t_enc * t_enc];
    for q in 0..t_enc {
        for k in 0..t_enc {
            let left_ok = q >= k && (q - k) < left_window;
            let right_ok = k > q && (k - q) < right_window;
            if left_ok || right_ok {
                mask[q * t_enc + k] = 0.0;
            }
        }
    }
    mask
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
            "moonshine_streaming: tensor {name} len {} != expected {expected}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [expected]), device))
}

fn load_linear_t<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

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
            "moonshine_streaming: tensor {name} len {} != expected {out_ch}x{in_ch}x{k}",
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

struct EmbedderWeights<B: Backend> {
    exp_log_k: f32,
    linear_t: FastLinear<B>,
    conv1_w: Tensor<B, 3>,
    conv1_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 3>,
    conv2_b: Tensor<B, 1>,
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

struct MoonshineStreamingWeights<B: Backend> {
    embedder: EmbedderWeights<B>,
    enc_blocks: Vec<EncBlock<B>>,
    enc_final_norm_w: Tensor<B, 1>,
    /// `[max_pos, enc_d_model]`
    adapter_pos_emb_w: Tensor<B, 2>,
    /// Optional `[enc_d_model, dec_d_model]`
    adapter_proj_t: Option<FastLinear<B>>,
    /// `[vocab, dec_d_model]`
    token_embd_w: Tensor<B::Host, 2>,
    /// Untied LM head, `dec_d_model -> vocab`
    lm_head: FastLinear<B::Host>,
    /// The decoder runs on the host, see [`Backend::Host`].
    dec_blocks: Vec<DecBlock<B::Host>>,
    dec_final_norm_w: Tensor<B::Host, 1>,
}

impl<B: Backend> MoonshineStreamingWeights<B> {
    fn load(
        gguf: &GgufFile,
        hp: &MoonshineStreamingHParams,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let enc_h = hp.enc_d_model;
        let enc_attn_h = hp.enc_attn_dim();
        let enc_ff = hp.enc_ffn_dim;
        let dec_h = hp.dec_d_model;
        let dec_ff = hp.dec_ffn_dim;
        let vocab = hp.dec_vocab_size;
        let frame_len = hp.enc_frame_len;
        let max_pos = hp.dec_max_position_embeddings;

        let log_k_vec = gguf.load_f32("enc.embedder.comp.log_k")?;
        if log_k_vec.len() != 1 {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: comp.log_k len {} != 1",
                log_k_vec.len()
            )));
        }
        let embedder = EmbedderWeights {
            exp_log_k: log_k_vec[0].exp(),
            linear_t: load_linear_t(gguf, "enc.embedder.linear.weight", frame_len, enc_h, device)?,
            conv1_w: load_conv1d(gguf, "enc.embedder.conv1.weight", 2 * enc_h, enc_h, 5, device)?,
            conv1_b: load_1d(gguf, "enc.embedder.conv1.bias", 2 * enc_h, device)?,
            conv2_w: load_conv1d(gguf, "enc.embedder.conv2.weight", enc_h, 2 * enc_h, 5, device)?,
            conv2_b: load_1d(gguf, "enc.embedder.conv2.bias", enc_h, device)?,
        };

        let enc_final_norm_w = load_1d(gguf, "enc.final_norm.weight", enc_h, device)?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), enc_h, device)?,
                attn_q_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.q.weight"), enc_h, enc_attn_h, device)?,
                attn_k_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.k.weight"), enc_h, enc_attn_h, device)?,
                attn_v_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.v.weight"), enc_h, enc_attn_h, device)?,
                attn_out_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.out.weight"), enc_attn_h, enc_h, device)?,
                norm_ffn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.weight"), enc_h, device)?,
                ffn_fc1_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.fc1.weight"), enc_h, enc_ff, device)?,
                ffn_fc1_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.fc1.bias"), enc_ff, device)?,
                ffn_fc2_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.fc2.weight"), enc_ff, enc_h, device)?,
                ffn_fc2_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.fc2.bias"), enc_h, device)?,
            });
        }

        let pos_data = gguf.load_f32("adapter.pos_emb.weight")?;
        if pos_data.len() != max_pos * enc_h {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: adapter.pos_emb.weight len {} != expected {max_pos}x{enc_h}",
                pos_data.len()
            )));
        }
        let adapter_pos_emb_w =
            Tensor::<B, 2>::from_data(TensorData::new(pos_data, [max_pos, enc_h]), device);
        let adapter_proj_t = if hp.adapter_has_proj {
            Some(load_linear_t(gguf, "adapter.proj.weight", enc_h, dec_h, device)?)
        } else {
            None
        };

        let emb_data = gguf.load_f32("dec.token_embd.weight")?;
        if emb_data.len() != vocab * dec_h {
            return Err(SessionError::Other(format!(
                "moonshine_streaming: dec.token_embd.weight len {} != expected {vocab}x{dec_h}",
                emb_data.len()
            )));
        }
        let dec_device = &<B::Host as Backend>::Device::default();
        let token_embd_w =
            Tensor::<B::Host, 2>::from_data(TensorData::new(emb_data, [vocab, dec_h]), dec_device);
        let lm_head = crate::fast_linear::FastLinear::load(gguf, "dec.lm_head.weight", None, dec_h, vocab, dec_device)?;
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
            embedder,
            enc_blocks,
            enc_final_norm_w,
            adapter_pos_emb_w,
            adapter_proj_t,
            token_embd_w,
            lm_head,
            dec_blocks,
            dec_final_norm_w,
        })
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

fn layer_norm_no_affine<B: Backend>(x: Tensor<B, 2>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, None, None, eps, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    centered / (var + eps).sqrt()
}

fn layer_norm_no_bias<B: Backend>(
    x: Tensor<B, 2>,
    weight: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    layer_norm_no_affine(x, eps) * weight.clone().unsqueeze_dim(0)
}

fn asinh_tensor<B: Backend>(z: Tensor<B, 2>) -> Tensor<B, 2> {
    let s = (z.clone().powf_scalar(2.0) + 1.0).sqrt();
    (z + s).log()
}

fn causal_left_pad<B: Backend>(x: Tensor<B, 3>, pad: usize, device: &B::Device) -> Tensor<B, 3> {
    if pad == 0 {
        return x;
    }
    let [b, c, _t] = x.dims();
    let zeros = Tensor::<B, 3>::zeros([b, c, pad], device);
    Tensor::cat(vec![zeros, x], 2)
}

// ---------------------------------------------------------------------------
// Streaming state
// ---------------------------------------------------------------------------

struct StreamState<B: Backend> {
    pcm_buffer: Vec<f32>,
    pcm_start_sample: usize,
    t_emitted: usize,
    last_decoded_t: usize,
    cross_k_accum: Vec<Option<Tensor<B::Host, 3>>>,
    cross_v_accum: Vec<Option<Tensor<B::Host, 3>>>,
    last_text: String,
}

impl<B: Backend> StreamState<B> {
    fn new(dec_n_layers: usize) -> Self {
        Self {
            pcm_buffer: Vec::new(),
            pcm_start_sample: 0,
            t_emitted: 0,
            last_decoded_t: 0,
            cross_k_accum: vec![None; dec_n_layers],
            cross_v_accum: vec![None; dec_n_layers],
            last_text: String::new(),
        }
    }

    fn reset(&mut self, dec_n_layers: usize) {
        *self = Self::new(dec_n_layers);
    }
}

// ---------------------------------------------------------------------------
// MoonshineStreaming session
// ---------------------------------------------------------------------------

pub struct MoonshineStreaming<B: Backend> {
    hp: MoonshineStreamingHParams,
    weights: MoonshineStreamingWeights<B>,
    tok: Tokenizer,
    device: B::Device,
    stream: StreamState<B>,
    stream_min_decode_interval_frames: usize,
}

impl<B: Backend> MoonshineStreaming<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = MoonshineStreamingHParams::from_gguf(gguf)?;
        let weights = MoonshineStreamingWeights::load(gguf, &hp, device)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        let stream = StreamState::new(hp.dec_n_layers);
        Ok(Self {
            hp,
            weights,
            tok,
            device: device.clone(),
            stream,
            stream_min_decode_interval_frames: 0,
        })
    }

    fn right_pad_pcm(&self, audio: &[f32]) -> Vec<f32> {
        let frame_len = self.hp.enc_frame_len;
        let rem = audio.len() % frame_len;
        if rem == 0 {
            audio.to_vec()
        } else {
            let mut out = Vec::with_capacity(audio.len() + (frame_len - rem));
            out.extend_from_slice(audio);
            out.resize(audio.len() + (frame_len - rem), 0.0);
            out
        }
    }

    /// Run the encoder on right-padded PCM (`audio.len() % enc_frame_len == 0`).
    /// Returns `[T_enc, enc_d_model]`.
    fn encode_padded(&self, audio: &[f32]) -> Result<Tensor<B, 2>, SessionError> {
        transcribe_core::timing::encode(|| {
            let n_samples = audio.len();
            let t_enc = encoder_t_enc(&self.hp, n_samples);
            if t_enc == 0 {
                return Err(SessionError::Other(format!(
                    "moonshine_streaming encoder: input too short (n_samples={n_samples} -> T_enc=0)"
                )));
            }
            let frame_len = self.hp.enc_frame_len;
            let t_frames = n_samples / frame_len;
            let enc_h = self.hp.enc_d_model;

            // [T_frames, frame_len] -> CMVN -> asinh(exp(log_k) * x) -> linear + SiLU
            let x = Tensor::<B, 2>::from_data(
                TensorData::new(audio.to_vec(), [t_frames, frame_len]),
                &self.device,
            );
            let x = layer_norm_no_affine(x, self.hp.cmvn_eps);
            let x = asinh_tensor(x * self.weights.embedder.exp_log_k);
            let x = silu(x.lin(&self.weights.embedder.linear_t)); // [T_frames, enc_h]

            // Causal Conv1d #1 (k=5, s=2, left-pad 4) + bias + SiLU
            let x = x.transpose().reshape([1, enc_h, t_frames]);
            let x = causal_left_pad(x, 4, &self.device);
            let x = conv1d(
                x,
                self.weights.embedder.conv1_w.clone(),
                Some(self.weights.embedder.conv1_b.clone()),
                ConvOptions::new([2], [0], [1], 1),
            );
            let x = silu(x);

            // Causal Conv1d #2 (k=5, s=2, left-pad 4) + bias (NO SiLU)
            let x = causal_left_pad(x, 4, &self.device);
            let x = conv1d(
                x,
                self.weights.embedder.conv2_w.clone(),
                Some(self.weights.embedder.conv2_b.clone()),
                ConvOptions::new([2], [0], [1], 1),
            );

            let [_, _, t] = x.dims();
            let mut h = x.reshape([enc_h, t]).transpose(); // [t, enc_h]

            let n_heads = self.hp.enc_n_heads;
            let head_dim = self.hp.enc_head_dim;
            let attn_dim = self.hp.enc_attn_dim();
            let scale = 1.0 / (head_dim as f32).sqrt();

            for (i, blk) in self.weights.enc_blocks.iter().enumerate() {
                let left_w = self.hp.enc_sliding_windows[2 * i];
                let right_w = self.hp.enc_sliding_windows[2 * i + 1];
                let mask_vec = build_sliding_window_mask(t, left_w, right_w);
                let mask = Tensor::<B, 3>::from_data(TensorData::new(mask_vec, [1, t, t]), &self.device);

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

                let scores = q.mm_scaled(k.swap_dims(1, 2), scale) + mask;
                let attn = softmax(scores, 2);
                let ctx = attn
                    .mm(v)
                    .swap_dims(0, 1)
                    .reshape([t, attn_dim])
                    .lin(&blk.attn_out_t);
                h = h + ctx;

                let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
                let ff = gelu(y.lin(&blk.ffn_fc1_t) + blk.ffn_fc1_b.clone().unsqueeze_dim(0))
                    .lin(&blk.ffn_fc2_t)
                    + blk.ffn_fc2_b.clone().unsqueeze_dim(0);
                h = h + ff;
            }

            Ok(layer_norm_no_bias(h, &self.weights.enc_final_norm_w, 1e-5))
        })
    }

    /// Apply adapter (`pos_emb[start_pos..start_pos+T]` + optional `proj`) to `[T, enc_d_model]`.
    fn apply_adapter(&self, enc_slice: Tensor<B, 2>, start_pos: usize) -> Tensor<B, 2> {
        let [t, _] = enc_slice.dims();
        let max_pos = self.hp.dec_max_position_embeddings;
        let pos_ids: Vec<i32> = (0..t)
            .map(|i| (start_pos + i).min(max_pos - 1) as i32)
            .collect();
        let idx = Tensor::<B, 1, Int>::from_data(TensorData::new(pos_ids, [t]), &self.device);
        let pos_emb = self.weights.adapter_pos_emb_w.clone().select(0, idx);
        let x = enc_slice + pos_emb;
        match &self.weights.adapter_proj_t {
            Some(proj) => proj.forward(x),
            None => x,
        }
    }

    fn project_cross_kv(&self, adapted: &Tensor<B, 2>) -> (Vec<Tensor<B::Host, 3>>, Vec<Tensor<B::Host, 3>>) {
        let adapted = adapted.clone().to_host();
        let [t_enc, _] = adapted.dims();
        let n_heads = self.hp.dec_n_heads;
        let head_dim = self.hp.dec_head_dim;
        let mut ks = Vec::with_capacity(self.hp.dec_n_layers);
        let mut vs = Vec::with_capacity(self.hp.dec_n_layers);
        for blk in &self.weights.dec_blocks {
            let ck = adapted
                .clone()
                .lin(&blk.cross_k_t)
                .reshape([t_enc, n_heads, head_dim])
                .swap_dims(0, 1);
            let cv = adapted
                .clone()
                .lin(&blk.cross_v_t)
                .reshape([t_enc, n_heads, head_dim])
                .swap_dims(0, 1);
            ks.push(ck);
            vs.push(cv);
        }
        (ks, vs)
    }

    fn decode_from_cross_kv(
        &self,
        cross_k_cache: &[Tensor<B::Host, 3>],
        cross_v_cache: &[Tensor<B::Host, 3>],
        max_tokens_override: Option<usize>,
        temperature: f32,
        abort: Option<&transcribe_core::session::AbortHook>,
    ) -> Result<(Vec<i32>, bool), SessionError> {
        let device = <B::Host as Backend>::Device::default();
        let n_layers = self.hp.dec_n_layers;
        let d_model = self.hp.dec_d_model;
        let n_heads = self.hp.dec_n_heads;
        let head_dim = self.hp.dec_head_dim;
        let rot_dim = self.hp.dec_head_dim_rot();
        let ffn_dim = self.hp.dec_ffn_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Compact the cross K^T / V operands once instead of on every token.
        let cross_k_t: Vec<Tensor<B::Host, 3>> = cross_k_cache
            .iter()
            .map(|k| crate::contiguous(k.clone().swap_dims(1, 2)))
            .collect();
        let cross_v: Vec<Tensor<B::Host, 3>> =
            cross_v_cache.iter().map(|v| crate::contiguous(v.clone())).collect();

        let mut self_k_cache: Vec<Option<Tensor<B::Host, 3>>> = vec![None; n_layers];
        let mut self_v_cache: Vec<Option<Tensor<B::Host, 3>>> = vec![None; n_layers];

        let max_pos = match max_tokens_override {
            Some(m) if m > 0 => m.min(self.hp.dec_max_position_embeddings),
            _ => self.hp.dec_max_position_embeddings,
        };
        let eos = self.hp.eos_token_id;
        let mut cur_token = self.hp.decoder_start_token_id;
        let mut generated_ids: Vec<i32> = Vec::new();
        let mut repeating = false;
        let mut aborted = false;
        let mut rng = crate::SampleRng::new(0x4d53_5452_4501);

        for pos in 0..max_pos {
            if abort.is_some_and(|a| a.fired()) {
                aborted = true;
                break;
            }
            let idx =
                Tensor::<B::Host, 1, Int>::from_data(TensorData::new(vec![cur_token], [1]), &device);
            let mut h = self.weights.token_embd_w.clone().select(0, idx);

            for (il, blk) in self.weights.dec_blocks.iter().enumerate() {
                // 1. Pre-LN causal self-attention with partial RoPE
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

                let q = apply_partial_rope(q, pos, rot_dim, self.hp.rope_theta, &device);
                let k_new =
                    apply_partial_rope(k_new, pos, rot_dim, self.hp.rope_theta, &device);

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
                    attn.mm(v_all.clone()).swap_dims(0, 1).reshape([1, d_model]),
                );
                self_k_cache[il] = Some(k_all);
                self_v_cache[il] = Some(v_all);
                h = h + ctx;

                // 2. Pre-LN cross-attention (no RoPE)
                let y = layer_norm_no_bias(h.clone(), &blk.norm_cross_w, 1e-5);
                let q = blk.cross_q.forward(y)
                    .reshape([1, n_heads, head_dim])
                    .swap_dims(0, 1);
                let scores = q.mm_scaled(cross_k_t[il].clone(), scale);
                let attn = softmax(scores, 2);
                let ctx = blk.cross_out.forward(
                    attn.mm(cross_v[il].clone()).swap_dims(0, 1).reshape([1, d_model]),
                );
                h = h + ctx;

                // 3. Pre-LN SwiGLU MLP
                let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
                let fc1 = blk.ffn_fc1.forward(y);
                let x_proj = fc1.clone().slice([0..1, 0..ffn_dim]);
                let gate = fc1.slice([0..1, ffn_dim..2 * ffn_dim]);
                let ff = blk.ffn_fc2.forward(silu(gate) * x_proj);
                h = h + ff;
            }

            let h = layer_norm_no_bias(h, &self.weights.dec_final_norm_w, 1e-5);
            let logits = self.weights.lm_head.forward(h);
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

    fn decode_tokens_to_text(&self, ids: &[i32]) -> String {
        if ids.is_empty() {
            return String::new();
        }
        let mut full = self.tok.decode(ids);
        if full.starts_with(' ') {
            full.remove(0);
        }
        full
    }

    fn flush_stable_frames(
        &mut self,
        win_start: usize,
        win_end: usize,
        emit_start: usize,
        emit_end: usize,
    ) -> Result<(), SessionError> {
        let spf = 4 * self.hp.enc_frame_len;
        let s0 = (win_start * spf).saturating_sub(self.stream.pcm_start_sample);
        let s1 = (win_end * spf)
            .saturating_sub(self.stream.pcm_start_sample)
            .min(self.stream.pcm_buffer.len());
        if s1 <= s0 {
            return Ok(());
        }
        let window_pcm = self.right_pad_pcm(&self.stream.pcm_buffer[s0..s1]);
        let enc_out = self.encode_padded(&window_pcm)?;
        let [t_win, enc_h] = enc_out.dims();
        let local_start = emit_start - win_start;
        let local_end = (emit_end - win_start).min(t_win);
        if local_end <= local_start {
            return Ok(());
        }
        let enc_slice = enc_out.slice([local_start..local_end, 0..enc_h]);
        let adapted = self.apply_adapter(enc_slice, emit_start);
        let (ks, vs) = self.project_cross_kv(&adapted);
        for il in 0..self.hp.dec_n_layers {
            let k_next = match self.stream.cross_k_accum[il].take() {
                Some(prev) => Tensor::cat(vec![prev, ks[il].clone()], 1),
                None => ks[il].clone(),
            };
            let v_next = match self.stream.cross_v_accum[il].take() {
                Some(prev) => Tensor::cat(vec![prev, vs[il].clone()], 1),
                None => vs[il].clone(),
            };
            self.stream.cross_k_accum[il] = Some(k_next);
            self.stream.cross_v_accum[il] = Some(v_next);
        }
        self.stream.t_emitted = emit_start + (local_end - local_start);
        Ok(())
    }

    fn trim_pcm_buffer(&mut self) {
        let spf = 4 * self.hp.enc_frame_len;
        let l_total = self.hp.cumulative_left_context() + FRONTEND_PAD_ENC_FRAMES;
        let keep_from_frame = self.stream.t_emitted.saturating_sub(l_total);
        let keep_from_sample = keep_from_frame * spf;
        if keep_from_sample > self.stream.pcm_start_sample {
            let drop = (keep_from_sample - self.stream.pcm_start_sample)
                .min(self.stream.pcm_buffer.len());
            self.stream.pcm_buffer.drain(0..drop);
            self.stream.pcm_start_sample += drop;
        }
    }
}

impl<B: Backend> MoonshineStreaming<B> {
    /// Decoder logits `[n, vocab]` for every position of `ids` (teacher
    /// forcing from position 0), over cross K/V from [`Self::project_cross_kv`].
    /// Same ops as the greedy step loop.
    fn decode_all(&self, ids: &[i32], cross_k: &[Tensor<B::Host, 3>], cross_v: &[Tensor<B::Host, 3>]) -> Tensor<B::Host, 2> {
        let n = ids.len();
        let d_model = self.hp.dec_d_model;
        let n_heads = self.hp.dec_n_heads;
        let head_dim = self.hp.dec_head_dim;
        let rot_dim = self.hp.dec_head_dim_rot();
        let ffn_dim = self.hp.dec_ffn_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let dev = &<B::Host as Backend>::Device::default();
        let mut mask = vec![0.0f32; n * n];
        for i in 0..n {
            for j in i + 1..n {
                mask[i * n + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::<B::Host, 3>::from_data(TensorData::new(mask, [1, n, n]), dev);
        let heads = |x: Tensor<B::Host, 2>| x.reshape([n, n_heads, head_dim]).swap_dims(0, 1);
        let idx = Tensor::<B::Host, 1, Int>::from_data(TensorData::new(ids.to_vec(), [n]), dev);
        let mut h = self.weights.token_embd_w.clone().select(0, idx);
        for (il, blk) in self.weights.dec_blocks.iter().enumerate() {
            let y = layer_norm_no_bias(h.clone(), &blk.norm_self_w, 1e-5);
            let q = apply_partial_rope(heads(blk.self_q.forward(y.clone())), 0, rot_dim, self.hp.rope_theta, dev);
            let k = apply_partial_rope(heads(blk.self_k.forward(y.clone())), 0, rot_dim, self.hp.rope_theta, dev);
            let v = heads(blk.self_v.forward(y));
            let attn = softmax(q.mm_scaled(k.swap_dims(1, 2), scale) + mask.clone(), 2);
            h = h + blk.self_out.forward(attn.mm(v).swap_dims(0, 1).reshape([n, d_model]));

            let y = layer_norm_no_bias(h.clone(), &blk.norm_cross_w, 1e-5);
            let q = heads(blk.cross_q.forward(y));
            let attn = softmax(q.mm_scaled(cross_k[il].clone().swap_dims(1, 2), scale), 2);
            h = h + blk.cross_out.forward(attn.mm(cross_v[il].clone()).swap_dims(0, 1).reshape([n, d_model]));

            let y = layer_norm_no_bias(h.clone(), &blk.norm_ffn_w, 1e-5);
            let fc1 = blk.ffn_fc1.forward(y);
            let x_proj = fc1.clone().slice([0..n, 0..ffn_dim]);
            let gate = fc1.slice([0..n, ffn_dim..2 * ffn_dim]);
            h = h + blk.ffn_fc2.forward(silu(gate) * x_proj);
        }
        let h = layer_norm_no_bias(h, &self.weights.dec_final_norm_w, 1e-5);
        self.weights.lm_head.forward(h)
    }
}

impl MoonshineStreamingWeights<crate::qlora::Ad> {
    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        let mut out = vec![("enc.embedder.linear.weight".to_string(), &mut self.embedder.linear_t)];
        for (i, b) in self.enc_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            out.push((p("attn.q"), &mut b.attn_q_t));
            out.push((p("attn.k"), &mut b.attn_k_t));
            out.push((p("attn.v"), &mut b.attn_v_t));
            out.push((p("attn.out"), &mut b.attn_out_t));
            out.push((p("ffn.fc1"), &mut b.ffn_fc1_t));
            out.push((p("ffn.fc2"), &mut b.ffn_fc2_t));
        }
        if let Some(proj) = self.adapter_proj_t.as_mut() {
            out.push(("adapter.proj.weight".to_string(), proj));
        }
        for (i, b) in self.dec_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("dec.blocks.{i}.{s}.weight");
            out.push((p("self_attn.q"), &mut b.self_q));
            out.push((p("self_attn.k"), &mut b.self_k));
            out.push((p("self_attn.v"), &mut b.self_v));
            out.push((p("self_attn.out"), &mut b.self_out));
            out.push((p("cross_attn.q"), &mut b.cross_q));
            out.push((p("cross_attn.k"), &mut b.cross_k_t));
            out.push((p("cross_attn.v"), &mut b.cross_v_t));
            out.push((p("cross_attn.out"), &mut b.cross_out));
            out.push((p("ffn.fc1"), &mut b.ffn_fc1));
            out.push((p("ffn.fc2"), &mut b.ffn_fc2));
        }
        out.push(("dec.lm_head.weight".to_string(), &mut self.lm_head));
        out
    }
}

/// LoRA training on the whole-clip path (`run`): encoder, adapter and
/// decoder in the CPU autodiff graph, weights in their GGUF storage. The
/// adapter applies to streaming too (same weights).
pub(crate) struct MoonshineStreamingTrainer {
    m: MoonshineStreaming<crate::qlora::Ad>,
}

impl MoonshineStreamingTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(MoonshineStreamingTrainer { m: MoonshineStreaming::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for MoonshineStreamingTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.weights.linears_mut()
    }

    /// Cross-entropy of `text` + EOS after the start token (English only).
    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        let mut seq = vec![m.hp.decoder_start_token_id];
        // SentencePiece BPE: the dummy-prefix ▁ is the leading space the
        // transcript decodes with (dropped on output).
        let text_ids = m.tok.encode_sentencepiece_bpe(text.trim(), 0, -1, true);
        if text_ids.is_empty() {
            return Err(SessionError::Other("moonshine_streaming: empty training transcript".into()));
        }
        seq.extend(text_ids);
        seq.push(m.hp.eos_token_id);
        if seq.len() > m.hp.dec_max_position_embeddings {
            return Err(SessionError::Other(format!("moonshine_streaming: transcript of {} tokens exceeds {}", seq.len(), m.hp.dec_max_position_embeddings)));
        }
        let enc_out = m.encode_padded(&m.right_pad_pcm(audio))?;
        let [t_enc, enc_h] = enc_out.dims();
        let t_use = t_enc.min(m.hp.dec_max_position_embeddings);
        let adapted = m.apply_adapter(enc_out.slice([0..t_use, 0..enc_h]), 0);
        let (ck, cv) = m.project_cross_kv(&adapted);
        let n_in = seq.len() - 1;
        let logits = m.decode_all(&seq[..n_in], &ck, &cv);
        Ok(crate::lora_train::target_xent(logits, 0, &seq[1..], &m.device))
    }
}

impl<B: Backend> Session for MoonshineStreaming<B> {
    fn arch(&self) -> &'static str {
        "moonshine_streaming"
    }

    fn native_stream(&mut self) -> Option<&mut dyn StreamSession> {
        Some(self as &mut dyn StreamSession)
    }

    fn configure_stream(&mut self, ext: &transcribe_core::session::StreamExt) -> Result<(), SessionError> {
        match ext {
            transcribe_core::session::StreamExt::MoonshineStreaming(ms) => {
                let frames = match ms.min_decode_interval_ms {
                    None | Some(-1) | Some(0) => 0,
                    Some(v) if v < -1 => {
                        return Err(SessionError::InvalidArg(format!(
                            "moonshine_streaming: invalid min_decode_interval_ms {v}"
                        )));
                    }
                    Some(v) => {
                        let spf = (4 * self.hp.enc_frame_len) as f64;
                        let frame_ms = spf / 16.0;
                        ((v as f64) / frame_ms).ceil().max(1.0) as usize
                    }
                };
                self.stream_min_decode_interval_frames = frames;
                Ok(())
            }
            _ => Err(SessionError::Unsupported(format!(
                "moonshine_streaming: unsupported stream extension {:?}",
                ext
            ))),
        }
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Streaming)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let t0 = std::time::Instant::now();
        let padded = self.right_pad_pcm(audio);
        let enc_out = self.encode_padded(&padded)?;
        let [t_enc, enc_h] = enc_out.dims();
        let t_use = t_enc.min(self.hp.dec_max_position_embeddings);
        let enc_slice = if t_use < t_enc {
            enc_out.slice([0..t_use, 0..enc_h])
        } else {
            enc_out
        };
        let adapted = self.apply_adapter(enc_slice, 0);
        let (cross_k, cross_v) = self.project_cross_kv(&adapted);
        let (ids, aborted) = self.decode_from_cross_kv(&cross_k, &cross_v, params.max_tokens, params.temperature, params.abort.as_ref())?;
        let decode_secs = t0.elapsed().as_secs_f64();
        let full = self.decode_tokens_to_text(&ids);
        let mut tr = if full.is_empty() {
            Transcript::new(String::new())
        } else {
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
}

impl<B: Backend> StreamSession for MoonshineStreaming<B> {
    fn feed(&mut self, audio: &[f32]) -> Result<Option<String>, SessionError> {
        if audio.is_empty() {
            return Ok(None);
        }
        let max_frames = self.hp.dec_max_position_embeddings;
        if self.stream.t_emitted >= max_frames {
            return Ok(None);
        }

        self.stream.pcm_buffer.extend_from_slice(audio);
        let spf = 4 * self.hp.enc_frame_len;
        let total_pcm_abs = self.stream.pcm_start_sample + self.stream.pcm_buffer.len();
        let available_frames = total_pcm_abs / spf;
        let l = self.hp.cumulative_left_context() + FRONTEND_PAD_ENC_FRAMES;
        let r = self.hp.cumulative_right_context();
        let stable_frames = available_frames.saturating_sub(r).min(max_frames);

        if stable_frames > self.stream.t_emitted {
            let emit_start = self.stream.t_emitted;
            let emit_end = stable_frames;
            let win_start = emit_start.saturating_sub(l);
            let win_end = emit_end + r;
            self.flush_stable_frames(win_start, win_end, emit_start, emit_end)?;
            self.trim_pcm_buffer();

            let min_step = self.stream_min_decode_interval_frames.max(1);
            if self.stream.t_emitted >= self.stream.last_decoded_t + min_step {
                let cross_k: Vec<Tensor<B::Host, 3>> = self
                    .stream
                    .cross_k_accum
                    .iter()
                    .map(|opt| opt.clone().unwrap())
                    .collect();
                let cross_v: Vec<Tensor<B::Host, 3>> = self
                    .stream
                    .cross_v_accum
                    .iter()
                    .map(|opt| opt.clone().unwrap())
                    .collect();
                let (ids, _) = self.decode_from_cross_kv(&cross_k, &cross_v, None, 0.0, None)?;
                self.stream.last_decoded_t = self.stream.t_emitted;
                let text = self.decode_tokens_to_text(&ids);
                if text != self.stream.last_text {
                    self.stream.last_text = text.clone();
                    return Ok(Some(text));
                }
            }
        }
        Ok(None)
    }

    fn flush(&mut self) -> Result<Transcript, SessionError> {
        if self.stream.pcm_buffer.is_empty() && self.stream.pcm_start_sample == 0 {
            self.stream.reset(self.hp.dec_n_layers);
            return Ok(Transcript::new(String::new()));
        }

        let max_frames = self.hp.dec_max_position_embeddings;
        let spf = 4 * self.hp.enc_frame_len;
        let padded_rem = self.stream.pcm_buffer.len() % self.hp.enc_frame_len;
        if padded_rem != 0 {
            let pad = self.hp.enc_frame_len - padded_rem;
            self.stream
                .pcm_buffer
                .resize(self.stream.pcm_buffer.len() + pad, 0.0);
        }
        let total_pcm_abs = self.stream.pcm_start_sample + self.stream.pcm_buffer.len();
        let t_total = ((total_pcm_abs + spf - 1) / spf).min(max_frames);

        if t_total > self.stream.t_emitted {
            let emit_start = self.stream.t_emitted;
            let emit_end = t_total;
            let l = self.hp.cumulative_left_context() + FRONTEND_PAD_ENC_FRAMES;
            let win_start = emit_start.saturating_sub(l);
            let win_end = emit_end;
            self.flush_stable_frames(win_start, win_end, emit_start, emit_end)?;
        }

        let t0 = std::time::Instant::now();
        let mut n_tokens = 0usize;
        let res = (|| -> Result<Transcript, SessionError> {
            if self.stream.t_emitted == 0 {
                return Ok(Transcript::new(String::new()));
            }
            let full = if self.stream.t_emitted > self.stream.last_decoded_t
                || self.stream.last_text.is_empty()
            {
                let cross_k: Vec<Tensor<B::Host, 3>> = self
                    .stream
                    .cross_k_accum
                    .iter()
                    .map(|opt| opt.clone().unwrap())
                    .collect();
                let cross_v: Vec<Tensor<B::Host, 3>> = self
                    .stream
                    .cross_v_accum
                    .iter()
                    .map(|opt| opt.clone().unwrap())
                    .collect();
                let (ids, _) = self.decode_from_cross_kv(&cross_k, &cross_v, None, 0.0, None)?;
                n_tokens = ids.len();
                self.decode_tokens_to_text(&ids)
            } else {
                self.stream.last_text.clone()
            };
            let decode_secs = t0.elapsed().as_secs_f64();
            let mut tr = if full.is_empty() {
                Transcript::new(String::new())
            } else {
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
                tr.tokens_per_second = n_tokens as f64 / decode_secs;
            }
            Ok(tr)
        })();
        self.stream.reset(self.hp.dec_n_layers);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_streaming_hp() -> MoonshineStreamingHParams {
        MoonshineStreamingHParams {
            enc_n_layers: 6,
            enc_d_model: 320,
            enc_n_heads: 8,
            enc_n_kv_heads: 8,
            enc_head_dim: 40,
            enc_ffn_dim: 1280,
            enc_activation: "gelu".into(),
            enc_frame_ms: 5.0,
            enc_frame_len: 80,
            enc_sliding_windows: vec![16, 4, 16, 4, 16, 4, 16, 4, 16, 0, 16, 0],
            dec_n_layers: 6,
            dec_d_model: 320,
            dec_n_heads: 8,
            dec_n_kv_heads: 8,
            dec_head_dim: 40,
            dec_ffn_dim: 1280,
            dec_max_position_embeddings: 4096,
            dec_vocab_size: 32768,
            dec_activation: "silu".into(),
            dec_tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            decoder_start_token_id: 1,
            partial_rotary_factor: 0.8,
            rope_theta: 10000.0,
            attention_bias: false,
            pad_head_dim_multiple: 8,
            cmvn_eps: 1e-6,
            encoder_hidden_size: 320,
            adapter_has_proj: false,
            fe_type: "raw".into(),
            fe_sample_rate: 16000,
        }
    }

    #[test]
    fn test_streaming_t_enc_and_context() {
        let hp = tiny_streaming_hp();
        assert_eq!(hp.dec_head_dim_rot(), 32);
        assert_eq!(hp.cumulative_left_context(), 90);
        assert_eq!(hp.cumulative_right_context(), 12);
        // 16000 samples / 80 = 200 frames -> ceil(200/2)=100 -> ceil(100/2)=50
        assert_eq!(encoder_t_enc(&hp, 16000), 50);
        assert_eq!(encoder_t_enc(&hp, 0), 0);
    }

    #[test]
    fn test_sliding_window_mask() {
        let m = build_sliding_window_mask(4, 2, 2);
        // q=1: allowed k in {0, 1, 2}, blocked k=3
        assert_eq!(m[1 * 4 + 0], 0.0);
        assert_eq!(m[1 * 4 + 1], 0.0);
        assert_eq!(m[1 * 4 + 2], 0.0);
        assert!(m[1 * 4 + 3].is_infinite() && m[1 * 4 + 3].is_sign_negative());
    }
}
