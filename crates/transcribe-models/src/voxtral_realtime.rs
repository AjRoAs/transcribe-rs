//! Voxtral Realtime (2602) family — causal RoPE sliding-window encoder + 4x projector
//! + Ministral LM with additive audio fusion and delay-conditioned adaptive-norm.
//!
//! Port of transcribe.cpp's `src/arch/voxtral_realtime/` (voxtral-mini-4b-realtime-2602).
//! Implements both `Session` (offline) and `StreamSession` (incremental streaming).

use crate::qwen3_asr::{argmax_f32, DecVariant, KvCache, Qwen3DecConfig, Qwen3Decoder};
use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::Mm;
use std::time::Instant;

use crate::fast_ops::{gelu, silu, softmax};
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, StreamSession, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

/// Speculative drafts per decoder pass by default (transcribe.cpp's family
/// default) and the cap (`--spec-drafts`).
const DEFAULT_SPEC_DRAFTS: usize = 1;
const MAX_SPEC_DRAFTS: usize = 8;
const K_OFFLINE_NUM_DELAY_TOKENS: usize = 30;
const K_N_LEFT_PAD_TOKENS: usize = 32;
const K_OFFLINE_RIGHT_BUFFER_TOKENS: usize = 10;

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HParams {
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    #[allow(dead_code)]
    enc_n_kv_heads: usize,
    enc_head_dim: usize,
    enc_ffn_dim: usize,
    enc_num_mel_bins: usize,
    enc_sliding_window: usize,
    enc_rope_theta: f32,
    enc_rms_norm_eps: f32,

    proj_downsample: usize,
    proj_in: usize,
    audio_length_per_tok: usize,

    dec_n_layers: usize,
    dec_hidden: usize,
    dec_intermediate: usize,
    dec_n_heads: usize,
    dec_n_kv_heads: usize,
    dec_head_dim: usize,
    dec_rms_norm_eps: f32,
    dec_rope_theta: f32,
    dec_sliding_window: usize,
    dec_max_position: usize,
    dec_vocab_size: usize,

    default_num_delay_tokens: usize,
    time_embed_dim: usize,
    ada_hidden: usize,
    streaming_pad_token_id: i32,

    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_window: String,
    fe_normalize: String,
    fe_global_log_mel_max: f32,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,
    fe_pad_mode: String,
}

impl HParams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("voxtral_realtime: missing key {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Other(format!("voxtral_realtime: missing key {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("voxtral_realtime: missing key {k}")))
        };

        let enc_n_layers = req_u32("stt.voxtral_realtime.encoder.n_layers")?;
        let enc_d_model = req_u32("stt.voxtral_realtime.encoder.d_model")?;
        let enc_n_heads = req_u32("stt.voxtral_realtime.encoder.n_heads")?;
        let enc_n_kv_heads = req_u32("stt.voxtral_realtime.encoder.n_kv_heads")?;
        let enc_head_dim = req_u32("stt.voxtral_realtime.encoder.head_dim")?;
        let enc_ffn_dim = req_u32("stt.voxtral_realtime.encoder.ffn_dim")?;
        let enc_num_mel_bins = req_u32("stt.voxtral_realtime.encoder.num_mel_bins")?;
        let enc_sliding_window = req_u32("stt.voxtral_realtime.encoder.sliding_window")?;
        let enc_rope_theta = req_f32("stt.voxtral_realtime.encoder.rope_theta")?;
        let enc_rms_norm_eps = req_f32("stt.voxtral_realtime.encoder.rms_norm_eps")?;
        let enc_hidden_act = req_str("stt.voxtral_realtime.encoder.hidden_act")?;
        if enc_hidden_act != "silu" && enc_hidden_act != "swish" {
            return Err(SessionError::Unsupported(format!(
                "voxtral_realtime: unsupported encoder hidden_act {enc_hidden_act:?}"
            )));
        }

        let proj_downsample = req_u32("stt.voxtral_realtime.projector.downsample_factor")?;
        let proj_in = req_u32("stt.voxtral_realtime.projector.input_dim")?;
        let proj_hidden_act = req_str("stt.voxtral_realtime.projector.hidden_act")?;
        if proj_hidden_act != "gelu" {
            return Err(SessionError::Unsupported(format!(
                "voxtral_realtime: unsupported projector hidden_act {proj_hidden_act:?}"
            )));
        }
        let audio_length_per_tok = req_u32("stt.voxtral_realtime.projector.audio_length_per_tok")?;

        let dec_n_layers = req_u32("stt.voxtral_realtime.decoder.n_layers")?;
        let dec_hidden = req_u32("stt.voxtral_realtime.decoder.hidden_size")?;
        let dec_intermediate = req_u32("stt.voxtral_realtime.decoder.intermediate_size")?;
        let dec_n_heads = req_u32("stt.voxtral_realtime.decoder.n_heads")?;
        let dec_n_kv_heads = req_u32("stt.voxtral_realtime.decoder.n_kv_heads")?;
        let dec_head_dim = req_u32("stt.voxtral_realtime.decoder.head_dim")?;
        let dec_hidden_act = req_str("stt.voxtral_realtime.decoder.hidden_act")?;
        if dec_hidden_act != "silu" && dec_hidden_act != "swish" {
            return Err(SessionError::Unsupported(format!(
                "voxtral_realtime: unsupported decoder hidden_act {dec_hidden_act:?}"
            )));
        }
        let dec_rms_norm_eps = req_f32("stt.voxtral_realtime.decoder.rms_norm_eps")?;
        let dec_rope_theta = req_f32("stt.voxtral_realtime.decoder.rope_theta")?;
        let dec_sliding_window = req_u32("stt.voxtral_realtime.decoder.sliding_window")?;
        let dec_max_position = req_u32("stt.voxtral_realtime.decoder.max_position_embeddings")?;
        let dec_tie = gguf
            .get_bool("stt.voxtral_realtime.decoder.tie_word_embeddings")
            .unwrap_or(true);
        if !dec_tie {
            return Err(SessionError::Unsupported(
                "voxtral_realtime: decoder expects tied lm_head".into(),
            ));
        }
        let dec_vocab_size = req_u32("stt.voxtral_realtime.decoder.vocab_size")?;

        let default_num_delay_tokens =
            req_u32("stt.voxtral_realtime.time.default_num_delay_tokens")?;
        let time_embed_dim = req_u32("stt.voxtral_realtime.time.embed_dim")?;
        let ada_hidden = req_u32("stt.voxtral_realtime.time.ada_hidden")?;
        let streaming_pad_token_id = gguf
            .get_u32("stt.voxtral_realtime.streaming_pad_token_id")
            .unwrap_or(32) as i32;

        let fe_type = req_str("stt.frontend.type")?;
        if fe_type != "mel" {
            return Err(SessionError::Unsupported(format!(
                "voxtral_realtime: unsupported frontend type {fe_type:?}"
            )));
        }
        let fe_num_mels = req_u32("stt.frontend.num_mels")?;
        let fe_sample_rate = req_u32("stt.frontend.sample_rate")?;
        let fe_n_fft = req_u32("stt.frontend.n_fft")?;
        let fe_win_length = req_u32("stt.frontend.win_length")?;
        let fe_hop_length = req_u32("stt.frontend.hop_length")?;
        let fe_window = req_str("stt.frontend.window")?;
        let fe_normalize = req_str("stt.frontend.normalize")?;
        let fe_global_log_mel_max = req_f32("stt.frontend.global_log_mel_max")?;
        let fe_pre_emphasis = req_f32("stt.frontend.pre_emphasis")?;
        let fe_f_min = req_f32("stt.frontend.f_min")?;
        let fe_f_max = req_f32("stt.frontend.f_max")?;
        let fe_pad_mode = gguf
            .get_str("stt.frontend.pad_mode")
            .unwrap_or("reflect")
            .to_string();

        if enc_n_heads != enc_n_kv_heads
            || proj_in != enc_d_model * proj_downsample
            || dec_n_heads % dec_n_kv_heads != 0
            || time_embed_dim != dec_hidden
        {
            return Err(SessionError::Other(
                "voxtral_realtime: hparams invariant failed".into(),
            ));
        }

        Ok(Self {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_n_kv_heads,
            enc_head_dim,
            enc_ffn_dim,
            enc_num_mel_bins,
            enc_sliding_window,
            enc_rope_theta,
            enc_rms_norm_eps,
            proj_downsample,
            proj_in,
            audio_length_per_tok,
            dec_n_layers,
            dec_hidden,
            dec_intermediate,
            dec_n_heads,
            dec_n_kv_heads,
            dec_head_dim,
            dec_rms_norm_eps,
            dec_rope_theta,
            dec_sliding_window,
            dec_max_position,
            dec_vocab_size,
            default_num_delay_tokens,
            time_embed_dim,
            ada_hidden,
            streaming_pad_token_id,
            fe_num_mels,
            fe_sample_rate,
            fe_n_fft,
            fe_win_length,
            fe_hop_length,
            fe_window,
            fe_normalize,
            fe_global_log_mel_max,
            fe_pre_emphasis,
            fe_f_min,
            fe_f_max,
            fe_pad_mode,
        })
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct EncBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    attn_q_w_t: FastLinear<B>,
    attn_q_b: Tensor<B, 1>,
    attn_k_w_t: FastLinear<B>,
    attn_v_w_t: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_out_w_t: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,
    norm_ffn_w: Tensor<B, 1>,
    ffn_gate_w_t: FastLinear<B>,
    ffn_up_w_t: FastLinear<B>,
    ffn_down_w_t: FastLinear<B>,
    ffn_down_b: Tensor<B, 1>,
}

/// Host copies of an encoder block's vectors (CPU path).
struct EncHost {
    norm_attn: Vec<f32>,
    norm_ffn: Vec<f32>,
    q_b: Vec<f32>,
    v_b: Vec<f32>,
    out_b: Vec<f32>,
    down_b: Vec<f32>,
}

/// Per-layer time-conditioning MLP (`ada.linear_2(gelu(ada.linear_1(t)))`).
struct AdaBlock<B: Backend> {
    linear_1: FastLinear<B>,
    linear_2: FastLinear<B>,
}

struct Weights<B: Backend> {
    conv0_w: Tensor<B, 3>,
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 3>,
    conv1_b: Tensor<B, 1>,
    enc_final_norm_w: Tensor<B, 1>,
    enc_blocks: Vec<EncBlock<B>>,
    /// CPU backend: norm weights and biases as host vectors (encoder on slices).
    enc_host: Option<Vec<EncHost>>,

    proj_linear_1_w_t: FastLinear<B>,
    proj_linear_2_w_t: FastLinear<B>,

    /// Mistral LM on the shared decoder (host KV cache, integer kernels,
    /// sliding window), tied embedding/head.
    decoder: Qwen3Decoder<B>,
    ada: Vec<AdaBlock<B>>,
    time_inv_freq: Vec<f32>,
}

fn load_1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != expected_len {
        return Err(SessionError::Other(format!(
            "voxtral_realtime: tensor {name} len {} != {expected_len}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [expected_len]), device))
}

fn load_linear_t<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    expected_in: usize,
    expected_out: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, expected_in, expected_out, device)
}

fn load_conv1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let data = gguf.load_f32(name)?;
    let expected = out_c * in_c * k;
    if data.len() != expected {
        return Err(SessionError::Other(format!(
            "voxtral_realtime: conv tensor {name} len {} != {expected}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [out_c, in_c, k]), device))
}

// ---------------------------------------------------------------------------
// Tensor helpers
// ---------------------------------------------------------------------------

fn rms_norm_2d<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::rms_norm_gpu(&x, w, eps) {
        return y;
    }
    let var = x.clone().powf_scalar(2.0).mean_dim(1);
    let normed = x / (var + eps).sqrt();
    let [_, d] = normed.dims();
    normed * w.clone().reshape([1, d])
}

fn apply_rope_neox<B: Backend>(
    x: Tensor<B, 3>,
    pos_start: usize,
    rope_theta: f32,
    device: &B::Device,
) -> Tensor<B, 3> {
    let [t, n_heads, head_dim] = x.dims();
    let half = head_dim / 2;
    let mut cos_vals = Vec::with_capacity(t * half);
    let mut sin_vals = Vec::with_capacity(t * half);
    for p in 0..t {
        let pos = (pos_start + p) as f64;
        for i in 0..half {
            let inv_freq = (rope_theta as f64).powf(-2.0 * (i as f64) / (head_dim as f64));
            let angle = pos * inv_freq;
            cos_vals.push(angle.cos() as f32);
            sin_vals.push(angle.sin() as f32);
        }
    }
    let cos: Tensor<B, 3> = Tensor::from_data(TensorData::new(cos_vals, [t, 1, half]), device);
    let sin: Tensor<B, 3> = Tensor::from_data(TensorData::new(sin_vals, [t, 1, half]), device);

    let x0 = x.clone().slice([0..t, 0..n_heads, 0..half]);
    let x1 = x.slice([0..t, 0..n_heads, half..head_dim]);
    let r0 = x0.clone() * cos.clone() - x1.clone() * sin.clone();
    let r1 = x0 * sin + x1 * cos;
    Tensor::cat(vec![r0, r1], 2)
}

/// Causal + sliding-window mask for queries at `q_abs_start..q_abs_start+t_q`
/// attending to keys at `k_abs_start..k_abs_start+t_kv`.
fn sw_causal_mask<B: Backend>(
    t_q: usize,
    t_kv: usize,
    q_abs_start: usize,
    k_abs_start: usize,
    window: usize,
    device: &B::Device,
) -> Tensor<B, 3> {
    let mut mask = vec![0.0f32; t_q * t_kv];
    for q in 0..t_q {
        let aq = q_abs_start + q;
        for k in 0..t_kv {
            let ak = k_abs_start + k;
            let allowed = ak <= aq && (aq - ak) < window;
            if !allowed {
                mask[q * t_kv + k] = -1.0e9f32;
            }
        }
    }
    Tensor::from_data(TensorData::new(mask, [1, t_q, t_kv]), device)
}

// ---------------------------------------------------------------------------
// KV cache & Streaming state
// ---------------------------------------------------------------------------

struct KvLayer<B: Backend> {
    k: Option<Tensor<B, 3>>, // [n_kv_heads, seq, head_dim]
    v: Option<Tensor<B, 3>>,
    abs_start: usize,
    /// Host path: keys/values as `[seq, heads * head_dim]` rows from `abs_start`.
    hk: Vec<f32>,
    hv: Vec<f32>,
}

impl<B: Backend> KvLayer<B> {
    fn new() -> Self {
        Self {
            k: None,
            v: None,
            abs_start: 0,
            hk: Vec::new(),
            hv: Vec::new(),
        }
    }

    /// Append this call's keys/values and return everything the call's
    /// queries may attend to: the cached window plus all the new rows, with
    /// the absolute position of the first. Only the cache kept for the NEXT
    /// call is trimmed to `max_window` (the mask applies the per-query
    /// window). Trimming before attending dropped the keys of a chunk's own
    /// early queries whenever a chunk exceeded the window: an offline clip
    /// longer than the encoder window (750 frames, ~15 s) corrupted every
    /// encoder layer.
    fn append_and_trim(&mut self, k_new: Tensor<B, 3>, v_new: Tensor<B, 3>, max_window: usize) -> (Tensor<B, 3>, Tensor<B, 3>, usize) {
        let (k_all, v_all) = match (self.k.take(), self.v.take()) {
            (Some(pk), Some(pv)) => (Tensor::cat(vec![pk, k_new], 1), Tensor::cat(vec![pv, v_new], 1)),
            _ => (k_new, v_new),
        };
        let start = self.abs_start;
        let [n_kv, t_kv, hd] = k_all.dims();
        let drop = t_kv.saturating_sub(max_window);
        self.k = Some(k_all.clone().slice([0..n_kv, drop..t_kv, 0..hd]));
        self.v = Some(v_all.clone().slice([0..n_kv, drop..t_kv, 0..hd]));
        self.abs_start += drop;
        (k_all, v_all, start)
    }
}

struct StreamState<B: Backend> {
    pcm: Vec<f32>,
    num_delay: usize,
    ada_scales: Option<Vec<Vec<f32>>>,
    enc_kv: Vec<KvLayer<B>>,
    dec_kv: KvCache<B>,
    n_mel_committed: usize,
    n_enc_committed: usize,
    /// Projected audio so far, `[n_audio_ready, dec_hidden]`.
    audio_embeds: Option<Tensor<B, 2>>,
    n_audio_ready: usize,
    prompt_done: bool,
    dec_pos: usize,
    next_tok: i32,
    eos_hit: bool,
    generated: Vec<i32>,
}

impl<B: Backend> StreamState<B> {
    fn new(n_enc_layers: usize, n_dec_layers: usize, num_delay: usize) -> Self {
        Self {
            pcm: Vec::new(),
            num_delay,
            ada_scales: None,
            enc_kv: (0..n_enc_layers).map(|_| KvLayer::new()).collect(),
            dec_kv: KvCache::new(n_dec_layers),
            n_mel_committed: 0,
            n_enc_committed: 0,
            audio_embeds: None,
            n_audio_ready: 0,
            prompt_done: false,
            dec_pos: 0,
            next_tok: 0,
            eos_hit: false,
            generated: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Model struct
// ---------------------------------------------------------------------------

pub struct VoxtralRealtime<B: Backend> {
    hp: HParams,
    tok: Tokenizer,
    mel: MelFrontend,
    w: Weights<B>,
    device: B::Device,
    stream: StreamState<B>,
    stream_num_delay: usize,
    stream_min_decode_interval_samples: usize,
    stream_last_decode_pcm: usize,
}

impl<B: Backend> VoxtralRealtime<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = HParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        if tok.vocab_size() != hp.dec_vocab_size {
            return Err(SessionError::Other(format!(
                "voxtral_realtime: tokenizer vocab ({}) != decoder vocab_size ({})",
                tok.vocab_size(),
                hp.dec_vocab_size
            )));
        }
        if tok.bos_id < 0 || tok.eos_id < 0 {
            return Err(SessionError::Other("voxtral_realtime: missing bos/eos id".into()));
        }

        let mut mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
            global_log_mel_max: hp.fe_global_log_mel_max,
            pad_mode: match hp.fe_pad_mode.as_str() {
                "constant" => PadMode::Constant,
                "none" => PadMode::None,
                _ => PadMode::Reflect,
            },
            window_type: match hp.fe_window.as_str() {
                "hann_periodic" => WindowType::HannPeriodic,
                "hamming_periodic" => WindowType::HammingPeriodic,
                _ => WindowType::HannSymmetric,
            },
            normalize: match hp.fe_normalize.as_str() {
                "per_utterance" => NormalizeMode::PerUtterance,
                "global" => NormalizeMode::Global,
                "sentence_mean" => NormalizeMode::SentenceMean,
                "none" => NormalizeMode::None,
                _ => NormalizeMode::PerFeature,
            },
            ..MelConfig::default()
        };
        if gguf.tensor("frontend.mel_filterbank").is_some() {
            mel_cfg.filterbank = gguf.load_f32("frontend.mel_filterbank")?;
        }
        let mel = MelFrontend::new(mel_cfg);

        let d = hp.enc_d_model;
        let nm = hp.enc_num_mel_bins;
        let enc_ff = hp.enc_ffn_dim;
        let enc_qkv = hp.enc_n_heads * hp.enc_head_dim;

        let conv0_w = load_conv1d(gguf, "enc.conv.0.weight", d, nm, 3, device)?;
        let conv0_b = load_1d(gguf, "enc.conv.0.bias", d, device)?;
        let conv1_w = load_conv1d(gguf, "enc.conv.1.weight", d, d, 3, device)?;
        let conv1_b = load_1d(gguf, "enc.conv.1.bias", d, device)?;
        let enc_final_norm_w = load_1d(gguf, "enc.final_norm.weight", d, device)?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), d, device)?,
                attn_q_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.q.weight"), d, enc_qkv, device)?,
                attn_q_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.q.bias"), enc_qkv, device)?,
                attn_k_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.k.weight"), d, enc_qkv, device)?,
                attn_v_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.v.weight"), d, enc_qkv, device)?,
                attn_v_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.v.bias"), enc_qkv, device)?,
                attn_out_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.out.weight"), enc_qkv, d, device)?,
                attn_out_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.out.bias"), d, device)?,
                norm_ffn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.weight"), d, device)?,
                ffn_gate_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.gate.weight"), d, enc_ff, device)?,
                ffn_up_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.up.weight"), d, enc_ff, device)?,
                ffn_down_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.down.weight"), enc_ff, d, device)?,
                ffn_down_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.down.bias"), d, device)?,
            });
        }

        let dh = hp.dec_hidden;
        let proj_linear_1_w_t = load_linear_t(gguf, "proj.linear_1.weight", hp.proj_in, dh, device)?;
        let proj_linear_2_w_t = load_linear_t(gguf, "proj.linear_2.weight", dh, dh, device)?;
        let decoder = Qwen3Decoder::load(
            gguf,
            Qwen3DecConfig {
                n_layers: hp.dec_n_layers,
                hidden: dh,
                intermediate: hp.dec_intermediate,
                n_heads: hp.dec_n_heads,
                n_kv_heads: hp.dec_n_kv_heads,
                head_dim: hp.dec_head_dim,
                vocab_size: hp.dec_vocab_size,
                rms_norm_eps: hp.dec_rms_norm_eps,
                rope_theta: hp.dec_rope_theta,
                variant: DecVariant { qk_norm: false, sliding_window: Some(hp.dec_sliding_window), ..Default::default() },
            },
            "dec.blocks",
            device,
        )?;
        let ada = (0..hp.dec_n_layers)
            .map(|i| {
                Ok(AdaBlock {
                    linear_1: load_linear_t(gguf, &format!("dec.blocks.{i}.ada.linear_1.weight"), dh, hp.ada_hidden, device)?,
                    linear_2: load_linear_t(gguf, &format!("dec.blocks.{i}.ada.linear_2.weight"), hp.ada_hidden, dh, device)?,
                })
            })
            .collect::<Result<Vec<_>, SessionError>>()?;
        let time_inv_freq = gguf.load_f32("dec.time_embed.inv_freq")?;
        if time_inv_freq.len() != hp.time_embed_dim / 2 {
            return Err(SessionError::Other(format!(
                "voxtral_realtime: time_inv_freq len {} != {}",
                time_inv_freq.len(),
                hp.time_embed_dim / 2
            )));
        }

        let enc_host = crate::fast_linear::is_cpu_backend::<B>().then(|| {
            enc_blocks
                .iter()
                .map(|b| EncHost {
                    norm_attn: crate::host_vec(&b.norm_attn_w),
                    norm_ffn: crate::host_vec(&b.norm_ffn_w),
                    q_b: crate::host_vec(&b.attn_q_b),
                    v_b: crate::host_vec(&b.attn_v_b),
                    out_b: crate::host_vec(&b.attn_out_b),
                    down_b: crate::host_vec(&b.ffn_down_b),
                })
                .collect()
        });
        let stream_num_delay = hp.default_num_delay_tokens;
        let stream = StreamState::new(hp.enc_n_layers, hp.dec_n_layers, stream_num_delay);

        Ok(Self {
            hp,
            tok,
            mel,
            w: Weights {
                conv0_w,
                conv0_b,
                conv1_w,
                conv1_b,
                enc_final_norm_w,
                enc_blocks,
                enc_host,
                proj_linear_1_w_t,
                proj_linear_2_w_t,
                decoder,
                ada,
                time_inv_freq,
            },
            device: device.clone(),
            stream,
            stream_num_delay,
            stream_min_decode_interval_samples: 0,
            stream_last_decode_pcm: 0,
        })
    }

    /// Precompute per-layer adaptive-norm FFN scale: `s_l = 1 + linear2(gelu(linear1(t_cond)))`.
    fn compute_ada_scales(&self, num_delay: usize) -> Vec<Vec<f32>> {
        let half = self.w.time_inv_freq.len();
        let mut t_cond = vec![0.0f32; half * 2];
        for i in 0..half {
            let e = (num_delay as f64) * (self.w.time_inv_freq[i] as f64);
            t_cond[i] = e.cos() as f32;
            t_cond[half + i] = e.sin() as f32;
        }
        let t_in: Tensor<B, 2> =
            Tensor::from_data(TensorData::new(t_cond, [1, self.hp.dec_hidden]), &self.device);
        self.w
            .ada
            .iter()
            .map(|b| {
                let h = gelu(t_in.clone().lin(&b.linear_1));
                crate::host_vec(&(h.lin(&b.linear_2) + 1.0))
            })
            .collect()
    }

    /// Causal Conv1d stem: left-pad(2)+conv0(k3,s1) -> gelu -> left-pad(1)+conv1(k3,s2) -> gelu.
    /// Input `mel`: `[1, n_mels, T_mel]`, output `[T_enc, d_model]`.
    fn run_conv_stem(&self, mel: Tensor<B, 3>) -> Tensor<B, 2> {
        let [_, n_mels, _] = mel.dims();
        let pad2: Tensor<B, 3> = Tensor::zeros([1, n_mels, 2], &self.device);
        let x = Tensor::cat(vec![pad2, mel], 2);
        let x = conv1d(x, self.w.conv0_w.clone(), Some(self.w.conv0_b.clone()), ConvOptions::new([1], [0], [1], 1));
        let x = gelu(x);

        let [_, d_model, _] = x.dims();
        let pad1: Tensor<B, 3> = Tensor::zeros([1, d_model, 1], &self.device);
        let x = Tensor::cat(vec![pad1, x], 2);
        let x = conv1d(x, self.w.conv1_w.clone(), Some(self.w.conv1_b.clone()), ConvOptions::new([2], [0], [1], 1));
        let x = gelu(x);
        let [_, d_model, t_enc] = x.dims();
        x.reshape([d_model, t_enc]).transpose()
    }

    /// Run causal RoPE sliding-window encoder blocks + final RMSNorm + 4x projector.
    /// `embed`: `[n_new, d_model]` at absolute positions `pos_start..pos_start+n_new`.
    /// `n_new` must be a multiple of `proj_downsample` (4).
    fn encode_blocks_and_project(
        &self,
        mut x: Tensor<B, 2>,
        pos_start: usize,
        enc_kv: &mut [KvLayer<B>],
    ) -> Tensor<B, 2> {
        let [t, d_model] = x.dims();
        let n_heads = self.hp.enc_n_heads;
        let hd = self.hp.enc_head_dim;
        let q_dim = n_heads * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        let blocks = if let Some(host) = &self.w.enc_host {
            let xs = self.encode_blocks_host(host, crate::host_vec(&x), t, pos_start, enc_kv);
            x = Tensor::from_data(TensorData::new(xs, [t, d_model]), &self.device);
            &[][..]
        } else {
            &self.w.enc_blocks[..]
        };
        for (il, b) in blocks.iter().enumerate() {
            let y = rms_norm_2d(x.clone(), &b.norm_attn_w, self.hp.enc_rms_norm_eps);
            let q = (y.clone().lin(&b.attn_q_w_t) + b.attn_q_b.clone().reshape([1, q_dim]))
                .reshape([t, n_heads, hd]);
            let k = y.clone().lin(&b.attn_k_w_t).reshape([t, n_heads, hd]);
            let v = (y.lin(&b.attn_v_w_t) + b.attn_v_b.clone().reshape([1, q_dim]))
                .reshape([t, n_heads, hd]);

            let q = apply_rope_neox(q, pos_start, self.hp.enc_rope_theta, &self.device)
                .swap_dims(0, 1);
            let k = apply_rope_neox(k, pos_start, self.hp.enc_rope_theta, &self.device)
                .swap_dims(0, 1);
            let v = v.swap_dims(0, 1);

            let (k_all, v_all, k_abs_start) =
                enc_kv[il].append_and_trim(k, v, self.hp.enc_sliding_window);
            let [_, t_kv, _] = k_all.dims();

            let mask = sw_causal_mask(t, t_kv, pos_start, k_abs_start, self.hp.enc_sliding_window, &self.device);
            let probs = softmax(q.mm_scaled(k_all.swap_dims(1, 2), scale) + mask, 2);
            let attn = probs.mm(v_all).swap_dims(0, 1).reshape([t, q_dim]);
            let o = attn.lin(&b.attn_out_w_t) + b.attn_out_b.clone().reshape([1, d_model]);
            x = x + o;

            let y = rms_norm_2d(x.clone(), &b.norm_ffn_w, self.hp.enc_rms_norm_eps);
            let gate = silu(y.clone().lin(&b.ffn_gate_w_t));
            let up = y.lin(&b.ffn_up_w_t);
            let ffn = (gate * up).lin(&b.ffn_down_w_t)
                + b.ffn_down_b.clone().reshape([1, d_model]);
            x = x + ffn;
        }

        let x = rms_norm_2d(x, &self.w.enc_final_norm_w, self.hp.enc_rms_norm_eps);
        let n_audio = t / self.hp.proj_downsample;
        let grouped = x.reshape([n_audio, self.hp.proj_in]);
        let p = gelu(grouped.lin(&self.w.proj_linear_1_w_t));
        p.lin(&self.w.proj_linear_2_w_t)
    }

    /// Greedy decode with 1-gram-lookup speculation (transcribe.cpp's): each
    /// pass feeds the last token plus `k` drafts copied from what followed its
    /// previous occurrence (else `[STREAMING_PAD]`, the dominant token), and
    /// commits the longest prefix the model agrees with plus its own next
    /// token. The output is the plain greedy one; a pass costs about one step
    /// (decode streams every weight per pass), and most of a stream is pads.
    #[allow(clippy::too_many_arguments)]
    fn speculative_steps(
        &self,
        audio_embeds: &Tensor<B, 2>,
        prompt_ids: &[i32],
        ada_scales: &[Vec<f32>],
        dec_kv: &mut KvCache<B>,
        k: usize,
        max_steps: usize,
        generated: &mut Vec<i32>,
        abort: Option<&transcribe_core::session::AbortHook>,
    ) -> Result<bool, SessionError> {
        let (dh, vocab, eos) = (self.hp.dec_hidden, self.hp.dec_vocab_size, self.tok.eos_id);
        let [n_audio, _] = audio_embeds.dims();
        // Draft columns past the clip read zero audio; they are never committed.
        let audio = Tensor::cat(vec![audio_embeds.clone(), Tensor::zeros([k, dh], &self.device)], 0);
        let mut all_ids: Vec<i32> = prompt_ids.to_vec();
        all_ids.extend(generated.last());
        let mut last_pos: std::collections::HashMap<i32, usize> = prompt_ids.iter().enumerate().map(|(p, &t)| (t, p)).collect();
        let mut cur_pos = prompt_ids.len();
        let mut next_tok = *all_ids.last().unwrap_or(&eos);
        let (mut passes, mut accepted, t0) = (0usize, 0usize, std::time::Instant::now());
        let mut aborted = false;
        while next_tok != eos && cur_pos < n_audio && generated.len() < max_steps {
            if abort.is_some_and(|a| a.fired()) {
                aborted = true;
                break;
            }
            passes += 1;
            let origin = last_pos.get(&next_tok).copied();
            let draft: Vec<i32> = (0..k)
                .map(|j| origin.and_then(|o| all_ids.get(o + 1 + j).copied()).unwrap_or(self.hp.streaming_pad_token_id))
                .collect();
            let mut ids = vec![next_tok];
            ids.extend(&draft);
            let x = self.embed_tokens(&ids) + audio.clone().slice([cur_pos..cur_pos + k + 1, 0..dh]);
            let logits = self.w.decoder.forward_all_logits_scaled(x, cur_pos, dec_kv, &self.device, Some(ada_scales))?;
            let predicted: Vec<i32> = logits.chunks_exact(vocab).map(argmax_f32).collect();
            let mut n_accept = 0;
            while n_accept < k && predicted[n_accept] == draft[n_accept] && cur_pos + 2 + n_accept <= n_audio {
                n_accept += 1;
            }
            accepted += n_accept;
            let before = all_ids.len();
            let mut hit_eos = false;
            for (i, &tok) in predicted[..=n_accept].iter().enumerate() {
                let pos = cur_pos + 1 + i;
                if pos > n_audio || generated.len() >= max_steps {
                    break;
                }
                if tok == eos {
                    hit_eos = true;
                    break;
                }
                all_ids.push(tok);
                generated.push(tok);
                last_pos.insert(tok, pos);
            }
            last_pos.insert(next_tok, cur_pos);
            if hit_eos || all_ids.len() == before {
                break;
            }
            cur_pos = all_ids.len() - 1;
            next_tok = all_ids[cur_pos];
            // Keys past the committed prefix belong to rejected drafts.
            dec_kv.truncate(cur_pos);
        }
        if std::env::var_os("TRANSCRIBE_TIMINGS").is_some() {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!("voxtral_realtime spec k={k}: {passes} passes, {accepted} drafts accepted, {:.1} ms/pass", dt * 1e3 / passes.max(1) as f64);
        }
        Ok(aborted)
    }

    /// The encoder blocks on host slices (CPU backend): the linears' integer
    /// kernels, RoPE from one table per call, tiled causal sliding-window
    /// attention, and row-parallel elementwise work. `x`: `[t, d_model]` at
    /// absolute positions `pos_start..`; the keys/values of each layer stay in
    /// its [`KvLayer`] (host rows) for the next streaming chunk.
    fn encode_blocks_host(&self, host: &[EncHost], mut x: Vec<f32>, t: usize, pos_start: usize, enc_kv: &mut [KvLayer<B>]) -> Vec<f32> {
        use crate::voxtral::rms_norm_rows;
        use rayon::prelude::*;
        let (n_heads, hd) = (self.hp.enc_n_heads, self.hp.enc_head_dim);
        let d = n_heads * hd; // q/k/v width (2048 here)
        let dm = host[0].norm_attn.len(); // residual width (1280 here)
        let (eps, window, half) = (self.hp.enc_rms_norm_eps, self.hp.enc_sliding_window, hd / 2);
        let scale = 1.0 / (hd as f32).sqrt();
        // RoPE (NeoX) table for this call's positions, as the tensor path builds it.
        let mut cs = Vec::with_capacity(t * half * 2);
        for p in 0..t {
            let pos = (pos_start + p) as f64;
            for i in 0..half {
                let ang = pos * (self.hp.enc_rope_theta as f64).powf(-2.0 * (i as f64) / (hd as f64));
                cs.push((ang.cos() as f32, ang.sin() as f32));
            }
        }
        let rope = |v: &mut [f32]| {
            v.par_chunks_mut(d).enumerate().for_each(|(p, row)| {
                let tab = &cs[p * half..(p + 1) * half];
                for h in row.chunks_exact_mut(hd) {
                    let (x0, x1) = h.split_at_mut(half);
                    for (i, &(c, s)) in tab.iter().enumerate() {
                        let (a, b) = (x0[i], x1[i]);
                        x0[i] = a * c - b * s;
                        x1[i] = a * s + b * c;
                    }
                }
            });
        };
        let add_rows = |dst: &mut [f32], src: &[f32], bias: Option<&[f32]>| {
            dst.par_chunks_mut(dm).zip(src.par_chunks(dm)).for_each(|(o, s)| match bias {
                Some(b) => o.iter_mut().zip(s).zip(b).for_each(|((o, &s), &b)| *o += s + b),
                None => o.iter_mut().zip(s).for_each(|(o, &s)| *o += s),
            });
        };
        let bias_rows = |v: &mut [f32], b: &[f32]| v.par_chunks_mut(b.len()).for_each(|r| r.iter_mut().zip(b).for_each(|(o, &b)| *o += b));
        for (il, (b, h)) in self.w.enc_blocks.iter().zip(host).enumerate() {
            let y = rms_norm_rows(&x, dm, &h.norm_attn, eps);
            let mut q = b.attn_q_w_t.forward_host(&y, t);
            bias_rows(&mut q, &h.q_b);
            let mut k = b.attn_k_w_t.forward_host(&y, t);
            let mut v = b.attn_v_w_t.forward_host(&y, t);
            bias_rows(&mut v, &h.v_b);
            rope(&mut q);
            rope(&mut k);
            let kv = &mut enc_kv[il];
            kv.hk.extend_from_slice(&k);
            kv.hv.extend_from_slice(&v);
            let tk = kv.hk.len() / d;
            let mask = crate::fast_ops::CausalWindow { q0: pos_start, k0: kv.abs_start, window };
            let attn = crate::fast_ops::attention_host_masked(&q, &kv.hk, &kv.hv, t, tk, d, n_heads, scale, Some(mask));
            // Keep the last `window` keys for the next chunk.
            let drop = tk.saturating_sub(window);
            if drop > 0 {
                kv.hk.drain(..drop * d);
                kv.hv.drain(..drop * d);
                kv.abs_start += drop;
            }
            let o = b.attn_out_w_t.forward_host(&attn, t);
            add_rows(&mut x, &o, Some(&h.out_b));

            let y = rms_norm_rows(&x, dm, &h.norm_ffn, eps);
            let mut gate = b.ffn_gate_w_t.forward_host(&y, t);
            let up = b.ffn_up_w_t.forward_host(&y, t);
            gate.par_chunks_mut(4096).zip(up.par_chunks(4096)).for_each(|(g, u)| {
                g.iter_mut().zip(u).for_each(|(g, &u)| *g = *g / (1.0 + (-*g).exp()) * u);
            });
            let ffn = b.ffn_down_w_t.forward_host(&gate, t);
            add_rows(&mut x, &ffn, Some(&h.down_b));
        }
        x
    }

    fn encode_audio_offline(&self, audio: &[f32], num_delay: usize) -> Result<Tensor<B, 2>, SessionError> {
        transcribe_core::timing::encode(|| {
            let raw_per_tok = self.hp.audio_length_per_tok * self.hp.fe_hop_length;
            let left = K_N_LEFT_PAD_TOKENS * raw_per_tok;
            let right = (num_delay + 1 + K_OFFLINE_RIGHT_BUFFER_TOKENS) * raw_per_tok;
            let raw_pad = ((audio.len() + raw_per_tok - 1) / raw_per_tok) * raw_per_tok;
            let mut padded = vec![0.0f32; left + raw_pad + right];
            padded[left..left + audio.len()].copy_from_slice(audio);

            let mel_res = self.mel.compute(&padded, None);
            let n_mels = mel_res.n_mels;
            let n_frames = mel_res.n_frames;
            let step_mel = 2 * self.hp.proj_downsample;
            let usable_frames = (n_frames / step_mel) * step_mel;
            if n_mels != self.hp.enc_num_mel_bins || usable_frames == 0 {
                return Err(SessionError::Other("voxtral_realtime: invalid mel output".into()));
            }
            let mut mel_slice = vec![0.0f32; n_mels * usable_frames];
            for m in 0..n_mels {
                mel_slice[m * usable_frames..(m + 1) * usable_frames]
                    .copy_from_slice(&mel_res.mel[m * n_frames..m * n_frames + usable_frames]);
            }
            let mel_t: Tensor<B, 3> =
                Tensor::from_data(TensorData::new(mel_slice, [1, n_mels, usable_frames]), &self.device);
            let emb = self.run_conv_stem(mel_t);
            let mut enc_kv: Vec<KvLayer<B>> = (0..self.hp.enc_n_layers).map(|_| KvLayer::new()).collect();
            Ok(self.encode_blocks_and_project(emb, 0, &mut enc_kv))
        })
    }

    fn embed_tokens(&self, ids: &[i32]) -> Tensor<B, 2> {
        self.w.decoder.embed_ids(ids, &self.device)
    }

    /// Feed `x: [T, dec_hidden]` at `pos_start`; sample next token (greedy if `temperature <= 0`).
    fn decode_forward_temp(&self, x: Tensor<B, 2>, pos_start: usize, ada_scales: &[Vec<f32>], dec_kv: &mut KvCache<B>, temperature: f32, rng: &mut crate::SampleRng) -> Result<i32, SessionError> {
        let logits = self.w.decoder.forward_last_logits_scaled(x, pos_start, dec_kv, &self.device, Some(ada_scales))?;
        Ok(crate::sample_f32(&logits, temperature, rng))
    }

    /// Feed `x: [T, dec_hidden]` at `pos_start`; greedy next token.
    fn decode_forward(&self, x: Tensor<B, 2>, pos_start: usize, ada_scales: &[Vec<f32>], dec_kv: &mut KvCache<B>) -> Result<i32, SessionError> {
        Ok(argmax_f32(&self.w.decoder.forward_last_logits_scaled(x, pos_start, dec_kv, &self.device, Some(ada_scales))?))
    }

    fn get_stream_audio_slice(&self, start: usize, len: usize) -> Tensor<B, 2> {
        let all = self.stream.audio_embeds.clone().expect("audio embeddings before decode");
        all.slice([start..start + len, 0..self.hp.dec_hidden])
    }

    fn stream_process(&mut self, is_final: bool) -> Result<bool, SessionError> {
        if self.stream.pcm.is_empty() && !is_final {
            return Ok(false);
        }
        let num_delay = self.stream.num_delay;
        if self.stream.ada_scales.is_none() {
            self.stream.ada_scales = Some(self.compute_ada_scales(num_delay));
        }
        let raw_per_tok = self.hp.audio_length_per_tok * self.hp.fe_hop_length;
        let left = K_N_LEFT_PAD_TOKENS * raw_per_tok;
        let n_aud = self.stream.pcm.len();
        let total_abs = if is_final {
            let raw_pad = ((n_aud + raw_per_tok - 1) / raw_per_tok) * raw_per_tok;
            let right = (num_delay + 1 + K_OFFLINE_RIGHT_BUFFER_TOKENS) * raw_per_tok;
            left + raw_pad + right
        } else {
            left + n_aud
        };
        let mut padded = vec![0.0f32; total_abs];
        padded[left..left + n_aud].copy_from_slice(&self.stream.pcm);

        let mel_res = self.mel.compute(&padded, None);
        let n_mels = mel_res.n_mels;
        let mel_n = mel_res.n_frames;
        let n_mel_ready = if is_final {
            mel_n
        } else {
            let fr = (total_abs as isize - self.hp.fe_win_length as isize) / self.hp.fe_hop_length as isize;
            (fr.max(0) as usize + 1).min(mel_n)
        };
        let step_mel = 2 * self.hp.proj_downsample;
        let new_mel = ((n_mel_ready.saturating_sub(self.stream.n_mel_committed)) / step_mel) * step_mel;

        if new_mel > 0 {
            // Re-run causal conv stem over [0..committed+new_mel] and slice the new embedder frames.
            let total_mel = self.stream.n_mel_committed + new_mel;
            let mut mel_slice = vec![0.0f32; n_mels * total_mel];
            for m in 0..n_mels {
                mel_slice[m * total_mel..(m + 1) * total_mel]
                    .copy_from_slice(&mel_res.mel[m * mel_n..m * mel_n + total_mel]);
            }
            let mel_t: Tensor<B, 3> =
                Tensor::from_data(TensorData::new(mel_slice, [1, n_mels, total_mel]), &self.device);
            let emb_all = self.run_conv_stem(mel_t);
            let [t_emb_all, d_model] = emb_all.dims();
            let n_new_emb = new_mel / 2;
            let start_emb = t_emb_all - n_new_emb;
            let emb_new = emb_all.slice([start_emb..t_emb_all, 0..d_model]);
            let pos_start = self.stream.n_enc_committed;
            let mut enc_kv = std::mem::take(&mut self.stream.enc_kv);
            let proj_new = self.encode_blocks_and_project(emb_new, pos_start, &mut enc_kv);
            self.stream.enc_kv = enc_kv;
            let [n_aud_new, _] = proj_new.dims();
            self.stream.audio_embeds = Some(match self.stream.audio_embeds.take() {
                Some(prev) => Tensor::cat(vec![prev, proj_new], 0),
                None => proj_new,
            });
            self.stream.n_audio_ready += n_aud_new;
            self.stream.n_mel_committed = total_mel;
            self.stream.n_enc_committed += n_new_emb;
        }

        let t_prompt = 1 + K_N_LEFT_PAD_TOKENS + num_delay;
        let prev_gen_len = self.stream.generated.len();
        let ada_scales = self.stream.ada_scales.clone().unwrap();

        if !self.stream.prompt_done && self.stream.n_audio_ready >= t_prompt {
            let mut prompt_ids = Vec::with_capacity(t_prompt);
            prompt_ids.push(self.tok.bos_id);
            prompt_ids.extend(std::iter::repeat_n(self.hp.streaming_pad_token_id, t_prompt - 1));
            let audio_slice = self.get_stream_audio_slice(0, t_prompt);
            let prefill_x = self.embed_tokens(&prompt_ids) + audio_slice;
            let mut dec_kv = std::mem::replace(&mut self.stream.dec_kv, KvCache::new(0));
            let tok_id = self.decode_forward(prefill_x, 0, &ada_scales, &mut dec_kv);
            self.stream.dec_kv = dec_kv;
            let tok_id = tok_id?;
            self.stream.prompt_done = true;
            self.stream.dec_pos = t_prompt;
            self.stream.next_tok = tok_id;
            if tok_id == self.tok.eos_id {
                self.stream.eos_hit = true;
            } else {
                self.stream.generated.push(tok_id);
            }
        }

        while self.stream.prompt_done
            && !self.stream.eos_hit
            && self.stream.dec_pos < self.stream.n_audio_ready
            && self.stream.dec_pos < self.hp.dec_max_position
        {
            let pos = self.stream.dec_pos;
            let audio_pos = self.get_stream_audio_slice(pos, 1);
            let step_x = self.embed_tokens(&[self.stream.next_tok]) + audio_pos;
            let mut dec_kv = std::mem::replace(&mut self.stream.dec_kv, KvCache::new(0));
            let tok_id = self.decode_forward(step_x, pos, &ada_scales, &mut dec_kv);
            self.stream.dec_kv = dec_kv;
            let tok_id = tok_id?;
            self.stream.dec_pos += 1;
            self.stream.next_tok = tok_id;
            if tok_id == self.tok.eos_id {
                self.stream.eos_hit = true;
            } else {
                self.stream.generated.push(tok_id);
            }
        }

        Ok(self.stream.generated.len() > prev_gen_len)
    }
}

impl<B: Backend> Session for VoxtralRealtime<B> {
    fn arch(&self) -> &'static str {
        "voxtral_realtime"
    }

    fn native_stream(&mut self) -> Option<&mut dyn StreamSession> {
        Some(self)
    }

    fn configure_stream(&mut self, ext: &transcribe_core::session::StreamExt) -> Result<(), SessionError> {
        match ext {
            transcribe_core::session::StreamExt::VoxtralRealtime(vr) => {
                let delay = match vr.num_delay_tokens {
                    None | Some(-1) => self.hp.default_num_delay_tokens,
                    Some(v) if (1..=15).contains(&v) || v == 30 => v as usize,
                    Some(v) => {
                        return Err(SessionError::InvalidArg(format!(
                            "voxtral_realtime: invalid num_delay_tokens {v} (valid: 1..=15 or 30)"
                        )));
                    }
                };
                let min_samples = match vr.min_decode_interval_ms {
                    None | Some(-1) | Some(0) => 0,
                    Some(v) if v < -1 => {
                        return Err(SessionError::InvalidArg(format!(
                            "voxtral_realtime: invalid min_decode_interval_ms {v}"
                        )));
                    }
                    Some(v) => (v as usize) * self.hp.fe_sample_rate / 1000,
                };
                self.stream_num_delay = delay;
                self.stream_min_decode_interval_samples = min_samples;
                if !self.stream.prompt_done {
                    self.stream.num_delay = delay;
                    self.stream.ada_scales = None;
                }
                Ok(())
            }
            _ => Err(SessionError::Unsupported(format!(
                "voxtral_realtime: unsupported stream extension {:?}",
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

        let num_delay = K_OFFLINE_NUM_DELAY_TOKENS;
        let t_enc = Instant::now();
        let audio_embeds = self.encode_audio_offline(audio, num_delay)?;
        let [n_audio, _] = audio_embeds.dims();

        let ada_scales = self.compute_ada_scales(num_delay);
        let t_prompt = 1 + K_N_LEFT_PAD_TOKENS + num_delay;
        if n_audio < t_prompt {
            return Ok(Transcript::new(String::new()));
        }

        let mut prompt_ids = Vec::with_capacity(t_prompt);
        prompt_ids.push(self.tok.bos_id);
        prompt_ids.extend(std::iter::repeat_n(self.hp.streaming_pad_token_id, t_prompt - 1));

        let max_steps = params
            .max_tokens
            .unwrap_or(n_audio - t_prompt)
            .min(n_audio - t_prompt)
            .min(self.hp.dec_max_position.saturating_sub(t_prompt));

        let t0 = Instant::now();
        let prefill_x =
            self.embed_tokens(&prompt_ids) + audio_embeds.clone().slice([0..t_prompt, 0..self.hp.dec_hidden]);
        let mut dec_kv = KvCache::new(self.hp.dec_n_layers);

        let mut rng = crate::SampleRng::new(0x564f_5852_5401);
        let mut next_tok = self.decode_forward_temp(prefill_x, 0, &ada_scales, &mut dec_kv, params.temperature, &mut rng)?;
        if std::env::var_os("TRANSCRIBE_TIMINGS").is_some() {
            eprintln!("voxtral_realtime: encode {:.0} ms, prefill {t_prompt} rows {:.0} ms", (t0 - t_enc).as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut generated = Vec::new();
        let eos_id = self.tok.eos_id;
        if next_tok != eos_id {
            generated.push(next_tok);
        }

        let mut cur_pos = t_prompt;
        let k_drafts = if params.temperature > 0.0 {
            0
        } else {
            params.spec_drafts.unwrap_or(DEFAULT_SPEC_DRAFTS).min(MAX_SPEC_DRAFTS)
        };
        let mut aborted = false;
        if k_drafts == 0 {
            while next_tok != eos_id && generated.len() < max_steps && cur_pos < n_audio {
                if params.aborted() {
                    aborted = true;
                    break;
                }
                let step_x = self.embed_tokens(&[next_tok])
                    + audio_embeds.clone().slice([cur_pos..cur_pos + 1, 0..self.hp.dec_hidden]);
                next_tok = self.decode_forward_temp(step_x, cur_pos, &ada_scales, &mut dec_kv, params.temperature, &mut rng)?;
                if next_tok != eos_id {
                    generated.push(next_tok);
                }
                cur_pos += 1;
            }
        } else if next_tok != eos_id {
            aborted = self.speculative_steps(&audio_embeds, &prompt_ids, &ada_scales, &mut dec_kv, k_drafts, max_steps, &mut generated, params.abort.as_ref())?;
        }
        let n_generated = generated.len();
        let decode_secs = t0.elapsed().as_secs_f64();
        let text = self.text_of(&generated);
        let duration = audio.len() as f64 / self.hp.fe_sample_rate as f64;
        let mut tr = Transcript::new(text.clone());
        tr.decode_secs = decode_secs;
        if decode_secs > 0.0 {
            tr.tokens_per_second = n_generated as f64 / decode_secs;
        }
        if !text.is_empty() {
            tr.segments.push(Segment {
                start: 0.0,
                end: duration,
                text,
                words: Vec::new(),
                speaker: None,
            });
        }
        transcribe_core::session::partial(Ok(tr), aborted)
    }
}

impl<B: Backend> VoxtralRealtime<B> {
    /// Transcript of generated ids: the streaming control tokens the model
    /// interleaves with words ([STREAMING_PAD], [STREAMING_WORD], ...) are
    /// dropped, as mistral-common's skip_special_tokens and transcribe.cpp do.
    fn text_of(&self, ids: &[i32]) -> String {
        let ids: Vec<i32> = ids.iter().copied().filter(|&id| !self.tok.is_control(id)).collect();
        self.tok.decode(&ids).trim().to_string()
    }
}

impl<B: Backend> StreamSession for VoxtralRealtime<B> {
    fn feed(&mut self, audio: &[f32]) -> Result<Option<String>, SessionError> {
        self.stream.pcm.extend_from_slice(audio);
        if self.stream_min_decode_interval_samples > 0
            && self.stream.pcm.len() < self.stream_last_decode_pcm + self.stream_min_decode_interval_samples
        {
            return Ok(None);
        }
        self.stream_last_decode_pcm = self.stream.pcm.len();
        let changed = self.stream_process(false)?;
        if changed {
            Ok(Some(self.text_of(&self.stream.generated)))
        } else {
            Ok(None)
        }
    }

    fn flush(&mut self) -> Result<Transcript, SessionError> {
        let _ = self.stream_process(true)?;
        let text = self.text_of(&self.stream.generated);
        let duration = self.stream.pcm.len() as f64 / self.hp.fe_sample_rate as f64;
        self.stream = StreamState::new(
            self.hp.enc_n_layers,
            self.hp.dec_n_layers,
            self.stream_num_delay,
        );
        self.stream_last_decode_pcm = 0;
        let mut tr = Transcript::new(text.clone());
        if !text.is_empty() {
            tr.segments.push(Segment {
                start: 0.0,
                end: duration,
                text,
                words: Vec::new(),
                speaker: None,
            });
        }
        Ok(tr)
    }
}

/// Frame-aligned targets for `voxtral_realtime` LoRA training, in the
/// format the model emits: one token per audio frame, `[STREAMING_PAD]`
/// on frames without a new word, and `word_id` (`[STREAMING_WORD]`)
/// followed by the word's tokens where a word starts; no end token (the
/// decode runs to the end of the audio). Word starts are spread over the
/// voiced span `[speech_start, speech_end)` by character offset; a word
/// that would overlap the previous one is pushed right, and words that no
/// longer fit are packed at the end.
fn align_frame_targets(words: &[(Vec<i32>, usize)], speech_start: usize, speech_end: usize, n_slots: usize, pad_id: i32, word_id: i32) -> Vec<i32> {
    let mut out = vec![pad_id; n_slots];
    let total_chars: usize = words.iter().map(|w| w.1).sum::<usize>().max(1);
    let span_end = speech_end.clamp(speech_start + 1, n_slots.max(speech_start + 1)).min(n_slots);
    let span = span_end.saturating_sub(speech_start).max(1);
    let need: usize = words.iter().map(|w| w.0.len() + 1).sum();
    let mut next_free = 0usize;
    let mut chars_before = 0usize;
    let mut still_needed = need;
    for (toks, chars) in words {
        let len = toks.len() + 1;
        if len > n_slots.saturating_sub(next_free) {
            break;
        }
        let ideal = speech_start + chars_before * span / total_chars;
        // Leave room for every later word (packed at the end if needed).
        let latest = n_slots.saturating_sub(still_needed);
        let slot = ideal.max(next_free).min(latest.max(next_free));
        out[slot] = word_id;
        out[slot + 1..slot + len].copy_from_slice(toks);
        next_free = slot + len;
        chars_before += chars;
        still_needed -= len;
    }
    out
}

/// Voiced frame span `[start, end)` of `audio` in `frame`-sample frames:
/// the first and last frame whose RMS is above 10 % of the loudest one.
fn voiced_span(audio: &[f32], frame: usize) -> (usize, usize) {
    let rms: Vec<f32> = audio.chunks(frame.max(1)).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
    let peak = rms.iter().copied().fold(0.0f32, f32::max);
    if peak <= 0.0 {
        return (0, rms.len());
    }
    let thr = 0.1 * peak;
    let start = rms.iter().position(|&r| r > thr).unwrap_or(0);
    let end = rms.iter().rposition(|&r| r > thr).map_or(rms.len(), |i| i + 1);
    (start, end)
}

/// LoRA trainer for `voxtral_realtime` (frozen encoder + projector + ada_scales
/// on `Cpu`, trainable LoRA branches on `Qwen3Decoder<Ad>`).
pub(crate) struct VoxtralRealtimeTrainer {
    m: VoxtralRealtime<transcribe_core::backend::Cpu>,
    dec: Qwen3Decoder<crate::qlora::Ad>,
}

impl VoxtralRealtimeTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        let dev = Default::default();
        let m = VoxtralRealtime::<transcribe_core::backend::Cpu>::load(gguf, &dev)?;
        let dec = m.w.decoder.to_autodiff();
        Ok(Self { m, dec })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for VoxtralRealtimeTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.dec.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("voxtral_realtime train: empty audio".into()));
        }
        let mut words = Vec::new();
        for w in text.split_whitespace() {
            // Words carry their leading space, as the model emits them (" And").
            let ids = self.m.tok.encode(&format!(" {w}"))?;
            if !ids.is_empty() {
                words.push((ids, w.chars().count() + 1));
            }
        }
        if words.is_empty() {
            return Err(SessionError::Other("voxtral_realtime train: empty target transcript".into()));
        }
        let word_id = self
            .m
            .tok
            .find("[STREAMING_WORD]")
            .ok_or_else(|| SessionError::Other("voxtral_realtime train: vocabulary has no [STREAMING_WORD]".into()))?;
        let num_delay = K_OFFLINE_NUM_DELAY_TOKENS;
        let audio_embeds = self.m.encode_audio_offline(audio, num_delay)?;
        let [n_audio, dh] = audio_embeds.dims();
        let t_prompt = 1 + K_N_LEFT_PAD_TOKENS + num_delay;
        if n_audio <= t_prompt {
            return Err(SessionError::Other("voxtral_realtime train: audio too short for prompt delay".into()));
        }
        // As decoding: one token from the prefill, then one per remaining audio row.
        let n_slots = (n_audio - t_prompt).min(self.m.hp.dec_max_position.saturating_sub(t_prompt)) + 1;
        let need: usize = words.iter().map(|w| w.0.len() + 1).sum();
        if need > n_slots {
            return Err(SessionError::Other(format!("voxtral_realtime train: transcript needs {need} frames, the clip has {n_slots}")));
        }
        let raw_per_tok = (self.m.hp.audio_length_per_tok * self.m.hp.fe_hop_length).max(1);
        let (speech_start, speech_end) = voiced_span(audio, raw_per_tok);
        let targets = align_frame_targets(&words, speech_start, speech_end, n_slots, self.m.hp.streaming_pad_token_id, word_id);
        let total_in = t_prompt + targets.len() - 1;
        let mut input_ids = Vec::with_capacity(total_in);
        input_ids.push(self.m.tok.bos_id);
        input_ids.extend(std::iter::repeat_n(self.m.hp.streaming_pad_token_id, t_prompt - 1));
        input_ids.extend_from_slice(&targets[..targets.len() - 1]);
        let x_cpu = self.m.embed_tokens(&input_ids) + audio_embeds.slice([0..total_in, 0..dh]);
        let x = Tensor::<crate::qlora::Ad, 2>::from_inner(x_cpu);
        let ada_scales = self.m.compute_ada_scales(num_delay);
        let dev = Default::default();
        Ok(self.dec.sequence_xent_from_inputs(x, t_prompt - 1, &targets, Some(&ada_scales), &dev))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    #[test]
    fn sw_causal_mask_enforces_window_and_causality() {
        let device = <Cpu as Backend>::Device::default();
        let mask = sw_causal_mask::<Cpu>(3, 4, 2, 0, 2, &device);
        let vals: Vec<f32> = mask.into_data().to_vec().unwrap();
        // q=0 (abs 2): allowed k in {1, 2}
        assert!(vals[0] < -1e8);
        assert_eq!(vals[1], 0.0);
        assert_eq!(vals[2], 0.0);
        assert!(vals[3] < -1e8);
        // q=1 (abs 3): allowed k in {2, 3}
        assert!(vals[4] < -1e8);
        assert!(vals[5] < -1e8);
        assert_eq!(vals[6], 0.0);
        assert_eq!(vals[7], 0.0);
    }

    #[test]
    fn kv_layer_trims_to_sliding_window() {
        let device = <Cpu as Backend>::Device::default();
        let mut kv: KvLayer<Cpu> = KvLayer::new();
        let z = || Tensor::<Cpu, 3>::zeros([2, 3, 4], &device);
        let (k, _, start) = kv.append_and_trim(z(), z(), 4);
        assert_eq!((k.dims(), start), ([2, 3, 4], 0));
        // The call sees all its own keys (6 > window 4) ...
        let (k, _, start) = kv.append_and_trim(z(), z(), 4);
        assert_eq!((k.dims(), start), ([2, 6, 4], 0));
        // ... and only the last 4 are kept for the next one.
        let (k, _, start) = kv.append_and_trim(z(), z(), 4);
        assert_eq!((k.dims(), start), ([2, 7, 4], 2));
    }

    /// A chunk longer than the window: its first query still attends to
    /// itself (the regression that blanked offline voxtral_realtime).
    #[test]
    fn long_chunk_keeps_its_own_keys() {
        let device = <Cpu as Backend>::Device::default();
        let mut kv: KvLayer<Cpu> = KvLayer::new();
        let (k, _, start) = kv.append_and_trim(Tensor::zeros([1, 10, 2], &device), Tensor::zeros([1, 10, 2], &device), 4);
        assert_eq!((k.dims()[1], start), (10, 0));
        let mask: Vec<f32> = sw_causal_mask::<Cpu>(10, 10, 0, start, 4, &device).into_data().to_vec().unwrap();
        assert_eq!(mask[0], 0.0, "query 0 must see key 0");
    }

    #[test]
    fn align_frame_targets_marks_words_and_pads_the_rest() {
        // pad 32, word 33; words: [5] ("a"), [6, 7] ("bc")
        let words = vec![(vec![5], 2), (vec![6, 7], 3)];
        let t = align_frame_targets(&words, 2, 12, 14, 32, 33);
        assert_eq!(t.len(), 14);
        assert_eq!(&t[2..4], &[33, 5], "first word at the voiced start");
        let w2 = t.iter().rposition(|&x| x == 33).unwrap();
        assert_eq!(&t[w2..w2 + 3], &[33, 6, 7]);
        assert!(w2 >= 4 && w2 + 3 <= 14);
        assert_eq!(t.iter().filter(|&&x| x != 32).count(), 5);
        // Tight fit: words are packed instead of dropped.
        let tight = align_frame_targets(&words, 4, 5, 5, 32, 33);
        assert_eq!(tight, vec![33, 5, 33, 6, 7]);
    }

    #[test]
    fn voiced_span_finds_the_loud_region() {
        let mut a = vec![0.0f32; 1000];
        for v in &mut a[300..620] {
            *v = 0.5;
        }
        assert_eq!(voiced_span(&a, 100), (3, 7));
    }
}
