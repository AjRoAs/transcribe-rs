//! Voxtral (2507) family — Whisper-large-v3 encoder + 4x projector + Llama/Ministral LM.
//!
//! Port of transcribe.cpp's `src/arch/voxtral/` (voxtral-mini-3b-2507,
//! voxtral-small-24b-2507).

use crate::fast_ops::Mm;
use std::time::Instant;

use crate::fast_ops::{gelu, silu, softmax};
use burn::tensor::backend::Backend;
use transcribe_core::backend::Cpu;
use crate::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Int, Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Task, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

const K_DECODE_BUDGET_MIN: usize = 448;
const K_ENC_LN_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct VoxtralHParams {
    // Audio encoder (Whisper-large-v3).
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    enc_head_dim: usize,
    enc_ffn_dim: usize,
    enc_num_mel_bins: usize,
    enc_max_source_positions: usize,

    // Projector.
    proj_downsample: usize,
    proj_in: usize,

    // Text LM (Llama / Ministral).
    dec_n_layers: usize,
    dec_hidden: usize,
    dec_intermediate: usize,
    dec_n_heads: usize,
    dec_n_kv_heads: usize,
    dec_head_dim: usize,
    dec_rms_norm_eps: f32,
    dec_rope_theta: f32,
    dec_max_position_embeddings: usize,
    dec_vocab_size: usize,

    // Audio token placeholder.
    audio_token_id: i32,

    // Frontend.
    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_window: String,
    fe_normalize: String,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,
    fe_pad_mode: String,
    fe_chunk_length: usize,
    fe_n_samples: usize,
    fe_nb_max_frames: usize,
}

impl VoxtralHParams {
    fn audio_tokens_per_chunk(&self) -> usize {
        if self.enc_max_source_positions > 0 && self.proj_downsample > 0 {
            self.enc_max_source_positions / self.proj_downsample
        } else {
            0
        }
    }

    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("voxtral: missing key {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Other(format!("voxtral: missing key {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("voxtral: missing key {k}")))
        };

        let enc_n_layers = req_u32("stt.voxtral.encoder.n_layers")?;
        let enc_d_model = req_u32("stt.voxtral.encoder.d_model")?;
        let enc_n_heads = req_u32("stt.voxtral.encoder.n_heads")?;
        let enc_head_dim = req_u32("stt.voxtral.encoder.head_dim")?;
        let enc_ffn_dim = req_u32("stt.voxtral.encoder.ffn_dim")?;
        let enc_num_mel_bins = req_u32("stt.voxtral.encoder.num_mel_bins")?;
        let enc_max_source_positions = req_u32("stt.voxtral.encoder.max_source_positions")?;
        let enc_activation = req_str("stt.voxtral.encoder.activation")?;
        if enc_activation != "gelu" {
            return Err(SessionError::Unsupported(format!(
                "voxtral: unsupported encoder activation {enc_activation:?}"
            )));
        }

        let proj_downsample = req_u32("stt.voxtral.projector.downsample_factor")?;
        let proj_in = req_u32("stt.voxtral.projector.input_dim")?;
        let proj_hidden_act = req_str("stt.voxtral.projector.hidden_act")?;
        if proj_hidden_act != "gelu" {
            return Err(SessionError::Unsupported(format!(
                "voxtral: unsupported projector hidden_act {proj_hidden_act:?}"
            )));
        }

        let dec_n_layers = req_u32("stt.voxtral.decoder.n_layers")?;
        let dec_hidden = req_u32("stt.voxtral.decoder.hidden_size")?;
        let dec_intermediate = req_u32("stt.voxtral.decoder.intermediate_size")?;
        let dec_n_heads = req_u32("stt.voxtral.decoder.n_heads")?;
        let dec_n_kv_heads = req_u32("stt.voxtral.decoder.n_kv_heads")?;
        let dec_head_dim = req_u32("stt.voxtral.decoder.head_dim")?;
        let dec_hidden_act = req_str("stt.voxtral.decoder.hidden_act")?;
        if dec_hidden_act != "silu" && dec_hidden_act != "swish" {
            return Err(SessionError::Unsupported(format!(
                "voxtral: unsupported decoder hidden_act {dec_hidden_act:?}"
            )));
        }
        let dec_rms_norm_eps = req_f32("stt.voxtral.decoder.rms_norm_eps")?;
        let dec_rope_theta = req_f32("stt.voxtral.decoder.rope_theta")?;
        let dec_max_position_embeddings = req_u32("stt.voxtral.decoder.max_position_embeddings")?;
        let dec_vocab_size = req_u32("stt.voxtral.decoder.vocab_size")?;
        let audio_token_id = req_u32("stt.voxtral.audio_token_id")? as i32;

        let fe_type = req_str("stt.frontend.type")?;
        if fe_type != "mel" {
            return Err(SessionError::Unsupported(format!(
                "voxtral: unsupported frontend type {fe_type:?}"
            )));
        }
        let fe_num_mels = req_u32("stt.frontend.num_mels")?;
        let fe_sample_rate = req_u32("stt.frontend.sample_rate")?;
        let fe_n_fft = req_u32("stt.frontend.n_fft")?;
        let fe_win_length = req_u32("stt.frontend.win_length")?;
        let fe_hop_length = req_u32("stt.frontend.hop_length")?;
        let fe_window = req_str("stt.frontend.window")?;
        let fe_normalize = req_str("stt.frontend.normalize")?;
        let fe_pre_emphasis = req_f32("stt.frontend.pre_emphasis")?;
        let fe_f_min = req_f32("stt.frontend.f_min")?;
        let fe_f_max = req_f32("stt.frontend.f_max")?;
        let fe_pad_mode = gguf
            .get_str("stt.frontend.pad_mode")
            .unwrap_or("reflect")
            .to_string();
        let fe_chunk_length = gguf.get_u32("stt.frontend.chunk_length").unwrap_or(30) as usize;
        let fe_n_samples = gguf.get_u32("stt.frontend.n_samples").unwrap_or(0) as usize;
        let fe_nb_max_frames = gguf.get_u32("stt.frontend.nb_max_frames").unwrap_or(0) as usize;

        if enc_n_layers == 0
            || enc_d_model == 0
            || enc_n_heads == 0
            || enc_ffn_dim == 0
            || enc_num_mel_bins == 0
            || enc_max_source_positions == 0
        {
            return Err(SessionError::Other("voxtral: encoder hparams must be positive".into()));
        }
        if enc_d_model % enc_n_heads != 0 || enc_head_dim != enc_d_model / enc_n_heads {
            return Err(SessionError::Other("voxtral: encoder head_dim mismatch".into()));
        }
        if proj_downsample == 0
            || proj_in != enc_d_model * proj_downsample
            || enc_max_source_positions % proj_downsample != 0
        {
            return Err(SessionError::Other("voxtral: projector hparams mismatch".into()));
        }
        if dec_n_layers == 0
            || dec_hidden == 0
            || dec_n_heads == 0
            || dec_n_kv_heads == 0
            || dec_head_dim == 0
            || dec_intermediate == 0
            || dec_n_heads % dec_n_kv_heads != 0
        {
            return Err(SessionError::Other("voxtral: decoder hparams invalid".into()));
        }

        Ok(Self {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_head_dim,
            enc_ffn_dim,
            enc_num_mel_bins,
            enc_max_source_positions,
            proj_downsample,
            proj_in,
            dec_n_layers,
            dec_hidden,
            dec_intermediate,
            dec_n_heads,
            dec_n_kv_heads,
            dec_head_dim,
            dec_rms_norm_eps,
            dec_rope_theta,
            dec_max_position_embeddings,
            dec_vocab_size,
            audio_token_id,
            fe_num_mels,
            fe_sample_rate,
            fe_n_fft,
            fe_win_length,
            fe_hop_length,
            fe_window,
            fe_normalize,
            fe_pre_emphasis,
            fe_f_min,
            fe_f_max,
            fe_pad_mode,
            fe_chunk_length,
            fe_n_samples,
            fe_nb_max_frames,
        })
    }
}

// ---------------------------------------------------------------------------
// Prompt special tokens
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct PromptSpecials {
    bos: i32,
    inst: i32,
    begin_audio: i32,
    end_inst: i32,
    transcribe: i32,
    eos: i32,
}

impl PromptSpecials {
    fn resolve(tok: &Tokenizer) -> Result<Self, SessionError> {
        let find = |piece: &str| -> Result<i32, SessionError> {
            tok.find(piece).ok_or_else(|| {
                SessionError::Other(format!("voxtral: control token {piece:?} not in tokenizer"))
            })
        };
        let inst = find("[INST]")?;
        let begin_audio = find("[BEGIN_AUDIO]")?;
        let end_inst = find("[/INST]")?;
        let transcribe = find("[TRANSCRIBE]")?;
        if tok.bos_id < 0 || tok.eos_id < 0 {
            return Err(SessionError::Other("voxtral: tokenizer missing bos/eos id".into()));
        }
        Ok(Self {
            bos: tok.bos_id,
            inst,
            begin_audio,
            end_inst,
            transcribe,
            eos: tok.eos_id,
        })
    }
}

fn lang_name_for(bcp47: Option<&str>) -> &str {
    match bcp47 {
        None | Some("") => "English",
        Some("en") => "English",
        Some("fr") => "French",
        Some("de") => "German",
        Some("es") => "Spanish",
        Some("it") => "Italian",
        Some("pt") => "Portuguese",
        Some("nl") => "Dutch",
        Some("hi") => "Hindi",
        Some(other) => other,
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct EncBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_w_t: Tensor<B, 2>,
    attn_q_b: Tensor<B, 1>,
    attn_k_w_t: Tensor<B, 2>,
    attn_v_w_t: Tensor<B, 2>,
    attn_v_b: Tensor<B, 1>,
    attn_out_w_t: Tensor<B, 2>,
    attn_out_b: Tensor<B, 1>,
    norm_ffn_w: Tensor<B, 1>,
    norm_ffn_b: Tensor<B, 1>,
    fc1_w_t: Tensor<B, 2>,
    fc1_b: Tensor<B, 1>,
    fc2_w_t: Tensor<B, 2>,
    fc2_b: Tensor<B, 1>,
}

struct DecBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    norm_ffn_w: Tensor<B, 1>,
    attn_q: crate::fast_linear::FastLinear<B>,
    attn_k: crate::fast_linear::FastLinear<B>,
    attn_v: crate::fast_linear::FastLinear<B>,
    attn_o: crate::fast_linear::FastLinear<B>,
    ffn_gate: crate::fast_linear::FastLinear<B>,
    ffn_up: crate::fast_linear::FastLinear<B>,
    ffn_down: crate::fast_linear::FastLinear<B>,
}

/// Encoder and projector weights live on `B`; the LLM decoder on `D` (the
/// host backend in practice, see [`crate::to_backend`]).
struct VoxtralWeights<B: Backend, D: Backend> {
    conv0_w: Tensor<B, 3>, // [d_model, n_mels, 3]
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 3>, // [d_model, d_model, 3]
    conv1_b: Tensor<B, 1>,
    pos_emb_w: Tensor<B, 2>, // [max_source_positions, d_model]
    ln_post_w: Tensor<B, 1>,
    ln_post_b: Tensor<B, 1>,
    enc_blocks: Vec<EncBlock<B>>,

    proj_linear_1_w_t: Tensor<B, 2>, // [proj_in, dec_hidden]
    proj_linear_2_w_t: Tensor<B, 2>, // [dec_hidden, dec_hidden]

    token_embd: Tensor<D, 2>, // [vocab, dec_hidden]
    output: crate::fast_linear::FastLinear<D>, // dec_hidden -> vocab (UNTIED)
    dec_blocks: Vec<DecBlock<D>>,
    dec_norm_w: Tensor<D, 1>,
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
            "voxtral: tensor {name} len {} != {expected_len}",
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
) -> Result<Tensor<B, 2>, SessionError> {
    // GGUF stores dims in ggml order [ne0, ne1] = [in, out], with row-major
    // layout [out, in] in memory.
    let (data, ne0, ne1) = gguf.load_matrix(name)?;
    if ne0 != expected_in || ne1 != expected_out {
        return Err(SessionError::Other(format!(
            "voxtral: tensor {name} ggml shape [{ne0}, {ne1}] != [{expected_in}, {expected_out}]"
        )));
    }
    let t: Tensor<B, 2> =
        Tensor::from_data(TensorData::new(data, [expected_out, expected_in]), device);
    Ok(crate::transpose_contiguous(t))
}

fn load_2d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    // GGUF stores dims in ggml order [ne0, ne1] = [cols, rows], with row-major
    // layout [rows, cols] in memory.
    let (data, ne0, ne1) = gguf.load_matrix(name)?;
    if ne0 != expected_cols || ne1 != expected_rows {
        return Err(SessionError::Other(format!(
            "voxtral: tensor {name} ggml shape [{ne0}, {ne1}] != [{expected_cols}, {expected_rows}]"
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [expected_rows, expected_cols]), device))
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
            "voxtral: conv tensor {name} len {} != {expected}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [out_c, in_c, k]), device))
}

// ---------------------------------------------------------------------------
// Tensor ops (LayerNorm, RMSNorm, NEOX RoPE)
// ---------------------------------------------------------------------------

fn layer_norm_2d<B: Backend>(
    x: Tensor<B, 2>,
    w: &Tensor<B, 1>,
    b: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    let mean = x.clone().mean_dim(1);
    let diff = x - mean;
    let var = diff.clone().powf_scalar(2.0).mean_dim(1);
    let normed = diff / (var + eps).sqrt();
    let [_, d] = normed.dims();
    normed * w.clone().reshape([1, d]) + b.clone().reshape([1, d])
}

fn rms_norm_2d<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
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

fn repeat_kv<B: Backend>(x: Tensor<B, 3>, n_rep: usize) -> Tensor<B, 3> {
    if n_rep == 1 {
        return x;
    }
    let [n_kv, seq, hd] = x.dims();
    x.reshape([n_kv, 1, seq, hd])
        .repeat_dim(1, n_rep)
        .reshape([n_kv * n_rep, seq, hd])
}

fn causal_mask<B: Backend>(
    t_q: usize,
    t_kv: usize,
    pos_offset: usize,
    device: &B::Device,
) -> Tensor<B, 3> {
    let mut mask = vec![0.0f32; t_q * t_kv];
    for q in 0..t_q {
        let abs_q = pos_offset + q;
        for k in 0..t_kv {
            if k > abs_q {
                mask[q * t_kv + k] = -1.0e9f32;
            }
        }
    }
    Tensor::from_data(TensorData::new(mask, [1, t_q, t_kv]), device)
}

fn argmax_1d<B: Backend>(logits: Tensor<B, 1>) -> i32 {
    let data: Vec<f32> = logits.into_data().to_vec().unwrap();
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in data.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

// ---------------------------------------------------------------------------
// Model struct & Session impl
// ---------------------------------------------------------------------------

pub struct Voxtral<B: Backend> {
    hp: VoxtralHParams,
    tok: Tokenizer,
    specials: PromptSpecials,
    mel: MelFrontend,
    w: VoxtralWeights<B, Cpu>,
    device: B::Device,
    dec_device: <Cpu as Backend>::Device,
}

struct KvLayer<B: Backend> {
    k: Option<Tensor<B, 3>>, // [n_kv_heads, seq, head_dim]
    v: Option<Tensor<B, 3>>,
}

impl<B: Backend> Voxtral<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = VoxtralHParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        if tok.vocab_size() != hp.dec_vocab_size {
            return Err(SessionError::Other(format!(
                "voxtral: tokenizer vocab ({}) != decoder vocab_size ({})",
                tok.vocab_size(),
                hp.dec_vocab_size
            )));
        }
        let specials = PromptSpecials::resolve(&tok)?;

        let mut mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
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
        let ff = hp.enc_ffn_dim;
        let sp = hp.enc_max_source_positions;

        let conv0_w = load_conv1d(gguf, "enc.conv.0.weight", d, nm, 3, device)?;
        let conv0_b = load_1d(gguf, "enc.conv.0.bias", d, device)?;
        let conv1_w = load_conv1d(gguf, "enc.conv.1.weight", d, d, 3, device)?;
        let conv1_b = load_1d(gguf, "enc.conv.1.bias", d, device)?;
        let pos_emb_w = load_2d(gguf, "enc.pos_emb.weight", sp, d, device)?;
        let ln_post_w = load_1d(gguf, "enc.ln_post.weight", d, device)?;
        let ln_post_b = load_1d(gguf, "enc.ln_post.bias", d, device)?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), d, device)?,
                norm_attn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.bias"), d, device)?,
                attn_q_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.q.weight"), d, d, device)?,
                attn_q_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.q.bias"), d, device)?,
                attn_k_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.k.weight"), d, d, device)?,
                attn_v_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.v.weight"), d, d, device)?,
                attn_v_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.v.bias"), d, device)?,
                attn_out_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.out.weight"), d, d, device)?,
                attn_out_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.out.bias"), d, device)?,
                norm_ffn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.weight"), d, device)?,
                norm_ffn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.bias"), d, device)?,
                fc1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.fc1.weight"), d, ff, device)?,
                fc1_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.fc1.bias"), ff, device)?,
                fc2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ffn.fc2.weight"), ff, d, device)?,
                fc2_b: load_1d(gguf, &format!("enc.blocks.{i}.ffn.fc2.bias"), d, device)?,
            });
        }

        let dh = hp.dec_hidden;
        let proj_linear_1_w_t = load_linear_t(gguf, "proj.linear_1.weight", hp.proj_in, dh, device)?;
        let proj_linear_2_w_t = load_linear_t(gguf, "proj.linear_2.weight", dh, dh, device)?;

        let dec_device = <Cpu as Backend>::Device::default();
        let token_embd = load_2d(gguf, "dec.token_embd.weight", hp.dec_vocab_size, dh, &dec_device)?;
        let output = crate::fast_linear::FastLinear::load(gguf, "dec.output.weight", None, dh, hp.dec_vocab_size, &dec_device)?;

        let q_out = hp.dec_n_heads * hp.dec_head_dim;
        let kv_out = hp.dec_n_kv_heads * hp.dec_head_dim;
        let im = hp.dec_intermediate;

        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(DecBlock {
                norm_attn_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_attn.weight"), dh, &dec_device)?,
                norm_ffn_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_ffn.weight"), dh, &dec_device)?,
                attn_q: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.attn.q.weight"), None, dh, q_out, &dec_device)?,
                attn_k: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.attn.k.weight"), None, dh, kv_out, &dec_device)?,
                attn_v: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.attn.v.weight"), None, dh, kv_out, &dec_device)?,
                attn_o: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.attn.o.weight"), None, q_out, dh, &dec_device)?,
                ffn_gate: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.ffn.gate.weight"), None, dh, im, &dec_device)?,
                ffn_up: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.ffn.up.weight"), None, dh, im, &dec_device)?,
                ffn_down: crate::fast_linear::FastLinear::load(gguf, &format!("dec.blocks.{i}.ffn.down.weight"), None, im, dh, &dec_device)?,
            });
        }
        let dec_norm_w = load_1d(gguf, "dec.output_norm.weight", dh, &dec_device)?;

        Ok(Self {
            hp,
            tok,
            specials,
            mel,
            w: VoxtralWeights {
                conv0_w,
                conv0_b,
                conv1_w,
                conv1_b,
                pos_emb_w,
                ln_post_w,
                ln_post_b,
                enc_blocks,
                proj_linear_1_w_t,
                proj_linear_2_w_t,
                token_embd,
                output,
                dec_blocks,
                dec_norm_w,
            },
            device: device.clone(),
            dec_device,
        })
    }

    fn encode_chunk(&self, mel_chunk: Tensor<B, 3>) -> Tensor<B, 2> {
        let conv1_opts = ConvOptions::new([1], [1], [1], 1);
        let conv2_opts = ConvOptions::new([2], [1], [1], 1);

        let x = conv1d(mel_chunk, self.w.conv0_w.clone(), Some(self.w.conv0_b.clone()), conv1_opts);
        let x = gelu(x);
        let x = conv1d(x, self.w.conv1_w.clone(), Some(self.w.conv1_b.clone()), conv2_opts);
        let x = gelu(x);

        let [_, d_model, t_enc] = x.dims();
        let mut x = x.reshape([d_model, t_enc]).transpose();
        x = x + self.w.pos_emb_w.clone();

        let n_heads = self.hp.enc_n_heads;
        let head_dim = self.hp.enc_head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for b in &self.w.enc_blocks {
            let y = layer_norm_2d(x.clone(), &b.norm_attn_w, &b.norm_attn_b, K_ENC_LN_EPS);
            let q = y.clone().mm(b.attn_q_w_t.clone()) + b.attn_q_b.clone().reshape([1, d_model]);
            let k = y.clone().mm(b.attn_k_w_t.clone());
            let v = y.mm(b.attn_v_w_t.clone()) + b.attn_v_b.clone().reshape([1, d_model]);

            let q = q.reshape([t_enc, n_heads, head_dim]).swap_dims(0, 1);
            let k = k.reshape([t_enc, n_heads, head_dim]).swap_dims(0, 1);
            let v = v.reshape([t_enc, n_heads, head_dim]).swap_dims(0, 1);

            let scores = q.mm(k.swap_dims(1, 2)) * scale;
            let probs = softmax(scores, 2);
            let o = probs
                .mm(v)
                .swap_dims(0, 1)
                .reshape([t_enc, d_model])
                .mm(b.attn_out_w_t.clone())
                + b.attn_out_b.clone().reshape([1, d_model]);
            x = x + o;

            let y = layer_norm_2d(x.clone(), &b.norm_ffn_w, &b.norm_ffn_b, K_ENC_LN_EPS);
            let ffn = gelu(
                y.mm(b.fc1_w_t.clone()) + b.fc1_b.clone().reshape([1, self.hp.enc_ffn_dim]),
            )
            .mm(b.fc2_w_t.clone())
                + b.fc2_b.clone().reshape([1, d_model]);
            x = x + ffn;
        }

        let x = layer_norm_2d(x, &self.w.ln_post_w, &self.w.ln_post_b, K_ENC_LN_EPS);
        let n_audio = self.hp.audio_tokens_per_chunk();
        let grouped = x.reshape([n_audio, self.hp.proj_in]);
        let p = gelu(grouped.mm(self.w.proj_linear_1_w_t.clone()));
        p.mm(self.w.proj_linear_2_w_t.clone())
    }

    fn embed_tokens(&self, ids: &[i32]) -> Tensor<Cpu, 2> {
        let idx: Tensor<Cpu, 1, Int> = Tensor::from_data(
            TensorData::new(ids.iter().map(|&v| v as i64).collect::<Vec<_>>(), [ids.len()]),
            &self.dec_device,
        );
        self.w.token_embd.clone().select(0, idx)
    }

    fn decode_forward(&self, mut x: Tensor<Cpu, 2>, pos_start: usize, kv: &mut [KvLayer<Cpu>]) -> Tensor<Cpu, 1> {
        let [t, _] = x.dims();
        let n_heads = self.hp.dec_n_heads;
        let n_kv = self.hp.dec_n_kv_heads;
        let hd = self.hp.dec_head_dim;
        let n_rep = n_heads / n_kv;
        let scale = 1.0 / (hd as f32).sqrt();

        for (il, b) in self.w.dec_blocks.iter().enumerate() {
            let y = rms_norm_2d(x.clone(), &b.norm_attn_w, self.hp.dec_rms_norm_eps);
            let q = b.attn_q.forward(y.clone()).reshape([t, n_heads, hd]);
            let k = b.attn_k.forward(y.clone()).reshape([t, n_kv, hd]);
            let v = b.attn_v.forward(y).reshape([t, n_kv, hd]);

            let q = apply_rope_neox(q, pos_start, self.hp.dec_rope_theta, &self.dec_device)
                .swap_dims(0, 1);
            let k = apply_rope_neox(k, pos_start, self.hp.dec_rope_theta, &self.dec_device)
                .swap_dims(0, 1);
            let v = v.swap_dims(0, 1);

            let (k_all, v_all) = match (kv[il].k.take(), kv[il].v.take()) {
                (Some(pk), Some(pv)) => (Tensor::cat(vec![pk, k], 1), Tensor::cat(vec![pv, v], 1)),
                _ => (k, v),
            };
            let [_, t_kv, _] = k_all.dims();
            kv[il].k = Some(k_all.clone());
            kv[il].v = Some(v_all.clone());

            let k_rep = repeat_kv(k_all, n_rep);
            let v_rep = repeat_kv(v_all, n_rep);

            let mut scores = q.mm(k_rep.swap_dims(1, 2)) * scale;
            if t > 1 {
                scores = scores + causal_mask(t, t_kv, pos_start, &self.dec_device);
            }
            let probs = softmax(scores, 2);
            let o = b.attn_o.forward(
                crate::contiguous(probs.mm(v_rep).swap_dims(0, 1)).reshape([t, n_heads * hd]),
            );
            x = x + o;

            let y = rms_norm_2d(x.clone(), &b.norm_ffn_w, self.hp.dec_rms_norm_eps);
            let gate = silu(b.ffn_gate.forward(y.clone()));
            let up = b.ffn_up.forward(y);
            let ffn = b.ffn_down.forward(gate * up);
            x = x + ffn;
        }

        let last = if t > 1 {
            x.slice([t - 1..t, 0..self.hp.dec_hidden])
        } else {
            x
        };
        let normed = rms_norm_2d(last, &self.w.dec_norm_w, self.hp.dec_rms_norm_eps);
        self.w.output.forward(normed).reshape([self.hp.dec_vocab_size])
    }

    fn build_prompt(&self, n_audio: usize, params: &RunParams) -> Result<(Vec<i32>, usize, usize), SessionError> {
        let s = self.specials;
        let mut ids = vec![s.bos, s.inst, s.begin_audio];
        let prefix_len = ids.len();
        ids.extend(std::iter::repeat_n(self.hp.audio_token_id, n_audio));

        let instruction = match params.task {
            Task::Translate => Some(format!(
                "Translate this to {}.",
                lang_name_for(params.language.as_deref())
            )),
            Task::Instruct => params.prompt.clone(),
            Task::Transcribe => None,
        };

        if let Some(instr) = instruction {
            let instr_ids = self.tok.encode(&instr)?;
            ids.extend(instr_ids);
            ids.push(s.end_inst);
        } else {
            ids.push(s.end_inst);
            if let Some(lang) = params.language.as_deref().filter(|l| !l.is_empty()) {
                let lang_ids = self.tok.encode(&format!("lang:{lang}"))?;
                ids.extend(lang_ids);
            }
            ids.push(s.transcribe);
        }
        let suffix_len = ids.len() - prefix_len - n_audio;
        Ok((ids, prefix_len, suffix_len))
    }
}

impl<B: Backend> Session for Voxtral<B> {
    fn arch(&self) -> &'static str {
        "voxtral"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Prompting)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }

        let samples_per_chunk = if self.hp.fe_n_samples > 0 {
            self.hp.fe_n_samples
        } else {
            let chunk_s = if self.hp.fe_chunk_length > 0 { self.hp.fe_chunk_length } else { 30 };
            chunk_s * self.hp.fe_sample_rate
        };
        let frames_per_chunk = if self.hp.fe_nb_max_frames > 0 {
            self.hp.fe_nb_max_frames
        } else {
            samples_per_chunk / self.hp.fe_hop_length
        };
        let n_chunks = ((audio.len() + samples_per_chunk - 1) / samples_per_chunk).max(1);
        let mut pcm_padded = vec![0.0f32; n_chunks * samples_per_chunk];
        pcm_padded[..audio.len()].copy_from_slice(audio);

        let mel_res = self.mel.compute(&pcm_padded, None);
        let n_mels = mel_res.n_mels;
        let n_frames = mel_res.n_frames;
        if n_mels != self.hp.enc_num_mel_bins || n_frames < n_chunks * frames_per_chunk {
            return Err(SessionError::Other(format!(
                "voxtral: mel shape [{n_mels}, {n_frames}] incompatible with {n_chunks}x{frames_per_chunk}"
            )));
        }

        let mut audio_embeds_chunks = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let mut chunk_data = vec![0.0f32; n_mels * frames_per_chunk];
            for m in 0..n_mels {
                let src = m * n_frames + c * frames_per_chunk;
                let dst = m * frames_per_chunk;
                chunk_data[dst..dst + frames_per_chunk]
                    .copy_from_slice(&mel_res.mel[src..src + frames_per_chunk]);
            }
            let mel_t: Tensor<B, 3> = Tensor::from_data(
                TensorData::new(chunk_data, [1, n_mels, frames_per_chunk]),
                &self.device,
            );
            audio_embeds_chunks.push(self.encode_chunk(mel_t));
        }
        let audio_embeds =
            crate::to_backend::<2, B, Cpu>(Tensor::cat(audio_embeds_chunks, 0), &self.dec_device);
        let [n_audio_total, _] = audio_embeds.dims();

        let (prompt_ids, prefix_len, suffix_len) = self.build_prompt(n_audio_total, params)?;
        let t_prompt = prompt_ids.len();
        let model_max = self.hp.dec_max_position_embeddings;
        if t_prompt + K_DECODE_BUDGET_MIN > model_max {
            return Err(SessionError::Other(format!(
                "voxtral: input too long ({t_prompt} + {K_DECODE_BUDGET_MIN} > {model_max})"
            )));
        }
        let default_budget = (n_audio_total * 2).max(K_DECODE_BUDGET_MIN).min(model_max - t_prompt);
        let max_new = params
            .max_tokens
            .unwrap_or(default_budget)
            .min(model_max - t_prompt);

        let t0 = Instant::now();
        let prefix_emb = self.embed_tokens(&prompt_ids[..prefix_len]);
        let suffix_emb = self.embed_tokens(&prompt_ids[prefix_len + n_audio_total..]);
        let mut parts = Vec::with_capacity(3);
        if prefix_len > 0 {
            parts.push(prefix_emb);
        }
        parts.push(audio_embeds);
        if suffix_len > 0 {
            parts.push(suffix_emb);
        }
        let prefill_x = Tensor::cat(parts, 0);

        let mut kv: Vec<KvLayer<Cpu>> = (0..self.hp.dec_n_layers)
            .map(|_| KvLayer { k: None, v: None })
            .collect();

        let logits = self.decode_forward(prefill_x, 0, &mut kv);
        let mut next_tok = argmax_1d(logits);
        let mut generated = Vec::new();
        generated.push(next_tok);

        let eos_id = self.specials.eos;
        let mut cur_past = t_prompt;
        while next_tok != eos_id && generated.len() < max_new {
            let step_x = self.embed_tokens(&[next_tok]);
            let logits = self.decode_forward(step_x, cur_past, &mut kv);
            next_tok = argmax_1d(logits);
            generated.push(next_tok);
            cur_past += 1;
        }
        if generated.last() == Some(&eos_id) {
            generated.pop();
        }
        let n_generated = generated.len();
        let decode_secs = t0.elapsed().as_secs_f64();
        let text = self.tok.decode(&generated).trim().to_string();
        let duration = audio.len() as f64 / self.hp.fe_sample_rate as f64;
        let mut tr = Transcript::new(text.clone());
        tr.language = params.language.clone();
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
        Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    #[test]
    fn lang_name_mapping() {
        assert_eq!(lang_name_for(None), "English");
        assert_eq!(lang_name_for(Some("es")), "Spanish");
        assert_eq!(lang_name_for(Some("ja")), "ja");
    }

    #[test]
    fn rope_neox_preserves_norm() {
        let device = <Cpu as Backend>::Device::default();
        let x: Tensor<Cpu, 3> = Tensor::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -0.5], [2, 1, 4]),
            &device,
        );
        let y = apply_rope_neox(x.clone(), 5, 1e6, &device);
        let nx: Vec<f32> = x.powf_scalar(2.0).sum_dim(2).into_data().to_vec().unwrap();
        let ny: Vec<f32> = y.powf_scalar(2.0).sum_dim(2).into_data().to_vec().unwrap();
        for (a, b) in nx.iter().zip(ny.iter()) {
            assert!((a - b).abs() < 1e-4, "norm mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn layer_norm_and_rms_norm_shapes() {
        let device = <Cpu as Backend>::Device::default();
        let x: Tensor<Cpu, 2> =
            Tensor::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]), &device);
        let w: Tensor<Cpu, 1> = Tensor::from_data(TensorData::new(vec![1.0f32, 1.0], [2]), &device);
        let b: Tensor<Cpu, 1> = Tensor::from_data(TensorData::new(vec![0.0f32, 0.0], [2]), &device);
        let ln = layer_norm_2d(x.clone(), &w, &b, 1e-5);
        let rn = rms_norm_2d(x, &w, 1e-5);
        assert_eq!(ln.dims(), [2, 2]);
        assert_eq!(rn.dims(), [2, 2]);
    }
}
