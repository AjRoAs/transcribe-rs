//! Whisper ASR family (port of `transcribe.cpp/src/arch/whisper/`).
//!
//! Encoder-decoder Transformer with 2-layer Conv1d mel stem, learned positional
//! embeddings, tied LM head, 99-language auto-detection, segment timestamps,
//! temperature fallback, no-speech skip, initial prompt, and `chunked-unbounded`
//! long-form seek loop.

use transcribe_core::backend::Cpu;
use crate::fast_ops::Mm;
use std::time::Instant;

use crate::fast_ops::{gelu, softmax};
use burn::tensor::backend::Backend;
use crate::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Int, Tensor, TensorData};

use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile, MetaValue};
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Task, TimestampKind, Transcript, Word,
};
use transcribe_core::tokenizer::Tokenizer;

const K_LN_EPS: f32 = 1e-5;
const K_MAX_NEW_TOKENS: usize = 256;
const K_DEFAULT_MAX_PREV_CONTEXT: usize = 223;
const K_DEFAULT_COMPRESSION_THOLD: f32 = 2.4;
const K_DEFAULT_LOGPROB_THOLD: f32 = -1.0;
const K_DEFAULT_NO_SPEECH_THOLD: f32 = 0.6;
const K_DEFAULT_MAX_INITIAL_TS: f32 = 1.0;

// ---- HParams ----------------------------------------------------------------

#[derive(Debug, Clone)]
struct WhisperHParams {
    // Encoder
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    enc_ffn_dim: usize,
    enc_num_mel_bins: usize,
    enc_max_source_positions: usize,

    // Decoder
    dec_n_layers: usize,
    dec_d_model: usize,
    dec_n_heads: usize,
    dec_ffn_dim: usize,
    dec_max_target_positions: usize,
    dec_vocab_size: usize,

    // Generation contract
    decoder_start_token_id: i32,
    no_timestamps_token_id: i32,
    transcribe_token_id: i32,
    translate_token_id: i32,
    prev_sot_token_id: i32,
    suppress_tokens: Vec<i32>,
    begin_suppress_tokens: Vec<i32>,

    // Frontend
    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,
    fe_n_samples: usize,
    fe_nb_max_frames: usize,

    // Capabilities
    cap_lang_detect: bool,
    cap_translate: bool,
    cap_timestamps: bool,
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_str<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a str, SessionError> {
    gguf.get_str(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn opt_i32_kv(gguf: &GgufFile, key: &str) -> i32 {
    gguf.get_u32(key)
        .map(|v| v as i32)
        .or_else(|| gguf.get_i32(key))
        .unwrap_or(-1)
}

fn opt_i32_array(gguf: &GgufFile, key: &str) -> Vec<i32> {
    match gguf.kv.get(key) {
        Some(MetaValue::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                MetaValue::I32(x) => Some(*x),
                MetaValue::U32(x) => Some(*x as i32),
                MetaValue::I64(x) => Some(*x as i32),
                MetaValue::U64(x) => Some(*x as i32),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

impl WhisperHParams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let enc_n_layers = req_u32(gguf, "stt.whisper.encoder.n_layers")?;
        let enc_d_model = req_u32(gguf, "stt.whisper.encoder.d_model")?;
        let enc_n_heads = req_u32(gguf, "stt.whisper.encoder.n_heads")?;
        let enc_ffn_dim = req_u32(gguf, "stt.whisper.encoder.ffn_dim")?;
        let enc_num_mel_bins = req_u32(gguf, "stt.whisper.encoder.num_mel_bins")?;
        let enc_max_source_positions = req_u32(gguf, "stt.whisper.encoder.max_source_positions")?;
        let enc_act = req_str(gguf, "stt.whisper.encoder.activation")?;

        let dec_n_layers = req_u32(gguf, "stt.whisper.decoder.n_layers")?;
        let dec_d_model = req_u32(gguf, "stt.whisper.decoder.d_model")?;
        let dec_n_heads = req_u32(gguf, "stt.whisper.decoder.n_heads")?;
        let dec_ffn_dim = req_u32(gguf, "stt.whisper.decoder.ffn_dim")?;
        let dec_max_target_positions = req_u32(gguf, "stt.whisper.decoder.max_target_positions")?;
        let dec_vocab_size = req_u32(gguf, "stt.whisper.decoder.vocab_size")?;
        let dec_act = req_str(gguf, "stt.whisper.decoder.activation")?;
        let dec_tie = gguf
            .get_bool("stt.whisper.decoder.tie_word_embeddings")
            .unwrap_or(true);
        let dec_scale = gguf
            .get_bool("stt.whisper.decoder.scale_embedding")
            .unwrap_or(false);

        let decoder_start_token_id = req_u32(gguf, "stt.whisper.decoder_start_token_id")? as i32;
        let no_timestamps_token_id = req_u32(gguf, "stt.whisper.no_timestamps_token_id")? as i32;
        let transcribe_token_id = opt_i32_kv(gguf, "stt.whisper.transcribe_token_id");
        let translate_token_id = opt_i32_kv(gguf, "stt.whisper.translate_token_id");
        let prev_sot_token_id = opt_i32_kv(gguf, "stt.whisper.prev_sot_token_id");
        let suppress_tokens = opt_i32_array(gguf, "stt.whisper.suppress_tokens");
        let begin_suppress_tokens = opt_i32_array(gguf, "stt.whisper.begin_suppress_tokens");

        let fe_type = req_str(gguf, "stt.frontend.type")?;
        let fe_num_mels = req_u32(gguf, "stt.frontend.num_mels")?;
        let fe_sample_rate = req_u32(gguf, "stt.frontend.sample_rate")?;
        let fe_n_fft = req_u32(gguf, "stt.frontend.n_fft")?;
        let fe_win_length = req_u32(gguf, "stt.frontend.win_length")?;
        let fe_hop_length = req_u32(gguf, "stt.frontend.hop_length")?;
        let fe_window = req_str(gguf, "stt.frontend.window")?;
        let fe_normalize = req_str(gguf, "stt.frontend.normalize")?;
        let fe_dither = gguf.get_f32("stt.frontend.dither").unwrap_or(0.0);
        let fe_pre_emphasis = gguf.get_f32("stt.frontend.pre_emphasis").unwrap_or(0.0);
        let fe_f_min = gguf.get_f32("stt.frontend.f_min").unwrap_or(0.0);
        let fe_f_max = gguf.get_f32("stt.frontend.f_max").unwrap_or(8000.0);
        let fe_pad_mode = gguf.get_str("stt.frontend.pad_mode").unwrap_or("reflect");
        let fe_center = gguf.get_bool("stt.frontend.center").unwrap_or(true);
        let fe_mel_norm = gguf.get_str("stt.frontend.mel_norm").unwrap_or("slaney");
        let fe_n_samples = gguf.get_u32("stt.frontend.n_samples").unwrap_or(480_000) as usize;
        let fe_nb_max_frames = gguf.get_u32("stt.frontend.nb_max_frames").unwrap_or(3000) as usize;

        // Capabilities: multilingual defaults overridden by GGUF KV.
        let cap_lang_detect = gguf.get_bool("stt.capability.lang_detect").unwrap_or(true);
        let cap_translate = gguf.get_bool("stt.capability.translate").unwrap_or(true);
        let cap_timestamps = gguf.get_bool("stt.capability.timestamps").unwrap_or(true);

        // Cross-field validation (mirrors weights.cpp).
        if enc_n_layers == 0
            || enc_d_model == 0
            || enc_n_heads == 0
            || enc_ffn_dim == 0
            || enc_num_mel_bins == 0
            || enc_max_source_positions == 0
            || enc_d_model % enc_n_heads != 0
        {
            return Err(SessionError::Other("whisper: invalid encoder hparams".into()));
        }
        if dec_n_layers == 0
            || dec_d_model == 0
            || dec_n_heads == 0
            || dec_ffn_dim == 0
            || dec_max_target_positions == 0
            || dec_vocab_size == 0
            || dec_d_model % dec_n_heads != 0
        {
            return Err(SessionError::Other("whisper: invalid decoder hparams".into()));
        }
        if enc_d_model != dec_d_model {
            return Err(SessionError::Other(
                "whisper: encoder d_model != decoder d_model".into(),
            ));
        }
        if enc_act != "gelu" || dec_act != "gelu" {
            return Err(SessionError::Other(
                "whisper: only gelu activation is supported".into(),
            ));
        }
        if !dec_tie || dec_scale {
            return Err(SessionError::Other(
                "whisper: unsupported tie_word_embeddings/scale_embedding".into(),
            ));
        }
        if fe_num_mels != enc_num_mel_bins
            || fe_type != "mel"
            || fe_win_length != fe_n_fft
            || (fe_window != "hann" && fe_window != "hann_periodic")
            || fe_normalize != "whisper_logmel"
            || fe_mel_norm != "slaney"
            || fe_pad_mode != "reflect"
            || !fe_center
            || fe_dither != 0.0
        {
            return Err(SessionError::Other("whisper: unsupported frontend config".into()));
        }

        Ok(WhisperHParams {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_ffn_dim,
            enc_num_mel_bins,
            enc_max_source_positions,
            dec_n_layers,
            dec_d_model,
            dec_n_heads,
            dec_ffn_dim,
            dec_max_target_positions,
            dec_vocab_size,
            decoder_start_token_id,
            no_timestamps_token_id,
            transcribe_token_id,
            translate_token_id,
            prev_sot_token_id,
            suppress_tokens,
            begin_suppress_tokens,
            fe_num_mels,
            fe_sample_rate,
            fe_n_fft,
            fe_win_length,
            fe_hop_length,
            fe_pre_emphasis,
            fe_f_min,
            fe_f_max,
            fe_n_samples,
            fe_nb_max_frames,
            cap_lang_detect,
            cap_translate,
            cap_timestamps,
        })
    }
}

// ---- Weights ----------------------------------------------------------------

struct Linear<B: Backend> {
    inner: crate::fast_linear::FastLinear<B>,
}

impl<B: Backend> Linear<B> {
    #[inline]
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.inner.forward(x)
    }
}

struct LayerNormW<B: Backend> {
    w: Tensor<B, 1>,
    b: Tensor<B, 1>,
}

impl<B: Backend> LayerNormW<B> {
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let (var, mean) = x.clone().var_mean_bias(1);
        let norm = (x - mean) / (var + K_LN_EPS).sqrt();
        norm * self.w.clone().unsqueeze::<2>() + self.b.clone().unsqueeze::<2>()
    }
}

struct EncBlock<B: Backend> {
    norm_attn: LayerNormW<B>,
    attn_q: Linear<B>,
    attn_k: Linear<B>,
    attn_v: Linear<B>,
    attn_out: Linear<B>,
    norm_ffn: LayerNormW<B>,
    ffn_fc1: Linear<B>,
    ffn_fc2: Linear<B>,
}

struct DecBlock<B: Backend> {
    norm_self: LayerNormW<B>,
    self_q: Linear<B>,
    self_k: Linear<B>,
    self_v: Linear<B>,
    self_out: Linear<B>,
    norm_cross: LayerNormW<B>,
    cross_q: Linear<B>,
    cross_k: Linear<B>,
    cross_v: Linear<B>,
    cross_out: Linear<B>,
    norm_ffn: LayerNormW<B>,
    ffn_fc1: Linear<B>,
    ffn_fc2: Linear<B>,
}

/// The decoder's token table: in place from an F16 GGUF on the host, else
/// a dequantized tensor.
pub(crate) enum TokenEmbd<D: Backend> {
    Host(crate::fast_linear::EmbeddingTable),
    Tensor(Tensor<D, 2>),
}

impl<D: Backend> TokenEmbd<D> {
    /// Rows `ids` as `[ids.len(), d_model]` (exact: f16 widens to f32 exactly).
    fn lookup(&self, ids: &[i32], device: &D::Device) -> Tensor<D, 2> {
        match self {
            Self::Host(t) => {
                let mut rows = Vec::new();
                for &id in ids {
                    t.row_into(id as usize, &mut rows);
                }
                let d = rows.len() / ids.len().max(1);
                Tensor::from_data(TensorData::new(rows, [ids.len(), d]), device)
            }
            Self::Tensor(t) => {
                let idx = Tensor::<D, 1, Int>::from_data(TensorData::new(ids.to_vec(), [ids.len()]), device);
                t.clone().select(0, idx)
            }
        }
    }
}

/// Encoder weights live on `B`; decoder weights on `D` (the host backend in
/// practice, see [`crate::to_backend`]).
struct WhisperWeights<B: Backend, D: Backend> {
    // Encoder stem
    conv0_w: Tensor<B, 3>, // [d_model, n_mels, 3]
    conv0_b: Tensor<B, 1>, // [d_model]
    conv1_w: Tensor<B, 3>, // [d_model, d_model, 3]
    conv1_b: Tensor<B, 1>, // [d_model]
    // Encoder top + blocks
    enc_pos_emb: Tensor<B, 2>, // [max_source_positions, d_model]
    enc_blocks: Vec<EncBlock<B>>,
    enc_final_norm: LayerNormW<B>,
    // Decoder top + blocks
    dec_token_embd: TokenEmbd<D>,   // [vocab_size, d_model]
    dec_token_embd_t: crate::fast_linear::FastLinear<D>, // [d_model, vocab_size] (tied lm_head)
    dec_pos_emb: Tensor<D, 2>,      // [max_target_positions, d_model]
    dec_blocks: Vec<DecBlock<D>>,
    dec_final_norm: LayerNormW<D>,
}

fn load_1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    len: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != len {
        return Err(SessionError::Other(format!(
            "whisper: tensor {name} len {} != expected {len}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [len]), device))
}

fn load_2d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != rows * cols {
        return Err(SessionError::Other(format!(
            "whisper: tensor {name} len {} != expected {}x{}",
            data.len(),
            rows,
            cols
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [rows, cols]), device))
}

fn load_3d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    d0: usize,
    d1: usize,
    d2: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != d0 * d1 * d2 {
        return Err(SessionError::Other(format!(
            "whisper: tensor {name} len {} != expected {}x{}x{}",
            data.len(),
            d0,
            d1,
            d2
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [d0, d1, d2]), device))
}

fn load_linear<B: Backend>(
    gguf: &GgufFile,
    w_name: &str,
    b_name: Option<&str>,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<Linear<B>, SessionError> {
    Ok(Linear {
        inner: crate::fast_linear::FastLinear::load(gguf, w_name, b_name, in_dim, out_dim, device)?,
    })
}

fn load_ln<B: Backend>(
    gguf: &GgufFile,
    w_name: &str,
    b_name: &str,
    dim: usize,
    device: &B::Device,
) -> Result<LayerNormW<B>, SessionError> {
    Ok(LayerNormW {
        w: load_1d::<B>(gguf, w_name, dim, device)?,
        b: load_1d::<B>(gguf, b_name, dim, device)?,
    })
}

impl<B: Backend, D: Backend> WhisperWeights<B, D> {
    fn load(
        gguf: &GgufFile,
        hp: &WhisperHParams,
        device: &B::Device,
        dec_device: &D::Device,
    ) -> Result<Self, SessionError> {
        let d = hp.enc_d_model;
        let n_mel = hp.enc_num_mel_bins;
        let enc_ff = hp.enc_ffn_dim;
        let src_pos = hp.enc_max_source_positions;
        let dec_ff = hp.dec_ffn_dim;
        let tgt_pos = hp.dec_max_target_positions;
        let vocab = hp.dec_vocab_size;

        let conv0_w = load_3d::<B>(gguf, "enc.conv.0.weight", d, n_mel, 3, device)?;
        let conv0_b = load_1d::<B>(gguf, "enc.conv.0.bias", d, device)?;
        let conv1_w = load_3d::<B>(gguf, "enc.conv.1.weight", d, d, 3, device)?;
        let conv1_b = load_1d::<B>(gguf, "enc.conv.1.bias", d, device)?;

        let enc_pos_emb = load_2d::<B>(gguf, "enc.pos_emb.weight", src_pos, d, device)?;
        let enc_final_norm = load_ln::<B>(gguf, "enc.final_norm.weight", "enc.final_norm.bias", d, device)?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn: load_ln::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.norm_attn.weight"),
                    &format!("enc.blocks.{i}.norm_attn.bias"),
                    d,
                    device,
                )?,
                attn_q: load_linear::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.attn.q.weight"),
                    Some(&format!("enc.blocks.{i}.attn.q.bias")),
                    d,
                    d,
                    device,
                )?,
                attn_k: load_linear::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.attn.k.weight"),
                    None,
                    d,
                    d,
                    device,
                )?,
                attn_v: load_linear::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.attn.v.weight"),
                    Some(&format!("enc.blocks.{i}.attn.v.bias")),
                    d,
                    d,
                    device,
                )?,
                attn_out: load_linear::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.attn.out.weight"),
                    Some(&format!("enc.blocks.{i}.attn.out.bias")),
                    d,
                    d,
                    device,
                )?,
                norm_ffn: load_ln::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.norm_ffn.weight"),
                    &format!("enc.blocks.{i}.norm_ffn.bias"),
                    d,
                    device,
                )?,
                ffn_fc1: load_linear::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.ffn.fc1.weight"),
                    Some(&format!("enc.blocks.{i}.ffn.fc1.bias")),
                    d,
                    enc_ff,
                    device,
                )?,
                ffn_fc2: load_linear::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.ffn.fc2.weight"),
                    Some(&format!("enc.blocks.{i}.ffn.fc2.bias")),
                    enc_ff,
                    d,
                    device,
                )?,
            });
        }

        // An F16 table is read in place for both the lookup and the tied
        // head (no f32 copy of vocab x d, no re-encoding to f16); other
        // storage types keep the dequantized path and its numerics.
        let f16_embd = gguf.tensor("dec.token_embd.weight").is_some_and(|t| t.dtype == transcribe_core::gguf::GgmlType::F16);
        let (dec_token_embd, dec_token_embd_t) = if f16_embd && crate::fast_linear::is_cpu_backend::<D>() {
            (
                TokenEmbd::Host(crate::fast_linear::EmbeddingTable::load(gguf, "dec.token_embd.weight", d, vocab)?),
                crate::fast_linear::FastLinear::load(gguf, "dec.token_embd.weight", None, d, vocab, dec_device)?,
            )
        } else {
            let emb_raw = gguf.load_f32("dec.token_embd.weight")?;
            if emb_raw.len() != vocab * d {
                return Err(SessionError::Other(format!(
                    "whisper: tensor dec.token_embd.weight len {} != expected {vocab}x{d}",
                    emb_raw.len()
                )));
            }
            let head = crate::fast_linear::FastLinear::from_row_major(&emb_raw, None, d, vocab, dec_device);
            (TokenEmbd::Tensor(Tensor::from_data(TensorData::new(emb_raw, [vocab, d]), dec_device)), head)
        };
        let dec_pos_emb = load_2d::<D>(gguf, "dec.pos_emb.weight", tgt_pos, d, dec_device)?;
        let dec_final_norm = load_ln::<D>(gguf, "dec.final_norm.weight", "dec.final_norm.bias", d, dec_device)?;

        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(DecBlock {
                norm_self: load_ln::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.norm_self.weight"),
                    &format!("dec.blocks.{i}.norm_self.bias"),
                    d,
                    dec_device,
                )?,
                self_q: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.self_attn.q.weight"),
                    Some(&format!("dec.blocks.{i}.self_attn.q.bias")),
                    d,
                    d,
                    dec_device,
                )?,
                self_k: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.self_attn.k.weight"),
                    None,
                    d,
                    d,
                    dec_device,
                )?,
                self_v: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.self_attn.v.weight"),
                    Some(&format!("dec.blocks.{i}.self_attn.v.bias")),
                    d,
                    d,
                    dec_device,
                )?,
                self_out: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.self_attn.out.weight"),
                    Some(&format!("dec.blocks.{i}.self_attn.out.bias")),
                    d,
                    d,
                    dec_device,
                )?,
                norm_cross: load_ln::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.norm_cross.weight"),
                    &format!("dec.blocks.{i}.norm_cross.bias"),
                    d,
                    dec_device,
                )?,
                cross_q: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.cross_attn.q.weight"),
                    Some(&format!("dec.blocks.{i}.cross_attn.q.bias")),
                    d,
                    d,
                    dec_device,
                )?,
                cross_k: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.cross_attn.k.weight"),
                    None,
                    d,
                    d,
                    dec_device,
                )?,
                cross_v: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.cross_attn.v.weight"),
                    Some(&format!("dec.blocks.{i}.cross_attn.v.bias")),
                    d,
                    d,
                    dec_device,
                )?,
                cross_out: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.cross_attn.out.weight"),
                    Some(&format!("dec.blocks.{i}.cross_attn.out.bias")),
                    d,
                    d,
                    dec_device,
                )?,
                norm_ffn: load_ln::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.norm_ffn.weight"),
                    &format!("dec.blocks.{i}.norm_ffn.bias"),
                    d,
                    dec_device,
                )?,
                ffn_fc1: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.ffn.fc1.weight"),
                    Some(&format!("dec.blocks.{i}.ffn.fc1.bias")),
                    d,
                    dec_ff,
                    dec_device,
                )?,
                ffn_fc2: load_linear::<D>(
                    gguf,
                    &format!("dec.blocks.{i}.ffn.fc2.weight"),
                    Some(&format!("dec.blocks.{i}.ffn.fc2.bias")),
                    dec_ff,
                    d,
                    dec_device,
                )?,
            });
        }

        Ok(WhisperWeights {
            conv0_w,
            conv0_b,
            conv1_w,
            conv1_b,
            enc_pos_emb,
            enc_blocks,
            enc_final_norm,
            dec_token_embd,
            dec_token_embd_t,
            dec_pos_emb,
            dec_blocks,
            dec_final_norm,
        })
    }
}

// ---- Encoder / Decoder forward ----------------------------------------------

fn mha_attend<B: Backend>(
    q: Tensor<B, 3>, // [n_heads, T_q, head_dim]
    k: Tensor<B, 3>, // [n_heads, T_k, head_dim]
    v: Tensor<B, 3>, // [n_heads, T_k, head_dim]
    mask: Option<Tensor<B, 3>>, // [1, T_q, T_k] additive
    head_dim: usize,
) -> Tensor<B, 2> {
    let [n_heads, t_q, _] = q.dims();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let Some(mask) = mask else {
        return crate::fast_ops::attention_heads(q, k, v, scale);
    };
    let scores = q.mm_scaled(k.swap_dims(1, 2), scale) + mask;
    let attn = softmax(scores, 2);
    let out = attn.mm(v); // [n_heads, T_q, head_dim]
    out.swap_dims(0, 1).reshape([t_q, n_heads * head_dim])
}

/// Unmasked attention on `[T, n_heads * head_dim]` rows (the projections'
/// layout): what [`mha_attend`] computes without a mask on the split heads,
/// minus the split and the copy back.
fn attend_rows<B: Backend>(q: Tensor<B, 2>, k: Tensor<B, 2>, v: Tensor<B, 2>, n_heads: usize, head_dim: usize) -> Tensor<B, 2> {
    crate::fast_ops::attention(q, k, v, n_heads, 1.0 / (head_dim as f32).sqrt())
}

fn split_heads<B: Backend>(x: Tensor<B, 2>, n_heads: usize, head_dim: usize) -> Tensor<B, 3> {
    let [t, _] = x.dims();
    x.reshape([t, n_heads, head_dim]).swap_dims(0, 1)
}

fn encode_mel<B: Backend, D: Backend>(
    w: &WhisperWeights<B, D>,
    hp: &WhisperHParams,
    mel: Tensor<B, 3>, // [1, n_mels, T]
) -> Tensor<B, 2> {
    transcribe_core::timing::encode(|| {
        let x = conv1d(
            mel,
            w.conv0_w.clone(),
            Some(w.conv0_b.clone()),
            ConvOptions::new([1], [1], [1], 1),
        );
        let x = gelu(x);
        let x = conv1d(
            x,
            w.conv1_w.clone(),
            Some(w.conv1_b.clone()),
            ConvOptions::new([2], [1], [1], 1),
        );
        let x = gelu(x);
        // [1, d_model, T_enc] -> [T_enc, d_model]
        let [_, d_model, t_enc] = x.dims();
        let x = x.reshape([d_model, t_enc]).swap_dims(0, 1);

        let pos = if t_enc == hp.enc_max_source_positions {
            w.enc_pos_emb.clone()
        } else {
            w.enc_pos_emb.clone().slice([0..t_enc, 0..d_model])
        };
        let mut x = x + pos;

        let n_heads = hp.enc_n_heads;
        let head_dim = d_model / n_heads;
        for b in &w.enc_blocks {
            let h = b.norm_attn.forward(x.clone());
            let q = split_heads(b.attn_q.forward(h.clone()), n_heads, head_dim);
            let k = split_heads(b.attn_k.forward(h.clone()), n_heads, head_dim);
            let v = split_heads(b.attn_v.forward(h), n_heads, head_dim);
            let attn = b.attn_out.forward(mha_attend(q, k, v, None, head_dim));
            x = x + attn;

            let h = b.norm_ffn.forward(x.clone());
            let ffn = b.ffn_fc2.forward(gelu(b.ffn_fc1.forward(h)));
            x = x + ffn;
        }
        w.enc_final_norm.forward(x)
    })
}

/// Cross-attention keys and values per layer, `[T_enc, d_model]` rows as the
/// projections produce them: the attention takes that layout directly, so
/// no per-step head split and copy back of `T_enc x d_model` per layer.
struct CrossKv<B: Backend> {
    layers: Vec<(Tensor<B, 2>, Tensor<B, 2>)>,
}

/// Self-attention cache per layer, `[n_past, d_model]` rows (appended per
/// step).
struct SelfKv<B: Backend> {
    layers: Vec<Option<(Tensor<B, 2>, Tensor<B, 2>)>>,
    n_past: usize,
}

impl<B: Backend> SelfKv<B> {
    fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| None).collect(),
            n_past: 0,
        }
    }
}

fn compute_cross_kv<B: Backend, D: Backend>(w: &WhisperWeights<B, D>, enc_out: &Tensor<D, 2>) -> CrossKv<D> {
    let layers = w
        .dec_blocks
        .iter()
        .map(|b| {
            (b.cross_k.forward(enc_out.clone()), b.cross_v.forward(enc_out.clone()))
        })
        .collect();
    CrossKv { layers }
}

fn causal_mask<B: Backend>(t_q: usize, device: &B::Device) -> Tensor<B, 3> {
    let mut data = vec![0.0f32; t_q * t_q];
    for q in 0..t_q {
        for k in (q + 1)..t_q {
            data[q * t_q + k] = -1e9;
        }
    }
    Tensor::from_data(TensorData::new(data, [1, t_q, t_q]), device)
}

/// Run decoder for `token_ids` starting at position `self_kv.n_past`.
/// Returns raw logits `[token_ids.len(), vocab_size]`.
fn decode_step<B: Backend, D: Backend>(
    w: &WhisperWeights<B, D>,
    hp: &WhisperHParams,
    cross_kv: &CrossKv<D>,
    self_kv: &mut SelfKv<D>,
    token_ids: &[i32],
    device: &D::Device,
) -> Tensor<D, 2> {
    let n_tokens = token_ids.len();
    let n_past = self_kv.n_past;
    let d_model = hp.dec_d_model;
    let n_heads = hp.dec_n_heads;
    let head_dim = d_model / n_heads;

    let tok_emb = w.dec_token_embd.lookup(token_ids, device);
    let pos_emb = w
        .dec_pos_emb
        .clone()
        .slice([n_past..(n_past + n_tokens), 0..d_model]);
    let mut x = tok_emb + pos_emb;

    let mask = if n_tokens > 1 {
        Some(causal_mask::<D>(n_tokens, device))
    } else {
        None
    };

    for (li, b) in w.dec_blocks.iter().enumerate() {
        // Self-attention
        let h = b.norm_self.forward(x.clone());
        let q = b.self_q.forward(h.clone());
        let k_new = b.self_k.forward(h.clone());
        let v_new = b.self_v.forward(h);
        let (k_all, v_all) = match self_kv.layers[li].take() {
            Some((k_prev, v_prev)) => (Tensor::cat(vec![k_prev, k_new], 0), Tensor::cat(vec![v_prev, v_new], 0)),
            None => (k_new, v_new),
        };
        let attn = match &mask {
            Some(m) => mha_attend(
                split_heads(q, n_heads, head_dim),
                split_heads(k_all.clone(), n_heads, head_dim),
                split_heads(v_all.clone(), n_heads, head_dim),
                Some(m.clone()),
                head_dim,
            ),
            None => attend_rows(q, k_all.clone(), v_all.clone(), n_heads, head_dim),
        };
        let self_out = b.self_out.forward(attn);
        self_kv.layers[li] = Some((k_all, v_all));
        x = x + self_out;

        // Cross-attention
        let h = b.norm_cross.forward(x.clone());
        let (ref ck, ref cv) = cross_kv.layers[li];
        let cross_out = b.cross_out.forward(attend_rows(b.cross_q.forward(h), ck.clone(), cv.clone(), n_heads, head_dim));
        x = x + cross_out;

        // FFN
        let h = b.norm_ffn.forward(x.clone());
        let ffn = b.ffn_fc2.forward(gelu(b.ffn_fc1.forward(h)));
        x = x + ffn;
    }

    self_kv.n_past += n_tokens;
    let x = w.dec_final_norm.forward(x);
    w.dec_token_embd_t.forward(x)
}

/// Lockstep single-token decoder step across `live.len()` sequences.
#[allow(clippy::too_many_arguments)]
fn decode_step_batch<B: Backend, D: Backend>(
    w: &WhisperWeights<B, D>,
    hp: &WhisperHParams,
    cross_kvs: &[CrossKv<D>],
    self_kvs: &mut [SelfKv<D>],
    live: &[usize],
    token_ids: &[i32],
    device: &D::Device,
) -> Tensor<D, 2> {
    let b_act = live.len();
    let d_model = hp.dec_d_model;
    let n_heads = hp.dec_n_heads;
    let head_dim = d_model / n_heads;

    let pos_ids: Vec<i32> = live.iter().map(|&s| self_kvs[s].n_past as i32).collect();
    let pos_idx = Tensor::<D, 1, Int>::from_data(TensorData::new(pos_ids, [b_act]), device);
    let tok_emb = w.dec_token_embd.lookup(token_ids, device);
    let pos_emb = w.dec_pos_emb.clone().select(0, pos_idx);
    let mut x = tok_emb + pos_emb;

    for (li, b) in w.dec_blocks.iter().enumerate() {
        // Self-attention (batched QKV/O, per-seq KV)
        let h = b.norm_self.forward(x.clone());
        let q_all = b.self_q.forward(h.clone());
        let k_all = b.self_k.forward(h.clone());
        let v_all = b.self_v.forward(h);
        let mut outs = Vec::with_capacity(b_act);
        for (bi, &s) in live.iter().enumerate() {
            let q = q_all.clone().slice([bi..bi + 1, 0..d_model]);
            let k_new = k_all.clone().slice([bi..bi + 1, 0..d_model]);
            let v_new = v_all.clone().slice([bi..bi + 1, 0..d_model]);
            let (k_cat, v_cat) = match self_kvs[s].layers[li].take() {
                Some((k_prev, v_prev)) => (Tensor::cat(vec![k_prev, k_new], 0), Tensor::cat(vec![v_prev, v_new], 0)),
                None => (k_new, v_new),
            };
            let o = attend_rows(q, k_cat.clone(), v_cat.clone(), n_heads, head_dim);
            self_kvs[s].layers[li] = Some((k_cat, v_cat));
            outs.push(o);
        }
        let self_out = b.self_out.forward(Tensor::cat(outs, 0));
        x = x + self_out;

        // Cross-attention (batched Q/O, per-seq cross KV)
        let h = b.norm_cross.forward(x.clone());
        let q_all = b.cross_q.forward(h);
        let mut outs = Vec::with_capacity(b_act);
        for (bi, &s) in live.iter().enumerate() {
            let q = q_all.clone().slice([bi..bi + 1, 0..d_model]);
            let (ref ck, ref cv) = cross_kvs[s].layers[li];
            outs.push(attend_rows(q, ck.clone(), cv.clone(), n_heads, head_dim));
        }
        let cross_out = b.cross_out.forward(Tensor::cat(outs, 0));
        x = x + cross_out;

        // FFN (fully batched)
        let h = b.norm_ffn.forward(x.clone());
        let ffn = b.ffn_fc2.forward(gelu(b.ffn_fc1.forward(h)));
        x = x + ffn;
    }

    for &s in live {
        self_kvs[s].n_past += 1;
    }
    let x = w.dec_final_norm.forward(x);
    w.dec_token_embd_t.forward(x)
}

// ---- Word-level timestamps (OpenAI Whisper cross-attention DTW) ------------

/// Official OpenAI Whisper alignment `(layer, head)` presets; falls back to
/// all heads in the upper half of decoder layers for custom architectures.
fn whisper_alignment_heads(hp: &WhisperHParams) -> Vec<(usize, usize)> {
    let raw: &[(usize, usize)] = match (hp.dec_n_layers, hp.dec_n_heads, hp.cap_lang_detect) {
        (4, 6, true) => &[(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
        (4, 6, false) => &[(1, 0), (2, 0), (2, 5), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)],
        (6, 8, true) => &[(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)],
        (6, 8, false) => &[(3, 3), (4, 7), (5, 1), (5, 5), (5, 7)],
        (12, 12, true) => &[(5, 3), (5, 9), (8, 0), (8, 4), (8, 7), (8, 8), (9, 0), (9, 7), (9, 9), (10, 5)],
        (12, 12, false) => &[
            (6, 6), (7, 0), (7, 3), (7, 8), (8, 2), (8, 5), (8, 7), (9, 0),
            (9, 4), (9, 8), (9, 10), (10, 0), (10, 1), (10, 2), (10, 3),
            (10, 6), (10, 11), (11, 2), (11, 4),
        ],
        (24, 16, true) => &[(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
        (24, 16, false) => &[
            (11, 4), (14, 1), (14, 12), (14, 14), (15, 4), (16, 0), (16, 4),
            (16, 9), (17, 12), (17, 14), (18, 7), (18, 10), (18, 15), (20, 0),
            (20, 3), (20, 9), (20, 14), (21, 12),
        ],
        (4, 20, true) => &[(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)],
        (32, 20, true) => &[
            (10, 12), (13, 17), (16, 11), (16, 12), (16, 13), (17, 15), (17, 16),
            (18, 4), (18, 11), (18, 19), (19, 11), (21, 2), (21, 3), (22, 3),
            (22, 9), (22, 12), (23, 5), (23, 7), (23, 13), (25, 5), (26, 1),
            (26, 12), (27, 15),
        ],
        _ => {
            let mut out = Vec::new();
            let start = hp.dec_n_layers / 2;
            for l in start..hp.dec_n_layers {
                for h in 0..hp.dec_n_heads {
                    out.push((l, h));
                }
            }
            return out;
        }
    };
    raw.iter()
        .copied()
        .filter(|&(l, h)| l < hp.dec_n_layers && h < hp.dec_n_heads)
        .collect()
}

/// Teacher-forced decoder pass collecting cross-attention weights for the
/// selected alignment heads over `[prompt_ids..., generated_ids...]`.
/// Returns one `[n_gen * n_audio_frames]` matrix per alignment head, where
/// row `k` is the attention distribution at the step that predicted `generated_ids[k]`.
fn collect_cross_attn_weights<B: Backend, D: Backend>(
    w: &WhisperWeights<B, D>,
    hp: &WhisperHParams,
    cross_kv: &CrossKv<D>,
    prompt_ids: &[i32],
    generated_ids: &[i32],
    n_audio_frames: usize,
    device: &D::Device,
) -> Vec<Vec<f32>> {
    let align_heads = whisper_alignment_heads(hp);
    if align_heads.is_empty() || generated_ids.is_empty() || prompt_ids.is_empty() || n_audio_frames == 0 {
        return Vec::new();
    }
    let max_layer = align_heads.iter().map(|&(l, _)| l).max().unwrap_or(0);
    let max_pos = hp.dec_max_target_positions;
    let mut full_ids = Vec::with_capacity((prompt_ids.len() + generated_ids.len()).min(max_pos));
    full_ids.extend_from_slice(prompt_ids);
    let rem = max_pos.saturating_sub(full_ids.len());
    let n_gen = generated_ids.len().min(rem);
    if n_gen == 0 {
        return Vec::new();
    }
    full_ids.extend_from_slice(&generated_ids[..n_gen]);
    let n_tokens = full_ids.len();
    let row_start = prompt_ids.len() - 1;

    let d_model = hp.dec_d_model;
    let n_heads = hp.dec_n_heads;
    let head_dim = d_model / n_heads;
    let scale = (head_dim as f32).powf(-0.5);

    let tok_emb = w.dec_token_embd.lookup(&full_ids, device);
    let pos_emb = w.dec_pos_emb.clone().slice([0..n_tokens, 0..d_model]);
    let mut x = tok_emb + pos_emb;
    let mask = if n_tokens > 1 {
        Some(causal_mask::<D>(n_tokens, device))
    } else {
        None
    };

    let mut collected: Vec<Vec<f32>> = Vec::with_capacity(align_heads.len());
    for (li, b) in w.dec_blocks.iter().enumerate() {
        if li > max_layer {
            break;
        }
        // Self-attention
        let h = b.norm_self.forward(x.clone());
        let q = split_heads(b.self_q.forward(h.clone()), n_heads, head_dim);
        let k = split_heads(b.self_k.forward(h.clone()), n_heads, head_dim);
        let v = split_heads(b.self_v.forward(h), n_heads, head_dim);
        let self_out = b.self_out.forward(mha_attend(q, k, v, mask.clone(), head_dim));
        x = x + self_out;

        // Cross-attention
        let h = b.norm_cross.forward(x.clone());
        let q = split_heads(b.cross_q.forward(h), n_heads, head_dim);
        let (ck, cv) = &cross_kv.layers[li];
        let (ck, cv) = (split_heads(ck.clone(), n_heads, head_dim), split_heads(cv.clone(), n_heads, head_dim));
        let layer_heads: Vec<usize> = align_heads
            .iter()
            .filter_map(|&(l, hh)| (l == li).then_some(hh))
            .collect();
        if layer_heads.is_empty() {
            let cross_out = b.cross_out.forward(mha_attend(q, ck.clone(), cv.clone(), None, head_dim));
            x = x + cross_out;
        } else {
            let t_enc = ck.dims()[1];
            let n_frames = n_audio_frames.min(t_enc);
            let scores = q.mm(ck.clone().swap_dims(1, 2)) * scale;
            let probs = softmax(scores, 2);
            let probs_host: Vec<f32> = crate::host_vec(&probs);
            for &hh in &layer_heads {
                let mut mat = Vec::with_capacity(n_gen * n_frames);
                let h_base = hh * n_tokens * t_enc;
                for k_idx in 0..n_gen {
                    let src_row = h_base + (row_start + k_idx) * t_enc;
                    mat.extend_from_slice(&probs_host[src_row..src_row + n_frames]);
                }
                collected.push(mat);
            }
            if li < max_layer {
                let ctx = probs.mm(cv.clone());
                let merged = ctx.swap_dims(0, 1).reshape([n_tokens, n_heads * head_dim]);
                x = x + b.cross_out.forward(merged);
            }
        }
        if li < max_layer {
            let h = b.norm_ffn.forward(x.clone());
            let ffn = b.ffn_fc2.forward(gelu(b.ffn_fc1.forward(h)));
            x = x + ffn;
        }
    }
    collected
}

fn median_filter_row(row: &[f32], width: usize) -> Vec<f32> {
    let n = row.len();
    if n == 0 || width <= 1 {
        return row.to_vec();
    }
    let half = width / 2;
    let mut buf = Vec::with_capacity(width);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        buf.clear();
        for d in 0..width {
            let idx = (i + d).saturating_sub(half).min(n - 1);
            buf.push(row[idx]);
        }
        buf.sort_unstable_by(|a, b| a.total_cmp(b));
        out.push(buf[buf.len() / 2]);
    }
    out
}

/// Classic DTW on a `[n_rows, n_cols]` cost matrix. Returns `(start_col, end_col_excl)`
/// for each row `0..n_rows`.
fn dtw_align_matrix(cost: &[f32], n_rows: usize, n_cols: usize) -> Vec<(usize, usize)> {
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }
    let stride = n_cols + 1;
    let mut dp = vec![f32::INFINITY; (n_rows + 1) * stride];
    let mut trace = vec![0u8; (n_rows + 1) * stride];
    dp[0] = 0.0;
    for i in 1..=n_rows {
        for j in 1..=n_cols {
            let c0 = dp[(i - 1) * stride + (j - 1)];
            let c1 = dp[(i - 1) * stride + j];
            let c2 = dp[i * stride + (j - 1)];
            let (best, dir) = if c0 <= c1 && c0 <= c2 {
                (c0, 0u8)
            } else if c1 <= c2 {
                (c1, 1u8)
            } else {
                (c2, 2u8)
            };
            dp[i * stride + j] = cost[(i - 1) * n_cols + (j - 1)] + best;
            trace[i * stride + j] = dir;
        }
    }
    let mut row_min = vec![usize::MAX; n_rows];
    let mut row_max = vec![0usize; n_rows];
    let mut i = n_rows;
    let mut j = n_cols;
    while i > 0 && j > 0 {
        let r = i - 1;
        let c = j - 1;
        if c < row_min[r] {
            row_min[r] = c;
        }
        if c + 1 > row_max[r] {
            row_max[r] = c + 1;
        }
        match trace[i * stride + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    row_min
        .into_iter()
        .zip(row_max)
        .map(|(lo, hi)| if lo == usize::MAX { (0, 1.min(n_cols)) } else { (lo, hi.max(lo + 1)) })
        .collect()
}

/// Compute word timestamps for a segment's text tokens using cross-attention DTW.
fn align_whisper_segment_words(
    head_mats: &[Vec<f32>],
    n_audio_frames: usize,
    text_token_indices: &[(usize, i32)],
    frame_lo: usize,
    frame_hi: usize,
    time_offset_s: f64,
    seg_start: f64,
    seg_end: f64,
    tok: &Tokenizer,
) -> Vec<Word> {
    let n_text = text_token_indices.len();
    let f_lo = frame_lo.min(n_audio_frames.saturating_sub(1));
    let f_hi = frame_hi.min(n_audio_frames).max(f_lo + 1);
    let n_cols = f_hi - f_lo;
    if head_mats.is_empty() || n_text == 0 || n_cols == 0 {
        return Vec::new();
    }
    let mut avg = vec![0.0f32; n_text * n_cols];
    let inv_heads = 1.0 / head_mats.len() as f32;
    for mat in head_mats {
        for (ri, &(gen_idx, _)) in text_token_indices.iter().enumerate() {
            let base = gen_idx * n_audio_frames;
            if base + f_hi > mat.len() {
                continue;
            }
            let slice = &mat[base + f_lo..base + f_hi];
            let mean = slice.iter().sum::<f32>() / n_cols as f32;
            let var = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n_cols as f32;
            let inv_std = 1.0 / (var + 1e-6).sqrt();
            let norm: Vec<f32> = slice.iter().map(|&v| (v - mean) * inv_std).collect();
            let filt = median_filter_row(&norm, 7);
            let dst = &mut avg[ri * n_cols..(ri + 1) * n_cols];
            for (d, f) in dst.iter_mut().zip(filt) {
                *d += f * inv_heads;
            }
        }
    }
    let cost: Vec<f32> = avg.into_iter().map(|v| -v).collect();
    let spans = dtw_align_matrix(&cost, n_text, n_cols);

    let mut words = Vec::new();
    let mut cur_word = String::new();
    let mut cur_start = seg_start;
    let mut cur_end = seg_start;
    for (&(_, tok_id), &(c0, c1)) in text_token_indices.iter().zip(&spans) {
        let piece = tok.decode(&[tok_id]);
        if piece.is_empty() {
            continue;
        }
        let t0 = (time_offset_s + (f_lo + c0) as f64 * 0.02).clamp(seg_start, seg_end);
        let t1 = (time_offset_s + (f_lo + c1) as f64 * 0.02).clamp(t0, seg_end);
        let starts_ws = piece.chars().next().is_some_and(char::is_whitespace);
        let trimmed = piece.trim();
        if starts_ws && !cur_word.is_empty() {
            words.push(Word {
                start: cur_start,
                end: cur_end,
                text: cur_word.trim().to_string(),
            });
            cur_word.clear();
        }
        if trimmed.is_empty() {
            continue;
        }
        if cur_word.is_empty() {
            cur_start = t0;
            cur_word.push_str(piece.trim_start());
        } else {
            cur_word.push_str(&piece);
        }
        cur_end = t1;
    }
    if !cur_word.trim().is_empty() {
        words.push(Word {
            start: cur_start,
            end: cur_end,
            text: cur_word.trim().to_string(),
        });
    }
    // Eliminate 1-frame (20 ms) boundary overlap from vertical DTW transitions.
    for i in 1..words.len() {
        if words[i].start < words[i - 1].end {
            words[i - 1].end = words[i].start.max(words[i - 1].start);
        }
    }
    words
}

// ---- Decoding rules & metrics (exact port of model.cpp) ---------------------

/// Exact port of `apply_whisper_timestamp_rules` in `model.cpp`.
fn apply_whisper_timestamp_rules(
    logits: &mut [f32],
    generated_ids: &[i32],
    want_segment_timestamps: bool,
    no_timestamps_token_id: i32,
    timestamp_begin: i32,
    vocab_size: usize,
    eos_id: i32,
    max_initial_timestamp_index: i32,
) {
    if !want_segment_timestamps {
        return;
    }
    let token_is_ts = |id: i32| id >= timestamp_begin && (id as usize) < vocab_size;

    if no_timestamps_token_id >= 0 && (no_timestamps_token_id as usize) < vocab_size {
        logits[no_timestamps_token_id as usize] = f32::NEG_INFINITY;
    }

    let last_ts = generated_ids.last().copied().map(token_is_ts).unwrap_or(false);
    let penult_ts = generated_ids.len() < 2
        || token_is_ts(generated_ids[generated_ids.len() - 2]);

    if last_ts {
        if penult_ts {
            for v in &mut logits[timestamp_begin as usize..vocab_size] {
                *v = f32::NEG_INFINITY;
            }
        } else {
            let mask_hi = (eos_id.max(0) as usize).min(vocab_size);
            for v in &mut logits[..mask_hi] {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    if let Some(last_ts_id) = generated_ids.iter().rev().copied().find(|&id| token_is_ts(id)) {
        let ts_low = if last_ts && !penult_ts {
            last_ts_id
        } else {
            last_ts_id + 1
        };
        let clamp_hi = (ts_low.max(0) as usize).min(vocab_size);
        if (timestamp_begin as usize) < clamp_hi {
            for v in &mut logits[timestamp_begin as usize..clamp_hi] {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    if generated_ids.is_empty() {
        let ts_beg = (timestamp_begin.max(0) as usize).min(vocab_size);
        for v in &mut logits[..ts_beg] {
            *v = f32::NEG_INFINITY;
        }
        if max_initial_timestamp_index >= 0 {
            let last_allowed = (timestamp_begin + max_initial_timestamp_index) as usize;
            if last_allowed + 1 < vocab_size {
                for v in &mut logits[(last_allowed + 1)..vocab_size] {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }

    let ts_beg = (timestamp_begin.max(0) as usize).min(vocab_size);
    let mut max_ts = f32::NEG_INFINITY;
    for &v in &logits[ts_beg..vocab_size] {
        if v > max_ts {
            max_ts = v;
        }
    }
    let mut ts_logsumexp = f32::NEG_INFINITY;
    if max_ts.is_finite() {
        let mut sum = 0.0f64;
        for &v in &logits[ts_beg..vocab_size] {
            if v.is_finite() {
                sum += ((v - max_ts) as f64).exp();
            }
        }
        if sum > 0.0 {
            ts_logsumexp = max_ts + (sum.ln() as f32);
        }
    }
    let mut max_text = f32::NEG_INFINITY;
    for &v in &logits[..ts_beg] {
        if v > max_text {
            max_text = v;
        }
    }
    if ts_logsumexp > max_text {
        for v in &mut logits[..ts_beg] {
            *v = f32::NEG_INFINITY;
        }
    }
}

struct WhisperSegmentResult {
    segments: Vec<Segment>,
    /// `(begin, end)` index range into `generated_ids` for each entry in `segments`.
    segment_token_ranges: Vec<(usize, usize)>,
    prev_chunk_segments: Vec<Vec<i32>>,
    segment_offset_frames: usize,
}

/// Exact port of `whisper_retrieve_segment` in `model.cpp` (HF `_retrieve_segment`).
fn whisper_retrieve_segment(
    generated_ids: &[i32],
    tok: &Tokenizer,
    time_offset_ms: i64,
    seek_num_frames: usize,
    want_segment_timestamps: bool,
    timestamp_begin: i32,
    vocab_size: usize,
) -> WhisperSegmentResult {
    let mut out = WhisperSegmentResult {
        segments: Vec::new(),
        segment_token_ranges: Vec::new(),
        prev_chunk_segments: Vec::new(),
        segment_offset_frames: seek_num_frames,
    };
    let token_is_ts = |id: i32| id >= timestamp_begin && (id as usize) < vocab_size;

    let decode_range = |begin: usize, end: usize| -> String {
        if begin >= end {
            return String::new();
        }
        let ids: Vec<i32> = generated_ids[begin..end]
            .iter()
            .copied()
            .filter(|&id| id >= 0 && id < 50257 && !token_is_ts(id))
            .collect();
        if ids.is_empty() {
            return String::new();
        }
        tok.decode(&ids).trim().to_string()
    };

    let gn = generated_ids.len();
    let mut slices = Vec::new();
    for i in 0..gn.saturating_sub(1) {
        if token_is_ts(generated_ids[i]) && token_is_ts(generated_ids[i + 1]) {
            slices.push(i + 1);
        }
    }
    let single_timestamp_ending =
        gn >= 2 && !token_is_ts(generated_ids[gn - 2]) && token_is_ts(generated_ids[gn - 1]);

    if !slices.is_empty() {
        if single_timestamp_ending {
            slices.push(gn);
        } else if let Some(last) = slices.last_mut() {
            *last += 1;
        }

        let mut last_slice = 0usize;
        for (k, &current_slice) in slices.iter().enumerate() {
            let is_last = k + 1 == slices.len();
            if current_slice <= last_slice {
                last_slice = current_slice;
                continue;
            }
            let first_tok = generated_ids[last_slice];
            if !token_is_ts(first_tok) {
                last_slice = current_slice;
                continue;
            }
            let end_token_idx = if !is_last || single_timestamp_ending {
                current_slice.saturating_sub(1)
            } else {
                current_slice.saturating_sub(2)
            };
            if end_token_idx < last_slice || end_token_idx >= gn {
                last_slice = current_slice;
                continue;
            }
            let last_tok = generated_ids[end_token_idx];
            if !token_is_ts(last_tok) {
                last_slice = current_slice;
                continue;
            }
            let start_ts_pos = (first_tok - timestamp_begin) as i64;
            let end_ts_pos = (last_tok - timestamp_begin) as i64;

            if want_segment_timestamps {
                let t0_ms = time_offset_ms + start_ts_pos * 20;
                let t1_ms = (time_offset_ms + end_ts_pos * 20).max(t0_ms);
                let text = decode_range(last_slice, current_slice);
                if !text.is_empty() {
                    out.segments.push(Segment {
                        start: t0_ms as f64 / 1000.0,
                        end: t1_ms as f64 / 1000.0,
                        text,
                        words: Vec::new(),
                        speaker: None,
                    });
                    out.segment_token_ranges.push((last_slice, current_slice));
                }
            }
            out.prev_chunk_segments
                .push(generated_ids[last_slice..current_slice].to_vec());
            last_slice = current_slice;
        }

        if single_timestamp_ending {
            out.segment_offset_frames = seek_num_frames;
        } else if last_slice >= 2
            && last_slice - 2 < gn
            && token_is_ts(generated_ids[last_slice - 2])
        {
            let last_ts_pos = (generated_ids[last_slice - 2] - timestamp_begin) as usize;
            out.segment_offset_frames = last_ts_pos * 2;
        }
    } else {
        let mut last_ts_pos = (seek_num_frames / 2) as i64;
        for &id in generated_ids.iter().rev() {
            if token_is_ts(id) && id != timestamp_begin {
                last_ts_pos = (id - timestamp_begin) as i64;
                break;
            }
        }
        if want_segment_timestamps && gn > 0 {
            let t0_ms = time_offset_ms;
            let t1_ms = time_offset_ms + last_ts_pos * 20;
            let text = decode_range(0, gn);
            if !text.is_empty() {
                out.segments.push(Segment {
                    start: t0_ms as f64 / 1000.0,
                    end: t1_ms as f64 / 1000.0,
                    text,
                    words: Vec::new(),
                    speaker: None,
                });
                out.segment_token_ranges.push((0, gn));
            }
        }
        if gn > 0 {
            out.prev_chunk_segments.push(generated_ids.to_vec());
        }
        out.segment_offset_frames = seek_num_frames;
    }

    out
}

/// Simple xorshift64 PRNG for temperature > 0 sampling.
struct SimpleRng(u64);

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

fn sample_argmax_and_logprob(logits: &[f32]) -> (i32, f32) {
    let mut best_id = 0usize;
    let mut best_l = logits[0];
    let mut max_l = if best_l.is_finite() { best_l } else { f32::NEG_INFINITY };
    for (i, &l) in logits.iter().enumerate().skip(1) {
        if l > best_l {
            best_l = l;
            best_id = i;
        }
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    let lp = if !max_l.is_finite() {
        f32::NEG_INFINITY
    } else {
        let mut sum_exp = 0.0f64;
        for &l in logits {
            if l.is_finite() {
                sum_exp += ((l - max_l) as f64).exp();
            }
        }
        if sum_exp <= 0.0 {
            f32::NEG_INFINITY
        } else {
            best_l - (max_l + sum_exp.ln() as f32)
        }
    };
    (best_id as i32, lp)
}

fn sample_with_temperature(logits: &[f32], temperature: f32, rng: &mut SimpleRng) -> (i32, f32) {
    if temperature <= 0.0 {
        return sample_argmax_and_logprob(logits);
    }
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return (0, f32::NEG_INFINITY);
    }
    let mut probs = vec![0.0f64; logits.len()];
    let mut sum = 0.0f64;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() {
            let p = (((l - max_l) / temperature) as f64).exp();
            probs[i] = p;
            sum += p;
        }
    }
    let chosen = if sum <= 0.0 {
        sample_argmax_and_logprob(logits).0 as usize
    } else {
        let r = rng.next_f64() * sum;
        let mut acc = 0.0f64;
        let mut idx = logits.len() - 1;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if r < acc {
                idx = i;
                break;
            }
        }
        idx
    };
    // HF logprob_of_token_hf: log_softmax(logits * T)[chosen]
    let mut max_s = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() {
            let s = l * temperature;
            if s > max_s {
                max_s = s;
            }
        }
    }
    let lp = if !max_s.is_finite() || !logits[chosen].is_finite() {
        f32::NEG_INFINITY
    } else {
        let mut sum_s = 0.0f64;
        for &l in logits {
            if l.is_finite() {
                sum_s += ((l * temperature - max_s) as f64).exp();
            }
        }
        logits[chosen] * temperature - (max_s + sum_s.ln() as f32)
    };
    (chosen as i32, lp)
}

/// Pure-Rust LZ77 compression ratio estimator over token-id little-endian bytes
/// (approximates HF's zlib compression ratio without external zlib deps).
fn compute_compression_ratio(tokens: &[i32], vocab_size: usize) -> f32 {
    if tokens.is_empty() {
        return 0.0;
    }
    let bytes_per_token = if vocab_size > 1 {
        ((vocab_size as f64).log2() / 8.0).floor() as usize + 1
    } else {
        1
    };
    let mut raw = Vec::with_capacity(tokens.len() * bytes_per_token);
    for &t in tokens {
        let v = t as u32;
        for b in 0..bytes_per_token {
            raw.push(((v >> (8 * b)) & 0xFF) as u8);
        }
    }
    let n = raw.len();
    let mut i = 0usize;
    let mut compressed_bytes = 10usize;
    while i < n {
        let win_start = i.saturating_sub(256);
        let mut best_len = 0usize;
        for j in win_start..i {
            let mut l = 0usize;
            while i + l < n && l < 64 && raw[j + l] == raw[i + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
            }
        }
        if best_len >= 3 {
            compressed_bytes += 2;
            i += best_len;
        } else {
            compressed_bytes += 1;
            i += 1;
        }
    }
    n as f32 / compressed_bytes.max(1) as f32
}

fn softmax_prob_at(logits: &[f32], id: usize) -> f32 {
    if id >= logits.len() {
        return 0.0;
    }
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() || !logits[id].is_finite() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &l in logits {
        if l.is_finite() {
            sum += ((l - max_l) as f64).exp();
        }
    }
    if sum <= 0.0 {
        0.0
    } else {
        (((logits[id] - max_l) as f64).exp() / sum) as f32
    }
}

// ---- Public Whisper Session -------------------------------------------------

pub struct Whisper<B: Backend> {
    hp: WhisperHParams,
    weights: WhisperWeights<B, Cpu>,
    dec_device: <Cpu as Backend>::Device,
    mel: MelFrontend,
    tok: Tokenizer,
    lang_codes: Vec<String>,
    lang_token_ids: Vec<i32>,
    device: B::Device,
    last_chunk_traces: Vec<transcribe_core::session::WhisperChunkTrace>,
}

impl<B: Backend> Whisper<B> {
    /// Everything but the weights: hyper-parameters, mel frontend, tokenizer
    /// and the language table (codes and their token ids).
    #[allow(clippy::type_complexity)]
    fn load_parts(gguf: &GgufFile) -> Result<(WhisperHParams, MelFrontend, Tokenizer, Vec<String>, Vec<i32>), SessionError> {
        let hp = WhisperHParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;

        // Language table from `general.languages`.
        let mut lang_codes = Vec::new();
        let mut lang_token_ids = Vec::new();
        if let Some(langs) = gguf.get_string_array("general.languages") {
            for code in langs {
                if code.is_empty() {
                    continue;
                }
                lang_codes.push(code.to_string());
                if hp.cap_lang_detect {
                    let piece = format!("<|{code}|>");
                    let id = tok.find(&piece).ok_or_else(|| {
                        SessionError::Other(format!(
                            "whisper: language '{code}' missing token '{piece}'"
                        ))
                    })?;
                    lang_token_ids.push(id);
                }
            }
        }

        // Mel frontend using baked GGUF filterbank if present.
        let fb = gguf.load_f32("frontend.mel_filterbank").unwrap_or_default();
        let mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
            pad_mode: PadMode::Reflect,
            window_type: WindowType::HannPeriodic,
            normalize: NormalizeMode::PerUtterance,
            filterbank: fb,
            ..MelConfig::default()
        };
        Ok((hp, MelFrontend::new(mel_cfg), tok, lang_codes, lang_token_ids))
    }

    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let (hp, mel, tok, lang_codes, lang_token_ids) = Self::load_parts(gguf)?;
        let dec_device = <Cpu as Backend>::Device::default();
        let weights = WhisperWeights::load(gguf, &hp, device, &dec_device)?;

        Ok(Whisper {
            hp,
            weights,
            dec_device,
            mel,
            tok,
            lang_codes,
            lang_token_ids,
            device: device.clone(),
            last_chunk_traces: Vec::new(),
        })
    }

    fn encode_prompt_text(&self, text: &str, eos_id: i32) -> Result<Vec<i32>, SessionError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let prefixed = format!(" {trimmed}");
        // Reject literal `<|...|>` special tokens in user prompt (HF parity).
        let bytes = prefixed.as_bytes();
        let mut i = 0;
        while i + 1 < bytes.len() {
            if bytes[i] == b'<' && bytes[i + 1] == b'|' {
                if let Some(rel_end) = prefixed[i + 2..].find("|>") {
                    let close = i + 2 + rel_end + 2;
                    let piece = &prefixed[i..close];
                    if let Some(id) = self.tok.find(piece) {
                        if id >= eos_id {
                            return Err(SessionError::Other(format!(
                                "whisper: prompt contains disallowed special token '{piece}'"
                            )));
                        }
                    }
                    i = close;
                    continue;
                }
            }
            i += 1;
        }
        let ids = self.tok.encode(&prefixed)?;
        if ids.iter().any(|&id| id >= eos_id) {
            return Err(SessionError::Other(
                "whisper: prompt encoded a disallowed special token".into(),
            ));
        }
        Ok(ids)
    }
}

impl<B: Backend> Session for Whisper<B> {
    fn arch(&self) -> &'static str {
        "whisper"
    }

    fn whisper_chunk_traces(&self) -> &[transcribe_core::session::WhisperChunkTrace] {
        &self.last_chunk_traces
    }

    fn supports(&self, feature: Feature) -> bool {
        match feature {
            Feature::Timestamps => self.hp.cap_timestamps,
            Feature::Prompting | Feature::Vocabulary | Feature::Prefix => true,
            Feature::Pnc | Feature::Itn | Feature::Diarization | Feature::Streaming | Feature::Instruct => false,
        }
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }

        let t0 = Instant::now();
        let mut total_generated_tokens = 0usize;

        let n_mels = self.hp.enc_num_mel_bins;
        let n_mel_frames_per_chunk = self.hp.fe_nb_max_frames.max(3000);
        let n_samples_per_chunk = params
            .pad_to_seconds
            .map(|s| (s * self.hp.fe_sample_rate as f32).round() as usize)
            .unwrap_or(self.hp.fe_n_samples)
            .max(1);
        let is_short_form = audio.len() <= n_samples_per_chunk;

        let mel_res = if is_short_form {
            let mut pcm = vec![0.0f32; n_samples_per_chunk];
            pcm[..audio.len()].copy_from_slice(audio);
            self.mel.compute(&pcm, None)
        } else {
            self.mel.compute(audio, None)
        };
        let total_mel_frames = mel_res.n_frames;
        if total_mel_frames == 0 || mel_res.n_mels != n_mels {
            return Err(SessionError::Other("whisper: empty or invalid mel spectrogram".into()));
        }

        let n_ctx_decoder = self.hp.dec_max_target_positions;
        let vocab_size = self.hp.dec_vocab_size;
        let eos_id = if self.tok.eos_id >= 0 {
            self.tok.eos_id
        } else {
            50257
        };
        let timestamp_begin = self.hp.no_timestamps_token_id + 1;
        let max_new_tokens = params.max_tokens.unwrap_or(K_MAX_NEW_TOKENS);
        // A transcript prefix turns AUTO timestamps off: the timestamp rules
        // would force an initial timestamp near 0 s while the prefix's speech
        // is still playing, which derails the continuation.
        let has_prefix = params.prefix.as_deref().is_some_and(|p| !p.trim().is_empty());
        if has_prefix && matches!(params.timestamps, TimestampKind::Segment | TimestampKind::Word) {
            return Err(SessionError::Unsupported("whisper: a transcript prefix cannot be combined with timestamps".into()));
        }
        let want_word_timestamps = matches!(params.timestamps, TimestampKind::Word | TimestampKind::Token);
        let want_token_rows = params.timestamps == TimestampKind::Token;
        let want_segment_timestamps = (params.timestamps == TimestampKind::Auto && !has_prefix)
            || params.timestamps == TimestampKind::Segment
            || want_word_timestamps;
        let is_multilingual = self.hp.cap_lang_detect;

        let task_token = if is_multilingual {
            match params.task {
                Task::Translate => {
                    if !self.hp.cap_translate || self.hp.translate_token_id < 0 {
                        return Err(SessionError::Unsupported(
                            "whisper: translate not supported by this model".into(),
                        ));
                    }
                    self.hp.translate_token_id
                }
                Task::Transcribe | Task::Instruct => {
                    if self.hp.transcribe_token_id < 0 {
                        return Err(SessionError::Other(
                            "whisper: missing transcribe_token_id".into(),
                        ));
                    }
                    self.hp.transcribe_token_id
                }
            }
        } else {
            if params.task == Task::Translate {
                return Err(SessionError::Unsupported(
                    "whisper: non-multilingual model does not support translate".into(),
                ));
            }
            -1
        };

        let mut lang_token: i32 = -1;
        let mut detected_language: Option<String> = None;
        if let Some(ref lang) = params.language {
            if !lang.is_empty() {
                if !is_multilingual {
                    if lang != "en" {
                        return Err(SessionError::Unsupported(format!(
                            "whisper: non-multilingual model only supports 'en', got '{lang}'"
                        )));
                    }
                } else {
                    let pos = self.lang_codes.iter().position(|c| c == lang).ok_or_else(|| {
                        SessionError::Unsupported(format!(
                            "whisper: language '{lang}' not supported by model"
                        ))
                    })?;
                    lang_token = self.lang_token_ids[pos];
                }
            }
        }

        let w_ext = params.whisper.clone().unwrap_or_default();
        let max_prev_ctx = w_ext.max_prev_context_tokens.unwrap_or(K_DEFAULT_MAX_PREV_CONTEXT);
        self.last_chunk_traces.clear();

        // Prompt / phrases via <|startofprev|>.
        let prev_sot_id = if self.hp.prev_sot_token_id >= 0 {
            self.hp.prev_sot_token_id
        } else {
            self.tok.find("<|startofprev|>").unwrap_or(-1)
        };
        // Transcript prefix (openai DecodingOptions.prefix): " " + text, right
        // after the SOT sequence of the first window. It sits in the prompt,
        // so the result text holds only the continuation.
        let prefix_ids = match params.prefix.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
            Some(p) => self.encode_prompt_text(p, eos_id)?,
            None => Vec::new(),
        };
        // Vocabulary and context share the <|startofprev|> slot: the terms
        // ", "-joined, then the context. Whisper would natively keep the LAST
        // tokens of an overlong prompt, dropping the highest-priority terms,
        // so the fit trims the context first and then terms from the end.
        // Pre-tokenized `w_ext.prompt_tokens` takes precedence over text prompt.
        let terms = transcribe_core::prompting::terms(&params.phrases);
        let ctx = params.prompt.as_deref().map(str::trim).filter(|p| !p.is_empty()).map(|p| format!(" {p}")).unwrap_or_default();
        let prompt_text_ids = if let Some(ref pre_toks) = w_ext.prompt_tokens {
            if pre_toks.is_empty() {
                Vec::new()
            } else {
                if prev_sot_id < 0 {
                    return Err(SessionError::Unsupported("whisper: model has no <|startofprev|> token; prompting unavailable".into()));
                }
                if let Some(&id) = pre_toks.iter().find(|&&id| id < 0 || id >= eos_id) {
                    return Err(SessionError::InvalidArg(format!("whisper: invalid prompt_tokens id {id}")));
                }
                let cap = max_prev_ctx.saturating_sub(prefix_ids.len());
                let take = pre_toks.len().min(cap);
                pre_toks[pre_toks.len() - take..].to_vec()
            }
        } else if terms.is_empty() && ctx.is_empty() {
            Vec::new()
        } else {
            if prev_sot_id < 0 {
                return Err(SessionError::Unsupported("whisper: model has no <|startofprev|> token; prompting unavailable".into()));
            }
            let fit = transcribe_core::prompting::fit_terms_and_context(
                &self.tok,
                &terms,
                &transcribe_core::prompting::TermsFormat { lead: " ", sep: ", ", trail: "" },
                &ctx,
                max_prev_ctx.saturating_sub(prefix_ids.len()),
                &|t| Ok(self.tok.encode(t)?),
            )?;
            if let Some(w) = &fit.warning {
                eprintln!("whisper: {w}");
            }
            let mut ids = fit.term_ids;
            ids.extend(fit.ctx_ids);
            if let Some(&id) = ids.iter().find(|&&id| id >= eos_id) {
                return Err(SessionError::Other(format!("whisper: prompting text encodes to special token id {id}")));
            }
            ids
        };

        let rng_seed = if w_ext.seed != 0 {
            w_ext.seed as u64
        } else {
            0x5748_4953_5045_5201
        };
        let mut rng = SimpleRng::new(rng_seed);
        let mut all_text_ids: Vec<i32> = Vec::new();
        let mut all_raw_ids: Vec<i32> = Vec::new();
        let mut all_segments: Vec<Segment> = Vec::new();
        let mut all_tokens: Vec<transcribe_core::session::Token> = Vec::new();
        let mut prev_history_segments: Vec<Vec<i32>> = Vec::new();
        if !prompt_text_ids.is_empty() && w_ext.prompt_condition == transcribe_core::session::WhisperPromptCondition::FirstSegment {
            prev_history_segments.push(prompt_text_ids.clone());
        }
        let mut do_condition_on_prev = false;

        let max_initial_ts_index = (w_ext.max_initial_timestamp.max(0.0) as f64 / 0.02).floor() as i32;
        let no_speech_token_id = self.hp.no_timestamps_token_id - 1;

        let mut seek = 0usize;
        let mut aborted = false;
        while seek < total_mel_frames && !aborted {
            if params.aborted() {
                aborted = true;
                break;
            }
            let is_first_chunk = seek == 0;
            let time_offset_ms = (seek as i64) * 10;
            let seek_num_frames = (total_mel_frames - seek).min(n_mel_frames_per_chunk);

            // Build [1, n_mels, n_mel_frames_per_chunk] zero-padded mel window.
            let mut chunk_mel = vec![0.0f32; n_mels * n_mel_frames_per_chunk];
            for m in 0..n_mels {
                let src_off = m * total_mel_frames + seek;
                let dst_off = m * n_mel_frames_per_chunk;
                chunk_mel[dst_off..dst_off + seek_num_frames]
                    .copy_from_slice(&mel_res.mel[src_off..src_off + seek_num_frames]);
            }
            let mel_t = Tensor::<B, 3>::from_data(
                TensorData::new(chunk_mel, [1, n_mels, n_mel_frames_per_chunk]),
                &self.device,
            );
            let enc_out = crate::to_backend::<2, B, Cpu>(
                encode_mel(&self.weights, &self.hp, mel_t),
                &self.dec_device,
            );
            let cross_kv = compute_cross_kv(&self.weights, &enc_out);

            // Language detection on first chunk if multilingual and no hint.
            if is_first_chunk && is_multilingual && lang_token < 0 && !self.lang_token_ids.is_empty() {
                let mut det_kv = SelfKv::new(self.hp.dec_n_layers);
                let sot_logits_t = decode_step(
                    &self.weights,
                    &self.hp,
                    &cross_kv,
                    &mut det_kv,
                    &[self.hp.decoder_start_token_id],
                    &self.dec_device,
                );
                let sot_logits: Vec<f32> = crate::host_vec(&sot_logits_t);
                let mut best = f32::NEG_INFINITY;
                let mut best_idx = None;
                for (i, &id) in self.lang_token_ids.iter().enumerate() {
                    if id >= 0 && (id as usize) < vocab_size {
                        let v = sot_logits[id as usize];
                        if v > best {
                            best = v;
                            lang_token = id;
                            best_idx = Some(i);
                        }
                    }
                }
                if let Some(idx) = best_idx {
                    detected_language = Some(self.lang_codes[idx].clone());
                }
            }
            if is_multilingual && lang_token < 0 {
                return Err(SessionError::Other(
                    "whisper: could not resolve decoder language token".into(),
                ));
            }

            // Assemble per-chunk prompt_ids.
            let mut prev_tokens: Vec<i32> = Vec::new();
            let all_seg_prompt = w_ext.prompt_condition
                == transcribe_core::session::WhisperPromptCondition::AllSegments;
            if do_condition_on_prev && (!prev_history_segments.is_empty() || (all_seg_prompt && !prompt_text_ids.is_empty())) && prev_sot_id >= 0 {
                prev_tokens.push(prev_sot_id);
                let mut hist = Vec::new();
                for seg in &prev_history_segments {
                    let mut n = seg.len();
                    if n > 2 && seg[n - 2] >= timestamp_begin && (seg[n - 2] as usize) < vocab_size {
                        n -= 1;
                    }
                    hist.extend_from_slice(&seg[..n]);
                }
                if all_seg_prompt && !prompt_text_ids.is_empty() {
                    let p_take = prompt_text_ids.len().min(max_prev_ctx);
                    prev_tokens.extend_from_slice(&prompt_text_ids[..p_take]);
                    let rem = max_prev_ctx.saturating_sub(p_take);
                    let cap = hist.len().min(rem);
                    prev_tokens.extend_from_slice(&hist[hist.len() - cap..]);
                } else {
                    let cap = hist.len().min(max_prev_ctx);
                    prev_tokens.extend_from_slice(&hist[hist.len() - cap..]);
                }
            } else if (is_first_chunk || all_seg_prompt) && !prompt_text_ids.is_empty() && prev_sot_id >= 0 {
                prev_tokens.push(prev_sot_id);
                prev_tokens.extend_from_slice(&prompt_text_ids);
            }

            let sot_index = prev_tokens.len();
            let mut prompt_ids = prev_tokens;
            prompt_ids.push(self.hp.decoder_start_token_id);
            if is_multilingual {
                prompt_ids.push(lang_token);
                prompt_ids.push(task_token);
            }
            if !want_segment_timestamps {
                prompt_ids.push(self.hp.no_timestamps_token_id);
            }
            if is_first_chunk {
                prompt_ids.extend_from_slice(&prefix_ids);
            }
            if prompt_ids.len() + 1 > n_ctx_decoder {
                return Err(SessionError::Other(
                    "whisper: prompt length exceeds decoder context".into(),
                ));
            }

            // Temperature fallback ladder.
            let mut temperatures = vec![params.temperature];
            if params.temperature == 0.0 && w_ext.temperature_inc > 0.0 {
                let mut t = w_ext.temperature_inc;
                while t <= 1.0 + 1e-4 {
                    temperatures.push(t);
                    t += w_ext.temperature_inc;
                }
            }

            let mut accepted_generated_ids: Vec<i32> = Vec::new();
            let mut accepted_generated_text_ids: Vec<i32> = Vec::new();
            let mut accepted_t = params.temperature;
            let mut accepted_comp_ratio = 0.0f32;
            let mut accepted_avg_logprob = 0.0f32;
            let mut accepted_tier = 0usize;
            let mut no_speech_prob = 0.0f32;
            let mut no_speech_captured = false;
            let mut no_speech_fired = false;

            for (ti, &tier_t) in temperatures.iter().enumerate() {
                let mut self_kv = SelfKv::new(self.hp.dec_n_layers);
                let mut generated_ids: Vec<i32> = Vec::new();
                let mut generated_text_ids: Vec<i32> = Vec::new();
                let mut tier_hit_eos = false;
                let mut sum_logprob = 0.0f64;
                let mut n_logprob = 0usize;

                // Prompt prefill
                let logits_t = decode_step(
                    &self.weights,
                    &self.hp,
                    &cross_kv,
                    &mut self_kv,
                    &prompt_ids,
                    &self.dec_device,
                );
                let logits_all: Vec<f32> = crate::host_vec(&logits_t);

                if ti == 0 && !no_speech_captured && no_speech_token_id >= 0 && (no_speech_token_id as usize) < vocab_size {
                    let sot_row = &logits_all[sot_index * vocab_size..(sot_index + 1) * vocab_size];
                    no_speech_prob = softmax_prob_at(sot_row, no_speech_token_id as usize);
                    no_speech_captured = true;
                }

                let last_row_off = (prompt_ids.len() - 1) * vocab_size;
                let mut last_logits = logits_all[last_row_off..last_row_off + vocab_size].to_vec();

                // Suppress + begin_suppress + timestamp rules on first step.
                for &id in &self.hp.suppress_tokens {
                    if id >= 0 && (id as usize) < vocab_size {
                        last_logits[id as usize] = f32::NEG_INFINITY;
                    }
                }
                for &id in &self.hp.begin_suppress_tokens {
                    if id >= 0 && (id as usize) < vocab_size {
                        last_logits[id as usize] = f32::NEG_INFINITY;
                    }
                }
                apply_whisper_timestamp_rules(
                    &mut last_logits,
                    &generated_ids,
                    want_segment_timestamps,
                    self.hp.no_timestamps_token_id,
                    timestamp_begin,
                    vocab_size,
                    eos_id,
                    max_initial_ts_index,
                );

                let (mut next_id, lp) = sample_with_temperature(&last_logits, tier_t, &mut rng);
                sum_logprob += lp as f64;
                n_logprob += 1;

                for _step in 0..max_new_tokens {
                    if next_id == eos_id {
                        tier_hit_eos = true;
                        break;
                    }
                    if params.aborted() {
                        aborted = true;
                        break;
                    }
                    generated_ids.push(next_id);
                    if next_id >= 0 && next_id < 50257 && next_id < timestamp_begin {
                        generated_text_ids.push(next_id);
                    }
                    total_generated_tokens += 1;
                    if self_kv.n_past + 1 > n_ctx_decoder {
                        break;
                    }

                    let step_logits_t = decode_step(
                        &self.weights,
                        &self.hp,
                        &cross_kv,
                        &mut self_kv,
                        &[next_id],
                        &self.dec_device,
                    );
                    let mut step_logits: Vec<f32> = crate::host_vec(&step_logits_t);
                    for &id in &self.hp.suppress_tokens {
                        if id >= 0 && (id as usize) < vocab_size {
                            step_logits[id as usize] = f32::NEG_INFINITY;
                        }
                    }
                    apply_whisper_timestamp_rules(
                        &mut step_logits,
                        &generated_ids,
                        want_segment_timestamps,
                        self.hp.no_timestamps_token_id,
                        timestamp_begin,
                        vocab_size,
                        eos_id,
                        max_initial_ts_index,
                    );
                    let (nid, lp) = sample_with_temperature(&step_logits, tier_t, &mut rng);
                    next_id = nid;
                    sum_logprob += lp as f64;
                    n_logprob += 1;
                }
                if aborted {
                    // Keep what this pass decoded; no temperature fallback.
                    accepted_generated_ids = generated_ids;
                    accepted_generated_text_ids = generated_text_ids;
                    accepted_t = tier_t;
                    break;
                }

                let mut comp_tail = generated_ids.clone();
                if tier_hit_eos {
                    comp_tail.push(eos_id);
                }
                let comp_ratio = compute_compression_ratio(&comp_tail, vocab_size);
                let avg_logprob = if n_logprob > 0 {
                    (sum_logprob / n_logprob as f64) as f32
                } else {
                    f32::NEG_INFINITY
                };

                let comp_ok = comp_ratio <= w_ext.compression_ratio_thold;
                let lp_ok = avg_logprob >= w_ext.logprob_thold;
                let no_speech_skip =
                    no_speech_prob > w_ext.no_speech_thold && avg_logprob < w_ext.logprob_thold;

                accepted_generated_ids = generated_ids;
                accepted_generated_text_ids = generated_text_ids;
                accepted_t = tier_t;
                accepted_comp_ratio = comp_ratio;
                accepted_avg_logprob = avg_logprob;
                accepted_tier = ti;

                if no_speech_skip {
                    no_speech_fired = true;
                    break;
                }
                if comp_ok && lp_ok {
                    break;
                }
            }

            self.last_chunk_traces.push(transcribe_core::session::WhisperChunkTrace {
                t0_ms: time_offset_ms,
                t1_ms: time_offset_ms + (seek_num_frames as i64) * 10,
                temperature_used: accepted_t,
                compression_ratio: accepted_comp_ratio,
                avg_logprob: accepted_avg_logprob,
                no_speech_prob,
                no_speech_triggered: no_speech_fired,
                n_fallbacks: accepted_tier as i32,
            });

            if no_speech_fired {
                accepted_generated_ids.clear();
                accepted_generated_text_ids.clear();
            }

            // HF: no conditioning on a hot decode (presumed hallucinated).
            do_condition_on_prev = params.condition_on_prev && accepted_t < 0.5;

            let mut seg_res = whisper_retrieve_segment(
                &accepted_generated_ids,
                &self.tok,
                time_offset_ms,
                seek_num_frames,
                want_segment_timestamps,
                timestamp_begin,
                vocab_size,
            );
            if want_word_timestamps
                && !no_speech_fired
                && !accepted_generated_ids.is_empty()
                && !seg_res.segments.is_empty()
            {
                let clip_secs = audio.len() as f64 / self.hp.fe_sample_rate as f64;
                let time_offset_s = time_offset_ms as f64 / 1000.0;
                let chunk_secs = (clip_secs - time_offset_s).max(0.02);
                let n_audio_frames = ((chunk_secs / 0.02).ceil() as usize)
                    .min((seek_num_frames / 2).max(1))
                    .max(1);
                let head_mats = collect_cross_attn_weights(
                    &self.weights,
                    &self.hp,
                    &cross_kv,
                    &prompt_ids,
                    &accepted_generated_ids,
                    n_audio_frames,
                    &self.dec_device,
                );
                if !head_mats.is_empty() {
                    let token_is_ts = |id: i32| id >= timestamp_begin && (id as usize) < vocab_size;
                    for (seg, &(begin, end)) in
                        seg_res.segments.iter_mut().zip(&seg_res.segment_token_ranges)
                    {
                        let text_indices: Vec<(usize, i32)> = (begin..end.min(accepted_generated_ids.len()))
                            .filter_map(|idx| {
                                let id = accepted_generated_ids[idx];
                                (id >= 0 && id < 50257 && !token_is_ts(id)).then_some((idx, id))
                            })
                            .collect();
                        let seg_end = seg.end.min(clip_secs).max(seg.start);
                        seg.end = seg_end;
                        let f_lo = (((seg.start - time_offset_s).max(0.0)) / 0.02).floor() as usize;
                        let f_hi = (((seg_end - time_offset_s).max(0.02)) / 0.02).ceil() as usize;
                        seg.words = align_whisper_segment_words(
                            &head_mats,
                            n_audio_frames,
                            &text_indices,
                            f_lo,
                            f_hi,
                            time_offset_s,
                            seg.start,
                            seg_end,
                            &self.tok,
                        );
                    }
                }
            }
            let seg_base = all_segments.len();
            if want_token_rows && !no_speech_fired {
                for (si, (seg, &(begin, end))) in seg_res
                    .segments
                    .iter()
                    .zip(&seg_res.segment_token_ranges)
                    .enumerate()
                {
                    let token_is_ts = |id: i32| id >= timestamp_begin && (id as usize) < vocab_size;
                    let text_ids: Vec<i32> = (begin..end.min(accepted_generated_ids.len()))
                        .map(|idx| accepted_generated_ids[idx])
                        .filter(|&id| id >= 0 && id < 50257 && !token_is_ts(id))
                        .collect();
                    let n = text_ids.len().max(1);
                    let span = (seg.end - seg.start).max(0.0);
                    for (ti, &id) in text_ids.iter().enumerate() {
                        let t0 = seg.start + span * (ti as f64 / n as f64);
                        let t1 = seg.start + span * ((ti + 1) as f64 / n as f64);
                        all_tokens.push(transcribe_core::session::Token {
                            id,
                            text: self.tok.decode(&[id]),
                            start: t0,
                            end: t1,
                            p: 1.0,
                            seg_index: Some(seg_base + si),
                            word_index: None,
                        });
                    }
                }
            }
            all_segments.extend(seg_res.segments);
            if !no_speech_fired && !seg_res.prev_chunk_segments.is_empty() {
                prev_history_segments.extend(seg_res.prev_chunk_segments);
            }
            all_text_ids.extend_from_slice(&accepted_generated_text_ids);
            all_raw_ids.extend_from_slice(&accepted_generated_ids);

            if no_speech_fired {
                seek += seek_num_frames;
            } else {
                let adv = if seg_res.segment_offset_frames == 0 {
                    seek_num_frames
                } else {
                    seg_res.segment_offset_frames
                };
                seek += adv;
            }
        }

        let text = if all_text_ids.is_empty() {
            String::new()
        } else {
            self.tok.decode(&all_text_ids).trim().to_string()
        };
        if !want_segment_timestamps && !text.is_empty() {
            all_segments.push(Segment {
                start: 0.0,
                end: audio.len() as f64 / self.hp.fe_sample_rate as f64,
                text: text.clone(),
                words: Vec::new(),
                speaker: None,
            });
        }

        let decode_secs = t0.elapsed().as_secs_f64();
        let tokens_per_second = if decode_secs > 0.0 {
            total_generated_tokens as f64 / decode_secs
        } else {
            0.0
        };
        let raw_text = if all_raw_ids.is_empty() {
            None
        } else {
            Some(self.tok.decode(&all_raw_ids))
        };
        transcribe_core::session::partial(
            Ok(Transcript {
                text,
                raw_text,
                segments: all_segments,
                tokens: all_tokens,
                language: detected_language.or_else(|| params.language.clone()),
                tokens_per_second,
                decode_secs,
            }),
            aborted,
        )
    }

    fn run_batch(
        &mut self,
        audios: &[&[f32]],
        params: &RunParams,
    ) -> Vec<Result<Transcript, SessionError>> {
        if audios.is_empty() {
            return Vec::new();
        }
        if audios.len() == 1 {
            return vec![self.run(audios[0], params)];
        }

        let t0 = Instant::now();
        let n_mels = self.hp.enc_num_mel_bins;
        let n_mel_frames_per_chunk = self.hp.fe_nb_max_frames.max(3000);
        let n_samples_per_chunk = params
            .pad_to_seconds
            .map(|s| (s * self.hp.fe_sample_rate as f32).round() as usize)
            .unwrap_or(self.hp.fe_n_samples)
            .max(1);
        let n_ctx_decoder = self.hp.dec_max_target_positions;
        let vocab_size = self.hp.dec_vocab_size;
        let eos_id = if self.tok.eos_id >= 0 { self.tok.eos_id } else { 50257 };
        let timestamp_begin = self.hp.no_timestamps_token_id + 1;
        let max_new_tokens = params.max_tokens.unwrap_or(K_MAX_NEW_TOKENS);
        let has_prefix = params.prefix.as_deref().is_some_and(|p| !p.trim().is_empty());
        if has_prefix && matches!(params.timestamps, TimestampKind::Segment | TimestampKind::Word) {
            return audios
                .iter()
                .map(|_| Err(SessionError::Unsupported("whisper: a transcript prefix cannot be combined with timestamps".into())))
                .collect();
        }
        let want_word_timestamps = matches!(params.timestamps, TimestampKind::Word | TimestampKind::Token);
        let want_token_rows = params.timestamps == TimestampKind::Token;
        let want_segment_timestamps = (params.timestamps == TimestampKind::Auto && !has_prefix)
            || params.timestamps == TimestampKind::Segment
            || want_word_timestamps;
        let is_multilingual = self.hp.cap_lang_detect;

        let task_token = if is_multilingual {
            match params.task {
                Task::Translate => {
                    if !self.hp.cap_translate || self.hp.translate_token_id < 0 {
                        return audios
                            .iter()
                            .map(|_| Err(SessionError::Unsupported("whisper: translate not supported by this model".into())))
                            .collect();
                    }
                    self.hp.translate_token_id
                }
                Task::Transcribe | Task::Instruct => {
                    if self.hp.transcribe_token_id < 0 {
                        return audios
                            .iter()
                            .map(|_| Err(SessionError::Other("whisper: missing transcribe_token_id".into())))
                            .collect();
                    }
                    self.hp.transcribe_token_id
                }
            }
        } else {
            if params.task == Task::Translate {
                return audios
                    .iter()
                    .map(|_| Err(SessionError::Unsupported("whisper: non-multilingual model does not support translate".into())))
                    .collect();
            }
            -1
        };

        let mut fixed_lang_token: i32 = -1;
        if let Some(ref lang) = params.language {
            if !lang.is_empty() {
                if !is_multilingual {
                    if lang != "en" {
                        return audios
                            .iter()
                            .map(|_| Err(SessionError::Unsupported(format!("whisper: non-multilingual model only supports 'en', got '{lang}'"))))
                            .collect();
                    }
                } else {
                    match self.lang_codes.iter().position(|c| c == lang) {
                        Some(pos) => fixed_lang_token = self.lang_token_ids[pos],
                        None => {
                            return audios
                                .iter()
                                .map(|_| Err(SessionError::Unsupported(format!("whisper: language '{lang}' not supported by model"))))
                                .collect();
                        }
                    }
                }
            }
        }

        let prev_sot_id = self.hp.prev_sot_token_id;
        let prefix_ids = match params.prefix.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
            Some(p) => match self.encode_prompt_text(p, eos_id) {
                Ok(v) => v,
                Err(e) => return audios.iter().map(|_| Err(SessionError::Other(e.to_string()))).collect(),
            },
            None => Vec::new(),
        };
        let terms = transcribe_core::prompting::terms(&params.phrases);
        let ctx = params.prompt.as_deref().map(str::trim).filter(|p| !p.is_empty()).map(|p| format!(" {p}")).unwrap_or_default();
        let prompt_text_ids = if terms.is_empty() && ctx.is_empty() {
            Vec::new()
        } else {
            if prev_sot_id < 0 {
                return audios
                    .iter()
                    .map(|_| Err(SessionError::Unsupported("whisper: model has no <|startofprev|> token; prompting unavailable".into())))
                    .collect();
            }
            let fit = match transcribe_core::prompting::fit_terms_and_context(
                &self.tok,
                &terms,
                &transcribe_core::prompting::TermsFormat { lead: " ", sep: ", ", trail: "" },
                &ctx,
                K_DEFAULT_MAX_PREV_CONTEXT.saturating_sub(prefix_ids.len()),
                &|t| Ok(self.tok.encode(t)?),
            ) {
                Ok(f) => f,
                Err(e) => return audios.iter().map(|_| Err(SessionError::Other(e.to_string()))).collect(),
            };
            let mut ids = fit.term_ids;
            ids.extend(fit.ctx_ids);
            if let Some(&id) = ids.iter().find(|&&id| id >= eos_id) {
                return audios
                    .iter()
                    .map(|_| Err(SessionError::Other(format!("whisper: prompting text encodes to special token id {id}"))))
                    .collect();
            }
            ids
        };

        let max_initial_ts_index = (K_DEFAULT_MAX_INITIAL_TS as f64 / 0.02).floor() as i32;
        let no_speech_token_id = self.hp.no_timestamps_token_id - 1;
        let tier_t = params.temperature;

        struct ShortSeq {
            audio_idx: usize,
            audio_len: usize,
            seek_num_frames: usize,
            prompt_ids: Vec<i32>,
            detected_language: Option<String>,
            no_speech_prob: f32,
            next_id: i32,
            generated_ids: Vec<i32>,
            generated_text_ids: Vec<i32>,
            sum_logprob: f64,
            n_logprob: usize,
            hit_eos: bool,
            done: bool,
            rng: SimpleRng,
        }

        let mut results: Vec<Option<Result<Transcript, SessionError>>> =
            (0..audios.len()).map(|_| None).collect();
        let mut fallback_indices: Vec<usize> = Vec::new();
        let mut seqs: Vec<ShortSeq> = Vec::new();
        let mut cross_kvs: Vec<CrossKv<Cpu>> = Vec::new();
        let mut self_kvs: Vec<SelfKv<Cpu>> = Vec::new();

        for (audio_idx, audio) in audios.iter().enumerate() {
            if audio.is_empty() {
                results[audio_idx] = Some(Ok(Transcript::new(String::new())));
                continue;
            }
            if audio.len() > n_samples_per_chunk {
                fallback_indices.push(audio_idx);
                continue;
            }
            let mut pcm = vec![0.0f32; n_samples_per_chunk];
            pcm[..audio.len()].copy_from_slice(audio);
            let mel_res = self.mel.compute(&pcm, None);
            let total_mel_frames = mel_res.n_frames;
            if total_mel_frames == 0 || mel_res.n_mels != n_mels {
                results[audio_idx] = Some(Err(SessionError::Other("whisper: empty or invalid mel spectrogram".into())));
                continue;
            }
            let seek_num_frames = total_mel_frames.min(n_mel_frames_per_chunk);
            let mut chunk_mel = vec![0.0f32; n_mels * n_mel_frames_per_chunk];
            for m in 0..n_mels {
                chunk_mel[m * n_mel_frames_per_chunk..m * n_mel_frames_per_chunk + seek_num_frames]
                    .copy_from_slice(&mel_res.mel[m * total_mel_frames..m * total_mel_frames + seek_num_frames]);
            }
            let mel_t = Tensor::<B, 3>::from_data(
                TensorData::new(chunk_mel, [1, n_mels, n_mel_frames_per_chunk]),
                &self.device,
            );
            let enc_out = crate::to_backend::<2, B, Cpu>(
                encode_mel(&self.weights, &self.hp, mel_t),
                &self.dec_device,
            );
            let cross_kv = compute_cross_kv(&self.weights, &enc_out);

            let mut lang_token = fixed_lang_token;
            let mut detected_language = None;
            if is_multilingual && lang_token < 0 && !self.lang_token_ids.is_empty() {
                let mut det_kv = SelfKv::new(self.hp.dec_n_layers);
                let sot_logits_t = decode_step(
                    &self.weights,
                    &self.hp,
                    &cross_kv,
                    &mut det_kv,
                    &[self.hp.decoder_start_token_id],
                    &self.dec_device,
                );
                let sot_logits: Vec<f32> = crate::host_vec(&sot_logits_t);
                let mut best = f32::NEG_INFINITY;
                let mut best_idx = None;
                for (i, &id) in self.lang_token_ids.iter().enumerate() {
                    if id >= 0 && (id as usize) < vocab_size && sot_logits[id as usize] > best {
                        best = sot_logits[id as usize];
                        lang_token = id;
                        best_idx = Some(i);
                    }
                }
                if let Some(idx) = best_idx {
                    detected_language = Some(self.lang_codes[idx].clone());
                }
            }
            if is_multilingual && lang_token < 0 {
                results[audio_idx] = Some(Err(SessionError::Other("whisper: could not resolve decoder language token".into())));
                continue;
            }

            let mut prompt_ids = Vec::new();
            if !prompt_text_ids.is_empty() && prev_sot_id >= 0 {
                prompt_ids.push(prev_sot_id);
                prompt_ids.extend_from_slice(&prompt_text_ids);
            }
            let sot_index = prompt_ids.len();
            prompt_ids.push(self.hp.decoder_start_token_id);
            if is_multilingual {
                prompt_ids.push(lang_token);
                prompt_ids.push(task_token);
            }
            if !want_segment_timestamps {
                prompt_ids.push(self.hp.no_timestamps_token_id);
            }
            prompt_ids.extend_from_slice(&prefix_ids);
            if prompt_ids.len() + 1 > n_ctx_decoder {
                results[audio_idx] = Some(Err(SessionError::Other("whisper: prompt length exceeds decoder context".into())));
                continue;
            }

            let mut self_kv = SelfKv::new(self.hp.dec_n_layers);
            let logits_t = decode_step(
                &self.weights,
                &self.hp,
                &cross_kv,
                &mut self_kv,
                &prompt_ids,
                &self.dec_device,
            );
            let logits_all: Vec<f32> = crate::host_vec(&logits_t);
            let no_speech_prob = if no_speech_token_id >= 0 && (no_speech_token_id as usize) < vocab_size {
                let sot_row = &logits_all[sot_index * vocab_size..(sot_index + 1) * vocab_size];
                softmax_prob_at(sot_row, no_speech_token_id as usize)
            } else {
                0.0
            };
            let last_row_off = (prompt_ids.len() - 1) * vocab_size;
            let mut last_logits = logits_all[last_row_off..last_row_off + vocab_size].to_vec();
            for &id in &self.hp.suppress_tokens {
                if id >= 0 && (id as usize) < vocab_size {
                    last_logits[id as usize] = f32::NEG_INFINITY;
                }
            }
            for &id in &self.hp.begin_suppress_tokens {
                if id >= 0 && (id as usize) < vocab_size {
                    last_logits[id as usize] = f32::NEG_INFINITY;
                }
            }
            apply_whisper_timestamp_rules(
                &mut last_logits,
                &[],
                want_segment_timestamps,
                self.hp.no_timestamps_token_id,
                timestamp_begin,
                vocab_size,
                eos_id,
                max_initial_ts_index,
            );
            let mut rng = SimpleRng::new(0x5748_4953_5045_5201);
            let (next_id, lp) = sample_with_temperature(&last_logits, tier_t, &mut rng);
            let done = next_id == eos_id;
            seqs.push(ShortSeq {
                audio_idx,
                audio_len: audio.len(),
                seek_num_frames,
                prompt_ids,
                detected_language,
                no_speech_prob,
                next_id,
                generated_ids: Vec::new(),
                generated_text_ids: Vec::new(),
                sum_logprob: lp as f64,
                n_logprob: 1,
                hit_eos: done,
                done,
                rng,
            });
            cross_kvs.push(cross_kv);
            self_kvs.push(self_kv);
        }

        let mut aborted = false;
        for _step in 0..max_new_tokens {
            let mut live = Vec::new();
            let mut step_toks = Vec::new();
            for (s, seq) in seqs.iter_mut().enumerate() {
                if seq.done {
                    continue;
                }
                if seq.next_id == eos_id {
                    seq.hit_eos = true;
                    seq.done = true;
                    continue;
                }
                seq.generated_ids.push(seq.next_id);
                if seq.next_id >= 0 && seq.next_id < 50257 && seq.next_id < timestamp_begin {
                    seq.generated_text_ids.push(seq.next_id);
                }
                if self_kvs[s].n_past + 1 > n_ctx_decoder {
                    seq.done = true;
                    continue;
                }
                live.push(s);
                step_toks.push(seq.next_id);
            }
            if live.is_empty() {
                break;
            }
            if params.aborted() {
                aborted = true;
                break;
            }
            let logits_t = decode_step_batch(
                &self.weights,
                &self.hp,
                &cross_kvs,
                &mut self_kvs,
                &live,
                &step_toks,
                &self.dec_device,
            );
            let logits_all: Vec<f32> = crate::host_vec(&logits_t);
            for (bi, &s) in live.iter().enumerate() {
                let mut step_logits = logits_all[bi * vocab_size..(bi + 1) * vocab_size].to_vec();
                for &id in &self.hp.suppress_tokens {
                    if id >= 0 && (id as usize) < vocab_size {
                        step_logits[id as usize] = f32::NEG_INFINITY;
                    }
                }
                apply_whisper_timestamp_rules(
                    &mut step_logits,
                    &seqs[s].generated_ids,
                    want_segment_timestamps,
                    self.hp.no_timestamps_token_id,
                    timestamp_begin,
                    vocab_size,
                    eos_id,
                    max_initial_ts_index,
                );
                let (nid, lp) = sample_with_temperature(&step_logits, tier_t, &mut seqs[s].rng);
                seqs[s].next_id = nid;
                seqs[s].sum_logprob += lp as f64;
                seqs[s].n_logprob += 1;
                if nid == eos_id {
                    seqs[s].hit_eos = true;
                    seqs[s].done = true;
                }
            }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        for (s, seq) in seqs.into_iter().enumerate() {
            let mut comp_tail = seq.generated_ids.clone();
            if seq.hit_eos {
                comp_tail.push(eos_id);
            }
            let comp_ratio = compute_compression_ratio(&comp_tail, vocab_size);
            let avg_logprob = if seq.n_logprob > 0 {
                (seq.sum_logprob / seq.n_logprob as f64) as f32
            } else {
                f32::NEG_INFINITY
            };
            let comp_ok = comp_ratio <= K_DEFAULT_COMPRESSION_THOLD;
            let lp_ok = avg_logprob >= K_DEFAULT_LOGPROB_THOLD;
            let no_speech_skip =
                seq.no_speech_prob > K_DEFAULT_NO_SPEECH_THOLD && avg_logprob < K_DEFAULT_LOGPROB_THOLD;

            // If tier 0 needs temperature fallback (only when temperature == 0.0 and not aborted),
            // fall back to full single-clip `run` for this clip.
            if !aborted && !no_speech_skip && !(comp_ok && lp_ok) && tier_t == 0.0 {
                fallback_indices.push(seq.audio_idx);
                continue;
            }

            let (accepted_ids, accepted_text_ids) = if no_speech_skip {
                (Vec::new(), Vec::new())
            } else {
                (seq.generated_ids, seq.generated_text_ids)
            };

            let mut seg_res = whisper_retrieve_segment(
                &accepted_ids,
                &self.tok,
                0,
                seq.seek_num_frames,
                want_segment_timestamps,
                timestamp_begin,
                vocab_size,
            );
            if want_word_timestamps && !no_speech_skip && !accepted_ids.is_empty() && !seg_res.segments.is_empty() {
                let clip_secs = seq.audio_len as f64 / self.hp.fe_sample_rate as f64;
                let n_audio_frames = ((clip_secs.max(0.02) / 0.02).ceil() as usize)
                    .min((seq.seek_num_frames / 2).max(1))
                    .max(1);
                let head_mats = collect_cross_attn_weights(
                    &self.weights,
                    &self.hp,
                    &cross_kvs[s],
                    &seq.prompt_ids,
                    &accepted_ids,
                    n_audio_frames,
                    &self.dec_device,
                );
                if !head_mats.is_empty() {
                    let token_is_ts = |id: i32| id >= timestamp_begin && (id as usize) < vocab_size;
                    for (seg, &(begin, end)) in
                        seg_res.segments.iter_mut().zip(&seg_res.segment_token_ranges)
                    {
                        let text_indices: Vec<(usize, i32)> = (begin..end.min(accepted_ids.len()))
                            .filter_map(|idx| {
                                let id = accepted_ids[idx];
                                (id >= 0 && id < 50257 && !token_is_ts(id)).then_some((idx, id))
                            })
                            .collect();
                        let seg_end = seg.end.min(clip_secs).max(seg.start);
                        seg.end = seg_end;
                        let f_lo = ((seg.start.max(0.0)) / 0.02).floor() as usize;
                        let f_hi = ((seg_end.max(0.02)) / 0.02).ceil() as usize;
                        seg.words = align_whisper_segment_words(
                            &head_mats,
                            n_audio_frames,
                            &text_indices,
                            f_lo,
                            f_hi,
                            0.0,
                            seg.start,
                            seg_end,
                            &self.tok,
                        );
                    }
                }
            }
            let mut all_tokens = Vec::new();
            if want_token_rows && !no_speech_skip {
                let token_is_ts = |id: i32| id >= timestamp_begin && (id as usize) < vocab_size;
                for (si, (seg, &(begin, end))) in
                    seg_res.segments.iter().zip(&seg_res.segment_token_ranges).enumerate()
                {
                    let text_ids: Vec<i32> = (begin..end.min(accepted_ids.len()))
                        .map(|idx| accepted_ids[idx])
                        .filter(|&id| id >= 0 && id < 50257 && !token_is_ts(id))
                        .collect();
                    let n = text_ids.len().max(1);
                    let span = (seg.end - seg.start).max(0.0);
                    for (ti, &id) in text_ids.iter().enumerate() {
                        all_tokens.push(transcribe_core::session::Token {
                            id,
                            text: self.tok.decode(&[id]),
                            start: seg.start + span * (ti as f64 / n as f64),
                            end: seg.start + span * ((ti + 1) as f64 / n as f64),
                            p: 1.0,
                            seg_index: Some(si),
                            word_index: None,
                        });
                    }
                }
            }
            let text = if accepted_text_ids.is_empty() {
                String::new()
            } else {
                self.tok.decode(&accepted_text_ids).trim().to_string()
            };
            let mut segments = seg_res.segments;
            if !want_segment_timestamps && !text.is_empty() {
                segments.push(Segment {
                    start: 0.0,
                    end: seq.audio_len as f64 / self.hp.fe_sample_rate as f64,
                    text: text.clone(),
                    words: Vec::new(),
                    speaker: None,
                });
            }
            let raw_text = if accepted_ids.is_empty() {
                None
            } else {
                Some(self.tok.decode(&accepted_ids))
            };
            let tps = if elapsed > 0.0 {
                accepted_ids.len() as f64 / elapsed
            } else {
                0.0
            };
            results[seq.audio_idx] = Some(transcribe_core::session::partial(
                Ok(Transcript {
                    text,
                    raw_text,
                    segments,
                    tokens: all_tokens,
                    language: seq.detected_language.or_else(|| params.language.clone()),
                    tokens_per_second: tps,
                    decode_secs: elapsed,
                }),
                aborted,
            ));
        }

        for idx in fallback_indices {
            results[idx] = Some(self.run(audios[idx], params));
        }

        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Ok(Transcript::new(String::new()))))
            .collect()
    }
}

// ---- LoRA fine-tuning -------------------------------------------------------

impl<A: Backend> WhisperWeights<A, A> {
    /// Every linear layer with the name of its GGUF weight tensor.
    fn linears_mut(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<A>)> {
        let mut out = Vec::new();
        for (i, b) in self.enc_blocks.iter_mut().enumerate() {
            out.push((format!("enc.blocks.{i}.attn.q.weight"), &mut b.attn_q.inner));
            out.push((format!("enc.blocks.{i}.attn.k.weight"), &mut b.attn_k.inner));
            out.push((format!("enc.blocks.{i}.attn.v.weight"), &mut b.attn_v.inner));
            out.push((format!("enc.blocks.{i}.attn.out.weight"), &mut b.attn_out.inner));
            out.push((format!("enc.blocks.{i}.ffn.fc1.weight"), &mut b.ffn_fc1.inner));
            out.push((format!("enc.blocks.{i}.ffn.fc2.weight"), &mut b.ffn_fc2.inner));
        }
        for (i, b) in self.dec_blocks.iter_mut().enumerate() {
            out.push((format!("dec.blocks.{i}.self_attn.q.weight"), &mut b.self_q.inner));
            out.push((format!("dec.blocks.{i}.self_attn.k.weight"), &mut b.self_k.inner));
            out.push((format!("dec.blocks.{i}.self_attn.v.weight"), &mut b.self_v.inner));
            out.push((format!("dec.blocks.{i}.self_attn.out.weight"), &mut b.self_out.inner));
            out.push((format!("dec.blocks.{i}.cross_attn.q.weight"), &mut b.cross_q.inner));
            out.push((format!("dec.blocks.{i}.cross_attn.k.weight"), &mut b.cross_k.inner));
            out.push((format!("dec.blocks.{i}.cross_attn.v.weight"), &mut b.cross_v.inner));
            out.push((format!("dec.blocks.{i}.cross_attn.out.weight"), &mut b.cross_out.inner));
            out.push((format!("dec.blocks.{i}.ffn.fc1.weight"), &mut b.ffn_fc1.inner));
            out.push((format!("dec.blocks.{i}.ffn.fc2.weight"), &mut b.ffn_fc2.inner));
        }
        out
    }
}

/// Whisper with encoder and decoder on one autodiff backend, for
/// teacher-forced training of LoRA branches.
pub(crate) struct WhisperTrainer<A: Backend> {
    hp: WhisperHParams,
    weights: WhisperWeights<A, A>,
    mel: MelFrontend,
    tok: Tokenizer,
    lang_codes: Vec<String>,
    lang_token_ids: Vec<i32>,
    device: A::Device,
}

impl<A: Backend> WhisperTrainer<A> {
    pub(crate) fn load(gguf: &GgufFile, device: &A::Device) -> Result<Self, SessionError> {
        let m = Whisper::<A>::load_parts(gguf)?;
        let weights = WhisperWeights::<A, A>::load(gguf, &m.0, device, device)?;
        Ok(WhisperTrainer { hp: m.0, weights, mel: m.1, tok: m.2, lang_codes: m.3, lang_token_ids: m.4, device: device.clone() })
    }
}

impl<A: Backend> crate::lora_train::LoraModel<A> for WhisperTrainer<A> {
    fn linears(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<A>)> {
        self.weights.linears_mut()
    }

    /// Mean cross-entropy of the transcript tokens (and the end token) given
    /// the audio and the task prompt, as the decoder is trained upstream:
    /// `<|sot|><|lang|><|transcribe|><|notimestamps|> text <|eot|>`.
    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<A, 1>, SessionError> {
        let hp = &self.hp;
        if audio.len() > hp.fe_n_samples {
            return Err(SessionError::Other(format!(
                "whisper: training clips must fit one window ({:.0} s), got {:.1} s",
                hp.fe_n_samples as f32 / hp.fe_sample_rate as f32,
                audio.len() as f32 / hp.fe_sample_rate as f32
            )));
        }
        let eos_id = if self.tok.eos_id >= 0 { self.tok.eos_id } else { 50257 };
        let mut seq = vec![hp.decoder_start_token_id];
        if hp.cap_lang_detect {
            let lang = language.unwrap_or("en");
            let pos = self.lang_codes.iter().position(|c| c == lang).ok_or_else(|| {
                SessionError::Unsupported(format!("whisper: language '{lang}' not supported by model"))
            })?;
            seq.push(self.lang_token_ids[pos]);
            seq.push(hp.transcribe_token_id);
        }
        seq.push(hp.no_timestamps_token_id);
        let n_prompt = seq.len();
        let text = text.trim();
        if text.is_empty() {
            return Err(SessionError::Other("whisper: empty training transcript".into()));
        }
        seq.extend(self.tok.encode(&format!(" {text}"))?);
        seq.push(eos_id);
        if seq.len() > hp.dec_max_target_positions {
            return Err(SessionError::Other(format!(
                "whisper: transcript is {} tokens, the decoder holds {}",
                seq.len(),
                hp.dec_max_target_positions
            )));
        }

        let n_mels = hp.enc_num_mel_bins;
        let frames = hp.fe_nb_max_frames.max(3000);
        let mut pcm = vec![0.0f32; hp.fe_n_samples];
        pcm[..audio.len()].copy_from_slice(audio);
        let mel_res = self.mel.compute(&pcm, None);
        if mel_res.n_mels != n_mels || mel_res.n_frames == 0 {
            return Err(SessionError::Other("whisper: empty or invalid mel spectrogram".into()));
        }
        let take = mel_res.n_frames.min(frames);
        let mut chunk = vec![0.0f32; n_mels * frames];
        for m in 0..n_mels {
            chunk[m * frames..m * frames + take].copy_from_slice(&mel_res.mel[m * mel_res.n_frames..m * mel_res.n_frames + take]);
        }
        let mel_t = Tensor::<A, 3>::from_data(TensorData::new(chunk, [1, n_mels, frames]), &self.device);
        let enc = encode_mel(&self.weights, hp, mel_t);
        let cross = compute_cross_kv(&self.weights, &enc);
        let mut self_kv = SelfKv::new(hp.dec_n_layers);
        let n_in = seq.len() - 1;
        let logits = decode_step(&self.weights, hp, &cross, &mut self_kv, &seq[..n_in], &self.device);
        // Row `i` predicts `seq[i + 1]`; score from the first text token on.
        let first = n_prompt - 1;
        let logp = burn::tensor::activation::log_softmax(logits.slice([first..n_in, 0..hp.dec_vocab_size]), 1);
        let targets: Vec<i32> = seq[n_prompt..].to_vec();
        let n = targets.len();
        let idx = Tensor::<A, 2, Int>::from_data(TensorData::new(targets, [n, 1]), &self.device);
        Ok(logp.gather(1, idx).mean().neg())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_rules_first_token_must_be_capped_timestamp() {
        let vocab = 51865;
        let no_ts = 50363;
        let ts_begin = 50364;
        let eos = 50257;
        let mut logits = vec![1.0f32; vocab];
        apply_whisper_timestamp_rules(&mut logits, &[], true, no_ts, ts_begin, vocab, eos, 50);
        assert!(logits[..ts_begin as usize]
            .iter()
            .all(|v| v.is_infinite() && *v < 0.0));
        assert!(logits[ts_begin as usize..=(ts_begin + 50) as usize]
            .iter()
            .all(|v| v.is_finite()));
        assert!(logits[(ts_begin + 51) as usize..]
            .iter()
            .all(|v| v.is_infinite() && *v < 0.0));
    }

    #[test]
    fn timestamp_rules_pairing_and_monotonicity() {
        let vocab = 51865;
        let no_ts = 50363;
        let ts_begin = 50364;
        let eos = 50257;

        let mut logits = vec![1.0f32; vocab];
        apply_whisper_timestamp_rules(
            &mut logits,
            &[ts_begin, 100, ts_begin + 50],
            true,
            no_ts,
            ts_begin,
            vocab,
            eos,
            50,
        );
        assert!(logits[100].is_infinite());
        assert!(logits[(ts_begin + 49) as usize].is_infinite());
        assert!(logits[(ts_begin + 50) as usize].is_finite());

        let mut logits2 = vec![1.0f32; vocab];
        apply_whisper_timestamp_rules(
            &mut logits2,
            &[ts_begin, 100, ts_begin + 50, ts_begin + 50],
            true,
            no_ts,
            ts_begin,
            vocab,
            eos,
            50,
        );
        assert!(logits2[ts_begin as usize..].iter().all(|v| v.is_infinite()));
        assert!(logits2[100].is_finite());
    }

    #[test]
    fn compression_ratio_detects_repetition() {
        let diverse: Vec<i32> = (100..200).collect();
        let repeated: Vec<i32> = vec![100, 101, 102].into_iter().cycle().take(100).collect();
        let r_div = compute_compression_ratio(&diverse, 51865);
        let r_rep = compute_compression_ratio(&repeated, 51865);
        assert!(r_rep > r_div, "expected repeated {r_rep} > diverse {r_div}");
        assert!(r_rep > 2.4, "expected repeated ratio {r_rep} > 2.4");
    }

    #[test]
    fn argmax_and_logprob_consistent() {
        let logits = vec![0.0f32, 2.0, 1.0, f32::NEG_INFINITY];
        let (id, lp) = sample_argmax_and_logprob(&logits);
        assert_eq!(id, 1);
        let z = (0.0f64.exp() + 2.0f64.exp() + 1.0f64.exp()).ln() as f32;
        assert!((lp - (2.0 - z)).abs() < 1e-5);
    }

    #[test]
    fn median_filter_smooths_isolated_spike() {
        let row = vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0];
        let filt = median_filter_row(&row, 5);
        assert_eq!(filt, vec![0.0; 7]);
    }

    #[test]
    fn dtw_align_recovers_diagonal_blocks() {
        // 3 tokens x 6 frames; strong negative cost on cols (0..2), (2..4), (4..6)
        let mut cost = vec![0.0f32; 3 * 6];
        cost[0 * 6 + 0] = -5.0;
        cost[0 * 6 + 1] = -5.0;
        cost[1 * 6 + 2] = -5.0;
        cost[1 * 6 + 3] = -5.0;
        cost[2 * 6 + 4] = -5.0;
        cost[2 * 6 + 5] = -5.0;
        let spans = dtw_align_matrix(&cost, 3, 6);
        assert_eq!(spans, vec![(0, 2), (2, 4), (4, 6)]);
    }
}
