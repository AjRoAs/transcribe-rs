//! Voxtral (2507) family — Whisper-large-v3 encoder + 4x projector + Llama/Ministral LM.
//!
//! Port of transcribe.cpp's `src/arch/voxtral/` (voxtral-mini-3b-2507,
//! voxtral-small-24b-2507).

use crate::fast_linear::{FastLinear, LinExt};
use crate::qwen3_asr::{decode_prepared, embed_prompt, BatchSeq, DecVariant, KvCache, PromptPiece, Qwen3DecConfig, Qwen3Decoder};
use std::time::Instant;

use crate::fast_ops::{attention, gelu};
use transcribe_core::backend::Backend;
use transcribe_core::backend::Cpu;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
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
    attn_q: crate::fast_linear::FastLinear<B>,
    attn_k: crate::fast_linear::FastLinear<B>,
    attn_v: crate::fast_linear::FastLinear<B>,
    attn_out: crate::fast_linear::FastLinear<B>,
    norm_ffn_w: Tensor<B, 1>,
    norm_ffn_b: Tensor<B, 1>,
    fc1: crate::fast_linear::FastLinear<B>,
    fc2: crate::fast_linear::FastLinear<B>,
}

/// Encoder and projector weights (the LLM decoder is a shared
/// [`Qwen3Decoder`] on the host backend).
struct VoxtralWeights<B: Backend> {
    conv0_w: Tensor<B, 3>, // [d_model, n_mels, 3]
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 3>, // [d_model, d_model, 3]
    conv1_b: Tensor<B, 1>,
    pos_emb_w: Tensor<B, 2>, // [max_source_positions, d_model]
    ln_post_w: Tensor<B, 1>,
    ln_post_b: Tensor<B, 1>,
    enc_blocks: Vec<EncBlock<B>>,

    proj_linear_1_w_t: FastLinear<B>, // [proj_in, dec_hidden]
    proj_linear_2_w_t: FastLinear<B>, // [dec_hidden, dec_hidden]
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
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, expected_in, expected_out, device)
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
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(w), Some(b), eps, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let diff = x - mean;
    let var = diff.clone().powf_scalar(2.0).mean_dim(1);
    let normed = diff / (var + eps).sqrt();
    let [_, d] = normed.dims();
    normed * w.clone().reshape([1, d]) + b.clone().reshape([1, d])
}

// ---------------------------------------------------------------------------
// Model struct & Session impl
// ---------------------------------------------------------------------------

pub struct Voxtral<B: Backend> {
    hp: VoxtralHParams,
    tok: Tokenizer,
    specials: PromptSpecials,
    mel: MelFrontend,
    w: VoxtralWeights<B>,
    device: B::Device,
    /// Mistral LM (no qk-norm, untied `dec.output` head) on the host.
    decoder: Qwen3Decoder<Cpu>,
    dec_device: <Cpu as Backend>::Device,
}

/// `x / sqrt(mean(x^2) + eps) * w` per row of `dim`.
pub(crate) fn rms_norm_rows(x: &[f32], dim: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(dim) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        out.extend(row.iter().zip(w).map(|(v, g)| v * inv * g));
    }
    out
}

pub(crate) fn softmax_row(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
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

        // Host: 4-bit weights stay packed; device: transposed f32 tensors.
        let lin = |stem: &str, bias: bool, i: usize, o: usize| {
            let b = format!("{stem}.bias");
            crate::fast_linear::FastLinear::<B>::load(gguf, &format!("{stem}.weight"), bias.then_some(b.as_str()), i, o, device)
        };
        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), d, device)?,
                norm_attn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.bias"), d, device)?,
                attn_q: lin(&format!("enc.blocks.{i}.attn.q"), true, d, d)?,
                attn_k: lin(&format!("enc.blocks.{i}.attn.k"), false, d, d)?,
                attn_v: lin(&format!("enc.blocks.{i}.attn.v"), true, d, d)?,
                attn_out: lin(&format!("enc.blocks.{i}.attn.out"), true, d, d)?,
                norm_ffn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.weight"), d, device)?,
                norm_ffn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.bias"), d, device)?,
                fc1: lin(&format!("enc.blocks.{i}.ffn.fc1"), true, d, ff)?,
                fc2: lin(&format!("enc.blocks.{i}.ffn.fc2"), true, ff, d)?,
            });
        }

        let dh = hp.dec_hidden;
        let proj_linear_1_w_t = load_linear_t(gguf, "proj.linear_1.weight", hp.proj_in, dh, device)?;
        let proj_linear_2_w_t = load_linear_t(gguf, "proj.linear_2.weight", dh, dh, device)?;

        let dec_device = <Cpu as Backend>::Device::default();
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
                variant: DecVariant { qk_norm: false, head: Some("dec.output.weight"), ..Default::default() },
            },
            "dec.blocks",
            &dec_device,
        )?;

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
            },
            device: device.clone(),
            decoder,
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
            let q = b.attn_q.forward(y.clone());
            let k = b.attn_k.forward(y.clone());
            let v = b.attn_v.forward(y);

            let o = b.attn_out.forward(attention(q, k, v, n_heads, scale));
            x = x + o;

            let y = layer_norm_2d(x.clone(), &b.norm_ffn_w, &b.norm_ffn_b, K_ENC_LN_EPS);
            let ffn = b.fc2.forward(gelu(b.fc1.forward(y)));
            x = x + ffn;
        }

        let x = layer_norm_2d(x, &self.w.ln_post_w, &self.w.ln_post_b, K_ENC_LN_EPS);
        let n_audio = self.hp.audio_tokens_per_chunk();
        let grouped = x.reshape([n_audio, self.hp.proj_in]);
        let p = gelu(grouped.lin(&self.w.proj_linear_1_w_t));
        p.lin(&self.w.proj_linear_2_w_t)
    }

    /// Projected audio embeddings `[n_audio, dec_hidden]` (row-major) of a
    /// clip, padded to whole encoder chunks.
    fn audio_rows(&self, audio: &[f32]) -> Result<Vec<f32>, SessionError> {
        transcribe_core::timing::encode(|| {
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
            Ok(crate::host_vec(&Tensor::cat(audio_embeds_chunks, 0)))
        })
    }

    fn build_prompt(&self, n_audio: usize, params: &RunParams) -> Result<(Vec<i32>, usize, usize), SessionError> {
        let s = self.specials;
        let mut ids = vec![s.bos, s.inst, s.begin_audio];
        let prefix_len = ids.len();
        ids.extend(std::iter::repeat_n(self.hp.audio_token_id, n_audio));

        let terms = transcribe_core::prompting::terms(&params.phrases);
        for t in &terms {
            transcribe_core::prompting::check_plain_text(&self.tok, t, "vocabulary")?;
        }
        let instruction = match params.task {
            Task::Translate => {
                let mut s = format!(
                    "Translate this to {}.",
                    lang_name_for(params.target_language.as_deref())
                );
                if !terms.is_empty() {
                    s.push_str(&format!(" Keywords: {}", terms.join(", ")));
                }
                Some(s)
            }
            Task::Instruct => params.prompt.clone().map(|mut p| {
                if !terms.is_empty() {
                    p.push_str(&format!("\nKeywords: {}", terms.join(", ")));
                }
                p
            }),
            Task::Transcribe => {
                if terms.is_empty() {
                    None
                } else {
                    let lang_hint = params
                        .language
                        .as_deref()
                        .filter(|l| !l.is_empty())
                        .map(|l| format!(" in {}", lang_name_for(Some(l))))
                        .unwrap_or_default();
                    Some(format!(
                        "Transcribe the audio{lang_hint}. Keywords: {}",
                        terms.join(", ")
                    ))
                }
            }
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

impl<B: Backend> Voxtral<B> {
    /// Prompt of one clip: template ids around the projected audio rows,
    /// and the prompt length.
    fn prompt_pieces(&self, audio: &[f32], params: &RunParams) -> Result<(Vec<PromptPiece>, usize), SessionError> {
        let rows = self.audio_rows(audio)?;
        let n_audio = rows.len() / self.hp.dec_hidden;
        let (ids, prefix_len, _) = self.build_prompt(n_audio, params)?;
        let t_prompt = ids.len();
        let pieces = vec![
            PromptPiece::Ids(ids[..prefix_len].to_vec()),
            PromptPiece::Rows(rows),
            PromptPiece::Ids(ids[prefix_len + n_audio..].to_vec()),
        ];
        Ok((pieces, t_prompt))
    }

    /// Encode and prefill one clip: the sequence to decode, its duration
    /// and start time.
    fn prepare(&self, audio: &[f32], params: &RunParams) -> Result<(BatchSeq<Cpu>, (f64, Instant)), SessionError> {
        let t0 = Instant::now();
        let (pieces, t_prompt) = self.prompt_pieces(audio, params)?;
        let model_max = self.hp.dec_max_position_embeddings;
        if t_prompt + K_DECODE_BUDGET_MIN > model_max {
            return Err(SessionError::Other(format!("voxtral: input too long ({t_prompt} + {K_DECODE_BUDGET_MIN} > {model_max})")));
        }
        let n_audio_rows = pieces.iter().map(|p| if let PromptPiece::Rows(r) = p { r.len() / self.hp.dec_hidden } else { 0 }).sum::<usize>();
        let default_budget = (n_audio_rows * 2).max(K_DECODE_BUDGET_MIN).min(model_max - t_prompt);
        let max_new = params.max_tokens.unwrap_or(default_budget).min(model_max - t_prompt);
        let x = embed_prompt(&self.decoder, &pieces, 1.0, &self.dec_device);
        let mut kv = KvCache::new(self.hp.dec_n_layers);
        let logits = self.decoder.forward_last_logits(x, 0, &mut kv, &self.dec_device)?;
        let mut rng = crate::SampleRng::new(0x564f_5854_5201);
        let next = crate::sample_f32(&logits, params.temperature, &mut rng);
        if std::env::var_os("TRANSCRIBE_TIMINGS").is_some() {
            eprintln!("voxtral timings: mel+encode+prefill={:.0} ms ({t_prompt} tokens)", t0.elapsed().as_secs_f64() * 1e3);
        }
        let seq = BatchSeq { kv, pos: t_prompt, next, generated: Vec::new(), max_new };
        Ok((seq, (audio.len() as f64 / self.hp.fe_sample_rate as f64, t0)))
    }
}

/// LoRA training of the decoder: the inference model builds the prompt
/// (encoder on its path), a [`crate::qwen3_asr::Qwen3Decoder`] loaded from
/// the same GGUF (Mistral layout: no qk-norm, untied head) scores the
/// answer.
pub(crate) struct VoxtralFamily {
    m: Voxtral<Cpu>,
}

impl VoxtralFamily {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(VoxtralFamily { m: Voxtral::<Cpu>::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::PromptFamily for VoxtralFamily {
    fn decoder(&self) -> &crate::qwen3_asr::Qwen3Decoder<Cpu> {
        &self.m.decoder
    }

    /// The transcription prompt (`lang:` when the sample names one) and
    /// the transcript + EOS.
    fn train_example(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, Vec<i32>), SessionError> {
        let m = &self.m;
        let params = RunParams { language: language.map(str::to_string), ..Default::default() };
        let (pieces, _) = m.prompt_pieces(audio, &params)?;
        let mut targets = m.tok.encode(text.trim())?;
        targets.push(m.specials.eos);
        Ok((pieces, targets))
    }
}

impl<B: Backend> Session for Voxtral<B> {
    fn arch(&self) -> &'static str {
        "voxtral"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Instruct | Feature::Vocabulary)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        self.run_batch(&[audio], params).pop().expect("one result per clip")
    }

    /// Clips encoded and prefilled one by one, then decoded in lockstep
    /// (transcribe.cpp's batched voxtral decode).
    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        let prepared = audios
            .iter()
            .map(|a| if a.is_empty() { Err(SessionError::Other(String::new())) } else { self.prepare(a, params) })
            .collect();
        let eos = self.specials.eos;
        let (done, aborted) = decode_prepared(&self.decoder, prepared, 1.0, params.temperature, params.spec_drafts, &|t| t == eos, params.abort.as_ref(), &self.dec_device);
        done.into_iter()
            .zip(audios)
            .map(|(r, a)| {
                if a.is_empty() {
                    return Ok(Transcript::new(String::new()));
                }
                let (seq, (duration, t0)) = r?;
                let text = self.tok.decode(&seq.generated).trim().to_string();
                let mut tr = Transcript::new(text.clone());
                tr.language = params.language.clone();
                tr.decode_secs = t0.elapsed().as_secs_f64();
                if tr.decode_secs > 0.0 {
                    tr.tokens_per_second = seq.generated.len() as f64 / tr.decode_secs;
                }
                if !text.is_empty() {
                    tr.segments.push(Segment { start: 0.0, end: duration, text, words: Vec::new(), speaker: None });
                }
                Ok(tr)
            })
            .map(|r| transcribe_core::session::partial(r, aborted))
            .collect()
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
    fn rms_norm_and_softmax_rows() {
        let y = rms_norm_rows(&[3.0, 4.0], 2, &[1.0, 2.0], 0.0);
        let r = (12.5f32).sqrt();
        assert!((y[0] - 3.0 / r).abs() < 1e-6 && (y[1] - 8.0 / r).abs() < 1e-6);
        let mut p = [1.0f32, 2.0, 3.0];
        softmax_row(&mut p);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6 && p[2] > p[1] && p[1] > p[0]);
    }

    #[test]
    fn layer_norm_shape() {
        let device = <Cpu as Backend>::Device::default();
        let x: Tensor<Cpu, 2> =
            Tensor::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]), &device);
        let w: Tensor<Cpu, 1> = Tensor::from_data(TensorData::new(vec![1.0f32, 1.0], [2]), &device);
        let b: Tensor<Cpu, 1> = Tensor::from_data(TensorData::new(vec![0.0f32, 0.0], [2]), &device);
        assert_eq!(layer_norm_2d(x, &w, &b, 1e-5).dims(), [2, 2]);
    }
}
