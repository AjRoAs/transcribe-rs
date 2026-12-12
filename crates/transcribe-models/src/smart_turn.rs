//! Smart Turn v3 (Pipecat) family (port of `transcribe.cpp/src/arch/smart_turn/`).
//!
//! End-of-turn detector (TURN role, clip model):
//! - Takes the last `max_audio_samples` (default 8 s = 128,000 samples at 16 kHz),
//!   left zero-padded to `max_audio_samples`.
//! - Optional zero-mean, unit-variance normalization over the whole window
//!   (padding included, `WhisperFeatureExtractor(do_normalize=True)`).
//! - Whisper log-mel frontend (Slaney filterbank, periodic Hann window, reflect pad,
//!   per-utterance log10 clamp `(max - 8)` then `(x + 4) / 4`, dropping trailing frame).
//! - Whisper encoder (2-layer Conv1d stem + learned positional embeddings + N pre-LN
//!   transformer blocks + final LayerNorm).
//! - Attention pooling: `softmax_t(Linear -> Tanh -> Linear) @ enc_out`.
//! - Classifier MLP: `Linear -> LayerNorm -> GELU -> Linear -> GELU -> Linear -> Sigmoid`.

use crate::fast_ops::Mm;
use std::time::Instant;

use burn::tensor::activation::sigmoid;
use crate::fast_ops::{gelu, softmax};
use burn::tensor::backend::Backend;
use crate::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Tensor, TensorData};

use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile};
use transcribe_core::session::{Feature, RunParams, Session, SessionError, Transcript};

const K_LN_EPS: f32 = 1e-5;
const K_CLS_NORM_EPS: f32 = 1e-5;

// ---- HParams ----------------------------------------------------------------

#[derive(Debug, Clone)]
struct SmartTurnHParams {
    // Whisper encoder hparams
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    enc_ffn_dim: usize,
    enc_num_mel_bins: usize,
    enc_max_source_positions: usize,

    // Whisper frontend hparams
    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,

    // Smart Turn clip & head hparams
    max_audio_samples: usize,
    threshold: f32,
    waveform_normalize: bool,
    waveform_normalize_eps: f32,
    pool_hidden: usize,
    cls_hidden0: usize,
    cls_hidden1: usize,
    cls_norm_eps: f32,
}

impl SmartTurnHParams {
    fn n_mel_frames(&self) -> usize {
        self.max_audio_samples / self.fe_hop_length
    }

    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let enc_n_layers = req_u32(gguf, "stt.smart_turn.encoder.n_layers")?;
        let enc_d_model = req_u32(gguf, "stt.smart_turn.encoder.d_model")?;
        let enc_n_heads = req_u32(gguf, "stt.smart_turn.encoder.n_heads")?;
        let enc_ffn_dim = req_u32(gguf, "stt.smart_turn.encoder.ffn_dim")?;
        let enc_num_mel_bins = req_u32(gguf, "stt.smart_turn.encoder.num_mel_bins")?;
        let enc_max_source_positions =
            req_u32(gguf, "stt.smart_turn.encoder.max_source_positions")?;
        let max_audio_samples = req_u32(gguf, "stt.smart_turn.max_audio_samples")?;

        let enc_activation = gguf
            .get_str("stt.smart_turn.encoder.activation")
            .unwrap_or("gelu");
        let threshold = req_f32(gguf, "stt.smart_turn.threshold")?;
        let waveform_normalize = gguf
            .get_bool("stt.smart_turn.waveform_normalize")
            .unwrap_or(true);
        let waveform_normalize_eps = req_f32(gguf, "stt.smart_turn.waveform_normalize_eps")?;

        // Shared Whisper frontend metadata (read_whisper_frontend_hparams)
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

        // Validate encoder hparams
        if enc_n_layers == 0
            || enc_d_model == 0
            || enc_n_heads == 0
            || enc_ffn_dim == 0
            || enc_num_mel_bins == 0
            || enc_max_source_positions == 0
            || enc_d_model % enc_n_heads != 0
        {
            return Err(SessionError::Other("smart_turn: invalid encoder hparams".into()));
        }
        if enc_activation != "gelu" {
            return Err(SessionError::Other(format!(
                "smart_turn: unsupported encoder activation '{enc_activation}'"
            )));
        }

        // Validate frontend hparams
        if fe_num_mels == 0
            || fe_sample_rate == 0
            || fe_n_fft == 0
            || fe_win_length == 0
            || fe_hop_length == 0
        {
            return Err(SessionError::Other(
                "smart_turn: frontend dimensions must be positive".into(),
            ));
        }
        if fe_win_length != fe_n_fft
            || fe_type != "mel"
            || (fe_window != "hann" && fe_window != "hann_periodic")
            || fe_normalize != "whisper_logmel"
            || fe_mel_norm != "slaney"
            || fe_pad_mode != "reflect"
            || !fe_center
            || fe_dither != 0.0
        {
            return Err(SessionError::Other(
                "smart_turn: unsupported frontend config".into(),
            ));
        }
        if fe_num_mels != enc_num_mel_bins || fe_sample_rate != 16000 {
            return Err(SessionError::Other(format!(
                "smart_turn: front end does not match encoder ({fe_num_mels} mels, {fe_sample_rate} Hz)"
            )));
        }

        // Window must map to exactly 2 * max_source_positions mel frames
        if max_audio_samples == 0
            || max_audio_samples % fe_hop_length != 0
            || max_audio_samples / fe_hop_length != 2 * enc_max_source_positions
        {
            return Err(SessionError::Other(format!(
                "smart_turn: max_audio_samples {max_audio_samples} does not give {} mel frames",
                2 * enc_max_source_positions
            )));
        }
        if !(threshold >= 0.0 && threshold <= 1.0) || !(waveform_normalize_eps > 0.0) {
            return Err(SessionError::Other(
                "smart_turn: invalid threshold or normalisation eps".into(),
            ));
        }

        // Infer head hidden widths from GGUF tensor shapes (ggml ne = [in, out])
        let pool_hidden = tensor_out_dim(gguf, "head.pool.0.weight", enc_d_model)?;
        let cls_hidden0 = tensor_out_dim(gguf, "head.cls.0.weight", enc_d_model)?;
        let cls_hidden1 = tensor_out_dim(gguf, "head.cls.4.weight", cls_hidden0)?;

        Ok(SmartTurnHParams {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_ffn_dim,
            enc_num_mel_bins,
            enc_max_source_positions,
            fe_num_mels,
            fe_sample_rate,
            fe_n_fft,
            fe_win_length,
            fe_hop_length,
            fe_pre_emphasis,
            fe_f_min,
            fe_f_max,
            max_audio_samples,
            threshold,
            waveform_normalize,
            waveform_normalize_eps,
            pool_hidden,
            cls_hidden0,
            cls_hidden1,
            cls_norm_eps: K_CLS_NORM_EPS,
        })
    }
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    gguf.get_f32(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_str<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a str, SessionError> {
    gguf.get_str(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn tensor_out_dim(
    gguf: &GgufFile,
    name: &str,
    expected_in: usize,
) -> Result<usize, SessionError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| SessionError::Gguf(GgufError::UnknownTensor(name.to_string())))?;
    if info.dims.len() != 2 || info.dims[0] != expected_in || info.dims[1] == 0 {
        return Err(SessionError::Other(format!(
            "smart_turn: tensor {name} dims {:?} invalid (expected [{expected_in}, >0])",
            info.dims
        )));
    }
    Ok(info.dims[1])
}

// ---- Primitive layers -------------------------------------------------------

struct Linear<B: Backend> {
    /// Stored transposed as `[in_dim, out_dim]` for `x.mm(w_t)`.
    w_t: Tensor<B, 2>,
    b: Option<Tensor<B, 1>>,
}

impl<B: Backend> Linear<B> {
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let y = x.mm(self.w_t.clone());
        match &self.b {
            Some(b) => y + b.clone().unsqueeze::<2>(),
            None => y,
        }
    }
}

struct LayerNormW<B: Backend> {
    w: Tensor<B, 1>,
    b: Tensor<B, 1>,
    eps: f32,
}

impl<B: Backend> LayerNormW<B> {
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let (var, mean) = x.clone().var_mean_bias(1);
        let norm = (x - mean) / (var + self.eps).sqrt();
        norm * self.w.clone().unsqueeze::<2>() + self.b.clone().unsqueeze::<2>()
    }
}

// ---- Weights ----------------------------------------------------------------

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

struct EncoderWeights<B: Backend> {
    conv0_w: Tensor<B, 3>, // [d_model, n_mels, 3]
    conv0_b: Tensor<B, 1>, // [d_model]
    conv1_w: Tensor<B, 3>, // [d_model, d_model, 3]
    conv1_b: Tensor<B, 1>, // [d_model]
    pos_emb: Tensor<B, 2>, // [max_source_positions, d_model]
    blocks: Vec<EncBlock<B>>,
    final_norm: LayerNormW<B>,
}

struct HeadWeights<B: Backend> {
    pool0: Linear<B>,     // d_model -> pool_hidden
    pool2: Linear<B>,     // pool_hidden -> 1
    cls0: Linear<B>,      // d_model -> cls_hidden0
    cls1: LayerNormW<B>,  // cls_hidden0
    cls4: Linear<B>,      // cls_hidden0 -> cls_hidden1
    cls6: Linear<B>,      // cls_hidden1 -> 1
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
            "smart_turn: tensor {name} len {} != expected {len}",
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
            "smart_turn: tensor {name} len {} != expected {rows}x{cols}",
            data.len()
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
            "smart_turn: tensor {name} len {} != expected {d0}x{d1}x{d2}",
            data.len()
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
    // GGUF stores [out_dim, in_dim] row-major (ggml ne = [in_dim, out_dim]).
    let w = load_2d::<B>(gguf, w_name, out_dim, in_dim, device)?;
    let b = match b_name {
        Some(bn) => Some(load_1d::<B>(gguf, bn, out_dim, device)?),
        None => None,
    };
    Ok(Linear { w_t: crate::transpose_contiguous(w), b })
}

fn load_ln<B: Backend>(
    gguf: &GgufFile,
    w_name: &str,
    b_name: &str,
    dim: usize,
    eps: f32,
    device: &B::Device,
) -> Result<LayerNormW<B>, SessionError> {
    Ok(LayerNormW {
        w: load_1d::<B>(gguf, w_name, dim, device)?,
        b: load_1d::<B>(gguf, b_name, dim, device)?,
        eps,
    })
}

impl<B: Backend> EncoderWeights<B> {
    fn load(
        gguf: &GgufFile,
        hp: &SmartTurnHParams,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let d = hp.enc_d_model;
        let n_mel = hp.enc_num_mel_bins;
        let enc_ff = hp.enc_ffn_dim;
        let src_pos = hp.enc_max_source_positions;

        let conv0_w = load_3d::<B>(gguf, "enc.conv.0.weight", d, n_mel, 3, device)?;
        let conv0_b = load_1d::<B>(gguf, "enc.conv.0.bias", d, device)?;
        let conv1_w = load_3d::<B>(gguf, "enc.conv.1.weight", d, d, 3, device)?;
        let conv1_b = load_1d::<B>(gguf, "enc.conv.1.bias", d, device)?;

        let pos_emb = load_2d::<B>(gguf, "enc.pos_emb.weight", src_pos, d, device)?;
        let final_norm = load_ln::<B>(
            gguf,
            "enc.final_norm.weight",
            "enc.final_norm.bias",
            d,
            K_LN_EPS,
            device,
        )?;

        let mut blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            blocks.push(EncBlock {
                norm_attn: load_ln::<B>(
                    gguf,
                    &format!("enc.blocks.{i}.norm_attn.weight"),
                    &format!("enc.blocks.{i}.norm_attn.bias"),
                    d,
                    K_LN_EPS,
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
                    K_LN_EPS,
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

        Ok(EncoderWeights {
            conv0_w,
            conv0_b,
            conv1_w,
            conv1_b,
            pos_emb,
            blocks,
            final_norm,
        })
    }
}

impl<B: Backend> HeadWeights<B> {
    fn load(
        gguf: &GgufFile,
        hp: &SmartTurnHParams,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let d = hp.enc_d_model;
        let pool0 = load_linear::<B>(
            gguf,
            "head.pool.0.weight",
            Some("head.pool.0.bias"),
            d,
            hp.pool_hidden,
            device,
        )?;
        let pool2 = load_linear::<B>(
            gguf,
            "head.pool.2.weight",
            Some("head.pool.2.bias"),
            hp.pool_hidden,
            1,
            device,
        )?;
        let cls0 = load_linear::<B>(
            gguf,
            "head.cls.0.weight",
            Some("head.cls.0.bias"),
            d,
            hp.cls_hidden0,
            device,
        )?;
        let cls1 = load_ln::<B>(
            gguf,
            "head.cls.1.weight",
            "head.cls.1.bias",
            hp.cls_hidden0,
            hp.cls_norm_eps,
            device,
        )?;
        let cls4 = load_linear::<B>(
            gguf,
            "head.cls.4.weight",
            Some("head.cls.4.bias"),
            hp.cls_hidden0,
            hp.cls_hidden1,
            device,
        )?;
        let cls6 = load_linear::<B>(
            gguf,
            "head.cls.6.weight",
            Some("head.cls.6.bias"),
            hp.cls_hidden1,
            1,
            device,
        )?;

        Ok(HeadWeights { pool0, pool2, cls0, cls1, cls4, cls6 })
    }
}

// ---- Forward pass -----------------------------------------------------------

fn split_heads<B: Backend>(x: Tensor<B, 2>, n_heads: usize, head_dim: usize) -> Tensor<B, 3> {
    let [t, _] = x.dims();
    x.reshape([t, n_heads, head_dim]).swap_dims(0, 1)
}

fn mha_encoder<B: Backend>(
    q: Tensor<B, 3>, // [n_heads, T, head_dim]
    k: Tensor<B, 3>, // [n_heads, T, head_dim]
    v: Tensor<B, 3>, // [n_heads, T, head_dim]
    head_dim: usize,
) -> Tensor<B, 2> {
    let [n_heads, t, _] = q.dims();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let scores = q.mm_scaled(k.swap_dims(1, 2), scale);
    let attn = softmax(scores, 2);
    let out = attn.mm(v); // [n_heads, T, head_dim]
    out.swap_dims(0, 1).reshape([t, n_heads * head_dim])
}

fn encode_mel<B: Backend>(
    w: &EncoderWeights<B>,
    hp: &SmartTurnHParams,
    mel: Tensor<B, 3>, // [1, n_mels, T]
) -> Tensor<B, 2> {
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
        w.pos_emb.clone()
    } else {
        w.pos_emb.clone().slice([0..t_enc, 0..d_model])
    };
    let mut x = x + pos;

    let n_heads = hp.enc_n_heads;
    let head_dim = d_model / n_heads;
    for b in &w.blocks {
        let h = b.norm_attn.forward(x.clone());
        let q = split_heads(b.attn_q.forward(h.clone()), n_heads, head_dim);
        let k = split_heads(b.attn_k.forward(h.clone()), n_heads, head_dim);
        let v = split_heads(b.attn_v.forward(h), n_heads, head_dim);
        let attn = b.attn_out.forward(mha_encoder(q, k, v, head_dim));
        x = x + attn;

        let h = b.norm_ffn.forward(x.clone());
        let ffn = b.ffn_fc2.forward(gelu(b.ffn_fc1.forward(h)));
        x = x + ffn;
    }
    w.final_norm.forward(x)
}

/// Attention pooling + classifier MLP + sigmoid.
/// `enc`: `[T_enc, d_model]` -> scalar probability `[1, 1]`.
fn forward_head<B: Backend>(h: &HeadWeights<B>, enc: Tensor<B, 2>) -> Tensor<B, 2> {
    // Attention pooling: softmax over time of Linear -> Tanh -> Linear.
    let a = h.pool0.forward(enc.clone()).tanh(); // [T, pool_hidden]
    let a = h.pool2.forward(a); // [T, 1]
    let weights = softmax(a.swap_dims(0, 1), 1); // [1, T]
    let pooled = weights.mm(enc); // [1, d_model]

    // Classifier (Dropout is identity at inference).
    let x = h.cls0.forward(pooled); // [1, cls_hidden0]
    let x = h.cls1.forward(x); // LayerNorm [1, cls_hidden0]
    let x = gelu(x);
    let x = gelu(h.cls4.forward(x)); // [1, cls_hidden1]
    let logit = h.cls6.forward(x); // [1, 1]
    sigmoid(logit)
}

/// Crop PCM to the last `max_audio_samples`.
fn crop_audio(audio: &[f32], max_audio_samples: usize) -> &[f32] {
    if audio.len() > max_audio_samples {
        &audio[audio.len() - max_audio_samples..]
    } else {
        audio
    }
}

/// Left zero-pad `pcm` to `max_audio_samples`, then optionally apply
/// HF's `zero_mean_unit_var_norm` over the entire window (padding included).
fn prepare_window(
    pcm: &[f32],
    max_audio_samples: usize,
    waveform_normalize: bool,
    waveform_normalize_eps: f32,
) -> Vec<f32> {
    let mut window = vec![0.0f32; max_audio_samples];
    let n = pcm.len().min(max_audio_samples);
    window[max_audio_samples - n..].copy_from_slice(&pcm[pcm.len() - n..]);
    if !waveform_normalize {
        return window;
    }
    let n_f64 = max_audio_samples as f64;
    let sum: f64 = window.iter().map(|&v| v as f64).sum();
    let mean = sum / n_f64;
    let var: f64 = window
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n_f64;
    let inv = 1.0 / (var + waveform_normalize_eps as f64).sqrt();
    for v in &mut window {
        *v = ((*v as f64 - mean) * inv) as f32;
    }
    window
}

fn resolve_threshold(threshold: f64, model_threshold: f32) -> Result<f64, SessionError> {
    if threshold.is_nan() || threshold > 1.0 {
        return Err(SessionError::Other(format!(
            "smart_turn: invalid threshold {threshold} (must be <= 1.0 and not NaN)"
        )));
    }
    if threshold >= 0.0 {
        Ok(threshold)
    } else {
        Ok(model_threshold as f64)
    }
}

// ---- Public SmartTurn Session -----------------------------------------------

pub struct SmartTurn<B: Backend> {
    hp: SmartTurnHParams,
    encoder: EncoderWeights<B>,
    head: HeadWeights<B>,
    mel: MelFrontend,
    device: B::Device,
}

impl<B: Backend> SmartTurn<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = SmartTurnHParams::from_gguf(gguf)?;

        // Verify and load baked frontend buffers (mirrors install_mel in model.cpp).
        let fb_elems = hp.fe_num_mels * (hp.fe_n_fft / 2 + 1);
        let fb = gguf.load_f32("frontend.mel_filterbank")?;
        if fb.len() != fb_elems {
            return Err(SessionError::Other(format!(
                "smart_turn: frontend.mel_filterbank len {} != expected {fb_elems}",
                fb.len()
            )));
        }
        let win = gguf.load_f32("frontend.window")?;
        if win.len() != hp.fe_n_fft {
            return Err(SessionError::Other(format!(
                "smart_turn: frontend.window len {} != expected {}",
                win.len(),
                hp.fe_n_fft
            )));
        }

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
        let mel = MelFrontend::new(mel_cfg);
        let encoder = EncoderWeights::load(gguf, &hp, device)?;
        let head = HeadWeights::load(gguf, &hp, device)?;

        Ok(SmartTurn {
            hp,
            encoder,
            head,
            mel,
            device: device.clone(),
        })
    }

    /// Recommended end-of-turn probability cut-off from GGUF metadata.
    pub fn default_threshold(&self) -> f64 {
        self.hp.threshold as f64
    }
}

impl<B: Backend> Session for SmartTurn<B> {
    fn arch(&self) -> &'static str {
        "smart_turn"
    }

    fn supports(&self, _feature: Feature) -> bool {
        false
    }

    fn turn(&mut self, audio: &[f32], threshold: f64) -> Result<f64, SessionError> {
        if audio.is_empty() || !audio.iter().all(|v| v.is_finite()) {
            return Err(SessionError::Other(
                "smart_turn: audio must be non-empty and finite".into(),
            ));
        }
        let _resolved_threshold = resolve_threshold(threshold, self.hp.threshold)?;

        let pcm = crop_audio(audio, self.hp.max_audio_samples);
        let window = prepare_window(
            pcm,
            self.hp.max_audio_samples,
            self.hp.waveform_normalize,
            self.hp.waveform_normalize_eps,
        );

        let mel_res = self.mel.compute(&window, None);
        let expected_t = self.hp.n_mel_frames();
        if mel_res.n_mels != self.hp.enc_num_mel_bins || mel_res.n_frames != expected_t {
            return Err(SessionError::Other(format!(
                "smart_turn: front end gave [{}, {}], expected [{}, {expected_t}]",
                mel_res.n_mels, mel_res.n_frames, self.hp.enc_num_mel_bins
            )));
        }

        let mel_tensor = Tensor::<B, 3>::from_data(
            TensorData::new(mel_res.mel, [1, mel_res.n_mels, mel_res.n_frames]),
            &self.device,
        );
        let enc = encode_mel(&self.encoder, &self.hp, mel_tensor);
        let prob_t = forward_head(&self.head, enc);
        let prob_vec: Vec<f32> = prob_t
            .to_data()
            .to_vec()
            .map_err(|e| SessionError::Other(format!("smart_turn: read prob failed: {e:?}")))?;
        let p = prob_vec
            .first()
            .copied()
            .ok_or_else(|| SessionError::Other("smart_turn: empty prob output".into()))?;
        if !p.is_finite() {
            return Err(SessionError::Other(
                "smart_turn: non-finite probability output".into(),
            ));
        }
        Ok(p as f64)
    }

    fn run(&mut self, audio: &[f32], _params: &RunParams) -> Result<Transcript, SessionError> {
        let t0 = Instant::now();
        let p = self.turn(audio, -1.0)?;
        let threshold = self.hp.threshold as f64;
        let ended = p >= threshold;
        let text = format!("p={p:.6} ended={ended} threshold={threshold:.4}");
        Ok(Transcript {
            text,
            segments: Vec::new(),
            language: None,
            tokens_per_second: 0.0,
            decode_secs: t0.elapsed().as_secs_f64(),
        })
    }
}

// ---- Unit tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32>;

    #[test]
    fn prepare_window_left_pads_and_normalizes() {
        let pcm = [1.0f32, 3.0, 5.0, 7.0];
        // Without normalization: exact left zero-padding
        let raw = prepare_window(&pcm, 8, false, 1e-7);
        assert_eq!(raw, vec![0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 5.0, 7.0]);

        // With normalization: zero mean and unit variance over full window
        let norm = prepare_window(&pcm, 8, true, 1e-7);
        assert_eq!(norm.len(), 8);
        let mean: f64 = norm.iter().map(|&v| v as f64).sum::<f64>() / 8.0;
        let var: f64 = norm
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / 8.0;
        assert!(mean.abs() < 1e-5, "mean={mean}");
        assert!((var - 1.0).abs() < 1e-4, "var={var}");
        // Left-padded entries must all be equal and negative
        assert!(norm[0] < 0.0);
        assert!((norm[0] - norm[3]).abs() < 1e-6);
    }

    #[test]
    fn crop_audio_takes_tail() {
        let audio = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(crop_audio(&audio, 3), &[3.0, 4.0, 5.0]);
        assert_eq!(crop_audio(&audio, 5), &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(crop_audio(&audio, 8), &[1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn resolve_threshold_validation() {
        assert!((resolve_threshold(-1.0, 0.5).unwrap() - 0.5).abs() < 1e-9);
        assert!((resolve_threshold(0.0, 0.5).unwrap() - 0.0).abs() < 1e-9);
        assert!((resolve_threshold(0.75, 0.5).unwrap() - 0.75).abs() < 1e-9);
        assert!((resolve_threshold(1.0, 0.5).unwrap() - 1.0).abs() < 1e-9);
        assert!(resolve_threshold(1.01, 0.5).is_err());
        assert!(resolve_threshold(f64::NAN, 0.5).is_err());
    }

    fn erf_f64(x: f64) -> f64 {
        // Abramowitz & Stegun 7.1.26 (max error ~1.5e-7)
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        sign * (1.0 - poly * (-ax * ax).exp())
    }

    fn gelu_f64(x: f64) -> f64 {
        0.5 * x * (1.0 + erf_f64(x / std::f64::consts::SQRT_2))
    }

    fn make_linear(
        w_out_in: &[f32],
        b: &[f32],
        in_dim: usize,
        out_dim: usize,
        device: &<TestBackend as Backend>::Device,
    ) -> Linear<TestBackend> {
        let w = Tensor::<TestBackend, 2>::from_data(
            TensorData::new(w_out_in.to_vec(), [out_dim, in_dim]),
            device,
        );
        let bias = Tensor::<TestBackend, 1>::from_data(TensorData::new(b.to_vec(), [out_dim]), device);
        Linear { w_t: w.transpose(), b: Some(bias) }
    }

    #[test]
    fn head_forward_exact_math() {
        let device = Default::default();
        // d_model=4, pool_hidden=3, cls_hidden0=3, cls_hidden1=2, T=2
        let pool0_w = [
            0.1f32, -0.2, 0.3, 0.4,
            -0.5, 0.2, 0.1, -0.3,
            0.25, 0.15, -0.1, 0.2,
        ];
        let pool0_b = [0.05f32, -0.1, 0.2];
        let pool2_w = [0.6f32, -0.4, 0.3];
        let pool2_b = [0.1f32];
        let cls0_w = [
            0.3f32, -0.1, 0.2, 0.5,
            -0.2, 0.4, -0.3, 0.1,
            0.1, 0.2, 0.3, -0.4,
        ];
        let cls0_b = [0.0f32, 0.1, -0.05];
        let cls1_w = [1.1f32, 0.9, 1.2];
        let cls1_b = [0.05f32, -0.05, 0.1];
        let cls4_w = [0.5f32, -0.3, 0.2, -0.4, 0.6, 0.1];
        let cls4_b = [0.1f32, -0.2];
        let cls6_w = [0.8f32, -0.7];
        let cls6_b = [0.15f32];

        let head = HeadWeights::<TestBackend> {
            pool0: make_linear(&pool0_w, &pool0_b, 4, 3, &device),
            pool2: make_linear(&pool2_w, &pool2_b, 3, 1, &device),
            cls0: make_linear(&cls0_w, &cls0_b, 4, 3, &device),
            cls1: LayerNormW {
                w: Tensor::from_data(TensorData::new(cls1_w.to_vec(), [3]), &device),
                b: Tensor::from_data(TensorData::new(cls1_b.to_vec(), [3]), &device),
                eps: K_CLS_NORM_EPS,
            },
            cls4: make_linear(&cls4_w, &cls4_b, 3, 2, &device),
            cls6: make_linear(&cls6_w, &cls6_b, 2, 1, &device),
        };

        let enc_data = [0.5f32, -0.2, 0.8, 0.1, -0.3, 0.7, -0.1, 0.4]; // [2, 4]
        let enc = Tensor::<TestBackend, 2>::from_data(TensorData::new(enc_data.to_vec(), [2, 4]), &device);
        let prob_vec: Vec<f32> = forward_head(&head, enc).to_data().to_vec().unwrap();
        let got = prob_vec[0] as f64;

        // Pure f64 reference calculation
        let mut scores = [0.0f64; 2];
        for t in 0..2 {
            let mut h = [0.0f64; 3];
            for o in 0..3 {
                let mut s = pool0_b[o] as f64;
                for i in 0..4 {
                    s += pool0_w[o * 4 + i] as f64 * enc_data[t * 4 + i] as f64;
                }
                h[o] = s.tanh();
            }
            let mut sc = pool2_b[0] as f64;
            for i in 0..3 {
                sc += pool2_w[i] as f64 * h[i];
            }
            scores[t] = sc;
        }
        let m = scores[0].max(scores[1]);
        let e0 = (scores[0] - m).exp();
        let e1 = (scores[1] - m).exp();
        let w = [e0 / (e0 + e1), e1 / (e0 + e1)];
        let mut pooled = [0.0f64; 4];
        for i in 0..4 {
            pooled[i] = w[0] * enc_data[i] as f64 + w[1] * enc_data[4 + i] as f64;
        }
        let mut c0 = [0.0f64; 3];
        for o in 0..3 {
            let mut s = cls0_b[o] as f64;
            for i in 0..4 {
                s += cls0_w[o * 4 + i] as f64 * pooled[i];
            }
            c0[o] = s;
        }
        let mean = (c0[0] + c0[1] + c0[2]) / 3.0;
        let var = c0.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 3.0;
        let mut c1 = [0.0f64; 3];
        for i in 0..3 {
            let n = (c0[i] - mean) / (var + K_CLS_NORM_EPS as f64).sqrt();
            c1[i] = gelu_f64(n * cls1_w[i] as f64 + cls1_b[i] as f64);
        }
        let mut c4 = [0.0f64; 2];
        for o in 0..2 {
            let mut s = cls4_b[o] as f64;
            for i in 0..3 {
                s += cls4_w[o * 3 + i] as f64 * c1[i];
            }
            c4[o] = gelu_f64(s);
        }
        let logit = cls6_b[0] as f64 + cls6_w[0] as f64 * c4[0] + cls6_w[1] as f64 * c4[1];
        let expected = 1.0 / (1.0 + (-logit).exp());

        assert!(
            (got - expected).abs() < 1e-5,
            "head prob mismatch: got={got}, expected={expected}"
        );
    }

    #[test]
    fn end_to_end_tiny_model_forward() {
        let device = Default::default();
        // Tiny Whisper-like config: n_fft=16, hop=8, max_audio_samples=64 -> T=8 mel frames, T_enc=4
        let n_mels = 8usize;
        let d = 4usize;
        let ff = 8usize;
        let max_pos = 4usize;
        let hp = SmartTurnHParams {
            enc_n_layers: 1,
            enc_d_model: d,
            enc_n_heads: 2,
            enc_ffn_dim: ff,
            enc_num_mel_bins: n_mels,
            enc_max_source_positions: max_pos,
            fe_num_mels: n_mels,
            fe_sample_rate: 16000,
            fe_n_fft: 16,
            fe_win_length: 16,
            fe_hop_length: 8,
            fe_pre_emphasis: 0.0,
            fe_f_min: 0.0,
            fe_f_max: 8000.0,
            max_audio_samples: 64,
            threshold: 0.5,
            waveform_normalize: true,
            waveform_normalize_eps: 1e-7,
            pool_hidden: 4,
            cls_hidden0: 4,
            cls_hidden1: 2,
            cls_norm_eps: K_CLS_NORM_EPS,
        };
        let mel = MelFrontend::new(MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: 8000.0,
            pad_mode: PadMode::Reflect,
            window_type: WindowType::HannPeriodic,
            normalize: NormalizeMode::PerUtterance,
            ..MelConfig::default()
        });

        let zeros_1d = |n| Tensor::<TestBackend, 1>::zeros([n], &device);
        let ones_1d = |n| Tensor::<TestBackend, 1>::ones([n], &device);
        let small_lin = |in_d, out_d, bias: bool| Linear {
            w_t: Tensor::<TestBackend, 2>::full([in_d, out_d], 0.05, &device),
            b: if bias { Some(zeros_1d(out_d)) } else { None },
        };
        let ln = |dim| LayerNormW {
            w: ones_1d(dim),
            b: zeros_1d(dim),
            eps: K_LN_EPS,
        };

        let encoder = EncoderWeights {
            conv0_w: Tensor::full([d, n_mels, 3], 0.05, &device),
            conv0_b: zeros_1d(d),
            conv1_w: Tensor::full([d, d, 3], 0.05, &device),
            conv1_b: zeros_1d(d),
            pos_emb: Tensor::zeros([max_pos, d], &device),
            blocks: vec![EncBlock {
                norm_attn: ln(d),
                attn_q: small_lin(d, d, true),
                attn_k: small_lin(d, d, false),
                attn_v: small_lin(d, d, true),
                attn_out: small_lin(d, d, true),
                norm_ffn: ln(d),
                ffn_fc1: small_lin(d, ff, true),
                ffn_fc2: small_lin(ff, d, true),
            }],
            final_norm: ln(d),
        };
        let head = HeadWeights {
            pool0: small_lin(d, 4, true),
            pool2: small_lin(4, 1, true),
            cls0: small_lin(d, 4, true),
            cls1: ln(4),
            cls4: small_lin(4, 2, true),
            cls6: small_lin(2, 1, true),
        };
        let mut model = SmartTurn { hp, encoder, head, mel, device };

        assert_eq!(model.arch(), "smart_turn");
        assert!(!model.supports(Feature::Timestamps));
        assert!(!model.supports(Feature::Streaming));
        assert!(model.turn(&[], -1.0).is_err());
        assert!(model.turn(&[f32::NAN; 16], -1.0).is_err());
        assert!(model.turn(&[0.1; 16], 1.5).is_err());

        // Shorter than max_audio_samples (left zero-padded)
        let short_audio: Vec<f32> = (0..32).map(|i| (i as f32 * 0.2).sin()).collect();
        let p_short = model.turn(&short_audio, -1.0).unwrap();
        assert!(p_short.is_finite() && p_short > 0.0 && p_short < 1.0, "p_short={p_short}");

        // Longer than max_audio_samples (tail-cropped)
        let long_audio: Vec<f32> = (0..128).map(|i| (i as f32 * 0.1).cos()).collect();
        let tr = model.run(&long_audio, &RunParams::default()).unwrap();
        assert!(tr.text.contains("p="), "unexpected text: {}", tr.text);
        assert!(tr.text.contains("ended="), "unexpected text: {}", tr.text);
        assert!(tr.decode_secs >= 0.0);
    }
}
