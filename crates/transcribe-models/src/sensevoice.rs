//! SenseVoice family (port of transcribe.cpp/src/arch/sensevoice + src/sanm).
//!
//! Non-autoregressive SAN-M encoder (encoders0 + 49 main blocks + 20 TP blocks)
//! with Kaldi HTK fbank + LFR + CMVN frontend, 4-token prefix embedding
//! (language / event+emotion / ITN), sinusoidal PE, and greedy CTC decoding.

use crate::fast_linear::{FastLinear, LinExt};
use transcribe_core::tensor::activation::relu;
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{KaldiFbankFrontend, KaldiFbankParams};
use transcribe_core::gguf::{GgufError, GgufFile};
use std::time::Instant;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, TimestampKind, Transcript, Word,
};
use transcribe_core::tokenizer::Tokenizer;

/// FunASR LayerNorm epsilon (matches `transcribe::sanm::kLayerNormEps`).
pub(crate) const SANM_LAYER_NORM_EPS: f32 = 1e-12;

// ---------------------------------------------------------------------------
// Shared SAN-M primitives (reused by funasr_nano)
// ---------------------------------------------------------------------------

pub(crate) struct SanmBlock<B: Backend> {
    pub norm_attn_w: Tensor<B, 1>,
    pub norm_attn_b: Tensor<B, 1>,
    /// Transposed [d_in, 3 * d_model] for `x @ w_t`.
    pub attn_qkv_w_t: FastLinear<B>,
    pub attn_qkv_b: Tensor<B, 1>,
    /// Transposed [d_model, d_model].
    pub attn_out_w_t: FastLinear<B>,
    pub attn_out_b: Tensor<B, 1>,
    /// Depthwise conv1d kernel [d_model, 1, kernel].
    pub attn_fsmn_w: Tensor<B, 3>,
    pub norm_ffn_w: Tensor<B, 1>,
    pub norm_ffn_b: Tensor<B, 1>,
    /// Transposed [d_model, d_ff].
    pub ffn_fc1_w_t: FastLinear<B>,
    pub ffn_fc1_b: Tensor<B, 1>,
    /// Transposed [d_ff, d_model].
    pub ffn_fc2_w_t: FastLinear<B>,
    pub ffn_fc2_b: Tensor<B, 1>,
}

pub(crate) fn load_1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    expected: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != expected {
        return Err(SessionError::Other(format!(
            "{name}: expected {expected} elements, got {}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [expected]), device))
}

/// Load a 2D linear weight stored in GGUF as `[d_in, d_out]` (row-major `[d_out, d_in]`)
/// and return it transposed as `[d_in, d_out]` for `x @ w_t`.
pub(crate) fn load_linear_t<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    d_in: usize,
    d_out: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, d_in, d_out, device)
}

pub(crate) fn load_sanm_block<B: Backend>(
    gguf: &GgufFile,
    prefix: &str,
    d_in: usize,
    d_model: usize,
    d_ff: usize,
    kernel: usize,
    device: &B::Device,
) -> Result<SanmBlock<B>, SessionError> {
    let fsmn_name = format!("{prefix}.attn.fsmn.weight");
    let fsmn_data = gguf.load_f32(&fsmn_name)?;
    if fsmn_data.len() != d_model * kernel {
        return Err(SessionError::Other(format!(
            "{fsmn_name}: expected {} elements, got {}",
            d_model * kernel,
            fsmn_data.len()
        )));
    }
    // GGUF stores [kernel, 1, d_model] -> row-major [d_model, 1, kernel],
    // matching Burn's conv1d depthwise weight layout [out_channels, in_per_group, kernel].
    let attn_fsmn_w =
        Tensor::from_data(TensorData::new(fsmn_data, [d_model, 1, kernel]), device);

    Ok(SanmBlock {
        norm_attn_w: load_1d(gguf, &format!("{prefix}.norm_attn.weight"), d_in, device)?,
        norm_attn_b: load_1d(gguf, &format!("{prefix}.norm_attn.bias"), d_in, device)?,
        attn_qkv_w_t: load_linear_t(
            gguf,
            &format!("{prefix}.attn.qkv.weight"),
            d_in,
            3 * d_model,
            device,
        )?,
        attn_qkv_b: load_1d(gguf, &format!("{prefix}.attn.qkv.bias"), 3 * d_model, device)?,
        attn_out_w_t: load_linear_t(
            gguf,
            &format!("{prefix}.attn.out.weight"),
            d_model,
            d_model,
            device,
        )?,
        attn_out_b: load_1d(gguf, &format!("{prefix}.attn.out.bias"), d_model, device)?,
        attn_fsmn_w,
        norm_ffn_w: load_1d(gguf, &format!("{prefix}.norm_ffn.weight"), d_model, device)?,
        norm_ffn_b: load_1d(gguf, &format!("{prefix}.norm_ffn.bias"), d_model, device)?,
        ffn_fc1_w_t: load_linear_t(
            gguf,
            &format!("{prefix}.ffn.fc1.weight"),
            d_model,
            d_ff,
            device,
        )?,
        ffn_fc1_b: load_1d(gguf, &format!("{prefix}.ffn.fc1.bias"), d_ff, device)?,
        ffn_fc2_w_t: load_linear_t(
            gguf,
            &format!("{prefix}.ffn.fc2.weight"),
            d_ff,
            d_model,
            device,
        )?,
        ffn_fc2_b: load_1d(gguf, &format!("{prefix}.ffn.fc2.bias"), d_model, device)?,
    })
}

/// LayerNorm along the last dimension (`[T, D]`) with `eps = 1e-12`.
pub(crate) fn sv_layer_norm<B: Backend>(
    x: Tensor<B, 2>,
    gamma: &Tensor<B, 1>,
    beta: &Tensor<B, 1>,
) -> Tensor<B, 2> {
    layer_norm_eps(x, gamma, beta, SANM_LAYER_NORM_EPS)
}

pub(crate) fn layer_norm_eps<B: Backend>(
    x: Tensor<B, 2>,
    gamma: &Tensor<B, 1>,
    beta: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(gamma), Some(beta), eps, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let diff = x - mean;
    let var = diff.clone().powf_scalar(2.0).mean_dim(1);
    let norm = diff / (var + eps).sqrt();
    norm * gamma.clone().unsqueeze::<2>() + beta.clone().unsqueeze::<2>()
}

pub(crate) fn sanm_attention<B: Backend>(
    x: Tensor<B, 2>,
    b: &SanmBlock<B>,
    n_heads: usize,
    d_model: usize,
    kernel: usize,
) -> Tensor<B, 2> {
    let [t, _] = x.dims();
    let head_dim = d_model / n_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let qkv = x.lin(&b.attn_qkv_w_t) + b.attn_qkv_b.clone().unsqueeze::<2>();
    let q = qkv.clone().slice([0..t, 0..d_model]);
    let k = qkv.clone().slice([0..t, d_model..(2 * d_model)]);
    let v = qkv.slice([0..t, (2 * d_model)..(3 * d_model)]);

    // FSMN parallel branch on V: depthwise conv1d (groups = d_model) + residual.
    let pad = (kernel - 1) / 2;
    let v_ncl = v.clone().transpose().unsqueeze::<3>(); // [1, d_model, T]
    let fsmn = conv1d(
        v_ncl,
        b.attn_fsmn_w.clone(),
        None,
        ConvOptions::new([1], [pad], [1], d_model),
    );
    let fsmn = fsmn.squeeze::<2>(0).transpose() + v.clone(); // [T, d_model]

    // Multi-head SDPA.
    let qh = q.reshape([t, n_heads, head_dim]).swap_dims(0, 1); // [H, T, D_h]
    let kh = k.reshape([t, n_heads, head_dim]).swap_dims(0, 1); // [H, T, D_h]
    let vh = v.reshape([t, n_heads, head_dim]).swap_dims(0, 1); // [H, T, D_h]

    let o = crate::fast_ops::attention_heads(qh, kh, vh, scale); // [T, d_model]
    let o = o.lin(&b.attn_out_w_t) + b.attn_out_b.clone().unsqueeze::<2>();

    o + fsmn
}

pub(crate) fn sanm_ffn<B: Backend>(x: Tensor<B, 2>, b: &SanmBlock<B>) -> Tensor<B, 2> {
    let h = x.lin(&b.ffn_fc1_w_t) + b.ffn_fc1_b.clone().unsqueeze::<2>();
    let h = relu(h);
    h.lin(&b.ffn_fc2_w_t) + b.ffn_fc2_b.clone().unsqueeze::<2>()
}

pub(crate) fn sanm_block_projection<B: Backend>(
    x: Tensor<B, 2>,
    b: &SanmBlock<B>,
    n_heads: usize,
    d_model: usize,
    kernel: usize,
) -> Tensor<B, 2> {
    let y = sv_layer_norm(x, &b.norm_attn_w, &b.norm_attn_b);
    let x = sanm_attention(y, b, n_heads, d_model, kernel);
    let z = sv_layer_norm(x.clone(), &b.norm_ffn_w, &b.norm_ffn_b);
    x + sanm_ffn(z, b)
}

pub(crate) fn sanm_block_residual<B: Backend>(
    x: Tensor<B, 2>,
    b: &SanmBlock<B>,
    n_heads: usize,
    d_model: usize,
    kernel: usize,
) -> Tensor<B, 2> {
    let y = sv_layer_norm(x.clone(), &b.norm_attn_w, &b.norm_attn_b);
    let x = x + sanm_attention(y, b, n_heads, d_model, kernel);
    let z = sv_layer_norm(x.clone(), &b.norm_ffn_w, &b.norm_ffn_b);
    x + sanm_ffn(z, b)
}

/// Sinusoidal positional encoding table `[T, depth]`, 1-based positions, split sin/cos halves.
pub(crate) fn build_sinusoidal_pe(depth: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * depth];
    if depth <= 1 || t == 0 {
        return out;
    }
    let half = depth / 2;
    if half <= 1 {
        return out;
    }
    let log_increment = 10000.0f64.ln() / (half - 1) as f64;
    let inv_ts: Vec<f64> = (0..half)
        .map(|k| ((k as f64) * (-log_increment)).exp())
        .collect();
    for i in 0..t {
        let pos = (i + 1) as f64;
        let row = &mut out[i * depth..(i + 1) * depth];
        for k in 0..half {
            let s = pos * inv_ts[k];
            row[k] = s.sin() as f32;
            row[half + k] = s.cos() as f32;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SenseVoice model
// ---------------------------------------------------------------------------

struct SenseVoiceHParams {
    enc_n_blocks: usize,
    enc_tp_blocks: usize,
    enc_d_model: usize,
    enc_d_input: usize,
    enc_n_heads: usize,
    enc_d_ff: usize,
    enc_kernel: usize,
    vocab_size: usize,
    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_upscale_samples: bool,
    fe_lfr_m: usize,
    fe_lfr_n: usize,
    prefix_lang_auto: usize,
    prefix_lang_zh: usize,
    prefix_lang_en: usize,
    prefix_lang_yue: usize,
    prefix_lang_ja: usize,
    prefix_lang_ko: usize,
    prefix_lang_nospeech: usize,
    prefix_withitn: usize,
    prefix_woitn: usize,
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn read_hparams(gguf: &GgufFile, vocab_size: usize) -> Result<SenseVoiceHParams, SessionError> {
    let attn_type = gguf.require_str("stt.sensevoice.encoder.attention_type")?;
    if attn_type != "sanm" {
        return Err(SessionError::Unsupported(format!(
            "sensevoice: unsupported attention_type '{attn_type}'"
        )));
    }
    let fe_type = gguf.require_str("stt.frontend.type")?;
    if fe_type != "kaldi_fbank_lfr" {
        return Err(SessionError::Unsupported(format!(
            "sensevoice: unsupported frontend type '{fe_type}'"
        )));
    }
    let enc_n_blocks = req_u32(gguf, "stt.sensevoice.encoder.n_blocks")?;
    let enc_tp_blocks = req_u32(gguf, "stt.sensevoice.encoder.tp_blocks")?;
    let enc_d_model = req_u32(gguf, "stt.sensevoice.encoder.d_model")?;
    let enc_d_input = req_u32(gguf, "stt.sensevoice.encoder.d_input")?;
    let enc_n_heads = req_u32(gguf, "stt.sensevoice.encoder.n_heads")?;
    let enc_d_ff = req_u32(gguf, "stt.sensevoice.encoder.d_ff")?;
    let enc_kernel = req_u32(gguf, "stt.sensevoice.encoder.kernel_size")?;
    let fe_num_mels = req_u32(gguf, "stt.frontend.num_mels")?;
    let fe_sample_rate = req_u32(gguf, "stt.frontend.sample_rate")?;
    let fe_win_length = req_u32(gguf, "stt.frontend.win_length")?;
    let fe_hop_length = req_u32(gguf, "stt.frontend.hop_length")?;
    let fe_upscale_samples = gguf.get_bool("stt.frontend.upscale_samples").unwrap_or(true);
    let fe_lfr_m = req_u32(gguf, "stt.frontend.lfr_m")?;
    let fe_lfr_n = req_u32(gguf, "stt.frontend.lfr_n")?;

    if enc_n_blocks <= 1
        || enc_d_model == 0
        || enc_n_heads == 0
        || enc_d_model % enc_n_heads != 0
        || enc_kernel == 0
        || enc_kernel % 2 == 0
        || enc_d_input != fe_num_mels * fe_lfr_m
    {
        return Err(SessionError::Other(
            "sensevoice: invalid encoder/frontend hyperparameters".into(),
        ));
    }

    Ok(SenseVoiceHParams {
        enc_n_blocks,
        enc_tp_blocks,
        enc_d_model,
        enc_d_input,
        enc_n_heads,
        enc_d_ff,
        enc_kernel,
        vocab_size,
        fe_num_mels,
        fe_sample_rate,
        fe_win_length,
        fe_hop_length,
        fe_upscale_samples,
        fe_lfr_m,
        fe_lfr_n,
        prefix_lang_auto: req_u32(gguf, "stt.sensevoice.special.lang_auto")?,
        prefix_lang_zh: req_u32(gguf, "stt.sensevoice.special.lang_zh")?,
        prefix_lang_en: req_u32(gguf, "stt.sensevoice.special.lang_en")?,
        prefix_lang_yue: req_u32(gguf, "stt.sensevoice.special.lang_yue")?,
        prefix_lang_ja: req_u32(gguf, "stt.sensevoice.special.lang_ja")?,
        prefix_lang_ko: req_u32(gguf, "stt.sensevoice.special.lang_ko")?,
        prefix_lang_nospeech: req_u32(gguf, "stt.sensevoice.special.lang_nospeech")?,
        prefix_withitn: req_u32(gguf, "stt.sensevoice.special.withitn")?,
        prefix_woitn: req_u32(gguf, "stt.sensevoice.special.woitn")?,
    })
}

pub struct SenseVoice<B: Backend> {
    device: B::Device,
    hp: SenseVoiceHParams,
    tok: Tokenizer,
    frontend: KaldiFbankFrontend,
    /// Prefix embedding table `[16, d_input]` stored on host for fast row gather.
    embed: Vec<f32>,
    encoders0: SanmBlock<B>,
    encoders: Vec<SanmBlock<B>>,
    after_norm_w: Tensor<B, 1>,
    after_norm_b: Tensor<B, 1>,
    tp_encoders: Vec<SanmBlock<B>>,
    tp_norm_w: Tensor<B, 1>,
    tp_norm_b: Tensor<B, 1>,
    ctc_head_w_t: FastLinear<B>,
    ctc_head_b: Tensor<B, 1>,
}

impl<B: Backend> SenseVoice<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let tok = Tokenizer::from_gguf(gguf)?;
        let hp = read_hparams(gguf, tok.vocab_size())?;

        let cmvn_shift = gguf.load_f32("frontend.cmvn.shift")?;
        let cmvn_scale = gguf.load_f32("frontend.cmvn.scale")?;
        if cmvn_shift.len() != hp.enc_d_input || cmvn_scale.len() != hp.enc_d_input {
            return Err(SessionError::Other("sensevoice: CMVN size mismatch".into()));
        }
        let frontend = KaldiFbankFrontend::new(KaldiFbankParams {
            n_mels: hp.fe_num_mels,
            sample_rate: hp.fe_sample_rate,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            lfr_m: hp.fe_lfr_m,
            lfr_n: hp.fe_lfr_n,
            d_input: hp.enc_d_input,
            upscale_samples: hp.fe_upscale_samples,
            apply_cmvn: true,
            cmvn_shift,
            cmvn_scale,
        });

        let embed = gguf.load_f32("enc.embed.weight")?;
        if embed.len() != 16 * hp.enc_d_input {
            return Err(SessionError::Other(format!(
                "sensevoice: enc.embed.weight expected {}, got {}",
                16 * hp.enc_d_input,
                embed.len()
            )));
        }

        let encoders0 = load_sanm_block(
            gguf,
            "enc.encoders0.0",
            hp.enc_d_input,
            hp.enc_d_model,
            hp.enc_d_ff,
            hp.enc_kernel,
            device,
        )?;

        let mut encoders = Vec::with_capacity(hp.enc_n_blocks - 1);
        for i in 0..(hp.enc_n_blocks - 1) {
            encoders.push(load_sanm_block(
                gguf,
                &format!("enc.encoders.{i}"),
                hp.enc_d_model,
                hp.enc_d_model,
                hp.enc_d_ff,
                hp.enc_kernel,
                device,
            )?);
        }

        let after_norm_w = load_1d(gguf, "enc.after_norm.weight", hp.enc_d_model, device)?;
        let after_norm_b = load_1d(gguf, "enc.after_norm.bias", hp.enc_d_model, device)?;

        let mut tp_encoders = Vec::with_capacity(hp.enc_tp_blocks);
        for i in 0..hp.enc_tp_blocks {
            tp_encoders.push(load_sanm_block(
                gguf,
                &format!("enc.tp_encoders.{i}"),
                hp.enc_d_model,
                hp.enc_d_model,
                hp.enc_d_ff,
                hp.enc_kernel,
                device,
            )?);
        }

        let tp_norm_w = load_1d(gguf, "enc.tp_norm.weight", hp.enc_d_model, device)?;
        let tp_norm_b = load_1d(gguf, "enc.tp_norm.bias", hp.enc_d_model, device)?;

        let ctc_head_w_t =
            load_linear_t(gguf, "ctc.head.weight", hp.enc_d_model, hp.vocab_size, device)?;
        let ctc_head_b = load_1d(gguf, "ctc.head.bias", hp.vocab_size, device)?;

        Ok(SenseVoice {
            device: device.clone(),
            hp,
            tok,
            frontend,
            embed,
            encoders0,
            encoders,
            after_norm_w,
            after_norm_b,
            tp_encoders,
            tp_norm_w,
            tp_norm_b,
            ctc_head_w_t,
            ctc_head_b,
        })
    }

    fn resolve_lid_idx(&self, lang: Option<&str>) -> usize {
        match lang {
            None | Some("") | Some("auto") => self.hp.prefix_lang_auto,
            Some("zh") => self.hp.prefix_lang_zh,
            Some("en") => self.hp.prefix_lang_en,
            Some("yue") => self.hp.prefix_lang_yue,
            Some("ja") => self.hp.prefix_lang_ja,
            Some("ko") => self.hp.prefix_lang_ko,
            Some("nospeech") => self.hp.prefix_lang_nospeech,
            _ => self.hp.prefix_lang_auto,
        }
    }

    fn embed_row(&self, idx: usize) -> &[f32] {
        let d = self.hp.enc_d_input;
        &self.embed[idx * d..(idx + 1) * d]
    }

    /// CTC logits `[4 + T_lfr, vocab]`: the language / event+emotion / ITN
    /// prefix rows, then the audio frames.
    fn logits(&self, audio: &[f32], language: Option<&str>, itn: bool) -> Result<Tensor<B, 2>, SessionError> {
        transcribe_core::timing::encode(|| {
            let (feats, t_lfr) = self.frontend.compute(audio);
            if t_lfr == 0 {
                return Err(SessionError::Other("sensevoice: input too short for kaldi fbank".into()));
            }
            let d_in = self.hp.enc_d_input;
            let d_model = self.hp.enc_d_model;
            let t_full = t_lfr + 4;
            let lid_idx = self.resolve_lid_idx(language);
            // ITN defaults to on (transcribe.cpp `TRANSCRIBE_ITN_MODE_DEFAULT -> true`).
            let textnorm_idx = if itn { self.hp.prefix_withitn } else { self.hp.prefix_woitn };

            // Prepend [lid(1), event_emo(2: rows 1, 2), textnorm(1)] to features.
            let mut input = Vec::with_capacity(t_full * d_in);
            input.extend_from_slice(self.embed_row(lid_idx));
            input.extend_from_slice(self.embed_row(1));
            input.extend_from_slice(self.embed_row(2));
            input.extend_from_slice(self.embed_row(textnorm_idx));
            input.extend_from_slice(&feats);

            // Scale by sqrt(d_model) and add sinusoidal PE.
            let scale = (d_model as f32).sqrt();
            let pe = build_sinusoidal_pe(d_in, t_full);
            for (v, &p) in input.iter_mut().zip(pe.iter()) {
                *v = *v * scale + p;
            }

            let (heads, kernel) = (self.hp.enc_n_heads, self.hp.enc_kernel);
            let x = Tensor::<B, 2>::from_data(TensorData::new(input, [t_full, d_in]), &self.device);
            let mut x = sanm_block_projection(x, &self.encoders0, heads, d_model, kernel);
            for blk in &self.encoders {
                x = sanm_block_residual(x, blk, heads, d_model, kernel);
            }
            x = sv_layer_norm(x, &self.after_norm_w, &self.after_norm_b);
            for blk in &self.tp_encoders {
                x = sanm_block_residual(x, blk, heads, d_model, kernel);
            }
            x = sv_layer_norm(x, &self.tp_norm_w, &self.tp_norm_b);
            Ok(x.lin(&self.ctc_head_w_t) + self.ctc_head_b.clone().unsqueeze::<2>())
        })
    }

    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<B>)> {
        fn block<'a, B: Backend>(out: &mut Vec<(String, &'a mut FastLinear<B>)>, p: String, b: &'a mut SanmBlock<B>) {
            out.push((format!("{p}.attn.qkv.weight"), &mut b.attn_qkv_w_t));
            out.push((format!("{p}.attn.out.weight"), &mut b.attn_out_w_t));
            out.push((format!("{p}.ffn.fc1.weight"), &mut b.ffn_fc1_w_t));
            out.push((format!("{p}.ffn.fc2.weight"), &mut b.ffn_fc2_w_t));
        }
        let mut out = Vec::new();
        block(&mut out, "enc.encoders0.0".into(), &mut self.encoders0);
        for (i, b) in self.encoders.iter_mut().enumerate() {
            block(&mut out, format!("enc.encoders.{i}"), b);
        }
        for (i, b) in self.tp_encoders.iter_mut().enumerate() {
            block(&mut out, format!("enc.tp_encoders.{i}"), b);
        }
        out.push(("ctc.head.weight".to_string(), &mut self.ctc_head_w_t));
        out
    }
}

/// LoRA training with the CTC loss (whole model in the CPU autodiff graph,
/// weights in their GGUF storage). Targets are the control tags the model
/// emits for the clip (language, emotion, event, ITN: read off its own
/// greedy path) followed by the transcript, so only the text is taught.
pub(crate) struct SenseVoiceTrainer {
    m: SenseVoice<crate::qlora::Ad>,
}

impl SenseVoiceTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(SenseVoiceTrainer { m: SenseVoice::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for SenseVoiceTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        let logits = m.logits(audio, language, true)?;
        let [t, vocab] = logits.dims();
        let path = greedy_ctc_collapse(&crate::host_vec(&logits), t, vocab);
        let mut targets: Vec<i32> = path.iter().copied().take_while(|&id| m.tok.is_control(id)).collect();
        // SentencePiece unigram; the text follows the tags with no ▁ (the
        // model emits `However`, not `▁However`).
        let text_ids = m.tok.encode_unigram(text.trim(), false);
        if text_ids.is_empty() {
            return Err(SessionError::Other("sensevoice: empty training transcript".into()));
        }
        targets.extend(text_ids);
        crate::lora_train::ctc_loss(logits, &targets, 0, &m.device)
    }
}

fn greedy_ctc_collapse_with_frames(
    logits: &[f32],
    t_full: usize,
    vocab: usize,
) -> Vec<(i32, usize)> {
    let mut out = Vec::new();
    let mut prev: i32 = -1;
    for t in 0..t_full {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let mut best_id = 0i32;
        let mut best_val = row[0];
        for (v, &val) in row.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_id = v as i32;
            }
        }
        if best_id != prev {
            if best_id != 0 {
                out.push((best_id, t));
            }
            prev = best_id;
        }
    }
    out
}

fn greedy_ctc_collapse(logits: &[f32], t_full: usize, vocab: usize) -> Vec<i32> {
    greedy_ctc_collapse_with_frames(logits, t_full, vocab)
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x3040..=0x30FF // Hiragana / Katakana
        | 0x3400..=0x4DBF // CJK Ext A
        | 0x4E00..=0x9FFF // CJK Unified
        | 0xAC00..=0xD7AF // Hangul
        | 0xF900..=0xFAFF // CJK Compatibility
    )
}

/// Group SenseVoice CTC emissions `(id, enc_frame)` into word timestamps.
/// `prefix_frames` (4: lid/emo/event/itn) is subtracted from `enc_frame`.
fn group_sensevoice_words(
    tokens: &[(i32, usize)],
    mut decode_piece: impl FnMut(i32) -> String,
    prefix_frames: usize,
    frame_s: f64,
    clip_secs: f64,
) -> Vec<Word> {
    let mut words = Vec::new();
    let mut cur_word = String::new();
    let mut cur_start = 0.0f64;
    let mut cur_end = 0.0f64;

    for &(id, enc_frame) in tokens {
        let raw = decode_piece(id).replace('\u{2581}', " ");
        if raw.is_empty() {
            continue;
        }
        let af = enc_frame.saturating_sub(prefix_frames);
        let t0 = (af as f64 * frame_s).min(clip_secs);
        let t1 = ((af + 1) as f64 * frame_s).min(clip_secs);
        let first_ch = raw.chars().next();
        let starts_ws = first_ch.is_some_and(char::is_whitespace);
        let starts_cjk = raw.trim_start().chars().next().is_some_and(is_cjk);
        let prev_cjk = cur_word.chars().last().is_some_and(is_cjk);
        let trimmed = raw.trim();

        if (starts_ws || starts_cjk || prev_cjk) && !cur_word.is_empty() {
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
            cur_word.push_str(raw.trim_start());
        } else {
            cur_word.push_str(&raw);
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
    words
}

impl<B: Backend> Session for SenseVoice<B> {
    fn arch(&self) -> &'static str {
        "sensevoice"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Itn | Feature::Timestamps)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("sensevoice: empty audio".into()));
        }
        let t0 = Instant::now();
        let logits = self.logits(audio, params.language.as_deref(), params.itn.resolve(true))?;
        if params.aborted() {
            return Err(SessionError::aborted_empty());
        }
        let t_full = logits.dims()[0];
                let logits_vec: Vec<f32> = crate::host_vec(&logits);

                let token_frames = greedy_ctc_collapse_with_frames(&logits_vec, t_full, self.hp.vocab_size);
                let n_tokens = token_frames.len();

                let mut detected_language = None;
                let user_supplied_lang = params
                    .language
                    .as_deref()
                    .is_some_and(|l| !l.is_empty() && l != "auto");
                if !user_supplied_lang {
                    if let Some(&(first_id, _)) = token_frames.first() {
                        if self.tok.is_control(first_id) {
                            let s = self.tok.decode(&[first_id]);
                            let s = s.strip_prefix(' ').unwrap_or(&s);
                            if let Some(code) =
                                s.strip_prefix("<|").and_then(|r| r.strip_suffix("|>"))
                            {
                                if matches!(code, "zh" | "en" | "yue" | "ja" | "ko") {
                                    detected_language = Some(code.to_string());
                                }
                            }
                        }
                    }
                }

                let text_frames: Vec<(i32, usize)> = token_frames
                    .iter()
                    .copied()
                    .filter(|&(id, _)| !self.tok.is_control(id))
                    .collect();
                // keep_special_tags: the text keeps the <|lang|><|emo|>... tags.
                let text_ids: Vec<i32> = if params.keep_special_tags { token_frames.iter() } else { text_frames.iter() }.map(|&(id, _)| id).collect();
                let all_ids: Vec<i32> = token_frames.iter().map(|&(id, _)| id).collect();
                let full_raw = if all_ids.is_empty() { String::new() } else { self.tok.decode(&all_ids) };
                let raw = if text_ids.is_empty() {
                    String::new()
                } else {
                    self.tok.decode(&text_ids)
                };
                let text = raw.strip_prefix(' ').unwrap_or(&raw).to_string();

                let dur = audio.len() as f64 / self.hp.fe_sample_rate as f64;
                let frame_s = (self.hp.fe_hop_length * self.hp.fe_lfr_n.max(1)) as f64
                    / self.hp.fe_sample_rate.max(1) as f64;
                let words = if matches!(params.timestamps, TimestampKind::None) {
                    Vec::new()
                } else {
                    group_sensevoice_words(
                        &text_frames,
                        |id| self.tok.decode(&[id]),
                        4,
                        frame_s,
                        dur,
                    )
                };
                let (seg_start, seg_end) = if let (Some(first), Some(last)) = (words.first(), words.last()) {
                    (first.start, last.end)
                } else {
                    (0.0, dur)
                };
                let emit_words = !matches!(params.timestamps, TimestampKind::None | TimestampKind::Segment);
                let mut tr = Transcript::new(text.clone());
                tr.raw_text = Some(full_raw);
                if matches!(params.timestamps, TimestampKind::Token | TimestampKind::Auto) {
                    tr.tokens = text_frames
                        .iter()
                        .map(|&(id, f)| {
                            let af = f.saturating_sub(4);
                            transcribe_core::session::Token {
                                id,
                                text: self.tok.decode(&[id]),
                                start: (af as f64 * frame_s).min(dur),
                                end: ((af + 1) as f64 * frame_s).min(dur),
                                p: 1.0,
                                seg_index: Some(0),
                                word_index: None,
                            }
                        })
                        .collect();
                }
                tr.language = detected_language;
                if !token_frames.is_empty() {
                    tr.segments.push(Segment {
                        start: seg_start,
                        end: seg_end,
                        text,
                        words: if emit_words { words } else { Vec::new() },
                        speaker: None,
                    });
                }
                tr.decode_secs = t0.elapsed().as_secs_f64();
                if tr.decode_secs > 0.0 {
                    tr.tokens_per_second = n_tokens as f64 / tr.decode_secs;
                }
                Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoidal_pe_shape_and_first_pos() {
        let pe = build_sinusoidal_pe(8, 3);
        assert_eq!(pe.len(), 24);
        // pos = 1, k = 0: inv_ts[0] = 1.0 -> sin(1.0), cos(1.0)
        assert!((pe[0] - 1.0f32.sin()).abs() < 1e-6);
        assert!((pe[4] - 1.0f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn ctc_collapse_drops_blanks_and_repeats() {
        // 5 frames, vocab 4: argmax -> [0, 2, 2, 0, 2]
        let logits = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 0.0,
            0.0, 0.0, 3.0, 0.0,
            4.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 5.0, 0.0,
        ];
        assert_eq!(greedy_ctc_collapse(&logits, 5, 4), vec![2, 2]);
        assert_eq!(
            greedy_ctc_collapse_with_frames(&logits, 5, 4),
            vec![(2, 1), (2, 4)]
        );
    }

    #[test]
    fn group_sensevoice_words_subtracts_prefix_and_splits_cjk() {
        let toks = vec![(1, 5), (2, 7), (3, 10), (4, 12), (5, 13)];
        let decode = |id: i32| match id {
            1 => "How".to_string(),
            2 => "ever".to_string(),
            3 => " ok".to_string(),
            4 => "你".to_string(),
            5 => "好".to_string(),
            _ => String::new(),
        };
        // 4 prefix frames, 0.06 s/frame, clip 2.0 s
        let words = group_sensevoice_words(&toks, decode, 4, 0.06, 2.0);
        assert_eq!(words.len(), 4);
        assert_eq!(words[0].text, "However");
        assert!((words[0].start - 0.06).abs() < 1e-6); // frame 5 - 4 = 1
        assert!((words[0].end - 0.24).abs() < 1e-6);   // (7 - 4 + 1) * 0.06
        assert_eq!(words[1].text, "ok");
        assert!((words[1].start - 0.36).abs() < 1e-6); // (10 - 4) * 0.06
        assert_eq!(words[2].text, "你");
        assert!((words[2].start - 0.48).abs() < 1e-6); // (12 - 4) * 0.06
        assert_eq!(words[3].text, "好");
        assert!((words[3].start - 0.54).abs() < 1e-6); // (13 - 4) * 0.06
    }
}
