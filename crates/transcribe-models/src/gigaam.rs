//! GigaAM family (v3-ctc, v3-rnnt, v3-e2e-ctc, v3-e2e-rnnt, v4-e2e-rnnt,
//! multilingual-v2-e2e-rnnt) — pure Rust port of
//! `transcribe.cpp/src/arch/gigaam/`.
//!
//! Supports both encoder architectures (Conformer with pre-projection rotary
//! attention and Zapformer with Conv2d+ConvNeXt frontend, multi-stage
//! downsampling, gated attention, and optional FiLM/fusion language
//! conditioning) and both decoder heads (RNN-T LSTM+Joint and CTC).
//!
//! Zapformer models with a causal frontend also stream: they were trained for
//! chunks of 160, 320 and 640 ms, and [`ZapStream`] keeps what a chunk needs
//! of the ones before it.

use crate::fast_linear::{FastLinear, LinBiasExt, LinExt};
use crate::fast_ops::Mm;
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::{sigmoid, silu, softmax};
use transcribe_core::backend::Backend;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, StreamExt, StreamSession, TimestampKind, Token, Transcript,
    Word,
};
use transcribe_core::phrase_boost::PhraseBoost;
use transcribe_core::tokenizer::Tokenizer;

const CONFORMER_LN_EPS: f32 = 1e-5;
const ZAP_RMS_EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadKind {
    Rnnt,
    Ctc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderKind {
    Conformer,
    Zapformer,
}

#[derive(Debug, Clone)]
pub struct ZapformerStageHParams {
    pub n_layers: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub qdim: usize,
    pub vdim: usize,
    pub ff_mult: usize,
    pub conv_kernel: usize,
    pub downsampling: usize,
    pub input_scale: f32,
    pub residual_scales: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GigaamHParams {
    pub head_kind: HeadKind,
    pub encoder_kind: EncoderKind,

    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_d_ff: usize,
    pub enc_conv_kernel: usize,
    pub enc_subsampling_factor: usize,
    pub enc_subs_kernel_size: usize,
    pub enc_pos_emb_max_len: usize,
    pub enc_feat_in: usize,

    pub zap_causal_frontend: bool,
    pub zap_swish: bool,
    pub zap_fe_channels: [usize; 3],
    pub zap_stages: Vec<ZapformerStageHParams>,
    pub zap_out_norm_scale: f32,
    pub zap_out_norm_eps: f32,
    pub zap_rope_base: f32,
    pub zap_max_downsampling: usize,

    pub language_codes: Vec<String>,
    pub language_dim: usize,
    pub film_layers: Vec<usize>,

    pub pred_hidden: usize,
    pub pred_n_layers: usize,
    pub pred_vocab: usize,
    pub joint_hidden: usize,
    pub joint_n_classes: usize,
    pub rnnt_max_symbols: usize,

    pub head_feat_in: usize,
    pub head_n_classes: usize,

    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_log_clamp_min: f32,
    pub fe_log_clamp_max: f32,
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("gigaam: missing u32 KV '{key}'")))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    gguf.get_f32(key)
        .ok_or_else(|| SessionError::Other(format!("gigaam: missing f32 KV '{key}'")))
}

fn req_i32_arr(gguf: &GgufFile, key: &str) -> Result<Vec<i32>, SessionError> {
    gguf.get_i32_array(key)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| SessionError::Other(format!("gigaam: missing i32 array KV '{key}'")))
}

fn req_f32_arr(gguf: &GgufFile, key: &str) -> Result<Vec<f32>, SessionError> {
    gguf.get_f32_array(key)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| SessionError::Other(format!("gigaam: missing f32 array KV '{key}'")))
}

fn read_hparams(gguf: &GgufFile) -> Result<GigaamHParams, SessionError> {
    let head_kind = match gguf.require_str("stt.gigaam.head_kind")? {
        "rnnt" => HeadKind::Rnnt,
        "ctc" => HeadKind::Ctc,
        other => return Err(SessionError::Other(format!("gigaam: unsupported head_kind '{other}'"))),
    };
    let encoder_kind = match gguf.get_str("stt.gigaam.encoder.type").unwrap_or("conformer") {
        "conformer" => EncoderKind::Conformer,
        "zapformer" => EncoderKind::Zapformer,
        other => return Err(SessionError::Other(format!("gigaam: unsupported encoder.type '{other}'"))),
    };

    let enc_n_layers = req_u32(gguf, "stt.gigaam.encoder.n_layers")?;
    let enc_d_model = req_u32(gguf, "stt.gigaam.encoder.d_model")?;
    let enc_subsampling_factor = req_u32(gguf, "stt.gigaam.encoder.subsampling_factor")?;
    let enc_feat_in = req_u32(gguf, "stt.gigaam.encoder.feat_in")?;

    let mut enc_n_heads = 0;
    let mut enc_d_ff = 0;
    let mut enc_conv_kernel = 0;
    let mut enc_subs_kernel_size = 0;
    let mut enc_pos_emb_max_len = 5000;

    let mut zap_causal_frontend = true;
    let mut zap_swish = false;
    let mut zap_fe_channels = [16, 32, 64];
    let mut zap_stages = Vec::new();
    let mut zap_out_norm_scale = 0.2;
    let mut zap_out_norm_eps = 0.1;
    let mut zap_rope_base = 10000.0;
    let mut zap_max_downsampling = 1;

    if encoder_kind == EncoderKind::Conformer {
        enc_n_heads = req_u32(gguf, "stt.gigaam.encoder.n_heads")?;
        enc_d_ff = req_u32(gguf, "stt.gigaam.encoder.d_ff")?;
        enc_conv_kernel = req_u32(gguf, "stt.gigaam.encoder.conv_kernel")?;
        enc_subs_kernel_size = req_u32(gguf, "stt.gigaam.encoder.subs_kernel_size")?;
        enc_pos_emb_max_len = req_u32(gguf, "stt.gigaam.encoder.pos_emb_max_len")?;
        if enc_n_heads == 0 || enc_d_model % enc_n_heads != 0 {
            return Err(SessionError::Other("gigaam: d_model not divisible by n_heads".into()));
        }
    } else {
        let act = gguf.get_str("stt.gigaam.encoder.activation").unwrap_or("silu");
        if act != "silu" && act != "swish" {
            return Err(SessionError::Other(format!("gigaam: unsupported Zapformer activation '{act}'")));
        }
        zap_swish = act == "swish";
        zap_causal_frontend = gguf.get_bool("stt.gigaam.encoder.causal_frontend").unwrap_or(true);
        zap_out_norm_scale = req_f32(gguf, "stt.gigaam.encoder.out_norm.scale")?;
        zap_out_norm_eps = req_f32(gguf, "stt.gigaam.encoder.out_norm.eps")?;
        zap_rope_base = req_f32(gguf, "stt.gigaam.encoder.rope_base")?;
        let fe_ch = req_i32_arr(gguf, "stt.gigaam.encoder.frontend_channels")?;
        if fe_ch.len() != 3 {
            return Err(SessionError::Other("gigaam: frontend_channels must have 3 elements".into()));
        }
        zap_fe_channels = [fe_ch[0] as usize, fe_ch[1] as usize, fe_ch[2] as usize];
        let st_layers = req_i32_arr(gguf, "stt.gigaam.encoder.stage_layers")?;
        let st_dims = req_i32_arr(gguf, "stt.gigaam.encoder.stage_dims")?;
        let st_heads = req_i32_arr(gguf, "stt.gigaam.encoder.stage_heads")?;
        let st_qdim = req_i32_arr(gguf, "stt.gigaam.encoder.stage_qdim")?;
        let st_vdim = req_i32_arr(gguf, "stt.gigaam.encoder.stage_vdim")?;
        let st_ff = req_i32_arr(gguf, "stt.gigaam.encoder.stage_ff_mult")?;
        let st_conv = req_i32_arr(gguf, "stt.gigaam.encoder.stage_conv_kernel")?;
        let st_ds = req_i32_arr(gguf, "stt.gigaam.encoder.stage_downsampling")?;
        let st_in_scales = req_f32_arr(gguf, "stt.gigaam.encoder.stage_input_scales")?;
        let n_stages = st_layers.len();
        for s in 0..n_stages {
            let residual_scales = req_f32_arr(gguf, &format!("stt.gigaam.encoder.stage_{s}.residual_scales"))?;
            let ds = st_ds[s] as usize;
            zap_max_downsampling = zap_max_downsampling.max(ds);
            zap_stages.push(ZapformerStageHParams {
                n_layers: st_layers[s] as usize,
                dim: st_dims[s] as usize,
                n_heads: st_heads[s] as usize,
                qdim: st_qdim[s] as usize,
                vdim: st_vdim[s] as usize,
                ff_mult: st_ff[s] as usize,
                conv_kernel: st_conv[s] as usize,
                downsampling: ds,
                input_scale: st_in_scales[s],
                residual_scales,
            });
        }
    }

    let mut language_codes = Vec::new();
    let mut language_dim = 0;
    let mut film_layers = Vec::new();
    if let Some(codes) = gguf.get_string_array("stt.gigaam.language.codes") {
        language_codes = codes.into_iter().map(|s| s.to_string()).collect();
        language_dim = req_u32(gguf, "stt.gigaam.language.embedding_dim")?;
        film_layers = req_i32_arr(gguf, "stt.gigaam.language.film_layers")?
            .into_iter()
            .map(|v| v as usize)
            .collect();
    }

    let mut pred_hidden = 0;
    let mut pred_n_layers = 0;
    let mut pred_vocab = 0;
    let mut joint_hidden = 0;
    let mut joint_n_classes = 0;
    let mut rnnt_max_symbols = 10;
    let mut head_feat_in = 0;
    let mut head_n_classes = 0;

    if head_kind == HeadKind::Rnnt {
        pred_hidden = req_u32(gguf, "stt.gigaam.predictor.hidden")?;
        pred_n_layers = req_u32(gguf, "stt.gigaam.predictor.n_layers")?;
        pred_vocab = req_u32(gguf, "stt.gigaam.predictor.vocab")?;
        joint_hidden = req_u32(gguf, "stt.gigaam.joint.hidden")?;
        joint_n_classes = req_u32(gguf, "stt.gigaam.joint.num_classes")?;
        rnnt_max_symbols = gguf
            .get_i32("stt.gigaam.rnnt.max_symbols")
            .or_else(|| gguf.get_u32("stt.gigaam.rnnt.max_symbols").map(|v| v as i32))
            .unwrap_or(10) as usize;
    } else {
        head_feat_in = req_u32(gguf, "stt.gigaam.head.feat_in")?;
        head_n_classes = req_u32(gguf, "stt.gigaam.head.num_classes")?;
    }

    let fe_num_mels = req_u32(gguf, "stt.frontend.num_mels")?;
    let fe_sample_rate = req_u32(gguf, "stt.frontend.sample_rate")?;
    let fe_n_fft = req_u32(gguf, "stt.frontend.n_fft")?;
    let fe_win_length = req_u32(gguf, "stt.frontend.win_length")?;
    let fe_hop_length = req_u32(gguf, "stt.frontend.hop_length")?;
    let fe_log_clamp_min = req_f32(gguf, "stt.frontend.log_clamp_min")?;
    let fe_log_clamp_max = req_f32(gguf, "stt.frontend.log_clamp_max")?;

    Ok(GigaamHParams {
        head_kind,
        encoder_kind,
        enc_n_layers,
        enc_d_model,
        enc_n_heads,
        enc_d_ff,
        enc_conv_kernel,
        enc_subsampling_factor,
        enc_subs_kernel_size,
        enc_pos_emb_max_len,
        enc_feat_in,
        zap_causal_frontend,
        zap_swish,
        zap_fe_channels,
        zap_stages,
        zap_out_norm_scale,
        zap_out_norm_eps,
        zap_rope_base,
        zap_max_downsampling,
        language_codes,
        language_dim,
        film_layers,
        pred_hidden,
        pred_n_layers,
        pred_vocab,
        joint_hidden,
        joint_n_classes,
        rnnt_max_symbols,
        head_feat_in,
        head_n_classes,
        fe_num_mels,
        fe_sample_rate,
        fe_n_fft,
        fe_win_length,
        fe_hop_length,
        fe_log_clamp_min,
        fe_log_clamp_max,
    })
}

// ---------------------------------------------------------------------------
// GigaAM Mel Frontend (mixed-radix FFT for n_fft=320)
// ---------------------------------------------------------------------------

/// Twiddle tables of [`mixed_radix_fft`] for one size: the radix-2
/// factors of every level and the cos/sin table of the odd-size DFT at the
/// bottom, computed once with the same expressions the transform used to
/// evaluate per call (results are bit-identical; n_fft = 320 spent ~2000
/// `sincos` per frame).
struct FftTables {
    /// Per radix-2 level, outermost first: `(n, cos, sin)` for `k < n / 2`.
    levels: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// Odd base size and its `(cos, sin)` of `theta(k * j)`, `[k * n + j]`.
    base: usize,
    dft: Vec<(f64, f64)>,
}

impl FftTables {
    fn new(mut n: usize) -> Self {
        let mut levels = Vec::new();
        while n > 1 && n % 2 == 0 {
            let step = -2.0 * std::f64::consts::PI / (n as f64);
            let (re, im) = (0..n / 2)
                .map(|k| {
                    let theta = step * (k as f64);
                    (theta.cos() as f32, theta.sin() as f32)
                })
                .unzip();
            levels.push((n, re, im));
            n /= 2;
        }
        let two_pi = -2.0 * std::f64::consts::PI / (n as f64);
        let dft = (0..n * n)
            .map(|kj| {
                let theta = two_pi * ((kj / n) * (kj % n)) as f64;
                (theta.cos(), theta.sin())
            })
            .collect();
        FftTables { levels, base: n, dft }
    }
}

fn dft_naive(input: &[f32], n: usize, out: &mut [f32], table: &[(f64, f64)]) {
    for k in 0..n {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for j in 0..n {
            let (c, s) = table[k * n + j];
            let v = input[j] as f64;
            re += v * c;
            im += v * s;
        }
        out[2 * k] = re as f32;
        out[2 * k + 1] = im as f32;
    }
}

/// Complex DFT of the real `input` (length `n`) into interleaved `out`
/// (`2 * n`): radix-2 decimation in time down to an odd size, then a direct
/// DFT.
#[cfg(test)]
fn mixed_radix_fft(input: &[f32], n: usize, out: &mut [f32]) {
    fft_level(input, out, &FftTables::new(n), 0);
}

fn fft_level(input: &[f32], out: &mut [f32], t: &FftTables, level: usize) {
    let n = input.len();
    if n == 1 {
        out[0] = input[0];
        out[1] = 0.0;
        return;
    }
    if level == t.levels.len() {
        debug_assert_eq!(n, t.base);
        dft_naive(input, n, out, &t.dft);
        return;
    }
    let half = n / 2;
    let mut even = vec![0.0f32; half];
    let mut odd = vec![0.0f32; half];
    for i in 0..half {
        even[i] = input[2 * i];
        odd[i] = input[2 * i + 1];
    }
    let mut even_fft = vec![0.0f32; n];
    let mut odd_fft = vec![0.0f32; n];
    fft_level(&even, &mut even_fft, t, level + 1);
    fft_level(&odd, &mut odd_fft, t, level + 1);
    let (_, w_re, w_im) = &t.levels[level];
    for k in 0..half {
        let (w_re, w_im) = (w_re[k], w_im[k]);
        let re_o = odd_fft[2 * k];
        let im_o = odd_fft[2 * k + 1];
        let tr = w_re * re_o - w_im * im_o;
        let ti = w_re * im_o + w_im * re_o;
        out[2 * k] = even_fft[2 * k] + tr;
        out[2 * k + 1] = even_fft[2 * k + 1] + ti;
        out[2 * (k + half)] = even_fft[2 * k] - tr;
        out[2 * (k + half) + 1] = even_fft[2 * k + 1] - ti;
    }
}

struct GigaamMel {
    n_mels: usize,
    n_fft: usize,
    win_length: usize,
    hop_length: usize,
    n_freq: usize,
    clamp_min: f32,
    clamp_max: f32,
    hann: Vec<f32>,
    mel_fb: Vec<f32>, // [n_mels, n_freq]
    fft: FftTables,
}

impl GigaamMel {
    /// Returns `(mel [n_mels * n_frames], n_frames)` in `[n_mels, n_frames]` row-major.
    fn compute(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        transcribe_core::timing::mel(|| self.compute_untimed(pcm))
    }

    fn compute_untimed(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        if pcm.len() < self.win_length {
            return (Vec::new(), 0);
        }
        use rayon::prelude::*;
        let n_frames = (pcm.len() - self.win_length) / self.hop_length + 1;
        let mut power = vec![0.0f32; n_frames * self.n_freq];
        // Frames are independent: one (input, output) scratch pair per task.
        power.par_chunks_mut(self.n_freq).enumerate().for_each_init(
            || (vec![0.0f32; self.n_fft], vec![0.0f32; 2 * self.n_fft]),
            |(fft_in, fft_out), (t, p_row)| {
                let start = t * self.hop_length;
                fft_in.fill(0.0);
                for k in 0..self.win_length {
                    fft_in[k] = pcm[start + k] * self.hann[k];
                }
                fft_level(fft_in, fft_out, &self.fft, 0);
                for k in 0..self.n_freq {
                    let re = fft_out[2 * k];
                    let im = fft_out[2 * k + 1];
                    p_row[k] = re * re + im * im;
                }
            },
        );
        let mut out = vec![0.0f32; self.n_mels * n_frames];
        out.par_chunks_mut(n_frames).enumerate().for_each(|(m, row)| {
            let filt = &self.mel_fb[m * self.n_freq..(m + 1) * self.n_freq];
            for (t, o) in row.iter_mut().enumerate() {
                let p_row = &power[t * self.n_freq..(t + 1) * self.n_freq];
                let mut acc = 0.0f32;
                for k in 0..self.n_freq {
                    acc += filt[k] * p_row[k];
                }
                *o = acc.clamp(self.clamp_min, self.clamp_max).ln();
            }
        });
        (out, n_frames)
    }
}

// ---------------------------------------------------------------------------
// Tensor loading helpers
// ---------------------------------------------------------------------------

fn load_t1<B: Backend>(gguf: &GgufFile, name: &str, len: usize, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!("gigaam: tensor '{name}' len {} != {len}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, [len]), device))
}

fn load_lin<B: Backend>(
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
    k: usize,
    in_ch: usize,
    out_ch: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != k * in_ch * out_ch {
        return Err(SessionError::Other(format!(
            "gigaam: tensor '{name}' len {} != {out_ch}*{in_ch}*{k}",
            v.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(v, [out_ch, in_ch, k]), device))
}

fn load_conv2d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    kw: usize,
    kh: usize,
    in_ch: usize,
    out_ch: usize,
    device: &B::Device,
) -> Result<Tensor<B, 4>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != kw * kh * in_ch * out_ch {
        return Err(SessionError::Other(format!(
            "gigaam: tensor '{name}' len {} != {out_ch}*{in_ch}*{kh}*{kw}",
            v.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(v, [out_ch, in_ch, kh, kw]), device))
}

// ---------------------------------------------------------------------------
// Conformer weights & forward
// ---------------------------------------------------------------------------

struct ConformerBlock<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    norm_ff1_b: Tensor<B, 1>,
    ff1_lin1_t: FastLinear<B>,
    ff1_lin1_b: Tensor<B, 1>,
    ff1_lin2_t: FastLinear<B>,
    ff1_lin2_b: Tensor<B, 1>,

    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_t: FastLinear<B>,
    attn_q_b: Tensor<B, 1>,
    attn_k_t: FastLinear<B>,
    attn_k_b: Tensor<B, 1>,
    attn_v_t: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_out_t: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,

    norm_conv_w: Tensor<B, 1>,
    norm_conv_b: Tensor<B, 1>,
    conv_pw1_t: FastLinear<B>,
    conv_pw1_b: Tensor<B, 1>,
    conv_dw_w: Tensor<B, 3>,
    conv_dw_b: Tensor<B, 1>,
    conv_ln_w: Tensor<B, 1>,
    conv_ln_b: Tensor<B, 1>,
    conv_pw2_t: FastLinear<B>,
    conv_pw2_b: Tensor<B, 1>,

    norm_ff2_w: Tensor<B, 1>,
    norm_ff2_b: Tensor<B, 1>,
    ff2_lin1_t: FastLinear<B>,
    ff2_lin1_b: Tensor<B, 1>,
    ff2_lin2_t: FastLinear<B>,
    ff2_lin2_b: Tensor<B, 1>,

    norm_out_w: Tensor<B, 1>,
    norm_out_b: Tensor<B, 1>,
}

struct ConformerEncoder<B: Backend> {
    conv0_w: Tensor<B, 3>,
    conv0_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 3>,
    conv2_b: Tensor<B, 1>,
    blocks: Vec<ConformerBlock<B>>,
}

fn layer_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(w), Some(b), eps, crate::fast_ops::LnScale::MulRecip) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    let normed = centered * (var + eps).sqrt().recip();
    normed * w.clone().unsqueeze_dim::<2>(0) + b.clone().unsqueeze_dim::<2>(0)
}

fn apply_rope_neox<B: Backend>(x: Tensor<B, 3>, cos: &Tensor<B, 3>, sin: &Tensor<B, 3>) -> Tensor<B, 3> {
    let [t, h, hd] = x.dims();
    let half = hd / 2;
    let x1 = x.clone().slice([0..t, 0..h, 0..half]);
    let x2 = x.slice([0..t, 0..h, half..hd]);
    let r1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let r2 = x2 * cos.clone() + x1 * sin.clone();
    Tensor::cat(vec![r1, r2], 2)
}

fn build_conformer_rope<B: Backend>(t: usize, hd: usize, device: &B::Device) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let half = hd / 2;
    let mut cos_v = Vec::with_capacity(t * half);
    let mut sin_v = Vec::with_capacity(t * half);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / 5000.0f64.powf((2 * i) as f64 / (hd as f64)))
        .collect();
    for p in 0..t {
        for &f in &inv_freq {
            let ang = (p as f64) * f;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    (
        Tensor::from_data(TensorData::new(cos_v, [t, 1, half]), device),
        Tensor::from_data(TensorData::new(sin_v, [t, 1, half]), device),
    )
}

// ---------------------------------------------------------------------------
// Zapformer weights & forward
// ---------------------------------------------------------------------------

struct ZapFrontend<B: Backend> {
    conv0_w: Tensor<B, 4>,
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 4>,
    conv1_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 4>,
    conv2_b: Tensor<B, 1>,
    cn_dw_w: Tensor<B, 4>,
    cn_dw_b: Tensor<B, 1>,
    cn_pw1_w: Tensor<B, 4>,
    cn_pw1_b: Tensor<B, 1>,
    cn_pw2_w: Tensor<B, 4>,
    cn_pw2_b: Tensor<B, 1>,
    out_w_t: FastLinear<B>,
    out_b: Tensor<B, 1>,
}

struct ZapConv<B: Backend> {
    in_w_t: FastLinear<B>,
    in_b: Tensor<B, 1>,
    dw_w: Tensor<B, 3>,
    dw_b: Tensor<B, 1>,
    weighted_mean_w: Tensor<B, 1>,
    out_w_t: FastLinear<B>,
    out_b: Tensor<B, 1>,
    ff2_in_w_t: FastLinear<B>,
    ff2_in_b: Tensor<B, 1>,
    ff2_out_w_t: FastLinear<B>,
    ff2_out_b: Tensor<B, 1>,
}

struct ZapLayer<B: Backend> {
    ff1_in_w_t: FastLinear<B>,
    ff1_in_b: Tensor<B, 1>,
    ff1_out_w_t: FastLinear<B>,
    ff1_out_b: Tensor<B, 1>,
    attn_in_norm_w: Tensor<B, 1>,
    attn_qk_in_w_t: FastLinear<B>,
    attn_qk_in_b: Tensor<B, 1>,
    attn_vg_in_w_t: FastLinear<B>,
    attn_vg_in_b: Tensor<B, 1>,
    attn_out_w_t: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,
    conv: Option<ZapConv<B>>,
    out_norm_w: Tensor<B, 1>,
    film: Option<(FastLinear<B>, Tensor<B, 1>)>,
}

struct ZapStage<B: Backend> {
    proj_w_t: FastLinear<B>,
    proj_out_w_t: FastLinear<B>,
    layers: Vec<ZapLayer<B>>,
}

struct ZapLanguage<B: Backend> {
    embed: Vec<f32>, // [n_rows, language_dim]
    fusion_in_w_t: FastLinear<B>,
    fusion_lang_w_t: FastLinear<B>,
    fusion_in_b: Tensor<B, 1>,
    fusion_out_w_t: FastLinear<B>,
    fusion_out_b: Tensor<B, 1>,
}

struct ZapformerEncoder<B: Backend> {
    fe: ZapFrontend<B>,
    stages: Vec<ZapStage<B>>,
    lang: Option<ZapLanguage<B>>,
}

/// RMS norm of the rows.
fn zap_rms_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::rms_norm_gpu(&x, w, ZAP_RMS_EPS) {
        return y;
    }
    let sq = if crate::fast_ops::use_fast(&x) { crate::fast_ops::map_par(x.clone(), |a| a * a) } else { x.clone().powf_scalar(2.0) };
    let ms = sq.mean_dim(1);
    (ms + ZAP_RMS_EPS).sqrt().recip() * x * w.clone().unsqueeze_dim::<2>(0)
}

fn zap_act_2d<B: Backend>(x: Tensor<B, 2>, swish: bool, left: bool) -> Tensor<B, 2> {
    zap_act(x, swish, left)
}

fn zap_act_4d<B: Backend>(x: Tensor<B, 4>, swish: bool, left: bool) -> Tensor<B, 4> {
    zap_act(x, swish, left)
}

/// `silu(x * scale + shift) + x * slope + offset` (the swish approximation),
/// or plain silu. On large CPU tensors it runs as one fused map with the
/// same scalar steps in the same order as the tensor expression (and the
/// same `silu` as [`crate::fast_ops::silu`]'s fast path), instead of five
/// passes, two of them copying the shared input.
fn zap_act<const D: usize, B: Backend>(x: Tensor<B, D>, swish: bool, left: bool) -> Tensor<B, D> {
    if !swish {
        return silu(x);
    }
    let (scale, shift, slope, offset) = if left {
        (0.639521598815918f32, -2.087040662765503f32, -0.021007252857089043f32, 0.2303316444158554f32)
    } else {
        (0.683202862739563f32, -0.31602001190185547f32, -0.012898006476461887f32, 0.133248575988922f32)
    };
    if crate::fast_ops::use_fast(&x) {
        return crate::fast_ops::map_par(x, move |a| {
            let t = a * scale + shift;
            t / (1.0 + (-t).exp()) + a * slope + offset
        });
    }
    silu(x.clone() * scale + shift) + x * slope + offset
}

fn build_zap_rope_tables<B: Backend>(t: usize, qdim: usize, base: f32, device: &B::Device) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let half = qdim / 2;
    let mut cos_v = Vec::with_capacity(t * half);
    let mut sin_v = Vec::with_capacity(t * half);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / base.powf((2 * i) as f32 / qdim as f32))
        .collect();
    for ti in 0..t {
        let tf = ti as f32;
        for &f in &inv_freq {
            let ang = tf * f;
            cos_v.push(ang.cos());
            sin_v.push(ang.sin());
        }
    }
    (
        Tensor::<B, 4>::from_data(TensorData::new(cos_v, [t, 1, half, 1]), device),
        Tensor::<B, 4>::from_data(TensorData::new(sin_v, [t, 1, half, 1]), device),
    )
}

fn apply_zap_rope_pairs<B: Backend>(x: Tensor<B, 3>, cos: &Tensor<B, 4>, sin: &Tensor<B, 4>) -> Tensor<B, 3> {
    let [t, h, qdim] = x.dims();
    let half = qdim / 2;
    if crate::fast_ops::use_fast(&x) {
        // One pass on the host, the same products in the same order as the
        // tensor form below (whose four products each copied a strided
        // slice of the shared pair view element by element first).
        use rayon::prelude::*;
        let (c, s) = (crate::host_vec(cos), crate::host_vec(sin)); // [t, half]
        let device = x.device();
        let out = crate::fast_linear::with_host_slice(&x, |src| {
            let mut out = vec![0.0f32; src.len()];
            out.par_chunks_mut(h * qdim).zip(src.par_chunks(h * qdim)).enumerate().for_each(|(ti, (o, xs))| {
                let (c, s) = (&c[ti * half..(ti + 1) * half], &s[ti * half..(ti + 1) * half]);
                for hh in 0..h {
                    for i in 0..half {
                        let p = hh * qdim + 2 * i;
                        let (x0, x1) = (xs[p], xs[p + 1]);
                        o[p] = x0 * c[i] - x1 * s[i];
                        o[p + 1] = x0 * s[i] + x1 * c[i];
                    }
                }
            });
            out
        });
        return Tensor::from_data(TensorData::new(out, [t, h, qdim]), &device);
    }
    let pairs = x.reshape([t, h, half, 2]);
    let x0 = pairs.clone().slice([0..t, 0..h, 0..half, 0..1]);
    let x1 = pairs.slice([0..t, 0..h, 0..half, 1..2]);
    let r0 = x0.clone() * cos.clone() - x1.clone() * sin.clone();
    let r1 = x0 * sin.clone() + x1 * cos.clone();
    Tensor::cat(vec![r0, r1], 3).reshape([t, h, qdim])
}

/// Encoder frames before a query that it attends to when streaming.
const STREAM_LEFT_FRAMES: usize = 32;
/// Chunk sizes the streaming models were trained for, in encoder frames (40 ms).
const STREAM_CHUNKS: [usize; 3] = [4, 8, 16];

/// What a layer keeps of the previous chunks, in rows of its stage.
struct ZapLayerCache<B: Backend> {
    /// Keys before the rotation, which depends on where the window starts.
    k: Tensor<B, 2>,
    v: Tensor<B, 2>,
    /// Input of the depthwise convolution and of its running mean.
    conv: Option<Tensor<B, 2>>,
}

/// Encoder state between the chunks of a stream.
struct ZapStream<B: Backend> {
    /// Last input rows of the four time convolutions of the frontend.
    frontend: [Option<Tensor<B, 4>>; 4],
    layers: Vec<Option<ZapLayerCache<B>>>,
}

impl<B: Backend> ZapStream<B> {
    fn new(n_layers: usize) -> Self {
        ZapStream { frontend: std::array::from_fn(|_| None), layers: (0..n_layers).map(|_| None).collect() }
    }

    /// `x` (`[1, C, T, F]`) after the last `width` rows seen by convolution `i`.
    fn frontend_input(&mut self, i: usize, x: Tensor<B, 4>, width: usize) -> Tensor<B, 4> {
        let [_, c, _, f] = x.dims();
        let past = self.frontend[i].take().unwrap_or_else(|| Tensor::zeros([1, c, width, f], &x.device()));
        let joined = Tensor::cat(vec![past, x], 2);
        let t = joined.dims()[2];
        self.frontend[i] = Some(joined.clone().slice([0..1, 0..c, t - width..t, 0..f]));
        joined
    }
}

/// `past` and then `x`, by rows.
fn after<B: Backend>(past: Option<&Tensor<B, 2>>, x: Tensor<B, 2>) -> Tensor<B, 2> {
    match past {
        Some(p) => Tensor::cat(vec![p.clone(), x], 0),
        None => x,
    }
}

/// The last `n` rows, or all of them if there are fewer.
fn last_rows<B: Backend>(x: &Tensor<B, 2>, n: usize) -> Tensor<B, 2> {
    let [t, d] = x.dims();
    x.clone().slice([t.saturating_sub(n)..t, 0..d])
}

/// Which of the `n_past + t` rows each of the `t` queries of a chunk sees: its
/// whole chunk and the `left` rows before the query. As a term for the
/// attention scores, and as the weights of a mean.
fn stream_window<B: Backend>(t: usize, n_past: usize, left: usize, device: &B::Device) -> (Tensor<B, 3>, Tensor<B, 2>) {
    let n = n_past + t;
    let (mut mask, mut mean) = (vec![-1e9f32; t * n], vec![0.0f32; t * n]);
    for i in 0..t {
        let lo = (n_past + i).saturating_sub(left).min(n_past);
        mask[i * n + lo..(i + 1) * n].fill(0.0);
        mean[i * n + lo..(i + 1) * n].fill(1.0 / (n - lo) as f32);
    }
    (Tensor::from_data(TensorData::new(mask, [1, t, n]), device), Tensor::from_data(TensorData::new(mean, [t, n]), device))
}

enum Encoder<B: Backend> {
    Conformer(ConformerEncoder<B>),
    Zapformer(ZapformerEncoder<B>),
}

// ---------------------------------------------------------------------------
// Host Decoder (RNN-T & CTC)
// ---------------------------------------------------------------------------

struct RnntDecoder {
    pred_embed: Vec<f32>,
    lstm_wx: Vec<Vec<f32>>,
    lstm_wh: Vec<Vec<f32>>,
    lstm_b: Vec<Vec<f32>>,
    joint_enc_w: Vec<f32>,
    joint_enc_b: Vec<f32>,
    joint_pred_w: Vec<f32>,
    joint_pred_b: Vec<f32>,
    joint_out_w: Vec<f32>,
    joint_out_b: Vec<f32>,
}

struct CtcDecoder {
    ctc_w: Vec<f32>,
    ctc_b: Vec<f32>,
}

enum Decoder {
    Rnnt(RnntDecoder),
    Ctc(CtcDecoder),
}

use crate::fast_linear::dot as dot_f32;

fn matvec_add(w: &[f32], b: Option<&[f32]>, x: &[f32], out_dim: usize, in_dim: usize, y: &mut [f32]) {
    crate::fast_linear::matvec_add(w, b, x, out_dim, in_dim, y);
}

fn lstm_step(
    x: &[f32],
    h_prev: &[f32],
    c_prev: &[f32],
    wx: &[f32],
    wh: &[f32],
    b: &[f32],
    h_dim: usize,
    h_out: &mut [f32],
    c_out: &mut [f32],
    gates: &mut [f32],
) {
    for i in 0..(4 * h_dim) {
        let wx_row = &wx[i * h_dim..(i + 1) * h_dim];
        let wh_row = &wh[i * h_dim..(i + 1) * h_dim];
        gates[i] = b[i] + dot_f32(wx_row, x) + dot_f32(wh_row, h_prev);
    }
    for j in 0..h_dim {
        let i_t = 1.0 / (1.0 + (-gates[j]).exp());
        let f_t = 1.0 / (1.0 + (-gates[h_dim + j]).exp());
        let g_t = gates[2 * h_dim + j].tanh();
        let o_t = 1.0 / (1.0 + (-gates[3 * h_dim + j]).exp());
        let c_new = f_t * c_prev[j] + i_t * g_t;
        c_out[j] = c_new;
        h_out[j] = o_t * c_new.tanh();
    }
}

/// Greedy decoding between calls: an utterance can come in several pieces.
struct DecodeState {
    tokens: Vec<i32>,
    /// Encoder frame of each token, from the start of the utterance.
    frames: Vec<usize>,
    /// Frames already decoded.
    offset: usize,
    boost: usize,
    /// CTC: the label of the last frame.
    prev: i32,
    /// RNN-T: the predictor after the last token.
    h: Vec<f32>,
    c: Vec<f32>,
}

impl DecodeState {
    fn new(hp: &GigaamHParams) -> Self {
        DecodeState {
            tokens: Vec::new(),
            frames: Vec::new(),
            offset: 0,
            boost: transcribe_core::phrase_boost::ROOT,
            prev: -1,
            h: vec![0.0; hp.pred_hidden],
            c: vec![0.0; hp.pred_hidden],
        }
    }
}

fn decode_rnnt_greedy(
    dec: &RnntDecoder,
    hp: &GigaamHParams,
    encoded: &[f32],
    t_enc: usize,
    boost: Option<&PhraseBoost>,
    st: &mut DecodeState,
) {
    let h_dim = hp.pred_hidden;
    let enc_d = hp.enc_d_model;
    let jh = hp.joint_hidden;
    let n_class = hp.joint_n_classes;
    let blank_id = n_class - 1;
    let max_sym = hp.rnnt_max_symbols;

    let mut enc_proj_all = vec![0.0f32; t_enc * jh];
    for t in 0..t_enc {
        matvec_add(
            &dec.joint_enc_w,
            Some(&dec.joint_enc_b),
            &encoded[t * enc_d..(t + 1) * enc_d],
            jh,
            enc_d,
            &mut enc_proj_all[t * jh..(t + 1) * jh],
        );
    }

    let mut h_next = vec![0.0f32; h_dim];
    let mut c_next = vec![0.0f32; h_dim];
    let mut gates = vec![0.0f32; 4 * h_dim];
    let mut pred_in = vec![0.0f32; h_dim];
    let mut pred_proj = vec![0.0f32; jh];
    let mut join = vec![0.0f32; jh];
    let mut logits = vec![0.0f32; n_class];

    let mut predictor_dirty = true;
    let mut scratch = Vec::new();

    for t in 0..t_enc {
        let enc_p = &enc_proj_all[t * jh..(t + 1) * jh];
        let mut sym_count = 0usize;
        loop {
            if predictor_dirty {
                match st.tokens.last() {
                    None => pred_in.fill(0.0),
                    Some(&prev) => pred_in.copy_from_slice(&dec.pred_embed[prev as usize * h_dim..][..h_dim]),
                }
                lstm_step(
                    &pred_in,
                    &st.h,
                    &st.c,
                    &dec.lstm_wx[0],
                    &dec.lstm_wh[0],
                    &dec.lstm_b[0],
                    h_dim,
                    &mut h_next,
                    &mut c_next,
                    &mut gates,
                );
                matvec_add(&dec.joint_pred_w, Some(&dec.joint_pred_b), &h_next, jh, h_dim, &mut pred_proj);
                predictor_dirty = false;
            }
            for i in 0..jh {
                join[i] = (enc_p[i] + pred_proj[i]).max(0.0);
            }
            matvec_add(&dec.joint_out_w, Some(&dec.joint_out_b), &join, n_class, jh, &mut logits);
            let best = match boost {
                Some(b) => b.biased_argmax(st.boost, &logits, blank_id, &mut scratch),
                None => {
                    let mut best = 0usize;
                    let mut best_v = logits[0];
                    for (i, &v) in logits.iter().enumerate().skip(1) {
                        if v > best_v {
                            best_v = v;
                            best = i;
                        }
                    }
                    best
                }
            };
            if best == blank_id {
                if std::env::var("GIGAAM_DEBUG").is_ok() && t < 12 {
                    eprintln!("dbg t={t} blank wins ({:.3})", logits[best]);
                }
                break;
            }
            if let Some(b) = boost {
                st.boost = b.next(st.boost, best as i32);
            }
            st.tokens.push(best as i32);
            st.frames.push(st.offset + t);
            st.h.copy_from_slice(&h_next);
            st.c.copy_from_slice(&c_next);
            predictor_dirty = true;
            sym_count += 1;
            if max_sym > 0 && sym_count >= max_sym {
                break;
            }
        }
    }
    st.offset += t_enc;
}

fn decode_ctc_greedy_gigaam(
    ctc_w: &[f32],
    ctc_b: &[f32],
    d_model: usize,
    n_classes: usize,
    encoded: &[f32],
    t_enc: usize,
    boost: Option<&PhraseBoost>,
    st: &mut DecodeState,
) {
    let blank_id = (n_classes - 1) as i32;
    let mut row = vec![0.0f32; n_classes];
    let mut scratch = Vec::new();
    for t in 0..t_enc {
        matvec_add(ctc_w, Some(ctc_b), &encoded[t * d_model..(t + 1) * d_model], n_classes, d_model, &mut row);
        let best = match boost {
            Some(b) => b.biased_argmax(st.boost, &row, blank_id as usize, &mut scratch),
            None => {
                let mut best = 0usize;
                let mut best_v = row[0];
                for (c, &v) in row.iter().enumerate().skip(1) {
                    if v > best_v {
                        best_v = v;
                        best = c;
                    }
                }
                best
            }
        };
        let best_i = best as i32;
        if best_i == st.prev {
            continue;
        }
        st.prev = best_i;
        if best_i == blank_id {
            continue;
        }
        if let Some(b) = boost {
            st.boost = b.next(st.boost, best_i);
        }
        st.tokens.push(best_i);
        st.frames.push(st.offset + t);
    }
    st.offset += t_enc;
}

// ---------------------------------------------------------------------------
// Gigaam<B>
// ---------------------------------------------------------------------------

pub struct Gigaam<B: Backend> {
    hp: GigaamHParams,
    tok: Tokenizer,
    mel: GigaamMel,
    encoder: Encoder<B>,
    decoder: Decoder,
    device: B::Device,
    /// Chunk of the stream, in encoder frames.
    stream_chunk: usize,
    stream_params: RunParams,
    stream: Option<GigaamStream<B>>,
}

/// An utterance that arrives in pieces.
struct GigaamStream<B: Backend> {
    /// Audio from the first mel frame not encoded yet.
    pcm: Vec<f32>,
    boost: Option<PhraseBoost>,
    encoder: ZapStream<B>,
    decoder: DecodeState,
}

impl<B: Backend> Gigaam<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = read_hparams(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;

        let n_freq = hp.fe_n_fft / 2 + 1;
        let hann = gguf.load_f32("frontend.window")?;
        let mel_fb = gguf.load_f32("frontend.mel_filterbank")?;
        let mel = GigaamMel {
            n_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            n_freq,
            clamp_min: hp.fe_log_clamp_min,
            clamp_max: hp.fe_log_clamp_max,
            hann,
            mel_fb,
            fft: FftTables::new(hp.fe_n_fft),
        };

        let d = hp.enc_d_model;
        let encoder = if hp.encoder_kind == EncoderKind::Conformer {
            let sub_k = hp.enc_subs_kernel_size;
            let dff = hp.enc_d_ff;
            let dw_k = hp.enc_conv_kernel;
            let conv0_w = load_conv1d(gguf, "enc.pre_encode.conv.0.weight", sub_k, hp.enc_feat_in, d, device)?;
            let conv0_b = load_t1(gguf, "enc.pre_encode.conv.0.bias", d, device)?;
            let conv2_w = load_conv1d(gguf, "enc.pre_encode.conv.2.weight", sub_k, d, d, device)?;
            let conv2_b = load_t1(gguf, "enc.pre_encode.conv.2.bias", d, device)?;
            let mut blocks = Vec::with_capacity(hp.enc_n_layers);
            for i in 0..hp.enc_n_layers {
                let p = format!("enc.blocks.{i}");
                blocks.push(ConformerBlock {
                    norm_ff1_w: load_t1(gguf, &format!("{p}.norm_ff1.weight"), d, device)?,
                    norm_ff1_b: load_t1(gguf, &format!("{p}.norm_ff1.bias"), d, device)?,
                    ff1_lin1_t: load_lin(gguf, &format!("{p}.ff1.linear1.weight"), d, dff, device)?,
                    ff1_lin1_b: load_t1(gguf, &format!("{p}.ff1.linear1.bias"), dff, device)?,
                    ff1_lin2_t: load_lin(gguf, &format!("{p}.ff1.linear2.weight"), dff, d, device)?,
                    ff1_lin2_b: load_t1(gguf, &format!("{p}.ff1.linear2.bias"), d, device)?,
                    norm_attn_w: load_t1(gguf, &format!("{p}.norm_attn.weight"), d, device)?,
                    norm_attn_b: load_t1(gguf, &format!("{p}.norm_attn.bias"), d, device)?,
                    attn_q_t: load_lin(gguf, &format!("{p}.attn.linear_q.weight"), d, d, device)?,
                    attn_q_b: load_t1(gguf, &format!("{p}.attn.linear_q.bias"), d, device)?,
                    attn_k_t: load_lin(gguf, &format!("{p}.attn.linear_k.weight"), d, d, device)?,
                    attn_k_b: load_t1(gguf, &format!("{p}.attn.linear_k.bias"), d, device)?,
                    attn_v_t: load_lin(gguf, &format!("{p}.attn.linear_v.weight"), d, d, device)?,
                    attn_v_b: load_t1(gguf, &format!("{p}.attn.linear_v.bias"), d, device)?,
                    attn_out_t: load_lin(gguf, &format!("{p}.attn.linear_out.weight"), d, d, device)?,
                    attn_out_b: load_t1(gguf, &format!("{p}.attn.linear_out.bias"), d, device)?,
                    norm_conv_w: load_t1(gguf, &format!("{p}.norm_conv.weight"), d, device)?,
                    norm_conv_b: load_t1(gguf, &format!("{p}.norm_conv.bias"), d, device)?,
                    conv_pw1_t: load_lin(gguf, &format!("{p}.conv.pointwise1.weight"), d, 2 * d, device)?,
                    conv_pw1_b: load_t1(gguf, &format!("{p}.conv.pointwise1.bias"), 2 * d, device)?,
                    conv_dw_w: load_conv1d(gguf, &format!("{p}.conv.depthwise.weight"), dw_k, 1, d, device)?,
                    conv_dw_b: load_t1(gguf, &format!("{p}.conv.depthwise.bias"), d, device)?,
                    conv_ln_w: load_t1(gguf, &format!("{p}.conv.ln.weight"), d, device)?,
                    conv_ln_b: load_t1(gguf, &format!("{p}.conv.ln.bias"), d, device)?,
                    conv_pw2_t: load_lin(gguf, &format!("{p}.conv.pointwise2.weight"), d, d, device)?,
                    conv_pw2_b: load_t1(gguf, &format!("{p}.conv.pointwise2.bias"), d, device)?,
                    norm_ff2_w: load_t1(gguf, &format!("{p}.norm_ff2.weight"), d, device)?,
                    norm_ff2_b: load_t1(gguf, &format!("{p}.norm_ff2.bias"), d, device)?,
                    ff2_lin1_t: load_lin(gguf, &format!("{p}.ff2.linear1.weight"), d, dff, device)?,
                    ff2_lin1_b: load_t1(gguf, &format!("{p}.ff2.linear1.bias"), dff, device)?,
                    ff2_lin2_t: load_lin(gguf, &format!("{p}.ff2.linear2.weight"), dff, d, device)?,
                    ff2_lin2_b: load_t1(gguf, &format!("{p}.ff2.linear2.bias"), d, device)?,
                    norm_out_w: load_t1(gguf, &format!("{p}.norm_out.weight"), d, device)?,
                    norm_out_b: load_t1(gguf, &format!("{p}.norm_out.bias"), d, device)?,
                });
            }
            Encoder::Conformer(ConformerEncoder {
                conv0_w,
                conv0_b,
                conv2_w,
                conv2_b,
                blocks,
            })
        } else {
            let [c0, c1, c2] = hp.zap_fe_channels;
            let cn_k = if hp.zap_causal_frontend { 3 } else { 7 };
            let f_out = (((hp.enc_feat_in - 1) / 2) - 1) / 2;
            let fe = ZapFrontend {
                conv0_w: load_conv2d(gguf, "enc.frontend.conv.0.weight", 3, 3, 1, c0, device)?,
                conv0_b: load_t1(gguf, "enc.frontend.conv.0.bias", c0, device)?,
                conv1_w: load_conv2d(gguf, "enc.frontend.conv.1.weight", 3, 3, c0, c1, device)?,
                conv1_b: load_t1(gguf, "enc.frontend.conv.1.bias", c1, device)?,
                conv2_w: load_conv2d(gguf, "enc.frontend.conv.2.weight", 3, 3, c1, c2, device)?,
                conv2_b: load_t1(gguf, "enc.frontend.conv.2.bias", c2, device)?,
                cn_dw_w: load_conv2d(gguf, "enc.frontend.convnext.conv.dw.weight", cn_k, cn_k, 1, c2, device)?,
                cn_dw_b: load_t1(gguf, "enc.frontend.convnext.conv.dw.bias", c2, device)?,
                cn_pw1_w: load_conv2d(gguf, "enc.frontend.convnext.conv.pw1.weight", 1, 1, c2, 3 * c2, device)?,
                cn_pw1_b: load_t1(gguf, "enc.frontend.convnext.conv.pw1.bias", 3 * c2, device)?,
                cn_pw2_w: load_conv2d(gguf, "enc.frontend.convnext.conv.pw2.weight", 1, 1, 3 * c2, c2, device)?,
                cn_pw2_b: load_t1(gguf, "enc.frontend.convnext.conv.pw2.bias", c2, device)?,
                out_w_t: load_lin(gguf, "enc.frontend.out.weight", c2 * f_out, d, device)?,
                out_b: load_t1(gguf, "enc.frontend.out.bias", d, device)?,
            };
            let mut stages = Vec::with_capacity(hp.zap_stages.len());
            let mut layer_idx = 0usize;
            for (s, shp) in hp.zap_stages.iter().enumerate() {
                let in_dim = shp.downsampling * d;
                let sd = shp.dim;
                let dff = sd * shp.ff_mult;
                let dq = shp.n_heads * shp.qdim;
                let dv = shp.n_heads * shp.vdim;
                let proj_w_t = load_lin(gguf, &format!("enc.stages.{s}.proj.weight"), in_dim, sd, device)?;
                let proj_out_w_t = load_lin(gguf, &format!("enc.stages.{s}.proj_out.weight"), sd, in_dim, device)?;
                let mut layers = Vec::with_capacity(shp.n_layers);
                for l in 0..shp.n_layers {
                    let p = format!("enc.stages.{s}.layers.{l}");
                    let conv = if shp.conv_kernel > 0 {
                        Some(ZapConv {
                            in_w_t: load_lin(gguf, &format!("{p}.conv_in.weight"), sd, 2 * sd, device)?,
                            in_b: load_t1(gguf, &format!("{p}.conv_in.bias"), 2 * sd, device)?,
                            dw_w: load_conv1d(gguf, &format!("{p}.conv.dw.weight"), shp.conv_kernel, 1, sd, device)?,
                            dw_b: load_t1(gguf, &format!("{p}.conv.dw.bias"), sd, device)?,
                            weighted_mean_w: load_t1(gguf, &format!("{p}.conv.weighted_mean.weight"), sd, device)?,
                            out_w_t: load_lin(gguf, &format!("{p}.conv_out.weight"), sd, sd, device)?,
                            out_b: load_t1(gguf, &format!("{p}.conv_out.bias"), sd, device)?,
                            ff2_in_w_t: load_lin(gguf, &format!("{p}.ff2.in.weight"), sd, dff, device)?,
                            ff2_in_b: load_t1(gguf, &format!("{p}.ff2.in.bias"), dff, device)?,
                            ff2_out_w_t: load_lin(gguf, &format!("{p}.ff2.out.weight"), dff, sd, device)?,
                            ff2_out_b: load_t1(gguf, &format!("{p}.ff2.out.bias"), sd, device)?,
                        })
                    } else {
                        None
                    };
                    let film = if hp.film_layers.binary_search(&layer_idx).is_ok() {
                        Some((
                            load_lin(gguf, &format!("lang.film.{layer_idx}.weight"), hp.language_dim, 2 * sd, device)?,
                            load_t1(gguf, &format!("lang.film.{layer_idx}.bias"), 2 * sd, device)?,
                        ))
                    } else {
                        None
                    };
                    layers.push(ZapLayer {
                        ff1_in_w_t: load_lin(gguf, &format!("{p}.ff1.in.weight"), sd, dff, device)?,
                        ff1_in_b: load_t1(gguf, &format!("{p}.ff1.in.bias"), dff, device)?,
                        ff1_out_w_t: load_lin(gguf, &format!("{p}.ff1.out.weight"), dff, sd, device)?,
                        ff1_out_b: load_t1(gguf, &format!("{p}.ff1.out.bias"), sd, device)?,
                        attn_in_norm_w: load_t1(gguf, &format!("{p}.attn.in_norm.weight"), sd, device)?,
                        attn_qk_in_w_t: load_lin(gguf, &format!("{p}.attn.qk_in.weight"), sd, 2 * dq, device)?,
                        attn_qk_in_b: load_t1(gguf, &format!("{p}.attn.qk_in.bias"), 2 * dq, device)?,
                        attn_vg_in_w_t: load_lin(gguf, &format!("{p}.attn.vg_in.weight"), sd, 3 * dv, device)?,
                        attn_vg_in_b: load_t1(gguf, &format!("{p}.attn.vg_in.bias"), 3 * dv, device)?,
                        attn_out_w_t: load_lin(gguf, &format!("{p}.attn.out.weight"), dv, sd, device)?,
                        attn_out_b: load_t1(gguf, &format!("{p}.attn.out.bias"), sd, device)?,
                        conv,
                        out_norm_w: load_t1(gguf, &format!("{p}.out_norm.weight"), sd, device)?,
                        film,
                    });
                    layer_idx += 1;
                }
                stages.push(ZapStage {
                    proj_w_t,
                    proj_out_w_t,
                    layers,
                });
            }
            let lang = if !hp.language_codes.is_empty() {
                let embed = gguf.load_f32("lang.embed.weight")?;
                let fusion_in_b_vec = gguf.load_f32("lang.fusion.0.bias")?;
                let hidden = fusion_in_b_vec.len();
                Some(ZapLanguage {
                    embed,
                    fusion_in_w_t: load_lin(gguf, "lang.fusion.0.weight", d, hidden, device)?,
                    fusion_lang_w_t: load_lin(gguf, "lang.fusion.0.emb.weight", hp.language_dim, hidden, device)?,
                    fusion_in_b: Tensor::from_data(TensorData::new(fusion_in_b_vec, [hidden]), device),
                    fusion_out_w_t: load_lin(gguf, "lang.fusion.1.weight", hidden, d, device)?,
                    fusion_out_b: load_t1(gguf, "lang.fusion.1.bias", d, device)?,
                })
            } else {
                None
            };
            Encoder::Zapformer(ZapformerEncoder { fe, stages, lang })
        };

        let decoder = if hp.head_kind == HeadKind::Rnnt {
            let mut lstm_wx = Vec::with_capacity(hp.pred_n_layers);
            let mut lstm_wh = Vec::with_capacity(hp.pred_n_layers);
            let mut lstm_b = Vec::with_capacity(hp.pred_n_layers);
            for i in 0..hp.pred_n_layers {
                lstm_wx.push(gguf.load_f32(&format!("pred.lstm.{i}.Wx"))?);
                lstm_wh.push(gguf.load_f32(&format!("pred.lstm.{i}.Wh"))?);
                lstm_b.push(gguf.load_f32(&format!("pred.lstm.{i}.bias"))?);
            }
            Decoder::Rnnt(RnntDecoder {
                pred_embed: gguf.load_f32("pred.embed.weight")?,
                lstm_wx,
                lstm_wh,
                lstm_b,
                joint_enc_w: gguf.load_f32("joint.enc.weight")?,
                joint_enc_b: gguf.load_f32("joint.enc.bias")?,
                joint_pred_w: gguf.load_f32("joint.pred.weight")?,
                joint_pred_b: gguf.load_f32("joint.pred.bias")?,
                joint_out_w: gguf.load_f32("joint.out.weight")?,
                joint_out_b: gguf.load_f32("joint.out.bias")?,
            })
        } else {
            Decoder::Ctc(CtcDecoder {
                ctc_w: gguf.load_f32("head.ctc.weight")?,
                ctc_b: gguf.load_f32("head.ctc.bias")?,
            })
        };

        Ok(Self {
            hp,
            tok,
            mel,
            encoder,
            decoder,
            device: device.clone(),
            // The most context after a frame, as upstream: the fewest errors.
            stream_chunk: 16,
            stream_params: RunParams::default(),
            stream: None,
        })
    }

    /// One encoder pass over a mel slice, `[t_enc, d_model]`.
    fn encode_mel_tensor(&self, mel: Vec<f32>, n_frames: usize, language: Option<&str>) -> Tensor<B, 2> {
        transcribe_core::timing::encode(|| {
            match &self.encoder {
                Encoder::Conformer(c) => self.encode_conformer(c, mel, n_frames),
                Encoder::Zapformer(z) => self.encode_zapformer(z, mel, n_frames, language, None),
            }
        })
    }

    /// One encoder pass over a mel slice, on the host.
    fn encode_mel_slice(&self, mel: Vec<f32>, n_frames: usize, language: Option<&str>) -> (Vec<f32>, usize) {
        let x = self.encode_mel_tensor(mel, n_frames, language);
        let t_enc = x.dims()[0];
        (crate::host_vec(&x), t_enc)
    }

    /// Encode `mel` (`[n_mels, n_frames]`), in windows when it is longer than
    /// the 25 s the encoders were trained on: attention over a whole long
    /// utterance degrades accuracy and its workspace grows with the input.
    /// Each window also encodes `WINDOW_CTX_FRAMES` on both sides of the
    /// frames it keeps, so every kept frame sees real audio around it; the
    /// kept spans are stitched into one sequence the greedy decoder reads in
    /// a single pass (the RNN-T state stays continuous across windows).
    fn encode_windowed(&self, mel: Vec<f32>, n_frames: usize, language: Option<&str>) -> (Vec<f32>, usize) {
        // Two stride-2 convs with symmetric padding.
        let t_total = ((n_frames - 1) / 2) / 2 + 1;
        // Zapformer stages group frames from the start of a window, so a
        // window starts on a multiple of the largest downsampling factor.
        let align = match &self.encoder {
            Encoder::Zapformer(_) => self.hp.zap_max_downsampling.max(1),
            Encoder::Conformer(_) => 1,
        };
        let max_stride = WINDOW_FRAMES.saturating_sub(2 * WINDOW_CTX_FRAMES + (align - 1));
        if t_total <= WINDOW_FRAMES || max_stride == 0 {
            return self.encode_mel_slice(mel, n_frames, language);
        }
        // Equal spans (no short tail window), each at most `max_stride`.
        let n = t_total.div_ceil(max_stride);
        let bound = |i: usize| t_total * i / n;
        let n_mels = self.hp.fe_num_mels;
        let d = self.hp.enc_d_model;
        let mut stitched = vec![0.0f32; t_total * d];
        for w in 0..n {
            let (a, b) = (bound(w), bound(w + 1));
            let ws_ctx = a.saturating_sub(WINDOW_CTX_FRAMES);
            let ws = ws_ctx - ws_ctx % align;
            let we = (b + WINDOW_CTX_FRAMES).min(t_total);
            // Encoder frame g is centred on mel frame 4g.
            let m0 = 4 * ws;
            let m_len = if we == t_total { n_frames - m0 } else { 4 * (we - ws) };
            let mut win = Vec::with_capacity(n_mels * m_len);
            for m in 0..n_mels {
                win.extend_from_slice(&mel[m * n_frames + m0..m * n_frames + m0 + m_len]);
            }
            let (out, t_win) = self.encode_mel_slice(win, m_len, language);
            assert_eq!(t_win, we - ws, "gigaam: window {w} produced {t_win} frames, expected {}", we - ws);
            stitched[a * d..b * d].copy_from_slice(&out[(a - ws) * d..(b - ws) * d]);
        }
        (stitched, t_total)
    }

    fn encode_conformer(&self, enc: &ConformerEncoder<B>, mel: Vec<f32>, n_frames: usize) -> Tensor<B, 2> {
        let d = self.hp.enc_d_model;
        let n_heads = self.hp.enc_n_heads;
        let hd = d / n_heads;
        let scale = (hd as f32).sqrt().recip();
        let sub_pad = (self.hp.enc_subs_kernel_size - 1) / 2;

        // mel is [n_mels, n_frames] -> [1, n_mels, n_frames]
        let x = Tensor::<B, 3>::from_data(TensorData::new(mel, [1, self.hp.fe_num_mels, n_frames]), &self.device);
        let opts = ConvOptions::new([2], [sub_pad], [1], 1);
        let x = relu(conv1d(x, enc.conv0_w.clone(), Some(enc.conv0_b.clone()), opts.clone()));
        let x = relu(conv1d(x, enc.conv2_w.clone(), Some(enc.conv2_b.clone()), opts));
        let mut x = x.squeeze::<2>(0).transpose(); // [T_enc, d]
        let t_enc = x.dims()[0];
        let (cos, sin) = build_conformer_rope(t_enc, hd, &self.device);
        let dw_pad = (self.hp.enc_conv_kernel - 1) / 2;

        for b in &enc.blocks {
            // Macaron FF1
            let y = layer_norm(x.clone(), &b.norm_ff1_w, &b.norm_ff1_b, CONFORMER_LN_EPS);
            let y = silu(y.lin_bias(&b.ff1_lin1_t, &b.ff1_lin1_b))
                .lin_bias(&b.ff1_lin2_t, &b.ff1_lin2_b);
            x = crate::fast_ops::add_scaled(x, y, 0.5);

            // Pre-projection Rotary Self-Attention
            let y = layer_norm(x.clone(), &b.norm_attn_w, &b.norm_attn_b, CONFORMER_LN_EPS);
            let y_rot = apply_rope_neox(y.clone().reshape([t_enc, n_heads, hd]), &cos, &sin).reshape([t_enc, d]);
            let q = (y_rot.clone().lin_bias(&b.attn_q_t, &b.attn_q_b))
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1);
            let k_t = (y_rot.lin_bias(&b.attn_k_t, &b.attn_k_b))
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1)
                .swap_dims(1, 2);
            let v = (y.lin_bias(&b.attn_v_t, &b.attn_v_b))
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1);
            let o = crate::fast_ops::attention_heads(q, k_t.swap_dims(1, 2), v, scale);
            let o = o.lin_bias(&b.attn_out_t, &b.attn_out_b);
            x = x + o;

            // Conv module
            let y = layer_norm(x.clone(), &b.norm_conv_w, &b.norm_conv_b, CONFORMER_LN_EPS);
            let pw1 = y.lin_bias(&b.conv_pw1_t, &b.conv_pw1_b);
            let gated = crate::fast_ops::glu(pw1).transpose().unsqueeze_dim::<3>(0); // [1, d, T_enc]
            let dw = conv1d(
                gated,
                b.conv_dw_w.clone(),
                Some(b.conv_dw_b.clone()),
                ConvOptions::new([1], [dw_pad], [1], d),
            )
            .squeeze::<2>(0)
            .transpose();
            let dw = silu(layer_norm(dw, &b.conv_ln_w, &b.conv_ln_b, CONFORMER_LN_EPS));
            let y = dw.lin_bias(&b.conv_pw2_t, &b.conv_pw2_b);
            x = x + y;

            // Macaron FF2
            let y = layer_norm(x.clone(), &b.norm_ff2_w, &b.norm_ff2_b, CONFORMER_LN_EPS);
            let y = silu(y.lin_bias(&b.ff2_lin1_t, &b.ff2_lin1_b))
                .lin_bias(&b.ff2_lin2_t, &b.ff2_lin2_b);
            x = crate::fast_ops::add_scaled(x, y, 0.5);

            x = layer_norm(x, &b.norm_out_w, &b.norm_out_b, CONFORMER_LN_EPS);
        }
        x
    }

    /// With `stream`, `mel` is the next chunk of a stream, shorter than the
    /// others only if it is the last one.
    fn encode_zapformer(
        &self,
        enc: &ZapformerEncoder<B>,
        mel: Vec<f32>,
        n_frames: usize,
        language: Option<&str>,
        mut stream: Option<&mut ZapStream<B>>,
    ) -> Tensor<B, 2> {
        let swish = self.hp.zap_swish;
        let d = self.hp.enc_d_model;
        // mel is [n_mels, n_frames] -> transpose to [1, 1, H=n_frames, W=n_mels]
        let mel_t = Tensor::<B, 2>::from_data(TensorData::new(mel, [self.hp.fe_num_mels, n_frames]), &self.device)
            .transpose()
            .reshape([1, 1, n_frames, self.hp.fe_num_mels]);
        // Conv0: causal time pad 2 on top, freq pad 1
        let x = match stream.as_deref_mut() {
            Some(st) => st.frontend_input(0, mel_t, 2),
            None => Tensor::cat(vec![Tensor::zeros([1, 1, 2, self.hp.fe_num_mels], &self.device), mel_t], 2),
        };
        let x = zap_act_4d(
            conv2d(x, enc.fe.conv0_w.clone(), Some(enc.fe.conv0_b.clone()), ConvOptions::new([1, 1], [0, 1], [1, 1], 1)),
            swish,
            false,
        );
        // The strided convolutions pad one row on each side. In a stream the one
        // before is real, and the one after only counts in an odd last chunk.
        let strided = |x: Tensor<B, 4>, i: usize, stream: &mut Option<&mut ZapStream<B>>| {
            let Some(st) = stream.as_deref_mut() else { return (x, 1) };
            let [_, c, t, f] = x.dims();
            let x = st.frontend_input(i, x, 1);
            (if t % 2 == 1 { Tensor::cat(vec![x, Tensor::zeros([1, c, 1, f], &self.device)], 2) } else { x }, 0)
        };
        let (x, pad) = strided(x, 1, &mut stream);
        let x = zap_act_4d(
            conv2d(x, enc.fe.conv1_w.clone(), Some(enc.fe.conv1_b.clone()), ConvOptions::new([2, 2], [pad, 0], [1, 1], 1)),
            swish,
            false,
        );
        let (x, pad) = strided(x, 2, &mut stream);
        let x = zap_act_4d(
            conv2d(x, enc.fe.conv2_w.clone(), Some(enc.fe.conv2_b.clone()), ConvOptions::new([2, 2], [pad, 0], [1, 1], 1)),
            swish,
            false,
        );
        // ConvNeXt block
        let [_, c2, t_orig, f_out] = x.dims();
        let res = x.clone();
        let y = match stream.as_deref_mut() {
            Some(st) => st.frontend_input(3, x, 2),
            None => Tensor::cat(vec![Tensor::zeros([1, c2, 2, f_out], &self.device), x], 2),
        };
        let y = conv2d(y, enc.fe.cn_dw_w.clone(), Some(enc.fe.cn_dw_b.clone()), ConvOptions::new([1, 1], [0, 1], [1, 1], c2));
        let y = zap_act_4d(
            conv2d(y, enc.fe.cn_pw1_w.clone(), Some(enc.fe.cn_pw1_b.clone()), ConvOptions::new([1, 1], [0, 0], [1, 1], 1)),
            swish,
            true,
        );
        let y = conv2d(y, enc.fe.cn_pw2_w.clone(), Some(enc.fe.cn_pw2_b.clone()), ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
        let x = res + y;
        // [1, c2, t_orig, f_out] -> [t_orig, c2 * f_out]
        let x = x.squeeze::<3>(0).swap_dims(0, 1).reshape([t_orig, c2 * f_out]);
        let mut x = x.lin_bias(&enc.fe.out_w_t, &enc.fe.out_b);

        let max_ds = self.hp.zap_max_downsampling;
        // A stream pads each stage on its own instead: the rows of the padding
        // must not reach its caches nor the stages that do not need them.
        let pad_t = if stream.is_some() { 0 } else { t_orig.next_multiple_of(max_ds) - t_orig };
        let t_pad = t_orig + pad_t;
        if pad_t > 0 {
            x = Tensor::cat(vec![x, Tensor::zeros([pad_t, d], &self.device)], 0);
        }

        let lang_vec: Option<Tensor<B, 2>> = enc.lang.as_ref().map(|zl| {
            let slot = language
                .and_then(|code| self.hp.language_codes.iter().position(|c| c == code).map(|i| i + 1))
                .unwrap_or(0);
            let ld = self.hp.language_dim;
            let row = zl.embed[slot * ld..(slot + 1) * ld].to_vec();
            Tensor::from_data(TensorData::new(row, [1, ld]), &self.device)
        });

        let mut layer_idx = 0;
        for (s, shp) in self.hp.zap_stages.iter().enumerate() {
            let sw = &enc.stages[s];
            let ds = shp.downsampling;
            let t_s = t_pad.div_ceil(ds);
            if t_s * ds > t_pad {
                x = Tensor::cat(vec![x, Tensor::zeros([t_s * ds - t_pad, d], &self.device)], 0);
            }
            if ds > 1 {
                x = x.reshape([t_s, d * ds]);
            }
            let stack_res = x.clone();
            x = x.lin(&sw.proj_w_t);
            let mut bypass = crate::fast_ops::mul_scalar_fresh(&x, shp.residual_scales[0]);
            x = crate::fast_ops::mul_scalar_fresh(&x, shp.input_scale);

            let h_cnt = shp.n_heads;
            let qdim = shp.qdim;
            let vdim = shp.vdim;
            let dv = h_cnt * vdim;
            let scale = (qdim as f32).sqrt().recip();
            let left = STREAM_LEFT_FRAMES / ds;
            // Every layer of a stage has seen the same rows.
            let n_past = stream.as_deref().and_then(|st| st.layers[layer_idx].as_ref()).map_or(0, |c| c.k.dims()[0]);
            let window = stream.is_some().then(|| stream_window::<B>(t_s, n_past, left, &self.device));
            let (rope_cos, rope_sin) = build_zap_rope_tables(n_past + t_s, qdim, self.hp.zap_rope_base, &self.device);

            for (l, lw) in sw.layers.iter().enumerate() {
                let residual = x.clone();
                let qk_in = x.clone();

                // FF1
                let ff1 = zap_act_2d(
                    x.clone().lin_bias(&lw.ff1_in_w_t, &lw.ff1_in_b),
                    swish,
                    false,
                )
                .lin_bias(&lw.ff1_out_w_t, &lw.ff1_out_b);
                x = ff1 + x;

                // Attention
                let qk_norm = zap_rms_norm(qk_in, &lw.attn_in_norm_w);
                let qk = qk_norm.lin_bias(&lw.attn_qk_in_w_t, &lw.attn_qk_in_b);
                let vg = x.clone().lin_bias(&lw.attn_vg_in_w_t, &lw.attn_vg_in_b);
                let v_raw = vg.clone().slice([0..t_s, 0..dv]);
                let g_in = sigmoid(vg.clone().slice([0..t_s, dv..2 * dv]));
                let g_out = sigmoid(vg.slice([0..t_s, 2 * dv..3 * dv]));
                let v = g_in * v_raw;
                let mut past = stream.as_deref_mut().and_then(|st| st.layers[layer_idx].take());
                let (q, k, v) = if window.is_some() {
                    let dq = h_cnt * qdim;
                    let t_k = n_past + t_s;
                    let q = qk.clone().slice([0..t_s, 0..dq]).reshape([t_s, h_cnt, qdim]);
                    let k = after(past.as_ref().map(|c| &c.k), qk.slice([0..t_s, dq..2 * dq]));
                    let v = after(past.as_ref().map(|c| &c.v), v);
                    let cache = ZapLayerCache { k: last_rows(&k, left), v: last_rows(&v, left), conv: past.take().and_then(|c| c.conv) };
                    past = Some(cache);
                    let half = qdim / 2;
                    let at_q = |t: &Tensor<B, 4>| t.clone().slice([n_past..t_k, 0..1, 0..half, 0..1]);
                    let q = apply_zap_rope_pairs(q, &at_q(&rope_cos), &at_q(&rope_sin));
                    (q, apply_zap_rope_pairs(k.reshape([t_k, h_cnt, qdim]), &rope_cos, &rope_sin), v)
                } else {
                    let qk_rot = apply_zap_rope_pairs(qk.reshape([t_s, 2 * h_cnt, qdim]), &rope_cos, &rope_sin);
                    let q = qk_rot.clone().slice([0..t_s, 0..h_cnt, 0..qdim]);
                    (q, qk_rot.slice([0..t_s, h_cnt..2 * h_cnt, 0..qdim]), v)
                };
                let t_k = v.dims()[0];
                let v = v.reshape([t_k, h_cnt, vdim]).swap_dims(0, 1);
                let mut scores = q.swap_dims(0, 1).mm_scaled(k.swap_dims(0, 1).swap_dims(1, 2), scale);
                if let Some((mask, _)) = &window {
                    scores = scores + mask.clone();
                }
                let o = softmax(scores, 2).mm(v).swap_dims(0, 1).reshape([t_s, dv]) * g_out;
                let o = o.lin_bias(&lw.attn_out_w_t, &lw.attn_out_b);
                x = o + x;

                // Optional Conv + FF2
                if let Some(cv) = &lw.conv {
                    let sd = shp.dim;
                    let cg = x.clone().lin_bias(&cv.in_w_t, &cv.in_b);
                    let cx = cg.clone().slice([0..t_s, 0..sd]);
                    let gate = sigmoid(cg.slice([0..t_s, sd..2 * sd]));
                    let radius = (shp.conv_kernel - 1) / 2;
                    let (mean, cx, dw_pad) = match (&window, &mut past) {
                        (Some((_, weights)), Some(cache)) => {
                            let seen = after(cache.conv.as_ref(), cx);
                            cache.conv = Some(last_rows(&seen, left.max(radius)));
                            // The rows before the chunk, or zeros at the start, and nothing after it.
                            let before = last_rows(&seen, radius + t_s);
                            let missing = radius + t_s - before.dims()[0];
                            let zeros = |n: usize| Tensor::zeros([n, sd], &self.device);
                            let mut rows = vec![before, zeros(radius)];
                            if missing > 0 {
                                rows.insert(0, zeros(missing));
                            }
                            (weights.clone().mm(last_rows(&seen, n_past + t_s)), Tensor::cat(rows, 0), 0)
                        }
                        _ => (cx.clone().mean_dim(0), cx, radius),
                    };
                    let mean = mean * cv.weighted_mean_w.clone().unsqueeze_dim::<2>(0);
                    let dw = conv1d(
                        cx.transpose().unsqueeze_dim::<3>(0),
                        cv.dw_w.clone(),
                        Some(cv.dw_b.clone()),
                        ConvOptions::new([1], [dw_pad], [1], sd),
                    )
                    .squeeze::<2>(0)
                    .transpose();
                    let cy = zap_act_2d((dw + mean) * gate, swish, false).lin_bias(&cv.out_w_t, &cv.out_b);
                    x = cy + x;

                    let ff2 = zap_act_2d(
                        x.clone().lin_bias(&cv.ff2_in_w_t, &cv.ff2_in_b),
                        swish,
                        false,
                    )
                    .lin_bias(&cv.ff2_out_w_t, &cv.ff2_out_b);
                    x = ff2 + x;
                }

                let blended = (x - residual.clone()) * 0.25 + residual;
                x = zap_rms_norm(blended, &lw.out_norm_w);
                if let (Some((fw, fb)), Some(lv)) = (&lw.film, &lang_vec) {
                    let film = lv.clone().lin_bias(fw, fb);
                    let sd = shp.dim;
                    let gamma = film.clone().slice([0..1, 0..sd]) + 1.0;
                    let beta = film.slice([0..1, sd..2 * sd]);
                    x = x * gamma + beta;
                }
                bypass = bypass + crate::fast_ops::mul_scalar_fresh(&x, shp.residual_scales[l + 1]);
                if let Some(st) = stream.as_deref_mut() {
                    st.layers[layer_idx] = past;
                }
                layer_idx += 1;
            }

            x = stack_res + bypass.lin(&sw.proj_out_w_t);
            if ds > 1 {
                x = x.reshape([t_s * ds, d]);
            }
            if t_s * ds > t_pad {
                x = x.slice([0..t_pad, 0..d]);
            }
        }

        if pad_t > 0 {
            x = x.slice([0..t_orig, 0..d]);
        }
        let ms = x.clone().powf_scalar(2.0).mean_dim(1);
        let eps2 = self.hp.zap_out_norm_eps * self.hp.zap_out_norm_eps;
        x = x * (ms + eps2).sqrt().recip() * self.hp.zap_out_norm_scale;

        if let (Some(zl), Some(lv)) = (&enc.lang, &lang_vec) {
            let bias = lv.clone().lin_bias(&zl.fusion_lang_w_t, &zl.fusion_in_b);
            let y = relu(x.clone().lin(&zl.fusion_in_w_t) + bias).lin_bias(&zl.fusion_out_w_t, &zl.fusion_out_b);
            x = x + y;
        }

        debug_assert_eq!(x.dims()[0], t_orig);
        x
    }
}

impl<B: Backend> Encoder<B> {
    /// Encoder linears with their GGUF weight names (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<B>)> {
        let mut out = Vec::new();
        match self {
            Encoder::Conformer(c) => {
                for (i, b) in c.blocks.iter_mut().enumerate() {
                    let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
                    out.push((p("ff1.linear1"), &mut b.ff1_lin1_t));
                    out.push((p("ff1.linear2"), &mut b.ff1_lin2_t));
                    out.push((p("attn.linear_q"), &mut b.attn_q_t));
                    out.push((p("attn.linear_k"), &mut b.attn_k_t));
                    out.push((p("attn.linear_v"), &mut b.attn_v_t));
                    out.push((p("attn.linear_out"), &mut b.attn_out_t));
                    out.push((p("conv.pointwise1"), &mut b.conv_pw1_t));
                    out.push((p("conv.pointwise2"), &mut b.conv_pw2_t));
                    out.push((p("ff2.linear1"), &mut b.ff2_lin1_t));
                    out.push((p("ff2.linear2"), &mut b.ff2_lin2_t));
                }
            }
            Encoder::Zapformer(z) => {
                out.push(("enc.frontend.out.weight".to_string(), &mut z.fe.out_w_t));
                for (si, st) in z.stages.iter_mut().enumerate() {
                    out.push((format!("enc.stages.{si}.proj.weight"), &mut st.proj_w_t));
                    out.push((format!("enc.stages.{si}.proj_out.weight"), &mut st.proj_out_w_t));
                    for (li, l) in st.layers.iter_mut().enumerate() {
                        let p = |s: &str| format!("enc.stages.{si}.layers.{li}.{s}.weight");
                        out.push((p("ff1.in"), &mut l.ff1_in_w_t));
                        out.push((p("ff1.out"), &mut l.ff1_out_w_t));
                        out.push((p("attn.qk_in"), &mut l.attn_qk_in_w_t));
                        out.push((p("attn.vg_in"), &mut l.attn_vg_in_w_t));
                        out.push((p("attn.out"), &mut l.attn_out_w_t));
                        if let Some(c) = l.conv.as_mut() {
                            out.push((p("conv_in"), &mut c.in_w_t));
                            out.push((p("conv_out"), &mut c.out_w_t));
                            out.push((p("ff2.in"), &mut c.ff2_in_w_t));
                            out.push((p("ff2.out"), &mut c.ff2_out_w_t));
                        }
                    }
                }
            }
        }
        out
    }
}

/// LoRA training of the encoder through the frozen host decoder (RNN-T
/// lattice or CTC head on the host; gradient into the graph as a
/// surrogate). One encoder window per clip (at most 25 s).
pub(crate) struct GigaamTrainer {
    m: Gigaam<crate::qlora::Ad>,
}

impl GigaamTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(GigaamTrainer { m: Gigaam::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for GigaamTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.encoder.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        use crate::lora_train::{transducer_enc_grad, HostJointRef, Transducer};
        let m = &self.m;
        let hp = &m.hp;
        let labels = m.tok.encode_sentencepiece_bpe(text.trim(), 0, -1, true);
        if labels.is_empty() {
            return Err(SessionError::Other("gigaam: empty training transcript".into()));
        }
        let (mel, n_frames) = m.mel.compute(audio);
        if n_frames == 0 {
            return Err(SessionError::Other("gigaam: training clip too short".into()));
        }
        if ((n_frames - 1) / 2) / 2 + 1 > WINDOW_FRAMES {
            return Err(SessionError::Other("gigaam: training clips must fit one 25 s encoder window".into()));
        }
        let enc = m.encode_mel_tensor(mel, n_frames, language);
        let [t_enc, d] = enc.dims();
        let enc_host = crate::host_vec(&enc);
        if std::env::var_os("TRANSCRIBE_LORA_CHECK").is_some() {
            let mut st = DecodeState::new(hp);
            m.decode(&enc_host, t_enc, None, &mut st);
            let ids = st.tokens;
            let at = ids.iter().zip(&labels).position(|(a, b)| a != b).or((ids.len() != labels.len()).then(|| ids.len().min(labels.len())));
            match at {
                None => eprintln!("  check: greedy decode matches the {} targets", labels.len()),
                Some(i) => eprintln!("  check: greedy decode ({} ids) differs from the {} targets at #{i}: {:?} vs {:?}", ids.len(), labels.len(), &ids[i.saturating_sub(2)..(i + 3).min(ids.len())], &labels[i.saturating_sub(2)..(i + 3).min(labels.len())]),
            }
        }
        let (loss, grad) = match &m.decoder {
            Decoder::Ctc(c) => {
                let n = hp.head_n_classes;
                let mut logits = vec![0f32; t_enc * n];
                for t in 0..t_enc {
                    matvec_add(&c.ctc_w, Some(&c.ctc_b), &enc_host[t * d..(t + 1) * d], n, d, &mut logits[t * n..(t + 1) * n]);
                }
                let (nll, dz) = crate::lora_train::ctc_nll_grad(&logits, t_enc, n, &labels, (n - 1) as i32)?;
                let norm = labels.len() as f32;
                let mut grad = vec![0f32; t_enc * d];
                for t in 0..t_enc {
                    for k in 0..n {
                        let g = dz[t * n + k] / norm;
                        if g != 0.0 {
                            grad[t * d..(t + 1) * d].iter_mut().zip(&c.ctc_w[k * d..(k + 1) * d]).for_each(|(o, &w)| *o += g * w);
                        }
                    }
                }
                (nll / norm as f64, grad)
            }
            Decoder::Rnnt(r) => {
                // Teacher forcing: one LSTM step per label prefix (zeros first).
                let (h_dim, jh) = (hp.pred_hidden, hp.joint_hidden);
                let mut pred_proj = vec![0f32; (labels.len() + 1) * jh];
                let (mut h, mut c) = (vec![0f32; h_dim], vec![0f32; h_dim]);
                let (mut h2, mut c2, mut gates) = (vec![0f32; h_dim], vec![0f32; h_dim], vec![0f32; 4 * h_dim]);
                let mut x = vec![0f32; h_dim];
                for u in 0..=labels.len() {
                    if u > 0 {
                        let prev = labels[u - 1] as usize;
                        x.copy_from_slice(&r.pred_embed[prev * h_dim..(prev + 1) * h_dim]);
                    }
                    lstm_step(&x, &h, &c, &r.lstm_wx[0], &r.lstm_wh[0], &r.lstm_b[0], h_dim, &mut h2, &mut c2, &mut gates);
                    matvec_add(&r.joint_pred_w, Some(&r.joint_pred_b), &h2, jh, h_dim, &mut pred_proj[u * jh..(u + 1) * jh]);
                    std::mem::swap(&mut h, &mut h2);
                    std::mem::swap(&mut c, &mut c2);
                }
                let n_class = hp.joint_n_classes;
                let joint = HostJointRef {
                    enc_w: &r.joint_enc_w,
                    enc_b: &r.joint_enc_b,
                    out_w: &r.joint_out_w,
                    out_b: &r.joint_out_b,
                    d_enc: d,
                    hidden: jh,
                    n_out: n_class,
                    activation: "relu",
                };
                transducer_enc_grad(&enc_host, t_enc, &joint, &pred_proj, &labels, n_class - 1, n_class, Transducer::Rnnt)?
            }
        };
        Ok(crate::lora_train::host_loss_surrogate(enc, &enc_host, grad, loss, &m.device))
    }
}

/// Longest span encoded at once: 25 s of 40 ms frames.
const WINDOW_FRAMES: usize = 625;
/// Context encoded on each side of a window's kept frames and discarded (2 s).
const WINDOW_CTX_FRAMES: usize = 50;

impl<B: Backend> Gigaam<B> {
    fn vocabulary_boost(&self, phrases: &[String]) -> Option<PhraseBoost> {
        let mut ids_of = Vec::new();
        for term in &transcribe_core::prompting::terms(phrases) {
            let lower = term.to_lowercase();
            let forms = if lower != *term { vec![term.clone(), lower] } else { vec![lower] };
            for form in forms {
                let ids = self.tok.encode_sentencepiece_bpe(&form, 0, -1, true);
                if !ids.is_empty() && !ids.iter().any(|&id| self.tok.is_unknown(id)) {
                    ids_of.push(ids);
                }
            }
        }
        let boost = PhraseBoost::new(&ids_of, 3.0);
        (!boost.is_empty()).then_some(boost)
    }

    /// Decodes the next `t_enc` encoder frames of the utterance of `st`.
    fn decode(&self, encoded: &[f32], t_enc: usize, boost: Option<&PhraseBoost>, st: &mut DecodeState) {
        match &self.decoder {
            Decoder::Rnnt(r) => decode_rnnt_greedy(r, &self.hp, encoded, t_enc, boost, st),
            Decoder::Ctc(c) => {
                decode_ctc_greedy_gigaam(&c.ctc_w, &c.ctc_b, self.hp.enc_d_model, self.hp.head_n_classes, encoded, t_enc, boost, st)
            }
        }
    }

    fn text(&self, tokens: &[i32]) -> String {
        self.tok.decode(tokens).trim().to_string()
    }

    fn transcript(&self, DecodeState { tokens, frames, .. }: &DecodeState, params: &RunParams) -> Transcript {
        let text = self.text(tokens);
        let sec_per_frame = (self.hp.fe_hop_length * self.hp.enc_subsampling_factor) as f64 / (self.hp.fe_sample_rate as f64);
        let words: Vec<Word> = tokens
            .iter()
            .zip(frames)
            .map(|(&tok_id, &f)| Word {
                start: f as f64 * sec_per_frame,
                end: (f + 1) as f64 * sec_per_frame,
                text: self.tok.decode(&[tok_id]),
            })
            .collect();
        let token_rows = if matches!(params.timestamps, TimestampKind::Token | TimestampKind::Auto) {
            tokens
                .iter()
                .zip(&words)
                .enumerate()
                .map(|(wi, (&id, w))| Token {
                    id,
                    text: w.text.clone(),
                    start: w.start,
                    end: w.end,
                    p: 1.0,
                    seg_index: Some(0),
                    word_index: Some(wi),
                })
                .collect()
        } else {
            Vec::new()
        };
        let segments = match (words.first(), words.last()) {
            (Some(first), Some(last)) => {
                vec![Segment { start: first.start, end: last.end, text: text.clone(), words: words.clone(), speaker: None }]
            }
            _ => Vec::new(),
        };
        Transcript {
            text,
            raw_text: None,
            segments,
            tokens: token_rows,
            language: params.language.clone(),
            tokens_per_second: 0.0,
            decode_secs: 0.0,
        }
    }

    fn streams(&self) -> bool {
        self.hp.encoder_kind == EncoderKind::Zapformer
            && self.hp.zap_causal_frontend
            && STREAM_CHUNKS[0] % self.hp.zap_max_downsampling == 0
    }

    /// Encodes and decodes the first `n_frames` mel frames of the pending audio.
    fn stream_chunk(&self, st: &mut GigaamStream<B>, n_frames: usize) {
        let Encoder::Zapformer(enc) = &self.encoder else { unreachable!("only Zapformer models stream") };
        let hop = self.hp.fe_hop_length;
        let (mel, n) = self.mel.compute(&st.pcm[..(n_frames - 1) * hop + self.hp.fe_win_length]);
        debug_assert_eq!(n, n_frames);
        st.pcm.drain(..n_frames * hop);
        let language = self.stream_params.language.as_deref();
        let x = transcribe_core::timing::encode(|| self.encode_zapformer(enc, mel, n, language, Some(&mut st.encoder)));
        self.decode(&crate::host_vec(&x), x.dims()[0], st.boost.as_ref(), &mut st.decoder);
    }
}

impl<B: Backend> Session for Gigaam<B> {
    fn arch(&self) -> &'static str {
        "gigaam"
    }

    fn supports(&self, feature: Feature) -> bool {
        match feature {
            Feature::Timestamps | Feature::Vocabulary => true,
            Feature::Streaming => self.streams(),
            _ => false,
        }
    }

    fn native_stream(&mut self) -> Option<&mut dyn StreamSession> {
        self.streams().then_some(self as &mut dyn StreamSession)
    }

    fn configure_stream(&mut self, ext: &StreamExt) -> Result<(), SessionError> {
        let StreamExt::Gigaam(g) = ext else {
            return Err(SessionError::Unsupported(format!("gigaam: unsupported stream extension {ext:?}")));
        };
        if !self.streams() {
            return Err(SessionError::Unsupported("gigaam: this model does not stream".into()));
        }
        let frame_ms = self.hp.enc_subsampling_factor * self.hp.fe_hop_length * 1000 / self.hp.fe_sample_rate;
        let ms = g.future_context_ms.unwrap_or(640) as usize;
        self.stream_chunk = STREAM_CHUNKS.into_iter().find(|c| c * frame_ms == ms).ok_or_else(|| {
            SessionError::InvalidArg(format!("gigaam: future context of {ms} ms, not one of {:?}", STREAM_CHUNKS.map(|c| c * frame_ms)))
        })?;
        Ok(())
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let boost = self.vocabulary_boost(&params.phrases);
        let mut n_tokens = 0usize;
        let mut res = stamp_result(
            || {
                let (mel_buf, n_frames) = self.mel.compute(audio);
                if n_frames == 0 {
                    return Ok(Transcript::new(String::new()));
                }
                let (encoded, t_enc) = self.encode_windowed(mel_buf, n_frames, params.language.as_deref());
                if params.aborted() {
                    return Err(SessionError::aborted_empty());
                }
                let mut st = DecodeState::new(&self.hp);
                self.decode(&encoded, t_enc, boost.as_ref(), &mut st);
                n_tokens = st.tokens.len();
                Ok(self.transcript(&st, params))
            },
            1,
        )?;
        if res.decode_secs > 0.0 {
            res.tokens_per_second = n_tokens as f64 / res.decode_secs;
        }
        Ok(res)
    }
}

impl<B: Backend> StreamSession for Gigaam<B> {
    fn begin(&mut self, params: &RunParams) {
        self.stream_params = params.clone();
        self.stream = None;
    }

    fn feed(&mut self, audio: &[f32]) -> Result<Option<String>, SessionError> {
        let mut st = self.stream.take().unwrap_or_else(|| GigaamStream {
            pcm: Vec::new(),
            boost: self.vocabulary_boost(&self.stream_params.phrases),
            encoder: ZapStream::new(self.hp.enc_n_layers),
            decoder: DecodeState::new(&self.hp),
        });
        st.pcm.extend_from_slice(audio);
        let before = st.decoder.tokens.len();
        let frames = self.stream_chunk * self.hp.enc_subsampling_factor;
        while st.pcm.len() >= (frames - 1) * self.hp.fe_hop_length + self.hp.fe_win_length {
            self.stream_chunk(&mut st, frames);
        }
        let text = (st.decoder.tokens.len() > before).then(|| self.text(&st.decoder.tokens));
        self.stream = Some(st);
        Ok(text)
    }

    /// Emitted tokens are final.
    fn append_only(&self) -> bool {
        true
    }

    fn flush(&mut self) -> Result<Transcript, SessionError> {
        let Some(mut st) = self.stream.take() else {
            return Ok(Transcript::new(String::new()));
        };
        if let Some(rest) = st.pcm.len().checked_sub(self.hp.fe_win_length) {
            self.stream_chunk(&mut st, rest / self.hp.fe_hop_length + 1);
        }
        Ok(self.transcript(&st.decoder, &self.stream_params))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs a model and a recording: GIGAAM_GGUF, GIGAAM_WAV"]
    fn probe_zapformer_e2e() {
        let path = std::env::var("GIGAAM_GGUF")
            .unwrap_or_else(|_| "/home/ajroas/proyectos/transcribe-rs/models/gigaam-F16.gguf".into());
        let wav = std::env::var("GIGAAM_WAV")
            .unwrap_or_else(|_| "/tmp/transcribe.cpp/samples/ru.wav".into());
        let gguf = GgufFile::open(std::path::Path::new(&path)).unwrap();
        for t in &gguf.tensors {
            if t.name.contains("joint") || t.name.contains("pred") || t.name.contains("lstm") {
                println!("tensor {} dims={:?}", t.name, t.dims);
            }
        }
        let device = <transcribe_core::backend::Cpu as Backend>::Device::default();
        let s = Gigaam::<transcribe_core::backend::Cpu>::load(&gguf, &device).unwrap();
        let audio = transcribe_core::audio::Audio::load_16k_mono(std::path::Path::new(&wav)).unwrap();
        let (mel_buf, n_frames) = s.mel.compute(&audio.samples);
        println!("mel: n_frames={n_frames} len={} first5={:?}", mel_buf.len(), &mel_buf[..5.min(mel_buf.len())]);
        let x = match &s.encoder {
            Encoder::Zapformer(z) => s.encode_zapformer(z, mel_buf, n_frames, None, None),
            _ => panic!("expected zapformer"),
        };
        let t_enc = x.dims()[0];
        let encoded: Vec<f32> = crate::host_vec(&x);
        let norm: f32 = encoded.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("encoded: t_enc={t_enc} len={} norm={norm:.4} first6={:?}", encoded.len(), &encoded[..6.min(encoded.len())]);
        let mut st = DecodeState::new(&s.hp);
        match &s.decoder {
            Decoder::Rnnt(r) => {
                // diagnostic: first-frame logits
                let n_class = s.hp.joint_n_classes;
                let blank_id = n_class - 1;
                println!("n_class={n_class} blank_id={blank_id} enc_d={} jh={} pred_hidden={}", s.hp.enc_d_model, s.hp.joint_hidden, s.hp.pred_hidden);
                let enc_p0: Vec<f32> = {
                    let mut v = vec![0.0f32; s.hp.joint_hidden];
                    matvec_add(&r.joint_enc_w, Some(&r.joint_enc_b), &encoded[..s.hp.enc_d_model], s.hp.joint_hidden, s.hp.enc_d_model, &mut v);
                    v
                };
                println!("enc_proj0 norm={:.4} first3={:?}", enc_p0.iter().map(|x| x*x).sum::<f32>().sqrt(), &enc_p0[..3]);
                let h = vec![0.0f32; s.hp.pred_hidden];
                let c = vec![0.0f32; s.hp.pred_hidden];
                let mut h2 = vec![0.0f32; s.hp.pred_hidden];
                let mut c2 = vec![0.0f32; s.hp.pred_hidden];
                let mut gates = vec![0.0f32; 4 * s.hp.pred_hidden];
                lstm_step(&vec![0.0f32; s.hp.pred_hidden], &h, &c, &r.lstm_wx[0], &r.lstm_wh[0], &r.lstm_b[0], s.hp.pred_hidden, &mut h2, &mut c2, &mut gates);
                println!("lstm h_next norm={:.4} first3={:?}", h2.iter().map(|x| x*x).sum::<f32>().sqrt(), &h2[..3]);
                let mut pred_proj = vec![0.0f32; s.hp.joint_hidden];
                matvec_add(&r.joint_pred_w, Some(&r.joint_pred_b), &h2, s.hp.joint_hidden, s.hp.pred_hidden, &mut pred_proj);
                let mut join = vec![0.0f32; s.hp.joint_hidden];
                for i in 0..s.hp.joint_hidden { join[i] = (enc_p0[i] + pred_proj[i]).max(0.0); }
                let mut logits = vec![0.0f32; n_class];
                matvec_add(&r.joint_out_w, Some(&r.joint_out_b), &join, n_class, s.hp.joint_hidden, &mut logits);
                let mut idx: Vec<usize> = (0..n_class).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
                println!("top5 logits: {:?}", idx[..5.min(n_class)].iter().map(|&i| (i, format!("{:.4}", logits[i]))).collect::<Vec<_>>());
            }
            Decoder::Ctc(_) => {}
        };
        s.decode(&encoded, t_enc, None, &mut st);
        let DecodeState { tokens, frames, .. } = st;
        println!("tokens: {} frames: {:?}", tokens.len(), &frames[..frames.len().min(8)]);
        println!("text: {}", s.tok.decode(&tokens));
        assert!(!tokens.is_empty(), "RNN-T emitted no tokens");
    }

    #[test]
    fn test_mixed_radix_fft_320_dc() {
        let n = 320;
        let x = vec![1.0f32; n];
        let mut out = vec![0.0f32; 2 * n];
        mixed_radix_fft(&x, n, &mut out);
        assert!((out[0] - n as f32).abs() < 1e-3);
        assert!(out[1].abs() < 1e-3);
        for k in 1..n {
            assert!(out[2 * k].abs() < 1e-3 && out[2 * k + 1].abs() < 1e-3);
        }
    }

    #[test]
    fn test_decode_ctc_greedy_gigaam() {
        // d_model=2, n_classes=4 (blank=3)
        let ctc_w = vec![
            1.0, 0.0, // class 0
            0.0, 1.0, // class 1
            -1.0, 0.0, // class 2
            0.0, -1.0, // class 3 (blank)
        ];
        let ctc_b = vec![0.0; 4];
        let encoded = vec![
            1.0, 0.0, // 0
            1.0, 0.0, // 0 (collapsed)
            0.0, -1.0, // 3 (blank)
            1.0, 0.0, // 0
            0.0, 1.0, // 1
        ];
        // In two pieces, cut inside the repeated label.
        let mut st = DecodeState { tokens: vec![], frames: vec![], offset: 0, boost: 0, prev: -1, h: vec![], c: vec![] };
        decode_ctc_greedy_gigaam(&ctc_w, &ctc_b, 2, 4, &encoded[..2], 1, None, &mut st);
        decode_ctc_greedy_gigaam(&ctc_w, &ctc_b, 2, 4, &encoded[2..], 4, None, &mut st);
        assert_eq!(st.tokens, vec![0, 0, 1]);
        assert_eq!(st.frames, vec![0, 3, 4]);
    }

    /// A small Zapformer with made-up weights, in a file.
    fn tiny_zapformer(path: &std::path::Path) {
        use transcribe_core::gguf::{GgufWriter, MetaValue as M};
        let mut file = GgufWriter::new();
        let ints = |v: &[i32]| M::Array(v.iter().map(|&x| M::I32(x)).collect());
        let floats = |v: &[f32]| M::Array(v.iter().map(|&x| M::F32(x)).collect());
        let enc = |k: &str| format!("stt.gigaam.encoder.{k}");
        const D: usize = 8;
        const MELS: usize = 16;
        const CLASSES: usize = 5;
        const HIDDEN: usize = 6;
        let (layers, dims, down, kernels) = ([2, 2, 1], [8, 12, 8], [1, 2, 1], [5, 3, 5]);
        let (heads, head, ff) = (2, 4, 2);
        for (k, v) in [
            ("n_layers", 5),
            ("d_model", D),
            ("subsampling_factor", 4),
            ("feat_in", MELS),
        ] {
            file.meta(&enc(k), M::U32(v as u32));
        }
        file.meta("stt.gigaam.head_kind", M::String("rnnt".into()))
            .meta(&enc("type"), M::String("zapformer".into()))
            .meta(&enc("causal_frontend"), M::Bool(true))
            .meta(&enc("frontend_channels"), ints(&[2, 3, 4]))
            .meta(&enc("stage_layers"), ints(&layers))
            .meta(&enc("stage_dims"), ints(&dims))
            .meta(&enc("stage_heads"), ints(&[heads; 3]))
            .meta(&enc("stage_qdim"), ints(&[head; 3]))
            .meta(&enc("stage_vdim"), ints(&[head; 3]))
            .meta(&enc("stage_ff_mult"), ints(&[ff; 3]))
            .meta(&enc("stage_conv_kernel"), ints(&kernels))
            .meta(&enc("stage_downsampling"), ints(&down))
            .meta(&enc("stage_input_scales"), floats(&[1.5, 1.2, 0.8]))
            .meta(&enc("stage_0.residual_scales"), floats(&[-0.9, 0.4, 0.7]))
            .meta(&enc("stage_1.residual_scales"), floats(&[-0.8, 0.3, 0.6]))
            .meta(&enc("stage_2.residual_scales"), floats(&[-1.0, 0.9]))
            .meta(&enc("out_norm.scale"), M::F32(0.9))
            .meta(&enc("out_norm.eps"), M::F32(0.1))
            .meta(&enc("rope_base"), M::F32(10000.0))
            .meta("stt.gigaam.predictor.hidden", M::U32(HIDDEN as u32))
            .meta("stt.gigaam.predictor.n_layers", M::U32(1))
            .meta("stt.gigaam.predictor.vocab", M::U32(CLASSES as u32))
            .meta("stt.gigaam.joint.hidden", M::U32(HIDDEN as u32))
            .meta("stt.gigaam.joint.num_classes", M::U32(CLASSES as u32))
            .meta("stt.frontend.num_mels", M::U32(MELS as u32))
            .meta("stt.frontend.sample_rate", M::U32(16000))
            .meta("stt.frontend.n_fft", M::U32(320))
            .meta("stt.frontend.win_length", M::U32(320))
            .meta("stt.frontend.hop_length", M::U32(160))
            .meta("stt.frontend.log_clamp_min", M::F32(1e-9))
            .meta("stt.frontend.log_clamp_max", M::F32(1e9))
            .meta("tokenizer.ggml.model", M::String("unigram".into()))
            .meta(
                "tokenizer.ggml.tokens",
                M::Array(["\u{2581}a", "b", "\u{2581}c", "d"].map(|t| M::String(t.into())).to_vec()),
            );

        let mut seed = 0.0f32;
        let mut add = |name: String, dims: &[usize]| {
            seed += 0.137;
            let v: Vec<f32> = (0..dims.iter().product()).map(|i| 0.5 * ((i as f32 + 1.0) * seed).sin()).collect();
            file.tensor_f32(&name, dims, &v);
        };
        for (i, (from, to)) in [(1, 2), (2, 3), (3, 4)].into_iter().enumerate() {
            add(format!("enc.frontend.conv.{i}.weight"), &[3, 3, from, to]);
            add(format!("enc.frontend.conv.{i}.bias"), &[to]);
        }
        for (n, shape) in [("dw", [3, 3, 1, 4]), ("pw1", [1, 1, 4, 12]), ("pw2", [1, 1, 12, 4])] {
            add(format!("enc.frontend.convnext.conv.{n}.weight"), &shape);
            add(format!("enc.frontend.convnext.conv.{n}.bias"), &[shape[3]]);
        }
        let mut linear = |name: String, from: usize, to: usize| {
            add(format!("{name}.weight"), &[from, to]);
            add(format!("{name}.bias"), &[to]);
        };
        linear("enc.frontend.out".into(), 4 * 3, D);
        for s in 0..3 {
            let (sd, wide) = (dims[s] as usize, down[s] as usize * D);
            linear(format!("enc.stages.{s}.proj"), wide, sd);
            linear(format!("enc.stages.{s}.proj_out"), sd, wide);
            for l in 0..layers[s] {
                let p = format!("enc.stages.{s}.layers.{l}");
                let (dv, hidden) = ((heads * head) as usize, sd * ff as usize);
                for (n, from, to) in [
                    ("ff1.in", sd, hidden),
                    ("ff1.out", hidden, sd),
                    ("attn.qk_in", sd, 2 * dv),
                    ("attn.vg_in", sd, 3 * dv),
                    ("attn.out", dv, sd),
                    ("conv_in", sd, 2 * sd),
                    ("conv_out", sd, sd),
                    ("ff2.in", sd, hidden),
                    ("ff2.out", hidden, sd),
                ] {
                    linear(format!("{p}.{n}"), from, to);
                }
                linear(format!("{p}.attn.in_norm"), 1, sd);
                linear(format!("{p}.out_norm"), 1, sd);
                linear(format!("{p}.conv.weighted_mean"), 1, sd);
                linear(format!("{p}.conv.dw"), kernels[s] as usize, sd);
            }
        }
        for (n, from, to) in [("joint.enc", D, HIDDEN), ("joint.pred", HIDDEN, HIDDEN), ("joint.out", HIDDEN, CLASSES)] {
            linear(n.into(), from, to);
        }
        add("pred.embed.weight".into(), &[HIDDEN, CLASSES]);
        add("pred.lstm.0.Wx".into(), &[HIDDEN, 4 * HIDDEN]);
        add("pred.lstm.0.Wh".into(), &[HIDDEN, 4 * HIDDEN]);
        add("pred.lstm.0.bias".into(), &[4 * HIDDEN]);
        add("frontend.window".into(), &[320]);
        // Positive: the mel is a logarithm of the energies.
        file.tensor_f32("frontend.mel_filterbank", &[161, MELS], &(0..161 * MELS).map(|i| (i % 7) as f32 * 0.1).collect::<Vec<_>>());
        file.write(path).unwrap();
    }

    fn with_tiny<R>(name: &str, f: impl FnOnce(&GgufFile) -> R) -> R {
        let path = std::env::temp_dir().join(format!("gigaam-{name}-{}.gguf", std::process::id()));
        tiny_zapformer(&path);
        let gguf = GgufFile::open(&path).unwrap();
        let out = f(&gguf);
        drop(gguf); // Windows: the file is mapped
        if std::env::var_os("GIGAAM_KEEP_TINY").is_none() {
            let _ = std::fs::remove_file(&path);
        }
        out
    }

    /// `mel` in chunks of `chunk` encoder frames.
    fn encode_chunks<B: Backend>(m: &Gigaam<B>, mel: &[f32], n_frames: usize, chunk: usize) -> Vec<f32> {
        let Encoder::Zapformer(enc) = &m.encoder else { panic!("a Zapformer") };
        let mut st = ZapStream::new(m.hp.enc_n_layers);
        let mut out = Vec::new();
        for from in (0..n_frames).step_by(4 * chunk) {
            let n = (4 * chunk).min(n_frames - from);
            let part = mel.chunks(n_frames).flat_map(|row| row[from..from + n].to_vec()).collect();
            out.extend(crate::host_vec(&m.encode_zapformer(enc, part, n, None, Some(&mut st))));
        }
        out
    }

    /// Against `GigaAMStreaming`'s encoder (salute-developers/GigaAM) with the same
    /// weights: longer than the context it keeps, and with a last chunk that is short and odd.
    #[test]
    fn zapformer_stream_matches_upstream() {
        with_tiny("upstream", |gguf| {
            let m = Gigaam::<transcribe_core::backend::Cpu>::load(gguf, &Default::default()).unwrap();
            let n = 197;
            let mel: Vec<f32> = (0..16 * n).map(|i| ((i as f64 + 1.0) * 0.37).sin() as f32).collect();
            for (chunk, golden) in GOLDEN {
                let out = encode_chunks(&m, &mel, n, chunk);
                assert_eq!(out.len(), 50 * 8);
                for (t, want) in golden {
                    let got = &out[t * 8..][..4];
                    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "chunk {chunk} frame {t}: {got:?} != {want:?}");
                }
            }
        });
    }

    /// The text does not depend on how the audio is cut, nor on the stream before it.
    #[test]
    fn stream_packets_do_not_change_the_text() {
        with_tiny("packets", |gguf| {
            let mut m = Gigaam::<transcribe_core::backend::Cpu>::load(gguf, &Default::default()).unwrap();
            let audio: Vec<f32> = (0..40_000).map(|i| (i as f32 * 0.05 * (1.0 + (i / 3000) as f32)).sin()).collect();
            let mut texts = Vec::new();
            for (ms, packet) in [(160, 40_000), (160, 1), (160, 777), (640, 40_000), (640, 5000)] {
                m.configure_stream(&StreamExt::Gigaam(transcribe_core::session::GigaamStreamExt { future_context_ms: Some(ms) })).unwrap();
                m.begin(&RunParams::default());
                for part in audio.chunks(packet) {
                    m.feed(part).unwrap();
                }
                let tr = m.flush().unwrap();
                assert!(tr.tokens.windows(2).all(|w| w[0].start <= w[1].start));
                texts.push(tr.text);
            }
            assert!(!texts[0].is_empty() && !texts[3].is_empty(), "{texts:?}");
            assert_eq!(texts[0], texts[1]);
            assert_eq!(texts[0], texts[2]);
            assert_eq!(texts[3], texts[4]);
            // Nothing pending, and less than a mel frame.
            assert_eq!(m.flush().unwrap().text, "");
            m.feed(&audio[..100]).unwrap();
            assert_eq!(m.flush().unwrap().text, "");
            assert!(m.configure_stream(&StreamExt::Gigaam(transcribe_core::session::GigaamStreamExt { future_context_ms: Some(200) })).is_err());
        });
    }

    type Frame = (usize, [f32; 4]);
    const GOLDEN: [(usize, [Frame; 6]); 3] = [
        (4, [(0, [-0.50999, -2.08539, -0.78977, -0.35852]), (3, [-0.69599, -0.17393, -0.86502, 0.82462]), (4, [0.31097, 0.06208, 0.53267, -0.05874]), (31, [1.17325, -0.89394, 1.01573, -0.65469]), (40, [0.74111, -1.70169, 0.79858, -0.35056]), (49, [1.12093, -0.71766, 1.15931, -0.41984])]),
        (8, [(0, [-0.49832, -2.04742, -0.83617, -0.37291]), (3, [-0.58818, 0.0469, -0.76996, 0.8299]), (4, [0.31104, 0.06296, 0.53319, -0.05733]), (31, [1.17338, -0.89341, 1.01601, -0.65419]), (40, [0.74168, -1.70144, 0.79863, -0.35075]), (49, [1.12092, -0.71775, 1.15931, -0.41993])]),
        (16, [(0, [-0.49951, -1.99727, -0.88716, -0.37693]), (3, [-0.58397, 0.06321, -0.77484, 0.80622]), (4, [0.31291, 0.07816, 0.52904, -0.05479]), (31, [1.17352, -0.89295, 1.01628, -0.65375]), (40, [0.74144, -1.70165, 0.79868, -0.35101]), (49, [1.12104, -0.71761, 1.1594, -0.4199])]),
    ];
}
