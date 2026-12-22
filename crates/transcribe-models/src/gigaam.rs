//! GigaAM family (v3-ctc, v3-rnnt, v3-e2e-ctc, v3-e2e-rnnt, v4-e2e-rnnt,
//! multilingual-v2-e2e-rnnt) — pure Rust port of
//! `transcribe.cpp/src/arch/gigaam/`.
//!
//! Supports both encoder architectures (Conformer with pre-projection rotary
//! attention and Zapformer with Conv2d+ConvNeXt frontend, multi-stage
//! downsampling, gated attention, and optional FiLM/fusion language
//! conditioning) and both decoder heads (RNN-T LSTM+Joint and CTC).

use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::Mm;
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::{sigmoid, silu, softmax};
use transcribe_core::backend::Backend;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, Transcript, Word,
};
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

/// RMS norm of the rows. `x` is often shared (the attention input keeps a
/// clone of the residual stream), so nothing here works on it in place:
/// the square is a fresh map (`powf_scalar(2.0)` is `a * a` in
/// burn-ndarray) and the scale multiplies into the `[T, 1]` factor's new
/// output. Same operations, same results.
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

fn decode_rnnt_greedy(
    dec: &RnntDecoder,
    hp: &GigaamHParams,
    encoded: &[f32],
    t_enc: usize,
    boost: Option<&transcribe_core::phrase_boost::PhraseBoost>,
) -> (Vec<i32>, Vec<usize>) {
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

    let mut h_cur = vec![0.0f32; h_dim];
    let mut c_cur = vec![0.0f32; h_dim];
    let mut h_next = vec![0.0f32; h_dim];
    let mut c_next = vec![0.0f32; h_dim];
    let mut gates = vec![0.0f32; 4 * h_dim];
    let mut pred_in = vec![0.0f32; h_dim];
    let mut pred_proj = vec![0.0f32; jh];
    let mut join = vec![0.0f32; jh];
    let mut logits = vec![0.0f32; n_class];

    let mut out_tokens = Vec::new();
    let mut out_frames = Vec::new();
    let mut fresh = true;
    let mut predictor_dirty = true;
    let mut boost_state = transcribe_core::phrase_boost::ROOT;
    let mut scratch = Vec::new();

    for t in 0..t_enc {
        let enc_p = &enc_proj_all[t * jh..(t + 1) * jh];
        let mut sym_count = 0usize;
        loop {
            if predictor_dirty {
                if fresh {
                    pred_in.fill(0.0);
                } else {
                    let prev = *out_tokens.last().unwrap() as usize;
                    pred_in.copy_from_slice(&dec.pred_embed[prev * h_dim..(prev + 1) * h_dim]);
                }
                lstm_step(
                    &pred_in,
                    &h_cur,
                    &c_cur,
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
                Some(b) => b.biased_argmax(boost_state, &logits, blank_id, &mut scratch),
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
                    println!("dbg t={t} blank wins ({:.3})", logits[best]);
                }
                break;
            }
            if let Some(b) = boost {
                boost_state = b.next(boost_state, best as i32);
            }
            out_tokens.push(best as i32);
            out_frames.push(t);
            h_cur.copy_from_slice(&h_next);
            c_cur.copy_from_slice(&c_next);
            fresh = false;
            predictor_dirty = true;
            sym_count += 1;
            if max_sym > 0 && sym_count >= max_sym {
                break;
            }
        }
    }
    (out_tokens, out_frames)
}

pub fn decode_ctc_greedy_gigaam(
    ctc_w: &[f32],
    ctc_b: &[f32],
    d_model: usize,
    n_classes: usize,
    encoded: &[f32],
    t_enc: usize,
) -> (Vec<i32>, Vec<usize>) {
    decode_ctc_greedy_gigaam_boost(ctc_w, ctc_b, d_model, n_classes, encoded, t_enc, None)
}

fn decode_ctc_greedy_gigaam_boost(
    ctc_w: &[f32],
    ctc_b: &[f32],
    d_model: usize,
    n_classes: usize,
    encoded: &[f32],
    t_enc: usize,
    boost: Option<&transcribe_core::phrase_boost::PhraseBoost>,
) -> (Vec<i32>, Vec<usize>) {
    let blank_id = (n_classes - 1) as i32;
    let mut row = vec![0.0f32; n_classes];
    let mut out_tokens = Vec::new();
    let mut out_frames = Vec::new();
    let mut prev: i32 = -1;
    let mut boost_state = transcribe_core::phrase_boost::ROOT;
    let mut scratch = Vec::new();
    for t in 0..t_enc {
        matvec_add(ctc_w, Some(ctc_b), &encoded[t * d_model..(t + 1) * d_model], n_classes, d_model, &mut row);
        let best = match boost {
            Some(b) => b.biased_argmax(boost_state, &row, blank_id as usize, &mut scratch),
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
        if best_i == prev {
            continue;
        }
        prev = best_i;
        if best_i == blank_id {
            continue;
        }
        if let Some(b) = boost {
            boost_state = b.next(boost_state, best_i);
        }
        out_tokens.push(best_i);
        out_frames.push(t);
    }
    (out_tokens, out_frames)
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
        })
    }

    /// One encoder pass over a mel slice, `[t_enc, d_model]`.
    fn encode_mel_tensor(&self, mel: Vec<f32>, n_frames: usize, language: Option<&str>) -> Tensor<B, 2> {
        transcribe_core::timing::encode(|| {
            match &self.encoder {
                Encoder::Conformer(c) => self.encode_conformer(c, mel, n_frames),
                Encoder::Zapformer(z) => self.encode_zapformer(z, mel, n_frames, language),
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
            let y = silu(y.lin(&b.ff1_lin1_t) + b.ff1_lin1_b.clone().unsqueeze_dim::<2>(0))
                .lin(&b.ff1_lin2_t)
                + b.ff1_lin2_b.clone().unsqueeze_dim::<2>(0);
            x = x + y * 0.5;

            // Pre-projection Rotary Self-Attention
            let y = layer_norm(x.clone(), &b.norm_attn_w, &b.norm_attn_b, CONFORMER_LN_EPS);
            let y_rot = apply_rope_neox(y.clone().reshape([t_enc, n_heads, hd]), &cos, &sin).reshape([t_enc, d]);
            let q = (y_rot.clone().lin(&b.attn_q_t) + b.attn_q_b.clone().unsqueeze_dim::<2>(0))
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1);
            let k_t = (y_rot.lin(&b.attn_k_t) + b.attn_k_b.clone().unsqueeze_dim::<2>(0))
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1)
                .swap_dims(1, 2);
            let v = (y.lin(&b.attn_v_t) + b.attn_v_b.clone().unsqueeze_dim::<2>(0))
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1);
            let o = crate::fast_ops::attention_heads(q, k_t.swap_dims(1, 2), v, scale);
            let o = o.lin(&b.attn_out_t) + b.attn_out_b.clone().unsqueeze_dim::<2>(0);
            x = x + o;

            // Conv module
            let y = layer_norm(x.clone(), &b.norm_conv_w, &b.norm_conv_b, CONFORMER_LN_EPS);
            let pw1 = y.lin(&b.conv_pw1_t) + b.conv_pw1_b.clone().unsqueeze_dim::<2>(0);
            let a = pw1.clone().slice([0..t_enc, 0..d]);
            let g = sigmoid(pw1.slice([0..t_enc, d..2 * d]));
            let gated = (a * g).transpose().unsqueeze_dim::<3>(0); // [1, d, T_enc]
            let dw = conv1d(
                gated,
                b.conv_dw_w.clone(),
                Some(b.conv_dw_b.clone()),
                ConvOptions::new([1], [dw_pad], [1], d),
            )
            .squeeze::<2>(0)
            .transpose();
            let dw = silu(layer_norm(dw, &b.conv_ln_w, &b.conv_ln_b, CONFORMER_LN_EPS));
            let y = dw.lin(&b.conv_pw2_t) + b.conv_pw2_b.clone().unsqueeze_dim::<2>(0);
            x = x + y;

            // Macaron FF2
            let y = layer_norm(x.clone(), &b.norm_ff2_w, &b.norm_ff2_b, CONFORMER_LN_EPS);
            let y = silu(y.lin(&b.ff2_lin1_t) + b.ff2_lin1_b.clone().unsqueeze_dim::<2>(0))
                .lin(&b.ff2_lin2_t)
                + b.ff2_lin2_b.clone().unsqueeze_dim::<2>(0);
            x = x + y * 0.5;

            x = layer_norm(x, &b.norm_out_w, &b.norm_out_b, CONFORMER_LN_EPS);
        }
        x
    }

    fn encode_zapformer(
        &self,
        enc: &ZapformerEncoder<B>,
        mel: Vec<f32>,
        n_frames: usize,
        language: Option<&str>,
    ) -> Tensor<B, 2> {
        let swish = self.hp.zap_swish;
        let d = self.hp.enc_d_model;
        // mel is [n_mels, n_frames] -> transpose to [1, 1, H=n_frames, W=n_mels]
        let mel_t = Tensor::<B, 2>::from_data(TensorData::new(mel, [self.hp.fe_num_mels, n_frames]), &self.device)
            .transpose()
            .reshape([1, 1, n_frames, self.hp.fe_num_mels]);
        // Conv0: causal time pad 2 on top, freq pad 1
        let pad_top = Tensor::zeros([1, 1, 2, self.hp.fe_num_mels], &self.device);
        let x = Tensor::cat(vec![pad_top, mel_t], 2);
        let x = zap_act_4d(
            conv2d(x, enc.fe.conv0_w.clone(), Some(enc.fe.conv0_b.clone()), ConvOptions::new([1, 1], [0, 1], [1, 1], 1)),
            swish,
            false,
        );
        let x = zap_act_4d(
            conv2d(x, enc.fe.conv1_w.clone(), Some(enc.fe.conv1_b.clone()), ConvOptions::new([2, 2], [1, 0], [1, 1], 1)),
            swish,
            false,
        );
        let x = zap_act_4d(
            conv2d(x, enc.fe.conv2_w.clone(), Some(enc.fe.conv2_b.clone()), ConvOptions::new([2, 2], [1, 0], [1, 1], 1)),
            swish,
            false,
        );
        // ConvNeXt block
        let [_, c2, t_orig, f_out] = x.dims();
        let res = x.clone();
        let pad_cn = Tensor::zeros([1, c2, 2, f_out], &self.device);
        let y = Tensor::cat(vec![pad_cn, x], 2);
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
        let mut x = x.lin(&enc.fe.out_w_t) + enc.fe.out_b.clone().unsqueeze_dim::<2>(0);

        let max_ds = self.hp.zap_max_downsampling;
        let pad_t = if t_orig % max_ds == 0 { 0 } else { max_ds - (t_orig % max_ds) };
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

        for (s, shp) in self.hp.zap_stages.iter().enumerate() {
            let sw = &enc.stages[s];
            let ds = shp.downsampling;
            let t_s = t_pad / ds;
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
            let (rope_cos, rope_sin) = build_zap_rope_tables(t_s, qdim, self.hp.zap_rope_base, &self.device);

            for (l, lw) in sw.layers.iter().enumerate() {
                let residual = x.clone();
                let qk_in = x.clone();

                // FF1
                let ff1 = zap_act_2d(
                    x.clone().lin(&lw.ff1_in_w_t) + lw.ff1_in_b.clone().unsqueeze_dim::<2>(0),
                    swish,
                    false,
                )
                .lin(&lw.ff1_out_w_t)
                    + lw.ff1_out_b.clone().unsqueeze_dim::<2>(0);
                // The fresh operand goes on the left: `x` still has clones
                // (`residual`, `qk_in`), and an in-place op on a shared
                // tensor makes burn copy it element by element.
                x = ff1 + x;

                // Attention
                let qk_norm = zap_rms_norm(qk_in, &lw.attn_in_norm_w);
                let qk = qk_norm.lin(&lw.attn_qk_in_w_t) + lw.attn_qk_in_b.clone().unsqueeze_dim::<2>(0);
                let qk_rot = apply_zap_rope_pairs(qk.reshape([t_s, 2 * h_cnt, qdim]), &rope_cos, &rope_sin);
                let q = qk_rot.clone().slice([0..t_s, 0..h_cnt, 0..qdim]).swap_dims(0, 1);
                let k_t = qk_rot.slice([0..t_s, h_cnt..2 * h_cnt, 0..qdim]).swap_dims(0, 1).swap_dims(1, 2);
                let vg = x.clone().lin(&lw.attn_vg_in_w_t) + lw.attn_vg_in_b.clone().unsqueeze_dim::<2>(0);
                let v_raw = vg.clone().slice([0..t_s, 0..dv]);
                let g_in = sigmoid(vg.clone().slice([0..t_s, dv..2 * dv]));
                let g_out = sigmoid(vg.slice([0..t_s, 2 * dv..3 * dv]));
                let v = (g_in * v_raw).reshape([t_s, h_cnt, vdim]).swap_dims(0, 1);
                let scores = softmax(q.mm_scaled(k_t, scale), 2);
                let o = scores.mm(v).swap_dims(0, 1).reshape([t_s, dv]) * g_out;
                let o = o.lin(&lw.attn_out_w_t) + lw.attn_out_b.clone().unsqueeze_dim::<2>(0);
                x = o + x;

                // Optional Conv + FF2
                if let Some(cv) = &lw.conv {
                    let sd = shp.dim;
                    let cg = x.clone().lin(&cv.in_w_t) + cv.in_b.clone().unsqueeze_dim::<2>(0);
                    let cx = cg.clone().slice([0..t_s, 0..sd]);
                    let gate = sigmoid(cg.slice([0..t_s, sd..2 * sd]));
                    let mean = cx.clone().mean_dim(0) * cv.weighted_mean_w.clone().unsqueeze_dim::<2>(0);
                    let dw_pad = (shp.conv_kernel - 1) / 2;
                    let dw = conv1d(
                        cx.transpose().unsqueeze_dim::<3>(0),
                        cv.dw_w.clone(),
                        Some(cv.dw_b.clone()),
                        ConvOptions::new([1], [dw_pad], [1], sd),
                    )
                    .squeeze::<2>(0)
                    .transpose();
                    let cy = zap_act_2d((dw + mean) * gate, swish, false).lin(&cv.out_w_t)
                        + cv.out_b.clone().unsqueeze_dim::<2>(0);
                    x = cy + x;

                    let ff2 = zap_act_2d(
                        x.clone().lin(&cv.ff2_in_w_t) + cv.ff2_in_b.clone().unsqueeze_dim::<2>(0),
                        swish,
                        false,
                    )
                    .lin(&cv.ff2_out_w_t)
                        + cv.ff2_out_b.clone().unsqueeze_dim::<2>(0);
                    x = ff2 + x;
                }

                let blended = (x - residual.clone()) * 0.25 + residual;
                x = zap_rms_norm(blended, &lw.out_norm_w);
                if let (Some((fw, fb)), Some(lv)) = (&lw.film, &lang_vec) {
                    let film = lv.clone().lin(fw) + fb.clone().unsqueeze_dim::<2>(0);
                    let sd = shp.dim;
                    let gamma = film.clone().slice([0..1, 0..sd]) + 1.0;
                    let beta = film.slice([0..1, sd..2 * sd]);
                    x = x * gamma + beta;
                }
                bypass = bypass + crate::fast_ops::mul_scalar_fresh(&x, shp.residual_scales[l + 1]);
            }

            x = stack_res + bypass.lin(&sw.proj_out_w_t);
            if ds > 1 {
                x = x.reshape([t_pad, d]);
            }
        }

        if pad_t > 0 {
            x = x.slice([0..t_orig, 0..d]);
        }
        let ms = x.clone().powf_scalar(2.0).mean_dim(1);
        let eps2 = self.hp.zap_out_norm_eps * self.hp.zap_out_norm_eps;
        x = x * (ms + eps2).sqrt().recip() * self.hp.zap_out_norm_scale;

        if let (Some(zl), Some(lv)) = (&enc.lang, &lang_vec) {
            let bias = lv.clone().lin(&zl.fusion_lang_w_t) + zl.fusion_in_b.clone().unsqueeze_dim::<2>(0);
            let y = relu(x.clone().lin(&zl.fusion_in_w_t) + bias).lin(&zl.fusion_out_w_t)
                + zl.fusion_out_b.clone().unsqueeze_dim::<2>(0);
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
            let ids = match &m.decoder {
                Decoder::Rnnt(r) => decode_rnnt_greedy(r, hp, &enc_host, t_enc, None).0,
                Decoder::Ctc(c) => decode_ctc_greedy_gigaam(&c.ctc_w, &c.ctc_b, d, hp.head_n_classes, &enc_host, t_enc).0,
            };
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

impl<B: Backend> Session for Gigaam<B> {
    fn arch(&self) -> &'static str {
        "gigaam"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Timestamps | Feature::Vocabulary)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let boost = {
            let terms = transcribe_core::prompting::terms(&params.phrases);
            if terms.is_empty() {
                None
            } else {
                let mut phrases = Vec::new();
                for term in &terms {
                    let ids = self.tok.encode_sentencepiece_bpe(term, 0, -1, true);
                    if !ids.is_empty() && !ids.iter().any(|&id| self.tok.is_unknown(id)) {
                        phrases.push(ids);
                    }
                    let lower = term.to_lowercase();
                    if lower != *term {
                        let ids = self.tok.encode_sentencepiece_bpe(&lower, 0, -1, true);
                        if !ids.is_empty() && !ids.iter().any(|&id| self.tok.is_unknown(id)) {
                            phrases.push(ids);
                        }
                    }
                }
                let b = transcribe_core::phrase_boost::PhraseBoost::new(&phrases, 3.0);
                (!b.is_empty()).then_some(b)
            }
        };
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
                let (tokens, frames) = match &self.decoder {
                    Decoder::Rnnt(r) => decode_rnnt_greedy(r, &self.hp, &encoded, t_enc, boost.as_ref()),
                    Decoder::Ctc(c) => decode_ctc_greedy_gigaam_boost(
                        &c.ctc_w,
                        &c.ctc_b,
                        self.hp.enc_d_model,
                        self.hp.head_n_classes,
                        &encoded,
                        t_enc,
                        boost.as_ref(),
                    ),
                };
                n_tokens = tokens.len();
                let text = self.tok.decode(&tokens).trim().to_string();
                let sec_per_frame = (self.hp.fe_hop_length * self.hp.enc_subsampling_factor) as f64
                    / (self.hp.fe_sample_rate as f64);
                let words: Vec<Word> = tokens
                    .iter()
                    .zip(frames.iter())
                    .map(|(&tok_id, &f)| Word {
                        start: f as f64 * sec_per_frame,
                        end: (f + 1) as f64 * sec_per_frame,
                        text: self.tok.decode(&[tok_id]),
                    })
                    .collect();
                let seg = Segment {
                    start: frames.first().copied().unwrap_or(0) as f64 * sec_per_frame,
                    end: (frames.last().copied().unwrap_or(0) + 1) as f64 * sec_per_frame,
                    text: text.clone(),
                    words,
                    speaker: None,
                };
                let token_rows: Vec<transcribe_core::session::Token> =
                    if matches!(params.timestamps, transcribe_core::session::TimestampKind::Token | transcribe_core::session::TimestampKind::Auto) {
                        tokens
                            .iter()
                            .zip(frames.iter())
                            .enumerate()
                            .map(|(wi, (&tok_id, &f))| transcribe_core::session::Token {
                                id: tok_id,
                                text: self.tok.decode(&[tok_id]),
                                start: f as f64 * sec_per_frame,
                                end: (f + 1) as f64 * sec_per_frame,
                                p: 1.0,
                                seg_index: Some(0),
                                word_index: Some(wi),
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                Ok(Transcript {
                    text,
                    raw_text: None,
                    segments: if n_tokens > 0 { vec![seg] } else { Vec::new() },
                    tokens: token_rows,
                    language: params.language.clone(),
                    tokens_per_second: 0.0,
                    decode_secs: 0.0,
                })
            },
            1,
        )?;
        if res.decode_secs > 0.0 {
            res.tokens_per_second = n_tokens as f64 / res.decode_secs;
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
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
            Encoder::Zapformer(z) => s.encode_zapformer(z, mel_buf, n_frames, None),
            _ => panic!("expected zapformer"),
        };
        let t_enc = x.dims()[0];
        let encoded: Vec<f32> = crate::host_vec(&x);
        let norm: f32 = encoded.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("encoded: t_enc={t_enc} len={} norm={norm:.4} first6={:?}", encoded.len(), &encoded[..6.min(encoded.len())]);
        let (tokens, frames) = match &s.decoder {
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
                decode_rnnt_greedy(r, &s.hp, &encoded, t_enc, None)
            }
            Decoder::Ctc(c) => decode_ctc_greedy_gigaam(&c.ctc_w, &c.ctc_b, s.hp.enc_d_model, s.hp.head_n_classes, &encoded, t_enc),
        };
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
        let (tokens, frames) = decode_ctc_greedy_gigaam(&ctc_w, &ctc_b, 2, 4, &encoded, 5);
        assert_eq!(tokens, vec![0, 0, 1]);
        assert_eq!(frames, vec![0, 3, 4]);
    }
}
