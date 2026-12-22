//! Nemotron-3-Diarization family (port of `src/arch/nemotron3_diar/`).
//!
//! Architecture: FeatureStacking x8 -> Linear(1024->512, no bias) ->
//! [spkcache | fifo | chunk_embs] -> embed_norm (LN) -> 31 pre-LN RoPE (NEOX)
//! Transformer blocks (fused QKV, GELU-erf FFN) -> final_norm (LN) ->
//! encoder_proj (512->192) -> subpixel Conv1d(192, 192*8, k=3, pad=1) ->
//! reshape [8*T_cat, 192] -> ReLU -> fc1 -> ReLU -> spk_head -> sigmoid
//! -> [8*T_cat, 8] (10 ms speaker activity).

use crate::fast_linear::{FastLinear, LinExt};
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::sigmoid;
use crate::fast_ops::gelu;
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile};
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, StreamSession, Transcript,
};

use crate::sortformer::probs_to_segments;

// ---------------------------------------------------------------------------
// Bit-exact PyTorch/Sleef logf_u10 (port of torch_logf.h)
// ---------------------------------------------------------------------------

#[inline]
fn dfmul_f2_f(x: (f32, f32), y: f32) -> (f32, f32) {
    let s = x.0 * y;
    (s, x.1.mul_add(y, x.0.mul_add(y, -s)))
}

#[inline]
fn dfadd2_f_f(x: f32, y: f32) -> (f32, f32) {
    let s = x + y;
    let v = s - x;
    (s, (x - (s - v)) + (y - v))
}

#[inline]
fn dfdiv(n: (f32, f32), d: (f32, f32)) -> (f32, f32) {
    let t = 1.0f32 / d.0;
    let s = n.0 * t;
    let u = t.mul_add(n.0, -s);
    let v = (-d.1).mul_add(t, (-d.0).mul_add(t, 1.0f32));
    (s, s.mul_add(v, n.1.mul_add(t, u)))
}

#[inline]
fn dfscale(d: (f32, f32), s: f32) -> (f32, f32) {
    (d.0 * s, d.1 * s)
}

#[inline]
fn dfadd_f2_f2(x: (f32, f32), y: (f32, f32)) -> (f32, f32) {
    let s = x.0 + y.0;
    (s, ((x.0 - s) + y.0 + x.1) + y.1)
}

#[inline]
fn dfadd_f2_f(x: (f32, f32), y: f32) -> (f32, f32) {
    let s = x.0 + y;
    (s, ((x.0 - s) + y) + x.1)
}

pub fn torch_logf_u10(d: f32) -> f32 {
    let o = d < f32::MIN_POSITIVE;
    let dd = if o { d * ((1u64 << 32) as f32) * ((1u64 << 32) as f32) } else { d };
    let mut e = (((dd * (1.0f32 / 0.75f32)).to_bits() as i32 >> 23) & 0xff) - 0x7f;
    let m = f32::from_bits((dd.to_bits() as i32 + ((-e) << 23)) as u32);
    if o {
        e -= 64;
    }
    let s = dfmul_f2_f((0.69314718246459960938f32, -1.904654323148236017e-09f32), e as f32);
    let x = dfdiv(dfadd2_f_f(-1.0f32, m), dfadd2_f_f(1.0f32, m));
    let x2 = x.0 * x.0;
    let mut t = 0.3027294874f32;
    t = t.mul_add(x2, 0.3996108174f32);
    t = t.mul_add(x2, 0.6666694880f32);
    let s = dfadd_f2_f2(s, dfscale(x, 2.0f32));
    let s = dfadd_f2_f(s, (x2 * x.0) * t);
    let mut r = s.0 + s.1;
    if dd.is_infinite() && dd > 0.0 {
        r = f32::INFINITY;
    }
    if dd < 0.0 || dd.is_nan() {
        r = f32::NAN;
    }
    if dd == 0.0 {
        r = f32::NEG_INFINITY;
    }
    r
}

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Nemotron3DiarHParams {
    pub max_speakers: usize,
    pub frame_hop: usize,
    pub output_hop: usize,
    pub upsample_factor: usize,

    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_d_ff: usize,
    pub enc_feat_in: usize,
    pub enc_subsampling_factor: usize,
    pub enc_rope_base: f32,
    pub enc_rotary_fraction: f32,
    pub enc_ln_eps: f32,
    pub enc_subsampling: String,
    pub enc_activation: String,

    pub head_d_model: usize,

    pub spkcache_sil_frames_per_spk: usize,
    pub pred_score_threshold: f32,
    pub scores_boost_latest: f32,
    pub sil_threshold: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_pos_scores_rate: f32,
    pub max_index: i64,

    pub stream_spkcache_len: usize,
    pub stream_fifo_len: usize,
    pub stream_chunk_len: usize,
    pub stream_chunk_right_context: usize,
    pub stream_spkcache_update_period: usize,

    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_window: String,
    pub fe_normalize: String,
    pub fe_dither: f32,
    pub fe_pre_emphasis: f32,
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

fn req_str(gguf: &GgufFile, key: &str) -> Result<String, SessionError> {
    gguf.get_str(key)
        .map(|s| s.to_string())
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

impl Nemotron3DiarHParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let hp = Self {
            max_speakers: req_u32(gguf, "stt.nemotron3_diar.max_speakers")?,
            frame_hop: req_u32(gguf, "stt.nemotron3_diar.frame_hop")?,
            output_hop: req_u32(gguf, "stt.nemotron3_diar.output_hop")?,
            upsample_factor: req_u32(gguf, "stt.nemotron3_diar.upsample_factor")?,
            enc_n_layers: req_u32(gguf, "stt.nemotron3_diar.encoder.n_layers")?,
            enc_d_model: req_u32(gguf, "stt.nemotron3_diar.encoder.d_model")?,
            enc_n_heads: req_u32(gguf, "stt.nemotron3_diar.encoder.n_heads")?,
            enc_d_ff: req_u32(gguf, "stt.nemotron3_diar.encoder.d_ff")?,
            enc_feat_in: req_u32(gguf, "stt.nemotron3_diar.encoder.feat_in")?,
            enc_subsampling_factor: req_u32(gguf, "stt.nemotron3_diar.encoder.subsampling_factor")?,
            enc_rope_base: req_f32(gguf, "stt.nemotron3_diar.encoder.rope_base")?,
            enc_rotary_fraction: req_f32(gguf, "stt.nemotron3_diar.encoder.rotary_fraction")?,
            enc_ln_eps: req_f32(gguf, "stt.nemotron3_diar.encoder.layer_norm_eps")?,
            enc_subsampling: req_str(gguf, "stt.nemotron3_diar.encoder.subsampling")?,
            enc_activation: req_str(gguf, "stt.nemotron3_diar.encoder.activation")?,
            head_d_model: req_u32(gguf, "stt.nemotron3_diar.head.d_model")?,
            spkcache_sil_frames_per_spk: req_u32(gguf, "stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk")?,
            pred_score_threshold: req_f32(gguf, "stt.nemotron3_diar.aosc.pred_score_threshold")?,
            scores_boost_latest: req_f32(gguf, "stt.nemotron3_diar.aosc.scores_boost_latest")?,
            sil_threshold: req_f32(gguf, "stt.nemotron3_diar.aosc.sil_threshold")?,
            strong_boost_rate: req_f32(gguf, "stt.nemotron3_diar.aosc.strong_boost_rate")?,
            weak_boost_rate: req_f32(gguf, "stt.nemotron3_diar.aosc.weak_boost_rate")?,
            min_pos_scores_rate: req_f32(gguf, "stt.nemotron3_diar.aosc.min_pos_scores_rate")?,
            max_index: req_u32(gguf, "stt.nemotron3_diar.aosc.max_index")? as i64,
            stream_spkcache_len: req_u32(gguf, "stt.nemotron3_diar.stream.spkcache_len")?,
            stream_fifo_len: req_u32(gguf, "stt.nemotron3_diar.stream.fifo_len")?,
            stream_chunk_len: req_u32(gguf, "stt.nemotron3_diar.stream.chunk_len")?,
            stream_chunk_right_context: req_u32(gguf, "stt.nemotron3_diar.stream.chunk_right_context")?,
            stream_spkcache_update_period: req_u32(gguf, "stt.nemotron3_diar.stream.spkcache_update_period")?,
            fe_num_mels: req_u32(gguf, "stt.frontend.num_mels")?,
            fe_sample_rate: req_u32(gguf, "stt.frontend.sample_rate")?,
            fe_n_fft: req_u32(gguf, "stt.frontend.n_fft")?,
            fe_win_length: req_u32(gguf, "stt.frontend.win_length")?,
            fe_hop_length: req_u32(gguf, "stt.frontend.hop_length")?,
            fe_window: req_str(gguf, "stt.frontend.window")?,
            fe_normalize: req_str(gguf, "stt.frontend.normalize")?,
            fe_dither: req_f32(gguf, "stt.frontend.dither")?,
            fe_pre_emphasis: req_f32(gguf, "stt.frontend.pre_emphasis")?,
        };
        if hp.enc_n_heads == 0 || hp.enc_d_model % hp.enc_n_heads != 0 {
            return Err(SessionError::Other("nemotron3_diar: d_model not divisible by n_heads".into()));
        }
        if hp.enc_subsampling != "feature_stacking" || hp.enc_activation != "gelu" || hp.enc_rotary_fraction != 1.0 {
            return Err(SessionError::Other("nemotron3_diar: unsupported encoder config".into()));
        }
        if hp.enc_subsampling_factor == 0 || hp.upsample_factor == 0 {
            return Err(SessionError::Other("nemotron3_diar: invalid subsampling/upsample factor".into()));
        }
        Ok(hp)
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

fn load_1d<B: Backend>(gguf: &GgufFile, name: &str, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    let n = data.len();
    Ok(Tensor::from_data(TensorData::new(data, [n]), device))
}

fn load_linear_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

struct BlockWeights<B: Backend> {
    norm1_w: Tensor<B, 1>,
    norm1_b: Tensor<B, 1>,
    attn_qkv_w: FastLinear<B>, // [d, 3*d]
    attn_out_w: FastLinear<B>, // [d, d]
    attn_out_b: Tensor<B, 1>,
    norm2_w: Tensor<B, 1>,
    norm2_b: Tensor<B, 1>,
    ff_in_w: FastLinear<B>,  // [d, d_ff]
    ff_in_b: Tensor<B, 1>,
    ff_out_w: FastLinear<B>, // [d_ff, d]
    ff_out_b: Tensor<B, 1>,
}

struct Nemotron3DiarWeights<B: Backend> {
    pre_encode_proj_w: FastLinear<B>, // [feat_in*sub, d]
    embed_norm_w: Tensor<B, 1>,
    embed_norm_b: Tensor<B, 1>,
    blocks: Vec<BlockWeights<B>>,
    final_norm_w: Tensor<B, 1>,
    final_norm_b: Tensor<B, 1>,
    enc_proj_w: FastLinear<B>,  // [d, hd]
    enc_proj_b: Tensor<B, 1>,
    upsample_w: Tensor<B, 3>,  // [hd*up, hd, 3]
    upsample_b: Tensor<B, 1>,  // [hd*up]
    fc1_w: FastLinear<B>,       // [hd, hd]
    fc1_b: Tensor<B, 1>,
    spk_head_w: FastLinear<B>,  // [hd, max_speakers]
    spk_head_b: Tensor<B, 1>,
    sil_emb_host: Vec<f32>,    // [d]
}

impl<B: Backend> Nemotron3DiarWeights<B> {
    fn load(gguf: &GgufFile, hp: &Nemotron3DiarHParams, device: &B::Device) -> Result<Self, SessionError> {
        let d = hp.enc_d_model;
        let dff = hp.enc_d_ff;
        let hd = hp.head_d_model;
        let spk = hp.max_speakers;
        let up = hp.upsample_factor;
        let fin = hp.enc_feat_in * hp.enc_subsampling_factor;

        let pre_encode_proj_w = load_linear_w(gguf, "enc.pre_encode.proj.weight", fin, d, device)?;
        let embed_norm_w = load_1d(gguf, "enc.embed.norm.weight", device)?;
        let embed_norm_b = load_1d(gguf, "enc.embed.norm.bias", device)?;

        let mut blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            blocks.push(BlockWeights {
                norm1_w: load_1d(gguf, &format!("{p}.norm_1.weight"), device)?,
                norm1_b: load_1d(gguf, &format!("{p}.norm_1.bias"), device)?,
                attn_qkv_w: load_linear_w(gguf, &format!("{p}.attn.qkv.weight"), d, 3 * d, device)?,
                attn_out_w: load_linear_w(gguf, &format!("{p}.attn.out.weight"), d, d, device)?,
                attn_out_b: load_1d(gguf, &format!("{p}.attn.out.bias"), device)?,
                norm2_w: load_1d(gguf, &format!("{p}.norm_2.weight"), device)?,
                norm2_b: load_1d(gguf, &format!("{p}.norm_2.bias"), device)?,
                ff_in_w: load_linear_w(gguf, &format!("{p}.ff.in.weight"), d, dff, device)?,
                ff_in_b: load_1d(gguf, &format!("{p}.ff.in.bias"), device)?,
                ff_out_w: load_linear_w(gguf, &format!("{p}.ff.out.weight"), dff, d, device)?,
                ff_out_b: load_1d(gguf, &format!("{p}.ff.out.bias"), device)?,
            });
        }

        let final_norm_w = load_1d(gguf, "enc.final_norm.weight", device)?;
        let final_norm_b = load_1d(gguf, "enc.final_norm.bias", device)?;
        let enc_proj_w = load_linear_w(gguf, "diar.encoder_proj.weight", d, hd, device)?;
        let enc_proj_b = load_1d(gguf, "diar.encoder_proj.bias", device)?;

        let up_data = gguf.load_f32("diar.upsample.conv.weight")?;
        let upsample_w = Tensor::from_data(TensorData::new(up_data, [hd * up, hd, 3]), device);
        let upsample_b = load_1d(gguf, "diar.upsample.conv.bias", device)?;

        let fc1_w = load_linear_w(gguf, "diar.fc1.weight", hd, hd, device)?;
        let fc1_b = load_1d(gguf, "diar.fc1.bias", device)?;
        let spk_head_w = load_linear_w(gguf, "diar.single_spk_head.weight", hd, spk, device)?;
        let spk_head_b = load_1d(gguf, "diar.single_spk_head.bias", device)?;
        let sil_emb_host = gguf.load_f32("diar.sil_emb")?;

        Ok(Self {
            pre_encode_proj_w,
            embed_norm_w,
            embed_norm_b,
            blocks,
            final_norm_w,
            final_norm_b,
            enc_proj_w,
            enc_proj_b,
            upsample_w,
            upsample_b,
            fc1_w,
            fc1_b,
            spk_head_w,
            spk_head_b,
            sil_emb_host,
        })
    }
}

// ---------------------------------------------------------------------------
// Tensor math (pre-LN RoPE NEOX Transformer + subpixel upsample)
// ---------------------------------------------------------------------------

fn layer_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(w), Some(b), eps, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let diff = x - mean;
    let var = diff.clone().powf_scalar(2.0).mean_dim(1);
    let norm = diff / (var + eps).sqrt();
    norm * w.clone().unsqueeze::<2>() + b.clone().unsqueeze::<2>()
}

fn linear<B: Backend>(x: Tensor<B, 2>, w: &FastLinear<B>, b: &Tensor<B, 1>) -> Tensor<B, 2> {
    w.forward(x) + b.clone().unsqueeze::<2>()
}

/// NeoX (rotate_half) RoPE on `[H, T, D]` for positions `0..T`.
fn apply_rope_neox<B: Backend>(x: Tensor<B, 3>, rope_base: f32) -> Tensor<B, 3> {
    let [h, t, d] = x.dims();
    let half = d / 2;
    let device = x.device();
    let mut cos_v = Vec::with_capacity(t * half);
    let mut sin_v = Vec::with_capacity(t * half);
    for pos in 0..t {
        for i in 0..half {
            let freq = 1.0f32 / rope_base.powf((2 * i) as f32 / d as f32);
            let ang = pos as f32 * freq;
            cos_v.push(ang.cos());
            sin_v.push(ang.sin());
        }
    }
    let cos: Tensor<B, 3> = Tensor::from_data(TensorData::new(cos_v, [1, t, half]), &device);
    let sin: Tensor<B, 3> = Tensor::from_data(TensorData::new(sin_v, [1, t, half]), &device);
    let x1 = x.clone().slice([0..h, 0..t, 0..half]);
    let x2 = x.slice([0..h, 0..t, half..d]);
    let y1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let y2 = x2 * cos + x1 * sin;
    Tensor::cat(vec![y1, y2], 2)
}

fn run_block<B: Backend>(
    x: Tensor<B, 2>,
    b: &BlockWeights<B>,
    hp: &Nemotron3DiarHParams,
) -> Tensor<B, 2> {
    let [t, d] = x.dims();
    let n_heads = hp.enc_n_heads;
    let hd = d / n_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    let h = layer_norm(x.clone(), &b.norm1_w, &b.norm1_b, hp.enc_ln_eps);
    let qkv = h.lin(&b.attn_qkv_w); // [T, 3*d]
    let q = qkv
        .clone()
        .slice([0..t, 0..d])
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1);
    let k = qkv
        .clone()
        .slice([0..t, d..(2 * d)])
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1);
    let v = qkv
        .slice([0..t, (2 * d)..(3 * d)])
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1);

    let q = apply_rope_neox(q, hp.enc_rope_base);
    let k = apply_rope_neox(k, hp.enc_rope_base);

    let o = crate::fast_ops::attention_heads(q, k, v, scale);
    let x = x + linear(o, &b.attn_out_w, &b.attn_out_b);

    let f = layer_norm(x.clone(), &b.norm2_w, &b.norm2_b, hp.enc_ln_eps);
    let f = linear(gelu(linear(f, &b.ff_in_w, &b.ff_in_b)), &b.ff_out_w, &b.ff_out_b);
    x + f
}

// ---------------------------------------------------------------------------
// Host-side AOSC streaming state machine (port of nemotron3_diar/stream.cpp)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StreamParams {
    pub chunk_len: usize,
    pub chunk_left_context: usize,
    pub chunk_right_context: usize,
    pub fifo_len: usize,
    pub spkcache_len: usize,
    pub spkcache_update_period: usize,
    pub spkcache_sil_frames_per_spk: usize,
    pub pred_score_threshold: f32,
    pub scores_boost_latest: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_pos_scores_rate: f32,
    pub max_index: i64,
}

impl StreamParams {
    pub fn from_hparams(hp: &Nemotron3DiarHParams) -> Self {
        Self {
            chunk_len: hp.stream_chunk_len,
            chunk_left_context: 0,
            chunk_right_context: hp.stream_chunk_right_context,
            fifo_len: hp.stream_fifo_len,
            spkcache_len: hp.stream_spkcache_len,
            spkcache_update_period: hp.stream_spkcache_update_period,
            spkcache_sil_frames_per_spk: hp.spkcache_sil_frames_per_spk,
            pred_score_threshold: hp.pred_score_threshold,
            scores_boost_latest: hp.scores_boost_latest,
            strong_boost_rate: hp.strong_boost_rate,
            weak_boost_rate: hp.weak_boost_rate,
            min_pos_scores_rate: hp.min_pos_scores_rate,
            max_index: hp.max_index,
        }
    }

    /// [`Self::from_hparams`] with a public diarize preset applied
    /// (transcribe.cpp `resolve_stream_params`, NVIDIA card presets): 0
    /// DEFAULT (GGUF cfg), 1 VERY_HIGH_LATENCY, 2 LOW_LATENCY, 3
    /// VERY_LOW_LATENCY, 4 ULTRA_LOW_LATENCY.
    pub fn resolve(hp: &Nemotron3DiarHParams, preset: u32) -> Self {
        let mut p = Self::from_hparams(hp);
        // (spkcache_len, fifo_len, chunk_len, chunk_right_context, spkcache_update_period)
        let row = match preset {
            1 => Some((264, 40, 340, 40, 300)),
            2 => Some((264, 264, 9, 4, 222)),
            3 => Some((264, 264, 6, 2, 222)),
            4 => Some((264, 264, 3, 1, 222)),
            _ => None,
        };
        if let Some((sc, f, c, rc, up)) = row {
            p.spkcache_len = sc;
            p.fifo_len = f;
            p.chunk_len = c;
            p.chunk_right_context = rc;
            p.spkcache_update_period = up;
        }
        p
    }
}

#[derive(Debug, Clone, Default)]
pub struct StreamState {
    pub spkcache: Vec<f32>,
    pub spkcache_preds: Vec<f32>,
    pub spkcache_n: usize,
    pub compressed: bool,
    pub fifo: Vec<f32>,
    pub fifo_preds: Vec<f32>,
    pub fifo_n: usize,
    pub total_preds: Vec<f32>,
    pub total_n: usize,
}

fn get_log_pred_scores(preds: &[f32], n: usize, n_spk: usize, thr: f32) -> Vec<f32> {
    let mut scores = vec![0.0f32; n * n_spk];
    let mut l1 = vec![0.0f32; n_spk];
    let log_half = (0.5f64.ln()) as f32;
    for i in 0..n {
        let mut acc = [0.0f32; 4];
        for s in 0..n_spk {
            let p = preds[i * n_spk + s];
            l1[s] = torch_logf_u10((1.0 - p).max(thr));
            acc[s % 4] += l1[s];
        }
        let l1sum = ((acc[0] + acc[1]) + acc[2]) + acc[3];
        for s in 0..n_spk {
            let p = preds[i * n_spk + s];
            let lp = torch_logf_u10(p.max(thr));
            scores[i * n_spk + s] = ((lp - l1[s]) + l1sum) - log_half;
        }
    }
    scores
}

fn disable_low_scores(preds: &[f32], scores: &mut [f32], n: usize, n_spk: usize, min_pos: usize) {
    for i in 0..n {
        for s in 0..n_spk {
            let idx = i * n_spk + s;
            if !(preds[idx] > 0.5) {
                scores[idx] = f32::NEG_INFINITY;
            }
        }
    }
    for s in 0..n_spk {
        let pos_count = (0..n).filter(|&i| scores[i * n_spk + s] > 0.0).count();
        if pos_count >= min_pos {
            for i in 0..n {
                let idx = i * n_spk + s;
                if preds[idx] > 0.5 && !(scores[idx] > 0.0) {
                    scores[idx] = f32::NEG_INFINITY;
                }
            }
        }
    }
}

fn boost_topk_scores(scores: &mut [f32], n: usize, n_spk: usize, k: usize, scale: f32) {
    if k == 0 {
        return;
    }
    let delta = scale * 0.5f32.ln();
    let kk = k.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    for s in 0..n_spk {
        for (idx, o) in order.iter_mut().enumerate() {
            *o = idx;
        }
        order.sort_by(|&a, &b| {
            let va = scores[a * n_spk + s];
            let vb = scores[b * n_spk + s];
            vb.total_cmp(&va).then_with(|| a.cmp(&b))
        });
        for &i in &order[..kk] {
            scores[i * n_spk + s] -= delta;
        }
    }
}

fn compress_spkcache(
    st: &mut StreamState,
    p: &StreamParams,
    n_spk: usize,
    emb_dim: usize,
    sil_emb: &[f32],
) {
    let n = st.spkcache_n;
    let l = p.spkcache_len;
    let sil = p.spkcache_sil_frames_per_spk;

    let per_spk = l / n_spk - sil;
    let strong = (per_spk as f32 * p.strong_boost_rate).floor() as usize;
    let weak = (per_spk as f32 * p.weak_boost_rate).floor() as usize;
    let min_pos = (per_spk as f32 * p.min_pos_scores_rate).floor() as usize;

    let mut scores = get_log_pred_scores(&st.spkcache_preds, n, n_spk, p.pred_score_threshold);
    disable_low_scores(&st.spkcache_preds, &mut scores, n, n_spk, min_pos);

    if p.scores_boost_latest > 0.0 {
        for i in l..n {
            for s in 0..n_spk {
                scores[i * n_spk + s] += p.scores_boost_latest;
            }
        }
    }
    boost_topk_scores(&mut scores, n, n_spk, strong, 2.0);
    boost_topk_scores(&mut scores, n, n_spk, weak, 1.0);

    let n_frames = n + sil;
    let mut scores_ext = vec![f32::INFINITY; n_frames * n_spk];
    scores_ext[..n * n_spk].copy_from_slice(&scores);

    let m = n_spk * n_frames;
    let mut flat: Vec<usize> = (0..m).collect();
    let flat_val = |f: usize| -> f32 {
        let s = f / n_frames;
        let i = f % n_frames;
        scores_ext[i * n_spk + s]
    };
    flat.sort_by(|&a, &b| {
        let va = flat_val(a);
        let vb = flat_val(b);
        vb.total_cmp(&va).then_with(|| a.cmp(&b))
    });
    let kk = l.min(m);
    let mut picks = vec![p.max_index; l];
    for j in 0..kk {
        let f = flat[j];
        picks[j] = if flat_val(f) == f32::NEG_INFINITY {
            p.max_index
        } else {
            f as i64
        };
    }
    picks.sort_unstable();

    let mut new_emb = vec![0.0f32; l * emb_dim];
    let mut new_preds = vec![0.0f32; l * n_spk];
    for j in 0..l {
        let idx = picks[j];
        let mut disabled = idx == p.max_index;
        let mut f = if disabled { 0 } else { (idx as usize) % n_frames };
        if !disabled && f >= n {
            disabled = true;
        }
        if disabled {
            f = 0;
        }
        if disabled {
            new_emb[j * emb_dim..(j + 1) * emb_dim].copy_from_slice(sil_emb);
        } else {
            new_emb[j * emb_dim..(j + 1) * emb_dim]
                .copy_from_slice(&st.spkcache[f * emb_dim..(f + 1) * emb_dim]);
            new_preds[j * n_spk..(j + 1) * n_spk]
                .copy_from_slice(&st.spkcache_preds[f * n_spk..(f + 1) * n_spk]);
        }
    }
    st.spkcache = new_emb;
    st.spkcache_preds = new_preds;
    st.spkcache_n = l;
}

fn streaming_update(
    st: &mut StreamState,
    p: &StreamParams,
    n_spk: usize,
    emb_dim: usize,
    chunk_embs: &[f32],
    t_diar: usize,
    preds80: &[f32],
    lc: usize,
    rc: usize,
    sil_emb: &[f32],
) {
    let s = st.spkcache_n;
    let f = st.fifo_n;
    let c = t_diar.saturating_sub(lc + rc);

    st.fifo_preds.clear();
    st.fifo_preds
        .extend_from_slice(&preds80[s * n_spk..(s + f) * n_spk]);
    let chunk_preds = &preds80[(s + f + lc) * n_spk..(s + f + lc + c) * n_spk];

    st.fifo
        .extend_from_slice(&chunk_embs[lc * emb_dim..(lc + c) * emb_dim]);
    st.fifo_preds.extend_from_slice(chunk_preds);
    st.fifo_n = f + c;

    if f + c > p.fifo_len {
        let mut pop = p.spkcache_update_period;
        pop = pop.max((f + c).saturating_sub(p.fifo_len));
        pop = pop.min(f + c);

        let pop_embs: Vec<f32> = st.fifo[..pop * emb_dim].to_vec();
        let pop_preds: Vec<f32> = st.fifo_preds[..pop * n_spk].to_vec();

        st.fifo.drain(..pop * emb_dim);
        st.fifo_preds.drain(..pop * n_spk);
        st.fifo_n = (f + c) - pop;

        st.spkcache.extend_from_slice(&pop_embs);
        st.spkcache_n = s + pop;
        if st.compressed {
            st.spkcache_preds.extend_from_slice(&pop_preds);
        }

        if st.spkcache_n > p.spkcache_len {
            if !st.compressed {
                st.spkcache_preds.clear();
                st.spkcache_preds.extend_from_slice(&preds80[..s * n_spk]);
                st.spkcache_preds.extend_from_slice(&pop_preds);
                st.compressed = true;
            }
            compress_spkcache(st, p, n_spk, emb_dim, sil_emb);
        }
    }
}

fn format_diar_text(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|s| {
            format!(
                "[{:.2}-{:.2}] {}",
                s.start,
                s.end,
                s.speaker.as_deref().unwrap_or("SPEAKER_00")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Model & Session
// ---------------------------------------------------------------------------

pub struct Nemotron3Diar<B: Backend> {
    hp: Nemotron3DiarHParams,
    weights: Nemotron3DiarWeights<B>,
    mel: MelFrontend,
    device: B::Device,
    stream_pcm: Vec<f32>,
    /// Public diarize preset (0 = GGUF cfg), see [`StreamParams::resolve`].
    preset: u32,
}

impl<B: Backend> Nemotron3Diar<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = Nemotron3DiarHParams::from_gguf(gguf)?;
        let weights = Nemotron3DiarWeights::load(gguf, &hp, device)?;
        let filterbank = gguf.load_f32("frontend.mel_filterbank")?;
        let mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: 0.0,
            f_max: (hp.fe_sample_rate / 2) as f32,
            pad_mode: PadMode::Constant,
            window_type: WindowType::HannSymmetric,
            normalize: match hp.fe_normalize.as_str() {
                "per_feature" => NormalizeMode::PerFeature,
                _ => NormalizeMode::None,
            },
            filterbank,
            ..MelConfig::default()
        };
        let mel = MelFrontend::new(mel_cfg);
        Ok(Self {
            hp,
            weights,
            mel,
            device: device.clone(),
            stream_pcm: Vec::new(),
            preset: 0,
        })
    }

    fn run_streaming_mel(&self, mel_buf: &[f32], mel_n_frames: usize, abort: Option<&transcribe_core::session::AbortHook>) -> (Vec<f32>, usize, bool) {
        let p = StreamParams::resolve(&self.hp, self.preset);
        let d = self.hp.enc_d_model;
        let sub = self.hp.enc_subsampling_factor;
        let nm = self.hp.fe_num_mels;
        let ns = self.hp.max_speakers;
        let up = self.hp.upsample_factor;
        let hd = self.hp.head_d_model;

        // Transpose row-major [n_mels, n_frames] -> time-major [n_frames, n_mels].
        let mut mel_tm = vec![0.0f32; mel_n_frames * nm];
        for t in 0..mel_n_frames {
            for m in 0..nm {
                mel_tm[t * nm + m] = mel_buf[m * mel_n_frames + t];
            }
        }

        let mut st = StreamState::default();
        let mut stt = 0usize;

        let mut aborted = false;
        while stt < mel_n_frames {
            if abort.is_some_and(|h| h.fired()) {
                aborted = true;
                break;
            }
            let left = (p.chunk_left_context * sub).min(stt);
            let lc = (left + sub / 2) / sub;
            let win_lo = stt - left;
            let end = (stt + p.chunk_len * sub).min(mel_n_frames);
            let right = (p.chunk_right_context * sub).min(mel_n_frames - end);
            let win_hi = end + right;
            let rc = (right + sub - 1) / sub;
            let t_diar = (win_hi - win_lo + sub - 1) / sub;
            let m_len = win_hi - win_lo;

            // FeatureStacking: zero-pad to multiple of sub.
            let row = sub * nm;
            let mut step_mel = vec![0.0f32; t_diar * row];
            step_mel[..m_len * nm].copy_from_slice(&mel_tm[win_lo * nm..win_hi * nm]);

            let mel_in: Tensor<B, 2> =
                Tensor::from_data(TensorData::new(step_mel, [t_diar, row]), &self.device);
            let embs_t = mel_in.lin(&self.weights.pre_encode_proj_w); // [T_diar, d]
            let embs_b: Vec<f32> = embs_t.clone().to_data().to_vec().unwrap();

            let s0 = st.spkcache_n;
            let f0 = st.fifo_n;
            let t_cat = s0 + f0 + t_diar;
            let x = if s0 + f0 > 0 {
                let mut prev = Vec::with_capacity((s0 + f0) * d);
                prev.extend_from_slice(&st.spkcache[..s0 * d]);
                prev.extend_from_slice(&st.fifo[..f0 * d]);
                let prev_t: Tensor<B, 2> =
                    Tensor::from_data(TensorData::new(prev, [s0 + f0, d]), &self.device);
                Tensor::cat(vec![prev_t, embs_t], 0)
            } else {
                embs_t
            };

            let mut x = layer_norm(x, &self.weights.embed_norm_w, &self.weights.embed_norm_b, self.hp.enc_ln_eps);
            for blk in &self.weights.blocks {
                x = run_block(x, blk, &self.hp);
            }
            let x = layer_norm(x, &self.weights.final_norm_w, &self.weights.final_norm_b, self.hp.enc_ln_eps);
            let e = linear(x, &self.weights.enc_proj_w, &self.weights.enc_proj_b); // [T_cat, hd]

            // Subpixel Conv1d(hd, hd*up, k=3, pad=1): [1, hd, T_cat] -> [1, hd*up, T_cat]
            let e_c = e.transpose().unsqueeze::<3>();
            let c = conv1d(
                e_c,
                self.weights.upsample_w.clone(),
                Some(self.weights.upsample_b.clone()),
                ConvOptions::new([1], [1], [1], 1),
            );
            // [1, hd*up, T_cat] -> [T_cat, up, hd] -> [up*T_cat, hd]
            let u = c.squeeze::<2>(0).transpose().reshape([up * t_cat, hd]);
            let h = relu(linear(relu(u), &self.weights.fc1_w, &self.weights.fc1_b));
            let probs_t = sigmoid(linear(h, &self.weights.spk_head_w, &self.weights.spk_head_b));
            let hi: Vec<f32> = probs_t.to_data().to_vec().unwrap(); // [up*T_cat, ns]

            // Average-pool x8 -> 80ms preds for AOSC update
            let mut pooled = vec![0.0f32; t_cat * ns];
            for t in 0..t_cat {
                for s in 0..ns {
                    let mut acc = 0.0f32;
                    for j in 0..up {
                        acc += hi[(t * up + j) * ns + s];
                    }
                    pooled[t * ns + s] = acc / up as f32;
                }
            }

            let c_frames = t_diar.saturating_sub(lc + rc);
            streaming_update(&mut st, &p, ns, d, &embs_b, t_diar, &pooled, lc, rc, &self.weights.sil_emb_host);

            let off = (s0 + f0 + lc) * up * ns;
            st.total_preds
                .extend_from_slice(&hi[off..off + c_frames * up * ns]);
            st.total_n += c_frames * up;
            stt = end;
        }

        let used_n = st.total_n.min(mel_n_frames);
        st.total_preds.truncate(used_n * ns);
        (st.total_preds, used_n, aborted)
    }
}

impl<B: Backend> Session for Nemotron3Diar<B> {
    fn arch(&self) -> &'static str {
        "nemotron3_diar"
    }

    fn set_diarize_preset(&mut self, preset: u32) -> Result<(), SessionError> {
        if preset > 4 {
            return Err(SessionError::Other(format!("nemotron3_diar: diarize preset {preset} out of range")));
        }
        self.preset = preset;
        Ok(())
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Diarization | Feature::Streaming | Feature::Timestamps)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let mel_res = self.mel.compute(audio, None);
        let frame_ms = 1000.0 * self.hp.output_hop as f64 / self.hp.fe_sample_rate as f64;
        let ns = self.hp.max_speakers;
        let (probs, used_n, aborted) = self.run_streaming_mel(&mel_res.mel, mel_res.n_frames, params.abort.as_ref());
        let r = stamp_result(
            || {
                let segments = probs_to_segments(&probs, used_n, ns, frame_ms);
                let text = format_diar_text(&segments);
                Ok(Transcript {
                    text,
                    raw_text: None,
                    segments,
                    tokens: Vec::new(),
                    language: None,
                    tokens_per_second: 0.0,
                    decode_secs: 0.0,
                })
            },
            used_n,
        );
        transcribe_core::session::partial(r, aborted)
    }

    fn diarize(&mut self, audio: &[f32]) -> Result<Vec<Segment>, SessionError> {
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let mel_res = self.mel.compute(audio, None);
        let frame_ms = 1000.0 * self.hp.output_hop as f64 / self.hp.fe_sample_rate as f64;
        let ns = self.hp.max_speakers;
        let (probs, used_n, _) = self.run_streaming_mel(&mel_res.mel, mel_res.n_frames, None);
        Ok(probs_to_segments(&probs, used_n, ns, frame_ms))
    }
}

impl<B: Backend> StreamSession for Nemotron3Diar<B> {
    fn feed(&mut self, audio: &[f32]) -> Result<Option<String>, SessionError> {
        self.stream_pcm.extend_from_slice(audio);
        Ok(None)
    }

    fn flush(&mut self) -> Result<Transcript, SessionError> {
        let pcm = std::mem::take(&mut self.stream_pcm);
        self.run(&pcm, &RunParams::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_torch_logf_u10_accuracy() {
        for &x in &[0.25f32, 0.5, 0.75, 1.0, 2.7182817, 10.0] {
            let got = torch_logf_u10(x);
            let want = x.ln();
            assert!((got - want).abs() < 1e-6, "x={x}: got={got} want={want}");
        }
        assert!(torch_logf_u10(0.0).is_infinite() && torch_logf_u10(0.0).is_sign_negative());
        assert!(torch_logf_u10(-1.0).is_nan());
    }
}
