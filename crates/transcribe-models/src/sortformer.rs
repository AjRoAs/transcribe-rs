//! Sortformer speaker diarization family (port of `src/arch/sortformer/`).
//!
//! Architecture: 17-layer NEST/FastConformer encoder (DwStridingSubsampling
//! pre_encode + xscaling + RelPos MHSA + ConvModule w/ fused BN + Macaron FFN)
//! -> Linear encoder_proj (512->192) -> 18-layer post-LN Transformer encoder
//! -> ReLU -> fc1 -> ReLU -> single_spk_head -> sigmoid -> [T, max_speakers].
//!
//! Product path runs NeMo's synchronous AOSC speaker-cache + FIFO streaming
//! loop (`diar_streaming_sortformer_4spk-v2.1`).

use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::Mm;
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::sigmoid;
use crate::fast_ops::{silu, softmax};
use transcribe_core::backend::Backend;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile};
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, StreamSession, Transcript,
};

const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SortformerHParams {
    pub max_speakers: usize,
    pub frame_hop: usize,

    // Conformer encoder
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_d_ff: usize,
    pub enc_conv_kernel: usize,
    pub enc_subsampling_factor: usize,
    pub enc_subsampling_channels: usize,
    pub enc_feat_in: usize,
    pub enc_pos_emb_max_len: usize,
    pub enc_conv_norm_type: String,

    // Post-LN Transformer
    pub tf_n_layers: usize,
    pub tf_d_model: usize,
    pub tf_n_heads: usize,
    pub tf_d_ff: usize,
    pub tf_activation: String,
    pub tf_pre_ln: bool,

    // Frontend
    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_window: String,
    pub fe_normalize: String,
    pub fe_dither: f32,
    pub fe_pre_emphasis: f32,

    // Shipped streaming defaults
    pub stream_chunk_len: usize,
    pub stream_spkcache_len: usize,
    pub stream_fifo_len: usize,
    pub stream_spkcache_update_period: usize,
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

impl SortformerHParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let hp = Self {
            max_speakers: req_u32(gguf, "stt.sortformer.max_speakers")?,
            frame_hop: req_u32(gguf, "stt.sortformer.frame_hop")?,
            enc_n_layers: req_u32(gguf, "stt.sortformer.encoder.n_layers")?,
            enc_d_model: req_u32(gguf, "stt.sortformer.encoder.d_model")?,
            enc_n_heads: req_u32(gguf, "stt.sortformer.encoder.n_heads")?,
            enc_d_ff: req_u32(gguf, "stt.sortformer.encoder.d_ff")?,
            enc_conv_kernel: req_u32(gguf, "stt.sortformer.encoder.conv_kernel")?,
            enc_subsampling_factor: req_u32(gguf, "stt.sortformer.encoder.subsampling_factor")?,
            enc_subsampling_channels: req_u32(
                gguf,
                "stt.sortformer.encoder.subsampling_channels",
            )?,
            enc_feat_in: req_u32(gguf, "stt.sortformer.encoder.feat_in")?,
            enc_pos_emb_max_len: req_u32(gguf, "stt.sortformer.encoder.pos_emb_max_len")?,
            enc_conv_norm_type: req_str(gguf, "stt.sortformer.encoder.conv_norm_type")?,
            tf_n_layers: req_u32(gguf, "stt.sortformer.transformer.n_layers")?,
            tf_d_model: req_u32(gguf, "stt.sortformer.transformer.d_model")?,
            tf_n_heads: req_u32(gguf, "stt.sortformer.transformer.n_heads")?,
            tf_d_ff: req_u32(gguf, "stt.sortformer.transformer.d_ff")?,
            tf_activation: req_str(gguf, "stt.sortformer.transformer.activation")?,
            tf_pre_ln: gguf
                .get_bool("stt.sortformer.transformer.pre_ln")
                .unwrap_or(false),
            fe_num_mels: req_u32(gguf, "stt.frontend.num_mels")?,
            fe_sample_rate: req_u32(gguf, "stt.frontend.sample_rate")?,
            fe_n_fft: req_u32(gguf, "stt.frontend.n_fft")?,
            fe_win_length: req_u32(gguf, "stt.frontend.win_length")?,
            fe_hop_length: req_u32(gguf, "stt.frontend.hop_length")?,
            fe_window: req_str(gguf, "stt.frontend.window")?,
            fe_normalize: req_str(gguf, "stt.frontend.normalize")?,
            fe_dither: req_f32(gguf, "stt.frontend.dither")?,
            fe_pre_emphasis: req_f32(gguf, "stt.frontend.pre_emphasis")?,
            stream_chunk_len: req_u32(gguf, "stt.sortformer.stream.chunk_len")?,
            stream_spkcache_len: req_u32(gguf, "stt.sortformer.stream.spkcache_len")?,
            stream_fifo_len: req_u32(gguf, "stt.sortformer.stream.fifo_len")?,
            stream_spkcache_update_period: req_u32(
                gguf,
                "stt.sortformer.stream.spkcache_update_period",
            )?,
        };
        if hp.tf_n_heads == 0 || hp.tf_d_model % hp.tf_n_heads != 0 {
            return Err(SessionError::Other(format!(
                "sortformer: tf_d_model {} not divisible by tf_n_heads {}",
                hp.tf_d_model, hp.tf_n_heads
            )));
        }
        if hp.tf_pre_ln {
            return Err(SessionError::Other(
                "sortformer: pre_ln=true transformer not supported (post-LN only)".into(),
            ));
        }
        if hp.enc_n_heads == 0 || hp.enc_d_model % hp.enc_n_heads != 0 {
            return Err(SessionError::Other(format!(
                "sortformer: enc_d_model {} not divisible by enc_n_heads {}",
                hp.enc_d_model, hp.enc_n_heads
            )));
        }
        Ok(hp)
    }
}

// ---------------------------------------------------------------------------
// Tensor loading helpers
// ---------------------------------------------------------------------------

fn load_1d<B: Backend>(gguf: &GgufFile, name: &str, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    let n = data.len();
    Ok(Tensor::from_data(TensorData::new(data, [n]), device))
}

/// Load a 2D linear weight stored in GGUF as ne=[in, out] (row-major [out, in])
/// and return it transposed as [in, out] so `x.mm(w)` works directly.
fn load_linear_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

/// Load a 4D Conv2d weight stored in GGUF as ne=[KW, KH, IC, OC] (row-major [OC, IC, KH, KW]).
fn load_conv2d_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    device: &B::Device,
) -> Result<Tensor<B, 4>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != oc * ic * kh * kw {
        return Err(SessionError::Other(format!(
            "sortformer: conv2d {name} len {} != {oc}*{ic}*{kh}*{kw}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [oc, ic, kh, kw]), device))
}

/// Load a 3D Conv1d weight stored in GGUF as ne=[K, IC, OC] (row-major [OC, IC, K]).
fn load_conv1d_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    oc: usize,
    ic: usize,
    k: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != oc * ic * k {
        return Err(SessionError::Other(format!(
            "sortformer: conv1d {name} len {} != {oc}*{ic}*{k}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [oc, ic, k]), device))
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct PreEncodeWeights<B: Backend> {
    conv0_w: Tensor<B, 4>, // [C, 1, 3, 3]
    conv0_b: Tensor<B, 1>, // [C]
    conv2_w: Tensor<B, 4>, // [C, 1, 3, 3] depthwise
    conv2_b: Tensor<B, 1>,
    conv3_w: Tensor<B, 4>, // [C, C, 1, 1] pointwise
    conv3_b: Tensor<B, 1>,
    conv5_w: Tensor<B, 4>, // [C, 1, 3, 3] depthwise
    conv5_b: Tensor<B, 1>,
    conv6_w: Tensor<B, 4>, // [C, C, 1, 1] pointwise
    conv6_b: Tensor<B, 1>,
    out_w: FastLinear<B>,   // [C * (n_mels/8), enc_d_model]
    out_b: Tensor<B, 1>,   // [enc_d_model]
}

struct ConformerBlockWeights<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    norm_ff1_b: Tensor<B, 1>,
    ff1_lin1_w: FastLinear<B>, // [d, d_ff]
    ff1_lin1_b: Tensor<B, 1>,
    ff1_lin2_w: FastLinear<B>, // [d_ff, d]
    ff1_lin2_b: Tensor<B, 1>,

    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_w: FastLinear<B>,
    attn_q_b: Tensor<B, 1>,
    attn_k_w: FastLinear<B>,
    attn_k_b: Tensor<B, 1>,
    attn_v_w: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_out_w: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,
    attn_pos_w: FastLinear<B>,
    attn_pos_u: Tensor<B, 2>, // [n_heads, head_dim]
    attn_pos_v: Tensor<B, 2>, // [n_heads, head_dim]

    norm_conv_w: Tensor<B, 1>,
    norm_conv_b: Tensor<B, 1>,
    conv_pw1_w: FastLinear<B>, // [d, 2*d]
    conv_pw1_b: Tensor<B, 1>,
    conv_dw_w: Tensor<B, 3>,  // [d, 1, k]
    conv_dw_b: Tensor<B, 1>,
    conv_bn_scale: Tensor<B, 1>, // fused BN scale [d]
    conv_bn_bias: Tensor<B, 1>,  // fused BN bias [d]
    conv_pw2_w: FastLinear<B>, // [d, d]
    conv_pw2_b: Tensor<B, 1>,

    norm_ff2_w: Tensor<B, 1>,
    norm_ff2_b: Tensor<B, 1>,
    ff2_lin1_w: FastLinear<B>,
    ff2_lin1_b: Tensor<B, 1>,
    ff2_lin2_w: FastLinear<B>,
    ff2_lin2_b: Tensor<B, 1>,

    norm_out_w: Tensor<B, 1>,
    norm_out_b: Tensor<B, 1>,
}

struct TfBlockWeights<B: Backend> {
    norm1_w: Tensor<B, 1>,
    norm1_b: Tensor<B, 1>,
    attn_q_w: FastLinear<B>,
    attn_q_b: Tensor<B, 1>,
    attn_k_w: FastLinear<B>,
    attn_k_b: Tensor<B, 1>,
    attn_v_w: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_o_w: FastLinear<B>,
    attn_o_b: Tensor<B, 1>,
    norm2_w: Tensor<B, 1>,
    norm2_b: Tensor<B, 1>,
    ff_in_w: FastLinear<B>,
    ff_in_b: Tensor<B, 1>,
    ff_out_w: FastLinear<B>,
    ff_out_b: Tensor<B, 1>,
}

struct SortformerWeights<B: Backend> {
    pre_encode: PreEncodeWeights<B>,
    enc_blocks: Vec<ConformerBlockWeights<B>>,
    enc_proj_w: FastLinear<B>,
    enc_proj_b: Tensor<B, 1>,
    tf_blocks: Vec<TfBlockWeights<B>>,
    fc1_w: FastLinear<B>,
    fc1_b: Tensor<B, 1>,
    single_spk_head_w: FastLinear<B>,
    single_spk_head_b: Tensor<B, 1>,
}

impl<B: Backend> SortformerWeights<B> {
    fn load(gguf: &GgufFile, hp: &SortformerHParams, device: &B::Device) -> Result<Self, SessionError> {
        let c = hp.enc_subsampling_channels;
        let ed = hp.enc_d_model;
        let dff = hp.enc_d_ff;
        let nh = hp.enc_n_heads;
        let hd = ed / nh;
        let k = hp.enc_conv_kernel;
        let freq_out = hp.fe_num_mels / hp.enc_subsampling_factor;
        let pre_out_in = c * freq_out;

        let pre_encode = PreEncodeWeights {
            conv0_w: load_conv2d_w(gguf, "enc.pre_encode.conv.0.weight", c, 1, 3, 3, device)?,
            conv0_b: load_1d(gguf, "enc.pre_encode.conv.0.bias", device)?,
            conv2_w: load_conv2d_w(gguf, "enc.pre_encode.conv.2.weight", c, 1, 3, 3, device)?,
            conv2_b: load_1d(gguf, "enc.pre_encode.conv.2.bias", device)?,
            conv3_w: load_conv2d_w(gguf, "enc.pre_encode.conv.3.weight", c, c, 1, 1, device)?,
            conv3_b: load_1d(gguf, "enc.pre_encode.conv.3.bias", device)?,
            conv5_w: load_conv2d_w(gguf, "enc.pre_encode.conv.5.weight", c, 1, 3, 3, device)?,
            conv5_b: load_1d(gguf, "enc.pre_encode.conv.5.bias", device)?,
            conv6_w: load_conv2d_w(gguf, "enc.pre_encode.conv.6.weight", c, c, 1, 1, device)?,
            conv6_b: load_1d(gguf, "enc.pre_encode.conv.6.bias", device)?,
            out_w: load_linear_w(gguf, "enc.pre_encode.out.weight", pre_out_in, ed, device)?,
            out_b: load_1d(gguf, "enc.pre_encode.out.bias", device)?,
        };

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            let bn_w = gguf.load_f32(&format!("{p}.conv.bn.weight"))?;
            let bn_b = gguf.load_f32(&format!("{p}.conv.bn.bias"))?;
            let bn_rm = gguf.load_f32(&format!("{p}.conv.bn.running_mean"))?;
            let bn_rv = gguf.load_f32(&format!("{p}.conv.bn.running_var"))?;
            let mut fused_s = Vec::with_capacity(ed);
            let mut fused_b = Vec::with_capacity(ed);
            for j in 0..ed {
                let s = bn_w[j] / (bn_rv[j] + BN_EPS).sqrt();
                fused_s.push(s);
                fused_b.push(bn_b[j] - bn_rm[j] * s);
            }
            let pos_u = gguf.load_f32(&format!("{p}.attn.pos_bias_u"))?;
            let pos_v = gguf.load_f32(&format!("{p}.attn.pos_bias_v"))?;
            enc_blocks.push(ConformerBlockWeights {
                norm_ff1_w: load_1d(gguf, &format!("{p}.norm_ff1.weight"), device)?,
                norm_ff1_b: load_1d(gguf, &format!("{p}.norm_ff1.bias"), device)?,
                ff1_lin1_w: load_linear_w(gguf, &format!("{p}.ff1.linear1.weight"), ed, dff, device)?,
                ff1_lin1_b: load_1d(gguf, &format!("{p}.ff1.linear1.bias"), device)?,
                ff1_lin2_w: load_linear_w(gguf, &format!("{p}.ff1.linear2.weight"), dff, ed, device)?,
                ff1_lin2_b: load_1d(gguf, &format!("{p}.ff1.linear2.bias"), device)?,
                norm_attn_w: load_1d(gguf, &format!("{p}.norm_attn.weight"), device)?,
                norm_attn_b: load_1d(gguf, &format!("{p}.norm_attn.bias"), device)?,
                attn_q_w: load_linear_w(gguf, &format!("{p}.attn.linear_q.weight"), ed, ed, device)?,
                attn_q_b: load_1d(gguf, &format!("{p}.attn.linear_q.bias"), device)?,
                attn_k_w: load_linear_w(gguf, &format!("{p}.attn.linear_k.weight"), ed, ed, device)?,
                attn_k_b: load_1d(gguf, &format!("{p}.attn.linear_k.bias"), device)?,
                attn_v_w: load_linear_w(gguf, &format!("{p}.attn.linear_v.weight"), ed, ed, device)?,
                attn_v_b: load_1d(gguf, &format!("{p}.attn.linear_v.bias"), device)?,
                attn_out_w: load_linear_w(gguf, &format!("{p}.attn.linear_out.weight"), ed, ed, device)?,
                attn_out_b: load_1d(gguf, &format!("{p}.attn.linear_out.bias"), device)?,
                attn_pos_w: load_linear_w(gguf, &format!("{p}.attn.linear_pos.weight"), ed, ed, device)?,
                attn_pos_u: Tensor::from_data(TensorData::new(pos_u, [nh, hd]), device),
                attn_pos_v: Tensor::from_data(TensorData::new(pos_v, [nh, hd]), device),
                norm_conv_w: load_1d(gguf, &format!("{p}.norm_conv.weight"), device)?,
                norm_conv_b: load_1d(gguf, &format!("{p}.norm_conv.bias"), device)?,
                conv_pw1_w: load_linear_w(gguf, &format!("{p}.conv.pointwise1.weight"), ed, 2 * ed, device)?,
                conv_pw1_b: load_1d(gguf, &format!("{p}.conv.pointwise1.bias"), device)?,
                conv_dw_w: load_conv1d_w(gguf, &format!("{p}.conv.depthwise.weight"), ed, 1, k, device)?,
                conv_dw_b: load_1d(gguf, &format!("{p}.conv.depthwise.bias"), device)?,
                conv_bn_scale: Tensor::from_data(TensorData::new(fused_s, [ed]), device),
                conv_bn_bias: Tensor::from_data(TensorData::new(fused_b, [ed]), device),
                conv_pw2_w: load_linear_w(gguf, &format!("{p}.conv.pointwise2.weight"), ed, ed, device)?,
                conv_pw2_b: load_1d(gguf, &format!("{p}.conv.pointwise2.bias"), device)?,
                norm_ff2_w: load_1d(gguf, &format!("{p}.norm_ff2.weight"), device)?,
                norm_ff2_b: load_1d(gguf, &format!("{p}.norm_ff2.bias"), device)?,
                ff2_lin1_w: load_linear_w(gguf, &format!("{p}.ff2.linear1.weight"), ed, dff, device)?,
                ff2_lin1_b: load_1d(gguf, &format!("{p}.ff2.linear1.bias"), device)?,
                ff2_lin2_w: load_linear_w(gguf, &format!("{p}.ff2.linear2.weight"), dff, ed, device)?,
                ff2_lin2_b: load_1d(gguf, &format!("{p}.ff2.linear2.bias"), device)?,
                norm_out_w: load_1d(gguf, &format!("{p}.norm_out.weight"), device)?,
                norm_out_b: load_1d(gguf, &format!("{p}.norm_out.bias"), device)?,
            });
        }

        let td = hp.tf_d_model;
        let tdff = hp.tf_d_ff;
        let spk = hp.max_speakers;
        let enc_proj_w = load_linear_w(gguf, "diar.encoder_proj.weight", ed, td, device)?;
        let enc_proj_b = load_1d(gguf, "diar.encoder_proj.bias", device)?;

        let mut tf_blocks = Vec::with_capacity(hp.tf_n_layers);
        for i in 0..hp.tf_n_layers {
            let p = format!("tf.blocks.{i}");
            tf_blocks.push(TfBlockWeights {
                norm1_w: load_1d(gguf, &format!("{p}.norm_1.weight"), device)?,
                norm1_b: load_1d(gguf, &format!("{p}.norm_1.bias"), device)?,
                attn_q_w: load_linear_w(gguf, &format!("{p}.attn.q.weight"), td, td, device)?,
                attn_q_b: load_1d(gguf, &format!("{p}.attn.q.bias"), device)?,
                attn_k_w: load_linear_w(gguf, &format!("{p}.attn.k.weight"), td, td, device)?,
                attn_k_b: load_1d(gguf, &format!("{p}.attn.k.bias"), device)?,
                attn_v_w: load_linear_w(gguf, &format!("{p}.attn.v.weight"), td, td, device)?,
                attn_v_b: load_1d(gguf, &format!("{p}.attn.v.bias"), device)?,
                attn_o_w: load_linear_w(gguf, &format!("{p}.attn.out.weight"), td, td, device)?,
                attn_o_b: load_1d(gguf, &format!("{p}.attn.out.bias"), device)?,
                norm2_w: load_1d(gguf, &format!("{p}.norm_2.weight"), device)?,
                norm2_b: load_1d(gguf, &format!("{p}.norm_2.bias"), device)?,
                ff_in_w: load_linear_w(gguf, &format!("{p}.ff.in.weight"), td, tdff, device)?,
                ff_in_b: load_1d(gguf, &format!("{p}.ff.in.bias"), device)?,
                ff_out_w: load_linear_w(gguf, &format!("{p}.ff.out.weight"), tdff, td, device)?,
                ff_out_b: load_1d(gguf, &format!("{p}.ff.out.bias"), device)?,
            });
        }

        let fc1_w = load_linear_w(gguf, "diar.fc1.weight", td, td, device)?;
        let fc1_b = load_1d(gguf, "diar.fc1.bias", device)?;
        let single_spk_head_w = load_linear_w(gguf, "diar.single_spk_head.weight", td, spk, device)?;
        let single_spk_head_b = load_1d(gguf, "diar.single_spk_head.bias", device)?;

        Ok(Self {
            pre_encode,
            enc_blocks,
            enc_proj_w,
            enc_proj_b,
            tf_blocks,
            fc1_w,
            fc1_b,
            single_spk_head_w,
            single_spk_head_b,
        })
    }
}

// ---------------------------------------------------------------------------
// Tensor math primitives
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
    w.forward_bias(x, Some(b))
}

/// Sinusoidal relative-position table `[pos_len, d_model]` (matches `fill_rel_pos_emb`).
pub fn fill_rel_pos_emb(pos_len: usize, d_model: usize) -> Vec<f32> {
    let zero_index = (pos_len as isize - 1) / 2;
    let ln_10000 = 10000.0f32.ln();
    let half = d_model / 2;
    let mut div_term = Vec::with_capacity(half);
    for kk in 0..half {
        div_term.push(((2 * kk) as f32 * (-ln_10000 / d_model as f32)).exp());
    }
    let mut buf = vec![0.0f32; pos_len * d_model];
    for i in 0..pos_len {
        let pos = (zero_index - i as isize) as f32;
        let row = &mut buf[i * d_model..(i + 1) * d_model];
        for kk in 0..half {
            let div = div_term[kk];
            row[2 * kk] = (pos * div).sin();
            row[2 * kk + 1] = (pos * div).cos();
        }
    }
    buf
}

/// Shaw / Transformer-XL relative-position skew on `[H, T_q, pos_len]`.
fn rel_shift<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    let [h, t_q, pos_len] = x.dims();
    let device = x.device();
    let zeros = Tensor::<B, 3>::zeros([h, t_q, 1], &device);
    let y = Tensor::cat(vec![zeros, x], 2);
    let y = y.reshape([h, pos_len + 1, t_q]);
    let y = y.slice([0..h, 1..(pos_len + 1), 0..t_q]);
    y.reshape([h, t_q, pos_len])
}

/// DwStridingSubsampling pre_encode: mel `[n_mels, M]` -> `[T_diar, enc_d_model]`.
fn run_pre_encode<B: Backend>(
    pe: &PreEncodeWeights<B>,
    mel_n_mels: usize,
    m_frames: usize,
    mel_buf: &[f32],
    c: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let mel_t: Tensor<B, 2> =
        Tensor::from_data(TensorData::new(mel_buf.to_vec(), [mel_n_mels, m_frames]), device).transpose();
    let x: Tensor<B, 4> = mel_t.reshape([1, 1, m_frames, mel_n_mels]);

    let opt_s2 = ConvOptions::new([2, 2], [1, 1], [1, 1], 1);
    let opt_dw = ConvOptions::new([2, 2], [1, 1], [1, 1], c);
    let opt_pw = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);

    let x = relu(conv2d(x, pe.conv0_w.clone(), Some(pe.conv0_b.clone()), opt_s2));
    let x = conv2d(x, pe.conv2_w.clone(), Some(pe.conv2_b.clone()), opt_dw.clone());
    let x = relu(conv2d(x, pe.conv3_w.clone(), Some(pe.conv3_b.clone()), opt_pw.clone()));
    let x = conv2d(x, pe.conv5_w.clone(), Some(pe.conv5_b.clone()), opt_dw);
    let x = relu(conv2d(x, pe.conv6_w.clone(), Some(pe.conv6_b.clone()), opt_pw));

    let [_, ch, t_out, f_out] = x.dims();
    let x = x.swap_dims(1, 2).reshape([t_out, ch * f_out]);
    linear(x, &pe.out_w, &pe.out_b)
}

fn run_conformer_block<B: Backend>(
    x: Tensor<B, 2>,
    pos_emb: &Tensor<B, 2>,
    b: &ConformerBlockWeights<B>,
    n_heads: usize,
    conv_kernel: usize,
) -> Tensor<B, 2> {
    let [t, d] = x.dims();
    let hd = d / n_heads;

    // 1. Macaron FF1
    let h = layer_norm(x.clone(), &b.norm_ff1_w, &b.norm_ff1_b, LN_EPS);
    let h = linear(silu(linear(h, &b.ff1_lin1_w, &b.ff1_lin1_b)), &b.ff1_lin2_w, &b.ff1_lin2_b);
    let x = crate::fast_ops::add_scaled(x, h, 0.5);

    // 2. RelPos MHSA
    let h = layer_norm(x.clone(), &b.norm_attn_w, &b.norm_attn_b, LN_EPS);
    let q = linear(h.clone(), &b.attn_q_w, &b.attn_q_b).reshape([t, n_heads, hd]);
    let k = linear(h.clone(), &b.attn_k_w, &b.attn_k_b)
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1);
    let v = linear(h, &b.attn_v_w, &b.attn_v_b)
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1);
    let pos_len = pos_emb.dims()[0];
    let p = pos_emb
        .clone()
        .lin(&b.attn_pos_w)
        .reshape([pos_len, n_heads, hd])
        .swap_dims(0, 1);

    let q_u = (q.clone() + b.attn_pos_u.clone().unsqueeze::<3>()).swap_dims(0, 1);
    let q_v = (q + b.attn_pos_v.clone().unsqueeze::<3>()).swap_dims(0, 1);

    let matrix_ac = q_u.mm(k.swap_dims(1, 2));
    let matrix_bd = q_v.mm(p.swap_dims(1, 2));

    let scale = 1.0 / (hd as f32).sqrt();
    let scores = if crate::fast_linear::is_gpu_backend::<B>() {
        crate::fast_ops::rel_scores_gpu(&matrix_ac, &matrix_bd, t as i32 - 1, scale)
    } else {
        (matrix_ac + rel_shift(matrix_bd).slice([0..n_heads, 0..t, 0..t])) * scale
    };
    let attn = softmax(scores, 2);
    let ctx = attn.mm(v).swap_dims(0, 1).reshape([t, d]);
    let x = x + linear(ctx, &b.attn_out_w, &b.attn_out_b);

    // 3. Convolution module
    let h = layer_norm(x.clone(), &b.norm_conv_w, &b.norm_conv_b, LN_EPS);
    let pw1 = linear(h, &b.conv_pw1_w, &b.conv_pw1_b);
    let glu = crate::fast_ops::glu(pw1);
    let dw_in = glu.transpose().unsqueeze::<3>();
    let pad = (conv_kernel - 1) / 2;
    let dw_opt = ConvOptions::new([1], [pad], [1], d);
    let dw = conv1d(dw_in, b.conv_dw_w.clone(), Some(b.conv_dw_b.clone()), dw_opt);
    let dw = dw.squeeze::<2>(0).transpose();
    let dw = crate::fast_ops::affine_silu(dw, &b.conv_bn_scale, &b.conv_bn_bias);
    let x = x + linear(dw, &b.conv_pw2_w, &b.conv_pw2_b);

    // 4. Macaron FF2
    let h = layer_norm(x.clone(), &b.norm_ff2_w, &b.norm_ff2_b, LN_EPS);
    let h = linear(silu(linear(h, &b.ff2_lin1_w, &b.ff2_lin1_b)), &b.ff2_lin2_w, &b.ff2_lin2_b);
    let x = crate::fast_ops::add_scaled(x, h, 0.5);

    // 5. Final per-block LN
    layer_norm(x, &b.norm_out_w, &b.norm_out_b, LN_EPS)
}

fn run_tf_block<B: Backend>(x: Tensor<B, 2>, b: &TfBlockWeights<B>, n_heads: usize) -> Tensor<B, 2> {
    let [t, d] = x.dims();
    let hd = d / n_heads;
    let inv_scale = 1.0 / (hd as f32).sqrt().sqrt();

    let q = linear(x.clone(), &b.attn_q_w, &b.attn_q_b)
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1)
        * inv_scale;
    let k = linear(x.clone(), &b.attn_k_w, &b.attn_k_b)
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1)
        * inv_scale;
    let v = linear(x.clone(), &b.attn_v_w, &b.attn_v_b)
        .reshape([t, n_heads, hd])
        .swap_dims(0, 1);

    let attn = softmax(q.mm(k.swap_dims(1, 2)), 2);
    let ctx = attn.mm(v).swap_dims(0, 1).reshape([t, d]);
    let attn_out = linear(ctx, &b.attn_o_w, &b.attn_o_b);
    let x = layer_norm(x + attn_out, &b.norm1_w, &b.norm1_b, LN_EPS);

    let f = linear(relu(linear(x.clone(), &b.ff_in_w, &b.ff_in_b)), &b.ff_out_w, &b.ff_out_b);
    layer_norm(x + f, &b.norm2_w, &b.norm2_b, LN_EPS)
}

// ---------------------------------------------------------------------------
// Host-side AOSC streaming state machine (port of stream.cpp)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SortformerStreamParams {
    pub chunk_len: usize,
    pub chunk_left_context: usize,
    pub chunk_right_context: usize,
    pub fifo_len: usize,
    pub spkcache_len: usize,
    pub spkcache_update_period: usize,
    pub spkcache_sil_frames_per_spk: usize,
    pub sil_threshold: f32,
    pub pred_score_threshold: f32,
    pub scores_boost_latest: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_pos_scores_rate: f32,
    pub max_index: i64,
    /// External (ASR) chunk cadence, NeMo `CacheAwareStreamingAudioBuffer`
    /// windows: the first chunk is `feat_first_chunk` mel frames; later
    /// ones prepend `feat_cache` frames of real left context to
    /// `chunk_len * sub` new frames and drop `drop_pre_encode` pre-encode
    /// outputs. 0 = the standalone uniform windows (needs lc = rc = 0 otherwise).
    pub feat_first_chunk: usize,
    pub feat_cache: usize,
    pub drop_pre_encode: usize,
}

impl Default for SortformerStreamParams {
    fn default() -> Self {
        Self {
            chunk_len: 188,
            chunk_left_context: 1,
            chunk_right_context: 1,
            fifo_len: 0,
            spkcache_len: 188,
            spkcache_update_period: 188,
            spkcache_sil_frames_per_spk: 3,
            sil_threshold: 0.2,
            pred_score_threshold: 0.25,
            scores_boost_latest: 0.05,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_pos_scores_rate: 0.5,
            max_index: 99999,
            feat_first_chunk: 0,
            feat_cache: 0,
            drop_pre_encode: 0,
        }
    }
}

impl SortformerStreamParams {
    pub fn from_hparams(hp: &SortformerHParams) -> Self {
        let mut p = Self::default();
        if hp.stream_chunk_len > 0 {
            p.chunk_len = hp.stream_chunk_len;
        }
        if hp.stream_spkcache_len > 0 {
            p.spkcache_len = hp.stream_spkcache_len;
        }
        p.fifo_len = hp.stream_fifo_len;
        if hp.stream_spkcache_update_period > 0 {
            p.spkcache_update_period = hp.stream_spkcache_update_period;
        }
        p
    }

    /// [`Self::from_hparams`] with a public diarize preset applied
    /// (transcribe.cpp `resolve_stream_params`): 0 DEFAULT (GGUF cfg),
    /// 1 VERY_HIGH_LATENCY, 2 HIGH_LATENCY, 3 LOW_LATENCY.
    pub fn resolve(hp: &SortformerHParams, preset: u32) -> Self {
        let mut p = Self::from_hparams(hp);
        // (chunk_len, chunk_right_context, fifo_len, spkcache_update_period, spkcache_len)
        let row = match preset {
            1 => Some((340, 40, 40, 300, 188)),
            2 => Some((124, 1, 124, 124, 188)),
            3 => Some((6, 7, 188, 144, 188)),
            _ => None,
        };
        if let Some((c, rc, f, up, sc)) = row {
            p.chunk_len = c;
            p.chunk_right_context = rc;
            p.fifo_len = f;
            p.spkcache_update_period = up;
            p.spkcache_len = sc;
        }
        p
    }
}

#[derive(Debug, Clone)]
pub struct SortformerStreamState {
    pub spkcache: Vec<f32>,
    pub spkcache_preds: Vec<f32>,
    pub spkcache_n: usize,
    pub spkcache_preds_init: bool,
    pub fifo: Vec<f32>,
    pub fifo_preds: Vec<f32>,
    pub fifo_n: usize,
    pub mean_sil_emb: Vec<f32>,
    pub n_sil_frames: i64,
    pub total_preds: Vec<f32>,
    pub total_n: usize,
}

impl SortformerStreamState {
    pub fn new(emb_dim: usize) -> Self {
        Self {
            spkcache: Vec::new(),
            spkcache_preds: Vec::new(),
            spkcache_n: 0,
            spkcache_preds_init: false,
            fifo: Vec::new(),
            fifo_preds: Vec::new(),
            fifo_n: 0,
            mean_sil_emb: vec![0.0; emb_dim],
            n_sil_frames: 0,
            total_preds: Vec::new(),
            total_n: 0,
        }
    }
}

fn get_silence_profile(
    st: &mut SortformerStreamState,
    sil_threshold: f32,
    pop_embs: &[f32],
    pop_preds: &[f32],
    n: usize,
    n_spk: usize,
    emb_dim: usize,
) {
    if n == 0 {
        return;
    }
    let mut is_sil = vec![false; n];
    let mut sil_count = 0i64;
    for i in 0..n {
        let s: f32 = pop_preds[i * n_spk..(i + 1) * n_spk].iter().sum();
        if s < sil_threshold {
            is_sil[i] = true;
            sil_count += 1;
        }
    }
    if sil_count == 0 {
        return;
    }
    let old_n = st.n_sil_frames;
    let new_n = old_n + sil_count;
    let denom = new_n.max(1) as f32;
    for d in 0..emb_dim {
        let mut sil_sum = 0.0f32;
        for i in 0..n {
            if is_sil[i] {
                sil_sum += pop_embs[i * emb_dim + d];
            }
        }
        let old_sum = st.mean_sil_emb[d] * old_n as f32;
        st.mean_sil_emb[d] = (old_sum + sil_sum) / denom;
    }
    st.n_sil_frames = new_n;
}

pub fn get_log_pred_scores(preds: &[f32], n: usize, n_spk: usize, thr: f32) -> Vec<f32> {
    let mut scores = vec![0.0f32; n * n_spk];
    let log_half = 0.5f32.ln();
    for i in 0..n {
        let mut l1sum = 0.0f32;
        for s in 0..n_spk {
            let p = preds[i * n_spk + s];
            l1sum += (1.0 - p).max(thr).ln();
        }
        for s in 0..n_spk {
            let p = preds[i * n_spk + s];
            let lp = p.max(thr).ln();
            let l1 = (1.0 - p).max(thr).ln();
            scores[i * n_spk + s] = lp - l1 + l1sum - log_half;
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

pub fn compress_spkcache(
    st: &mut SortformerStreamState,
    p: &SortformerStreamParams,
    n_spk: usize,
    emb_dim: usize,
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
            new_emb[j * emb_dim..(j + 1) * emb_dim].copy_from_slice(&st.mean_sil_emb);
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

pub fn streaming_update_sync(
    st: &mut SortformerStreamState,
    p: &SortformerStreamParams,
    n_spk: usize,
    emb_dim: usize,
    chunk_embs: &[f32],
    t_diar: usize,
    preds: &[f32],
    lc: usize,
    rc: usize,
) {
    let s = st.spkcache_n;
    let f = st.fifo_n;
    let c = t_diar.saturating_sub(lc + rc);

    st.fifo_preds.clear();
    st.fifo_preds
        .extend_from_slice(&preds[s * n_spk..(s + f) * n_spk]);
    let chunk_preds = &preds[(s + f + lc) * n_spk..(s + f + lc + c) * n_spk];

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

        get_silence_profile(st, p.sil_threshold, &pop_embs, &pop_preds, pop, n_spk, emb_dim);

        st.fifo.drain(..pop * emb_dim);
        st.fifo_preds.drain(..pop * n_spk);
        st.fifo_n = (f + c) - pop;

        st.spkcache.extend_from_slice(&pop_embs);
        st.spkcache_n = s + pop;
        if st.spkcache_preds_init {
            st.spkcache_preds.extend_from_slice(&pop_preds);
        }

        if st.spkcache_n > p.spkcache_len {
            if !st.spkcache_preds_init {
                st.spkcache_preds.clear();
                st.spkcache_preds.extend_from_slice(&preds[..s * n_spk]);
                st.spkcache_preds.extend_from_slice(&pop_preds);
                st.spkcache_preds_init = true;
            }
            compress_spkcache(st, p, n_spk, emb_dim);
        }
    }

    st.total_preds.extend_from_slice(chunk_preds);
    st.total_n += c;
}

// ---------------------------------------------------------------------------
// Shared probs -> speaker segments (port of transcribe-diarize.cpp)
// ---------------------------------------------------------------------------

/// Convert row-major `[n_frames, n_speakers]` probabilities into speaker-major
/// contiguous segments where `p > 0.5`.
pub fn probs_to_segments(
    probs: &[f32],
    n_frames: usize,
    n_speakers: usize,
    frame_ms: f64,
) -> Vec<Segment> {
    let mut out = Vec::new();
    let end_ms = (n_frames as f64 * frame_ms).round();
    for s in 0..n_speakers {
        let mut open_start: Option<usize> = None;
        for t in 0..n_frames {
            let active = probs[t * n_speakers + s] > 0.5;
            match (active, open_start) {
                (true, None) => open_start = Some(t),
                (false, Some(st)) => {
                    let t0 = (st as f64 * frame_ms).round() / 1000.0;
                    let t1 = (t as f64 * frame_ms).round() / 1000.0;
                    out.push(Segment {
                        start: t0,
                        end: t1,
                        text: String::new(),
                        words: Vec::new(),
                        speaker: Some(format!("SPEAKER_{:02}", s + 1)),
                    });
                    open_start = None;
                }
                _ => {}
            }
        }
        if let Some(st) = open_start {
            let t0 = (st as f64 * frame_ms).round() / 1000.0;
            let t1 = end_ms / 1000.0;
            out.push(Segment {
                start: t0,
                end: t1,
                text: String::new(),
                words: Vec::new(),
                speaker: Some(format!("SPEAKER_{:02}", s + 1)),
            });
        }
    }
    out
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

pub struct Sortformer<B: Backend> {
    hp: SortformerHParams,
    weights: SortformerWeights<B>,
    mel: MelFrontend,
    device: B::Device,
    stream_pcm: Vec<f32>,
    /// Public diarize preset (0 = GGUF cfg), see [`SortformerStreamParams::resolve`].
    preset: u32,
}

impl<B: Backend> Sortformer<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = SortformerHParams::from_gguf(gguf)?;
        let weights = SortformerWeights::load(gguf, &hp, device)?;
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
            nemo_seq_len_ceil: true,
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
        let p = SortformerStreamParams::resolve(&self.hp, self.preset);
        self.stream_probs(&p, mel_buf, mel_n_frames, abort)
    }

    pub(crate) fn hparams(&self) -> &SortformerHParams {
        &self.hp
    }

    /// Per-frame speaker activity `[n, max_speakers]` (row-major) of `audio`
    /// under the streaming params `p`, with `n` and whether `abort` fired.
    pub(crate) fn activity(&self, audio: &[f32], p: &SortformerStreamParams, abort: Option<&transcribe_core::session::AbortHook>) -> (Vec<f32>, usize, bool) {
        let mel_res = self.mel.compute(audio, None);
        self.stream_probs(p, &mel_res.mel, mel_res.n_frames, abort)
    }

    fn stream_probs(&self, p: &SortformerStreamParams, mel_buf: &[f32], mel_n_frames: usize, abort: Option<&transcribe_core::session::AbortHook>) -> (Vec<f32>, usize, bool) {
        let p = p.clone();
        let ed = self.hp.enc_d_model;
        let n_spk = self.hp.max_speakers;
        let sub = self.hp.enc_subsampling_factor;
        let n_mels = self.hp.fe_num_mels;

        let mut st = SortformerStreamState::new(ed);
        let mut stt = 0usize;

        let mut aborted = false;
        let mut chunk_idx = 0usize;
        while stt < mel_n_frames {
            if abort.is_some_and(|h| h.fired()) {
                aborted = true;
                break;
            }
            // (window, chunk end, diar-frame context, pre-encode rows to drop)
            let (win_lo, win_hi, end, lc, rc, drop) = if p.feat_first_chunk > 0 {
                if chunk_idx == 0 {
                    let end = p.feat_first_chunk.min(mel_n_frames);
                    (0, end, end, 0, 0, 0)
                } else {
                    let end = (stt + p.chunk_len * sub).min(mel_n_frames);
                    (stt.saturating_sub(p.feat_cache), end, end, 0, 0, p.drop_pre_encode)
                }
            } else {
                let left_offset = (p.chunk_left_context * sub).min(stt);
                let end = (stt + p.chunk_len * sub).min(mel_n_frames);
                let right_offset = (p.chunk_right_context * sub).min(mel_n_frames - end);
                (stt - left_offset, end + right_offset, end, (left_offset + sub / 2) / sub, (right_offset + sub - 1) / sub, 0)
            };
            chunk_idx += 1;
            let m = win_hi - win_lo;

            let mut chunk_mel = vec![0.0f32; n_mels * m];
            for ch in 0..n_mels {
                let src = &mel_buf[ch * mel_n_frames + win_lo..ch * mel_n_frames + win_hi];
                chunk_mel[ch * m..(ch + 1) * m].copy_from_slice(src);
            }

            // Graph A: pre_encode
            let embs_t = run_pre_encode(
                &self.weights.pre_encode,
                n_mels,
                m,
                &chunk_mel,
                self.hp.enc_subsampling_channels,
                &self.device,
            );
            let mut t_diar = embs_t.dims()[0];
            let mut chunk_embs: Vec<f32> = embs_t.to_data().to_vec().unwrap();
            // External cadence: discard the duplicated pre-encode outputs
            // (NeMo drop_extra_pre_encoded, before the encoder).
            if drop > 0 {
                if t_diar <= drop {
                    stt = end;
                    continue;
                }
                chunk_embs.drain(..drop * ed);
                t_diar -= drop;
            }

            // Concat [spkcache | fifo | chunk_embs]
            let s = st.spkcache_n;
            let f = st.fifo_n;
            let t_concat = s + f + t_diar;
            let mut concat_host = Vec::with_capacity(t_concat * ed);
            concat_host.extend_from_slice(&st.spkcache[..s * ed]);
            concat_host.extend_from_slice(&st.fifo[..f * ed]);
            concat_host.extend_from_slice(&chunk_embs);

            // Graph B: xscale -> 17 conformer blocks -> enc_proj -> 18 tf blocks -> head
            let concat_in: Tensor<B, 2> =
                Tensor::from_data(TensorData::new(concat_host, [t_concat, ed]), &self.device);
            let mut x = concat_in * (ed as f32).sqrt();
            let pos_len = 2 * t_concat - 1;
            let pos_data = fill_rel_pos_emb(pos_len, ed);
            let pos_emb: Tensor<B, 2> =
                Tensor::from_data(TensorData::new(pos_data, [pos_len, ed]), &self.device);

            for blk in &self.weights.enc_blocks {
                x = run_conformer_block(x, &pos_emb, blk, self.hp.enc_n_heads, self.hp.enc_conv_kernel);
            }

            let mut t = linear(x, &self.weights.enc_proj_w, &self.weights.enc_proj_b);
            for blk in &self.weights.tf_blocks {
                t = run_tf_block(t, blk, self.hp.tf_n_heads);
            }

            let h = relu(t);
            let h = relu(linear(h, &self.weights.fc1_w, &self.weights.fc1_b));
            let logits = linear(h, &self.weights.single_spk_head_w, &self.weights.single_spk_head_b);
            let preds_t = sigmoid(logits);
            let preds: Vec<f32> = preds_t.to_data().to_vec().unwrap();

            streaming_update_sync(&mut st, &p, n_spk, ed, &chunk_embs, t_diar, &preds, lc, rc);
            stt = end;
        }

        let n_frames = (mel_n_frames + sub - 1) / sub;
        let used_n = st.total_n.min(n_frames);
        st.total_preds.truncate(used_n * n_spk);
        (st.total_preds, used_n, aborted)
    }
}

impl<B: Backend> Session for Sortformer<B> {
    fn arch(&self) -> &'static str {
        "sortformer"
    }

    fn set_diarize_preset(&mut self, preset: u32) -> Result<(), SessionError> {
        if preset > 3 {
            return Err(SessionError::Other(format!("sortformer: diarize preset {preset} out of range")));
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
        let frame_ms = 1000.0 * self.hp.frame_hop as f64 / self.hp.fe_sample_rate as f64;
        let n_spk = self.hp.max_speakers;
        let (probs, used_n, aborted) = self.run_streaming_mel(&mel_res.mel, mel_res.n_frames, params.abort.as_ref());
        let r = stamp_result(
            || {
                let segments = probs_to_segments(&probs, used_n, n_spk, frame_ms);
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
        let frame_ms = 1000.0 * self.hp.frame_hop as f64 / self.hp.fe_sample_rate as f64;
        let n_spk = self.hp.max_speakers;
        let (probs, used_n, _) = self.run_streaming_mel(&mel_res.mel, mel_res.n_frames, None);
        Ok(probs_to_segments(&probs, used_n, n_spk, frame_ms))
    }
}

impl<B: Backend> StreamSession for Sortformer<B> {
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
    fn test_probs_to_segments_basic() {
        let probs = vec![0.1, 0.0, 0.8, 0.0, 0.9, 0.7, 0.2, 0.8, 0.0, 0.9];
        let segs = probs_to_segments(&probs, 5, 2, 80.0);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("SPEAKER_01"));
        assert!((segs[0].start - 0.08).abs() < 1e-6);
        assert!((segs[0].end - 0.24).abs() < 1e-6);
        assert_eq!(segs[1].speaker.as_deref(), Some("SPEAKER_02"));
        assert!((segs[1].start - 0.16).abs() < 1e-6);
        assert!((segs[1].end - 0.40).abs() < 1e-6);
    }

    #[test]
    fn test_fill_rel_pos_emb_center_is_sin0_cos0() {
        let emb = fill_rel_pos_emb(5, 4);
        assert_eq!(emb[2 * 4], 0.0);
        assert_eq!(emb[2 * 4 + 1], 1.0);
        assert_eq!(emb[2 * 4 + 2], 0.0);
        assert_eq!(emb[2 * 4 + 3], 1.0);
    }

    #[test]
    fn test_compress_spkcache_preserves_length() {
        let mut p = SortformerStreamParams::default();
        p.spkcache_len = 8;
        p.spkcache_sil_frames_per_spk = 1;
        let n_spk = 2;
        let emb_dim = 4;
        let mut st = SortformerStreamState::new(emb_dim);
        st.spkcache_n = 12;
        st.spkcache = vec![1.0; 12 * emb_dim];
        st.spkcache_preds = vec![0.9; 12 * n_spk];
        st.spkcache_preds_init = true;
        compress_spkcache(&mut st, &p, n_spk, emb_dim);
        assert_eq!(st.spkcache_n, 8);
        assert_eq!(st.spkcache.len(), 8 * emb_dim);
        assert_eq!(st.spkcache_preds.len(), 8 * n_spk);
    }
}
