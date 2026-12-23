//! Cohere ASR (v1) family: FastConformer encoder + autoregressive Transformer decoder.
//!
//! Port of transcribe.cpp's `src/arch/cohere/`.

use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::Mm;
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::{silu, softmax};
use transcribe_core::backend::Backend;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Int, Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

const LAYER_NORM_EPS: f32 = 1e-5;
const BN_EPS: f32 = 1e-5;
const GEN_RESERVE: usize = 512;

#[derive(Debug, Clone)]
struct CohereHParams {
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    enc_d_ff: usize,
    enc_conv_kernel: usize,
    enc_subsampling_factor: usize,
    enc_subsampling_channels: usize,
    enc_pos_emb_max_len: usize,

    dec_n_layers: usize,
    dec_hidden: usize,
    dec_n_heads: usize,
    dec_inner: usize,
    dec_max_seq: usize,
    dec_activation: String,

    #[allow(dead_code)]
    vocab_size: usize,
    eos_token_id: i32,

    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,
    fe_pad_mode: String,
}

impl CohereHParams {
    fn enc_head_dim(&self) -> usize {
        self.enc_d_model / self.enc_n_heads
    }
    fn dec_head_dim(&self) -> usize {
        self.dec_hidden / self.dec_n_heads
    }
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("cohere: missing u32 KV '{key}'")))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    gguf.get_f32(key)
        .ok_or_else(|| SessionError::Other(format!("cohere: missing f32 KV '{key}'")))
}

fn req_str(gguf: &GgufFile, key: &str) -> Result<String, SessionError> {
    gguf.get_str(key)
        .map(|s| s.to_string())
        .ok_or_else(|| SessionError::Other(format!("cohere: missing str KV '{key}'")))
}

fn read_hparams(gguf: &GgufFile, tok: &Tokenizer) -> Result<CohereHParams, SessionError> {
    let enc_n_layers = req_u32(gguf, "stt.cohere.encoder.n_layers")?;
    let enc_d_model = req_u32(gguf, "stt.cohere.encoder.d_model")?;
    let enc_n_heads = req_u32(gguf, "stt.cohere.encoder.n_heads")?;
    let enc_d_ff = req_u32(gguf, "stt.cohere.encoder.d_ff")?;
    let enc_conv_kernel = req_u32(gguf, "stt.cohere.encoder.conv_kernel")?;
    let enc_subsampling_factor = req_u32(gguf, "stt.cohere.encoder.subsampling_factor")?;
    let enc_subsampling_channels = req_u32(gguf, "stt.cohere.encoder.subsampling_channels")?;
    let enc_pos_emb_max_len = req_u32(gguf, "stt.cohere.encoder.pos_emb_max_len")?;

    let dec_n_layers = req_u32(gguf, "stt.cohere.decoder.n_layers")?;
    let dec_hidden = req_u32(gguf, "stt.cohere.decoder.hidden_size")?;
    let dec_n_heads = req_u32(gguf, "stt.cohere.decoder.n_heads")?;
    let dec_inner = req_u32(gguf, "stt.cohere.decoder.inner_size")?;
    let dec_max_seq = req_u32(gguf, "stt.cohere.decoder.max_seq_len")?;
    let dec_activation = req_str(gguf, "stt.cohere.decoder.activation")?;

    let _decoder_start = req_u32(gguf, "stt.cohere.decoder_start_token_id")?;

    let fe_type = req_str(gguf, "stt.frontend.type")?;
    let fe_num_mels = req_u32(gguf, "stt.frontend.num_mels")?;
    let fe_sample_rate = req_u32(gguf, "stt.frontend.sample_rate")?;
    let fe_n_fft = req_u32(gguf, "stt.frontend.n_fft")?;
    let fe_win_length = req_u32(gguf, "stt.frontend.win_length")?;
    let fe_hop_length = req_u32(gguf, "stt.frontend.hop_length")?;
    let fe_window = req_str(gguf, "stt.frontend.window")?;
    let fe_normalize = req_str(gguf, "stt.frontend.normalize")?;
    let _fe_dither = req_f32(gguf, "stt.frontend.dither")?;
    let fe_pre_emphasis = req_f32(gguf, "stt.frontend.pre_emphasis")?;
    let fe_f_min = req_f32(gguf, "stt.frontend.f_min")?;
    let fe_f_max = req_f32(gguf, "stt.frontend.f_max")?;
    let fe_pad_mode = gguf
        .get_str("stt.frontend.pad_mode")
        .unwrap_or("reflect")
        .to_string();

    if enc_n_layers == 0 || enc_d_model == 0 || enc_n_heads == 0 || enc_d_ff == 0
        || enc_conv_kernel == 0 || enc_subsampling_factor == 0 || enc_subsampling_channels == 0
    {
        return Err(SessionError::Other("cohere: encoder hparams must be positive".into()));
    }
    if enc_d_model % enc_n_heads != 0 {
        return Err(SessionError::Other("cohere: encoder d_model not divisible by n_heads".into()));
    }
    if dec_n_layers == 0 || dec_hidden == 0 || dec_n_heads == 0 || dec_inner == 0 || dec_max_seq == 0 {
        return Err(SessionError::Other("cohere: decoder hparams must be positive".into()));
    }
    if dec_hidden % dec_n_heads != 0 {
        return Err(SessionError::Other("cohere: decoder hidden not divisible by n_heads".into()));
    }
    if dec_activation != "relu" && dec_activation != "silu" && dec_activation != "swish" {
        return Err(SessionError::Other(format!("cohere: unsupported decoder activation '{dec_activation}'")));
    }
    if fe_type != "mel" || fe_window != "hann" || fe_normalize != "per_feature" {
        return Err(SessionError::Other("cohere: unsupported frontend config".into()));
    }
    if fe_pad_mode != "reflect" && fe_pad_mode != "constant" {
        return Err(SessionError::Other(format!("cohere: unsupported pad_mode '{fe_pad_mode}'")));
    }
    if tok.eos_id < 0 {
        return Err(SessionError::Other("cohere: tokenizer has no eos_token_id".into()));
    }

    Ok(CohereHParams {
        enc_n_layers,
        enc_d_model,
        enc_n_heads,
        enc_d_ff,
        enc_conv_kernel,
        enc_subsampling_factor,
        enc_subsampling_channels,
        enc_pos_emb_max_len,
        dec_n_layers,
        dec_hidden,
        dec_n_heads,
        dec_inner,
        dec_max_seq,
        dec_activation,
        vocab_size: tok.vocab_size(),
        eos_token_id: tok.eos_id,
        fe_num_mels,
        fe_sample_rate,
        fe_n_fft,
        fe_win_length,
        fe_hop_length,
        fe_pre_emphasis,
        fe_f_min,
        fe_f_max,
        fe_pad_mode,
    })
}

// ---- Tensor loading helpers ----

fn load_1d<B: Backend>(gguf: &GgufFile, name: &str, len: usize, dev: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!("cohere: {name} len {} != {len}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, [len]), dev))
}

/// Linear weight stored in GGUF as ne=[in_dim, out_dim] -> [out_dim, in_dim],
/// pre-transposed to [in_dim, out_dim] so forward is `x.mm(w)`.
fn load_linear_t<B: Backend>(gguf: &GgufFile, name: &str, in_dim: usize, out_dim: usize, dev: &B::Device) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, dev)
}

fn load_conv2d<B: Backend>(gguf: &GgufFile, name: &str, shape: [usize; 4], dev: &B::Device) -> Result<Tensor<B, 4>, SessionError> {
    let v = gguf.load_f32(name)?;
    let expected: usize = shape.iter().product();
    if v.len() != expected {
        return Err(SessionError::Other(format!("cohere: {name} len {} != {expected}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, shape), dev))
}

fn load_conv1d<B: Backend>(gguf: &GgufFile, name: &str, shape: [usize; 3], dev: &B::Device) -> Result<Tensor<B, 3>, SessionError> {
    let v = gguf.load_f32(name)?;
    let expected: usize = shape.iter().product();
    if v.len() != expected {
        return Err(SessionError::Other(format!("cohere: {name} len {} != {expected}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, shape), dev))
}

// ---- Weights ----

struct PreEncodeWeights<B: Backend> {
    conv0_w: Tensor<B, 4>,
    conv0_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 4>,
    conv2_b: Tensor<B, 1>,
    conv3_w: Tensor<B, 4>,
    conv3_b: Tensor<B, 1>,
    conv5_w: Tensor<B, 4>,
    conv5_b: Tensor<B, 1>,
    conv6_w: Tensor<B, 4>,
    conv6_b: Tensor<B, 1>,
    out_w_t: FastLinear<B>,
    out_b: Tensor<B, 1>,
}

struct ConformerBlockWeights<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    norm_ff1_b: Tensor<B, 1>,
    ff1_lin1_w_t: FastLinear<B>,
    ff1_lin1_b: Tensor<B, 1>,
    ff1_lin2_w_t: FastLinear<B>,
    ff1_lin2_b: Tensor<B, 1>,

    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_w_t: FastLinear<B>,
    attn_k_w_t: FastLinear<B>,
    attn_k_b: Tensor<B, 1>,
    attn_v_w_t: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_out_w_t: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,
    attn_pos_w_t: FastLinear<B>,
    attn_pos_u: Tensor<B, 3>, // [n_heads, 1, head_dim] (with q_b fused)
    attn_pos_v: Tensor<B, 3>, // [n_heads, 1, head_dim] (with q_b fused)

    norm_conv_w: Tensor<B, 1>,
    norm_conv_b: Tensor<B, 1>,
    conv_pw1_w_t: FastLinear<B>,
    conv_pw1_b: Tensor<B, 1>,
    conv_dw_w: Tensor<B, 3>,
    conv_dw_b: Tensor<B, 1>,
    conv_bn_scale: Tensor<B, 3>, // [1, d_model, 1]
    conv_bn_bias: Tensor<B, 3>,  // [1, d_model, 1]
    conv_pw2_w_t: FastLinear<B>,
    conv_pw2_b: Tensor<B, 1>,

    norm_ff2_w: Tensor<B, 1>,
    norm_ff2_b: Tensor<B, 1>,
    ff2_lin1_w_t: FastLinear<B>,
    ff2_lin1_b: Tensor<B, 1>,
    ff2_lin2_w_t: FastLinear<B>,
    ff2_lin2_b: Tensor<B, 1>,

    norm_out_w: Tensor<B, 1>,
    norm_out_b: Tensor<B, 1>,
}

struct DecBlockWeights<B: Backend> {
    norm_self_w: Tensor<B, 1>,
    norm_self_b: Tensor<B, 1>,
    self_q_w_t: FastLinear<B>,
    self_q_b: Tensor<B, 1>,
    self_k_w_t: FastLinear<B>,
    self_k_b: Tensor<B, 1>,
    self_v_w_t: FastLinear<B>,
    self_v_b: Tensor<B, 1>,
    self_out_w_t: FastLinear<B>,
    self_out_b: Tensor<B, 1>,

    norm_cross_w: Tensor<B, 1>,
    norm_cross_b: Tensor<B, 1>,
    cross_q_w_t: FastLinear<B>,
    cross_q_b: Tensor<B, 1>,
    cross_k_w_t: FastLinear<B>,
    cross_k_b: Tensor<B, 1>,
    cross_v_w_t: FastLinear<B>,
    cross_v_b: Tensor<B, 1>,
    cross_out_w_t: FastLinear<B>,
    cross_out_b: Tensor<B, 1>,

    norm_ff_w: Tensor<B, 1>,
    norm_ff_b: Tensor<B, 1>,
    ff_in_w_t: FastLinear<B>,
    ff_in_b: Tensor<B, 1>,
    ff_out_w_t: FastLinear<B>,
    ff_out_b: Tensor<B, 1>,
}

struct CohereWeights<B: Backend> {
    pre_encode: PreEncodeWeights<B>,
    enc_blocks: Vec<ConformerBlockWeights<B>>,
    enc_dec_proj_w_t: FastLinear<B>,
    enc_dec_proj_b: Tensor<B, 1>,
    /// Tied token embedding `[vocab_size, dec_hidden]` + LM head.
    dec_lm: crate::fast_linear::LmEmbed<B::Host>,
    dec_pos_enc: Tensor<B::Host, 2>,   // [dec_max_seq, dec_hidden]
    dec_embed_norm_w: Tensor<B::Host, 1>,
    dec_embed_norm_b: Tensor<B::Host, 1>,
    dec_blocks: Vec<DecBlockWeights<B::Host>>,
    dec_final_norm_w: Tensor<B::Host, 1>,
    dec_final_norm_b: Tensor<B::Host, 1>,
    head_bias: Tensor<B::Host, 1>,
}

fn load_weights<B: Backend>(gguf: &GgufFile, hp: &CohereHParams, dev: &B::Device) -> Result<CohereWeights<B>, SessionError> {
    let c = hp.enc_subsampling_channels;
    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let n_heads = hp.enc_n_heads;
    let hd = hp.enc_head_dim();
    let k = hp.enc_conv_kernel;
    let pre_in = c * (hp.fe_num_mels / hp.enc_subsampling_factor);

    let pre_encode = PreEncodeWeights {
        conv0_w: load_conv2d(gguf, "enc.pre_encode.conv.0.weight", [c, 1, 3, 3], dev)?,
        conv0_b: load_1d(gguf, "enc.pre_encode.conv.0.bias", c, dev)?,
        conv2_w: load_conv2d(gguf, "enc.pre_encode.conv.2.weight", [c, 1, 3, 3], dev)?,
        conv2_b: load_1d(gguf, "enc.pre_encode.conv.2.bias", c, dev)?,
        conv3_w: load_conv2d(gguf, "enc.pre_encode.conv.3.weight", [c, c, 1, 1], dev)?,
        conv3_b: load_1d(gguf, "enc.pre_encode.conv.3.bias", c, dev)?,
        conv5_w: load_conv2d(gguf, "enc.pre_encode.conv.5.weight", [c, 1, 3, 3], dev)?,
        conv5_b: load_1d(gguf, "enc.pre_encode.conv.5.bias", c, dev)?,
        conv6_w: load_conv2d(gguf, "enc.pre_encode.conv.6.weight", [c, c, 1, 1], dev)?,
        conv6_b: load_1d(gguf, "enc.pre_encode.conv.6.bias", c, dev)?,
        out_w_t: load_linear_t(gguf, "enc.pre_encode.out.weight", pre_in, d, dev)?,
        out_b: load_1d(gguf, "enc.pre_encode.out.bias", d, dev)?,
    };

    let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
    for i in 0..hp.enc_n_layers {
        let q_b = gguf.load_f32(&format!("enc.blocks.{i}.attn.linear_q.bias"))?;
        let mut pos_u = gguf.load_f32(&format!("enc.blocks.{i}.attn.pos_bias_u"))?;
        let mut pos_v = gguf.load_f32(&format!("enc.blocks.{i}.attn.pos_bias_v"))?;
        for j in 0..d {
            pos_u[j] += q_b[j];
            pos_v[j] += q_b[j];
        }
        let attn_pos_u = Tensor::from_data(TensorData::new(pos_u, [n_heads, 1, hd]), dev);
        let attn_pos_v = Tensor::from_data(TensorData::new(pos_v, [n_heads, 1, hd]), dev);

        let bn_w = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.weight"))?;
        let bn_b = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.bias"))?;
        let bn_rm = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.running_mean"))?;
        let bn_rv = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.running_var"))?;
        let mut scale = Vec::with_capacity(d);
        let mut bias = Vec::with_capacity(d);
        for j in 0..d {
            let s = bn_w[j] / (bn_rv[j] + BN_EPS).sqrt();
            scale.push(s);
            bias.push(bn_b[j] - bn_rm[j] * s);
        }
        let conv_bn_scale = Tensor::from_data(TensorData::new(scale, [1, d, 1]), dev);
        let conv_bn_bias = Tensor::from_data(TensorData::new(bias, [1, d, 1]), dev);

        enc_blocks.push(ConformerBlockWeights {
            norm_ff1_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff1.weight"), d, dev)?,
            norm_ff1_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff1.bias"), d, dev)?,
            ff1_lin1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff1.linear1.weight"), d, d_ff, dev)?,
            ff1_lin1_b: load_1d(gguf, &format!("enc.blocks.{i}.ff1.linear1.bias"), d_ff, dev)?,
            ff1_lin2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff1.linear2.weight"), d_ff, d, dev)?,
            ff1_lin2_b: load_1d(gguf, &format!("enc.blocks.{i}.ff1.linear2.bias"), d, dev)?,

            norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), d, dev)?,
            norm_attn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.bias"), d, dev)?,
            attn_q_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_q.weight"), d, d, dev)?,
            attn_k_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_k.weight"), d, d, dev)?,
            attn_k_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.linear_k.bias"), d, dev)?,
            attn_v_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_v.weight"), d, d, dev)?,
            attn_v_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.linear_v.bias"), d, dev)?,
            attn_out_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_out.weight"), d, d, dev)?,
            attn_out_b: load_1d(gguf, &format!("enc.blocks.{i}.attn.linear_out.bias"), d, dev)?,
            attn_pos_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_pos.weight"), d, d, dev)?,
            attn_pos_u,
            attn_pos_v,

            norm_conv_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_conv.weight"), d, dev)?,
            norm_conv_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_conv.bias"), d, dev)?,
            conv_pw1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.conv.pointwise1.weight"), d, 2 * d, dev)?,
            conv_pw1_b: load_1d(gguf, &format!("enc.blocks.{i}.conv.pointwise1.bias"), 2 * d, dev)?,
            conv_dw_w: load_conv1d(gguf, &format!("enc.blocks.{i}.conv.depthwise.weight"), [d, 1, k], dev)?,
            conv_dw_b: load_1d(gguf, &format!("enc.blocks.{i}.conv.depthwise.bias"), d, dev)?,
            conv_bn_scale,
            conv_bn_bias,
            conv_pw2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.conv.pointwise2.weight"), d, d, dev)?,
            conv_pw2_b: load_1d(gguf, &format!("enc.blocks.{i}.conv.pointwise2.bias"), d, dev)?,

            norm_ff2_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff2.weight"), d, dev)?,
            norm_ff2_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff2.bias"), d, dev)?,
            ff2_lin1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff2.linear1.weight"), d, d_ff, dev)?,
            ff2_lin1_b: load_1d(gguf, &format!("enc.blocks.{i}.ff2.linear1.bias"), d_ff, dev)?,
            ff2_lin2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff2.linear2.weight"), d_ff, d, dev)?,
            ff2_lin2_b: load_1d(gguf, &format!("enc.blocks.{i}.ff2.linear2.bias"), d, dev)?,

            norm_out_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_out.weight"), d, dev)?,
            norm_out_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_out.bias"), d, dev)?,
        });
    }

    let dh = hp.dec_hidden;
    let din = hp.dec_inner;
    let enc_dec_proj_w_t = load_linear_t(gguf, "enc_dec_proj.weight", d, dh, dev)?;
    let enc_dec_proj_b = load_1d(gguf, "enc_dec_proj.bias", dh, dev)?;

    // The decoder runs on the host, see [`Backend::Host`].
    let host = &<B::Host as Backend>::Device::default();
    let vocab_size = gguf.tensor("dec.embed.token.weight").map_or(0, |t| t.n_elements() / dh);
    let dec_lm = crate::fast_linear::LmEmbed::load(gguf, "dec.embed.token.weight", None, dh, vocab_size, host)?;

    let pos_v = gguf.load_f32("dec.embed.pos_enc")?;
    let dec_pos_enc = Tensor::<B::Host, 2>::from_data(TensorData::new(pos_v, [hp.dec_max_seq, dh]), host);
    let dec_embed_norm_w = load_1d(gguf, "dec.embed.norm.weight", dh, host)?;
    let dec_embed_norm_b = load_1d(gguf, "dec.embed.norm.bias", dh, host)?;

    let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
    for i in 0..hp.dec_n_layers {
        dec_blocks.push(DecBlockWeights {
            norm_self_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_self.weight"), dh, host)?,
            norm_self_b: load_1d(gguf, &format!("dec.blocks.{i}.norm_self.bias"), dh, host)?,
            self_q_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.self_attn.q.weight"), dh, dh, host)?,
            self_q_b: load_1d(gguf, &format!("dec.blocks.{i}.self_attn.q.bias"), dh, host)?,
            self_k_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.self_attn.k.weight"), dh, dh, host)?,
            self_k_b: load_1d(gguf, &format!("dec.blocks.{i}.self_attn.k.bias"), dh, host)?,
            self_v_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.self_attn.v.weight"), dh, dh, host)?,
            self_v_b: load_1d(gguf, &format!("dec.blocks.{i}.self_attn.v.bias"), dh, host)?,
            self_out_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.self_attn.out.weight"), dh, dh, host)?,
            self_out_b: load_1d(gguf, &format!("dec.blocks.{i}.self_attn.out.bias"), dh, host)?,

            norm_cross_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_cross.weight"), dh, host)?,
            norm_cross_b: load_1d(gguf, &format!("dec.blocks.{i}.norm_cross.bias"), dh, host)?,
            cross_q_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.cross_attn.q.weight"), dh, dh, host)?,
            cross_q_b: load_1d(gguf, &format!("dec.blocks.{i}.cross_attn.q.bias"), dh, host)?,
            cross_k_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.cross_attn.k.weight"), dh, dh, host)?,
            cross_k_b: load_1d(gguf, &format!("dec.blocks.{i}.cross_attn.k.bias"), dh, host)?,
            cross_v_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.cross_attn.v.weight"), dh, dh, host)?,
            cross_v_b: load_1d(gguf, &format!("dec.blocks.{i}.cross_attn.v.bias"), dh, host)?,
            cross_out_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.cross_attn.out.weight"), dh, dh, host)?,
            cross_out_b: load_1d(gguf, &format!("dec.blocks.{i}.cross_attn.out.bias"), dh, host)?,

            norm_ff_w: load_1d(gguf, &format!("dec.blocks.{i}.norm_ff.weight"), dh, host)?,
            norm_ff_b: load_1d(gguf, &format!("dec.blocks.{i}.norm_ff.bias"), dh, host)?,
            ff_in_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.ff.dense_in.weight"), dh, din, host)?,
            ff_in_b: load_1d(gguf, &format!("dec.blocks.{i}.ff.dense_in.bias"), din, host)?,
            ff_out_w_t: load_linear_t(gguf, &format!("dec.blocks.{i}.ff.dense_out.weight"), din, dh, host)?,
            ff_out_b: load_1d(gguf, &format!("dec.blocks.{i}.ff.dense_out.bias"), dh, host)?,
        });
    }

    let dec_final_norm_w = load_1d(gguf, "dec.final_norm.weight", dh, host)?;
    let dec_final_norm_b = load_1d(gguf, "dec.final_norm.bias", dh, host)?;
    let head_bias = load_1d(gguf, "head.bias", vocab_size, host)?;

    Ok(CohereWeights {
        pre_encode,
        enc_blocks,
        enc_dec_proj_w_t,
        enc_dec_proj_b,
        dec_lm,
        dec_pos_enc,
        dec_embed_norm_w,
        dec_embed_norm_b,
        dec_blocks,
        dec_final_norm_w,
        dec_final_norm_b,
        head_bias,
    })
}

// ---- Math helpers ----

fn layer_norm_2d<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(w), Some(b), LAYER_NORM_EPS, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    let norm = centered / (var + LAYER_NORM_EPS).sqrt();
    norm * w.clone().unsqueeze::<2>() + b.clone().unsqueeze::<2>()
}

fn linear_2d<B: Backend>(x: Tensor<B, 2>, w: &FastLinear<B>, b: &Tensor<B, 1>) -> Tensor<B, 2> {
    w.forward_bias(x, Some(b))
}

fn sinusoidal_pos_emb<B: Backend>(t_enc: usize, d_model: usize, dev: &B::Device) -> Tensor<B, 2> {
    let pos_len = 2 * t_enc - 1;
    let half = d_model / 2;
    let ln_10000 = 10000.0f32.ln();
    let mut div_term = vec![0.0f32; half];
    for k in 0..half {
        div_term[k] = ((2 * k) as f32 * (-ln_10000 / d_model as f32)).exp();
    }
    let mut buf = vec![0.0f32; pos_len * d_model];
    for i in 0..pos_len {
        let pos = (t_enc as isize - 1 - i as isize) as f32;
        let row = &mut buf[i * d_model..(i + 1) * d_model];
        for k in 0..half {
            let ang = pos * div_term[k];
            row[2 * k] = ang.sin();
            row[2 * k + 1] = ang.cos();
        }
    }
    Tensor::from_data(TensorData::new(buf, [pos_len, d_model]), dev)
}

/// Shaw / Transformer-XL relative shift on [H, T, 2T-1] -> [H, T, T].
fn rel_shift<B: Backend>(x: Tensor<B, 3>, t_enc: usize, dev: &B::Device) -> Tensor<B, 3> {
    let [h, t_q, pos_len] = x.dims();
    let zeros = Tensor::<B, 3>::zeros([h, t_q, 1], dev);
    let y = Tensor::cat(vec![zeros, x], 2); // [H, T_q, pos_len + 1]
    let y = y.reshape([h, pos_len + 1, t_q]);
    let y = y.slice([0..h, 1..(pos_len + 1), 0..t_q]);
    let y = y.reshape([h, t_q, pos_len]);
    y.slice([0..h, 0..t_q, 0..t_enc])
}

fn predict_t_enc(mel_n_frames: usize, subsampling_factor: usize) -> usize {
    if mel_n_frames == 0 || subsampling_factor == 0 {
        return 0;
    }
    let mut stages = 0usize;
    let mut f = subsampling_factor;
    while f > 1 && (f & 1) == 0 {
        stages += 1;
        f >>= 1;
    }
    if stages == 0 {
        return mel_n_frames / subsampling_factor;
    }
    let mut t = mel_n_frames;
    for _ in 0..stages {
        t = (t - 1) / 2 + 1;
    }
    t
}

fn stop_on_repetition(ids: &[i32]) -> bool {
    // Detect 4+ consecutive identical tokens or 3+ repeats of a short 2..8-token cycle.
    let n = ids.len();
    if n >= 6 && ids[n - 6..].iter().all(|&x| x == ids[n - 1]) {
        return true;
    }
    for pat in 2..=8 {
        if n >= pat * 4 {
            let tail = &ids[n - pat..];
            if ids[n - pat * 2..n - pat] == *tail
                && ids[n - pat * 3..n - pat * 2] == *tail
                && ids[n - pat * 4..n - pat * 3] == *tail
            {
                return true;
            }
        }
    }
    false
}

// ---- Forward passes ----

fn run_pre_encode<B: Backend>(
    pe: &PreEncodeWeights<B>,
    mel: &[f32],
    n_mels: usize,
    n_frames: usize,
    dev: &B::Device,
) -> Tensor<B, 2> {
    // mel is row-major [n_mels, n_frames]; transpose to [1, 1, n_frames, n_mels].
    let mut mel_t = vec![0.0f32; n_frames * n_mels];
    for m in 0..n_mels {
        for t in 0..n_frames {
            mel_t[t * n_mels + m] = mel[m * n_frames + t];
        }
    }
    let x = Tensor::<B, 4>::from_data(TensorData::new(mel_t, [1, 1, n_frames, n_mels]), dev);
    let c = pe.conv0_b.dims()[0];

    let s2p1 = ConvOptions::new([2, 2], [1, 1], [1, 1], 1);
    let dw_s2p1 = ConvOptions::new([2, 2], [1, 1], [1, 1], c);
    let pw_s1p0 = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);

    let x = relu(conv2d(x, pe.conv0_w.clone(), Some(pe.conv0_b.clone()), s2p1));
    let x = conv2d(x, pe.conv2_w.clone(), Some(pe.conv2_b.clone()), dw_s2p1.clone());
    let x = relu(conv2d(x, pe.conv3_w.clone(), Some(pe.conv3_b.clone()), pw_s1p0.clone()));
    let x = conv2d(x, pe.conv5_w.clone(), Some(pe.conv5_b.clone()), dw_s2p1);
    let x = relu(conv2d(x, pe.conv6_w.clone(), Some(pe.conv6_b.clone()), pw_s1p0));

    // [1, C, T_enc, F_enc] -> [T_enc, C * F_enc]
    let [_, ch, t_enc, f_enc] = x.dims();
    let x = x.squeeze::<3>(0).swap_dims(0, 1).reshape([t_enc, ch * f_enc]);
    linear_2d(x, &pe.out_w_t, &pe.out_b)
}

fn run_conformer_block<B: Backend>(
    mut x: Tensor<B, 2>,
    pos_emb: &Tensor<B, 2>,
    b: &ConformerBlockWeights<B>,
    hp: &CohereHParams,
    dev: &B::Device,
) -> Tensor<B, 2> {
    let [t_enc, d_model] = x.dims();
    let n_heads = hp.enc_n_heads;
    let hd = hp.enc_head_dim();
    let scale = 1.0 / (hd as f32).sqrt();

    // 1. Macaron FF1
    {
        let h = layer_norm_2d(x.clone(), &b.norm_ff1_w, &b.norm_ff1_b);
        let h = silu(linear_2d(h, &b.ff1_lin1_w_t, &b.ff1_lin1_b));
        let h = linear_2d(h, &b.ff1_lin2_w_t, &b.ff1_lin2_b);
        x = crate::fast_ops::add_scaled(x, h, 0.5);
    }

    // 2. RelPos MHSA
    {
        let h = layer_norm_2d(x.clone(), &b.norm_attn_w, &b.norm_attn_b);
        let q = h.clone().lin(&b.attn_q_w_t)
            .reshape([t_enc, n_heads, hd])
            .swap_dims(0, 1); // [H, T, hd]
        let k = linear_2d(h.clone(), &b.attn_k_w_t, &b.attn_k_b)
            .reshape([t_enc, n_heads, hd])
            .swap_dims(0, 1);
        let v = linear_2d(h, &b.attn_v_w_t, &b.attn_v_b)
            .reshape([t_enc, n_heads, hd])
            .swap_dims(0, 1);
        let pos_len = pos_emb.dims()[0];
        let p = pos_emb.clone().lin(&b.attn_pos_w_t)
            .reshape([pos_len, n_heads, hd])
            .swap_dims(0, 1); // [H, 2T-1, hd]

        let q_u = q.clone() + b.attn_pos_u.clone();
        let q_v = q + b.attn_pos_v.clone();

        let ac = q_u.mm(k.swap_dims(1, 2)); // [H, T, T]
        let bd = rel_shift(q_v.mm(p.swap_dims(1, 2)), t_enc, dev); // [H, T, T]
        let scores = (ac + bd).mul_scalar(scale);
        let attn = softmax(scores, 2);
        let out = attn.mm(v).swap_dims(0, 1).reshape([t_enc, d_model]);
        let out = linear_2d(out, &b.attn_out_w_t, &b.attn_out_b);
        x = x + out;
    }

    // 3. Convolution module
    {
        let h = layer_norm_2d(x.clone(), &b.norm_conv_w, &b.norm_conv_b);
        let h = linear_2d(h, &b.conv_pw1_w_t, &b.conv_pw1_b); // [T, 2D]
        let h = crate::fast_ops::glu(h); // [T, D]
        // [1, D, T] for depthwise Conv1D
        let h = h.transpose().unsqueeze::<3>();
        let pad = (hp.enc_conv_kernel - 1) / 2;
        let dw_opts = ConvOptions::new([1], [pad], [1], d_model);
        let h = conv1d(h, b.conv_dw_w.clone(), Some(b.conv_dw_b.clone()), dw_opts);
        let h = h * b.conv_bn_scale.clone() + b.conv_bn_bias.clone();
        let h = silu(h);
        let h = h.squeeze::<2>(0).transpose(); // [T, D]
        let h = linear_2d(h, &b.conv_pw2_w_t, &b.conv_pw2_b);
        x = x + h;
    }

    // 4. Macaron FF2
    {
        let h = layer_norm_2d(x.clone(), &b.norm_ff2_w, &b.norm_ff2_b);
        let h = silu(linear_2d(h, &b.ff2_lin1_w_t, &b.ff2_lin1_b));
        let h = linear_2d(h, &b.ff2_lin2_w_t, &b.ff2_lin2_b);
        x = crate::fast_ops::add_scaled(x, h, 0.5);
    }

    // 5. Final per-block LayerNorm
    layer_norm_2d(x, &b.norm_out_w, &b.norm_out_b)
}

struct SelfKv<B: Backend> {
    k: Option<Tensor<B, 3>>, // [H, T_past, hd]
    v: Option<Tensor<B, 3>>,
}

struct CrossKv<B: Backend> {
    k_t: Tensor<B, 3>, // [H, hd, T_enc]
    v: Tensor<B, 3>,   // [H, T_enc, hd]
}

fn precompute_cross_kv<B: Backend>(
    enc_out: &Tensor<B, 2>,
    weights: &CohereWeights<B>,
    hp: &CohereHParams,
) -> Vec<CrossKv<B::Host>> {
    let enc_out = &enc_out.clone().to_host();
    let t_enc = enc_out.dims()[0];
    let n_heads = hp.dec_n_heads;
    let hd = hp.dec_head_dim();
    weights
        .dec_blocks
        .iter()
        .map(|blk| {
            let k = linear_2d(enc_out.clone(), &blk.cross_k_w_t, &blk.cross_k_b)
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1)
                .swap_dims(1, 2); // [H, hd, T_enc]
            let v = linear_2d(enc_out.clone(), &blk.cross_v_w_t, &blk.cross_v_b)
                .reshape([t_enc, n_heads, hd])
                .swap_dims(0, 1); // [H, T_enc, hd]
            CrossKv { k_t: k, v }
        })
        .collect()
}

fn decoder_step<B: Backend>(
    token_ids: &[i32],
    n_past: usize,
    weights: &CohereWeights<B>,
    hp: &CohereHParams,
    self_kv: &mut [SelfKv<B::Host>],
    cross_kv: &[CrossKv<B::Host>],
    dev: &<B::Host as Backend>::Device,
) -> Tensor<B::Host, 2> {
    let n_tok = token_ids.len();
    let dh = hp.dec_hidden;
    let n_heads = hp.dec_n_heads;
    let hd = hp.dec_head_dim();
    let scale = 1.0 / (hd as f32).sqrt();

    let pos_ids: Vec<i32> = (n_past..(n_past + n_tok)).map(|p| p as i32).collect();
    let pos_idx = Tensor::<B::Host, 1, Int>::from_data(TensorData::new(pos_ids, [n_tok]), dev);

    let tok_emb = weights.dec_lm.embed(token_ids, dev);
    let pos_emb = weights.dec_pos_enc.clone().select(0, pos_idx);
    let mut x = layer_norm_2d(tok_emb + pos_emb, &weights.dec_embed_norm_w, &weights.dec_embed_norm_b);

    let causal_mask = if n_tok > 1 {
        let n_kv = n_past + n_tok;
        let mut m = vec![0.0f32; n_tok * n_kv];
        for q in 0..n_tok {
            for k in 0..n_kv {
                if k > n_past + q {
                    m[q * n_kv + k] = -1e9;
                }
            }
        }
        Some(Tensor::<B::Host, 3>::from_data(TensorData::new(m, [1, n_tok, n_kv]), dev))
    } else {
        None
    };

    for (il, blk) in weights.dec_blocks.iter().enumerate() {
        // 1. Pre-LN self-attention
        {
            let h = layer_norm_2d(x.clone(), &blk.norm_self_w, &blk.norm_self_b);
            let q = linear_2d(h.clone(), &blk.self_q_w_t, &blk.self_q_b)
                .reshape([n_tok, n_heads, hd])
                .swap_dims(0, 1);
            let k_new = linear_2d(h.clone(), &blk.self_k_w_t, &blk.self_k_b)
                .reshape([n_tok, n_heads, hd])
                .swap_dims(0, 1);
            let v_new = linear_2d(h, &blk.self_v_w_t, &blk.self_v_b)
                .reshape([n_tok, n_heads, hd])
                .swap_dims(0, 1);

            let k_all = match self_kv[il].k.take() {
                Some(prev) => Tensor::cat(vec![prev, k_new], 1),
                None => k_new,
            };
            let v_all = match self_kv[il].v.take() {
                Some(prev) => Tensor::cat(vec![prev, v_new], 1),
                None => v_new,
            };
            let mut scores = q.mm_scaled(k_all.clone().swap_dims(1, 2), scale);
            if let Some(ref mask) = causal_mask {
                scores = scores + mask.clone();
            }
            let out = softmax(scores, 2)
                .mm(v_all.clone())
                .swap_dims(0, 1)
                .reshape([n_tok, dh]);
            self_kv[il].k = Some(k_all);
            self_kv[il].v = Some(v_all);
            x = x + linear_2d(out, &blk.self_out_w_t, &blk.self_out_b);
        }

        // 2. Pre-LN cross-attention
        {
            let h = layer_norm_2d(x.clone(), &blk.norm_cross_w, &blk.norm_cross_b);
            let q = linear_2d(h, &blk.cross_q_w_t, &blk.cross_q_b)
                .reshape([n_tok, n_heads, hd])
                .swap_dims(0, 1);
            let scores = q.mm_scaled(cross_kv[il].k_t.clone(), scale);
            let out = softmax(scores, 2)
                .mm(cross_kv[il].v.clone())
                .swap_dims(0, 1)
                .reshape([n_tok, dh]);
            x = x + linear_2d(out, &blk.cross_out_w_t, &blk.cross_out_b);
        }

        // 3. Pre-LN FFN
        {
            let h = layer_norm_2d(x.clone(), &blk.norm_ff_w, &blk.norm_ff_b);
            let h = linear_2d(h, &blk.ff_in_w_t, &blk.ff_in_b);
            let h = if hp.dec_activation == "relu" { relu(h) } else { silu(h) };
            let h = linear_2d(h, &blk.ff_out_w_t, &blk.ff_out_b);
            x = x + h;
        }
    }

    let x = layer_norm_2d(x, &weights.dec_final_norm_w, &weights.dec_final_norm_b);
    weights.dec_lm.logits(x) + weights.head_bias.clone().unsqueeze::<2>()
}

/// Lockstep single-token decoder step across `live.len()` sequences.
#[allow(clippy::too_many_arguments)]
fn decoder_step_batch<B: Backend>(
    token_ids: &[i32],
    n_pasts: &[usize],
    weights: &CohereWeights<B>,
    hp: &CohereHParams,
    self_kvs: &mut [Vec<SelfKv<B::Host>>],
    cross_kvs: &[Vec<CrossKv<B::Host>>],
    live: &[usize],
    dev: &<B::Host as Backend>::Device,
) -> Tensor<B::Host, 2> {
    let b = live.len();
    let dh = hp.dec_hidden;
    let n_heads = hp.dec_n_heads;
    let hd = hp.dec_head_dim();
    let scale = 1.0 / (hd as f32).sqrt();

    let pos_ids: Vec<i32> = n_pasts.iter().map(|&p| p as i32).collect();
    let pos_idx = Tensor::<B::Host, 1, Int>::from_data(TensorData::new(pos_ids, [b]), dev);

    let tok_emb = weights.dec_lm.embed(token_ids, dev);
    let pos_emb = weights.dec_pos_enc.clone().select(0, pos_idx);
    let mut x = layer_norm_2d(
        tok_emb + pos_emb,
        &weights.dec_embed_norm_w,
        &weights.dec_embed_norm_b,
    );

    for (il, blk) in weights.dec_blocks.iter().enumerate() {
        // 1. Pre-LN self-attention (batched projections, per-seq KV)
        {
            let h = layer_norm_2d(x.clone(), &blk.norm_self_w, &blk.norm_self_b);
            let q_all = linear_2d(h.clone(), &blk.self_q_w_t, &blk.self_q_b);
            let k_all = linear_2d(h.clone(), &blk.self_k_w_t, &blk.self_k_b);
            let v_all = linear_2d(h, &blk.self_v_w_t, &blk.self_v_b);
            let mut outs = Vec::with_capacity(b);
            for (bi, &s) in live.iter().enumerate() {
                let q = q_all
                    .clone()
                    .slice([bi..bi + 1, 0..dh])
                    .reshape([1, n_heads, hd])
                    .swap_dims(0, 1);
                let k_new = k_all
                    .clone()
                    .slice([bi..bi + 1, 0..dh])
                    .reshape([1, n_heads, hd])
                    .swap_dims(0, 1);
                let v_new = v_all
                    .clone()
                    .slice([bi..bi + 1, 0..dh])
                    .reshape([1, n_heads, hd])
                    .swap_dims(0, 1);
                let k_cat = match self_kvs[s][il].k.take() {
                    Some(prev) => Tensor::cat(vec![prev, k_new], 1),
                    None => k_new,
                };
                let v_cat = match self_kvs[s][il].v.take() {
                    Some(prev) => Tensor::cat(vec![prev, v_new], 1),
                    None => v_new,
                };
                let scores = q.mm_scaled(k_cat.clone().swap_dims(1, 2), scale);
                let o = softmax(scores, 2)
                    .mm(v_cat.clone())
                    .swap_dims(0, 1)
                    .reshape([1, dh]);
                self_kvs[s][il].k = Some(k_cat);
                self_kvs[s][il].v = Some(v_cat);
                outs.push(o);
            }
            let out = Tensor::cat(outs, 0);
            x = x + linear_2d(out, &blk.self_out_w_t, &blk.self_out_b);
        }

        // 2. Pre-LN cross-attention (batched Q/O projections, per-seq cross KV)
        {
            let h = layer_norm_2d(x.clone(), &blk.norm_cross_w, &blk.norm_cross_b);
            let q_all = linear_2d(h, &blk.cross_q_w_t, &blk.cross_q_b);
            let mut outs = Vec::with_capacity(b);
            for (bi, &s) in live.iter().enumerate() {
                let q = q_all
                    .clone()
                    .slice([bi..bi + 1, 0..dh])
                    .reshape([1, n_heads, hd])
                    .swap_dims(0, 1);
                let scores = q.mm_scaled(cross_kvs[s][il].k_t.clone(), scale);
                let o = softmax(scores, 2)
                    .mm(cross_kvs[s][il].v.clone())
                    .swap_dims(0, 1)
                    .reshape([1, dh]);
                outs.push(o);
            }
            let out = Tensor::cat(outs, 0);
            x = x + linear_2d(out, &blk.cross_out_w_t, &blk.cross_out_b);
        }

        // 3. Pre-LN FFN (fully batched)
        {
            let h = layer_norm_2d(x.clone(), &blk.norm_ff_w, &blk.norm_ff_b);
            let h = linear_2d(h, &blk.ff_in_w_t, &blk.ff_in_b);
            let h = if hp.dec_activation == "relu" { relu(h) } else { silu(h) };
            let h = linear_2d(h, &blk.ff_out_w_t, &blk.ff_out_b);
            x = x + h;
        }
    }

    let x = layer_norm_2d(x, &weights.dec_final_norm_w, &weights.dec_final_norm_b);
    weights.dec_lm.logits(x) + weights.head_bias.clone().unsqueeze::<2>()
}

fn sample_last_row<B: Backend>(logits: Tensor<B, 2>, temperature: f32, rng: &mut crate::SampleRng) -> i32 {
    let [n_tok, vocab] = logits.dims();
    let last = logits.slice([(n_tok - 1)..n_tok, 0..vocab]);
    let data = last.to_data();
    let slice = data.as_slice::<f32>().expect("f32 logits");
    crate::sample_f32(slice, temperature, rng)
}

pub struct Cohere<B: Backend> {
    hp: CohereHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    weights: CohereWeights<B>,
    device: B::Device,
}

impl<B: Backend> Cohere<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let tok = Tokenizer::from_gguf(gguf)?;
        let hp = read_hparams(gguf, &tok)?;
        let weights = load_weights(gguf, &hp, device)?;

        let mut mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
            pad_mode: if hp.fe_pad_mode == "constant" { PadMode::Constant } else { PadMode::Reflect },
            window_type: WindowType::HannSymmetric,
            normalize: NormalizeMode::PerFeature,
            ..MelConfig::default()
        };
        if let Some(t) = gguf.tensor("frontend.mel_filterbank") {
            let expected = hp.fe_num_mels * (hp.fe_n_fft / 2 + 1);
            if t.n_elements() == expected {
                mel_cfg.filterbank = gguf.load_f32("frontend.mel_filterbank")?;
            }
        }
        let mel = MelFrontend::new(mel_cfg);

        Ok(Cohere {
            hp,
            tok,
            mel,
            weights,
            device: device.clone(),
        })
    }
}

impl<B: Backend> Cohere<B> {
    /// Decoder prompt ids for `lang`.
    fn prompt_ids(&self, lang: &str) -> Result<Vec<i32>, SessionError> {
        let lang_tok = format!("<|{lang}|>");
        let prompt_pieces = [
            "\u{2581}",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|emo:undefined|>",
            lang_tok.as_str(),
            lang_tok.as_str(),
            "<|pnc|>",
            "<|noitn|>",
            "<|notimestamp|>",
            "<|nodiarize|>",
        ];
        let mut prompt_ids = Vec::with_capacity(prompt_pieces.len());
        for piece in prompt_pieces {
            let id = self.tok.find(piece).ok_or_else(|| {
                SessionError::Other(format!("cohere: unknown prompt token '{piece}'"))
            })?;
            prompt_ids.push(id);
        }
        Ok(prompt_ids)
    }

    /// Encoder output projected to the decoder width, `[t_enc, dec_hidden]`.
    fn encode(&self, mel_res: &transcribe_core::fbank::MelResult) -> Tensor<B, 2> {
        transcribe_core::timing::encode(|| {
            let mut x = run_pre_encode(&self.weights.pre_encode, &mel_res.mel, mel_res.n_mels, mel_res.n_frames, &self.device);
            let t_enc = x.dims()[0];
            let pos_emb = sinusoidal_pos_emb(t_enc, self.hp.enc_d_model, &self.device);
            for blk in &self.weights.enc_blocks {
                x = run_conformer_block(x, &pos_emb, blk, &self.hp, &self.device);
            }
            linear_2d(x, &self.weights.enc_dec_proj_w_t, &self.weights.enc_dec_proj_b)
        })
    }
}

impl CohereWeights<crate::qlora::Ad> {
    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        let mut out = Vec::new();
        out.push(("enc.pre_encode.out.weight".to_string(), &mut self.pre_encode.out_w_t));
        for (i, b) in self.enc_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            out.push((p("ff1.linear1"), &mut b.ff1_lin1_w_t));
            out.push((p("ff1.linear2"), &mut b.ff1_lin2_w_t));
            out.push((p("attn.linear_q"), &mut b.attn_q_w_t));
            out.push((p("attn.linear_k"), &mut b.attn_k_w_t));
            out.push((p("attn.linear_v"), &mut b.attn_v_w_t));
            out.push((p("attn.linear_out"), &mut b.attn_out_w_t));
            out.push((p("attn.linear_pos"), &mut b.attn_pos_w_t));
            out.push((p("conv.pointwise1"), &mut b.conv_pw1_w_t));
            out.push((p("conv.pointwise2"), &mut b.conv_pw2_w_t));
            out.push((p("ff2.linear1"), &mut b.ff2_lin1_w_t));
            out.push((p("ff2.linear2"), &mut b.ff2_lin2_w_t));
        }
        out.push(("enc_dec_proj.weight".to_string(), &mut self.enc_dec_proj_w_t));
        for (i, b) in self.dec_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("dec.blocks.{i}.{s}.weight");
            out.push((p("self_attn.q"), &mut b.self_q_w_t));
            out.push((p("self_attn.k"), &mut b.self_k_w_t));
            out.push((p("self_attn.v"), &mut b.self_v_w_t));
            out.push((p("self_attn.out"), &mut b.self_out_w_t));
            out.push((p("cross_attn.q"), &mut b.cross_q_w_t));
            out.push((p("cross_attn.k"), &mut b.cross_k_w_t));
            out.push((p("cross_attn.v"), &mut b.cross_v_w_t));
            out.push((p("cross_attn.out"), &mut b.cross_out_w_t));
            out.push((p("ff.dense_in"), &mut b.ff_in_w_t));
            out.push((p("ff.dense_out"), &mut b.ff_out_w_t));
        }
        out
    }
}

/// LoRA training (encoder and decoder run in the autodiff graph; weights
/// stay in their GGUF storage).
pub(crate) struct CohereTrainer {
    m: Cohere<crate::qlora::Ad>,
}

impl CohereTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(CohereTrainer { m: Cohere::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for CohereTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.weights.linears_mut()
    }

    /// Cross-entropy of `text` + EOS after the prompt of the sample's
    /// language (English when none).
    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        let mut seq = m.prompt_ids(language.unwrap_or("en"))?;
        let n_prompt = seq.len();
        let text_ids = m.tok.encode_sentencepiece_bpe(text.trim(), 0, -1, true);
        if text_ids.is_empty() {
            return Err(SessionError::Other("cohere: empty training transcript".into()));
        }
        seq.extend(text_ids);
        seq.push(m.hp.eos_token_id);
        if seq.len() > m.hp.dec_max_seq {
            return Err(SessionError::Other(format!("cohere: transcript of {} tokens exceeds the decoder's {}", seq.len(), m.hp.dec_max_seq)));
        }
        let mel_res = m.mel.compute(audio, None);
        let enc_out = m.encode(&mel_res);
        let cross_kv = precompute_cross_kv(&enc_out, &m.weights, &m.hp);
        let mut self_kv: Vec<SelfKv<crate::qlora::Ad>> = (0..m.hp.dec_n_layers).map(|_| SelfKv { k: None, v: None }).collect();
        let n_in = seq.len() - 1;
        let logits = decoder_step(&seq[..n_in], 0, &m.weights, &m.hp, &mut self_kv, &cross_kv, &m.device);
        Ok(crate::lora_train::target_xent(logits, n_prompt - 1, &seq[n_prompt..], &m.device))
    }
}

impl<B: Backend> Session for Cohere<B> {
    fn arch(&self) -> &'static str {
        "cohere"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Pnc)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let mel_res = self.mel.compute(audio, None);
        if self.hp.enc_pos_emb_max_len > 0 {
            let t_enc_pred = predict_t_enc(mel_res.n_frames, self.hp.enc_subsampling_factor);
            if t_enc_pred > self.hp.enc_pos_emb_max_len {
                return Err(SessionError::Other(format!(
                    "cohere: input too long ({t_enc_pred} encoder frames > max {})",
                    self.hp.enc_pos_emb_max_len
                )));
            }
        }

        let lang = params.language.as_deref().unwrap_or("en");
        let prompt_ids = self.prompt_ids(lang)?;

        let t0 = std::time::Instant::now();
        // 1. Encoder
                let enc_out = self.encode(&mel_res);

                // 2. Cross-attention KV cache
                let cross_kv = precompute_cross_kv(&enc_out, &self.weights, &self.hp);
                let mut self_kv: Vec<SelfKv<B::Host>> = (0..self.hp.dec_n_layers)
                    .map(|_| SelfKv { k: None, v: None })
                    .collect();

                // 3. Prompt pass
                let prompt_len = prompt_ids.len();
                let logits = decoder_step(
                    &prompt_ids,
                    0,
                    &self.weights,
                    &self.hp,
                    &mut self_kv,
                    &cross_kv,
                    &Default::default(),
                );
                let mut rng = crate::SampleRng::new(0x434f_4845_5201);
                let mut next_tok = sample_last_row(logits, params.temperature, &mut rng);
                let eos_id = self.hp.eos_token_id;
                let max_new = params
                    .max_tokens
                    .unwrap_or(GEN_RESERVE)
                    .min(self.hp.dec_max_seq.saturating_sub(prompt_len));

                let mut generated = Vec::new();
                if next_tok != eos_id {
                    generated.push(next_tok);
                }

                // 4. Autoregressive decode loop
                let mut n_past = prompt_len;
                let mut aborted = false;
                for _ in 1..max_new {
                    if next_tok == eos_id || n_past + 1 > self.hp.dec_max_seq {
                        break;
                    }
                    if params.aborted() {
                        aborted = true;
                        break;
                    }

                    let logits = decoder_step(
                        &[next_tok],
                        n_past,
                        &self.weights,
                        &self.hp,
                        &mut self_kv,
                        &cross_kv,
                        &Default::default(),
                    );
                    n_past += 1;
                    next_tok = sample_last_row(logits, params.temperature, &mut rng);
                    if next_tok == eos_id {
                        break;
                    }
                    generated.push(next_tok);
                    if stop_on_repetition(&generated) {
                        break;
                    }
                }
                let n_gen = generated.len();

                let mut full = self.tok.decode(&generated);
                if full.starts_with(' ') {
                    full.remove(0);
                }
                let mut tr = Transcript::new(full.clone());
                tr.language = Some(lang.to_string());
                tr.decode_secs = t0.elapsed().as_secs_f64();
                if tr.decode_secs > 0.0 {
                    tr.tokens_per_second = n_gen as f64 / tr.decode_secs;
                }
                if !full.is_empty() {
                    tr.segments.push(Segment {
                        start: 0.0,
                        end: 0.0,
                        text: full,
                        words: Vec::new(),
                        speaker: None,
                    });
                }
                transcribe_core::session::partial(Ok(tr), aborted)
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

        let lang = params.language.as_deref().unwrap_or("en");
        let prompt_ids = match self.prompt_ids(lang) {
            Ok(ids) => ids,
            Err(e) => return audios.iter().map(|_| Err(SessionError::Other(e.to_string()))).collect(),
        };
        let prompt_len = prompt_ids.len();
        let eos_id = self.hp.eos_token_id;
        let max_new = params
            .max_tokens
            .unwrap_or(GEN_RESERVE)
            .min(self.hp.dec_max_seq.saturating_sub(prompt_len));

        let n = audios.len();
        let mut results: Vec<Option<Result<Transcript, SessionError>>> =
            (0..n).map(|_| None).collect();
        let mut seq_indices: Vec<usize> = Vec::new();
        let mut self_kvs: Vec<Vec<SelfKv<B::Host>>> = Vec::new();
        let mut cross_kvs: Vec<Vec<CrossKv<B::Host>>> = Vec::new();
        let mut next_toks: Vec<i32> = Vec::new();
        let mut n_pasts: Vec<usize> = Vec::new();
        let mut generated: Vec<Vec<i32>> = Vec::new();
        let mut done: Vec<bool> = Vec::new();
        let mut rngs: Vec<crate::SampleRng> = Vec::new();
        let mut t0s: Vec<std::time::Instant> = Vec::new();

        for (idx, audio) in audios.iter().enumerate() {
            if audio.is_empty() {
                results[idx] = Some(Ok(Transcript::new(String::new())));
                continue;
            }
            let mel_res = self.mel.compute(audio, None);
            if self.hp.enc_pos_emb_max_len > 0 {
                let t_enc_pred = predict_t_enc(mel_res.n_frames, self.hp.enc_subsampling_factor);
                if t_enc_pred > self.hp.enc_pos_emb_max_len {
                    results[idx] = Some(Err(SessionError::Other(format!(
                        "cohere: input too long ({t_enc_pred} encoder frames > max {})",
                        self.hp.enc_pos_emb_max_len
                    ))));
                    continue;
                }
            }
            let t0 = std::time::Instant::now();
            let enc_out = self.encode(&mel_res);
            let cross_kv = precompute_cross_kv(&enc_out, &self.weights, &self.hp);
            let mut self_kv: Vec<SelfKv<B::Host>> = (0..self.hp.dec_n_layers)
                .map(|_| SelfKv { k: None, v: None })
                .collect();
            let logits = decoder_step(
                &prompt_ids,
                0,
                &self.weights,
                &self.hp,
                &mut self_kv,
                &cross_kv,
                &Default::default(),
            );
            let mut rng = crate::SampleRng::new(0x434f_4845_5202 ^ (idx as u64 + 1));
            let next = sample_last_row(logits, params.temperature, &mut rng);
            let mut gen = Vec::new();
            let is_done = next == eos_id || max_new <= 1;
            if next != eos_id {
                gen.push(next);
            }
            seq_indices.push(idx);
            self_kvs.push(self_kv);
            cross_kvs.push(cross_kv);
            next_toks.push(next);
            n_pasts.push(prompt_len);
            generated.push(gen);
            done.push(is_done);
            rngs.push(rng);
            t0s.push(t0);
        }

        let mut aborted = false;
        for _ in 1..max_new {
            let live: Vec<usize> = (0..seq_indices.len())
                .filter(|&s| !done[s] && n_pasts[s] + 1 <= self.hp.dec_max_seq)
                .collect();
            if live.is_empty() {
                break;
            }
            if params.aborted() {
                aborted = true;
                break;
            }
            let step_toks: Vec<i32> = live.iter().map(|&s| next_toks[s]).collect();
            let step_pasts: Vec<usize> = live.iter().map(|&s| n_pasts[s]).collect();
            let logits = decoder_step_batch(
                &step_toks,
                &step_pasts,
                &self.weights,
                &self.hp,
                &mut self_kvs,
                &cross_kvs,
                &live,
                &Default::default(),
            );
            let [b_act, vocab] = logits.dims();
            let data = crate::host_vec(&logits);
            debug_assert_eq!(b_act, live.len());
            for (bi, &s) in live.iter().enumerate() {
                n_pasts[s] += 1;
                let row = &data[bi * vocab..(bi + 1) * vocab];
                let next = crate::sample_f32(row, params.temperature, &mut rngs[s]);
                next_toks[s] = next;
                if next == eos_id {
                    done[s] = true;
                    continue;
                }
                generated[s].push(next);
                if stop_on_repetition(&generated[s]) {
                    done[s] = true;
                }
            }
        }

        for (s, &idx) in seq_indices.iter().enumerate() {
            let n_gen = generated[s].len();
            let mut full = self.tok.decode(&generated[s]);
            if full.starts_with(' ') {
                full.remove(0);
            }
            let mut tr = Transcript::new(full.clone());
            tr.language = Some(lang.to_string());
            tr.decode_secs = t0s[s].elapsed().as_secs_f64();
            if tr.decode_secs > 0.0 {
                tr.tokens_per_second = n_gen as f64 / tr.decode_secs;
            }
            if !full.is_empty() {
                tr.segments.push(Segment {
                    start: 0.0,
                    end: 0.0,
                    text: full,
                    words: Vec::new(),
                    speaker: None,
                });
            }
            results[idx] = Some(transcribe_core::session::partial(Ok(tr), aborted));
        }

        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Ok(Transcript::new(String::new()))))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    #[test]
    fn predict_t_enc_matches_stride2_recurrence() {
        assert_eq!(predict_t_enc(0, 8), 0);
        assert_eq!(predict_t_enc(8, 8), 1);
        assert_eq!(predict_t_enc(9, 8), 2);
        assert_eq!(predict_t_enc(100, 8), 13);
    }

    #[test]
    fn rel_shift_identity_offsets() {
        let dev = Default::default();
        // T=3, pos_len=5: row i has [0,1,2,3,4] + 10*i
        let data: Vec<f32> = (0..15).map(|i| i as f32).collect();
        let x = Tensor::<Cpu, 3>::from_data(TensorData::new(data, [1, 3, 5]), &dev);
        let y = rel_shift(x, 3, &dev);
        assert_eq!(y.dims(), [1, 3, 3]);
        let out = y.to_data();
        let s = out.as_slice::<f32>().unwrap();
        // After prepending 0, reshaping [1,6,3], dropping row 0, reshaping [1,3,5], slicing [:,:,0..3]:
        // Row 0: [2,3,4], Row 1: [6,7,8], Row 2: [10,11,12] -> check exact indices
        assert_eq!(s.len(), 9);
        assert!((s[0] - 2.0).abs() < 1e-6);
        assert!((s[3] - 6.0).abs() < 1e-6);
        assert!((s[6] - 10.0).abs() < 1e-6);
    }

    #[test]
    fn repetition_guard_catches_loops() {
        assert!(!stop_on_repetition(&[1, 2, 3, 4]));
        assert!(stop_on_repetition(&[5, 5, 5, 5, 5, 5]));
        assert!(stop_on_repetition(&[1, 2, 1, 2, 1, 2, 1, 2]));
    }
}
