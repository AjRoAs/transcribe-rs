//! IBM Granite Speech 5.0 TurboCTC family (port of `src/arch/granite5_ctc/`).
//!
//! Architecture: bare Granite Conformer encoder (16 blocks, hidden=1024,
//! Shaw block-local attention over context_size=128, GLU conv with fused
//! BatchNorm, in-block stride-2 subsampling on `subsample_layers`,
//! self-conditioned CTC injection at `self_cond_layer`) with a tied
//! 16384-way BPE CTC head.

use crate::fast_ops::Mm;
use std::time::Instant;

use crate::fast_ops::sigmoid;
use crate::fast_ops::{silu, softmax};
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Int, Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, TimestampKind, Transcript, Word,
};
use transcribe_core::tokenizer::Tokenizer;

const LAYER_NORM_EPS: f32 = 1e-5;
const BN_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
pub struct Granite5CtcHParams {
    pub variant: String,
    pub enc_n_layers: usize,
    pub enc_hidden: usize,
    pub enc_n_heads: usize,
    pub enc_head_dim: usize,
    pub enc_intermediate: usize,
    pub enc_input_dim: usize,
    pub enc_output_dim: usize,
    pub enc_conv_kernel_size: usize,
    pub enc_conv_expansion: usize,
    pub enc_context_size: usize,
    pub enc_max_pos_emb: usize,
    pub enc_self_cond_layer: usize,
    pub enc_subsample_layers: Vec<usize>,
    pub blank_id: i32,

    pub fe_sample_rate: usize,
    pub fe_num_mels: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_window: String,
    pub fe_normalize: String,
    pub fe_pad_mode: String,
    pub fe_mel_norm: String,
    pub fe_dither: f32,
    pub fe_deltas: bool,
    pub fe_delta_win_length: usize,
    pub fe_logmel_floor_db: f32,
    pub fe_stack_factor: usize,
}

impl Granite5CtcHParams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("granite5_ctc: missing {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("granite5_ctc: missing {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Other(format!("granite5_ctc: missing {k}")))
        };

        let enc_n_layers = req_u32("stt.granite5_ctc.encoder.n_layers")?;
        let mut enc_subsample_layers: Vec<usize> = gguf
            .get_uint_array("stt.granite5_ctc.encoder.subsample_layers")
            .unwrap_or_default()
            .into_iter()
            .map(|v| v as usize)
            .collect();
        enc_subsample_layers.sort_unstable();
        for &idx in &enc_subsample_layers {
            if idx >= enc_n_layers {
                return Err(SessionError::Other(format!(
                    "granite5_ctc: subsample_layers entry {idx} out of range [0, {enc_n_layers})"
                )));
            }
        }

        let hp = Granite5CtcHParams {
            variant: gguf.get_str("stt.variant").unwrap_or("").to_string(),
            enc_n_layers,
            enc_hidden: req_u32("stt.granite5_ctc.encoder.hidden")?,
            enc_n_heads: req_u32("stt.granite5_ctc.encoder.n_heads")?,
            enc_head_dim: req_u32("stt.granite5_ctc.encoder.head_dim")?,
            enc_intermediate: req_u32("stt.granite5_ctc.encoder.intermediate")?,
            enc_input_dim: req_u32("stt.granite5_ctc.encoder.input_dim")?,
            enc_output_dim: req_u32("stt.granite5_ctc.encoder.output_dim")?,
            enc_conv_kernel_size: req_u32("stt.granite5_ctc.encoder.conv_kernel_size")?,
            enc_conv_expansion: req_u32("stt.granite5_ctc.encoder.conv_expansion")?,
            enc_context_size: req_u32("stt.granite5_ctc.encoder.context_size")?,
            enc_max_pos_emb: req_u32("stt.granite5_ctc.encoder.max_pos_emb")?,
            enc_self_cond_layer: req_u32("stt.granite5_ctc.encoder.self_cond_layer")?,
            enc_subsample_layers,
            blank_id: req_u32("stt.granite5_ctc.blank_id")? as i32,

            fe_sample_rate: req_u32("stt.frontend.sample_rate")?,
            fe_num_mels: req_u32("stt.frontend.num_mels")?,
            fe_n_fft: req_u32("stt.frontend.n_fft")?,
            fe_win_length: req_u32("stt.frontend.win_length")?,
            fe_hop_length: req_u32("stt.frontend.hop_length")?,
            fe_window: req_str("stt.frontend.window")?,
            fe_normalize: req_str("stt.frontend.normalize")?,
            fe_pad_mode: gguf.get_str("stt.frontend.pad_mode").unwrap_or("reflect").to_string(),
            fe_mel_norm: gguf.get_str("stt.frontend.mel_norm").unwrap_or("htk").to_string(),
            fe_dither: req_f32("stt.frontend.dither")?,
            fe_deltas: gguf.get_bool("stt.frontend.deltas").unwrap_or(true),
            fe_delta_win_length: req_u32("stt.frontend.delta_win_length")?,
            fe_logmel_floor_db: req_f32("stt.frontend.logmel_floor_db")?,
            fe_stack_factor: req_u32("stt.frontend.stack_factor")?,
        };

        if hp.fe_normalize != "per_utterance" {
            return Err(SessionError::Other(format!(
                "granite5_ctc: unsupported frontend normalize '{}'", hp.fe_normalize
            )));
        }
        if hp.fe_window != "hann_periodic" {
            return Err(SessionError::Other(format!(
                "granite5_ctc: unsupported frontend window '{}'", hp.fe_window
            )));
        }
        if hp.fe_mel_norm != "htk" {
            return Err(SessionError::Other(format!(
                "granite5_ctc: unsupported frontend mel_norm '{}'", hp.fe_mel_norm
            )));
        }
        if hp.fe_stack_factor != 2 {
            return Err(SessionError::Other(format!(
                "granite5_ctc: unsupported frontend stack_factor {}", hp.fe_stack_factor
            )));
        }
        if hp.fe_delta_win_length != 3 {
            return Err(SessionError::Other(format!(
                "granite5_ctc: unsupported frontend delta_win_length {}", hp.fe_delta_win_length
            )));
        }
        let mel_ch = hp.fe_num_mels * if hp.fe_deltas { 2 } else { 1 };
        let expected = mel_ch * hp.fe_stack_factor;
        if expected != hp.enc_input_dim {
            return Err(SessionError::Other(format!(
                "granite5_ctc: frontend produces {expected} features, encoder.input_dim is {}",
                hp.enc_input_dim
            )));
        }
        if hp.enc_conv_kernel_size % 2 == 0 {
            return Err(SessionError::Other(format!(
                "granite5_ctc: conv_kernel_size {} must be odd", hp.enc_conv_kernel_size
            )));
        }
        if hp.enc_context_size == 0 {
            return Err(SessionError::Other("granite5_ctc: context_size must be > 0".into()));
        }
        if hp.enc_self_cond_layer > hp.enc_n_layers {
            return Err(SessionError::Other(format!(
                "granite5_ctc: self_cond_layer {} > n_layers {}",
                hp.enc_self_cond_layer, hp.enc_n_layers
            )));
        }
        Ok(hp)
    }
}

/// Linear layer over [`FastLinear`] (bias folded in).
struct Linear<B: Backend> {
    w: crate::fast_linear::FastLinear<B>,
}

impl<B: Backend> Linear<B> {
    fn load(
        gguf: &GgufFile,
        w_name: &str,
        b_name: Option<&str>,
        in_dim: usize,
        out_dim: usize,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        Ok(Self { w: crate::fast_linear::FastLinear::load(gguf, w_name, b_name, in_dim, out_dim, device)? })
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.w.forward(x)
    }
}

struct LayerNorm<B: Backend> {
    w: Tensor<B, 1>,
    b: Tensor<B, 1>,
}

impl<B: Backend> LayerNorm<B> {
    fn load(
        gguf: &GgufFile,
        w_name: &str,
        b_name: &str,
        dim: usize,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let w_vec = gguf.load_f32(w_name)?;
        let b_vec = gguf.load_f32(b_name)?;
        if w_vec.len() != dim || b_vec.len() != dim {
            return Err(SessionError::Other(format!(
                "{w_name}/{b_name}: expected {dim} elements"
            )));
        }
        Ok(Self {
            w: Tensor::<B, 1>::from_data(TensorData::new(w_vec, [dim]), device),
            b: Tensor::<B, 1>::from_data(TensorData::new(b_vec, [dim]), device),
        })
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(&self.w), Some(&self.b), LAYER_NORM_EPS, crate::fast_ops::LnScale::Div) {
            return y;
        }
        let mean = x.clone().mean_dim(1);
        let diff = x - mean;
        let var = diff.clone().powf_scalar(2.0).mean_dim(1);
        let norm = diff / (var + LAYER_NORM_EPS).sqrt();
        norm * self.w.clone().unsqueeze_dim::<2>(0) + self.b.clone().unsqueeze_dim::<2>(0)
    }
}

struct EncBlock<B: Backend> {
    norm_ff1: LayerNorm<B>,
    ff1_lin1: Linear<B>,
    ff1_lin2: Linear<B>,

    norm_attn: LayerNorm<B>,
    attn_q: Linear<B>,
    attn_kv: Linear<B>,
    attn_out: Linear<B>,
    /// [2*max_pos_emb + 1, head_dim]
    attn_rel_pos_emb: Tensor<B, 2>,

    norm_conv: LayerNorm<B>,
    conv_pw1: Linear<B>,
    /// [inner_dim, 1, conv_k]
    conv_dw_w: Tensor<B, 3>,
    /// Fused BatchNorm scale and bias: [1, inner_dim, 1]
    conv_bn_scale: Tensor<B, 3>,
    conv_bn_bias: Tensor<B, 3>,
    conv_pw2: Linear<B>,

    norm_ff2: LayerNorm<B>,
    ff2_lin1: Linear<B>,
    ff2_lin2: Linear<B>,

    norm_out: LayerNorm<B>,
}

impl<B: Backend> EncBlock<B> {
    fn load(gguf: &GgufFile, i: usize, hp: &Granite5CtcHParams, device: &B::Device) -> Result<Self, SessionError> {
        let h = hp.enc_hidden;
        let inner = hp.enc_n_heads * hp.enc_head_dim;
        let ffn = hp.enc_intermediate;
        let conv_inner = h * hp.enc_conv_expansion;
        let conv_k = hp.enc_conv_kernel_size;
        let rel_pos_len = 2 * hp.enc_max_pos_emb + 1;

        let p = |suffix: &str| format!("enc.blocks.{i}.{suffix}");

        let norm_ff1 = LayerNorm::load(gguf, &p("norm_ff1.weight"), &p("norm_ff1.bias"), h, device)?;
        let ff1_lin1 = Linear::load(gguf, &p("ff1.linear1.weight"), Some(&p("ff1.linear1.bias")), h, ffn, device)?;
        let ff1_lin2 = Linear::load(gguf, &p("ff1.linear2.weight"), Some(&p("ff1.linear2.bias")), ffn, h, device)?;

        let norm_attn = LayerNorm::load(gguf, &p("norm_attn.weight"), &p("norm_attn.bias"), h, device)?;
        let attn_q = Linear::load(gguf, &p("attn.q.weight"), None, h, inner, device)?;
        let attn_kv = Linear::load(gguf, &p("attn.kv.weight"), None, h, 2 * inner, device)?;
        let attn_out = Linear::load(gguf, &p("attn.out.weight"), Some(&p("attn.out.bias")), inner, h, device)?;

        let rel_vec = gguf.load_f32(&p("attn.rel_pos_emb.weight"))?;
        if rel_vec.len() != rel_pos_len * hp.enc_head_dim {
            return Err(SessionError::Other(format!(
                "enc.blocks.{i}.attn.rel_pos_emb.weight: unexpected size {}",
                rel_vec.len()
            )));
        }
        let attn_rel_pos_emb = Tensor::<B, 2>::from_data(
            TensorData::new(rel_vec, [rel_pos_len, hp.enc_head_dim]),
            device,
        );

        let norm_conv = LayerNorm::load(gguf, &p("norm_conv.weight"), &p("norm_conv.bias"), h, device)?;
        let conv_pw1 = Linear::load(gguf, &p("conv.pointwise1.weight"), Some(&p("conv.pointwise1.bias")), h, 2 * conv_inner, device)?;

        let dw_vec = gguf.load_f32(&p("conv.depthwise.weight"))?;
        if dw_vec.len() != conv_inner * conv_k {
            return Err(SessionError::Other(format!(
                "enc.blocks.{i}.conv.depthwise.weight: unexpected size {}",
                dw_vec.len()
            )));
        }
        let conv_dw_w = Tensor::<B, 3>::from_data(
            TensorData::new(dw_vec, [conv_inner, 1, conv_k]),
            device,
        );

        let bn_w = gguf.load_f32(&p("conv.bn.weight"))?;
        let bn_b = gguf.load_f32(&p("conv.bn.bias"))?;
        let bn_mean = gguf.load_f32(&p("conv.bn.running_mean"))?;
        let bn_var = gguf.load_f32(&p("conv.bn.running_var"))?;
        let mut fused_s = Vec::with_capacity(conv_inner);
        let mut fused_b = Vec::with_capacity(conv_inner);
        for c in 0..conv_inner {
            let s = bn_w[c] / (bn_var[c] + BN_EPS).sqrt();
            fused_s.push(s);
            fused_b.push(bn_b[c] - bn_mean[c] * s);
        }
        let conv_bn_scale = Tensor::<B, 3>::from_data(
            TensorData::new(fused_s, [1, conv_inner, 1]),
            device,
        );
        let conv_bn_bias = Tensor::<B, 3>::from_data(
            TensorData::new(fused_b, [1, conv_inner, 1]),
            device,
        );

        let conv_pw2 = Linear::load(gguf, &p("conv.pointwise2.weight"), Some(&p("conv.pointwise2.bias")), conv_inner, h, device)?;

        let norm_ff2 = LayerNorm::load(gguf, &p("norm_ff2.weight"), &p("norm_ff2.bias"), h, device)?;
        let ff2_lin1 = Linear::load(gguf, &p("ff2.linear1.weight"), Some(&p("ff2.linear1.bias")), h, ffn, device)?;
        let ff2_lin2 = Linear::load(gguf, &p("ff2.linear2.weight"), Some(&p("ff2.linear2.bias")), ffn, h, device)?;

        let norm_out = LayerNorm::load(gguf, &p("norm_out.weight"), &p("norm_out.bias"), h, device)?;

        Ok(Self {
            norm_ff1,
            ff1_lin1,
            ff1_lin2,
            norm_attn,
            attn_q,
            attn_kv,
            attn_out,
            attn_rel_pos_emb,
            norm_conv,
            conv_pw1,
            conv_dw_w,
            conv_bn_scale,
            conv_bn_bias,
            conv_pw2,
            norm_ff2,
            ff2_lin1,
            ff2_lin2,
            norm_out,
        })
    }

    fn macaron_ff(x: Tensor<B, 2>, norm: &LayerNorm<B>, lin1: &Linear<B>, lin2: &Linear<B>) -> Tensor<B, 2> {
        let y = norm.forward(x.clone());
        let y = silu(lin1.forward(y));
        let y = lin2.forward(y);
        crate::fast_ops::add_scaled(x, y, 0.5)
    }

    fn shaw_block_attn(
        &self,
        x: Tensor<B, 2>,
        hp: &Granite5CtcHParams,
        pos_rows: &Tensor<B, 1, Int>,
        pad_mask: &Tensor<B, 4>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let [t_enc, d_model] = x.dims();
        let ctx = hp.enc_context_size;
        let n_heads = hp.enc_n_heads;
        let head_dim = hp.enc_head_dim;
        let inner_dim = n_heads * head_dim;
        let n_blocks = (t_enc + ctx - 1) / ctx;
        let t_pad = n_blocks * ctx;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let h = self.norm_attn.forward(x);
        let h = if t_pad > t_enc {
            let pad = Tensor::<B, 2>::zeros([t_pad - t_enc, d_model], device);
            Tensor::cat(vec![h, pad], 0)
        } else {
            h
        };

        let q = self.attn_q.forward(h.clone());
        let kv = self.attn_kv.forward(h);
        let k = kv.clone().slice([0..t_pad, 0..inner_dim]);
        let v = kv.slice([0..t_pad, inner_dim..2 * inner_dim]);

        let reshape_qkv = |t: Tensor<B, 2>| -> Tensor<B, 4> {
            t.reshape([n_blocks, ctx, n_heads, head_dim]).swap_dims(1, 2)
        };
        let q = reshape_qkv(q);
        let k = reshape_qkv(k);
        let v = reshape_qkv(v);

        let kq = q.clone().mm(k.swap_dims(2, 3));

        let e_sub = self.attn_rel_pos_emb.clone().select(0, pos_rows.clone());
        let e_sub_t = e_sub.transpose().unsqueeze_dim::<3>(0).unsqueeze_dim::<4>(0);
        let bd = q.mm(e_sub_t);
        let pos_attn = crate::fast_ops::shaw_rel_shift(bd, ctx);

        let scores = (kq + pos_attn) * scale + pad_mask.clone();
        let attn = softmax(scores, 3);
        let out = crate::contiguous(attn.mm(v).swap_dims(1, 2)).reshape([t_pad, inner_dim]);
        let out = if t_pad > t_enc {
            out.slice([0..t_enc, 0..inner_dim])
        } else {
            out
        };
        self.attn_out.forward(out)
    }

    fn conv_module(&self, x: Tensor<B, 2>, hp: &Granite5CtcHParams, stride: usize) -> Tensor<B, 2> {
        let [t_in, _] = x.dims();
        let inner_dim = hp.enc_hidden * hp.enc_conv_expansion;
        let padding = (hp.enc_conv_kernel_size - 1) / 2;

        let h = self.norm_conv.forward(x);
        let h = self.conv_pw1.forward(h);
        let gate = h.clone().slice([0..t_in, 0..inner_dim]);
        let val = h.slice([0..t_in, inner_dim..2 * inner_dim]);
        let h = gate * sigmoid(val);

        // CPU: conv + BatchNorm in one host pass over the [T, inner] rows.
        let (scale, bias) = (self.conv_bn_scale.clone().reshape([inner_dim]), self.conv_bn_bias.clone().reshape([inner_dim]));
        if let Some(y) = crate::fast_ops::depthwise_conv_rows(&h, &self.conv_dw_w, None, padding, padding, stride, Some((&scale, &bias))) {
            return self.conv_pw2.forward(silu(y));
        }
        let h = crate::contiguous(h.transpose()).unsqueeze_dim::<3>(0);
        let h = conv1d(
            h,
            self.conv_dw_w.clone(),
            None,
            ConvOptions::new([stride], [padding], [1], inner_dim),
        );
        let h = silu(h * self.conv_bn_scale.clone() + self.conv_bn_bias.clone());
        let [_, _, t_out] = h.dims();
        let h = h.reshape([inner_dim, t_out]).transpose();
        self.conv_pw2.forward(h)
    }

    fn forward(
        &self,
        x: Tensor<B, 2>,
        hp: &Granite5CtcHParams,
        sub: bool,
        pos_rows: &Tensor<B, 1, Int>,
        pad_mask: &Tensor<B, 4>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let x = Self::macaron_ff(x, &self.norm_ff1, &self.ff1_lin1, &self.ff1_lin2);
        let attn_out = self.shaw_block_attn(x.clone(), hp, pos_rows, pad_mask, device);
        let x = crate::fast_ops::add_scaled(x, attn_out, 1.0);

        let conv_out = self.conv_module(x.clone(), hp, if sub { 2 } else { 1 });
        let x = if sub {
            let [t_in, d_model] = x.dims();
            let t_half = t_in / 2;
            let x_trim = x.slice([0..(t_half * 2), 0..d_model]).reshape([t_half, 2, d_model]);
            let pooled = x_trim.mean_dim(1).reshape([t_half, d_model]);
            let [t_conv, _] = conv_out.dims();
            let conv_trim = if t_conv > t_half {
                conv_out.slice([0..t_half, 0..d_model])
            } else {
                conv_out
            };
            pooled + conv_trim
        } else {
            x + conv_out
        };

        let x = Self::macaron_ff(x, &self.norm_ff2, &self.ff2_lin1, &self.ff2_lin2);
        self.norm_out.forward(x)
    }
}

pub struct Granite5Ctc<B: Backend> {
    hparams: Granite5CtcHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    input_linear: Linear<B>,
    ctc_proj: Linear<B>,
    ctc_bypass: Linear<B>,
    blocks: Vec<EncBlock<B>>,
    device: B::Device,
}

impl<B: Backend> Granite5Ctc<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hparams = Granite5CtcHParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;

        let n_freq = hparams.fe_n_fft / 2 + 1;
        let fb = gguf.load_f32("frontend.mel_filterbank")?;
        if fb.len() != hparams.fe_num_mels * n_freq {
            return Err(SessionError::Other(format!(
                "granite5_ctc: frontend.mel_filterbank expected {} elems, got {}",
                hparams.fe_num_mels * n_freq,
                fb.len()
            )));
        }
        let mut cfg = MelConfig::default();
        cfg.sample_rate = hparams.fe_sample_rate;
        cfg.num_mels = hparams.fe_num_mels;
        cfg.n_fft = hparams.fe_n_fft;
        cfg.win_length = hparams.fe_win_length;
        cfg.hop_length = hparams.fe_hop_length;
        cfg.pre_emphasis = 0.0;
        cfg.f_min = 0.0;
        cfg.f_max = hparams.fe_sample_rate as f32 / 2.0;
        cfg.pad_mode = match hparams.fe_pad_mode.as_str() {
            "constant" => PadMode::Constant,
            "none" => PadMode::None,
            _ => PadMode::Reflect,
        };
        cfg.window_type = WindowType::HannPeriodic;
        cfg.normalize = NormalizeMode::PerUtterance;
        cfg.filterbank = fb;
        let mel = MelFrontend::new(cfg);

        let input_linear = Linear::load(
            gguf,
            "enc.input_linear.weight",
            Some("enc.input_linear.bias"),
            hparams.enc_input_dim,
            hparams.enc_hidden,
            device,
        )?;
        let ctc_proj = Linear::load(
            gguf,
            "enc.ctc_proj.weight",
            Some("enc.ctc_proj.bias"),
            hparams.enc_hidden,
            hparams.enc_output_dim,
            device,
        )?;
        let ctc_bypass = Linear::load(
            gguf,
            "enc.ctc_bypass.weight",
            Some("enc.ctc_bypass.bias"),
            hparams.enc_output_dim,
            hparams.enc_hidden,
            device,
        )?;

        let mut blocks = Vec::with_capacity(hparams.enc_n_layers);
        for i in 0..hparams.enc_n_layers {
            blocks.push(EncBlock::load(gguf, i, &hparams, device)?);
        }

        Ok(Self {
            hparams,
            tok,
            mel,
            input_linear,
            ctc_proj,
            ctc_bypass,
            blocks,
            device: device.clone(),
        })
    }

    /// CTC logits `[T_out, vocab]` of one clip (final layer).
    fn logits(&self, audio: &[f32]) -> Result<Tensor<B, 2>, SessionError> {
        transcribe_core::timing::encode(|| {
            let (feats, t_enc) = self.compute_encoder_input(audio)?;

            let pos_rows_vec = precompute_pos_rows(self.hparams.enc_context_size, self.hparams.enc_max_pos_emb);
            let pos_rows = Tensor::<B, 1, Int>::from_data(
                TensorData::new(pos_rows_vec, [2 * self.hparams.enc_context_size - 1]),
                &self.device,
            );

            let mut x = Tensor::<B, 2>::from_data(
                TensorData::new(feats, [t_enc, self.hparams.enc_input_dim]),
                &self.device,
            );
            x = self.input_linear.forward(x);

            let mut cached_mask: Option<(usize, Tensor<B, 4>)> = None;
            for (i, block) in self.blocks.iter().enumerate() {
                let [t_cur, _] = x.dims();
                let pad_mask = match &cached_mask {
                    Some((len, m)) if *len == t_cur => m.clone(),
                    _ => {
                        let ctx = self.hparams.enc_context_size;
                        let n_blocks = (t_cur + ctx - 1) / ctx;
                        let m_vec = precompute_pad_mask(ctx, t_cur);
                        let m = Tensor::<B, 4>::from_data(
                            TensorData::new(m_vec, [n_blocks, 1, ctx, ctx]),
                            &self.device,
                        );
                        cached_mask = Some((t_cur, m.clone()));
                        m
                    }
                };
                let sub = self.hparams.enc_subsample_layers.binary_search(&i).is_ok();
                if sub && t_cur < 2 {
                    return Err(SessionError::Other(
                        "granite5_ctc: audio too short for subsampling".into(),
                    ));
                }
                x = block.forward(x, &self.hparams, sub, &pos_rows, &pad_mask, &self.device);

                if i + 1 == self.hparams.enc_self_cond_layer {
                    let mid_logits = self.ctc_proj.forward(x.clone());
                    let mid_soft = softmax(mid_logits, 1);
                    let injection = self.ctc_bypass.forward(mid_soft);
                    x = x + injection;
                }
            }
            Ok(self.ctc_proj.forward(x))
        })
    }

    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<B>)> {
        let mut out = vec![("enc.input_linear.weight".to_string(), &mut self.input_linear.w)];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            out.push((p("ff1.linear1"), &mut b.ff1_lin1.w));
            out.push((p("ff1.linear2"), &mut b.ff1_lin2.w));
            out.push((p("attn.q"), &mut b.attn_q.w));
            out.push((p("attn.kv"), &mut b.attn_kv.w));
            out.push((p("attn.out"), &mut b.attn_out.w));
            out.push((p("conv.pointwise1"), &mut b.conv_pw1.w));
            out.push((p("conv.pointwise2"), &mut b.conv_pw2.w));
            out.push((p("ff2.linear1"), &mut b.ff2_lin1.w));
            out.push((p("ff2.linear2"), &mut b.ff2_lin2.w));
        }
        out.push(("enc.ctc_proj.weight".to_string(), &mut self.ctc_proj.w));
        out.push(("enc.ctc_bypass.weight".to_string(), &mut self.ctc_bypass.w));
        out
    }

    fn compute_encoder_input(&self, pcm: &[f32]) -> Result<(Vec<f32>, usize), SessionError> {
        if pcm.is_empty() {
            return Err(SessionError::Other("granite5_ctc: empty audio".into()));
        }
        let hop = self.hparams.fe_hop_length;
        let stack = self.hparams.fe_stack_factor;
        let mel_frames = pcm.len() / hop;
        if mel_frames == 0 {
            return Err(SessionError::Other("granite5_ctc: audio too short".into()));
        }
        let num_frames = stack * ((mel_frames + stack - 1) / stack);
        let need = (num_frames - 1) * hop + 1;

        let padded: Vec<f32>;
        let mel_pcm: &[f32] = if pcm.len() < need {
            let mut buf = vec![0.0f32; need];
            buf[..pcm.len()].copy_from_slice(pcm);
            padded = buf;
            &padded
        } else {
            pcm
        };

        let mel_res = self.mel.compute(mel_pcm, Some(num_frames));
        let n_mels = mel_res.n_mels;
        let t_len = mel_res.n_frames;
        if t_len != num_frames || n_mels != self.hparams.fe_num_mels {
            return Err(SessionError::Other(format!(
                "granite5_ctc: frontend produced [{n_mels}, {t_len}], expected [{}, {num_frames}]",
                self.hparams.fe_num_mels
            )));
        }

        let deltas = if self.hparams.fe_deltas {
            let mut d = vec![0.0f32; n_mels * t_len];
            for m in 0..n_mels {
                let src = &mel_res.mel[m * t_len..(m + 1) * t_len];
                let dst = &mut d[m * t_len..(m + 1) * t_len];
                for t in 0..t_len {
                    let next = src[(t + 1).min(t_len - 1)];
                    let prev = src[t.saturating_sub(1)];
                    dst[t] = 0.5 * (next - prev);
                }
            }
            Some(d)
        } else {
            None
        };

        let n_delta = if deltas.is_some() { n_mels } else { 0 };
        let mel_ch = n_mels + n_delta;
        let input_dim = mel_ch * stack;
        let t_enc = t_len / stack;
        let mut out = vec![0.0f32; t_enc * input_dim];
        for t in 0..t_enc {
            let row = &mut out[t * input_dim..(t + 1) * input_dim];
            for s in 0..stack {
                let frame = t * stack + s;
                let dst = &mut row[s * mel_ch..(s + 1) * mel_ch];
                for m in 0..n_mels {
                    dst[m] = mel_res.mel[m * t_len + frame];
                }
                if let Some(ref d) = deltas {
                    for m in 0..n_delta {
                        dst[n_mels + m] = d[m * t_len + frame];
                    }
                }
            }
        }
        Ok((out, t_enc))
    }
}

fn precompute_pos_rows(context_size: usize, max_pos_emb: usize) -> Vec<i64> {
    let n = 2 * context_size - 1;
    let ctx = context_size as i64;
    let max_pos = max_pos_emb as i64;
    (0..n)
        .map(|i| {
            let d = (ctx - 1 - i as i64).clamp(-ctx, ctx);
            d + max_pos
        })
        .collect()
}

fn precompute_pad_mask(context_size: usize, t_len: usize) -> Vec<f32> {
    let n_blocks = (t_len + context_size - 1) / context_size;
    let k_masked = -1e30f32;
    let per_blk = context_size * context_size;
    let mut mask = vec![0.0f32; per_blk * n_blocks];
    for blk in 0..n_blocks {
        let blk_start = blk * context_size;
        let first_pad = t_len.saturating_sub(blk_start).min(context_size);
        if first_pad >= context_size {
            continue;
        }
        let base = blk * per_blk;
        for q in 0..context_size {
            for k in first_pad..context_size {
                mask[base + q * context_size + k] = k_masked;
            }
        }
    }
    mask
}

#[derive(Debug, Clone, PartialEq)]
pub struct CtcToken {
    pub id: i32,
    pub frame: usize,
}

/// Greedy argmax + CTC collapse over row-major `[t_len, vocab]` logits.
/// Run-length collapse FIRST, then drop blanks (when `suppress_blank` is true).
pub fn ctc_greedy_collapse(
    logits: &[f32],
    t_len: usize,
    vocab: usize,
    blank_id: i32,
    suppress_blank: bool,
) -> Vec<CtcToken> {
    ctc_greedy_collapse_boost(logits, t_len, vocab, blank_id, suppress_blank, None)
}

fn ctc_greedy_collapse_boost(
    logits: &[f32],
    t_len: usize,
    vocab: usize,
    blank_id: i32,
    suppress_blank: bool,
    boost: Option<&transcribe_core::phrase_boost::PhraseBoost>,
) -> Vec<CtcToken> {
    let mut out = Vec::new();
    if t_len == 0 || vocab == 0 {
        return out;
    }
    let mut prev: i32 = -1;
    let mut boost_state = transcribe_core::phrase_boost::ROOT;
    let mut scratch = Vec::new();
    for t in 0..t_len {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let best = match boost {
            Some(b) => b.biased_argmax(boost_state, row, blank_id as usize, &mut scratch),
            None => {
                let mut best = 0usize;
                let mut best_v = row[0];
                for (i, &v) in row.iter().enumerate().skip(1) {
                    if v > best_v {
                        best_v = v;
                        best = i;
                    }
                }
                best
            }
        };
        let label = best as i32;
        if label == prev {
            continue;
        }
        prev = label;
        if suppress_blank && label == blank_id {
            continue;
        }
        if let Some(b) = boost {
            if label != blank_id {
                boost_state = b.next(boost_state, label);
            }
        }
        out.push(CtcToken { id: label, frame: t });
    }
    out
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Seconds per encoder output frame: `hop * stack * 2^len(subsample_layers) / sample_rate`.
fn sec_per_encoder_frame(hp: &Granite5CtcHParams) -> f64 {
    let stride = hp.fe_hop_length
        * hp.fe_stack_factor.max(1)
        * (1usize << hp.enc_subsample_layers.len());
    stride as f64 / hp.fe_sample_rate.max(1) as f64
}

/// Group frame-aligned CTC subword tokens into word-level timestamps.
fn group_ctc_words(
    tokens: &[CtcToken],
    mut decode_piece: impl FnMut(i32) -> String,
    frame_s: f64,
    clip_secs: f64,
) -> Vec<Word> {
    let mut words = Vec::new();
    let mut cur_word = String::new();
    let mut cur_start = 0.0f64;
    let mut cur_end = 0.0f64;

    for tok in tokens {
        let raw = decode_piece(tok.id).replace('\u{2581}', " ");
        if raw.is_empty() {
            continue;
        }
        let t0 = (tok.frame as f64 * frame_s).min(clip_secs);
        let t1 = ((tok.frame + 1) as f64 * frame_s).min(clip_secs);
        let starts_ws = raw.chars().next().is_some_and(char::is_whitespace);
        let trimmed = raw.trim();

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

/// LoRA training with the CTC loss on the final layer's logits (whole
/// encoder in the CPU autodiff graph, weights in their GGUF storage).
pub(crate) struct Granite5CtcTrainer {
    m: Granite5Ctc<crate::qlora::Ad>,
}

impl Granite5CtcTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(Granite5CtcTrainer { m: Granite5Ctc::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for Granite5CtcTrainer {
    fn linears(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<crate::qlora::Ad>)> {
        self.m.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        let targets = m.tok.encode(text.trim())?;
        if targets.is_empty() {
            return Err(SessionError::Other("granite5_ctc: empty training transcript".into()));
        }
        crate::lora_train::ctc_loss(m.logits(audio)?, &targets, m.hparams.blank_id, &m.device)
    }
}

impl<B: Backend> Session for Granite5Ctc<B> {
    fn arch(&self) -> &'static str {
        "granite5_ctc"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Timestamps | Feature::Vocabulary)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        let t0 = Instant::now();
        let logits_t = self.logits(audio)?;
        if params.aborted() {
            return Err(SessionError::aborted_empty());
        }
        let [t_out, vocab] = logits_t.dims();
        // host_vec reads the storage directly; to_data() walks a shared
        // array one element at a time.
        let logits_vec: Vec<f32> = crate::host_vec(&logits_t);

        let boost = {
            let terms = transcribe_core::prompting::terms(&params.phrases);
            if terms.is_empty() {
                None
            } else {
                let mut phrases = Vec::new();
                for term in &terms {
                    if let Ok(ids) = self.tok.encode(term) {
                        if !ids.is_empty() {
                            phrases.push(ids);
                        }
                    }
                    if let Ok(ids) = self.tok.encode(&format!(" {term}")) {
                        if !ids.is_empty() {
                            phrases.push(ids);
                        }
                    }
                    let lower = term.to_lowercase();
                    if lower != *term {
                        if let Ok(ids) = self.tok.encode(&lower) {
                            if !ids.is_empty() {
                                phrases.push(ids);
                            }
                        }
                        if let Ok(ids) = self.tok.encode(&format!(" {lower}")) {
                            if !ids.is_empty() {
                                phrases.push(ids);
                            }
                        }
                    }
                }
                let b = transcribe_core::phrase_boost::PhraseBoost::new(&phrases, 3.0);
                (!b.is_empty()).then_some(b)
            }
        };
        let tokens = ctc_greedy_collapse_boost(
            &logits_vec,
            t_out,
            vocab,
            self.hparams.blank_id,
            params.suppress_blank,
            boost.as_ref(),
        );
        let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
        let raw = self.tok.decode(&ids);
        let text = collapse_whitespace(&raw);

        let elapsed = t0.elapsed().as_secs_f64();
        let clip_secs = audio.len() as f64 / self.hparams.fe_sample_rate.max(1) as f64;
        let frame_s = sec_per_encoder_frame(&self.hparams);
        let words = if matches!(params.timestamps, TimestampKind::None) {
            Vec::new()
        } else {
            group_ctc_words(&tokens, |id| self.tok.decode(&[id]), frame_s, clip_secs)
        };
        let (seg_start, seg_end) = if let (Some(first), Some(last)) = (words.first(), words.last()) {
            (first.start, last.end)
        } else {
            (0.0, clip_secs)
        };
        let emit_words = !matches!(params.timestamps, TimestampKind::None | TimestampKind::Segment);
        let mut tr = Transcript::new(text.clone());
        tr.raw_text = Some(raw);
        if matches!(params.timestamps, TimestampKind::Token | TimestampKind::Auto) {
            tr.tokens = tokens
                .iter()
                .map(|t| transcribe_core::session::Token {
                    id: t.id,
                    text: self.tok.decode(&[t.id]),
                    start: (t.frame as f64 * frame_s).min(clip_secs),
                    end: ((t.frame + 1) as f64 * frame_s).min(clip_secs),
                    p: 1.0,
                    seg_index: Some(0),
                    word_index: None,
                })
                .collect();
        }
        if !tokens.is_empty() {
            tr.segments.push(Segment {
                start: seg_start,
                end: seg_end,
                text,
                words: if emit_words { words } else { Vec::new() },
                speaker: None,
            });
        }
        tr.decode_secs = elapsed;
        tr.tokens_per_second = if elapsed > 0.0 {
            tokens.len() as f64 / elapsed
        } else {
            0.0
        };
        Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ctc_greedy_collapse_dedup_and_blank() {
        let logits = vec![
            0.0, 5.0, 0.0, 0.0,
            0.0, 4.0, 0.0, 0.0,
            5.0, 0.0, 0.0, 0.0,
            0.0, 3.0, 0.0, 0.0,
            0.0, 0.0, 6.0, 0.0,
        ];
        let toks = ctc_greedy_collapse(&logits, 5, 4, 0, true);
        assert_eq!(toks.len(), 3);
        assert_eq!(toks[0], CtcToken { id: 1, frame: 0 });
        assert_eq!(toks[1], CtcToken { id: 1, frame: 3 });
        assert_eq!(toks[2], CtcToken { id: 2, frame: 4 });
    }

    #[test]
    fn test_precompute_pos_rows() {
        let rows = precompute_pos_rows(4, 10);
        assert_eq!(rows, vec![13, 12, 11, 10, 9, 8, 7]);
    }

    #[test]
    fn test_precompute_pad_mask() {
        let mask = precompute_pad_mask(4, 6);
        assert_eq!(mask.len(), 2 * 16);
        assert!(mask[0..16].iter().all(|&v| v == 0.0));
        for q in 0..4 {
            assert_eq!(mask[16 + q * 4 + 0], 0.0);
            assert_eq!(mask[16 + q * 4 + 1], 0.0);
            assert_eq!(mask[16 + q * 4 + 2], -1e30);
            assert_eq!(mask[16 + q * 4 + 3], -1e30);
        }
    }

    #[test]
    fn test_group_ctc_words_subwords_and_clamp() {
        let toks = vec![
            CtcToken { id: 1, frame: 0 },
            CtcToken { id: 2, frame: 2 },
            CtcToken { id: 3, frame: 5 },
            CtcToken { id: 4, frame: 12 },
        ];
        let decode = |id: i32| match id {
            1 => " hel".to_string(),
            2 => "lo".to_string(),
            3 => " world".to_string(),
            4 => "!".to_string(),
            _ => String::new(),
        };
        // 0.08 s/frame, clip clamped at 1.0 s (frame 12 end = 1.04 -> 1.0)
        let words = group_ctc_words(&toks, decode, 0.08, 1.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "hello");
        assert!((words[0].start - 0.0).abs() < 1e-6);
        assert!((words[0].end - 0.24).abs() < 1e-6);
        assert_eq!(words[1].text, "world!");
        assert!((words[1].start - 0.40).abs() < 1e-6);
        assert!((words[1].end - 1.0).abs() < 1e-6);
    }
}
