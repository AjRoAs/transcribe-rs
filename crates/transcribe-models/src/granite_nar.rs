//! IBM Granite Speech NLE / NAR family (port of `src/arch/granite_nar/`).
//!
//! Architecture: Conformer encoder (with char-CTC self-conditioning +
//! posterior-weighted pooled BPE-CTC initial hypothesis) + Q-Former
//! projector + bidirectional Granite-4 LM single-pass editor.

use crate::fast_ops::Mm;
use std::time::Instant;

use burn::tensor::activation::sigmoid;
use crate::fast_ops::{gelu, silu, softmax};
use burn::tensor::backend::Backend;
use crate::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Int, Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, TimestampKind, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

const ENC_LAYER_NORM_EPS: f32 = 1e-5;
const BN_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
pub struct GraniteNarHParams {
    pub enc_n_layers: usize,
    pub enc_hidden: usize,
    pub enc_n_heads: usize,
    pub enc_head_dim: usize,
    pub enc_input_dim: usize,
    pub enc_output_dim: usize,
    pub enc_bpe_output_dim: usize,
    pub enc_bpe_pool_window: usize,
    pub enc_bpe_blank_id: i32,
    pub enc_self_cond_layer: usize,
    pub enc_feedforward_mult: usize,
    pub enc_conv_kernel_size: usize,
    pub enc_conv_expansion: usize,
    pub enc_max_pos_emb: usize,
    pub enc_context_size: usize,
    pub enc_layer_indices: Vec<i32>,

    pub prj_n_layers: usize,
    pub prj_hidden: usize,
    pub prj_mlp_ratio: usize,
    pub prj_n_heads: usize,
    pub prj_encoder_dim: usize,
    pub prj_num_encoder_layers: usize,
    pub prj_block_size: usize,
    pub prj_downsample_rate: usize,
    pub prj_llm_dim: usize,
    pub prj_layernorm_eps: f32,
    pub scale_projected_embeddings: bool,

    pub dec_n_layers: usize,
    pub dec_hidden: usize,
    pub dec_intermediate: usize,
    pub dec_n_heads: usize,
    pub dec_n_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_rms_norm_eps: f32,
    pub dec_rope_theta: f32,
    pub dec_max_pos_emb: usize,
    pub dec_vocab_size: usize,
    pub dec_embedding_multiplier: f32,
    pub dec_logits_scaling: f32,
    pub dec_attention_multiplier: f32,
    pub dec_residual_multiplier: f32,
    pub dec_bos_id: i32,
    pub dec_eos_id: i32,
    pub dec_pad_id: i32,

    pub fe_sample_rate: usize,
    pub fe_num_mels: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_window: String,
    pub fe_normalize: String,
    pub fe_pad_mode: String,
}

impl GraniteNarHParams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("granite_nar: missing {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Other(format!("granite_nar: missing {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("granite_nar: missing {k}")))
        };

        let enc_layer_indices: Vec<i32> = gguf
            .get_uint_array("stt.granite_nar.encoder.layer_indices")
            .map(|v| v.into_iter().map(|x| x as i32).collect())
            .unwrap_or_else(|| vec![-1]);

        let hp = GraniteNarHParams {
            enc_n_layers: req_u32("stt.granite_nar.encoder.n_layers")?,
            enc_hidden: req_u32("stt.granite_nar.encoder.hidden")?,
            enc_n_heads: req_u32("stt.granite_nar.encoder.n_heads")?,
            enc_head_dim: req_u32("stt.granite_nar.encoder.head_dim")?,
            enc_input_dim: req_u32("stt.granite_nar.encoder.input_dim")?,
            enc_output_dim: req_u32("stt.granite_nar.encoder.output_dim")?,
            enc_bpe_output_dim: req_u32("stt.granite_nar.encoder.bpe_output_dim")?,
            enc_bpe_pool_window: req_u32("stt.granite_nar.encoder.bpe_pool_window")?,
            enc_bpe_blank_id: gguf
                .get_u32("stt.granite_nar.encoder.bpe_blank_id")
                .map(|v| v as i32)
                .unwrap_or(0),
            enc_self_cond_layer: req_u32("stt.granite_nar.encoder.self_cond_layer")?,
            enc_feedforward_mult: req_u32("stt.granite_nar.encoder.feedforward_mult")?,
            enc_conv_kernel_size: req_u32("stt.granite_nar.encoder.conv_kernel_size")?,
            enc_conv_expansion: req_u32("stt.granite_nar.encoder.conv_expansion")?,
            enc_max_pos_emb: req_u32("stt.granite_nar.encoder.max_pos_emb")?,
            enc_context_size: req_u32("stt.granite_nar.encoder.context_size")?,
            enc_layer_indices,

            prj_n_layers: req_u32("stt.granite_nar.projector.n_layers")?,
            prj_hidden: req_u32("stt.granite_nar.projector.hidden")?,
            prj_mlp_ratio: req_u32("stt.granite_nar.projector.mlp_ratio")?,
            prj_n_heads: req_u32("stt.granite_nar.projector.n_heads")?,
            prj_encoder_dim: req_u32("stt.granite_nar.projector.encoder_dim")?,
            prj_num_encoder_layers: req_u32("stt.granite_nar.projector.num_encoder_layers")?,
            prj_block_size: req_u32("stt.granite_nar.projector.block_size")?,
            prj_downsample_rate: req_u32("stt.granite_nar.projector.downsample_rate")?,
            prj_llm_dim: req_u32("stt.granite_nar.projector.llm_dim")?,
            prj_layernorm_eps: req_f32("stt.granite_nar.projector.layernorm_eps")?,
            scale_projected_embeddings: gguf
                .get_bool("stt.granite_nar.scale_projected_embeddings")
                .unwrap_or(true),

            dec_n_layers: req_u32("stt.granite_nar.text.n_layers")?,
            dec_hidden: req_u32("stt.granite_nar.text.hidden")?,
            dec_intermediate: req_u32("stt.granite_nar.text.intermediate")?,
            dec_n_heads: req_u32("stt.granite_nar.text.n_heads")?,
            dec_n_kv_heads: req_u32("stt.granite_nar.text.n_kv_heads")?,
            dec_head_dim: req_u32("stt.granite_nar.text.head_dim")?,
            dec_rms_norm_eps: req_f32("stt.granite_nar.text.rms_norm_eps")?,
            dec_rope_theta: req_f32("stt.granite_nar.text.rope_theta")?,
            dec_max_pos_emb: req_u32("stt.granite_nar.text.max_position_embeddings")?,
            dec_vocab_size: req_u32("stt.granite_nar.text.vocab_size")?,
            dec_embedding_multiplier: req_f32("stt.granite_nar.text.embedding_multiplier")?,
            dec_logits_scaling: req_f32("stt.granite_nar.text.logits_scaling")?,
            dec_attention_multiplier: req_f32("stt.granite_nar.text.attention_multiplier")?,
            dec_residual_multiplier: req_f32("stt.granite_nar.text.residual_multiplier")?,
            dec_bos_id: req_u32("stt.granite_nar.text.bos_id")? as i32,
            dec_eos_id: req_u32("stt.granite_nar.text.eos_id")? as i32,
            dec_pad_id: req_u32("stt.granite_nar.text.pad_id")? as i32,

            fe_sample_rate: req_u32("stt.frontend.sample_rate")?,
            fe_num_mels: req_u32("stt.frontend.num_mels")?,
            fe_n_fft: req_u32("stt.frontend.n_fft")?,
            fe_win_length: req_u32("stt.frontend.win_length")?,
            fe_hop_length: req_u32("stt.frontend.hop_length")?,
            fe_window: req_str("stt.frontend.window")?,
            fe_normalize: req_str("stt.frontend.normalize")?,
            fe_pad_mode: gguf.get_str("stt.frontend.pad_mode").unwrap_or("reflect").to_string(),
        };

        if hp.prj_num_encoder_layers != hp.enc_layer_indices.len() {
            return Err(SessionError::Other(format!(
                "granite_nar: prj_num_encoder_layers ({}) != len(enc_layer_indices) ({})",
                hp.prj_num_encoder_layers,
                hp.enc_layer_indices.len()
            )));
        }
        if hp.dec_hidden != hp.prj_llm_dim {
            return Err(SessionError::Other(format!(
                "granite_nar: dec_hidden ({}) != prj_llm_dim ({})",
                hp.dec_hidden, hp.prj_llm_dim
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

    fn forward_2d(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.w.forward(x)
    }

    fn forward_3d(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.w.forward_nd(x)
    }
}

struct LayerNorm<B: Backend> {
    w: Tensor<B, 1>,
    b: Tensor<B, 1>,
    eps: f32,
}

impl<B: Backend> LayerNorm<B> {
    fn load(
        gguf: &GgufFile,
        w_name: &str,
        b_name: &str,
        dim: usize,
        eps: f32,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let w_vec = gguf.load_f32(w_name)?;
        let b_vec = gguf.load_f32(b_name)?;
        Ok(Self {
            w: Tensor::<B, 1>::from_data(TensorData::new(w_vec, [dim]), device),
            b: Tensor::<B, 1>::from_data(TensorData::new(b_vec, [dim]), device),
            eps,
        })
    }

    fn forward_2d(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let mean = x.clone().mean_dim(1);
        let diff = x - mean;
        let var = diff.clone().powf_scalar(2.0).mean_dim(1);
        let norm = diff / (var + self.eps).sqrt();
        norm * self.w.clone().unsqueeze_dim::<2>(0) + self.b.clone().unsqueeze_dim::<2>(0)
    }

    fn forward_3d(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, s, d] = x.dims();
        self.forward_2d(x.reshape([b * s, d])).reshape([b, s, d])
    }
}

struct RmsNorm<B: Backend> {
    w: Tensor<B, 1>,
    eps: f32,
}

impl<B: Backend> RmsNorm<B> {
    fn load(gguf: &GgufFile, name: &str, dim: usize, eps: f32, device: &B::Device) -> Result<Self, SessionError> {
        let v = gguf.load_f32(name)?;
        Ok(Self {
            w: Tensor::<B, 1>::from_data(TensorData::new(v, [dim]), device),
            eps,
        })
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let ms = x.clone().powf_scalar(2.0).mean_dim(1);
        let norm = x / (ms + self.eps).sqrt();
        norm * self.w.clone().unsqueeze_dim::<2>(0)
    }
}

struct EncBlock<B: Backend> {
    norm_ff1: LayerNorm<B>,
    ff1_up: Linear<B>,
    ff1_down: Linear<B>,
    norm_attn: LayerNorm<B>,
    attn_q: Linear<B>,
    attn_kv: Linear<B>,
    attn_out: Linear<B>,
    attn_rel_pos_emb: Tensor<B, 2>,
    norm_conv: LayerNorm<B>,
    conv_pw1: Linear<B>,
    conv_dw_w: Tensor<B, 3>,
    conv_bn_scale: Tensor<B, 3>,
    conv_bn_bias: Tensor<B, 3>,
    conv_pw2: Linear<B>,
    norm_ff2: LayerNorm<B>,
    ff2_up: Linear<B>,
    ff2_down: Linear<B>,
    norm_post: LayerNorm<B>,
}

impl<B: Backend> EncBlock<B> {
    fn load(gguf: &GgufFile, i: usize, hp: &GraniteNarHParams, device: &B::Device) -> Result<Self, SessionError> {
        let h = hp.enc_hidden;
        let inner = hp.enc_n_heads * hp.enc_head_dim;
        let ffn = h * hp.enc_feedforward_mult;
        let conv_inner = h * hp.enc_conv_expansion;
        let conv_k = hp.enc_conv_kernel_size;
        let rel_pos_len = 2 * hp.enc_max_pos_emb + 1;
        let p = |s: &str| format!("enc.blocks.{i}.{s}");

        let norm_ff1 = LayerNorm::load(gguf, &p("norm_ff1.weight"), &p("norm_ff1.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let ff1_up = Linear::load(gguf, &p("ff1_up.weight"), Some(&p("ff1_up.bias")), h, ffn, device)?;
        let ff1_down = Linear::load(gguf, &p("ff1_down.weight"), Some(&p("ff1_down.bias")), ffn, h, device)?;

        let norm_attn = LayerNorm::load(gguf, &p("norm_attn.weight"), &p("norm_attn.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let attn_q = Linear::load(gguf, &p("attn_q.weight"), None, h, inner, device)?;
        let attn_kv = Linear::load(gguf, &p("attn_kv.weight"), None, h, 2 * inner, device)?;
        let attn_out = Linear::load(gguf, &p("attn_out.weight"), Some(&p("attn_out.bias")), inner, h, device)?;
        let rel_vec = gguf.load_f32(&p("attn_rel_pos_emb.weight"))?;
        let attn_rel_pos_emb = Tensor::<B, 2>::from_data(TensorData::new(rel_vec, [rel_pos_len, hp.enc_head_dim]), device);

        let norm_conv = LayerNorm::load(gguf, &p("norm_conv.weight"), &p("norm_conv.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let conv_pw1 = Linear::load(gguf, &p("conv_pointwise1.weight"), Some(&p("conv_pointwise1.bias")), h, 2 * conv_inner, device)?;
        let dw_vec = gguf.load_f32(&p("conv_depthwise.weight"))?;
        let conv_dw_w = Tensor::<B, 3>::from_data(TensorData::new(dw_vec, [conv_inner, 1, conv_k]), device);

        let bn_w = gguf.load_f32(&p("conv_bn.weight"))?;
        let bn_b = gguf.load_f32(&p("conv_bn.bias"))?;
        let bn_m = gguf.load_f32(&p("conv_bn.running_mean"))?;
        let bn_v = gguf.load_f32(&p("conv_bn.running_var"))?;
        let mut fs = Vec::with_capacity(conv_inner);
        let mut fb = Vec::with_capacity(conv_inner);
        for c in 0..conv_inner {
            let s = bn_w[c] / (bn_v[c] + BN_EPS).sqrt();
            fs.push(s);
            fb.push(bn_b[c] - bn_m[c] * s);
        }
        let conv_bn_scale = Tensor::<B, 3>::from_data(TensorData::new(fs, [1, conv_inner, 1]), device);
        let conv_bn_bias = Tensor::<B, 3>::from_data(TensorData::new(fb, [1, conv_inner, 1]), device);
        let conv_pw2 = Linear::load(gguf, &p("conv_pointwise2.weight"), Some(&p("conv_pointwise2.bias")), conv_inner, h, device)?;

        let norm_ff2 = LayerNorm::load(gguf, &p("norm_ff2.weight"), &p("norm_ff2.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let ff2_up = Linear::load(gguf, &p("ff2_up.weight"), Some(&p("ff2_up.bias")), h, ffn, device)?;
        let ff2_down = Linear::load(gguf, &p("ff2_down.weight"), Some(&p("ff2_down.bias")), ffn, h, device)?;
        let norm_post = LayerNorm::load(gguf, &p("norm_post.weight"), &p("norm_post.bias"), h, ENC_LAYER_NORM_EPS, device)?;

        Ok(Self {
            norm_ff1, ff1_up, ff1_down,
            norm_attn, attn_q, attn_kv, attn_out, attn_rel_pos_emb,
            norm_conv, conv_pw1, conv_dw_w, conv_bn_scale, conv_bn_bias, conv_pw2,
            norm_ff2, ff2_up, ff2_down, norm_post,
        })
    }

    fn forward(
        &self,
        x: Tensor<B, 2>,
        hp: &GraniteNarHParams,
        pos_rows: &Tensor<B, 1, Int>,
        pad_mask: &Tensor<B, 4>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        // FF1 macaron
        let y = self.ff1_down.forward_2d(silu(self.ff1_up.forward_2d(self.norm_ff1.forward_2d(x.clone()))));
        let x = x + y * 0.5;

        // Shaw block-local attention
        let [t_enc, d_model] = x.dims();
        let ctx = hp.enc_context_size;
        let n_heads = hp.enc_n_heads;
        let head_dim = hp.enc_head_dim;
        let inner_dim = n_heads * head_dim;
        let n_blocks = (t_enc + ctx - 1) / ctx;
        let t_pad = n_blocks * ctx;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let h = self.norm_attn.forward_2d(x.clone());
        let h = if t_pad > t_enc {
            Tensor::cat(vec![h, Tensor::<B, 2>::zeros([t_pad - t_enc, d_model], device)], 0)
        } else {
            h
        };
        let q = self.attn_q.forward_2d(h.clone()).reshape([n_blocks, ctx, n_heads, head_dim]).swap_dims(1, 2);
        let kv = self.attn_kv.forward_2d(h);
        let k = kv.clone().slice([0..t_pad, 0..inner_dim]).reshape([n_blocks, ctx, n_heads, head_dim]).swap_dims(1, 2);
        let v = kv.slice([0..t_pad, inner_dim..2 * inner_dim]).reshape([n_blocks, ctx, n_heads, head_dim]).swap_dims(1, 2);

        let kq = q.clone().mm(k.swap_dims(2, 3));
        let e_sub = self.attn_rel_pos_emb.clone().select(0, pos_rows.clone());
        let bd = q.mm(e_sub.transpose().unsqueeze_dim::<3>(0).unsqueeze_dim::<4>(0));
        let pos_attn = crate::fast_ops::shaw_rel_shift(bd, ctx);
        let scores = (kq + pos_attn) * scale + pad_mask.clone();
        let attn = softmax(scores, 3);
        let mut aout = attn.mm(v).swap_dims(1, 2).reshape([t_pad, inner_dim]);
        if t_pad > t_enc {
            aout = aout.slice([0..t_enc, 0..inner_dim]);
        }
        let x = x + self.attn_out.forward_2d(aout);

        // Conv module
        let conv_inner = hp.enc_hidden * hp.enc_conv_expansion;
        let padding = (hp.enc_conv_kernel_size - 1) / 2;
        let ch = self.conv_pw1.forward_2d(self.norm_conv.forward_2d(x.clone()));
        let ch = ch.clone().slice([0..t_enc, 0..conv_inner]) * sigmoid(ch.slice([0..t_enc, conv_inner..2 * conv_inner]));
        let ch = conv1d(
            ch.transpose().unsqueeze_dim::<3>(0),
            self.conv_dw_w.clone(),
            None,
            ConvOptions::new([1], [padding], [1], conv_inner),
        );
        let ch = silu(ch * self.conv_bn_scale.clone() + self.conv_bn_bias.clone());
        let ch = self.conv_pw2.forward_2d(ch.reshape([conv_inner, t_enc]).transpose());
        let x = x + ch;

        // FF2 macaron + post LN
        let y2 = self.ff2_down.forward_2d(silu(self.ff2_up.forward_2d(self.norm_ff2.forward_2d(x.clone()))));
        self.norm_post.forward_2d(x + y2 * 0.5)
    }
}

struct ProjBlock<B: Backend> {
    norm_attn: LayerNorm<B>,
    cross_q: Linear<B>,
    cross_k: Linear<B>,
    cross_v: Linear<B>,
    cross_o: Linear<B>,
    norm_ffn: LayerNorm<B>,
    ffn_fc1: Linear<B>,
    ffn_fc2: Linear<B>,
}

impl<B: Backend> ProjBlock<B> {
    fn load(gguf: &GgufFile, i: usize, hp: &GraniteNarHParams, device: &B::Device) -> Result<Self, SessionError> {
        let h = hp.prj_hidden;
        let im = h * hp.prj_mlp_ratio;
        let eps = hp.prj_layernorm_eps;
        let p = |s: &str| format!("prj.blocks.{i}.{s}");
        Ok(Self {
            norm_attn: LayerNorm::load(gguf, &p("norm_attn.weight"), &p("norm_attn.bias"), h, eps, device)?,
            cross_q: Linear::load(gguf, &p("cross_attn_q.weight"), Some(&p("cross_attn_q.bias")), h, h, device)?,
            cross_k: Linear::load(gguf, &p("cross_attn_k.weight"), Some(&p("cross_attn_k.bias")), h, h, device)?,
            cross_v: Linear::load(gguf, &p("cross_attn_v.weight"), Some(&p("cross_attn_v.bias")), h, h, device)?,
            cross_o: Linear::load(gguf, &p("cross_attn_o.weight"), Some(&p("cross_attn_o.bias")), h, h, device)?,
            norm_ffn: LayerNorm::load(gguf, &p("norm_ffn.weight"), &p("norm_ffn.bias"), h, eps, device)?,
            ffn_fc1: Linear::load(gguf, &p("ffn_fc1.weight"), Some(&p("ffn_fc1.bias")), h, im, device)?,
            ffn_fc2: Linear::load(gguf, &p("ffn_fc2.weight"), Some(&p("ffn_fc2.bias")), im, h, device)?,
        })
    }

    fn forward(&self, query: Tensor<B, 3>, kv: &Tensor<B, 3>, n_heads: usize) -> Tensor<B, 3> {
        let [nb, nq, h] = query.dims();
        let [_, nk, _] = kv.dims();
        let hd = h / n_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let qn = self.norm_attn.forward_3d(query.clone());
        let q = self.cross_q.forward_3d(qn).reshape([nb, nq, n_heads, hd]).swap_dims(1, 2);
        let k = self.cross_k.forward_3d(kv.clone()).reshape([nb, nk, n_heads, hd]).swap_dims(1, 2);
        let v = self.cross_v.forward_3d(kv.clone()).reshape([nb, nk, n_heads, hd]).swap_dims(1, 2);
        let scores = q.mm_scaled(k.swap_dims(2, 3), scale);
        let attn = softmax(scores, 3).mm(v).swap_dims(1, 2).reshape([nb, nq, h]);
        let query = query + self.cross_o.forward_3d(attn);

        let fn_in = self.norm_ffn.forward_3d(query.clone());
        let f_out = self.ffn_fc2.forward_3d(silu(self.ffn_fc1.forward_3d(fn_in)));
        query + f_out
    }
}

struct DecBlock<B: Backend> {
    norm_attn: RmsNorm<B>,
    norm_ffn: RmsNorm<B>,
    attn_q: Linear<B>,
    attn_k: Linear<B>,
    attn_v: Linear<B>,
    attn_o: Linear<B>,
    ffn_gate: Linear<B>,
    ffn_up: Linear<B>,
    ffn_down: Linear<B>,
}

impl<B: Backend> DecBlock<B> {
    fn load(gguf: &GgufFile, i: usize, hp: &GraniteNarHParams, device: &B::Device) -> Result<Self, SessionError> {
        let h = hp.dec_hidden;
        let q_out = hp.dec_n_heads * hp.dec_head_dim;
        let kv_out = hp.dec_n_kv_heads * hp.dec_head_dim;
        let im = hp.dec_intermediate;
        let eps = hp.dec_rms_norm_eps;
        let p = |s: &str| format!("dec.blocks.{i}.{s}");
        Ok(Self {
            norm_attn: RmsNorm::load(gguf, &p("norm_attn.weight"), h, eps, device)?,
            norm_ffn: RmsNorm::load(gguf, &p("norm_ffn.weight"), h, eps, device)?,
            attn_q: Linear::load(gguf, &p("attn.q.weight"), None, h, q_out, device)?,
            attn_k: Linear::load(gguf, &p("attn.k.weight"), None, h, kv_out, device)?,
            attn_v: Linear::load(gguf, &p("attn.v.weight"), None, h, kv_out, device)?,
            attn_o: Linear::load(gguf, &p("attn.o.weight"), None, q_out, h, device)?,
            ffn_gate: Linear::load(gguf, &p("ffn.gate.weight"), None, h, im, device)?,
            ffn_up: Linear::load(gguf, &p("ffn.up.weight"), None, h, im, device)?,
            ffn_down: Linear::load(gguf, &p("ffn.down.weight"), None, im, h, device)?,
        })
    }

    fn forward_bidi(&self, x: Tensor<B, 2>, hp: &GraniteNarHParams, cos: &Tensor<B, 3>, sin: &Tensor<B, 3>) -> Tensor<B, 2> {
        let [t_len, _] = x.dims();
        let nh = hp.dec_n_heads;
        let nkv = hp.dec_n_kv_heads;
        let hd = hp.dec_head_dim;
        let n_rep = nh / nkv;

        let xn = self.norm_attn.forward(x.clone());
        let q = self.attn_q.forward_2d(xn.clone()).reshape([t_len, nh, hd]).swap_dims(0, 1);
        let k = self.attn_k.forward_2d(xn.clone()).reshape([t_len, nkv, hd]).swap_dims(0, 1);
        let v = self.attn_v.forward_2d(xn).reshape([t_len, nkv, hd]).swap_dims(0, 1);

        let q = apply_rope_neox(q, cos, sin);
        let k = apply_rope_neox(k, cos, sin);

        let k = repeat_kv(k, n_rep);
        let v = repeat_kv(v, n_rep);

        let scores = q.mm(k.swap_dims(1, 2)) * hp.dec_attention_multiplier;
        let attn = softmax(scores, 2).mm(v).swap_dims(0, 1).reshape([t_len, nh * hd]);
        let x = x + self.attn_o.forward_2d(attn) * hp.dec_residual_multiplier;

        let fn_in = self.norm_ffn.forward(x.clone());
        let ff = silu(self.ffn_gate.forward_2d(fn_in.clone())) * self.ffn_up.forward_2d(fn_in);
        x + self.ffn_down.forward_2d(ff) * hp.dec_residual_multiplier
    }
}

fn precompute_rope_neox<B: Backend>(t_len: usize, head_dim: usize, theta: f32, device: &B::Device) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(t_len * half);
    let mut sin_v = Vec::with_capacity(t_len * half);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / (theta as f64).powf((2 * i) as f64 / head_dim as f64))
        .collect();
    for pos in 0..t_len {
        for &f in &inv_freq {
            let ang = pos as f64 * f;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    let cos = Tensor::<B, 3>::from_data(TensorData::new(cos_v, [1, t_len, half]), device);
    let sin = Tensor::<B, 3>::from_data(TensorData::new(sin_v, [1, t_len, half]), device);
    (cos, sin)
}

fn apply_rope_neox<B: Backend>(x: Tensor<B, 3>, cos: &Tensor<B, 3>, sin: &Tensor<B, 3>) -> Tensor<B, 3> {
    let [nh, t_len, hd] = x.dims();
    let half = hd / 2;
    let x1 = x.clone().slice([0..nh, 0..t_len, 0..half]);
    let x2 = x.slice([0..nh, 0..t_len, half..hd]);
    let y1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let y2 = x2 * cos.clone() + x1 * sin.clone();
    Tensor::cat(vec![y1, y2], 2)
}

fn repeat_kv<B: Backend>(x: Tensor<B, 3>, n_rep: usize) -> Tensor<B, 3> {
    if n_rep == 1 {
        return x;
    }
    let [nkv, t_len, hd] = x.dims();
    x.unsqueeze_dim::<4>(1)
        .repeat_dim(1, n_rep)
        .reshape([nkv * n_rep, t_len, hd])
}

pub fn add_insertion_slots(hyp_ids: &[i32], eos_id: i32) -> Vec<i32> {
    let n = hyp_ids.len();
    let total_len = (2 * n + 1).max(8);
    let mut out = vec![eos_id; total_len];
    for (i, &id) in hyp_ids.iter().enumerate() {
        out[2 * i + 1] = id;
    }
    out
}

pub fn collapse_drop_eos(row_ids: &[i32], eos_id: i32) -> Vec<i32> {
    let mut out = Vec::new();
    let mut prev: i32 = -1;
    for &best in row_ids {
        if best == eos_id {
            prev = best;
            continue;
        }
        if best == prev {
            continue;
        }
        out.push(best);
        prev = best;
    }
    out
}

pub fn collapse_bpe_window_ids(window_ids: &[i32], window_mass: &[f32], blank_id: i32) -> Vec<i32> {
    let shift = if blank_id == 0 { 1 } else { 0 };
    let mut out = Vec::new();
    let mut prev: i32 = -1;
    for (&wid, &mass) in window_ids.iter().zip(window_mass.iter()) {
        let id = if mass <= 1e-9 { blank_id } else { wid };
        if id != blank_id && id != prev {
            out.push(id - shift);
        }
        prev = id;
    }
    out
}

pub struct GraniteNar<B: Backend> {
    hparams: GraniteNarHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    enc_input_linear: Linear<B>,
    enc_ctc_proj: Linear<B>,
    enc_ctc_bypass: Linear<B>,
    enc_ctc_bpe: Option<Linear<B>>,
    enc_blocks: Vec<EncBlock<B>>,
    prj_layer_norms: Vec<LayerNorm<B>>,
    prj_layer_proj: Linear<B>,
    prj_out_norm: LayerNorm<B>,
    prj_out_linear: Linear<B>,
    prj_query: Tensor<B, 3>,
    prj_window_pos: Tensor<B, 3>,
    prj_blocks: Vec<ProjBlock<B>>,
    /// Tied token embedding + LM head.
    dec_lm: crate::fast_linear::LmEmbed<B>,
    dec_blocks: Vec<DecBlock<B>>,
    dec_final_norm: RmsNorm<B>,
    device: B::Device,
}

impl<B: Backend> GraniteNar<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = GraniteNarHParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;

        let mut cfg = MelConfig::default();
        cfg.sample_rate = hp.fe_sample_rate;
        cfg.num_mels = hp.fe_num_mels;
        cfg.n_fft = hp.fe_n_fft;
        cfg.win_length = hp.fe_win_length;
        cfg.hop_length = hp.fe_hop_length;
        cfg.pre_emphasis = 0.0;
        cfg.f_min = 0.0;
        cfg.f_max = hp.fe_sample_rate as f32 / 2.0;
        cfg.pad_mode = match hp.fe_pad_mode.as_str() {
            "constant" => PadMode::Constant,
            "none" => PadMode::None,
            _ => PadMode::Reflect,
        };
        cfg.window_type = if hp.fe_window == "hann_periodic" {
            WindowType::HannPeriodic
        } else {
            WindowType::HannSymmetric
        };
        cfg.normalize = match hp.fe_normalize.as_str() {
            "per_utterance" => NormalizeMode::PerUtterance,
            "per_feature" => NormalizeMode::PerFeature,
            _ => NormalizeMode::None,
        };
        if let Ok(fb) = gguf.load_f32("frontend.mel_filterbank") {
            cfg.filterbank = fb;
        }
        let mel = MelFrontend::new(cfg);

        let enc_input_linear = Linear::load(gguf, "enc.input_linear.weight", Some("enc.input_linear.bias"), hp.enc_input_dim, hp.enc_hidden, device)?;
        let enc_ctc_proj = Linear::load(gguf, "enc.ctc_proj.weight", Some("enc.ctc_proj.bias"), hp.enc_hidden, hp.enc_output_dim, device)?;
        let enc_ctc_bypass = Linear::load(gguf, "enc.ctc_bypass.weight", Some("enc.ctc_bypass.bias"), hp.enc_output_dim, hp.enc_hidden, device)?;
        let enc_ctc_bpe = if hp.enc_bpe_output_dim > 0 {
            Some(Linear::load(gguf, "enc.ctc_bpe.weight", Some("enc.ctc_bpe.bias"), hp.enc_hidden, hp.enc_bpe_output_dim, device)?)
        } else {
            None
        };
        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock::load(gguf, i, &hp, device)?);
        }

        let mut prj_layer_norms = Vec::with_capacity(hp.prj_num_encoder_layers);
        for j in 0..hp.prj_num_encoder_layers {
            prj_layer_norms.push(LayerNorm::load(
                gguf,
                &format!("prj.layer_norms.{j}.weight"),
                &format!("prj.layer_norms.{j}.bias"),
                hp.prj_encoder_dim,
                hp.prj_layernorm_eps,
                device,
            )?);
        }
        let prj_kv_in = hp.prj_num_encoder_layers * hp.prj_encoder_dim;
        let prj_layer_proj = Linear::load(gguf, "prj.layer_projector.weight", Some("prj.layer_projector.bias"), prj_kv_in, hp.prj_hidden, device)?;
        let prj_out_norm = LayerNorm::load(gguf, "prj.out_norm.weight", "prj.out_norm.bias", hp.prj_hidden, hp.prj_layernorm_eps, device)?;
        let prj_out_linear = Linear::load(gguf, "prj.out_linear.weight", Some("prj.out_linear.bias"), hp.prj_hidden, hp.prj_llm_dim, device)?;
        let n_query = hp.prj_block_size / hp.prj_downsample_rate;
        let prj_query = Tensor::<B, 3>::from_data(TensorData::new(gguf.load_f32("prj.query")?, [1, n_query, hp.prj_hidden]), device);
        let prj_window_pos = Tensor::<B, 3>::from_data(TensorData::new(gguf.load_f32("prj.window_positions")?, [1, hp.prj_block_size, hp.prj_hidden]), device);
        let mut prj_blocks = Vec::with_capacity(hp.prj_n_layers);
        for i in 0..hp.prj_n_layers {
            prj_blocks.push(ProjBlock::load(gguf, i, &hp, device)?);
        }

        let dec_lm = crate::fast_linear::LmEmbed::load(gguf, "dec.token_embd.weight", None, hp.dec_hidden, hp.dec_vocab_size, device)?;
        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(DecBlock::load(gguf, i, &hp, device)?);
        }
        let dec_final_norm = RmsNorm::load(gguf, "dec.output_norm.weight", hp.dec_hidden, hp.dec_rms_norm_eps, device)?;

        Ok(Self {
            hparams: hp,
            tok,
            mel,
            enc_input_linear,
            enc_ctc_proj,
            enc_ctc_bypass,
            enc_ctc_bpe,
            enc_blocks,
            prj_layer_norms,
            prj_layer_proj,
            prj_out_norm,
            prj_out_linear,
            prj_query,
            prj_window_pos,
            prj_blocks,
            dec_lm,
            dec_blocks,
            dec_final_norm,
            device: device.clone(),
        })
    }
}

impl<B: Backend> GraniteNar<B> {
    /// Editor logits `[n_slots, vocab]` over the slotted initial hypothesis
    /// (`None` when the BPE-CTC head hypothesizes nothing). Greedy rows
    /// collapse like CTC with EOS as the blank.
    fn edit_logits(&self, audio: &[f32]) -> Result<Option<Tensor<B, 2>>, SessionError> {
        let hp = &self.hparams;
        let mel_res = self.mel.compute(audio, None);
        let n_mels = mel_res.n_mels;
        let n_frames = mel_res.n_frames & !1;
        let t_enc = n_frames / 2;
        if t_enc == 0 {
            return Err(SessionError::Other("granite_nar: audio too short".into()));
        }
        let mut mel_stacked = vec![0.0f32; t_enc * 2 * n_mels];
        for t in 0..t_enc {
            let dst = &mut mel_stacked[t * 2 * n_mels..(t + 1) * 2 * n_mels];
            for m in 0..n_mels {
                dst[m] = mel_res.mel[m * mel_res.n_frames + 2 * t];
                dst[m + n_mels] = mel_res.mel[m * mel_res.n_frames + 2 * t + 1];
            }
        }

        // Encoder
        let pos_rows = Tensor::<B, 1, Int>::from_data(
            TensorData::new(precompute_pos_rows(hp.enc_context_size, hp.enc_max_pos_emb), [2 * hp.enc_context_size - 1]),
            &self.device,
        );
        let n_blocks = (t_enc + hp.enc_context_size - 1) / hp.enc_context_size;
        let pad_mask = Tensor::<B, 4>::from_data(
            TensorData::new(precompute_pad_mask(hp.enc_context_size, t_enc), [n_blocks, 1, hp.enc_context_size, hp.enc_context_size]),
            &self.device,
        );

        let mut x = self.enc_input_linear.forward_2d(Tensor::<B, 2>::from_data(
            TensorData::new(mel_stacked, [t_enc, hp.enc_input_dim]),
            &self.device,
        ));

        let capture_idx: Vec<usize> = hp
            .enc_layer_indices
            .iter()
            .map(|&idx| if idx < 0 { hp.enc_n_layers - 1 } else { (idx as usize).saturating_sub(1).min(hp.enc_n_layers - 1) })
            .collect();
        let mut captures: Vec<Option<Tensor<B, 2>>> = vec![None; capture_idx.len()];
        let mut mid_blank_probs: Option<Vec<f32>> = None;

        for (i, blk) in self.enc_blocks.iter().enumerate() {
            x = blk.forward(x, hp, &pos_rows, &pad_mask, &self.device);
            if i + 1 == hp.enc_self_cond_layer {
                let cl = self.enc_ctc_proj.forward_2d(x.clone());
                let cs = softmax(cl, 1);
                let bp: Vec<f32> = cs.clone().slice([0..t_enc, 0..1]).reshape([t_enc]).to_data().to_vec().unwrap_or_default();
                mid_blank_probs = Some(bp);
                x = x + self.enc_ctc_bypass.forward_2d(cs);
            }
            for (k, &ci) in capture_idx.iter().enumerate() {
                if ci == i {
                    captures[k] = Some(x.clone());
                }
            }
        }

        // Pooled BPE-CTC initial hypothesis
        let mut hyp_ids = Vec::new();
        if let (Some(bpe_head), Some(blank_p)) = (&self.enc_ctc_bpe, &mid_blank_probs) {
            let p = hp.enc_bpe_pool_window.max(1);
            let n_win = (t_enc + p - 1) / p;
            let h_vec: Vec<f32> = x.to_data().to_vec().map_err(|e| SessionError::Other(format!("{e:?}")))?;
            let d = hp.enc_hidden;
            let mut pooled = vec![0.0f32; n_win * d];
            let mut masses = vec![0.0f32; n_win];
            for w in 0..n_win {
                let f0 = w * p;
                let f1 = (f0 + p).min(t_enc);
                let mut mass = 0.0f32;
                for f in f0..f1 {
                    mass += 1.0 - blank_p[f];
                }
                masses[w] = mass;
                if mass > 1e-9 {
                    let dst = &mut pooled[w * d..(w + 1) * d];
                    for f in f0..f1 {
                        let wt = (1.0 - blank_p[f]) / mass;
                        let src = &h_vec[f * d..(f + 1) * d];
                        for j in 0..d {
                            dst[j] += wt * src[j];
                        }
                    }
                }
            }
            let pooled_t = Tensor::<B, 2>::from_data(TensorData::new(pooled, [n_win, d]), &self.device);
            let logits = bpe_head.forward_2d(pooled_t);
            let win_ids_i64: Vec<i64> = logits.argmax(1).reshape([n_win]).to_data().to_vec().unwrap_or_default();
            let win_ids: Vec<i32> = win_ids_i64.into_iter().map(|v| v as i32).collect();
            hyp_ids = collapse_bpe_window_ids(&win_ids, &masses, hp.enc_bpe_blank_id);
        }

        if hyp_ids.is_empty() {
            return Ok(None);
        }

        // Projector
        let mut normed_parts = Vec::with_capacity(captures.len());
        for (j, cap) in captures.into_iter().enumerate() {
            let c = cap.ok_or_else(|| SessionError::Other("granite_nar: missing encoder capture".into()))?;
            normed_parts.push(self.prj_layer_norms[j].forward_2d(c));
        }
        let cat = Tensor::cat(normed_parts, 1);
        let proj_lp = gelu(self.prj_layer_proj.forward_2d(cat));
        let nb = (t_enc + hp.prj_block_size - 1) / hp.prj_block_size;
        let t_pad = nb * hp.prj_block_size;
        let full = if t_pad > t_enc {
            Tensor::cat(vec![proj_lp, Tensor::<B, 2>::zeros([t_pad - t_enc, hp.prj_hidden], &self.device)], 0)
        } else {
            proj_lp
        };
        let windowed = full.reshape([nb, hp.prj_block_size, hp.prj_hidden]);
        let kv = windowed.clone() + self.prj_window_pos.clone();
        let n_query = hp.prj_block_size / hp.prj_downsample_rate;
        let mean_pool = windowed
            .reshape([nb, n_query, hp.prj_downsample_rate, hp.prj_hidden])
            .mean_dim(2)
            .reshape([nb, n_query, hp.prj_hidden]);
        let mut query = mean_pool + self.prj_query.clone();
        for blk in &self.prj_blocks {
            query = blk.forward(query, &kv, hp.prj_n_heads);
        }
        let onorm = self.prj_out_norm.forward_3d(query).reshape([nb * n_query, hp.prj_hidden]);
        let proj_out = self.prj_out_linear.forward_2d(onorm);
        let n_audio = (t_enc / hp.prj_downsample_rate).min(nb * n_query);
        let mut audio_in = proj_out.slice([0..n_audio, 0..hp.prj_llm_dim]);
        if hp.scale_projected_embeddings && hp.dec_embedding_multiplier != 0.0 {
            audio_in = audio_in / hp.dec_embedding_multiplier;
        }

        // Bidirectional Granite-4 editor
        let text_ids = add_insertion_slots(&hyp_ids, hp.dec_eos_id);
        let n_text = text_ids.len();
        let t_total = n_audio + n_text;
        if t_total > hp.dec_max_pos_emb {
            return Err(SessionError::Other(format!(
                "granite_nar: sequence length {t_total} exceeds max_position_embeddings {}",
                hp.dec_max_pos_emb
            )));
        }
        let text_emb = self.dec_lm.embed(&text_ids, &self.device);
        let mut dx = Tensor::cat(vec![audio_in, text_emb], 0) * hp.dec_embedding_multiplier;
        let (cos, sin) = precompute_rope_neox(t_total, hp.dec_head_dim, hp.dec_rope_theta, &self.device);
        for blk in &self.dec_blocks {
            dx = blk.forward_bidi(dx, hp, &cos, &sin);
        }
        let dx = self.dec_final_norm.forward(dx);
        let text_x = dx.slice([n_audio..t_total, 0..hp.dec_hidden]);
        Ok(Some(self.dec_lm.logits(text_x)))
    }

    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<B>)> {
        let mut out = vec![("enc.input_linear.weight".to_string(), &mut self.enc_input_linear.w)];
        for (i, b) in self.enc_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            out.push((p("ff1_up"), &mut b.ff1_up.w));
            out.push((p("ff1_down"), &mut b.ff1_down.w));
            out.push((p("attn_q"), &mut b.attn_q.w));
            out.push((p("attn_kv"), &mut b.attn_kv.w));
            out.push((p("attn_out"), &mut b.attn_out.w));
            out.push((p("conv_pointwise1"), &mut b.conv_pw1.w));
            out.push((p("conv_pointwise2"), &mut b.conv_pw2.w));
            out.push((p("ff2_up"), &mut b.ff2_up.w));
            out.push((p("ff2_down"), &mut b.ff2_down.w));
        }
        out.push(("prj.layer_projector.weight".to_string(), &mut self.prj_layer_proj.w));
        for (i, b) in self.prj_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("prj.blocks.{i}.{s}.weight");
            out.push((p("cross_attn_q"), &mut b.cross_q.w));
            out.push((p("cross_attn_k"), &mut b.cross_k.w));
            out.push((p("cross_attn_v"), &mut b.cross_v.w));
            out.push((p("cross_attn_o"), &mut b.cross_o.w));
            out.push((p("ffn_fc1"), &mut b.ffn_fc1.w));
            out.push((p("ffn_fc2"), &mut b.ffn_fc2.w));
        }
        out.push(("prj.out_linear.weight".to_string(), &mut self.prj_out_linear.w));
        for (i, b) in self.dec_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("dec.blocks.{i}.{s}.weight");
            out.push((p("attn.q"), &mut b.attn_q.w));
            out.push((p("attn.k"), &mut b.attn_k.w));
            out.push((p("attn.v"), &mut b.attn_v.w));
            out.push((p("attn.o"), &mut b.attn_o.w));
            out.push((p("ffn.gate"), &mut b.ffn_gate.w));
            out.push((p("ffn.up"), &mut b.ffn_up.w));
            out.push((p("ffn.down"), &mut b.ffn_down.w));
        }
        out
    }
}

/// LoRA training of the editor (and projector / encoder below it): CTC
/// over the editor rows with EOS as the blank, as its greedy output
/// collapses. The initial hypothesis (an argmax) is not differentiated.
pub(crate) struct GraniteNarTrainer {
    m: GraniteNar<crate::qlora::Ad>,
}

impl GraniteNarTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(GraniteNarTrainer { m: GraniteNar::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for GraniteNarTrainer {
    fn linears(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<crate::qlora::Ad>)> {
        self.m.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        let targets = m.tok.encode(text.trim())?;
        if targets.is_empty() {
            return Err(SessionError::Other("granite_nar: empty training transcript".into()));
        }
        let logits = m.edit_logits(audio)?.ok_or_else(|| SessionError::Other("granite_nar: the CTC head hypothesizes nothing for this clip".into()))?;
        crate::lora_train::ctc_loss(logits, &targets, m.hparams.dec_eos_id, &m.device)
    }
}

fn precompute_pos_rows(ctx: usize, max_pos: usize) -> Vec<i64> {
    let n = 2 * ctx - 1;
    let c = ctx as i64;
    let mp = max_pos as i64;
    (0..n).map(|i| (c - 1 - i as i64).clamp(-c, c) + mp).collect()
}

fn precompute_pad_mask(ctx: usize, t_len: usize) -> Vec<f32> {
    let n_blocks = (t_len + ctx - 1) / ctx;
    let per_blk = ctx * ctx;
    let mut mask = vec![0.0f32; per_blk * n_blocks];
    let rem = t_len % ctx;
    if rem > 0 {
        let base = (n_blocks - 1) * per_blk;
        for q in 0..ctx {
            for k in rem..ctx {
                mask[base + q * ctx + k] = -1e30;
            }
        }
    }
    mask
}

impl<B: Backend> Session for GraniteNar<B> {
    fn arch(&self) -> &'static str {
        "granite_nar"
    }

    fn supports(&self, feature: Feature) -> bool {
        let _ = feature;
        false
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if matches!(params.timestamps, TimestampKind::Segment | TimestampKind::Word | TimestampKind::Token) {
            return Err(SessionError::Unsupported("granite_nar does not support timestamps".into()));
        }
        if audio.is_empty() {
            return Err(SessionError::Other("granite_nar: empty audio".into()));
        }

        let t0 = Instant::now();
        let hp = &self.hparams;
        let clip_secs = audio.len() as f64 / hp.fe_sample_rate.max(1) as f64;
        let Some(logits) = self.edit_logits(audio)? else {
            let mut tr = Transcript::new(String::new());
            tr.decode_secs = t0.elapsed().as_secs_f64();
            return Ok(tr);
        };
        if params.aborted() {
            return Err(SessionError::aborted_empty());
        }
        let n_text = logits.dims()[0];
        let row_ids_i64: Vec<i64> = logits.argmax(1).reshape([n_text]).to_data().to_vec().unwrap_or_default();
        let row_ids: Vec<i32> = row_ids_i64.into_iter().map(|v| v as i32).collect();
        let final_ids = collapse_drop_eos(&row_ids, hp.dec_eos_id);
        let text = self.tok.decode(&final_ids).trim().to_string();

        let elapsed = t0.elapsed().as_secs_f64();
        let mut tr = Transcript::new(text.clone());
        if !text.is_empty() {
            tr.segments.push(Segment {
                start: 0.0,
                end: clip_secs,
                text,
                words: Vec::new(),
                speaker: None,
            });
        }
        tr.decode_secs = elapsed;
        tr.tokens_per_second = if elapsed > 0.0 { final_ids.len() as f64 / elapsed } else { 0.0 };
        Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_insertion_slots() {
        assert_eq!(add_insertion_slots(&[10, 20], 99), vec![99, 10, 99, 20, 99, 99, 99, 99]);
        assert_eq!(add_insertion_slots(&[1, 2, 3, 4], 0), vec![0, 1, 0, 2, 0, 3, 0, 4, 0]);
    }

    #[test]
    fn test_collapse_drop_eos() {
        assert_eq!(collapse_drop_eos(&[99, 10, 10, 99, 10, 20, 20, 99], 99), vec![10, 10, 20]);
    }

    #[test]
    fn test_collapse_bpe_window_ids() {
        // blank_id=0 shifts non-blank ids down by 1
        assert_eq!(collapse_bpe_window_ids(&[5, 5, 0, 5, 8], &[0.5, 0.5, 0.5, 0.5, 0.0], 0), vec![4, 4]);
        // blank_id=100257 keeps ids as-is
        assert_eq!(collapse_bpe_window_ids(&[5, 5, 100257, 5], &[0.5, 0.5, 0.5, 0.5], 100257), vec![5, 5]);
    }
}
