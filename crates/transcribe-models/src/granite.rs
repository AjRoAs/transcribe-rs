//! IBM Granite Speech AR family (port of `src/arch/granite/`).
//!
//! Covers `granite-4.0-1b-speech`, `granite-speech-4.1-2b`, and
//! `granite-speech-4.1-2b-plus`: Conformer encoder (Shaw block-local
//! attention, GLU conv + fused BN, self-conditioned CTC bypass,
//! optional `cat_hidden_layers` concat) + BLIP-2 Q-Former projector +
//! Granite-4 causal LM with KV cache.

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
    Feature, RunParams, Segment, Session, SessionError, Task, TimestampKind, Transcript, Word,
};
use transcribe_core::tokenizer::Tokenizer;

const ENC_LAYER_NORM_EPS: f32 = 1e-5;
const BN_EPS: f32 = 1e-5;
const DEFAULT_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone)]
pub struct GraniteHParams {
    pub variant: String,
    pub enc_n_layers: usize,
    pub enc_hidden: usize,
    pub enc_n_heads: usize,
    pub enc_head_dim: usize,
    pub enc_input_dim: usize,
    pub enc_output_dim: usize,
    pub enc_feedforward_mult: usize,
    pub enc_conv_kernel_size: usize,
    pub enc_conv_expansion: usize,
    pub enc_max_pos_emb: usize,
    pub enc_context_size: usize,
    pub enc_cat_hidden_layers: Vec<usize>,

    pub prj_n_layers: usize,
    pub prj_hidden: usize,
    pub prj_intermediate: usize,
    pub prj_n_heads: usize,
    pub prj_encoder_hidden_size: usize,
    pub prj_layer_norm_eps: f32,

    pub dec_n_layers: usize,
    pub dec_hidden: usize,
    pub dec_intermediate: usize,
    pub dec_n_heads: usize,
    pub dec_n_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_rms_norm_eps: f32,
    pub dec_rope_theta: f32,
    pub dec_max_position_embeddings: usize,
    pub dec_tie_word_embeddings: bool,
    pub dec_vocab_size: usize,
    pub dec_embedding_multiplier: f32,
    pub dec_logits_scaling: f32,
    pub dec_attention_multiplier: f32,
    pub dec_residual_multiplier: f32,

    pub audio_token_id: i32,
    pub downsample_rate: usize,
    pub window_size: usize,

    pub fe_sample_rate: usize,
    pub fe_num_mels: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_window: String,
    pub fe_normalize: String,
    pub fe_pad_mode: String,

    pub cap_word_timestamps: bool,
    pub cap_diarization: bool,
    pub chat_template: String,
}

impl GraniteHParams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Other(format!("granite: missing {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Other(format!("granite: missing {k}")))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.get_str(k)
                .map(|s| s.to_string())
                .ok_or_else(|| SessionError::Other(format!("granite: missing {k}")))
        };

        let enc_cat_hidden_layers: Vec<usize> = gguf
            .get_uint_array("stt.granite.encoder.cat_hidden_layers")
            .unwrap_or_default()
            .into_iter()
            .map(|v| v as usize)
            .collect();

        Ok(GraniteHParams {
            variant: gguf.get_str("stt.variant").unwrap_or("").to_string(),
            enc_n_layers: req_u32("stt.granite.encoder.n_layers")?,
            enc_hidden: req_u32("stt.granite.encoder.hidden")?,
            enc_n_heads: req_u32("stt.granite.encoder.n_heads")?,
            enc_head_dim: req_u32("stt.granite.encoder.head_dim")?,
            enc_input_dim: req_u32("stt.granite.encoder.input_dim")?,
            enc_output_dim: req_u32("stt.granite.encoder.output_dim")?,
            enc_feedforward_mult: req_u32("stt.granite.encoder.feedforward_mult")?,
            enc_conv_kernel_size: req_u32("stt.granite.encoder.conv_kernel_size")?,
            enc_conv_expansion: req_u32("stt.granite.encoder.conv_expansion")?,
            enc_max_pos_emb: req_u32("stt.granite.encoder.max_pos_emb")?,
            enc_context_size: req_u32("stt.granite.encoder.context_size")?,
            enc_cat_hidden_layers,

            prj_n_layers: req_u32("stt.granite.projector.n_layers")?,
            prj_hidden: req_u32("stt.granite.projector.hidden")?,
            prj_intermediate: req_u32("stt.granite.projector.intermediate")?,
            prj_n_heads: req_u32("stt.granite.projector.n_heads")?,
            prj_encoder_hidden_size: req_u32("stt.granite.projector.encoder_hidden_size")?,
            prj_layer_norm_eps: req_f32("stt.granite.projector.layer_norm_eps")?,

            dec_n_layers: req_u32("stt.granite.decoder.n_layers")?,
            dec_hidden: req_u32("stt.granite.decoder.hidden_size")?,
            dec_intermediate: req_u32("stt.granite.decoder.intermediate_size")?,
            dec_n_heads: req_u32("stt.granite.decoder.n_heads")?,
            dec_n_kv_heads: req_u32("stt.granite.decoder.n_kv_heads")?,
            dec_head_dim: req_u32("stt.granite.decoder.head_dim")?,
            dec_rms_norm_eps: req_f32("stt.granite.decoder.rms_norm_eps")?,
            dec_rope_theta: req_f32("stt.granite.decoder.rope_theta")?,
            dec_max_position_embeddings: req_u32("stt.granite.decoder.max_position_embeddings")?,
            dec_tie_word_embeddings: gguf.get_bool("stt.granite.decoder.tie_word_embeddings").unwrap_or(false),
            dec_vocab_size: req_u32("stt.granite.decoder.vocab_size")?,
            dec_embedding_multiplier: req_f32("stt.granite.decoder.embedding_multiplier")?,
            dec_logits_scaling: req_f32("stt.granite.decoder.logits_scaling")?,
            dec_attention_multiplier: req_f32("stt.granite.decoder.attention_multiplier")?,
            dec_residual_multiplier: req_f32("stt.granite.decoder.residual_multiplier")?,

            audio_token_id: req_u32("stt.granite.audio_token_id")? as i32,
            downsample_rate: req_u32("stt.granite.downsample_rate")?,
            window_size: req_u32("stt.granite.window_size")?,

            fe_sample_rate: req_u32("stt.frontend.sample_rate")?,
            fe_num_mels: req_u32("stt.frontend.num_mels")?,
            fe_n_fft: req_u32("stt.frontend.n_fft")?,
            fe_win_length: req_u32("stt.frontend.win_length")?,
            fe_hop_length: req_u32("stt.frontend.hop_length")?,
            fe_window: req_str("stt.frontend.window")?,
            fe_normalize: req_str("stt.frontend.normalize")?,
            fe_pad_mode: gguf.get_str("stt.frontend.pad_mode").unwrap_or("reflect").to_string(),

            cap_word_timestamps: gguf.get_bool("stt.capability.word_timestamps").unwrap_or(false),
            cap_diarization: gguf.get_bool("stt.capability.diarization").unwrap_or(false),
            chat_template: gguf.get_str("tokenizer.chat_template").unwrap_or("").to_string(),
        })
    }
}

struct Linear<B: Backend> {
    w_t: Tensor<B, 2>,
    b: Option<Tensor<B, 1>>,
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
        let w_vec = gguf.load_f32(w_name)?;
        if w_vec.len() != out_dim * in_dim {
            return Err(SessionError::Other(format!(
                "{w_name}: expected {} elems [{out_dim}, {in_dim}], got {}",
                out_dim * in_dim,
                w_vec.len()
            )));
        }
        let w_t = crate::tensor_from_row_major_t(&w_vec, out_dim, in_dim, device);
        let b = match b_name {
            Some(bn) => {
                let b_vec = gguf.load_f32(bn)?;
                Some(Tensor::<B, 1>::from_data(TensorData::new(b_vec, [out_dim]), device))
            }
            None => None,
        };
        Ok(Self { w_t, b })
    }

    fn forward_2d(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let y = x.mm(self.w_t.clone());
        match &self.b {
            Some(b) => y + b.clone().unsqueeze_dim::<2>(0),
            None => y,
        }
    }

    fn forward_3d(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, s, d] = x.dims();
        let [_, out_d] = self.w_t.dims();
        self.forward_2d(x.reshape([b * s, d])).reshape([b, s, out_d])
    }
}

struct LayerNorm<B: Backend> {
    w: Tensor<B, 1>,
    b: Tensor<B, 1>,
    eps: f32,
}

impl<B: Backend> LayerNorm<B> {
    fn load(gguf: &GgufFile, w_name: &str, b_name: &str, dim: usize, eps: f32, device: &B::Device) -> Result<Self, SessionError> {
        Ok(Self {
            w: Tensor::<B, 1>::from_data(TensorData::new(gguf.load_f32(w_name)?, [dim]), device),
            b: Tensor::<B, 1>::from_data(TensorData::new(gguf.load_f32(b_name)?, [dim]), device),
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
        Ok(Self {
            w: Tensor::<B, 1>::from_data(TensorData::new(gguf.load_f32(name)?, [dim]), device),
            eps,
        })
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let ms = x.clone().powf_scalar(2.0).mean_dim(1);
        (x / (ms + self.eps).sqrt()) * self.w.clone().unsqueeze_dim::<2>(0)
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
    fn load(gguf: &GgufFile, i: usize, hp: &GraniteHParams, device: &B::Device) -> Result<Self, SessionError> {
        let h = hp.enc_hidden;
        let inner = hp.enc_n_heads * hp.enc_head_dim;
        let ffn = h * hp.enc_feedforward_mult;
        let conv_inner = h * hp.enc_conv_expansion;
        let conv_k = hp.enc_conv_kernel_size;
        let rel_pos_len = 2 * hp.enc_max_pos_emb + 1;
        let p = |s: &str| format!("enc.blocks.{i}.{s}");

        let norm_ff1 = LayerNorm::load(gguf, &p("norm_ff1.weight"), &p("norm_ff1.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let ff1_up = Linear::load(gguf, &p("ff1.up.weight"), Some(&p("ff1.up.bias")), h, ffn, device)?;
        let ff1_down = Linear::load(gguf, &p("ff1.down.weight"), Some(&p("ff1.down.bias")), ffn, h, device)?;

        let norm_attn = LayerNorm::load(gguf, &p("norm_attn.weight"), &p("norm_attn.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let attn_q = Linear::load(gguf, &p("attn.q.weight"), None, h, inner, device)?;
        let attn_kv = Linear::load(gguf, &p("attn.kv.weight"), None, h, 2 * inner, device)?;
        let attn_out = Linear::load(gguf, &p("attn.out.weight"), Some(&p("attn.out.bias")), inner, h, device)?;
        let attn_rel_pos_emb = Tensor::<B, 2>::from_data(
            TensorData::new(gguf.load_f32(&p("attn.rel_pos_emb.weight"))?, [rel_pos_len, hp.enc_head_dim]),
            device,
        );

        let norm_conv = LayerNorm::load(gguf, &p("norm_conv.weight"), &p("norm_conv.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let conv_pw1 = Linear::load(gguf, &p("conv.pointwise1.weight"), Some(&p("conv.pointwise1.bias")), h, 2 * conv_inner, device)?;
        let conv_dw_w = Tensor::<B, 3>::from_data(
            TensorData::new(gguf.load_f32(&p("conv.depthwise.weight"))?, [conv_inner, 1, conv_k]),
            device,
        );
        let bn_w = gguf.load_f32(&p("conv.bn.weight"))?;
        let bn_b = gguf.load_f32(&p("conv.bn.bias"))?;
        let bn_m = gguf.load_f32(&p("conv.bn.running_mean"))?;
        let bn_v = gguf.load_f32(&p("conv.bn.running_var"))?;
        let mut fs = Vec::with_capacity(conv_inner);
        let mut fb = Vec::with_capacity(conv_inner);
        for c in 0..conv_inner {
            let s = bn_w[c] / (bn_v[c] + BN_EPS).sqrt();
            fs.push(s);
            fb.push(bn_b[c] - bn_m[c] * s);
        }
        let conv_bn_scale = Tensor::<B, 3>::from_data(TensorData::new(fs, [1, conv_inner, 1]), device);
        let conv_bn_bias = Tensor::<B, 3>::from_data(TensorData::new(fb, [1, conv_inner, 1]), device);
        let conv_pw2 = Linear::load(gguf, &p("conv.pointwise2.weight"), Some(&p("conv.pointwise2.bias")), conv_inner, h, device)?;

        let norm_ff2 = LayerNorm::load(gguf, &p("norm_ff2.weight"), &p("norm_ff2.bias"), h, ENC_LAYER_NORM_EPS, device)?;
        let ff2_up = Linear::load(gguf, &p("ff2.up.weight"), Some(&p("ff2.up.bias")), h, ffn, device)?;
        let ff2_down = Linear::load(gguf, &p("ff2.down.weight"), Some(&p("ff2.down.bias")), ffn, h, device)?;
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
        hp: &GraniteHParams,
        pos_rows: &Tensor<B, 1, Int>,
        pad_mask: &Tensor<B, 4>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let y = self.ff1_down.forward_2d(silu(self.ff1_up.forward_2d(self.norm_ff1.forward_2d(x.clone()))));
        let x = x + y * 0.5;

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

        let y2 = self.ff2_down.forward_2d(silu(self.ff2_up.forward_2d(self.norm_ff2.forward_2d(x.clone()))));
        self.norm_post.forward_2d(x + y2 * 0.5)
    }
}

struct ProjBlock<B: Backend> {
    self_q: Linear<B>,
    self_k: Linear<B>,
    self_v: Linear<B>,
    self_o: Linear<B>,
    norm_self: LayerNorm<B>,
    cross_q: Linear<B>,
    cross_k: Linear<B>,
    cross_v: Linear<B>,
    cross_o: Linear<B>,
    norm_cross: LayerNorm<B>,
    ffn_up: Linear<B>,
    ffn_down: Linear<B>,
    norm_ffn: LayerNorm<B>,
}

impl<B: Backend> ProjBlock<B> {
    fn load(gguf: &GgufFile, i: usize, hp: &GraniteHParams, device: &B::Device) -> Result<Self, SessionError> {
        let h = hp.prj_hidden;
        let im = hp.prj_intermediate;
        let kv_in = hp.prj_encoder_hidden_size;
        let eps = hp.prj_layer_norm_eps;
        let p = |s: &str| format!("proj.qformer.blocks.{i}.{s}");
        Ok(Self {
            self_q: Linear::load(gguf, &p("self_attn.q.weight"), Some(&p("self_attn.q.bias")), h, h, device)?,
            self_k: Linear::load(gguf, &p("self_attn.k.weight"), Some(&p("self_attn.k.bias")), h, h, device)?,
            self_v: Linear::load(gguf, &p("self_attn.v.weight"), Some(&p("self_attn.v.bias")), h, h, device)?,
            self_o: Linear::load(gguf, &p("self_attn.out.weight"), Some(&p("self_attn.out.bias")), h, h, device)?,
            norm_self: LayerNorm::load(gguf, &p("norm_self_attn.weight"), &p("norm_self_attn.bias"), h, eps, device)?,
            cross_q: Linear::load(gguf, &p("cross_attn.q.weight"), Some(&p("cross_attn.q.bias")), h, h, device)?,
            cross_k: Linear::load(gguf, &p("cross_attn.k.weight"), Some(&p("cross_attn.k.bias")), kv_in, h, device)?,
            cross_v: Linear::load(gguf, &p("cross_attn.v.weight"), Some(&p("cross_attn.v.bias")), kv_in, h, device)?,
            cross_o: Linear::load(gguf, &p("cross_attn.out.weight"), Some(&p("cross_attn.out.bias")), h, h, device)?,
            norm_cross: LayerNorm::load(gguf, &p("norm_cross_attn.weight"), &p("norm_cross_attn.bias"), h, eps, device)?,
            ffn_up: Linear::load(gguf, &p("ffn.up.weight"), Some(&p("ffn.up.bias")), h, im, device)?,
            ffn_down: Linear::load(gguf, &p("ffn.down.weight"), Some(&p("ffn.down.bias")), im, h, device)?,
            norm_ffn: LayerNorm::load(gguf, &p("norm_ffn.weight"), &p("norm_ffn.bias"), h, eps, device)?,
        })
    }

    fn attn(q_in: Tensor<B, 3>, k_in: Tensor<B, 3>, v_in: Tensor<B, 3>, n_heads: usize) -> Tensor<B, 3> {
        let [nb, nq, h] = q_in.dims();
        let [_, nk, _] = k_in.dims();
        let hd = h / n_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let q = q_in.reshape([nb, nq, n_heads, hd]).swap_dims(1, 2);
        let k = k_in.reshape([nb, nk, n_heads, hd]).swap_dims(1, 2);
        let v = v_in.reshape([nb, nk, n_heads, hd]).swap_dims(1, 2);
        let scores = q.mm_scaled(k.swap_dims(2, 3), scale);
        softmax(scores, 3).mm(v).swap_dims(1, 2).reshape([nb, nq, h])
    }

    fn forward(&self, query: Tensor<B, 3>, enc_window: &Tensor<B, 3>, n_heads: usize) -> Tensor<B, 3> {
        // Post-LN self-attention
        let sa = Self::attn(
            self.self_q.forward_3d(query.clone()),
            self.self_k.forward_3d(query.clone()),
            self.self_v.forward_3d(query.clone()),
            n_heads,
        );
        let sa = self.norm_self.forward_3d(self.self_o.forward_3d(sa) + query);

        // Post-LN cross-attention
        let ca = Self::attn(
            self.cross_q.forward_3d(sa.clone()),
            self.cross_k.forward_3d(enc_window.clone()),
            self.cross_v.forward_3d(enc_window.clone()),
            n_heads,
        );
        let ca = self.norm_cross.forward_3d(self.cross_o.forward_3d(ca) + sa);

        // Post-LN FFN (GELU)
        let mid = gelu(self.ffn_up.forward_3d(ca.clone()));
        self.norm_ffn.forward_3d(self.ffn_down.forward_3d(mid) + ca)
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
    fn load(gguf: &GgufFile, i: usize, hp: &GraniteHParams, device: &B::Device) -> Result<Self, SessionError> {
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

    fn forward_causal(
        &self,
        x: Tensor<B, 2>,
        hp: &GraniteHParams,
        pos_offset: usize,
        cache: &mut Option<(Tensor<B, 3>, Tensor<B, 3>)>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let [t_q, _] = x.dims();
        let nh = hp.dec_n_heads;
        let nkv = hp.dec_n_kv_heads;
        let hd = hp.dec_head_dim;
        let n_rep = nh / nkv;

        let xn = self.norm_attn.forward(x.clone());
        let q = self.attn_q.forward_2d(xn.clone()).reshape([t_q, nh, hd]).swap_dims(0, 1);
        let k = self.attn_k.forward_2d(xn.clone()).reshape([t_q, nkv, hd]).swap_dims(0, 1);
        let v = self.attn_v.forward_2d(xn).reshape([t_q, nkv, hd]).swap_dims(0, 1);

        let (cos, sin) = rope_neox_slice(pos_offset, t_q, hd, hp.dec_rope_theta, device);
        let q = apply_rope_neox(q, &cos, &sin);
        let k = apply_rope_neox(k, &cos, &sin);

        let (k_all, v_all) = match cache.take() {
            Some((kc, vc)) => (Tensor::cat(vec![kc, k], 1), Tensor::cat(vec![vc, v], 1)),
            None => (k, v),
        };
        *cache = Some((k_all.clone(), v_all.clone()));
        let [_, t_k, _] = k_all.dims();

        let k_full = repeat_kv(k_all, n_rep);
        let v_full = repeat_kv(v_all, n_rep);

        let mut scores = q.mm(k_full.swap_dims(1, 2)) * hp.dec_attention_multiplier;
        if t_q > 1 {
            let mut mask_v = vec![0.0f32; t_q * t_k];
            for qi in 0..t_q {
                let abs_q = pos_offset + qi;
                for ki in (abs_q + 1)..t_k {
                    mask_v[qi * t_k + ki] = -1e30;
                }
            }
            let mask = Tensor::<B, 3>::from_data(TensorData::new(mask_v, [1, t_q, t_k]), device);
            scores = scores + mask;
        }
        let attn = softmax(scores, 2).mm(v_full).swap_dims(0, 1).reshape([t_q, nh * hd]);
        let x = x + self.attn_o.forward_2d(attn) * hp.dec_residual_multiplier;

        let fn_in = self.norm_ffn.forward(x.clone());
        let ff = silu(self.ffn_gate.forward_2d(fn_in.clone())) * self.ffn_up.forward_2d(fn_in);
        x + self.ffn_down.forward_2d(ff) * hp.dec_residual_multiplier
    }
}

fn rope_neox_slice<B: Backend>(pos_offset: usize, t_len: usize, head_dim: usize, theta: f32, device: &B::Device) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(t_len * half);
    let mut sin_v = Vec::with_capacity(t_len * half);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / (theta as f64).powf((2 * i) as f64 / head_dim as f64))
        .collect();
    for p in pos_offset..(pos_offset + t_len) {
        for &f in &inv_freq {
            let ang = p as f64 * f;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    (
        Tensor::<B, 3>::from_data(TensorData::new(cos_v, [1, t_len, half]), device),
        Tensor::<B, 3>::from_data(TensorData::new(sin_v, [1, t_len, half]), device),
    )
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
    x.unsqueeze_dim::<4>(1).repeat_dim(1, n_rep).reshape([nkv * n_rep, t_len, hd])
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

/// Parse `-plus` inline `[Speaker N]:` speaker attribution turns.
pub fn split_speaker_turns(raw: &str) -> Option<(Vec<Segment>, String)> {
    let mut turns: Vec<(Option<String>, String)> = vec![(None, String::new())];
    let bytes = raw.as_bytes();
    let mut i = 0;
    let mut any = false;
    while i < bytes.len() {
        if raw[i..].starts_with("[Speaker ") {
            let mut j = i + 9;
            let start_d = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start_d && j < bytes.len() && bytes[j] == b']' {
                let spk_num = &raw[start_d..j];
                j += 1;
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b' ' {
                    j += 1;
                }
                turns.push((Some(format!("Speaker {spk_num}")), String::new()));
                any = true;
                i = j;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        turns.last_mut().unwrap().1.push(ch);
        i += ch.len_utf8();
    }
    if !any {
        return None;
    }
    let mut segs = Vec::new();
    let mut full = String::new();
    for (spk, txt) in turns {
        let t = txt.trim().to_string();
        if spk.is_none() && t.is_empty() {
            continue;
        }
        if !full.is_empty() && !t.is_empty() {
            full.push(' ');
        }
        full.push_str(&t);
        segs.push(Segment { start: 0.0, end: 0.0, text: t, words: Vec::new(), speaker: spk });
    }
    Some((segs, full))
}

/// Parse `-plus` inline `<word> [T:N]` centisecond word timestamps (mod 1000 rollover).
pub fn parse_word_timestamps(raw: &str) -> Option<(Vec<Word>, String)> {
    let mut words = Vec::new();
    let mut clean = String::new();
    let mut rollover: f64 = 0.0;
    let mut prev_cs: Option<u32> = None;
    let mut prev_end: f64 = 0.0;
    let mut pending_word = String::new();

    for tok in raw.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("[T:").and_then(|s| s.strip_suffix(']')) {
            if let Ok(cs) = rest.parse::<u32>() {
                if let Some(p) = prev_cs {
                    if cs + 500 < p {
                        rollover += 10.0;
                    }
                }
                prev_cs = Some(cs);
                let end = rollover + cs as f64 * 0.01;
                if !pending_word.is_empty() {
                    let w = std::mem::take(&mut pending_word);
                    if !clean.is_empty() {
                        clean.push(' ');
                    }
                    clean.push_str(&w);
                    words.push(Word { start: prev_end, end, text: w });
                }
                prev_end = end;
                continue;
            }
        }
        if !pending_word.is_empty() {
            pending_word.push(' ');
        }
        pending_word.push_str(tok);
    }
    if words.is_empty() {
        return None;
    }
    if !pending_word.is_empty() {
        if !clean.is_empty() {
            clean.push(' ');
        }
        clean.push_str(&pending_word);
    }
    Some((words, clean))
}

pub struct Granite<B: Backend> {
    hparams: GraniteHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    eos_id: i32,
    start_of_role: Option<i32>,
    end_of_role: Option<i32>,
    enc_input_linear: Linear<B>,
    enc_ctc_proj: Linear<B>,
    enc_ctc_bypass: Linear<B>,
    enc_blocks: Vec<EncBlock<B>>,
    prj_query: Tensor<B, 3>,
    prj_linear: Linear<B>,
    prj_in_norm: LayerNorm<B>,
    prj_blocks: Vec<ProjBlock<B>>,
    dec_token_embd: Tensor<B, 2>,
    dec_blocks: Vec<DecBlock<B>>,
    dec_final_norm: RmsNorm<B>,
    dec_output_w_t: Option<Tensor<B, 2>>,
    device: B::Device,
}

impl<B: Backend> Granite<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = GraniteHParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        let eos_id = tok
            .find("<|end_of_text|>")
            .ok_or_else(|| SessionError::Other("granite: missing <|end_of_text|>".into()))?;
        let start_of_role = tok.find("<|start_of_role|>");
        let end_of_role = tok.find("<|end_of_role|>");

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
        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock::load(gguf, i, &hp, device)?);
        }

        let num_queries = hp.window_size / hp.downsample_rate.max(1);
        let prj_query = Tensor::<B, 3>::from_data(
            TensorData::new(gguf.load_f32("proj.query")?, [1, num_queries, hp.prj_hidden]),
            device,
        );
        let prj_linear = Linear::load(gguf, "proj.linear.weight", Some("proj.linear.bias"), hp.prj_hidden, hp.dec_hidden, device)?;
        let prj_in_norm = LayerNorm::load(gguf, "proj.qformer.final_norm.weight", "proj.qformer.final_norm.bias", hp.prj_hidden, hp.prj_layer_norm_eps, device)?;
        let mut prj_blocks = Vec::with_capacity(hp.prj_n_layers);
        for i in 0..hp.prj_n_layers {
            prj_blocks.push(ProjBlock::load(gguf, i, &hp, device)?);
        }

        let dec_token_embd = Tensor::<B, 2>::from_data(
            TensorData::new(gguf.load_f32("dec.token_embd.weight")?, [hp.dec_vocab_size, hp.dec_hidden]),
            device,
        );
        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(DecBlock::load(gguf, i, &hp, device)?);
        }
        let dec_final_norm = RmsNorm::load(gguf, "dec.output_norm.weight", hp.dec_hidden, hp.dec_rms_norm_eps, device)?;
        let dec_output_w_t = if hp.dec_tie_word_embeddings {
            None
        } else {
            Some(
                Tensor::<B, 2>::from_data(
                    TensorData::new(gguf.load_f32("dec.output.weight")?, [hp.dec_vocab_size, hp.dec_hidden]),
                    device,
                )
                .transpose(),
            )
        };

        Ok(Self {
            hparams: hp,
            tok,
            mel,
            eos_id,
            start_of_role,
            end_of_role,
            enc_input_linear,
            enc_ctc_proj,
            enc_ctc_bypass,
            enc_blocks,
            prj_query,
            prj_linear,
            prj_in_norm,
            prj_blocks,
            dec_token_embd,
            dec_blocks,
            dec_final_norm,
            dec_output_w_t,
            device: device.clone(),
        })
    }

    fn build_prompt_ids(&self, params: &RunParams) -> Result<(Vec<i32>, Vec<i32>), SessionError> {
        let is_plus = self.hparams.variant.contains("plus");
        // Per-variant default instructions, verbatim from transcribe.cpp
        // (build_granite_affixes): 4.1-2b was trained on the punctuated form
        // and answers the generic one in lowercase without punctuation.
        let instruction = if let Some(ref p) = params.prompt {
            format!(" {p}")
        } else if params.task == Task::Translate {
            "translate the speech to English.".to_string()
        } else if matches!(params.timestamps, TimestampKind::Word) && self.hparams.cap_word_timestamps {
            " can you transcribe the speech into a written format with word-level timestamps?".to_string()
        } else if self.hparams.variant == "granite-speech-4.1-2b" {
            "transcribe the speech with proper punctuation and capitalization.".to_string()
        } else if is_plus {
            " can you transcribe the speech into a written format?".to_string()
        } else {
            "can you transcribe the speech into a written format?".to_string()
        };
        // Vocabulary as IBM's keyword-list biasing: " Keywords: a, b" after
        // the instruction, for plain transcription (and translation on 4.1).
        let terms = transcribe_core::prompting::terms(&params.phrases);
        let plain_asr = params.prompt.is_none() && params.task != Task::Translate && !matches!(params.timestamps, TimestampKind::Word);
        let translate_ok = params.prompt.is_none() && params.task == Task::Translate && self.hparams.variant == "granite-speech-4.1-2b";
        let instruction = if terms.is_empty() {
            instruction
        } else if !(plain_asr || translate_ok) {
            eprintln!("granite: vocabulary applies to plain transcription only; ignoring {} term(s)", terms.len());
            instruction
        } else {
            for t in &terms {
                transcribe_core::prompting::check_plain_text(&self.tok, t, "vocabulary")?;
            }
            // The documented keyword form of the -plus instruction is capitalized.
            let base = if is_plus && plain_asr { " Can you transcribe the speech into a written format?".to_string() } else { instruction };
            format!("{base} Keywords: {}", terms.join(", "))
        };

        let use_granite4_chat = self.hparams.chat_template.contains("<|start_of_role|>")
            && self.start_of_role.is_some()
            && self.end_of_role.is_some();
        if use_granite4_chat {
            let sor = self.start_of_role.unwrap();
            let eor = self.end_of_role.unwrap();
            let sys = if is_plus {
                "Knowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant"
            } else {
                "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
            };
            let mut prefix = Vec::new();
            prefix.push(sor);
            prefix.extend(self.tok.encode("system")?);
            prefix.push(eor);
            prefix.extend(self.tok.encode(sys)?);
            prefix.push(self.eos_id);
            prefix.extend(self.tok.encode("\n")?);
            prefix.push(sor);
            prefix.extend(self.tok.encode("user")?);
            prefix.push(eor);

            let mut suffix = self.tok.encode(&instruction)?;
            suffix.push(self.eos_id);
            suffix.extend(self.tok.encode("\n")?);
            suffix.push(sor);
            suffix.extend(self.tok.encode("assistant")?);
            suffix.push(eor);
            Ok((prefix, suffix))
        } else {
            let prefix = self.tok.encode("USER: ")?;
            let suffix = self.tok.encode(&format!("{instruction}\n ASSISTANT:"))?;
            Ok((prefix, suffix))
        }
    }

    fn lm_head(&self, h: Tensor<B, 2>) -> Tensor<B, 2> {
        let logits = match &self.dec_output_w_t {
            Some(w_t) => h.mm(w_t.clone()),
            None => h.mm(self.dec_token_embd.clone().transpose()),
        };
        if self.hparams.dec_logits_scaling > 0.0 && self.hparams.dec_logits_scaling != 1.0 {
            logits / self.hparams.dec_logits_scaling
        } else {
            logits
        }
    }
}

impl<B: Backend> Session for Granite<B> {
    fn arch(&self) -> &'static str {
        "granite"
    }

    fn supports(&self, feature: Feature) -> bool {
        match feature {
            Feature::Timestamps => self.hparams.cap_word_timestamps,
            Feature::Diarization => self.hparams.cap_diarization,
            // `prompt` replaces the instruction sent to the model.
            Feature::Instruct | Feature::Vocabulary => true,
            _ => false,
        }
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("granite: empty audio".into()));
        }
        let t0 = Instant::now();
        let hp = &self.hparams;

        // 1. Frontend: mel + 2-frame stack
        let mel_res = self.mel.compute(audio, None);
        let n_mels = mel_res.n_mels;
        let n_frames = mel_res.n_frames & !1;
        let t_enc = n_frames / 2;
        if t_enc == 0 {
            return Err(SessionError::Other("granite: audio too short".into()));
        }
        let mut mel_stacked = vec![0.0f32; t_enc * 2 * n_mels];
        for t in 0..t_enc {
            let dst = &mut mel_stacked[t * 2 * n_mels..(t + 1) * 2 * n_mels];
            for m in 0..n_mels {
                dst[m] = mel_res.mel[m * mel_res.n_frames + 2 * t];
                dst[m + n_mels] = mel_res.mel[m * mel_res.n_frames + 2 * t + 1];
            }
        }

        // 2. Encoder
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
        let bypass_after = hp.enc_n_layers / 2;
        let mut cat_taps: Vec<Tensor<B, 2>> = Vec::new();
        for (i, blk) in self.enc_blocks.iter().enumerate() {
            x = blk.forward(x, hp, &pos_rows, &pad_mask, &self.device);
            if hp.enc_cat_hidden_layers.contains(&i) {
                cat_taps.push(x.clone());
            }
            if i + 1 == bypass_after {
                let cl = self.enc_ctc_proj.forward_2d(x.clone());
                x = x + self.enc_ctc_bypass.forward_2d(softmax(cl, 1));
            }
        }
        let enc_out = if cat_taps.is_empty() {
            x
        } else {
            cat_taps.push(x);
            Tensor::cat(cat_taps, 1)
        };

        // 3. BLIP-2 Q-Former projector
        let nb = (t_enc + hp.window_size - 1) / hp.window_size;
        let t_pad = nb * hp.window_size;
        let enc_full = if t_pad > t_enc {
            Tensor::cat(vec![enc_out, Tensor::<B, 2>::zeros([t_pad - t_enc, hp.prj_encoder_hidden_size], &self.device)], 0)
        } else {
            enc_out
        };
        let enc_window = enc_full.reshape([nb, hp.window_size, hp.prj_encoder_hidden_size]);
        let mut query = self.prj_in_norm.forward_3d(self.prj_query.clone()).repeat_dim(0, nb);
        for blk in &self.prj_blocks {
            query = blk.forward(query, &enc_window, hp.prj_n_heads);
        }
        let num_queries = hp.window_size / hp.downsample_rate.max(1);
        let n_audio = nb * num_queries;
        let audio_embeds = self.prj_linear.forward_2d(query.reshape([n_audio, hp.prj_hidden]));

        // 4. Autoregressive Granite-4 causal LM
        let (prefix_ids, suffix_ids) = self.build_prompt_ids(params)?;
        let t_prompt = prefix_ids.len() + n_audio + suffix_ids.len();
        if t_prompt >= hp.dec_max_position_embeddings {
            return Err(SessionError::Other(format!(
                "granite: prompt length {t_prompt} >= max_position_embeddings {}",
                hp.dec_max_position_embeddings
            )));
        }

        let prefix_t = Tensor::<B, 1, Int>::from_data(
            TensorData::new(prefix_ids.iter().map(|&v| v as i64).collect::<Vec<_>>(), [prefix_ids.len()]),
            &self.device,
        );
        let suffix_t = Tensor::<B, 1, Int>::from_data(
            TensorData::new(suffix_ids.iter().map(|&v| v as i64).collect::<Vec<_>>(), [suffix_ids.len()]),
            &self.device,
        );
        let prefix_emb = self.dec_token_embd.clone().select(0, prefix_t);
        let suffix_emb = self.dec_token_embd.clone().select(0, suffix_t);
        let mut h = Tensor::cat(vec![prefix_emb, audio_embeds, suffix_emb], 0) * hp.dec_embedding_multiplier;

        let mut caches: Vec<Option<(Tensor<B, 3>, Tensor<B, 3>)>> = vec![None; self.dec_blocks.len()];
        for (blk, cache) in self.dec_blocks.iter().zip(caches.iter_mut()) {
            h = blk.forward_causal(h, hp, 0, cache, &self.device);
        }
        let last_h = self.dec_final_norm.forward(h.slice([(t_prompt - 1)..t_prompt, 0..hp.dec_hidden]));
        let logits = self.lm_head(last_h);
        let mut next_tok = logits.argmax(1).to_data().to_vec::<i64>().unwrap_or_default().first().copied().unwrap_or(self.eos_id as i64) as i32;

        let max_gen = params
            .max_tokens
            .unwrap_or(DEFAULT_MAX_TOKENS)
            .min(hp.dec_max_position_embeddings.saturating_sub(t_prompt));
        let mut generated = Vec::new();
        let mut n_past = t_prompt;
        for _ in 0..max_gen {
            if next_tok == self.eos_id {
                break;
            }
            generated.push(next_tok);
            let tok_t = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![next_tok as i64], [1]), &self.device);
            let mut step_h = self.dec_token_embd.clone().select(0, tok_t) * hp.dec_embedding_multiplier;
            for (blk, cache) in self.dec_blocks.iter().zip(caches.iter_mut()) {
                step_h = blk.forward_causal(step_h, hp, n_past, cache, &self.device);
            }
            let step_h = self.dec_final_norm.forward(step_h);
            let step_logits = self.lm_head(step_h);
            next_tok = step_logits.argmax(1).to_data().to_vec::<i64>().unwrap_or_default().first().copied().unwrap_or(self.eos_id as i64) as i32;
            n_past += 1;
        }

        let raw_text = self.tok.decode(&generated).trim().to_string();
        let elapsed = t0.elapsed().as_secs_f64();
        let clip_secs = audio.len() as f64 / hp.fe_sample_rate.max(1) as f64;

        let mut tr = if let Some((segs, full)) = split_speaker_turns(&raw_text) {
            let mut t = Transcript::new(full);
            t.segments = segs;
            t
        } else if let Some((words, clean)) = parse_word_timestamps(&raw_text) {
            let mut t = Transcript::new(clean.clone());
            t.segments.push(Segment { start: 0.0, end: clip_secs, text: clean, words, speaker: None });
            t
        } else {
            let mut t = Transcript::new(raw_text.clone());
            if !raw_text.is_empty() {
                t.segments.push(Segment { start: 0.0, end: clip_secs, text: raw_text, words: Vec::new(), speaker: None });
            }
            t
        };
        tr.decode_secs = elapsed;
        tr.tokens_per_second = if elapsed > 0.0 { generated.len() as f64 / elapsed } else { 0.0 };
        Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_speaker_turns() {
        let (segs, full) = split_speaker_turns("[Speaker 1]: Hello there. [Speaker 2]: Hi!").unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("Speaker 1"));
        assert_eq!(segs[0].text, "Hello there.");
        assert_eq!(segs[1].speaker.as_deref(), Some("Speaker 2"));
        assert_eq!(segs[1].text, "Hi!");
        assert_eq!(full, "Hello there. Hi!");
    }

    #[test]
    fn test_parse_word_timestamps_rollover() {
        let (words, clean) = parse_word_timestamps("hello [T:950] world [T:050]").unwrap();
        assert_eq!(clean, "hello world");
        assert_eq!(words.len(), 2);
        assert!((words[0].end - 9.50).abs() < 1e-6);
        assert!((words[1].end - 10.50).abs() < 1e-6);
    }
}
