//! NVIDIA Canary multitask AED family (canary-180m-flash, canary-1b-flash, canary-1b, canary-1b-v2).
//!
//! Port of transcribe.cpp's `src/arch/canary/` and shared FastConformer encoder
//! (`src/conformer/conformer.cpp`). Also exposes `pub(crate)` FastConformer encoder
//! types reused by `canary_qwen`.

use std::time::Instant;
use crate::fast_linear::FastLinear;
use crate::fast_ops::Mm;
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::sigmoid;
use crate::fast_ops::{silu, softmax};
use transcribe_core::backend::Backend;
use transcribe_core::backend::Cpu;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Int, Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, Task, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

const K_LAYER_NORM_EPS: f32 = 1e-5;
const K_BN_EPS: f32 = 1e-5;
const K_GEN_RESERVE: usize = 512;

// ---------------------------------------------------------------------------
// Shared helpers (also used by canary_qwen)
// ---------------------------------------------------------------------------

pub(crate) fn load_linear_t<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

pub(crate) fn load_vec1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    len: usize,
    device: &B::Device,
) -> Result<Tensor<B, 1>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!(
            "{name}: len {} expected {len}",
            v.len()
        )));
    }
    Ok(Tensor::<B, 1>::from_data(TensorData::new(v, [len]), device))
}

pub(crate) fn load_conv2d_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    kw: usize,
    kh: usize,
    ic: usize,
    oc: usize,
    device: &B::Device,
) -> Result<Tensor<B, 4>, SessionError> {
    let v = gguf.load_f32(name)?;
    let expected = oc * ic * kh * kw;
    if v.len() != expected {
        return Err(SessionError::Other(format!(
            "{name}: len {} expected {expected} ([{oc}, {ic}, {kh}, {kw}])",
            v.len()
        )));
    }
    Ok(Tensor::<B, 4>::from_data(
        TensorData::new(v, [oc, ic, kh, kw]),
        device,
    ))
}

pub(crate) fn load_conv1d_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    k: usize,
    ic: usize,
    oc: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let v = gguf.load_f32(name)?;
    let expected = oc * ic * k;
    if v.len() != expected {
        return Err(SessionError::Other(format!(
            "{name}: len {} expected {expected} ([{oc}, {ic}, {k}])",
            v.len()
        )));
    }
    Ok(Tensor::<B, 3>::from_data(
        TensorData::new(v, [oc, ic, k]),
        device,
    ))
}

pub(crate) fn layer_norm_2d<B: Backend>(
    x: Tensor<B, 2>,
    gamma: &Tensor<B, 1>,
    beta: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(gamma), Some(beta), eps, crate::fast_ops::LnScale::MulRecip) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    let inv_std = (var + eps).sqrt().recip();
    let norm = centered * inv_std;
    let g = gamma.clone().unsqueeze_dim::<2>(0);
    let b = beta.clone().unsqueeze_dim::<2>(0);
    norm * g + b
}

fn linear_2d<B: Backend>(
    x: Tensor<B, 2>,
    w: &FastLinear<B>,
    bias: Option<&Tensor<B, 1>>,
) -> Tensor<B, 2> {
    let y = w.forward(x);
    match bias {
        Some(b) => y + b.clone().unsqueeze_dim::<2>(0),
        None => y,
    }
}

pub(crate) fn drop_nemo_padding_frame(
    mel: &[f32],
    n_mels: usize,
    n_frames: usize,
    n_samples: usize,
    hop_length: usize,
) -> (Vec<f32>, usize) {
    let target = n_samples / hop_length;
    if n_frames > target && target > 0 {
        let mut out = Vec::with_capacity(n_mels * target);
        for m in 0..n_mels {
            let row_start = m * n_frames;
            out.extend_from_slice(&mel[row_start..row_start + target]);
        }
        (out, target)
    } else {
        (mel.to_vec(), n_frames)
    }
}

pub(crate) fn predict_t_enc(mel_n_frames: usize, subsampling_factor: usize) -> usize {
    if mel_n_frames == 0 || subsampling_factor == 0 {
        return 0;
    }
    let mut stages = 0usize;
    let mut f = subsampling_factor;
    while f > 1 {
        f >>= 1;
        stages += 1;
    }
    if (1usize << stages) != subsampling_factor {
        return mel_n_frames / subsampling_factor;
    }
    let mut t = mel_n_frames;
    for _ in 0..stages {
        if t == 0 {
            return 0;
        }
        t = (t - 1) / 2 + 1;
    }
    t
}

pub(crate) fn build_rel_pos_emb<B: Backend>(
    t_enc: usize,
    d_model: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let pos_len = 2 * t_enc - 1;
    let half = d_model / 2;
    let ln_10000 = 10000.0f32.ln();
    let mut div_term = Vec::with_capacity(half);
    for k in 0..half {
        div_term.push(((2 * k) as f32 * (-ln_10000 / d_model as f32)).exp());
    }
    let mut buf = vec![0.0f32; pos_len * d_model];
    for i in 0..pos_len {
        let pos = ((t_enc as isize - 1) - i as isize) as f32;
        let row = &mut buf[i * d_model..(i + 1) * d_model];
        for k in 0..half {
            let angle = pos * div_term[k];
            row[2 * k] = angle.sin();
            row[2 * k + 1] = angle.cos();
        }
    }
    Tensor::<B, 2>::from_data(TensorData::new(buf, [pos_len, d_model]), device)
}

/// Transformer-XL / Shaw relative-position shift on [H, T, 2*T - 1] -> [H, T, T].
pub(crate) fn rel_shift<B: Backend>(x: Tensor<B, 3>, device: &B::Device) -> Tensor<B, 3> {
    let [h, t, pos_len] = x.dims();
    let zeros = Tensor::<B, 3>::zeros([h, t, 1], device);
    let padded = Tensor::cat(vec![zeros, x], 2); // [H, T, pos_len + 1]
    let reshaped = padded.reshape([h, pos_len + 1, t]);
    let dropped = reshaped.slice([0..h, 1..(pos_len + 1), 0..t]);
    let back = dropped.reshape([h, t, pos_len]);
    back.slice([0..h, 0..t, 0..t])
}

// ---------------------------------------------------------------------------
// Shared FastConformer Encoder (used by Canary and CanaryQwen)
// ---------------------------------------------------------------------------

pub(crate) struct FastConformerConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub conv_kernel: usize,
    pub subsampling_factor: usize,
    pub subsampling_channels: usize,
    pub pos_emb_max_len: usize,
    pub num_mels: usize,
}

pub(crate) struct PreEncode<B: Backend> {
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
    channels: usize,
}

impl<B: Backend> PreEncode<B> {
    pub(crate) fn load(
        gguf: &GgufFile,
        cfg: &FastConformerConfig,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let c = cfg.subsampling_channels;
        let pre_in = c * (cfg.num_mels / cfg.subsampling_factor);
        Ok(Self {
            conv0_w: load_conv2d_w(gguf, "enc.pre_encode.conv.0.weight", 3, 3, 1, c, device)?,
            conv0_b: load_vec1d(gguf, "enc.pre_encode.conv.0.bias", c, device)?,
            conv2_w: load_conv2d_w(gguf, "enc.pre_encode.conv.2.weight", 3, 3, 1, c, device)?,
            conv2_b: load_vec1d(gguf, "enc.pre_encode.conv.2.bias", c, device)?,
            conv3_w: load_conv2d_w(gguf, "enc.pre_encode.conv.3.weight", 1, 1, c, c, device)?,
            conv3_b: load_vec1d(gguf, "enc.pre_encode.conv.3.bias", c, device)?,
            conv5_w: load_conv2d_w(gguf, "enc.pre_encode.conv.5.weight", 3, 3, 1, c, device)?,
            conv5_b: load_vec1d(gguf, "enc.pre_encode.conv.5.bias", c, device)?,
            conv6_w: load_conv2d_w(gguf, "enc.pre_encode.conv.6.weight", 1, 1, c, c, device)?,
            conv6_b: load_vec1d(gguf, "enc.pre_encode.conv.6.bias", c, device)?,
            out_w_t: load_linear_t(gguf, "enc.pre_encode.out.weight", pre_in, cfg.d_model, device)?,
            out_b: load_vec1d(gguf, "enc.pre_encode.out.bias", cfg.d_model, device)?,
            channels: c,
        })
    }

    /// Input `mel_tf`: [1, 1, T_mel, n_mels]. Output: [T_enc, d_model].
    pub(crate) fn forward(&self, mel_tf: Tensor<B, 4>) -> Tensor<B, 2> {
        let opts_s2_g1 = ConvOptions::new([2, 2], [1, 1], [1, 1], 1);
        let opts_s2_dw = ConvOptions::new([2, 2], [1, 1], [1, 1], self.channels);
        let opts_s1_pw = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);

        let x = conv2d(
            mel_tf,
            self.conv0_w.clone(),
            Some(self.conv0_b.clone()),
            opts_s2_g1,
        );
        let x = relu(x);

        let x = conv2d(
            x,
            self.conv2_w.clone(),
            Some(self.conv2_b.clone()),
            opts_s2_dw.clone(),
        );
        let x = conv2d(
            x,
            self.conv3_w.clone(),
            Some(self.conv3_b.clone()),
            opts_s1_pw.clone(),
        );
        let x = relu(x);

        let x = conv2d(
            x,
            self.conv5_w.clone(),
            Some(self.conv5_b.clone()),
            opts_s2_dw,
        );
        let x = conv2d(
            x,
            self.conv6_w.clone(),
            Some(self.conv6_b.clone()),
            opts_s1_pw,
        );
        let x = relu(x);

        // [1, C, T_enc, F'] -> [1, T_enc, C, F'] -> [T_enc, C * F']
        let [_b, c, t_enc, f_prime] = x.dims();
        let x = x.swap_dims(1, 2).reshape([t_enc, c * f_prime]);
        linear_2d(x, &self.out_w_t, Some(&self.out_b))
    }
}

pub(crate) struct ConformerBlock<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    norm_ff1_b: Tensor<B, 1>,
    ff1_lin1_w_t: FastLinear<B>,
    ff1_lin1_b: Tensor<B, 1>,
    ff1_lin2_w_t: FastLinear<B>,
    ff1_lin2_b: Tensor<B, 1>,

    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_w_t: FastLinear<B>,
    attn_q_b: Tensor<B, 1>,
    attn_k_w_t: FastLinear<B>,
    attn_k_b: Tensor<B, 1>,
    attn_v_w_t: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_out_w_t: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,
    attn_pos_w_t: FastLinear<B>,
    attn_pos_u: Tensor<B, 2>, // [n_heads, head_dim]
    attn_pos_v: Tensor<B, 2>, // [n_heads, head_dim]

    norm_conv_w: Tensor<B, 1>,
    norm_conv_b: Tensor<B, 1>,
    conv_pw1_w_t: FastLinear<B>, // [d_model, 2*d_model]
    conv_pw1_b: Tensor<B, 1>,
    conv_dw_w: Tensor<B, 3>, // [d_model, 1, k]
    conv_dw_b: Tensor<B, 1>,
    conv_bn_scale: Tensor<B, 1>,
    conv_bn_bias: Tensor<B, 1>,
    conv_pw2_w_t: FastLinear<B>, // [d_model, d_model]
    conv_pw2_b: Tensor<B, 1>,

    norm_ff2_w: Tensor<B, 1>,
    norm_ff2_b: Tensor<B, 1>,
    ff2_lin1_w_t: FastLinear<B>,
    ff2_lin1_b: Tensor<B, 1>,
    ff2_lin2_w_t: FastLinear<B>,
    ff2_lin2_b: Tensor<B, 1>,

    norm_out_w: Tensor<B, 1>,
    norm_out_b: Tensor<B, 1>,

    d_model: usize,
    n_heads: usize,
    conv_kernel: usize,
}

impl<B: Backend> ConformerBlock<B> {
    pub(crate) fn load(
        gguf: &GgufFile,
        idx: usize,
        cfg: &FastConformerConfig,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let h = cfg.n_heads;
        let hd = d / h;
        let k = cfg.conv_kernel;
        let p = |s: &str| format!("enc.blocks.{idx}.{s}");

        let pos_u = gguf.load_f32(&p("attn.pos_bias_u"))?;
        let pos_v = gguf.load_f32(&p("attn.pos_bias_v"))?;
        if pos_u.len() != h * hd || pos_v.len() != h * hd {
            return Err(SessionError::Other(format!(
                "enc.blocks.{idx}: pos_bias_u/v len mismatch"
            )));
        }

        // Pointwise convs are stored as [1, d_in, d_out] in GGUF: a linear.
        let conv_pw1_w_t = FastLinear::load(gguf, &p("conv.pointwise1.weight"), None, d, 2 * d, device)?;
        let conv_pw2_w_t = FastLinear::load(gguf, &p("conv.pointwise2.weight"), None, d, d, device)?;

        // Fuse BatchNorm at load time.
        let bn_w = gguf.load_f32(&p("conv.bn.weight"))?;
        let bn_b = gguf.load_f32(&p("conv.bn.bias"))?;
        let bn_rm = gguf.load_f32(&p("conv.bn.running_mean"))?;
        let bn_rv = gguf.load_f32(&p("conv.bn.running_var"))?;
        let mut fused_s = Vec::with_capacity(d);
        let mut fused_b = Vec::with_capacity(d);
        for c in 0..d {
            let s = bn_w[c] / (bn_rv[c] + K_BN_EPS).sqrt();
            fused_s.push(s);
            fused_b.push(bn_b[c] - bn_rm[c] * s);
        }

        Ok(Self {
            norm_ff1_w: load_vec1d(gguf, &p("norm_ff1.weight"), d, device)?,
            norm_ff1_b: load_vec1d(gguf, &p("norm_ff1.bias"), d, device)?,
            ff1_lin1_w_t: load_linear_t(gguf, &p("ff1.linear1.weight"), d, d_ff, device)?,
            ff1_lin1_b: load_vec1d(gguf, &p("ff1.linear1.bias"), d_ff, device)?,
            ff1_lin2_w_t: load_linear_t(gguf, &p("ff1.linear2.weight"), d_ff, d, device)?,
            ff1_lin2_b: load_vec1d(gguf, &p("ff1.linear2.bias"), d, device)?,

            norm_attn_w: load_vec1d(gguf, &p("norm_attn.weight"), d, device)?,
            norm_attn_b: load_vec1d(gguf, &p("norm_attn.bias"), d, device)?,
            attn_q_w_t: load_linear_t(gguf, &p("attn.linear_q.weight"), d, d, device)?,
            attn_q_b: load_vec1d(gguf, &p("attn.linear_q.bias"), d, device)?,
            attn_k_w_t: load_linear_t(gguf, &p("attn.linear_k.weight"), d, d, device)?,
            attn_k_b: load_vec1d(gguf, &p("attn.linear_k.bias"), d, device)?,
            attn_v_w_t: load_linear_t(gguf, &p("attn.linear_v.weight"), d, d, device)?,
            attn_v_b: load_vec1d(gguf, &p("attn.linear_v.bias"), d, device)?,
            attn_out_w_t: load_linear_t(gguf, &p("attn.linear_out.weight"), d, d, device)?,
            attn_out_b: load_vec1d(gguf, &p("attn.linear_out.bias"), d, device)?,
            attn_pos_w_t: load_linear_t(gguf, &p("attn.linear_pos.weight"), d, d, device)?,
            attn_pos_u: Tensor::<B, 2>::from_data(TensorData::new(pos_u, [h, hd]), device),
            attn_pos_v: Tensor::<B, 2>::from_data(TensorData::new(pos_v, [h, hd]), device),

            norm_conv_w: load_vec1d(gguf, &p("norm_conv.weight"), d, device)?,
            norm_conv_b: load_vec1d(gguf, &p("norm_conv.bias"), d, device)?,
            conv_pw1_w_t,
            conv_pw1_b: load_vec1d(gguf, &p("conv.pointwise1.bias"), 2 * d, device)?,
            conv_dw_w: load_conv1d_w(gguf, &p("conv.depthwise.weight"), k, 1, d, device)?,
            conv_dw_b: load_vec1d(gguf, &p("conv.depthwise.bias"), d, device)?,
            conv_bn_scale: Tensor::<B, 1>::from_data(TensorData::new(fused_s, [d]), device),
            conv_bn_bias: Tensor::<B, 1>::from_data(TensorData::new(fused_b, [d]), device),
            conv_pw2_w_t,
            conv_pw2_b: load_vec1d(gguf, &p("conv.pointwise2.bias"), d, device)?,

            norm_ff2_w: load_vec1d(gguf, &p("norm_ff2.weight"), d, device)?,
            norm_ff2_b: load_vec1d(gguf, &p("norm_ff2.bias"), d, device)?,
            ff2_lin1_w_t: load_linear_t(gguf, &p("ff2.linear1.weight"), d, d_ff, device)?,
            ff2_lin1_b: load_vec1d(gguf, &p("ff2.linear1.bias"), d_ff, device)?,
            ff2_lin2_w_t: load_linear_t(gguf, &p("ff2.linear2.weight"), d_ff, d, device)?,
            ff2_lin2_b: load_vec1d(gguf, &p("ff2.linear2.bias"), d, device)?,

            norm_out_w: load_vec1d(gguf, &p("norm_out.weight"), d, device)?,
            norm_out_b: load_vec1d(gguf, &p("norm_out.bias"), d, device)?,

            d_model: d,
            n_heads: h,
            conv_kernel: k,
        })
    }

    pub(crate) fn forward(
        &self,
        x: Tensor<B, 2>,
        pos_emb: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let [t, d] = x.dims();
        let h = self.n_heads;
        let hd = d / h;
        let [pos_len, _] = pos_emb.dims();

        // 1. Macaron FF1
        let ff1_in = layer_norm_2d(x.clone(), &self.norm_ff1_w, &self.norm_ff1_b, K_LAYER_NORM_EPS);
        let ff1 = silu(linear_2d(ff1_in, &self.ff1_lin1_w_t, Some(&self.ff1_lin1_b)));
        let ff1 = linear_2d(ff1, &self.ff1_lin2_w_t, Some(&self.ff1_lin2_b));
        let x = x + ff1 * 0.5;

        // 2. Rel-pos MHSA
        let attn_in = layer_norm_2d(x.clone(), &self.norm_attn_w, &self.norm_attn_b, K_LAYER_NORM_EPS);
        let q = linear_2d(attn_in.clone(), &self.attn_q_w_t, Some(&self.attn_q_b))
            .reshape([t, h, hd]);
        let k = linear_2d(attn_in.clone(), &self.attn_k_w_t, Some(&self.attn_k_b))
            .reshape([t, h, hd])
            .swap_dims(0, 1); // [H, T, D]
        let v = linear_2d(attn_in, &self.attn_v_w_t, Some(&self.attn_v_b))
            .reshape([t, h, hd])
            .swap_dims(0, 1); // [H, T, D]
        let p = linear_2d(pos_emb.clone(), &self.attn_pos_w_t, None)
            .reshape([pos_len, h, hd])
            .swap_dims(0, 1); // [H, pos_len, D]

        let q_u = (q.clone() + self.attn_pos_u.clone().unsqueeze_dim::<3>(0)).swap_dims(0, 1);
        let q_v = (q + self.attn_pos_v.clone().unsqueeze_dim::<3>(0)).swap_dims(0, 1);

        let ac = q_u.mm(k.swap_dims(1, 2)); // [H, T, T]
        let bd = rel_shift(q_v.mm(p.swap_dims(1, 2)), device); // [H, T, T]
        let scale = 1.0f32 / (hd as f32).sqrt();
        let scores = (ac + bd) * scale;
        let attn = softmax(scores, 2);
        let o = attn.mm(v).swap_dims(0, 1).reshape([t, d]);
        let o = linear_2d(o, &self.attn_out_w_t, Some(&self.attn_out_b));
        let x = x + o;

        // 3. Conv module: LN -> pw1 -> GLU -> dw -> fused BN -> SiLU -> pw2
        let conv_in = layer_norm_2d(x.clone(), &self.norm_conv_w, &self.norm_conv_b, K_LAYER_NORM_EPS);
        let pw1 = linear_2d(conv_in, &self.conv_pw1_w_t, Some(&self.conv_pw1_b)); // [T, 2*d]
        let gate = pw1.clone().slice([0..t, 0..d]);
        let val = pw1.slice([0..t, d..(2 * d)]);
        let glu = gate * sigmoid(val); // [T, d]

        let dw_in = glu.transpose().unsqueeze_dim::<3>(0); // [1, d, T]
        let pad = (self.conv_kernel - 1) / 2;
        let dw_opts = ConvOptions::new([1], [pad], [1], self.d_model);
        let dw = conv1d(dw_in, self.conv_dw_w.clone(), Some(self.conv_dw_b.clone()), dw_opts);
        let bn_s = self.conv_bn_scale.clone().reshape([1, d, 1]);
        let bn_b = self.conv_bn_bias.clone().reshape([1, d, 1]);
        let dw = silu(dw * bn_s + bn_b);
        let pw2_in = dw.squeeze::<2>(0).transpose(); // [T, d]
        let conv_out = linear_2d(pw2_in, &self.conv_pw2_w_t, Some(&self.conv_pw2_b));
        let x = x + conv_out;

        // 4. Macaron FF2
        let ff2_in = layer_norm_2d(x.clone(), &self.norm_ff2_w, &self.norm_ff2_b, K_LAYER_NORM_EPS);
        let ff2 = silu(linear_2d(ff2_in, &self.ff2_lin1_w_t, Some(&self.ff2_lin1_b)));
        let ff2 = linear_2d(ff2, &self.ff2_lin2_w_t, Some(&self.ff2_lin2_b));
        let x = x + ff2 * 0.5;

        // 5. Final block LN
        layer_norm_2d(x, &self.norm_out_w, &self.norm_out_b, K_LAYER_NORM_EPS)
    }
}

pub(crate) struct FastConformerEncoder<B: Backend> {
    pub(crate) cfg: FastConformerConfig,
    pre_encode: PreEncode<B>,
    blocks: Vec<ConformerBlock<B>>,
    proj: Option<(FastLinear<B>, Tensor<B, 1>)>,
}

impl<B: Backend> FastConformerEncoder<B> {
    pub(crate) fn load(
        gguf: &GgufFile,
        cfg: FastConformerConfig,
        proj_out_dim: Option<usize>,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let pre_encode = PreEncode::load(gguf, &cfg, device)?;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(ConformerBlock::load(gguf, i, &cfg, device)?);
        }
        let proj = match proj_out_dim {
            Some(out_d) => {
                let w_t = load_linear_t(gguf, "enc.proj.weight", cfg.d_model, out_d, device)?;
                let b = load_vec1d(gguf, "enc.proj.bias", out_d, device)?;
                Some((w_t, b))
            }
            None => None,
        };
        Ok(Self {
            cfg,
            pre_encode,
            blocks,
            proj,
        })
    }

    /// Input `mel`: row-major [n_mels, n_frames]. Output: [T_enc, d_out].
    pub(crate) fn encode(
        &self,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        transcribe_core::timing::encode(|| {
            // Transpose [n_mels, n_frames] -> [1, 1, n_frames, n_mels].
            let mel_2d = Tensor::<B, 2>::from_data(TensorData::new(mel.to_vec(), [n_mels, n_frames]), device);
            let mel_tf = mel_2d.transpose().reshape([1, 1, n_frames, n_mels]);
            let mut x = self.pre_encode.forward(mel_tf);
            if !self.blocks.is_empty() {
                let [t_enc, _] = x.dims();
                let pos_emb = build_rel_pos_emb(t_enc, self.cfg.d_model, device);
                for blk in &self.blocks {
                    x = blk.forward(x, &pos_emb, device);
                }
            }
            if let Some((w_t, b)) = &self.proj {
                x = linear_2d(x, w_t, Some(b));
            }
            x
        })
    }
}

// ---------------------------------------------------------------------------
// Canary hyperparameters & decoder
// ---------------------------------------------------------------------------

struct CanaryHParams {
    enc: FastConformerConfig,
    dec_n_layers: usize,
    dec_d_model: usize,
    dec_n_heads: usize,
    dec_d_ff: usize,
    dec_max_position: usize,
    dec_vocab_size: usize,
    dec_activation: String,
    dec_has_encoder_decoder_proj: bool,

    prompt_format: String,
    tokenizer_single_sp: bool,
    tok_lang_codes: Vec<String>,
    tok_lang_offsets: Vec<i32>,
    tok_lang_sizes: Vec<i32>,

    eos_token_id: i32,
    startoftranscript_id: i32,
    startofcontext_id: i32,
    pnc_id: i32,
    nopnc_id: i32,
    noitn_id: i32,
    notimestamp_id: i32,
    nodiarize_id: i32,
    transcribe_id: i32,
    translate_id: i32,

    languages: Vec<String>,
    language_ids: Vec<i32>,
    translation_pairs: Vec<String>,

    fe_hop_length: usize,
    fe_sample_rate: usize,
}

fn get_token_id_kv(gguf: &GgufFile, key: &str) -> Option<i32> {
    gguf.get_i32(key).or_else(|| gguf.get_u32(key).map(|v| v as i32))
}

fn req_usize(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("canary: missing {key}")))
}

fn read_canary_hparams(gguf: &GgufFile, tok: &Tokenizer) -> Result<(CanaryHParams, MelConfig), SessionError> {
    let enc = FastConformerConfig {
        n_layers: req_usize(gguf, "stt.canary.encoder.n_layers")?,
        d_model: req_usize(gguf, "stt.canary.encoder.d_model")?,
        n_heads: req_usize(gguf, "stt.canary.encoder.n_heads")?,
        d_ff: req_usize(gguf, "stt.canary.encoder.d_ff")?,
        conv_kernel: req_usize(gguf, "stt.canary.encoder.conv_kernel")?,
        subsampling_factor: req_usize(gguf, "stt.canary.encoder.subsampling_factor")?,
        subsampling_channels: req_usize(gguf, "stt.canary.encoder.subsampling_channels")?,
        pos_emb_max_len: req_usize(gguf, "stt.canary.encoder.pos_emb_max_len")?,
        num_mels: req_usize(gguf, "stt.frontend.num_mels")?,
    };
    if enc.subsampling_factor != 8 || enc.num_mels != 128 {
        return Err(SessionError::Unsupported(format!(
            "canary: unsupported subsampling_factor={} num_mels={}",
            enc.subsampling_factor, enc.num_mels
        )));
    }

    let dec_n_layers = req_usize(gguf, "stt.canary.decoder.n_layers")?;
    let dec_d_model = req_usize(gguf, "stt.canary.decoder.d_model")?;
    let dec_n_heads = req_usize(gguf, "stt.canary.decoder.n_heads")?;
    let dec_d_ff = req_usize(gguf, "stt.canary.decoder.d_ff")?;
    let dec_max_position = req_usize(gguf, "stt.canary.decoder.max_position")?;
    let dec_vocab_size = req_usize(gguf, "stt.canary.decoder.vocab_size")?;
    let dec_activation = gguf
        .get_str("stt.canary.decoder.activation")
        .ok_or_else(|| SessionError::Other("canary: missing stt.canary.decoder.activation".into()))?
        .to_string();
    let dec_has_encoder_decoder_proj = gguf
        .get_bool("stt.canary.decoder.encoder_decoder_proj")
        .unwrap_or(false);

    let prompt_format = gguf
        .get_str("stt.canary.tokenizer.prompt_format")
        .ok_or_else(|| SessionError::Other("canary: missing stt.canary.tokenizer.prompt_format".into()))?
        .to_string();
    let tokenizer_single_sp = gguf
        .get_bool("stt.canary.tokenizer.single_sp")
        .unwrap_or(false);

    let mut tok_lang_codes = Vec::new();
    let mut tok_lang_offsets = Vec::new();
    let mut tok_lang_sizes = Vec::new();
    if !tokenizer_single_sp {
        if let (Some(codes), Some(offs), Some(sizes)) = (
            gguf.get_string_array("stt.canary.tokenizer.lang_codes"),
            gguf.get_uint_array("stt.canary.tokenizer.lang_offsets"),
            gguf.get_uint_array("stt.canary.tokenizer.lang_sizes"),
        ) {
            if codes.len() == offs.len() && codes.len() == sizes.len() {
                tok_lang_codes = codes.into_iter().map(|s| s.to_string()).collect();
                tok_lang_offsets = offs.into_iter().map(|v| v as i32).collect();
                tok_lang_sizes = sizes.into_iter().map(|v| v as i32).collect();
            }
        }
    }

    let startoftranscript_id = get_token_id_kv(gguf, "stt.canary.special.startoftranscript_id")
        .ok_or_else(|| SessionError::Other("canary: missing startoftranscript_id".into()))?;
    let endoftext_id = get_token_id_kv(gguf, "stt.canary.special.endoftext_id")
        .ok_or_else(|| SessionError::Other("canary: missing endoftext_id".into()))?;
    let startofcontext_id = get_token_id_kv(gguf, "stt.canary.special.startofcontext_id").unwrap_or(-1);
    let pnc_id = get_token_id_kv(gguf, "stt.canary.special.pnc_id").unwrap_or(-1);
    let nopnc_id = get_token_id_kv(gguf, "stt.canary.special.nopnc_id").unwrap_or(-1);
    let noitn_id = get_token_id_kv(gguf, "stt.canary.special.noitn_id").unwrap_or(-1);
    let notimestamp_id = get_token_id_kv(gguf, "stt.canary.special.notimestamp_id").unwrap_or(-1);
    let nodiarize_id = get_token_id_kv(gguf, "stt.canary.special.nodiarize_id").unwrap_or(-1);
    let transcribe_id = get_token_id_kv(gguf, "stt.canary.special.transcribe_id").unwrap_or(-1);
    let translate_id = get_token_id_kv(gguf, "stt.canary.special.translate_id").unwrap_or(-1);

    let mut all_codes: Vec<String> = Vec::new();
    if let Some(c) = gguf.get_string_array("stt.canary.tokenizer.lang_codes") {
        all_codes.extend(c.into_iter().map(|s| s.to_string()));
    }
    if let Some(c) = gguf.get_string_array("general.languages") {
        all_codes.extend(c.into_iter().map(|s| s.to_string()));
    }
    let mut languages = Vec::new();
    let mut language_ids = Vec::new();
    let mut seen = Vec::new();
    for code in all_codes {
        if seen.contains(&code) {
            continue;
        }
        seen.push(code.clone());
        let key = format!("stt.canary.special.lang.{code}_id");
        if let Some(id) = get_token_id_kv(gguf, &key) {
            languages.push(code);
            language_ids.push(id);
        }
    }

    let translation_pairs = gguf
        .get_string_array("stt.translation.pairs")
        .map(|v| v.into_iter().map(|s| s.to_string()).collect())
        .unwrap_or_default();

    let eos_token_id = if tok.eos_id >= 0 {
        tok.eos_id
    } else {
        endoftext_id
    };

    let fe_sample_rate = req_usize(gguf, "stt.frontend.sample_rate")?;
    let fe_n_fft = req_usize(gguf, "stt.frontend.n_fft")?;
    let fe_win_length = req_usize(gguf, "stt.frontend.win_length")?;
    let fe_hop_length = req_usize(gguf, "stt.frontend.hop_length")?;
    let fe_pre_emphasis = gguf.get_f32("stt.frontend.pre_emphasis").unwrap_or(0.97);
    let fe_f_min = gguf.get_f32("stt.frontend.f_min").unwrap_or(0.0);
    let fe_f_max = gguf.get_f32("stt.frontend.f_max").unwrap_or(8000.0);
    let fe_pad_mode = match gguf.get_str("stt.frontend.pad_mode").unwrap_or("reflect") {
        "constant" => PadMode::Constant,
        _ => PadMode::Reflect,
    };

    let mut mel_cfg = MelConfig {
        sample_rate: fe_sample_rate,
        num_mels: enc.num_mels,
        n_fft: fe_n_fft,
        win_length: fe_win_length,
        hop_length: fe_hop_length,
        pre_emphasis: fe_pre_emphasis,
        f_min: fe_f_min,
        f_max: fe_f_max,
        pad_mode: fe_pad_mode,
        window_type: WindowType::HannSymmetric,
        normalize: NormalizeMode::PerFeature,
        ..MelConfig::default()
    };
    if let Ok(fb) = gguf.load_f32("frontend.mel_filterbank") {
        if fb.len() == enc.num_mels * (fe_n_fft / 2 + 1) {
            mel_cfg.filterbank = fb;
        }
    }

    let hp = CanaryHParams {
        enc,
        dec_n_layers,
        dec_d_model,
        dec_n_heads,
        dec_d_ff,
        dec_max_position,
        dec_vocab_size,
        dec_activation,
        dec_has_encoder_decoder_proj,
        prompt_format,
        tokenizer_single_sp,
        tok_lang_codes,
        tok_lang_offsets,
        tok_lang_sizes,
        eos_token_id,
        startoftranscript_id,
        startofcontext_id,
        pnc_id,
        nopnc_id,
        noitn_id,
        notimestamp_id,
        nodiarize_id,
        transcribe_id,
        translate_id,
        languages,
        language_ids,
        translation_pairs,
        fe_hop_length,
        fe_sample_rate,
    };
    Ok((hp, mel_cfg))
}

struct CanaryDecBlock<B: Backend> {
    norm1_w: Tensor<B, 1>,
    norm1_b: Tensor<B, 1>,
    self_q: crate::fast_linear::FastLinear<B>,
    self_k: crate::fast_linear::FastLinear<B>,
    self_v: crate::fast_linear::FastLinear<B>,
    self_o: crate::fast_linear::FastLinear<B>,

    norm2_w: Tensor<B, 1>,
    norm2_b: Tensor<B, 1>,
    cross_q: crate::fast_linear::FastLinear<B>,
    cross_k_w_t: FastLinear<B>,
    cross_k_b: Tensor<B, 1>,
    cross_v_w_t: FastLinear<B>,
    cross_v_b: Tensor<B, 1>,
    cross_o: crate::fast_linear::FastLinear<B>,

    norm3_w: Tensor<B, 1>,
    norm3_b: Tensor<B, 1>,
    ffn_up: crate::fast_linear::FastLinear<B>,
    ffn_down: crate::fast_linear::FastLinear<B>,
}

impl<B: Backend> CanaryDecBlock<B> {
    fn load(
        gguf: &GgufFile,
        idx: usize,
        d: usize,
        d_ff: usize,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let p = |s: &str| format!("dec.layer.{idx}.{s}");
        Ok(Self {
            norm1_w: load_vec1d(gguf, &p("norm1.weight"), d, device)?,
            norm1_b: load_vec1d(gguf, &p("norm1.bias"), d, device)?,
            self_q: crate::fast_linear::FastLinear::load(gguf, &p("self_attn.q.weight"), Some(&p("self_attn.q.bias")), d, d, device)?,
            self_k: crate::fast_linear::FastLinear::load(gguf, &p("self_attn.k.weight"), Some(&p("self_attn.k.bias")), d, d, device)?,
            self_v: crate::fast_linear::FastLinear::load(gguf, &p("self_attn.v.weight"), Some(&p("self_attn.v.bias")), d, d, device)?,
            self_o: crate::fast_linear::FastLinear::load(gguf, &p("self_attn.o.weight"), Some(&p("self_attn.o.bias")), d, d, device)?,

            norm2_w: load_vec1d(gguf, &p("norm2.weight"), d, device)?,
            norm2_b: load_vec1d(gguf, &p("norm2.bias"), d, device)?,
            cross_q: crate::fast_linear::FastLinear::load(gguf, &p("cross_attn.q.weight"), Some(&p("cross_attn.q.bias")), d, d, device)?,
            cross_k_w_t: load_linear_t(gguf, &p("cross_attn.k.weight"), d, d, device)?,
            cross_k_b: load_vec1d(gguf, &p("cross_attn.k.bias"), d, device)?,
            cross_v_w_t: load_linear_t(gguf, &p("cross_attn.v.weight"), d, d, device)?,
            cross_v_b: load_vec1d(gguf, &p("cross_attn.v.bias"), d, device)?,
            cross_o: crate::fast_linear::FastLinear::load(gguf, &p("cross_attn.o.weight"), Some(&p("cross_attn.o.bias")), d, d, device)?,

            norm3_w: load_vec1d(gguf, &p("norm3.weight"), d, device)?,
            norm3_b: load_vec1d(gguf, &p("norm3.bias"), d, device)?,
            ffn_up: crate::fast_linear::FastLinear::load(gguf, &p("ffn.up.weight"), Some(&p("ffn.up.bias")), d, d_ff, device)?,
            ffn_down: crate::fast_linear::FastLinear::load(gguf, &p("ffn.down.weight"), Some(&p("ffn.down.bias")), d_ff, d, device)?,
        })
    }
}

fn causal_mask<B: Backend>(n_tokens: usize, n_kv: usize, n_past: usize, device: &B::Device) -> Tensor<B, 3> {
    let mut data = vec![0.0f32; n_tokens * n_kv];
    for q in 0..n_tokens {
        let max_k = n_past + q;
        for k in (max_k + 1)..n_kv {
            data[q * n_kv + k] = -1e9;
        }
    }
    Tensor::<B, 3>::from_data(TensorData::new(data, [1, n_tokens, n_kv]), device)
}

pub struct Canary<B: Backend> {
    device: B::Device,
    hp: CanaryHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    encoder: FastConformerEncoder<B>,
    /// Decoder weights live on the host backend (see [`crate::to_backend`]).
    dec_device: <Cpu as Backend>::Device,
    dec: CanaryDec<Cpu>,
}

/// The transformer decoder, generic over the backend so LoRA training can
/// run it on the CPU autodiff backend (sharing the host weights).
struct CanaryDec<D: Backend> {
    token_w: Tensor<D, 2>, // [vocab, d_dec]
    pos_enc: Tensor<D, 2>, // [max_pos, d_dec]
    embed_norm_w: Tensor<D, 1>,
    embed_norm_b: Tensor<D, 1>,
    blocks: Vec<CanaryDecBlock<D>>,
    final_norm_w: Tensor<D, 1>,
    final_norm_b: Tensor<D, 1>,
    head: crate::fast_linear::FastLinear<D>, // [d_dec, vocab]
}

type SelfKv<D> = Vec<Option<(Tensor<D, 3>, Tensor<D, 3>)>>;

impl<D: Backend> CanaryDec<D> {
    /// Cross-attention K^T (contiguous `[h, hd, t_enc]`) and V (`[h, t_enc, hd]`) per layer.
    fn cross_kv(&self, hp: &CanaryHParams, enc_out: Tensor<D, 2>) -> Vec<(Tensor<D, 3>, Tensor<D, 3>)> {
        let [t_enc, _] = enc_out.dims();
        let h = hp.dec_n_heads;
        let hd = hp.dec_d_model / h;
        self.blocks
            .iter()
            .map(|blk| {
                let kc_t = linear_2d(enc_out.clone(), &blk.cross_k_w_t, Some(&blk.cross_k_b))
                    .reshape([t_enc, h, hd])
                    .permute([1, 2, 0])
                    .reshape([h, hd, t_enc]);
                let vc = linear_2d(enc_out.clone(), &blk.cross_v_w_t, Some(&blk.cross_v_b))
                    .reshape([t_enc, h, hd])
                    .swap_dims(0, 1)
                    .reshape([h, t_enc, hd]);
                (kc_t, vc)
            })
            .collect()
    }

    /// Logits `[rows, vocab]` of `token_ids` at `n_past` (every row, or the
    /// last one), updating `self_kv`.
    fn forward(
        &self,
        hp: &CanaryHParams,
        token_ids: &[i32],
        n_past: usize,
        self_kv: &mut [Option<(Tensor<D, 3>, Tensor<D, 3>)>],
        cross_kv: &[(Tensor<D, 3>, Tensor<D, 3>)],
        device: &D::Device,
        all_rows: bool,
    ) -> Tensor<D, 2> {
        let n_tokens = token_ids.len();
        let d = hp.dec_d_model;
        let h = hp.dec_n_heads;
        let hd = d / h;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let tok_t = Tensor::<D, 1, Int>::from_data(TensorData::new(token_ids.to_vec(), [n_tokens]), device);
        let pos_vec: Vec<i32> = (n_past..(n_past + n_tokens)).map(|p| p as i32).collect();
        let pos_t = Tensor::<D, 1, Int>::from_data(TensorData::new(pos_vec, [n_tokens]), device);

        let tok_emb = self.token_w.clone().select(0, tok_t);
        let pos_emb = self.pos_enc.clone().select(0, pos_t);
        let mut x = layer_norm_2d(tok_emb + pos_emb, &self.embed_norm_w, &self.embed_norm_b, K_LAYER_NORM_EPS);

        let n_kv = n_past + n_tokens;
        let mask = if n_tokens > 1 { Some(causal_mask(n_tokens, n_kv, n_past, device)) } else { None };

        for (il, blk) in self.blocks.iter().enumerate() {
            // 1. Self-attention
            let xn = layer_norm_2d(x.clone(), &blk.norm1_w, &blk.norm1_b, K_LAYER_NORM_EPS);
            let q = blk.self_q.forward(xn.clone()).reshape([n_tokens, h, hd]).swap_dims(0, 1);
            let k_new = blk.self_k.forward(xn.clone()).reshape([n_tokens, h, hd]).swap_dims(0, 1);
            let v_new = blk.self_v.forward(xn).reshape([n_tokens, h, hd]).swap_dims(0, 1);

            let (k_all, v_all) = match self_kv[il].take() {
                Some((kp, vp)) => (Tensor::cat(vec![kp, k_new], 1), Tensor::cat(vec![vp, v_new], 1)),
                None => (k_new, v_new),
            };
            self_kv[il] = Some((k_all.clone(), v_all.clone()));

            let mut scores = q.mm_scaled(k_all.swap_dims(1, 2), scale);
            if let Some(m) = &mask {
                scores = scores + m.clone();
            }
            let attn = softmax(scores, 2);
            let o = attn.mm(v_all).swap_dims(0, 1).reshape([n_tokens, d]);
            x = x + blk.self_o.forward(o);

            // 2. Cross-attention (kc_t is pre-transposed contiguous [h, hd, t_enc])
            let xn = layer_norm_2d(x.clone(), &blk.norm2_w, &blk.norm2_b, K_LAYER_NORM_EPS);
            let q = blk.cross_q.forward(xn).reshape([n_tokens, h, hd]).swap_dims(0, 1);
            let (ref kc_t, ref vc) = cross_kv[il];
            let scores = q.mm_scaled(kc_t.clone(), scale);
            let attn = softmax(scores, 2);
            let o = attn.mm(vc.clone()).swap_dims(0, 1).reshape([n_tokens, d]);
            x = x + blk.cross_o.forward(o);

            // 3. FFN
            let xn = layer_norm_2d(x.clone(), &blk.norm3_w, &blk.norm3_b, K_LAYER_NORM_EPS);
            let ff = blk.ffn_up.forward(xn);
            let ff = if hp.dec_activation == "relu" { relu(ff) } else { silu(ff) };
            x = x + blk.ffn_down.forward(ff);
        }

        // Final norm + LM head (on the last position only when decoding).
        let rows = if all_rows { x } else { x.slice([(n_tokens - 1)..n_tokens, 0..d]) };
        let rows = layer_norm_2d(rows, &self.final_norm_w, &self.final_norm_b, K_LAYER_NORM_EPS);
        self.head.forward(rows)
    }

    /// One decoding step for several sequences in lockstep: token `ids[b]`
    /// at position `pos[b]` of sequence `b`. The linears, norms and head run
    /// on all rows at once; self- and cross-attention per sequence over its
    /// own caches. Logits `[B, vocab]`.
    fn step_batch(
        &self,
        hp: &CanaryHParams,
        ids: &[i32],
        pos: &[usize],
        self_kv: &mut [&mut SelfKv<D>],
        cross_kv: &[&[(Tensor<D, 3>, Tensor<D, 3>)]],
        device: &D::Device,
    ) -> Tensor<D, 2> {
        let nb = ids.len();
        let d = hp.dec_d_model;
        let h = hp.dec_n_heads;
        let hd = d / h;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let tok_t = Tensor::<D, 1, Int>::from_data(TensorData::new(ids.to_vec(), [nb]), device);
        let pos_v: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
        let pos_t = Tensor::<D, 1, Int>::from_data(TensorData::new(pos_v, [nb]), device);
        let emb = self.token_w.clone().select(0, tok_t) + self.pos_enc.clone().select(0, pos_t);
        let mut x = layer_norm_2d(emb, &self.embed_norm_w, &self.embed_norm_b, K_LAYER_NORM_EPS);
        let row = |t: &Tensor<D, 2>, b: usize| t.clone().slice([b..b + 1, 0..d]).reshape([1, h, hd]).swap_dims(0, 1);
        for (il, blk) in self.blocks.iter().enumerate() {
            let xn = layer_norm_2d(x.clone(), &blk.norm1_w, &blk.norm1_b, K_LAYER_NORM_EPS);
            let (q, k, v) = (blk.self_q.forward(xn.clone()), blk.self_k.forward(xn.clone()), blk.self_v.forward(xn));
            let outs: Vec<Tensor<D, 2>> = (0..nb)
                .map(|b| {
                    let (k_all, v_all) = match self_kv[b][il].take() {
                        Some((kp, vp)) => (Tensor::cat(vec![kp, row(&k, b)], 1), Tensor::cat(vec![vp, row(&v, b)], 1)),
                        None => (row(&k, b), row(&v, b)),
                    };
                    self_kv[b][il] = Some((k_all.clone(), v_all.clone()));
                    let attn = softmax(row(&q, b).mm_scaled(k_all.swap_dims(1, 2), scale), 2);
                    attn.mm(v_all).swap_dims(0, 1).reshape([1, d])
                })
                .collect();
            x = x + blk.self_o.forward(Tensor::cat(outs, 0));

            let xn = layer_norm_2d(x.clone(), &blk.norm2_w, &blk.norm2_b, K_LAYER_NORM_EPS);
            let q = blk.cross_q.forward(xn);
            let outs: Vec<Tensor<D, 2>> = (0..nb)
                .map(|b| {
                    let (ref kc_t, ref vc) = cross_kv[b][il];
                    let attn = softmax(row(&q, b).mm_scaled(kc_t.clone(), scale), 2);
                    attn.mm(vc.clone()).swap_dims(0, 1).reshape([1, d])
                })
                .collect();
            x = x + blk.cross_o.forward(Tensor::cat(outs, 0));

            let xn = layer_norm_2d(x.clone(), &blk.norm3_w, &blk.norm3_b, K_LAYER_NORM_EPS);
            let ff = blk.ffn_up.forward(xn);
            let ff = if hp.dec_activation == "relu" { relu(ff) } else { silu(ff) };
            x = x + blk.ffn_down.forward(ff);
        }
        let rows = layer_norm_2d(x, &self.final_norm_w, &self.final_norm_b, K_LAYER_NORM_EPS);
        self.head.forward(rows)
    }

    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<D>)> {
        let mut out = Vec::new();
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("dec.layer.{i}.{s}.weight");
            out.push((p("self_attn.q"), &mut b.self_q));
            out.push((p("self_attn.k"), &mut b.self_k));
            out.push((p("self_attn.v"), &mut b.self_v));
            out.push((p("self_attn.o"), &mut b.self_o));
            out.push((p("cross_attn.q"), &mut b.cross_q));
            out.push((p("cross_attn.k"), &mut b.cross_k_w_t));
            out.push((p("cross_attn.v"), &mut b.cross_v_w_t));
            out.push((p("cross_attn.o"), &mut b.cross_o));
            out.push((p("ffn.up"), &mut b.ffn_up));
            out.push((p("ffn.down"), &mut b.ffn_down));
        }
        out.push(("dec.head.weight".into(), &mut self.head));
        out
    }
}

impl CanaryDec<Cpu> {
    /// The decoder on the CPU autodiff backend, sharing the linears' weights.
    fn to_autodiff(&self) -> CanaryDec<crate::qlora::Ad> {
        use crate::qlora::Ad;
        let dev = Default::default();
        let t1 = |x: &Tensor<Cpu, 1>| crate::to_backend::<1, Cpu, Ad>(x.clone(), &dev);
        let t2 = |x: &Tensor<Cpu, 2>| crate::to_backend::<2, Cpu, Ad>(x.clone(), &dev);
        CanaryDec {
            token_w: t2(&self.token_w),
            pos_enc: t2(&self.pos_enc),
            embed_norm_w: t1(&self.embed_norm_w),
            embed_norm_b: t1(&self.embed_norm_b),
            blocks: self
                .blocks
                .iter()
                .map(|b| CanaryDecBlock {
                    norm1_w: t1(&b.norm1_w),
                    norm1_b: t1(&b.norm1_b),
                    self_q: b.self_q.to_autodiff(),
                    self_k: b.self_k.to_autodiff(),
                    self_v: b.self_v.to_autodiff(),
                    self_o: b.self_o.to_autodiff(),
                    norm2_w: t1(&b.norm2_w),
                    norm2_b: t1(&b.norm2_b),
                    cross_q: b.cross_q.to_autodiff(),
                    cross_k_w_t: b.cross_k_w_t.to_autodiff(),
                    cross_k_b: t1(&b.cross_k_b),
                    cross_v_w_t: b.cross_v_w_t.to_autodiff(),
                    cross_v_b: t1(&b.cross_v_b),
                    cross_o: b.cross_o.to_autodiff(),
                    norm3_w: t1(&b.norm3_w),
                    norm3_b: t1(&b.norm3_b),
                    ffn_up: b.ffn_up.to_autodiff(),
                    ffn_down: b.ffn_down.to_autodiff(),
                })
                .collect(),
            final_norm_w: t1(&self.final_norm_w),
            final_norm_b: t1(&self.final_norm_b),
            head: self.head.to_autodiff(),
        }
    }
}

impl<B: Backend> Canary<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let tok = Tokenizer::from_gguf(gguf)?;
        let (hp, mel_cfg) = read_canary_hparams(gguf, &tok)?;
        let mel = MelFrontend::new(mel_cfg);

        let proj_out = if hp.dec_has_encoder_decoder_proj {
            Some(hp.dec_d_model)
        } else {
            None
        };
        let enc_cfg = FastConformerConfig {
            n_layers: hp.enc.n_layers,
            d_model: hp.enc.d_model,
            n_heads: hp.enc.n_heads,
            d_ff: hp.enc.d_ff,
            conv_kernel: hp.enc.conv_kernel,
            subsampling_factor: hp.enc.subsampling_factor,
            subsampling_channels: hp.enc.subsampling_channels,
            pos_emb_max_len: hp.enc.pos_emb_max_len,
            num_mels: hp.enc.num_mels,
        };
        let encoder = FastConformerEncoder::load(gguf, enc_cfg, proj_out, device)?;

        let dec_device = <Cpu as Backend>::Device::default();
        let d = hp.dec_d_model;
        let vocab = hp.dec_vocab_size;
        let (tok_v, td0, td1) = gguf.load_matrix("dec.embed.token.weight")?;
        if td0 != d || td1 != vocab {
            return Err(SessionError::Other(format!(
                "canary: dec.embed.token.weight [{td0},{td1}] expected [{d},{vocab}]"
            )));
        }
        let dec_token_w = Tensor::<Cpu, 2>::from_data(TensorData::new(tok_v, [vocab, d]), &dec_device);

        let (pos_v, pd0, pd1) = gguf.load_matrix("dec.embed.pos_enc")?;
        if pd0 != d || pd1 != hp.dec_max_position {
            return Err(SessionError::Other(format!(
                "canary: dec.embed.pos_enc [{pd0},{pd1}] expected [{d},{}]",
                hp.dec_max_position
            )));
        }
        let dec_pos_enc =
            Tensor::<Cpu, 2>::from_data(TensorData::new(pos_v, [hp.dec_max_position, d]), &dec_device);
        let dec_embed_norm_w = load_vec1d(gguf, "dec.embed.norm.weight", d, &dec_device)?;
        let dec_embed_norm_b = load_vec1d(gguf, "dec.embed.norm.bias", d, &dec_device)?;

        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(CanaryDecBlock::load(gguf, i, d, hp.dec_d_ff, &dec_device)?);
        }
        let dec_final_norm_w = load_vec1d(gguf, "dec.norm.weight", d, &dec_device)?;
        let dec_final_norm_b = load_vec1d(gguf, "dec.norm.bias", d, &dec_device)?;
        let head = crate::fast_linear::FastLinear::load(
            gguf,
            "dec.head.weight",
            Some("dec.head.bias"),
            d,
            vocab,
            &dec_device,
        )?;

        Ok(Self {
            device: device.clone(),
            dec_device,
            hp,
            tok,
            mel,
            encoder,
            dec: CanaryDec {
                token_w: dec_token_w,
                pos_enc: dec_pos_enc,
                embed_norm_w: dec_embed_norm_w,
                embed_norm_b: dec_embed_norm_b,
                blocks: dec_blocks,
                final_norm_w: dec_final_norm_w,
                final_norm_b: dec_final_norm_b,
                head,
            },
        })
    }

    fn find_lang_id(&self, lang: &str) -> Option<i32> {
        self.hp
            .languages
            .iter()
            .zip(self.hp.language_ids.iter())
            .find(|(l, _)| l.as_str() == lang)
            .map(|(_, &id)| id)
    }

    /// Token ids of `text` in `lang`: its sub-vocabulary of an aggregate
    /// tokenizer, or the single SentencePiece model.
    fn encode_text(&self, text: &str, lang: &str) -> Result<Vec<i32>, SessionError> {
        let (lo, hi) = if self.hp.tokenizer_single_sp || self.hp.tok_lang_codes.is_empty() {
            (0, -1)
        } else {
            let i = self.hp.tok_lang_codes.iter().position(|c| c == lang).ok_or_else(|| {
                SessionError::Unsupported(format!("canary: no sub-vocab for language '{lang}'"))
            })?;
            let lo = self.hp.tok_lang_offsets[i];
            (lo, lo + self.hp.tok_lang_sizes[i])
        };
        Ok(self.tok.encode_sentencepiece_bpe(text, lo, hi, !self.hp.tokenizer_single_sp))
    }

    fn build_prompt(&self, params: &RunParams) -> Result<Vec<i32>, SessionError> {
        let src_lang = params.language.as_deref().unwrap_or("en");
        let is_translate = params.task == Task::Translate;
        // transcribe.cpp canary_target_language: the target language only
        // under translation, otherwise the source.
        let tgt_lang = match params.target_language.as_deref() {
            Some(t) if is_translate => t,
            _ => src_lang,
        };
        let src_id = self.find_lang_id(src_lang).ok_or_else(|| {
            SessionError::Unsupported(format!("canary: unsupported language '{src_lang}'"))
        })?;
        let tgt_id = self.find_lang_id(tgt_lang).ok_or_else(|| {
            SessionError::Unsupported(format!("canary: unsupported target language '{tgt_lang}'"))
        })?;
        if is_translate && !self.hp.translation_pairs.is_empty() {
            let pair = format!("{src_lang}>{tgt_lang}");
            if !self.hp.translation_pairs.iter().any(|p| p == &pair) {
                return Err(SessionError::Unsupported(format!(
                    "canary: translation pair '{pair}' not supported"
                )));
            }
        }
        let pnc = params.pnc.resolve(true);
        if self.hp.prompt_format == "canary2" {
            let emo_id = self
                .tok
                .find("<|emo:undefined|>")
                .ok_or_else(|| SessionError::Other("canary: missing <|emo:undefined|>".into()))?;
            let mut ids = Vec::with_capacity(16);
            if self.hp.tokenizer_single_sp {
                let sp = self
                    .tok
                    .find("\u{2581}")
                    .ok_or_else(|| SessionError::Other("canary: missing U+2581".into()))?;
                ids.push(sp);
            }
            ids.push(self.hp.startofcontext_id);
            ids.push(self.hp.startoftranscript_id);
            ids.push(emo_id);
            ids.push(src_id);
            ids.push(tgt_id);
            ids.push(if pnc { self.hp.pnc_id } else { self.hp.nopnc_id });
            ids.push(self.hp.noitn_id);
            ids.push(self.hp.notimestamp_id);
            ids.push(self.hp.nodiarize_id);
            if let Some(prefix) = params.prefix.as_deref().map(str::trim) {
                if !prefix.is_empty() {
                    ids.extend(self.encode_text(prefix, tgt_lang)?);
                }
            }
            Ok(ids)
        } else {
            let task_id = if is_translate && self.hp.translate_id >= 0 {
                self.hp.translate_id
            } else {
                self.hp.transcribe_id
            };
            let pnc_slot = if pnc { self.hp.pnc_id } else { self.hp.nopnc_id };
            Ok(vec![
                self.hp.startoftranscript_id,
                src_id,
                task_id,
                tgt_id,
                pnc_slot,
            ])
        }
    }

    fn decode_step(
        &self,
        token_ids: &[i32],
        n_past: usize,
        self_kv: &mut [Option<(Tensor<Cpu, 3>, Tensor<Cpu, 3>)>],
        cross_kv: &[(Tensor<Cpu, 3>, Tensor<Cpu, 3>)],
        temperature: f32,
        rng: &mut crate::SampleRng,
    ) -> i32 {
        let logits = self.dec.forward(&self.hp, token_ids, n_past, self_kv, cross_kv, &self.dec_device, false);
        let data = crate::host_vec(&logits);
        crate::sample_f32(&data, temperature, rng)
    }

    /// Encoder output `[t_enc, d_dec]` of one clip (host decoder backend).
    fn encode_clip(&self, audio: &[f32]) -> Result<Tensor<Cpu, 2>, SessionError> {
        let mel_res = self.mel.compute(audio, None);
        let (mel_buf, mel_frames) = drop_nemo_padding_frame(&mel_res.mel, mel_res.n_mels, mel_res.n_frames, audio.len(), self.hp.fe_hop_length);
        if self.hp.enc.pos_emb_max_len > 0 {
            let t_pred = predict_t_enc(mel_frames, self.hp.enc.subsampling_factor);
            if t_pred > self.hp.enc.pos_emb_max_len {
                return Err(SessionError::Other(format!("canary: input too long ({t_pred} > {} encoder frames)", self.hp.enc.pos_emb_max_len)));
            }
        }
        let enc_out = self.encoder.encode(&mel_buf, mel_res.n_mels, mel_frames, &self.device);
        Ok(crate::to_backend::<2, B, Cpu>(enc_out, &self.dec_device))
    }
}

/// LoRA training of the decoder (encoder on its inference path).
pub(crate) struct CanaryTrainer {
    model: Canary<Cpu>,
    dec: CanaryDec<crate::qlora::Ad>,
}

impl CanaryTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        let model = Canary::<Cpu>::load(gguf, &Default::default())?;
        let dec = model.dec.to_autodiff();
        Ok(CanaryTrainer { model, dec })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for CanaryTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.dec.linears_mut()
    }

    /// Cross-entropy of `text` + end token after the task prompt for the
    /// sample's language (English when none).
    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.model;
        let lang = language.unwrap_or("en");
        let params = RunParams { language: Some(lang.to_string()), ..Default::default() };
        let mut seq = m.build_prompt(&params)?;
        let n_prompt = seq.len();
        let text_ids = m.encode_text(text.trim(), lang)?;
        if text_ids.is_empty() {
            return Err(SessionError::Other("canary: empty training transcript".into()));
        }
        seq.extend(text_ids);
        seq.push(m.hp.eos_token_id);
        if seq.len() > m.hp.dec_max_position {
            return Err(SessionError::Other(format!("canary: transcript of {} tokens exceeds the decoder's {}", seq.len(), m.hp.dec_max_position)));
        }
        let dev = Default::default();
        let enc = crate::to_backend::<2, Cpu, crate::qlora::Ad>(m.encode_clip(audio)?, &dev);
        let cross = self.dec.cross_kv(&m.hp, enc);
        let mut self_kv: SelfKv<crate::qlora::Ad> = vec![None; self.dec.blocks.len()];
        let n_in = seq.len() - 1;
        let logits = self.dec.forward(&m.hp, &seq[..n_in], 0, &mut self_kv, &cross, &dev, true);
        Ok(crate::lora_train::target_xent(logits, n_prompt - 1, &seq[n_prompt..], &dev))
    }
}

impl<B: Backend> Session for Canary<B> {
    fn arch(&self) -> &'static str {
        "canary"
    }

    fn supports(&self, feature: Feature) -> bool {
        match feature {
            Feature::Pnc => true,
            // canary2's user_prefix turn: transcript text to continue from.
            Feature::Prefix => {
                self.hp.prompt_format == "canary2"
                    && (self.hp.tokenizer_single_sp || !self.hp.tok_lang_codes.is_empty())
            }
            _ => false,
        }
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("canary: empty audio".into()));
        }
        let prompt_ids = self.build_prompt(params)?;
        if prompt_ids.len() >= self.hp.dec_max_position {
            return Err(SessionError::Other(format!(
                "canary: prompt len {} exceeds dec_max_position {}",
                prompt_ids.len(),
                self.hp.dec_max_position
            )));
        }

        let mel_res = self.mel.compute(audio, None);
        let (mel_buf, mel_frames) = drop_nemo_padding_frame(
            &mel_res.mel,
            mel_res.n_mels,
            mel_res.n_frames,
            audio.len(),
            self.hp.fe_hop_length,
        );
        if self.hp.enc.pos_emb_max_len > 0 {
            let t_pred = predict_t_enc(mel_frames, self.hp.enc.subsampling_factor);
            if t_pred > self.hp.enc.pos_emb_max_len {
                return Err(SessionError::Other(format!(
                    "canary: input too long ({t_pred} > {} encoder frames)",
                    self.hp.enc.pos_emb_max_len
                )));
            }
        }

        let mut n_generated = 0usize;
        let mut aborted = false;
        let mut tr = stamp_result(
            || {
                let enc_out = self.encoder.encode(&mel_buf, mel_res.n_mels, mel_frames, &self.device);
                let enc_out = crate::to_backend::<2, B, Cpu>(enc_out, &self.dec_device);
                let cross_kv = self.dec.cross_kv(&self.hp, enc_out);

                let mut self_kv: SelfKv<Cpu> = vec![None; self.dec.blocks.len()];
                let max_new = params
                    .max_tokens
                    .unwrap_or(K_GEN_RESERVE)
                    .min(self.hp.dec_max_position.saturating_sub(prompt_ids.len()));

                let mut rng = crate::SampleRng::new(0x4341_4e41_5201);
                let mut next = self.decode_step(&prompt_ids, 0, &mut self_kv, &cross_kv, params.temperature, &mut rng);
                let mut generated = Vec::new();
                let mut n_past = prompt_ids.len();
                while next != self.hp.eos_token_id && generated.len() < max_new {
                    if params.aborted() {
                        aborted = true;
                        break;
                    }
                    generated.push(next);
                    if generated.len() >= max_new {
                        break;
                    }
                    next = self.decode_step(&[next], n_past, &mut self_kv, &cross_kv, params.temperature, &mut rng);
                    n_past += 1;
                }
                n_generated = generated.len();

                let raw = self.tok.decode(&generated);
                let clean_ids: Vec<i32> = generated
                    .into_iter()
                    .filter(|&id| params.keep_special_tags || !self.tok.is_strippable_special(id))
                    .collect();
                let text = self.tok.decode(&clean_ids).trim().to_string();
                let duration = audio.len() as f64 / self.hp.fe_sample_rate as f64;
                let mut tr = Transcript::new(text.clone());
                tr.raw_text = Some(raw);
                tr.language = Some(params.language.clone().unwrap_or_else(|| "en".into()));
                if !text.is_empty() {
                    tr.segments.push(Segment {
                        start: 0.0,
                        end: duration,
                        text,
                        words: Vec::new(),
                        speaker: None,
                    });
                }
                Ok(tr)
            },
            0,
        )?;
        if tr.decode_secs > 0.0 {
            tr.tokens_per_second = n_generated as f64 / tr.decode_secs;
        }
        transcribe_core::session::partial(Ok(tr), aborted)
    }

    /// Clips encoded and prefilled one by one, then decoded in lockstep
    /// (transcribe.cpp's batched canary decode). A single clip takes `run`.
    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        if audios.len() <= 1 {
            return audios.iter().map(|a| self.run(a, params)).collect();
        }
        struct Seq {
            cross: Vec<(Tensor<Cpu, 3>, Tensor<Cpu, 3>)>,
            kv: SelfKv<Cpu>,
            pos: usize,
            next: i32,
            generated: Vec<i32>,
            max_new: usize,
            done: bool,
            t0: Instant,
            rng: crate::SampleRng,
        }
        let t_start = Instant::now();
        let prepared: Vec<Result<Seq, SessionError>> = audios
            .iter()
            .enumerate()
            .map(|(seq_idx, audio)| {
                if audio.is_empty() {
                    return Err(SessionError::Other("canary: empty audio".into()));
                }
                let t0 = Instant::now();
                let prompt_ids = self.build_prompt(params)?;
                if prompt_ids.len() >= self.hp.dec_max_position {
                    return Err(SessionError::Other(format!("canary: prompt len {} exceeds dec_max_position {}", prompt_ids.len(), self.hp.dec_max_position)));
                }
                let cross = self.dec.cross_kv(&self.hp, self.encode_clip(audio)?);
                let mut kv: SelfKv<Cpu> = vec![None; self.dec.blocks.len()];
                let max_new = params.max_tokens.unwrap_or(K_GEN_RESERVE).min(self.hp.dec_max_position.saturating_sub(prompt_ids.len()));
                let mut rng = crate::SampleRng::new(0x4341_4e41_5202 ^ (seq_idx as u64 + 1));
                let next = self.decode_step(&prompt_ids, 0, &mut kv, &cross, params.temperature, &mut rng);
                Ok(Seq { cross, kv, pos: prompt_ids.len(), next, generated: Vec::new(), max_new, done: false, t0, rng })
            })
            .collect();
        let mut seqs: Vec<Seq> = Vec::new();
        let mut slot = Vec::with_capacity(prepared.len());
        let mut results: Vec<Option<Result<Transcript, SessionError>>> = Vec::with_capacity(prepared.len());
        for r in prepared {
            match r {
                Ok(s) => {
                    slot.push(Some(seqs.len()));
                    seqs.push(s);
                    results.push(None);
                }
                Err(e) => {
                    slot.push(None);
                    results.push(Some(Err(e)));
                }
            }
        }
        // Same stop rules as `run`: a token is kept unless it is EOS, and a
        // sequence stops at its budget.
        let eos = self.hp.eos_token_id;
        for s in seqs.iter_mut() {
            s.done = s.next == eos || s.max_new == 0;
        }
        let mut aborted = false;
        loop {
            let mut live: Vec<usize> = Vec::new();
            for (i, s) in seqs.iter_mut().enumerate() {
                if s.done {
                    continue;
                }
                s.generated.push(s.next);
                if s.generated.len() >= s.max_new {
                    s.done = true;
                } else {
                    live.push(i);
                }
            }
            if live.is_empty() {
                break;
            }
            if params.aborted() {
                aborted = true;
                break;
            }
            let ids: Vec<i32> = live.iter().map(|&i| seqs[i].next).collect();
            let pos: Vec<usize> = live.iter().map(|&i| seqs[i].pos).collect();
            let logits = {
                // `live` is exactly the sequences not done, in order.
                let (mut kvs, crosses): (Vec<&mut SelfKv<Cpu>>, Vec<&[(Tensor<Cpu, 3>, Tensor<Cpu, 3>)]>) =
                    seqs.iter_mut().filter(|s| !s.done).map(|s| (&mut s.kv, s.cross.as_slice())).unzip();
                crate::host_vec(&self.dec.step_batch(&self.hp, &ids, &pos, &mut kvs, &crosses, &self.dec_device))
            };
            let vocab = logits.len() / live.len();
            for (j, &i) in live.iter().enumerate() {
                let s = &mut seqs[i];
                s.next = crate::sample_f32(&logits[j * vocab..(j + 1) * vocab], params.temperature, &mut s.rng);
                s.pos += 1;
                s.done = s.next == eos;
            }
        }
        let duration = |a: &[f32]| a.len() as f64 / self.hp.fe_sample_rate as f64;
        let mut seqs = seqs.into_iter();
        results
            .into_iter()
            .zip(slot)
            .zip(audios)
            .map(|((r, sl), audio)| {
                if sl.is_none() {
                    return r.expect("error kept for a failed clip");
                }
                let s = seqs.next().expect("one sequence per prepared clip");
                let raw = self.tok.decode(&s.generated);
                let clean: Vec<i32> = s.generated.iter().copied().filter(|&id| params.keep_special_tags || !self.tok.is_strippable_special(id)).collect();
                let text = self.tok.decode(&clean).trim().to_string();
                let mut tr = Transcript::new(text.clone());
                tr.raw_text = Some(raw);
                tr.language = Some(params.language.clone().unwrap_or_else(|| "en".into()));
                if !text.is_empty() {
                    tr.segments.push(Segment { start: 0.0, end: duration(audio), text, words: Vec::new(), speaker: None });
                }
                tr.decode_secs = s.t0.elapsed().as_secs_f64().min(t_start.elapsed().as_secs_f64());
                if tr.decode_secs > 0.0 {
                    tr.tokens_per_second = s.generated.len() as f64 / tr.decode_secs;
                }
                transcribe_core::session::partial(Ok(tr), aborted)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    #[test]
    fn predict_t_enc_matches_cpp() {
        assert_eq!(predict_t_enc(0, 8), 0);
        assert_eq!(predict_t_enc(1, 8), 1);
        assert_eq!(predict_t_enc(8, 8), 1);
        assert_eq!(predict_t_enc(9, 8), 2);
        assert_eq!(predict_t_enc(100, 8), 13);
        assert_eq!(predict_t_enc(1100, 8), 138);
    }

    #[test]
    fn rel_shift_aligns_relative_offsets() {
        let device = <Cpu as Backend>::Device::default();
        let t = 3usize;
        let pos_len = 2 * t - 1;
        let mut data = Vec::new();
        for _q in 0..t {
            for j in 0..pos_len {
                data.push(j as f32);
            }
        }
        let x = Tensor::<Cpu, 3>::from_data(TensorData::new(data, [1, t, pos_len]), &device);
        let out = rel_shift(x, &device).to_data();
        let s = out.as_slice::<f32>().unwrap();
        for q in 0..t {
            for k in 0..t {
                let expected = (t - 1) as f32 - q as f32 + k as f32;
                assert_eq!(s[q * t + k], expected, "mismatch at q={q}, k={k}");
            }
        }
    }
}
