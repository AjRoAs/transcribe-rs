//! MedASR (Google LASR-CTC) family — pure Rust port
//! of `transcribe.cpp/src/arch/medasr/`.
//!
//! Encoder-CTC Conformer with NeoX RoPE, 4x subsampling stem
//! (`dense_0 -> ReLU -> conv_0(s=2) -> ReLU -> conv_1(s=2) -> ReLU -> dense_1`),
//! bias=false LayerNorms/linears, load-time fused BatchNorm in the conv module,
//! scaled macaron FF [1.5, 0.5] and conv [2.0, 1.0] residuals, and a k=1 CTC head.

use crate::fast_linear::{FastLinear, LinExt};
use transcribe_core::tensor::activation::relu;
use crate::fast_ops::sigmoid;
use crate::fast_ops::silu;
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, Transcript, Word,
};
use transcribe_core::tokenizer::Tokenizer;

const BN_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
pub struct MedAsrHParams {
    pub enc_n_layers: usize,
    pub enc_hidden: usize,
    pub enc_n_heads: usize,
    pub enc_n_kv_heads: usize,
    pub enc_head_dim: usize,
    pub enc_intermediate: usize,
    pub enc_conv_kernel: usize,
    pub enc_conv_resid_w0: f32,
    pub enc_conv_resid_w1: f32,
    pub enc_ff_resid_w0: f32,
    pub enc_ff_resid_w1: f32,
    pub enc_layer_norm_eps: f32,
    pub enc_max_pos_emb: usize,
    pub enc_rope_theta: f32,
    pub enc_num_mel_bins: usize,
    pub enc_sub_kernel: usize,
    pub enc_sub_stride: usize,
    pub enc_sub_channels: usize,
    pub enc_sub_n_layers: usize,
    pub ctc_vocab_size: usize,
    pub ctc_blank_id: i32,
    pub fe_sample_rate: usize,
    pub fe_num_mels: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_log_clamp_min: f32,
    pub fe_mel_lower_hz: f32,
    pub fe_mel_upper_hz: f32,
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("medasr: missing u32 KV '{key}'")))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    gguf.get_f32(key)
        .ok_or_else(|| SessionError::Other(format!("medasr: missing f32 KV '{key}'")))
}

fn read_hparams(gguf: &GgufFile) -> Result<MedAsrHParams, SessionError> {
    let enc_n_layers = req_u32(gguf, "stt.medasr.encoder.n_layers")?;
    let enc_hidden = req_u32(gguf, "stt.medasr.encoder.hidden")?;
    let enc_n_heads = req_u32(gguf, "stt.medasr.encoder.n_heads")?;
    let enc_n_kv_heads = req_u32(gguf, "stt.medasr.encoder.n_kv_heads")?;
    let enc_head_dim = req_u32(gguf, "stt.medasr.encoder.head_dim")?;
    let enc_intermediate = req_u32(gguf, "stt.medasr.encoder.intermediate")?;
    let enc_conv_kernel = req_u32(gguf, "stt.medasr.encoder.conv_kernel")?;
    let enc_conv_resid_w0 = req_f32(gguf, "stt.medasr.encoder.conv_residual_w0")?;
    let enc_conv_resid_w1 = req_f32(gguf, "stt.medasr.encoder.conv_residual_w1")?;
    let enc_ff_resid_w0 = req_f32(gguf, "stt.medasr.encoder.ff_residual_w0")?;
    let enc_ff_resid_w1 = req_f32(gguf, "stt.medasr.encoder.ff_residual_w1")?;
    let enc_layer_norm_eps = req_f32(gguf, "stt.medasr.encoder.layer_norm_eps")?;
    let enc_max_pos_emb = req_u32(gguf, "stt.medasr.encoder.max_pos_emb")?;
    let enc_rope_theta = req_f32(gguf, "stt.medasr.encoder.rope_theta")?;
    let enc_rope_type = gguf.get_str("stt.medasr.encoder.rope_type").unwrap_or("default");
    if enc_rope_type != "default" {
        return Err(SessionError::Other(format!("medasr: unsupported rope_type '{enc_rope_type}'")));
    }
    let enc_num_mel_bins = req_u32(gguf, "stt.medasr.encoder.num_mel_bins")?;
    let enc_sub_kernel = req_u32(gguf, "stt.medasr.encoder.sub_kernel")?;
    let enc_sub_stride = req_u32(gguf, "stt.medasr.encoder.sub_stride")?;
    let enc_sub_channels = req_u32(gguf, "stt.medasr.encoder.sub_channels")?;
    let enc_sub_n_layers = req_u32(gguf, "stt.medasr.encoder.sub_n_layers")?;
    if enc_n_heads == 0 || enc_hidden % enc_n_heads != 0 {
        return Err(SessionError::Other("medasr: hidden not divisible by n_heads".into()));
    }
    if enc_sub_n_layers != 2 || enc_sub_stride != 2 {
        return Err(SessionError::Other("medasr: only 2 stride-2 subsampling convs supported".into()));
    }
    let ctc_vocab_size = req_u32(gguf, "stt.medasr.ctc.vocab_size")?;
    let ctc_blank_id = req_u32(gguf, "stt.medasr.ctc.blank_id")? as i32;
    let fe_sample_rate = req_u32(gguf, "stt.frontend.sample_rate")?;
    let fe_num_mels = req_u32(gguf, "stt.frontend.num_mels")?;
    let fe_n_fft = req_u32(gguf, "stt.frontend.n_fft")?;
    let fe_win_length = req_u32(gguf, "stt.frontend.win_length")?;
    let fe_hop_length = req_u32(gguf, "stt.frontend.hop_length")?;
    let fe_log_clamp_min = req_f32(gguf, "stt.frontend.log_clamp_min")?;
    let fe_mel_lower_hz = req_f32(gguf, "stt.frontend.mel_lower_hz")?;
    let fe_mel_upper_hz = req_f32(gguf, "stt.frontend.mel_upper_hz")?;

    Ok(MedAsrHParams {
        enc_n_layers,
        enc_hidden,
        enc_n_heads,
        enc_n_kv_heads,
        enc_head_dim,
        enc_intermediate,
        enc_conv_kernel,
        enc_conv_resid_w0,
        enc_conv_resid_w1,
        enc_ff_resid_w0,
        enc_ff_resid_w1,
        enc_layer_norm_eps,
        enc_max_pos_emb,
        enc_rope_theta,
        enc_num_mel_bins,
        enc_sub_kernel,
        enc_sub_stride,
        enc_sub_channels,
        enc_sub_n_layers,
        ctc_vocab_size,
        ctc_blank_id,
        fe_sample_rate,
        fe_num_mels,
        fe_n_fft,
        fe_win_length,
        fe_hop_length,
        fe_log_clamp_min,
        fe_mel_lower_hz,
        fe_mel_upper_hz,
    })
}

fn load_t1<B: Backend>(gguf: &GgufFile, name: &str, len: usize, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!("medasr: tensor '{name}' len {} != {len}", v.len())));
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
            "medasr: tensor '{name}' len {} != {out_ch}*{in_ch}*{k}",
            v.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(v, [out_ch, in_ch, k]), device))
}

struct Subsampling<B: Backend> {
    dense0_w_t: FastLinear<B>,
    dense0_b: Tensor<B, 1>,
    conv0_w: Tensor<B, 3>,
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 3>,
    conv1_b: Tensor<B, 1>,
    dense1_w_t: FastLinear<B>,
    dense1_b: Tensor<B, 1>,
}

struct ConformerBlock<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    ff1_up_t: FastLinear<B>,
    ff1_down_t: FastLinear<B>,
    norm_attn_w: Tensor<B, 1>,
    attn_q_t: FastLinear<B>,
    attn_k_t: FastLinear<B>,
    attn_v_t: FastLinear<B>,
    attn_o_t: FastLinear<B>,
    norm_conv_w: Tensor<B, 1>,
    conv_pw1_t: FastLinear<B>,
    conv_dw_w: Tensor<B, 3>, // [d_model, 1, k]
    conv_bn_scale: Tensor<B, 1>,
    conv_bn_bias: Tensor<B, 1>,
    conv_pw2_t: FastLinear<B>,
    norm_ff2_w: Tensor<B, 1>,
    ff2_up_t: FastLinear<B>,
    ff2_down_t: FastLinear<B>,
    norm_post_w: Tensor<B, 1>,
}

fn lasr_layer_norm<B: Backend>(x: Tensor<B, 2>, scale: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(scale), None, eps, crate::fast_ops::LnScale::MulRecip) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1);
    let normed = centered * (var + eps).sqrt().recip();
    normed * scale.clone().unsqueeze_dim::<2>(0)
}

fn apply_rope_neox<B: Backend>(
    x: Tensor<B, 3>, // [T, H, hd]
    cos: &Tensor<B, 3>, // [T, 1, hd/2]
    sin: &Tensor<B, 3>, // [T, 1, hd/2]
) -> Tensor<B, 3> {
    let [t, h, hd] = x.dims();
    let half = hd / 2;
    let x1 = x.clone().slice([0..t, 0..h, 0..half]);
    let x2 = x.slice([0..t, 0..h, half..hd]);
    let r1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let r2 = x2 * cos.clone() + x1 * sin.clone();
    Tensor::cat(vec![r1, r2], 2)
}

fn build_rope_tables<B: Backend>(
    t: usize,
    hd: usize,
    theta: f32,
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let half = hd / 2;
    let mut cos_v = Vec::with_capacity(t * half);
    let mut sin_v = Vec::with_capacity(t * half);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / (theta as f64).powf((2 * i) as f64 / (hd as f64)))
        .collect();
    for p in 0..t {
        for &f in &inv_freq {
            let ang = (p as f64) * f;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    let cos = Tensor::from_data(TensorData::new(cos_v, [t, 1, half]), device);
    let sin = Tensor::from_data(TensorData::new(sin_v, [t, 1, half]), device);
    (cos, sin)
}

pub fn decode_ctc_greedy(logits: &[f32], vocab: usize, t_enc: usize, blank_id: i32) -> (Vec<i32>, Vec<usize>) {
    decode_ctc_greedy_boost(logits, vocab, t_enc, blank_id, None)
}

fn decode_ctc_greedy_boost(
    logits: &[f32],
    vocab: usize,
    t_enc: usize,
    blank_id: i32,
    boost: Option<&transcribe_core::phrase_boost::PhraseBoost>,
) -> (Vec<i32>, Vec<usize>) {
    let mut tokens = Vec::new();
    let mut frames = Vec::new();
    let mut prev: i32 = -1;
    let mut boost_state = transcribe_core::phrase_boost::ROOT;
    let mut scratch = Vec::new();
    for t in 0..t_enc {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let best = match boost {
            Some(b) => b.biased_argmax(boost_state, row, blank_id as usize, &mut scratch),
            None => {
                let mut best = 0usize;
                let mut best_v = row[0];
                for (v, &val) in row.iter().enumerate().skip(1) {
                    if val > best_v {
                        best_v = val;
                        best = v;
                    }
                }
                best
            }
        };
        let best_i = best as i32;
        if best_i == blank_id {
            prev = -1;
            continue;
        }
        if best_i == prev {
            continue;
        }
        prev = best_i;
        // skip_special_tokens=True: drop ids 1 (<s>), 2 (</s>), 3 (<unk>).
        if best_i == 1 || best_i == 2 || best_i == 3 {
            continue;
        }
        if let Some(b) = boost {
            boost_state = b.next(boost_state, best_i);
        }
        tokens.push(best_i);
        frames.push(t);
    }
    (tokens, frames)
}

pub struct MedAsr<B: Backend> {
    hp: MedAsrHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    sub: Subsampling<B>,
    blocks: Vec<ConformerBlock<B>>,
    enc_out_norm_w: Tensor<B, 1>,
    ctc_proj_w_t: FastLinear<B>,
    ctc_proj_b: Tensor<B, 1>,
    device: B::Device,
}

impl<B: Backend> MedAsr<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = read_hparams(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;

        let n_freq = hp.fe_n_fft / 2 + 1;
        let raw_fb = gguf.load_f32("frontend.mel_filterbank")?;
        if raw_fb.len() != hp.fe_num_mels * n_freq {
            return Err(SessionError::Other("medasr: bad frontend.mel_filterbank len".into()));
        }
        // Transpose [n_freq, n_mels] -> [n_mels, n_freq] for MelConfig.
        let mut filterbank = vec![0.0f32; hp.fe_num_mels * n_freq];
        for k in 0..n_freq {
            for mi in 0..hp.fe_num_mels {
                filterbank[mi * n_freq + k] = raw_fb[k * hp.fe_num_mels + mi];
            }
        }
        let mel = MelFrontend::new(MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: 0.0,
            f_min: hp.fe_mel_lower_hz,
            f_max: hp.fe_mel_upper_hz,
            pad_mode: PadMode::None,
            window_type: WindowType::HannSymmetric,
            normalize: NormalizeMode::None,
            global_log_mel_max: 0.0,
            filterbank,
            log_clamp_min: hp.fe_log_clamp_min,
            top_db: 0.0,
            nemo_seq_len_ceil: false,
        });

        let d = hp.enc_hidden;
        let dff = hp.enc_intermediate;
        let sub_k = hp.enc_sub_kernel;
        let sub_c = hp.enc_sub_channels;
        let sub = Subsampling {
            dense0_w_t: load_lin(gguf, "enc.subsampling.dense_0.weight", hp.enc_num_mel_bins, d, device)?,
            dense0_b: load_t1(gguf, "enc.subsampling.dense_0.bias", d, device)?,
            conv0_w: load_conv1d(gguf, "enc.subsampling.conv_0.weight", sub_k, d, d, device)?,
            conv0_b: load_t1(gguf, "enc.subsampling.conv_0.bias", d, device)?,
            conv1_w: load_conv1d(gguf, "enc.subsampling.conv_1.weight", sub_k, d, sub_c, device)?,
            conv1_b: load_t1(gguf, "enc.subsampling.conv_1.bias", sub_c, device)?,
            dense1_w_t: load_lin(gguf, "enc.subsampling.dense_1.weight", sub_c, d, device)?,
            dense1_b: load_t1(gguf, "enc.subsampling.dense_1.bias", d, device)?,
        };

        let mut blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            // Fuse BatchNorm at load time.
            let bn_w = gguf.load_f32(&format!("{p}.conv_bn.weight"))?;
            let bn_b = gguf.load_f32(&format!("{p}.conv_bn.bias"))?;
            let bn_mean = gguf.load_f32(&format!("{p}.conv_bn.running_mean"))?;
            let bn_var = gguf.load_f32(&format!("{p}.conv_bn.running_var"))?;
            let mut scale = Vec::with_capacity(d);
            let mut bias = Vec::with_capacity(d);
            for c in 0..d {
                let s = bn_w[c] / (bn_var[c] + BN_EPS).sqrt();
                scale.push(s);
                bias.push(bn_b[c] - bn_mean[c] * s);
            }
            blocks.push(ConformerBlock {
                norm_ff1_w: load_t1(gguf, &format!("{p}.norm_ff1.weight"), d, device)?,
                ff1_up_t: load_lin(gguf, &format!("{p}.ff1_up.weight"), d, dff, device)?,
                ff1_down_t: load_lin(gguf, &format!("{p}.ff1_down.weight"), dff, d, device)?,
                norm_attn_w: load_t1(gguf, &format!("{p}.norm_attn.weight"), d, device)?,
                attn_q_t: load_lin(gguf, &format!("{p}.attn_q.weight"), d, d, device)?,
                attn_k_t: load_lin(gguf, &format!("{p}.attn_k.weight"), d, d, device)?,
                attn_v_t: load_lin(gguf, &format!("{p}.attn_v.weight"), d, d, device)?,
                attn_o_t: load_lin(gguf, &format!("{p}.attn_o.weight"), d, d, device)?,
                norm_conv_w: load_t1(gguf, &format!("{p}.norm_conv.weight"), d, device)?,
                conv_pw1_t: load_lin(gguf, &format!("{p}.conv_pointwise1.weight"), d, 2 * d, device)?,
                conv_dw_w: load_conv1d(gguf, &format!("{p}.conv_depthwise.weight"), hp.enc_conv_kernel, 1, d, device)?,
                conv_bn_scale: Tensor::from_data(TensorData::new(scale, [d]), device),
                conv_bn_bias: Tensor::from_data(TensorData::new(bias, [d]), device),
                conv_pw2_t: load_lin(gguf, &format!("{p}.conv_pointwise2.weight"), d, d, device)?,
                norm_ff2_w: load_t1(gguf, &format!("{p}.norm_ff2.weight"), d, device)?,
                ff2_up_t: load_lin(gguf, &format!("{p}.ff2_up.weight"), d, dff, device)?,
                ff2_down_t: load_lin(gguf, &format!("{p}.ff2_down.weight"), dff, d, device)?,
                norm_post_w: load_t1(gguf, &format!("{p}.norm_post.weight"), d, device)?,
            });
        }

        let enc_out_norm_w = load_t1(gguf, "enc.out_norm.weight", d, device)?;
        let ctc_proj_w_t = load_lin(gguf, "ctc.proj.weight", d, hp.ctc_vocab_size, device)?;
        let ctc_proj_b = load_t1(gguf, "ctc.proj.bias", hp.ctc_vocab_size, device)?;

        Ok(Self {
            hp,
            tok,
            mel,
            sub,
            blocks,
            enc_out_norm_w,
            ctc_proj_w_t,
            ctc_proj_b,
            device: device.clone(),
        })
    }

    /// CTC logits `[T_enc, vocab]` of one clip (`None` when too short).
    fn logits(&self, audio: &[f32]) -> Option<Tensor<B, 2>> {
        transcribe_core::timing::encode(|| {
            let mel_res = self.mel.compute(audio, None);
            if mel_res.n_frames < self.hp.enc_sub_kernel {
                return None;
            }
            // Transpose [n_mels, T_mel] -> [T_mel, n_mels]
            let mut t_major = vec![0.0f32; mel_res.n_frames * mel_res.n_mels];
            for mi in 0..mel_res.n_mels {
                for t in 0..mel_res.n_frames {
                    t_major[t * mel_res.n_mels + mi] = mel_res.mel[mi * mel_res.n_frames + t];
                }
            }
            let mel_in = Tensor::<B, 2>::from_data(TensorData::new(t_major, [mel_res.n_frames, mel_res.n_mels]), &self.device);
            let mut x = self.run_subsampling(mel_in);
            let t_enc = x.dims()[0];
            if t_enc == 0 {
                return None;
            }
            let hd = self.hp.enc_hidden / self.hp.enc_n_heads;
            let (cos, sin) = build_rope_tables(t_enc, hd, self.hp.enc_rope_theta, &self.device);
            for b in &self.blocks {
                x = self.run_block(b, x, &cos, &sin);
            }
            x = lasr_layer_norm(x, &self.enc_out_norm_w, self.hp.enc_layer_norm_eps);
            Some(x.lin(&self.ctc_proj_w_t) + self.ctc_proj_b.clone().unsqueeze_dim::<2>(0))
        })
    }

    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<B>)> {
        let mut out = vec![
            ("enc.subsampling.dense_0.weight".to_string(), &mut self.sub.dense0_w_t),
            ("enc.subsampling.dense_1.weight".to_string(), &mut self.sub.dense1_w_t),
        ];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            out.push((p("ff1_up"), &mut b.ff1_up_t));
            out.push((p("ff1_down"), &mut b.ff1_down_t));
            out.push((p("attn_q"), &mut b.attn_q_t));
            out.push((p("attn_k"), &mut b.attn_k_t));
            out.push((p("attn_v"), &mut b.attn_v_t));
            out.push((p("attn_o"), &mut b.attn_o_t));
            out.push((p("conv_pointwise1"), &mut b.conv_pw1_t));
            out.push((p("conv_pointwise2"), &mut b.conv_pw2_t));
            out.push((p("ff2_up"), &mut b.ff2_up_t));
            out.push((p("ff2_down"), &mut b.ff2_down_t));
        }
        out.push(("ctc.proj.weight".to_string(), &mut self.ctc_proj_w_t));
        out
    }

    fn run_subsampling(&self, mel_t_major: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = relu(
            mel_t_major.lin(&self.sub.dense0_w_t)
                + self.sub.dense0_b.clone().unsqueeze_dim::<2>(0),
        );
        // [T, d] -> [1, d, T]
        let x = x.transpose().unsqueeze_dim::<3>(0);
        let opts = ConvOptions::new([self.hp.enc_sub_stride], [0], [1], 1);
        let x = relu(conv1d(x, self.sub.conv0_w.clone(), Some(self.sub.conv0_b.clone()), opts.clone()));
        let x = relu(conv1d(x, self.sub.conv1_w.clone(), Some(self.sub.conv1_b.clone()), opts));
        // [1, sub_c, T_enc] -> [T_enc, sub_c]
        let x = x.squeeze::<2>(0).transpose();
        x.lin(&self.sub.dense1_w_t) + self.sub.dense1_b.clone().unsqueeze_dim::<2>(0)
    }

    fn run_block(&self, b: &ConformerBlock<B>, mut x: Tensor<B, 2>, cos: &Tensor<B, 3>, sin: &Tensor<B, 3>) -> Tensor<B, 2> {
        let eps = self.hp.enc_layer_norm_eps;
        let d = self.hp.enc_hidden;
        let n_heads = self.hp.enc_n_heads;
        let hd = d / n_heads;
        let scale = (hd as f32).sqrt().recip();
        let t = x.dims()[0];

        // Macaron FF1
        let y = lasr_layer_norm(x.clone(), &b.norm_ff1_w, eps);
        let y = silu(y.lin(&b.ff1_up_t)).lin(&b.ff1_down_t);
        x = x * self.hp.enc_ff_resid_w0 + y * self.hp.enc_ff_resid_w1;

        // Self-attention with NeoX RoPE
        let y = lasr_layer_norm(x.clone(), &b.norm_attn_w, eps);
        let q = apply_rope_neox(y.clone().lin(&b.attn_q_t).reshape([t, n_heads, hd]), cos, sin);
        let k = apply_rope_neox(y.clone().lin(&b.attn_k_t).reshape([t, n_heads, hd]), cos, sin);
        let v = y.lin(&b.attn_v_t).reshape([t, n_heads, hd]);
        // [H, T, hd]
        let q = q.swap_dims(0, 1);
        let k_t = k.swap_dims(0, 1).swap_dims(1, 2); // [H, hd, T]
        let v = v.swap_dims(0, 1);
        let o = crate::fast_ops::attention_heads(q, k_t.swap_dims(1, 2), v, scale);
        x = x + o.lin(&b.attn_o_t);

        // Conv module (GLU + asymmetric-pad depthwise conv + fused BN + SiLU + pw2)
        let y = lasr_layer_norm(x.clone(), &b.norm_conv_w, eps);
        let pw1 = y.lin(&b.conv_pw1_t); // [T, 2*d]
        let a = pw1.clone().slice([0..t, 0..d]);
        let g = sigmoid(pw1.slice([0..t, d..2 * d]));
        let gated = (a * g).transpose().unsqueeze_dim::<3>(0); // [1, d, T]

        let k_sz = self.hp.enc_conv_kernel;
        let pad_l = (k_sz - 1) / 2;
        let pad_r = k_sz - 1 - pad_l;
        let padded = if pad_l > 0 || pad_r > 0 {
            let mut parts = Vec::with_capacity(3);
            if pad_l > 0 {
                parts.push(Tensor::zeros([1, d, pad_l], &self.device));
            }
            parts.push(gated);
            if pad_r > 0 {
                parts.push(Tensor::zeros([1, d, pad_r], &self.device));
            }
            Tensor::cat(parts, 2)
        } else {
            gated
        };
        let dw = conv1d(
            padded,
            b.conv_dw_w.clone(),
            None,
            ConvOptions::new([1], [0], [1], d),
        )
        .squeeze::<2>(0)
        .transpose(); // [T, d]
        let dw = silu(
            dw * b.conv_bn_scale.clone().unsqueeze_dim::<2>(0)
                + b.conv_bn_bias.clone().unsqueeze_dim::<2>(0),
        );
        let y = dw.lin(&b.conv_pw2_t);
        x = x * self.hp.enc_conv_resid_w0 + y * self.hp.enc_conv_resid_w1;

        // Macaron FF2
        let y = lasr_layer_norm(x.clone(), &b.norm_ff2_w, eps);
        let y = silu(y.lin(&b.ff2_up_t)).lin(&b.ff2_down_t);
        x = x * self.hp.enc_ff_resid_w0 + y * self.hp.enc_ff_resid_w1;

        lasr_layer_norm(x, &b.norm_post_w, eps)
    }
}

/// LoRA training with the CTC loss (whole model in the CPU autodiff graph,
/// weights in their GGUF storage).
pub(crate) struct MedAsrTrainer {
    m: MedAsr<crate::qlora::Ad>,
}

impl MedAsrTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(MedAsrTrainer { m: MedAsr::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for MedAsrTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        // SentencePiece unigram (scores are log-probs), dummy-prefix ▁.
        let mut targets = m.tok.encode_unigram(text.trim(), true);
        if targets.is_empty() {
            return Err(SessionError::Other("medasr: empty training transcript".into()));
        }
        // The CTC path ends in `</s>` (dropped from the text on output).
        if m.tok.eos_id >= 0 {
            targets.push(m.tok.eos_id);
        }
        let logits = m.logits(audio).ok_or_else(|| SessionError::Other("medasr: training clip too short".into()))?;
        crate::lora_train::ctc_loss(logits, &targets, m.hp.ctc_blank_id, &m.device)
    }
}

impl<B: Backend> Session for MedAsr<B> {
    fn arch(&self) -> &'static str {
        "medasr"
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
                    let ids = self.tok.encode_unigram(term, true);
                    if !ids.is_empty() && !ids.iter().any(|&id| self.tok.is_unknown(id)) {
                        phrases.push(ids);
                    }
                    let lower = term.to_lowercase();
                    if lower != *term {
                        let ids = self.tok.encode_unigram(&lower, true);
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
                let Some(logits_t) = self.logits(audio) else {
                    return Ok(Transcript::new(String::new()));
                };
                let t_enc = logits_t.dims()[0];
                if params.aborted() {
                    return Err(SessionError::aborted_empty());
                }
                let logits: Vec<f32> = crate::host_vec(&logits_t);
                let (tokens, frames) = decode_ctc_greedy_boost(
                    &logits,
                    self.hp.ctc_vocab_size,
                    t_enc,
                    self.hp.ctc_blank_id,
                    boost.as_ref(),
                );
                n_tokens = tokens.len();
                let text = self.tok.decode(&tokens).trim().to_string();
                let sec_per_frame = (self.hp.fe_hop_length * 4) as f64 / (self.hp.fe_sample_rate as f64);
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
                    language: Some("en".into()),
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
    fn test_decode_ctc_greedy_collapses_and_skips_specials() {
        // vocab=6: 0=blank, 1=<s>, 2=</s>, 3=<unk>, 4='a', 5='b'
        let vocab = 6;
        let seq = [1, 4, 4, 0, 4, 5, 5, 2, 3];
        let mut logits = vec![-10.0f32; seq.len() * vocab];
        for (t, &tok) in seq.iter().enumerate() {
            logits[t * vocab + tok] = 10.0;
        }
        let (tokens, frames) = decode_ctc_greedy(&logits, vocab, seq.len(), 0);
        assert_eq!(tokens, vec![4, 4, 5]);
        assert_eq!(frames, vec![1, 4, 5]);
    }
}
