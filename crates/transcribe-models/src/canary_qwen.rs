//! NVIDIA Canary-Qwen SALM family (canary-qwen-2.5b).
//!
//! Port of transcribe.cpp's `src/arch/canary_qwen/` (FastConformer perception encoder
//! + Linear(1024 -> 2048) projection + Qwen3-1.7B causal LM decoder).

use burn::tensor::activation::{silu, softmax};
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

use crate::canary::{
    drop_nemo_padding_frame, load_linear_t, load_vec1d, predict_t_enc, FastConformerConfig,
    FastConformerEncoder,
};

const K_GEN_RESERVE: usize = 512;

struct CanaryQwenHParams {
    enc: FastConformerConfig,
    perception_output_dim: usize,
    dec_n_layers: usize,
    dec_hidden: usize,
    dec_intermediate: usize,
    dec_n_heads: usize,
    dec_n_kv_heads: usize,
    dec_head_dim: usize,
    dec_max_position: usize,
    dec_vocab_size: usize,
    dec_rms_norm_eps: f32,
    dec_rope_theta: f32,
    eos_token_id: i32,
    fe_hop_length: usize,
    fe_sample_rate: usize,
}

fn req_usize(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("canary_qwen: missing {key}")))
}

fn read_hparams(gguf: &GgufFile, tok: &Tokenizer) -> Result<(CanaryQwenHParams, MelConfig), SessionError> {
    let enc = FastConformerConfig {
        n_layers: req_usize(gguf, "stt.canary_qwen.encoder.n_layers")?,
        d_model: req_usize(gguf, "stt.canary_qwen.encoder.d_model")?,
        n_heads: req_usize(gguf, "stt.canary_qwen.encoder.n_heads")?,
        d_ff: req_usize(gguf, "stt.canary_qwen.encoder.d_ff")?,
        conv_kernel: req_usize(gguf, "stt.canary_qwen.encoder.conv_kernel")?,
        subsampling_factor: req_usize(gguf, "stt.canary_qwen.encoder.subsampling_factor")?,
        subsampling_channels: req_usize(gguf, "stt.canary_qwen.encoder.subsampling_channels")?,
        pos_emb_max_len: req_usize(gguf, "stt.canary_qwen.encoder.pos_emb_max_len")?,
        num_mels: req_usize(gguf, "stt.frontend.num_mels")?,
    };
    if enc.subsampling_factor != 8 || enc.num_mels != 128 {
        return Err(SessionError::Unsupported(format!(
            "canary_qwen: unsupported subsampling_factor={} num_mels={}",
            enc.subsampling_factor, enc.num_mels
        )));
    }

    let dec_n_layers = req_usize(gguf, "stt.canary_qwen.decoder.n_layers")?;
    let dec_hidden = req_usize(gguf, "stt.canary_qwen.decoder.hidden_size")?;
    let dec_intermediate = req_usize(gguf, "stt.canary_qwen.decoder.intermediate_size")?;
    let dec_n_heads = req_usize(gguf, "stt.canary_qwen.decoder.n_heads")?;
    let dec_n_kv_heads = req_usize(gguf, "stt.canary_qwen.decoder.n_kv_heads")?;
    let dec_head_dim = req_usize(gguf, "stt.canary_qwen.decoder.head_dim")?;
    let dec_max_position = req_usize(gguf, "stt.canary_qwen.decoder.max_position_embeddings")?;
    let dec_vocab_size = req_usize(gguf, "stt.canary_qwen.decoder.vocab_size")?;
    let dec_rms_norm_eps = gguf
        .get_f32("stt.canary_qwen.decoder.rms_norm_eps")
        .unwrap_or(1e-6);
    let dec_rope_theta = gguf
        .get_f32("stt.canary_qwen.decoder.rope_theta")
        .unwrap_or(1_000_000.0);
    let perception_output_dim = gguf
        .get_u32("stt.canary_qwen.perception.output_dim")
        .map(|v| v as usize)
        .unwrap_or(dec_hidden);

    if dec_n_heads % dec_n_kv_heads != 0 || dec_n_heads * dec_head_dim != dec_hidden {
        return Err(SessionError::Other("canary_qwen: invalid decoder head geometry".into()));
    }
    if perception_output_dim != dec_hidden {
        return Err(SessionError::Other(
            "canary_qwen: perception_output_dim != dec_hidden".into(),
        ));
    }

    let eos_token_id = if tok.eos_id >= 0 {
        tok.eos_id
    } else {
        tok.find("<|im_end|>").ok_or_else(|| {
            SessionError::Other("canary_qwen: missing eos_token_id / <|im_end|>".into())
        })?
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

    let hp = CanaryQwenHParams {
        enc,
        perception_output_dim,
        dec_n_layers,
        dec_hidden,
        dec_intermediate,
        dec_n_heads,
        dec_n_kv_heads,
        dec_head_dim,
        dec_max_position,
        dec_vocab_size,
        dec_rms_norm_eps,
        dec_rope_theta,
        eos_token_id,
        fe_hop_length,
        fe_sample_rate,
    };
    Ok((hp, mel_cfg))
}

fn rms_norm_2d<B: Backend>(x: Tensor<B, 2>, weight: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    let ms = x.clone().powf_scalar(2.0).mean_dim(1);
    let inv = (ms + eps).sqrt().recip();
    x * inv * weight.clone().unsqueeze_dim::<2>(0)
}

fn rms_norm_3d<B: Backend>(x: Tensor<B, 3>, weight: &Tensor<B, 1>, eps: f32) -> Tensor<B, 3> {
    let ms = x.clone().powf_scalar(2.0).mean_dim(2);
    let inv = (ms + eps).sqrt().recip();
    let [d] = weight.dims();
    x * inv * weight.clone().reshape([1, 1, d])
}

/// NeoX-style RoPE on [H, T, D].
fn apply_rope_neox<B: Backend>(
    x: Tensor<B, 3>,
    n_past: usize,
    theta: f32,
    device: &B::Device,
) -> Tensor<B, 3> {
    let [h, t, d] = x.dims();
    let half = d / 2;
    let mut cos_v = Vec::with_capacity(t * half);
    let mut sin_v = Vec::with_capacity(t * half);
    for pos in n_past..(n_past + t) {
        let p = pos as f32;
        for j in 0..half {
            let freq = p / theta.powf((2 * j) as f32 / d as f32);
            cos_v.push(freq.cos());
            sin_v.push(freq.sin());
        }
    }
    let cos = Tensor::<B, 3>::from_data(TensorData::new(cos_v, [1, t, half]), device);
    let sin = Tensor::<B, 3>::from_data(TensorData::new(sin_v, [1, t, half]), device);
    let x0 = x.clone().slice([0..h, 0..t, 0..half]);
    let x1 = x.slice([0..h, 0..t, half..d]);
    let o0 = x0.clone() * cos.clone() - x1.clone() * sin.clone();
    let o1 = x0 * sin + x1 * cos;
    Tensor::cat(vec![o0, o1], 2)
}

fn repeat_kv<B: Backend>(x: Tensor<B, 3>, n_rep: usize) -> Tensor<B, 3> {
    if n_rep == 1 {
        return x;
    }
    let [n_kv, t, d] = x.dims();
    x.unsqueeze_dim::<4>(1)
        .repeat_dim(1, n_rep)
        .reshape([n_kv * n_rep, t, d])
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

struct QwenDecBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    norm_ffn_w: Tensor<B, 1>,
    attn_q_w_t: Tensor<B, 2>,
    attn_k_w_t: Tensor<B, 2>,
    attn_v_w_t: Tensor<B, 2>,
    attn_o_w_t: Tensor<B, 2>,
    attn_q_norm: Tensor<B, 1>,
    attn_k_norm: Tensor<B, 1>,
    ffn_gate_w_t: Tensor<B, 2>,
    ffn_up_w_t: Tensor<B, 2>,
    ffn_down_w_t: Tensor<B, 2>,
}

impl<B: Backend> QwenDecBlock<B> {
    fn load(
        gguf: &GgufFile,
        idx: usize,
        hp: &CanaryQwenHParams,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let hidden = hp.dec_hidden;
        let kv_dim = hp.dec_n_kv_heads * hp.dec_head_dim;
        let inter = hp.dec_intermediate;
        let p = |s: &str| format!("dec.blocks.{idx}.{s}");
        Ok(Self {
            norm_attn_w: load_vec1d(gguf, &p("norm_attn.weight"), hidden, device)?,
            norm_ffn_w: load_vec1d(gguf, &p("norm_ffn.weight"), hidden, device)?,
            attn_q_w_t: load_linear_t(gguf, &p("attn.q.weight"), hidden, hidden, device)?,
            attn_k_w_t: load_linear_t(gguf, &p("attn.k.weight"), hidden, kv_dim, device)?,
            attn_v_w_t: load_linear_t(gguf, &p("attn.v.weight"), hidden, kv_dim, device)?,
            attn_o_w_t: load_linear_t(gguf, &p("attn.o.weight"), hidden, hidden, device)?,
            attn_q_norm: load_vec1d(gguf, &p("attn.q_norm.weight"), hp.dec_head_dim, device)?,
            attn_k_norm: load_vec1d(gguf, &p("attn.k_norm.weight"), hp.dec_head_dim, device)?,
            ffn_gate_w_t: load_linear_t(gguf, &p("ffn.gate.weight"), hidden, inter, device)?,
            ffn_up_w_t: load_linear_t(gguf, &p("ffn.up.weight"), hidden, inter, device)?,
            ffn_down_w_t: load_linear_t(gguf, &p("ffn.down.weight"), inter, hidden, device)?,
        })
    }
}

pub struct CanaryQwen<B: Backend> {
    device: B::Device,
    hp: CanaryQwenHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    encoder: FastConformerEncoder<B>,
    token_w: Tensor<B, 2>, // [vocab, hidden], tied with lm_head
    dec_blocks: Vec<QwenDecBlock<B>>,
    dec_final_norm_w: Tensor<B, 1>,
    prompt_prefix_ids: Vec<i32>,
    prompt_suffix_ids: Vec<i32>,
}

impl<B: Backend> CanaryQwen<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let tok = Tokenizer::from_gguf(gguf)?;
        let (hp, mel_cfg) = read_hparams(gguf, &tok)?;
        let mel = MelFrontend::new(mel_cfg);

        let im_start = tok
            .find("<|im_start|>")
            .ok_or_else(|| SessionError::Other("canary_qwen: missing <|im_start|>".into()))?;
        let im_end = tok
            .find("<|im_end|>")
            .ok_or_else(|| SessionError::Other("canary_qwen: missing <|im_end|>".into()))?;
        let mut prompt_prefix_ids = vec![im_start];
        prompt_prefix_ids.extend(tok.encode("user\nTranscribe the following: ")?);
        let mut prompt_suffix_ids = vec![im_end];
        prompt_suffix_ids.extend(tok.encode("\n")?);
        prompt_suffix_ids.push(im_start);
        prompt_suffix_ids.extend(tok.encode("assistant\n")?);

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
        let encoder =
            FastConformerEncoder::load(gguf, enc_cfg, Some(hp.perception_output_dim), device)?;

        let (tok_v, td0, td1) = gguf.load_matrix("dec.token_embd.weight")?;
        if td0 != hp.dec_hidden || td1 != hp.dec_vocab_size {
            return Err(SessionError::Other(format!(
                "canary_qwen: dec.token_embd.weight [{td0},{td1}] expected [{},{}]",
                hp.dec_hidden, hp.dec_vocab_size
            )));
        }
        let token_w = Tensor::<B, 2>::from_data(
            TensorData::new(tok_v, [hp.dec_vocab_size, hp.dec_hidden]),
            device,
        );
        let dec_final_norm_w = load_vec1d(gguf, "dec.output_norm.weight", hp.dec_hidden, device)?;

        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(QwenDecBlock::load(gguf, i, &hp, device)?);
        }

        Ok(Self {
            device: device.clone(),
            hp,
            tok,
            mel,
            encoder,
            token_w,
            dec_blocks,
            dec_final_norm_w,
            prompt_prefix_ids,
            prompt_suffix_ids,
        })
    }

    fn decode_embeds(
        &self,
        mut x: Tensor<B, 2>,
        n_past: usize,
        kv_cache: &mut [Option<(Tensor<B, 3>, Tensor<B, 3>)>],
    ) -> i32 {
        let [n_tokens, hidden] = x.dims();
        let nh = self.hp.dec_n_heads;
        let nkv = self.hp.dec_n_kv_heads;
        let hd = self.hp.dec_head_dim;
        let n_rep = nh / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let eps = self.hp.dec_rms_norm_eps;
        let n_kv = n_past + n_tokens;
        let mask = if n_tokens > 1 {
            Some(causal_mask(n_tokens, n_kv, n_past, &self.device))
        } else {
            None
        };

        for (il, blk) in self.dec_blocks.iter().enumerate() {
            let xn = rms_norm_2d(x.clone(), &blk.norm_attn_w, eps);
            let q = xn
                .clone()
                .matmul(blk.attn_q_w_t.clone())
                .reshape([n_tokens, nh, hd])
                .swap_dims(0, 1);
            let k = xn
                .clone()
                .matmul(blk.attn_k_w_t.clone())
                .reshape([n_tokens, nkv, hd])
                .swap_dims(0, 1);
            let v_new = xn
                .matmul(blk.attn_v_w_t.clone())
                .reshape([n_tokens, nkv, hd])
                .swap_dims(0, 1);

            let q = rms_norm_3d(q, &blk.attn_q_norm, eps);
            let k = rms_norm_3d(k, &blk.attn_k_norm, eps);
            let q = apply_rope_neox(q, n_past, self.hp.dec_rope_theta, &self.device);
            let k_new = apply_rope_neox(k, n_past, self.hp.dec_rope_theta, &self.device);

            let (k_all, v_all) = match kv_cache[il].take() {
                Some((kp, vp)) => (
                    Tensor::cat(vec![kp, k_new], 1),
                    Tensor::cat(vec![vp, v_new], 1),
                ),
                None => (k_new, v_new),
            };
            kv_cache[il] = Some((k_all.clone(), v_all.clone()));

            let k_rep = repeat_kv(k_all, n_rep);
            let v_rep = repeat_kv(v_all, n_rep);
            let mut scores = q.matmul(k_rep.swap_dims(1, 2)) * scale;
            if let Some(m) = &mask {
                scores = scores + m.clone();
            }
            let attn = softmax(scores, 2);
            let o = attn.matmul(v_rep).swap_dims(0, 1).reshape([n_tokens, hidden]);
            let o = o.matmul(blk.attn_o_w_t.clone());
            x = x + o;

            // SwiGLU FFN
            let xn = rms_norm_2d(x.clone(), &blk.norm_ffn_w, eps);
            let gate = silu(xn.clone().matmul(blk.ffn_gate_w_t.clone()));
            let up = xn.matmul(blk.ffn_up_w_t.clone());
            let ff = (gate * up).matmul(blk.ffn_down_w_t.clone());
            x = x + ff;
        }

        let x_last = x.slice([(n_tokens - 1)..n_tokens, 0..hidden]);
        let x_last = rms_norm_2d(x_last, &self.dec_final_norm_w, eps);
        let logits = x_last.matmul(self.token_w.clone().transpose());
        let data = logits.to_data();
        let slice = data.as_slice::<f32>().expect("f32 logits");
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        best_id as i32
    }
}

impl<B: Backend> Session for CanaryQwen<B> {
    fn arch(&self) -> &'static str {
        "canary_qwen"
    }

    fn supports(&self, _feature: Feature) -> bool {
        false
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("canary_qwen: empty audio".into()));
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
                    "canary_qwen: input too long ({t_pred} > {} encoder frames)",
                    self.hp.enc.pos_emb_max_len
                )));
            }
        }

        let mut n_generated = 0usize;
        let mut tr = stamp_result(
            || {
                let audio_emb =
                    self.encoder.encode(&mel_buf, mel_res.n_mels, mel_frames, &self.device);
                let [t_enc, _] = audio_emb.dims();

                let pref_t = Tensor::<B, 1, Int>::from_data(
                    TensorData::new(
                        self.prompt_prefix_ids.clone(),
                        [self.prompt_prefix_ids.len()],
                    ),
                    &self.device,
                );
                let suff_t = Tensor::<B, 1, Int>::from_data(
                    TensorData::new(
                        self.prompt_suffix_ids.clone(),
                        [self.prompt_suffix_ids.len()],
                    ),
                    &self.device,
                );
                let pref_emb = self.token_w.clone().select(0, pref_t);
                let suff_emb = self.token_w.clone().select(0, suff_t);
                let prompt_emb = Tensor::cat(vec![pref_emb, audio_emb, suff_emb], 0);
                let t_prompt = self.prompt_prefix_ids.len() + t_enc + self.prompt_suffix_ids.len();
                if t_prompt >= self.hp.dec_max_position {
                    return Err(SessionError::Other(format!(
                        "canary_qwen: prompt len {t_prompt} exceeds max_position {}",
                        self.hp.dec_max_position
                    )));
                }

                let mut kv_cache: Vec<Option<(Tensor<B, 3>, Tensor<B, 3>)>> =
                    vec![None; self.dec_blocks.len()];
                let max_new = params
                    .max_tokens
                    .unwrap_or(K_GEN_RESERVE)
                    .min(self.hp.dec_max_position.saturating_sub(t_prompt));

                let mut next = self.decode_embeds(prompt_emb, 0, &mut kv_cache);
                let mut generated = Vec::new();
                let mut n_past = t_prompt;
                while next != self.hp.eos_token_id && generated.len() < max_new {
                    generated.push(next);
                    if generated.len() >= max_new {
                        break;
                    }
                    let id_t = Tensor::<B, 1, Int>::from_data(
                        TensorData::new(vec![next], [1]),
                        &self.device,
                    );
                    let emb = self.token_w.clone().select(0, id_t);
                    next = self.decode_embeds(emb, n_past, &mut kv_cache);
                    n_past += 1;
                }
                n_generated = generated.len();

                let text = self.tok.decode(&generated).trim().to_string();
                let duration = audio.len() as f64 / self.hp.fe_sample_rate as f64;
                let mut tr = Transcript::new(text.clone());
                tr.language = Some("en".into());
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
        Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    #[test]
    fn rope_neox_preserves_norm() {
        let device = <Cpu as Backend>::Device::default();
        let x = Tensor::<Cpu, 3>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -0.5], [1, 2, 4]),
            &device,
        );
        let y = apply_rope_neox(x.clone(), 5, 1_000_000.0, &device);
        let nx: Vec<f32> = x.powf_scalar(2.0).sum_dim(2).to_data().as_slice::<f32>().unwrap().to_vec();
        let ny: Vec<f32> = y.powf_scalar(2.0).sum_dim(2).to_data().as_slice::<f32>().unwrap().to_vec();
        for (a, b) in nx.iter().zip(ny.iter()) {
            assert!((a - b).abs() < 1e-4, "norm changed: {a} vs {b}");
        }
    }

    #[test]
    fn repeat_kv_expands_heads() {
        let device = <Cpu as Backend>::Device::default();
        let x = Tensor::<Cpu, 3>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2, 1, 2]),
            &device,
        );
        let y = repeat_kv(x, 2);
        assert_eq!(y.dims(), [4, 1, 2]);
        let s = y.to_data().as_slice::<f32>().unwrap().to_vec();
        assert_eq!(s, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }
}
