//! Fun-ASR-Nano family (port of transcribe.cpp/src/arch/funasr_nano).
//!
//! Architecture: Kaldi HTK fbank + LFR (no CMVN) -> SenseVoiceEncoderSmall
//! (SAN-M encoder, no prefix prepend, no CTC head) -> 2-layer Transformer
//! adaptor (linear1 -> ReLU -> linear2 -> MHA + bottleneck FFN blocks)
//! -> Qwen3-0.6B causal LM decoder.

use crate::fast_linear::{FastLinear, LinExt};
use transcribe_core::tensor::activation::relu;
use transcribe_core::backend::Backend;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{KaldiFbankFrontend, KaldiFbankParams};
use transcribe_core::gguf::{GgufError, GgufFile};
use std::time::Instant;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

use crate::qwen3_asr::{KvCache, Qwen3DecConfig, Qwen3Decoder};
use crate::sensevoice::{
    build_sinusoidal_pe, layer_norm_eps, load_1d, load_linear_t, load_sanm_block,
    sanm_block_projection, sanm_block_residual, sv_layer_norm, SanmBlock,
};

const DEFAULT_MAX_NEW_TOKENS: usize = 448;

struct FunAsrNanoHParams {
    enc_n_blocks: usize,
    enc_tp_blocks: usize,
    enc_d_model: usize,
    enc_d_input: usize,
    enc_n_heads: usize,
    enc_d_ff: usize,
    enc_kernel: usize,
    adaptor_n_blocks: usize,
    adaptor_encoder_dim: usize,
    adaptor_llm_dim: usize,
    adaptor_pre_ffn_dim: usize,
    adaptor_block_ffn_dim: usize,
    adaptor_n_heads: usize,
    adaptor_d_head: usize,
    adaptor_layer_norm_eps: f32,
    adaptor_use_low_frame_rate: bool,
    eos_token_id: i32,
    fe_num_mels: usize,
    fe_sample_rate: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_upscale_samples: bool,
    fe_lfr_m: usize,
    fe_lfr_n: usize,
}

struct AdaptorBlock<B: Backend> {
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
    norm_ffn_w: Tensor<B, 1>,
    norm_ffn_b: Tensor<B, 1>,
    ffn_fc1_w_t: FastLinear<B>,
    ffn_fc1_b: Tensor<B, 1>,
    ffn_fc2_w_t: FastLinear<B>,
    ffn_fc2_b: Tensor<B, 1>,
}

struct Adaptor<B: Backend> {
    linear1_w_t: FastLinear<B>,
    linear1_b: Tensor<B, 1>,
    linear2_w_t: FastLinear<B>,
    linear2_b: Tensor<B, 1>,
    blocks: Vec<AdaptorBlock<B>>,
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

fn compute_fake_token_len(t_lfr: usize, use_low_frame_rate: bool) -> usize {
    if !use_low_frame_rate {
        return t_lfr;
    }
    let t = t_lfr as isize;
    let o1 = 1 + (t - 3 + 2) / 2;
    let o2 = 1 + (o1 - 3 + 2) / 2;
    let o3 = (o2 - 1) / 2 + 1;
    o3.max(0) as usize
}

fn build_funasr_prompt_text(phrases: &[String], lang: Option<&str>, use_itn: bool) -> String {
    let mut out = String::new();
    if !phrases.is_empty() {
        out.push_str("请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n热词列表：[");
        out.push_str(&phrases.join(", "));
        out.push_str("]\n");
    }
    if let Some(l) = lang.filter(|s| !s.is_empty()) {
        out.push_str("语音转写成");
        out.push_str(l);
    } else {
        out.push_str("语音转写");
    }
    if !use_itn {
        out.push_str("，不进行文本规整");
    }
    out.push('：');
    out
}

fn encode_with_chat_specials(
    tok: &Tokenizer,
    im_start: i32,
    im_end: i32,
    text: &str,
    out: &mut Vec<i32>,
) -> Result<(), SessionError> {
    let mut cursor = 0usize;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let s_idx = rest.find("<|im_start|>");
        let e_idx = rest.find("<|im_end|>");
        let next = match (s_idx, e_idx) {
            (Some(a), Some(b)) => Some((a.min(b), a <= b)),
            (Some(a), None) => Some((a, true)),
            (None, Some(b)) => Some((b, false)),
            (None, None) => None,
        };
        match next {
            None => {
                if !rest.is_empty() {
                    out.extend(tok.encode(rest)?);
                }
                break;
            }
            Some((off, is_start)) => {
                if off > 0 {
                    out.extend(tok.encode(&rest[..off])?);
                }
                if is_start {
                    out.push(im_start);
                    cursor += off + "<|im_start|>".len();
                } else {
                    out.push(im_end);
                    cursor += off + "<|im_end|>".len();
                }
            }
        }
    }
    Ok(())
}

pub struct FunasrNano<B: Backend> {
    device: B::Device,
    hp: FunAsrNanoHParams,
    tok: Tokenizer,
    im_start: i32,
    im_end: i32,
    frontend: KaldiFbankFrontend,
    encoders0: SanmBlock<B>,
    encoders: Vec<SanmBlock<B>>,
    after_norm_w: Tensor<B, 1>,
    after_norm_b: Tensor<B, 1>,
    tp_encoders: Vec<SanmBlock<B>>,
    tp_norm_w: Tensor<B, 1>,
    tp_norm_b: Tensor<B, 1>,
    adaptor: Adaptor<B>,
    /// Runs on the host, see [`Backend::Host`].
    decoder: Qwen3Decoder<B::Host>,
    /// ITN when the run leaves it to the model: on for the MLT variant
    /// (with it off it emits lowercase unpunctuated text), off for Nano
    /// (already cased and punctuated; ITN on can render English all caps),
    /// as transcribe.cpp resolve_use_itn.
    default_itn: bool,
}

impl<B: Backend> FunasrNano<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let tok = Tokenizer::from_gguf(gguf)?;
        let im_start = tok
            .find("<|im_start|>")
            .ok_or_else(|| SessionError::Other("funasr_nano: missing <|im_start|>".into()))?;
        let im_end = tok
            .find("<|im_end|>")
            .ok_or_else(|| SessionError::Other("funasr_nano: missing <|im_end|>".into()))?;
        let eos_token_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .map(|v| v as i32)
            .unwrap_or(im_end);

        let hp = FunAsrNanoHParams {
            enc_n_blocks: req_u32(gguf, "stt.funasr_nano.encoder.n_blocks")?,
            enc_tp_blocks: req_u32(gguf, "stt.funasr_nano.encoder.tp_blocks")?,
            enc_d_model: req_u32(gguf, "stt.funasr_nano.encoder.d_model")?,
            enc_d_input: req_u32(gguf, "stt.funasr_nano.encoder.d_input")?,
            enc_n_heads: req_u32(gguf, "stt.funasr_nano.encoder.n_heads")?,
            enc_d_ff: req_u32(gguf, "stt.funasr_nano.encoder.d_ff")?,
            enc_kernel: req_u32(gguf, "stt.funasr_nano.encoder.kernel_size")?,
            adaptor_n_blocks: req_u32(gguf, "stt.funasr_nano.adaptor.n_blocks")?,
            adaptor_encoder_dim: req_u32(gguf, "stt.funasr_nano.adaptor.encoder_dim")?,
            adaptor_llm_dim: req_u32(gguf, "stt.funasr_nano.adaptor.llm_dim")?,
            adaptor_pre_ffn_dim: req_u32(gguf, "stt.funasr_nano.adaptor.pre_ffn_dim")?,
            adaptor_block_ffn_dim: req_u32(gguf, "stt.funasr_nano.adaptor.block_ffn_dim")?,
            adaptor_n_heads: req_u32(gguf, "stt.funasr_nano.adaptor.n_heads")?,
            adaptor_d_head: req_u32(gguf, "stt.funasr_nano.adaptor.d_head")?,
            adaptor_layer_norm_eps: req_f32(gguf, "stt.funasr_nano.adaptor.layer_norm_eps")?,
            adaptor_use_low_frame_rate: gguf
                .get_bool("stt.funasr_nano.adaptor.use_low_frame_rate")
                .unwrap_or(true),
            eos_token_id,
            fe_num_mels: req_u32(gguf, "stt.frontend.num_mels")?,
            fe_sample_rate: req_u32(gguf, "stt.frontend.sample_rate")?,
            fe_win_length: req_u32(gguf, "stt.frontend.win_length")?,
            fe_hop_length: req_u32(gguf, "stt.frontend.hop_length")?,
            fe_upscale_samples: gguf.get_bool("stt.frontend.upscale_samples").unwrap_or(true),
            fe_lfr_m: req_u32(gguf, "stt.frontend.lfr_m")?,
            fe_lfr_n: req_u32(gguf, "stt.frontend.lfr_n")?,
        };

        let dec_cfg = Qwen3DecConfig {
            n_layers: req_u32(gguf, "stt.funasr_nano.decoder.n_layers")?,
            hidden: req_u32(gguf, "stt.funasr_nano.decoder.hidden_size")?,
            intermediate: req_u32(gguf, "stt.funasr_nano.decoder.intermediate_size")?,
            n_heads: req_u32(gguf, "stt.funasr_nano.decoder.n_heads")?,
            n_kv_heads: req_u32(gguf, "stt.funasr_nano.decoder.n_kv_heads")?,
            head_dim: req_u32(gguf, "stt.funasr_nano.decoder.head_dim")?,
            vocab_size: req_u32(gguf, "stt.funasr_nano.decoder.vocab_size")?,
            rms_norm_eps: req_f32(gguf, "stt.funasr_nano.decoder.rms_norm_eps")?,
            rope_theta: req_f32(gguf, "stt.funasr_nano.decoder.rope_theta")?,
            variant: Default::default(),
        };

        let frontend = KaldiFbankFrontend::new(KaldiFbankParams {
            n_mels: hp.fe_num_mels,
            sample_rate: hp.fe_sample_rate,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            lfr_m: hp.fe_lfr_m,
            lfr_n: hp.fe_lfr_n,
            d_input: hp.enc_d_input,
            upscale_samples: hp.fe_upscale_samples,
            apply_cmvn: false,
            cmvn_shift: Vec::new(),
            cmvn_scale: Vec::new(),
        });

        let encoders0 = load_sanm_block(
            gguf,
            "enc.encoders0.0",
            hp.enc_d_input,
            hp.enc_d_model,
            hp.enc_d_ff,
            hp.enc_kernel,
            device,
        )?;
        let mut encoders = Vec::with_capacity(hp.enc_n_blocks - 1);
        for i in 0..(hp.enc_n_blocks - 1) {
            encoders.push(load_sanm_block(
                gguf,
                &format!("enc.encoders.{i}"),
                hp.enc_d_model,
                hp.enc_d_model,
                hp.enc_d_ff,
                hp.enc_kernel,
                device,
            )?);
        }
        let after_norm_w = load_1d(gguf, "enc.after_norm.weight", hp.enc_d_model, device)?;
        let after_norm_b = load_1d(gguf, "enc.after_norm.bias", hp.enc_d_model, device)?;

        let mut tp_encoders = Vec::with_capacity(hp.enc_tp_blocks);
        for i in 0..hp.enc_tp_blocks {
            tp_encoders.push(load_sanm_block(
                gguf,
                &format!("enc.tp_encoders.{i}"),
                hp.enc_d_model,
                hp.enc_d_model,
                hp.enc_d_ff,
                hp.enc_kernel,
                device,
            )?);
        }
        let tp_norm_w = load_1d(gguf, "enc.tp_norm.weight", hp.enc_d_model, device)?;
        let tp_norm_b = load_1d(gguf, "enc.tp_norm.bias", hp.enc_d_model, device)?;

        let llm = hp.adaptor_llm_dim;
        let bff = hp.adaptor_block_ffn_dim;
        let mut adaptor_blocks = Vec::with_capacity(hp.adaptor_n_blocks);
        for i in 0..hp.adaptor_n_blocks {
            let p = format!("adaptor.blocks.{i}");
            adaptor_blocks.push(AdaptorBlock {
                norm_attn_w: load_1d(gguf, &format!("{p}.norm_attn.weight"), llm, device)?,
                norm_attn_b: load_1d(gguf, &format!("{p}.norm_attn.bias"), llm, device)?,
                attn_q_w_t: load_linear_t(gguf, &format!("{p}.attn.q.weight"), llm, llm, device)?,
                attn_q_b: load_1d(gguf, &format!("{p}.attn.q.bias"), llm, device)?,
                attn_k_w_t: load_linear_t(gguf, &format!("{p}.attn.k.weight"), llm, llm, device)?,
                attn_k_b: load_1d(gguf, &format!("{p}.attn.k.bias"), llm, device)?,
                attn_v_w_t: load_linear_t(gguf, &format!("{p}.attn.v.weight"), llm, llm, device)?,
                attn_v_b: load_1d(gguf, &format!("{p}.attn.v.bias"), llm, device)?,
                attn_out_w_t: load_linear_t(gguf, &format!("{p}.attn.out.weight"), llm, llm, device)?,
                attn_out_b: load_1d(gguf, &format!("{p}.attn.out.bias"), llm, device)?,
                norm_ffn_w: load_1d(gguf, &format!("{p}.norm_ffn.weight"), llm, device)?,
                norm_ffn_b: load_1d(gguf, &format!("{p}.norm_ffn.bias"), llm, device)?,
                ffn_fc1_w_t: load_linear_t(gguf, &format!("{p}.ffn.fc1.weight"), llm, bff, device)?,
                ffn_fc1_b: load_1d(gguf, &format!("{p}.ffn.fc1.bias"), bff, device)?,
                ffn_fc2_w_t: load_linear_t(gguf, &format!("{p}.ffn.fc2.weight"), bff, llm, device)?,
                ffn_fc2_b: load_1d(gguf, &format!("{p}.ffn.fc2.bias"), llm, device)?,
            });
        }
        let adaptor = Adaptor {
            linear1_w_t: load_linear_t(
                gguf,
                "adaptor.linear1.weight",
                hp.adaptor_encoder_dim,
                hp.adaptor_pre_ffn_dim,
                device,
            )?,
            linear1_b: load_1d(gguf, "adaptor.linear1.bias", hp.adaptor_pre_ffn_dim, device)?,
            linear2_w_t: load_linear_t(
                gguf,
                "adaptor.linear2.weight",
                hp.adaptor_pre_ffn_dim,
                llm,
                device,
            )?,
            linear2_b: load_1d(gguf, "adaptor.linear2.bias", llm, device)?,
            blocks: adaptor_blocks,
        };

        let decoder = Qwen3Decoder::load(gguf, dec_cfg, "dec.layers", &Default::default())?;

        Ok(FunasrNano {
            default_itn: gguf.get_str("stt.variant") == Some("fun-asr-mlt-nano-2512"),
            device: device.clone(),
            hp,
            tok,
            im_start,
            im_end,
            frontend,
            encoders0,
            encoders,
            after_norm_w,
            after_norm_b,
            tp_encoders,
            tp_norm_w,
            tp_norm_b,
            adaptor,
            decoder,
        })
    }

    fn run_adaptor(&self, enc_out: Tensor<B, 2>) -> Tensor<B, 2> {
        let [t, _] = enc_out.dims();
        let nh = self.hp.adaptor_n_heads;
        let hd = self.hp.adaptor_d_head;
        let eps = self.hp.adaptor_layer_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut x = relu(
            enc_out.lin(&self.adaptor.linear1_w_t)
                + self.adaptor.linear1_b.clone().unsqueeze::<2>(),
        );
        x = x.lin(&self.adaptor.linear2_w_t)
            + self.adaptor.linear2_b.clone().unsqueeze::<2>();

        for blk in &self.adaptor.blocks {
            let y = layer_norm_eps(x.clone(), &blk.norm_attn_w, &blk.norm_attn_b, eps);
            let q = (y.clone().lin(&blk.attn_q_w_t) + blk.attn_q_b.clone().unsqueeze::<2>())
                .reshape([t, nh, hd])
                .swap_dims(0, 1);
            let k = (y.clone().lin(&blk.attn_k_w_t) + blk.attn_k_b.clone().unsqueeze::<2>())
                .reshape([t, nh, hd])
                .swap_dims(0, 1);
            let v = (y.lin(&blk.attn_v_w_t) + blk.attn_v_b.clone().unsqueeze::<2>())
                .reshape([t, nh, hd])
                .swap_dims(0, 1);
            let o = crate::fast_ops::attention_heads(q, k, v, scale)
                .lin(&blk.attn_out_w_t)
                + blk.attn_out_b.clone().unsqueeze::<2>();
            x = x + o;

            let z = layer_norm_eps(x.clone(), &blk.norm_ffn_w, &blk.norm_ffn_b, eps);
            let ffn = relu(z.lin(&blk.ffn_fc1_w_t) + blk.ffn_fc1_b.clone().unsqueeze::<2>())
                .lin(&blk.ffn_fc2_w_t)
                + blk.ffn_fc2_b.clone().unsqueeze::<2>();
            x = x + ffn;
        }
        x
    }
}

impl<B: Backend> Session for FunasrNano<B> {
    fn arch(&self) -> &'static str {
        "funasr_nano"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Itn | Feature::Vocabulary)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        self.run_batch(&[audio], params).pop().unwrap_or_else(|| Err(SessionError::Other("funasr_nano: no result".into())))
    }

    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        let prepared = audios.iter().map(|a| self.prepare(a, params)).collect();
        let (eos, im_end) = (self.hp.eos_token_id, self.im_end);
        let (done, aborted) = crate::qwen3_asr::decode_prepared(&self.decoder, prepared, 1.0, params.temperature, params.spec_drafts, &|t| t == eos || t == im_end, params.abort.as_ref(), &Default::default());
        done.into_iter()
            .map(|r| {
                let (seq, (dur, t0)) = r?;
                let text = self.tok.decode(&seq.generated);
                let mut tr = Transcript::new(text.clone());
                if !text.is_empty() {
                    tr.segments.push(Segment { start: 0.0, end: dur, text, words: Vec::new(), speaker: None });
                }
                tr.decode_secs = t0.elapsed().as_secs_f64();
                if tr.decode_secs > 0.0 {
                    tr.tokens_per_second = seq.generated.len() as f64 / tr.decode_secs;
                }
                Ok(tr)
            })
            .map(|r| transcribe_core::session::partial(r, aborted))
            .collect()
    }
}

impl<B: Backend> FunasrNano<B> {
    /// Prompt of one clip (template ids and audio rows), with its length.
    pub(crate) fn prompt_pieces(&self, audio: &[f32], params: &RunParams) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, usize), SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("funasr_nano: empty audio".into()));
        }
        let (mut feats, t_lfr) = self.frontend.compute(audio);
        if t_lfr == 0 {
            return Err(SessionError::Other(
                "funasr_nano: input too short for kaldi fbank".into(),
            ));
        }

        let d_in = self.hp.enc_d_input;
        let d_model = self.hp.enc_d_model;
        let scale = (d_model as f32).sqrt();
        let pe = build_sinusoidal_pe(d_in, t_lfr);
        for (v, &p) in feats.iter_mut().zip(pe.iter()) {
            *v = *v * scale + p;
        }

        let x = Tensor::<B, 2>::from_data(
                    TensorData::new(feats, [t_lfr, d_in]),
                    &self.device,
                );
                let mut x = sanm_block_projection(
                    x,
                    &self.encoders0,
                    self.hp.enc_n_heads,
                    d_model,
                    self.hp.enc_kernel,
                );
                for blk in &self.encoders {
                    x = sanm_block_residual(
                        x,
                        blk,
                        self.hp.enc_n_heads,
                        d_model,
                        self.hp.enc_kernel,
                    );
                }
                x = sv_layer_norm(x, &self.after_norm_w, &self.after_norm_b);
                for blk in &self.tp_encoders {
                    x = sanm_block_residual(
                        x,
                        blk,
                        self.hp.enc_n_heads,
                        d_model,
                        self.hp.enc_kernel,
                    );
                }
                x = sv_layer_norm(x, &self.tp_norm_w, &self.tp_norm_b);

                let adaptor_out = self.run_adaptor(x);
                let fake_len = compute_fake_token_len(t_lfr, self.hp.adaptor_use_low_frame_rate)
                    .min(t_lfr);
                let audio_emb = adaptor_out.slice([0..fake_len, 0..self.hp.adaptor_llm_dim]);

                let prompt_text =
                    build_funasr_prompt_text(&params.phrases, params.language.as_deref(), params.itn.resolve(self.default_itn));
                let seg_a = format!(
                    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{prompt_text}"
                );
                let seg_c = "<|im_end|>\n<|im_start|>assistant\n";

                let mut prefix_ids = Vec::new();
                encode_with_chat_specials(
                    &self.tok,
                    self.im_start,
                    self.im_end,
                    &seg_a,
                    &mut prefix_ids,
                )?;
                let mut suffix_ids = Vec::new();
                encode_with_chat_specials(
                    &self.tok,
                    self.im_start,
                    self.im_end,
                    seg_c,
                    &mut suffix_ids,
                )?;

                let t_prompt = prefix_ids.len() + fake_len + suffix_ids.len();
                let pieces = vec![
                    crate::qwen3_asr::PromptPiece::Ids(prefix_ids),
                    crate::qwen3_asr::PromptPiece::Rows(crate::host_vec(&audio_emb)),
                    crate::qwen3_asr::PromptPiece::Ids(suffix_ids),
                ];

        Ok((pieces, t_prompt))
    }

    /// Encoder, adaptor, prompt and prefill of one clip.
    #[allow(clippy::type_complexity)]
    fn prepare(&mut self, audio: &[f32], params: &RunParams) -> Result<(crate::qwen3_asr::BatchSeq<B::Host>, (f64, Instant)), SessionError> {
        let t0 = Instant::now();
        let (pieces, t_prompt) = self.prompt_pieces(audio, params)?;
        let prompt_emb = crate::qwen3_asr::embed_prompt(&self.decoder, &pieces, 1.0, &Default::default());
                let mut kv = KvCache::new(self.decoder.cfg.n_layers);
                let logits = self.decoder.forward_last_logits(prompt_emb, 0, &mut kv, &Default::default())?;
                let mut rng = crate::SampleRng::new(0x4655_4e41_5301);
                let next_tok = crate::sample_f32(&logits, params.temperature, &mut rng);

                let max_new = params.max_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
                let seq = crate::qwen3_asr::BatchSeq { kv, pos: t_prompt, next: next_tok, generated: Vec::new(), max_new };
                Ok((seq, (audio.len() as f64 / self.hp.fe_sample_rate as f64, t0)))
    }
}

impl crate::lora_train::PromptFamily for FunasrNano<transcribe_core::backend::Cpu> {
    fn decoder(&self) -> &crate::qwen3_asr::Qwen3Decoder<transcribe_core::backend::Cpu> {
        &self.decoder
    }

    fn train_example(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, Vec<i32>), SessionError> {
        let params = RunParams { language: language.map(str::to_string), ..Default::default() };
        let (pieces, _) = self.prompt_pieces(audio, &params)?;
        let mut targets = self.tok.encode(text.trim())?;
        targets.push(self.im_end);
        Ok((pieces, targets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_token_len_matches_reference() {
        assert_eq!(compute_fake_token_len(100, true), 13);
        assert_eq!(compute_fake_token_len(100, false), 100);
    }

    #[test]
    fn prompt_text_variants() {
        assert_eq!(build_funasr_prompt_text(&[], None, true), "语音转写：");
        assert_eq!(build_funasr_prompt_text(&[], Some("en"), false), "语音转写成en，不进行文本规整：");
    }
}
