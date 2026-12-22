//! NVIDIA Canary-Qwen SALM family (canary-qwen-2.5b).
//!
//! Port of transcribe.cpp's `src/arch/canary_qwen/` (FastConformer perception encoder
//! + Linear(1024 -> 2048) projection + Qwen3-1.7B causal LM decoder).

use crate::qwen3_asr::{KvCache, Qwen3DecConfig, Qwen3Decoder};
use transcribe_core::backend::Backend;
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

use crate::canary::{
    drop_nemo_padding_frame, predict_t_enc, FastConformerConfig,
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

pub struct CanaryQwen<B: Backend> {
    device: B::Device,
    hp: CanaryQwenHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    encoder: FastConformerEncoder<B>,
    /// Qwen3 LLM (shared with qwen3_asr / funasr_nano: host KV cache and
    /// integer-kernel linears on CPU).
    /// Runs on the host, see [`Backend::Host`].
    decoder: Qwen3Decoder<B::Host>,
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

        let decoder = Qwen3Decoder::load(
            gguf,
            Qwen3DecConfig {
                n_layers: hp.dec_n_layers,
                hidden: hp.dec_hidden,
                intermediate: hp.dec_intermediate,
                n_heads: hp.dec_n_heads,
                n_kv_heads: hp.dec_n_kv_heads,
                head_dim: hp.dec_head_dim,
                vocab_size: hp.dec_vocab_size,
                rms_norm_eps: hp.dec_rms_norm_eps,
                rope_theta: hp.dec_rope_theta,
                variant: Default::default(),
            },
            "dec.blocks",
            &Default::default(),
        )?;

        Ok(Self {
            device: device.clone(),
            hp,
            tok,
            mel,
            encoder,
            decoder,
            prompt_prefix_ids,
            prompt_suffix_ids,
        })
    }
}

impl<B: Backend> Session for CanaryQwen<B> {
    fn arch(&self) -> &'static str {
        "canary_qwen"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Vocabulary)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        self.run_batch(&[audio], params).pop().unwrap_or_else(|| Err(SessionError::Other("canary_qwen: no result".into())))
    }

    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        let prepared = audios.iter().map(|a| self.prepare(a, params)).collect();
        let eos = self.hp.eos_token_id;
        let (done, aborted) = crate::qwen3_asr::decode_prepared(&self.decoder, prepared, 1.0, params.temperature, params.spec_drafts, &|t| t == eos, params.abort.as_ref(), &Default::default());
        done.into_iter()
            .map(|r| {
                let (seq, (duration, t0)) = r?;
                let text = self.tok.decode(&seq.generated).trim().to_string();
                let mut tr = Transcript::new(text.clone());
                tr.language = Some("en".into());
                if !text.is_empty() {
                    tr.segments.push(Segment { start: 0.0, end: duration, text, words: Vec::new(), speaker: None });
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

impl<B: Backend> CanaryQwen<B> {
    /// Prompt of one clip (template ids and audio rows), with its length.
    pub(crate) fn prompt_pieces(&self, audio: &[f32], params: &RunParams) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, usize), SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("canary_qwen: empty audio".into()));
        }
        let terms = transcribe_core::prompting::terms(&params.phrases);
        let prefix_ids = if terms.is_empty() {
            self.prompt_prefix_ids.clone()
        } else {
            for t in &terms {
                transcribe_core::prompting::check_plain_text(&self.tok, t, "vocabulary")?;
            }
            let mut ids = vec![self.prompt_prefix_ids[0]];
            ids.extend(
                self.tok
                    .encode(&format!("user\nTranscribe the following (keywords: {}): ", terms.join(", ")))?,
            );
            ids
        };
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

        let audio_emb =
            self.encoder.encode(&mel_buf, mel_res.n_mels, mel_frames, &self.device);
        let [t_enc, _] = audio_emb.dims();

        let pieces = vec![
            crate::qwen3_asr::PromptPiece::Ids(prefix_ids.clone()),
            crate::qwen3_asr::PromptPiece::Rows(crate::host_vec(&audio_emb)),
            crate::qwen3_asr::PromptPiece::Ids(self.prompt_suffix_ids.clone()),
        ];
        let t_prompt = prefix_ids.len() + t_enc + self.prompt_suffix_ids.len();
        if t_prompt >= self.hp.dec_max_position {
            return Err(SessionError::Other(format!(
                "canary_qwen: prompt len {t_prompt} exceeds max_position {}",
                self.hp.dec_max_position
            )));
        }

        Ok((pieces, t_prompt))
    }

    /// Encoder, prompt and prefill of one clip.
    #[allow(clippy::type_complexity)]
    fn prepare(&mut self, audio: &[f32], params: &RunParams) -> Result<(crate::qwen3_asr::BatchSeq<B::Host>, (f64, std::time::Instant)), SessionError> {
        let t0 = std::time::Instant::now();
        let (pieces, t_prompt) = self.prompt_pieces(audio, params)?;
        let prompt_emb = crate::qwen3_asr::embed_prompt(&self.decoder, &pieces, 1.0, &Default::default());
        let mut kv_cache = KvCache::new(self.hp.dec_n_layers);
        let max_new = params
            .max_tokens
            .unwrap_or(K_GEN_RESERVE)
            .min(self.hp.dec_max_position.saturating_sub(t_prompt));

        let logits = self.decoder.forward_last_logits(prompt_emb, 0, &mut kv_cache, &Default::default())?;
        let mut rng = crate::SampleRng::new(0x4341_4e51_5701);
        let next = crate::sample_f32(&logits, params.temperature, &mut rng);
        let seq = crate::qwen3_asr::BatchSeq { kv: kv_cache, pos: t_prompt, next, generated: Vec::new(), max_new };
        Ok((seq, (audio.len() as f64 / self.hp.fe_sample_rate as f64, t0)))
    }
}

impl crate::lora_train::PromptFamily for CanaryQwen<transcribe_core::backend::Cpu> {
    fn decoder(&self) -> &Qwen3Decoder<transcribe_core::backend::Cpu> {
        &self.decoder
    }

    fn train_example(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, Vec<i32>), SessionError> {
        let (pieces, _) = self.prompt_pieces(audio, &RunParams::default())?;
        let mut targets = self.tok.encode(text.trim())?;
        targets.push(self.hp.eos_token_id);
        Ok((pieces, targets))
    }
}
