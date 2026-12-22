//! Meta omniASR-LLM (`omniasr`): 1,600+ languages.
//!
//! The wav2vec2 encoder of the `wav2vec2` family (pre-LN, layer-norm front
//! end, 20 ms frames) -> `Linear(enc_hidden -> dec_hidden)` -> a Llama
//! decoder ([`Qwen3Decoder`] without qk-norm, untied head), prompted as
//! transformers' `OmniASRProcessor` does:
//! `[audio frames] <extra_id_0> <|lang:xxx|> <s>`, answer until `</s>`.
//! The vocabulary is per character; ids from `first_special_id` on
//! (`<extra_id_*>`, `<|lang:*|>`) are never sampled (generation config).
//! Convert with `scripts/convert-omniasr.py` (hf-audio/omniasr-llm-*).

use crate::fast_linear::FastLinear;
use crate::qwen3_asr::{decode_prepared, embed_prompt, BatchSeq, DecVariant, KvCache, PromptPiece, Qwen3DecConfig, Qwen3Decoder};
use crate::wav2vec2::Wav2Vec2;
use transcribe_core::backend::Backend;
use std::collections::HashMap;
use std::time::Instant;
use transcribe_core::backend::Cpu;
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{Feature, RunParams, Segment, Session, SessionError, Transcript};

/// Audio per decoder pass: the encoder's chunk (omniASR was trained on up to 40 s).
const CHUNK_SECS: usize = 30;
const BOS: i32 = 0;
const EOS: i32 = 2;

fn req(g: &GgufFile, key: &str) -> Result<usize, SessionError> {
    g.get_u32(key).map(|v| v as usize).ok_or_else(|| SessionError::Other(format!("omniasr: missing {key}")))
}

pub struct OmniAsr<B: Backend> {
    enc: Wav2Vec2<B>,
    proj: FastLinear<B>,
    decoder: Qwen3Decoder<B>,
    tokens: Vec<String>,
    first_special: i32,
    audio_sep: i32,
    max_position: usize,
    /// ISO 639-1 code -> omniASR code (`en` -> `eng_latn`).
    iso: HashMap<String, String>,
    sample_rate: usize,
    device: B::Device,
}

impl<B: Backend> OmniAsr<B> {
    pub fn load(g: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let enc = Wav2Vec2::load_encoder(g, device)?;
        let p = "stt.omniasr.decoder.";
        let hidden = req(g, &format!("{p}hidden_size"))?;
        let vocab = req(g, &format!("{p}vocab_size"))?;
        let first_special = req(g, "stt.omniasr.first_special_id")?;
        let cfg = Qwen3DecConfig {
            n_layers: req(g, &format!("{p}n_layers"))?,
            hidden,
            intermediate: req(g, &format!("{p}intermediate_size"))?,
            n_heads: req(g, &format!("{p}n_heads"))?,
            n_kv_heads: req(g, &format!("{p}n_kv_heads"))?,
            head_dim: req(g, &format!("{p}head_dim"))?,
            vocab_size: vocab,
            rms_norm_eps: g.get_f32(&format!("{p}rms_norm_eps")).unwrap_or(1e-5),
            rope_theta: g.get_f32(&format!("{p}rope_theta")).unwrap_or(10_000.0),
            variant: DecVariant { qk_norm: false, head: Some("dec.output.weight"), sample_vocab: Some(first_special), ..Default::default() },
        };
        if cfg.n_heads % cfg.n_kv_heads != 0 {
            return Err(SessionError::Other("omniasr: invalid decoder head geometry".into()));
        }
        let decoder = Qwen3Decoder::load(g, cfg, "dec.blocks", device)?;
        let proj = FastLinear::load(g, "mm_proj.weight", Some("mm_proj.bias"), enc.hidden(), hidden, device)?;
        let tokens: Vec<String> = g
            .get_string_array("tokenizer.ggml.tokens")
            .ok_or_else(|| SessionError::Other("omniasr: missing tokenizer.ggml.tokens".into()))?
            .into_iter()
            .map(str::to_string)
            .collect();
        let iso = match (g.get_string_array("stt.omniasr.iso639_1"), g.get_string_array("stt.omniasr.iso639_1_langs")) {
            (Some(k), Some(v)) => k.into_iter().zip(v).map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            _ => HashMap::new(),
        };
        Ok(Self {
            enc,
            proj,
            decoder,
            tokens,
            first_special: first_special as i32,
            audio_sep: req(g, "stt.omniasr.audio_sep_id")? as i32,
            max_position: g.get_u32(&format!("{p}max_position_embeddings")).map_or(8192, |v| v as usize),
            iso,
            sample_rate: g.get_u32("stt.frontend.sample_rate").map_or(16_000, |v| v as usize),
            device: device.clone(),
        })
    }

    /// `<|lang:xxx|>` for `language`: an omniASR code (`spa_Latn`, any case),
    /// an ISO 639-1 code (`es`), or none / `auto` for the language-agnostic mode.
    fn lang_token(&self, language: Option<&str>) -> Result<(i32, Option<String>), SessionError> {
        let lang = language.map(str::trim).filter(|l| !l.is_empty()).map(str::to_ascii_lowercase);
        let code = match lang.as_deref() {
            None | Some("auto") => "auto".to_string(),
            Some(l) => self.iso.get(l).cloned().unwrap_or_else(|| l.to_string()),
        };
        let piece = format!("<|lang:{code}|>");
        let id = self
            .tokens
            .iter()
            .position(|t| *t == piece)
            .ok_or_else(|| SessionError::Unsupported(format!("omniasr: language {:?} is not supported", lang.as_deref().unwrap_or("auto"))))?;
        Ok((id as i32, (code != "auto").then_some(code)))
    }

    /// Text of answer ids: the characters, control tokens dropped.
    fn text_of(&self, ids: &[i32]) -> String {
        ids.iter()
            .filter(|&&id| id >= 4 && id < self.first_special)
            .filter_map(|&id| self.tokens.get(id as usize))
            .map(String::as_str)
            .collect::<String>()
            .trim()
            .to_string()
    }

    /// Prompt of one chunk: projected encoder frames, then the separator,
    /// the language and BOS. Returns the pieces and their length.
    fn prompt_pieces(&self, audio: &[f32], lang_id: i32) -> Result<(Vec<PromptPiece>, usize), SessionError> {
        if audio.len() < 400 {
            return Err(SessionError::Other("omniasr: audio chunk too short".into()));
        }
        let rows = self.proj.forward(self.enc.encode(audio));
        let [t_enc, _] = rows.dims();
        let ids = vec![self.audio_sep, lang_id, BOS];
        let t_prompt = t_enc + ids.len();
        if t_prompt >= self.max_position {
            return Err(SessionError::Other(format!("omniasr: prompt of {t_prompt} rows exceeds the decoder's {}", self.max_position)));
        }
        Ok((vec![PromptPiece::Rows(crate::host_vec(&rows)), PromptPiece::Ids(ids)], t_prompt))
    }

    /// Encoder, prompt and prefill of one chunk.
    fn prepare(&self, audio: &[f32], lang_id: i32, params: &RunParams) -> Result<(BatchSeq<B>, Instant), SessionError> {
        let t0 = Instant::now();
        let (pieces, t_prompt) = self.prompt_pieces(audio, lang_id)?;
        let x = embed_prompt(&self.decoder, &pieces, 1.0, &self.device);
        let mut kv = KvCache::new(self.decoder.cfg.n_layers);
        let logits = self.decoder.forward_last_logits(x, 0, &mut kv, &self.device)?;
        let mut rng = crate::SampleRng::new(0x4f4d_4e49_0001);
        let next = crate::sample_f32(&logits[..self.decoder.sample_vocab()], params.temperature, &mut rng);
        // One character per token: ~25 per second of speech covers fast speech.
        let secs = audio.len() as f64 / self.sample_rate as f64;
        let budget = (secs * 25.0) as usize + 32;
        let max_new = params.max_tokens.unwrap_or(budget).min(self.max_position.saturating_sub(t_prompt));
        Ok((BatchSeq { kv, pos: t_prompt, next, generated: Vec::new(), max_new }, t0))
    }
}

impl<B: Backend> Session for OmniAsr<B> {
    fn arch(&self) -> &'static str {
        "omniasr"
    }

    fn supports(&self, _feature: Feature) -> bool {
        false
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        self.run_batch(&[audio], params).pop().unwrap_or_else(|| Err(SessionError::Other("omniasr: no result".into())))
    }

    /// Every 30 s chunk of every clip is prefilled, then all of them decode
    /// in lockstep; each clip's chunks are joined back in order.
    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        let t_start = Instant::now();
        let (lang_id, lang) = match self.lang_token(params.language.as_deref()) {
            Ok(l) => l,
            Err(e) => return audios.iter().map(|_| Err(SessionError::Unsupported(e.to_string()))).collect(),
        };
        let chunk = CHUNK_SECS * self.sample_rate;
        // (clip, chunk start in samples) per prepared sequence.
        let mut owners = Vec::new();
        let mut prepared = Vec::new();
        for (ci, audio) in audios.iter().enumerate() {
            for (k, part) in audio.chunks(chunk).enumerate() {
                if part.len() < 400 {
                    continue;
                }
                owners.push((ci, k * chunk, part.len()));
                prepared.push(self.prepare(part, lang_id, params));
            }
        }
        let (done, aborted) = decode_prepared(&self.decoder, prepared, 1.0, params.temperature, params.spec_drafts, &|t| t == EOS, params.abort.as_ref(), &self.device);
        let mut per_clip: Vec<Result<(Vec<Segment>, usize), SessionError>> = audios.iter().map(|_| Ok((Vec::new(), 0))).collect();
        for ((ci, start, len), r) in owners.into_iter().zip(done) {
            let slot = &mut per_clip[ci];
            match (r, slot.as_mut()) {
                (Ok((seq, _t0)), Ok((segs, n_tok))) => {
                    *n_tok += seq.generated.len();
                    let text = self.text_of(&seq.generated);
                    if !text.is_empty() {
                        let sr = self.sample_rate as f64;
                        segs.push(Segment { start: start as f64 / sr, end: (start + len) as f64 / sr, text, words: Vec::new(), speaker: None });
                    }
                }
                (Err(e), Ok(_)) => *slot = Err(e),
                _ => {}
            }
        }
        let decode_secs = t_start.elapsed().as_secs_f64();
        per_clip
            .into_iter()
            .map(|r| {
                let (segs, n_tok) = r?;
                let text = segs.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
                let mut tr = Transcript::new(text);
                tr.segments = segs;
                tr.language = lang.clone();
                tr.decode_secs = decode_secs;
                if decode_secs > 0.0 {
                    tr.tokens_per_second = n_tok as f64 / decode_secs;
                }
                Ok(tr)
            })
            .map(|r| transcribe_core::session::partial(r, aborted))
            .collect()
    }
}

impl crate::lora_train::PromptFamily for OmniAsr<Cpu> {
    fn decoder(&self) -> &Qwen3Decoder<Cpu> {
        &self.decoder
    }

    /// The inference prompt for the sample's language (auto when none),
    /// the transcript's characters, then `</s>`.
    fn train_example(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<(Vec<PromptPiece>, Vec<i32>), SessionError> {
        if audio.len() > CHUNK_SECS * self.sample_rate {
            return Err(SessionError::Other(format!("omniasr: training clips must be at most {CHUNK_SECS} s")));
        }
        let (lang_id, _) = self.lang_token(language)?;
        let (pieces, _) = self.prompt_pieces(audio, lang_id)?;
        let index: HashMap<&str, i32> = self.tokens[..self.first_special as usize].iter().enumerate().map(|(i, t)| (t.as_str(), i as i32)).collect();
        // The tokenizer normalizes runs of spaces to one and strips the ends.
        let norm = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut targets = Vec::with_capacity(norm.len() + 1);
        for c in norm.chars() {
            let mut buf = [0u8; 4];
            let id = index.get(c.encode_utf8(&mut buf) as &str).copied().unwrap_or(3); // <unk>
            targets.push(id);
        }
        if targets.is_empty() {
            return Err(SessionError::Other("omniasr: empty training transcript".into()));
        }
        targets.push(EOS);
        Ok((pieces, targets))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn samples_per_frame_matches_the_conv_stack() {
        // 5 * 2^6 = 320 samples (20 ms) per encoder frame.
        let strides = [5usize, 2, 2, 2, 2, 2, 2];
        assert_eq!(strides.iter().product::<usize>(), 320);
    }
}
