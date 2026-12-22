//! wav2vec 2.0 / CTC family (Hugging Face `Wav2Vec2ForCTC`, e.g.
//! `facebook/wav2vec2-base-960h`, `-large-960h-lv60-self`; the XLS-R / MMS /
//! omniASR-CTC encoders are the same graph). Convert a checkpoint with
//! `scripts/convert-wav2vec2.py`.
//!
//! Raw waveform -> 7 strided Conv1d (GroupNorm on the first, or LayerNorm on
//! each, per `feat_extract_norm`) -> LayerNorm + projection -> grouped
//! positional Conv1d (weight-norm folded at conversion) -> Transformer
//! (post-LN, or pre-LN with a final LayerNorm when `stable_layer_norm`) ->
//! linear CTC head over characters.

use transcribe_core::backend::Backend;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, Transcript, Word,
};

use crate::conv1d;
use crate::fast_linear::FastLinear;
use crate::fast_ops::{attention, gelu};

/// Longest span encoded at once: attention is full over the clip and the
/// model was trained on short utterances.
const CHUNK_SECS: usize = 30;
/// 7 convs: 320 samples (20 ms) per encoder frame.
const NORMALIZE_EPS: f32 = 1e-7;

#[derive(Debug, Clone)]
struct HParams {
    group_norm: bool,
    conv_dim: Vec<usize>,
    conv_kernel: Vec<usize>,
    conv_stride: Vec<usize>,
    conv_bias: bool,
    hidden: usize,
    n_layers: usize,
    n_heads: usize,
    intermediate: usize,
    pos_kernel: usize,
    pos_groups: usize,
    stable: bool,
    eps: f32,
    proj_norm: bool,
    do_normalize: bool,
    sample_rate: usize,
    blank_id: i32,
    /// Waveform normalization: `(x - mean) / sqrt(var + eps)`; 1e-7 for
    /// `Wav2Vec2FeatureExtractor`, 1e-5 for omniASR's.
    normalize_eps: f32,
    /// CTC word-separator piece: `|` (fairseq letter targets, the 960h
    /// checkpoints) or `" "` (omniASR's character vocabulary).
    word_delimiter: String,
}

fn req<T>(v: Option<T>, key: &str) -> Result<T, SessionError> {
    v.ok_or_else(|| SessionError::Other(format!("wav2vec2: missing metadata key {key}")))
}

impl HParams {
    fn from_gguf(g: &GgufFile) -> Result<Self, SessionError> {
        let u = |k: &str| req(g.get_u32(k), k).map(|v| v as usize);
        let arr = |k: &str| req(g.get_uint_array(k), k).map(|v| v.into_iter().map(|x| x as usize).collect::<Vec<_>>());
        let hp = HParams {
            group_norm: req(g.get_str("stt.wav2vec2.feat_extract_norm"), "feat_extract_norm")? == "group",
            conv_dim: arr("stt.wav2vec2.conv_dim")?,
            conv_kernel: arr("stt.wav2vec2.conv_kernel")?,
            conv_stride: arr("stt.wav2vec2.conv_stride")?,
            conv_bias: g.get_bool("stt.wav2vec2.conv_bias").unwrap_or(false),
            hidden: u("stt.wav2vec2.hidden_size")?,
            n_layers: u("stt.wav2vec2.n_layers")?,
            n_heads: u("stt.wav2vec2.n_heads")?,
            intermediate: u("stt.wav2vec2.intermediate_size")?,
            pos_kernel: u("stt.wav2vec2.pos_conv_kernel")?,
            pos_groups: u("stt.wav2vec2.pos_conv_groups")?,
            stable: g.get_bool("stt.wav2vec2.stable_layer_norm").unwrap_or(false),
            eps: g.get_f32("stt.wav2vec2.layer_norm_eps").unwrap_or(1e-5),
            proj_norm: g.get_bool("stt.wav2vec2.feat_proj_layer_norm").unwrap_or(true),
            do_normalize: g.get_bool("stt.wav2vec2.do_normalize").unwrap_or(true),
            sample_rate: u("stt.frontend.sample_rate")?,
            blank_id: req(g.get_i32("stt.wav2vec2.blank_id").or_else(|| g.get_u32("stt.wav2vec2.blank_id").map(|v| v as i32)), "blank_id")?,
            normalize_eps: g.get_f32("stt.wav2vec2.normalize_eps").unwrap_or(NORMALIZE_EPS),
            word_delimiter: g.get_str("stt.wav2vec2.word_delimiter").filter(|s| !s.is_empty()).unwrap_or("|").to_string(),
        };
        let n = hp.conv_dim.len();
        if n == 0 || hp.conv_kernel.len() != n || hp.conv_stride.len() != n || hp.n_heads == 0 || hp.hidden % hp.n_heads != 0 {
            return Err(SessionError::Other("wav2vec2: inconsistent hyper-parameters".into()));
        }
        Ok(hp)
    }
}

struct Norm<B: Backend> {
    w: Tensor<B, 1>,
    b: Tensor<B, 1>,
}

impl<B: Backend> Norm<B> {
    fn load(g: &GgufFile, prefix: &str, dim: usize, device: &B::Device) -> Result<Self, SessionError> {
        Ok(Norm { w: vec1(g, &format!("{prefix}.weight"), dim, device)?, b: vec1(g, &format!("{prefix}.bias"), dim, device)? })
    }

    /// LayerNorm over the last dimension of `[T, D]`.
    fn layer(&self, x: Tensor<B, 2>, eps: f32) -> Tensor<B, 2> {
        crate::fast_ops::layer_norm(x, &self.w, &self.b, eps)
    }
}

fn vec1<B: Backend>(g: &GgufFile, name: &str, len: usize, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let v = g.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!("wav2vec2: tensor {name} has {} values, expected {len}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, [len]), device))
}

struct ConvLayer<B: Backend> {
    w: Tensor<B, 3>,
    bias: Option<Tensor<B, 1>>,
    norm: Option<Norm<B>>,
    stride: usize,
}

struct Block<B: Backend> {
    q: FastLinear<B>,
    k: FastLinear<B>,
    v: FastLinear<B>,
    out: FastLinear<B>,
    norm_attn: Norm<B>,
    fc1: FastLinear<B>,
    fc2: FastLinear<B>,
    norm_ffn: Norm<B>,
}

pub struct Wav2Vec2<B: Backend> {
    hp: HParams,
    tokens: Vec<String>,
    conv: Vec<ConvLayer<B>>,
    proj_norm: Option<Norm<B>>,
    proj: FastLinear<B>,
    /// Per group: `[hidden / groups, hidden / groups, k]`.
    pos_w: Vec<Tensor<B, 3>>,
    pos_b: Vec<Tensor<B, 1>>,
    enc_norm: Norm<B>,
    blocks: Vec<Block<B>>,
    /// CTC head (`None` for an encoder feeding another model, e.g. omniASR-LLM).
    head: Option<FastLinear<B>>,
    device: B::Device,
}

impl<B: Backend> Wav2Vec2<B> {
    pub fn load(g: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let m = Self::load_encoder(g, device)?;
        if m.head.is_none() {
            return Err(SessionError::Other("wav2vec2: missing CTC head (head.weight)".into()));
        }
        Ok(m)
    }

    /// The encoder, plus the CTC head when the GGUF has one.
    pub(crate) fn load_encoder(g: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = HParams::from_gguf(g)?;
        let tokens: Vec<String> = req(g.get_string_array("tokenizer.ggml.tokens"), "tokenizer.ggml.tokens")?.into_iter().map(str::to_string).collect();
        let d = hp.hidden;

        let mut conv = Vec::new();
        let mut in_ch = 1;
        for i in 0..hp.conv_dim.len() {
            let (out_ch, k) = (hp.conv_dim[i], hp.conv_kernel[i]);
            let w = g.load_f32(&format!("fe.conv.{i}.weight"))?;
            if w.len() != out_ch * in_ch * k {
                return Err(SessionError::Other(format!("wav2vec2: fe.conv.{i}.weight has {} values, expected {out_ch}*{in_ch}*{k}", w.len())));
            }
            let norm = if (hp.group_norm && i == 0) || !hp.group_norm {
                Some(Norm::load(g, &format!("fe.conv.{i}.norm"), out_ch, device)?)
            } else {
                None
            };
            conv.push(ConvLayer {
                w: Tensor::from_data(TensorData::new(w, [out_ch, in_ch, k]), device),
                bias: if hp.conv_bias { Some(vec1(g, &format!("fe.conv.{i}.bias"), out_ch, device)?) } else { None },
                norm,
                stride: hp.conv_stride[i],
            });
            in_ch = out_ch;
        }

        let fe_dim = in_ch;
        let (groups, kern) = (hp.pos_groups, hp.pos_kernel);
        let gc = d / groups;
        let pw = g.load_f32("pos_conv.weight")?;
        if pw.len() != d * gc * kern {
            return Err(SessionError::Other("wav2vec2: pos_conv.weight has the wrong size".into()));
        }
        let pb = g.load_f32("pos_conv.bias")?;
        let mut pos_w = Vec::new();
        let mut pos_b = Vec::new();
        for gi in 0..groups {
            let w = pw[gi * gc * gc * kern..(gi + 1) * gc * gc * kern].to_vec();
            pos_w.push(Tensor::from_data(TensorData::new(w, [gc, gc, kern]), device));
            pos_b.push(Tensor::from_data(TensorData::new(pb[gi * gc..(gi + 1) * gc].to_vec(), [gc]), device));
        }

        let lin = |name: &str, i: usize, o: usize| FastLinear::<B>::load(g, &format!("{name}.weight"), Some(&format!("{name}.bias")), i, o, device);
        let mut blocks = Vec::new();
        for l in 0..hp.n_layers {
            let p = format!("enc.blocks.{l}");
            blocks.push(Block {
                q: lin(&format!("{p}.attn.q"), d, d)?,
                k: lin(&format!("{p}.attn.k"), d, d)?,
                v: lin(&format!("{p}.attn.v"), d, d)?,
                out: lin(&format!("{p}.attn.out"), d, d)?,
                norm_attn: Norm::load(g, &format!("{p}.norm_attn"), d, device)?,
                fc1: lin(&format!("{p}.ffn.fc1"), d, hp.intermediate)?,
                fc2: lin(&format!("{p}.ffn.fc2"), hp.intermediate, d)?,
                norm_ffn: Norm::load(g, &format!("{p}.norm_ffn"), d, device)?,
            });
        }
        let proj_norm = if hp.proj_norm { Some(Norm::load(g, "proj.norm", fe_dim, device)?) } else { None };
        Ok(Wav2Vec2 {
            proj: lin("proj.linear", fe_dim, d)?,
            proj_norm,
            pos_w,
            pos_b,
            enc_norm: Norm::load(g, "enc.norm", d, device)?,
            head: if g.tensor("head.weight").is_some() { Some(lin("head", d, tokens.len())?) } else { None },
            blocks,
            conv,
            tokens,
            hp,
            device: device.clone(),
        })
    }

    /// CTC logits `[T, vocab]` for up to `CHUNK_SECS` of audio.
    fn logits(&self, audio: &[f32]) -> Tensor<B, 2> {
        let h = self.encode(audio);
        self.head.as_ref().expect("wav2vec2: CTC head checked at load").forward(h)
    }

    /// Encoder output `[T, hidden]` (after the final layer norm) for up to
    /// `CHUNK_SECS` of audio; 20 ms per frame.
    pub(crate) fn encode(&self, audio: &[f32]) -> Tensor<B, 2> {
        transcribe_core::timing::encode(|| {
            let hp = &self.hp;
            let mut pcm = audio.to_vec();
            if hp.do_normalize && !pcm.is_empty() {
                let n = pcm.len() as f64;
                let mean = pcm.iter().map(|&v| v as f64).sum::<f64>() / n;
                let var = pcm.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
                let inv = 1.0 / (var as f32 + hp.normalize_eps).sqrt();
                pcm.iter_mut().for_each(|v| *v = (*v - mean as f32) * inv);
            }
            let len = pcm.len();
            let mut x = Tensor::<B, 3>::from_data(TensorData::new(pcm, [1, 1, len]), &self.device);
            for (i, c) in self.conv.iter().enumerate() {
                x = conv1d(x, c.w.clone(), c.bias.clone(), ConvOptions::new([c.stride], [0], [1], 1));
                if let Some(n) = &c.norm {
                    if hp.group_norm {
                        // GroupNorm with one group per channel: normalize each
                        // channel over time.
                        let rows = x.squeeze::<2>(0); // [C, T]
                        let z = match crate::fast_ops::layer_norm_rows(&rows, None, None, 1e-5, crate::fast_ops::LnScale::Div) {
                            Some(z) => z,
                            None => {
                                let diff = rows.clone() - rows.mean_dim(1);
                                let var = diff.clone().powf_scalar(2.0).mean_dim(1);
                                diff / (var + 1e-5).sqrt()
                            }
                        };
                        x = (z * n.w.clone().unsqueeze_dim::<2>(1) + n.b.clone().unsqueeze_dim::<2>(1)).unsqueeze();
                    } else {
                        let t = x.dims()[2];
                        let y = n.layer(x.squeeze::<2>(0).transpose(), 1e-5);
                        x = y.transpose().reshape([1, self.conv[i].w.dims()[0], t]);
                    }
                }
                x = gelu(x);
            }
            let t = x.dims()[2];
            let mut h = crate::contiguous(x.squeeze::<2>(0).transpose()); // [T, C]
            if let Some(n) = &self.proj_norm {
                h = n.layer(h, hp.eps);
            }
            h = self.proj.forward(h);

            // Positional convolution (grouped), SamePad drops the last frame.
            let d = hp.hidden;
            let gc = d / hp.pos_groups;
            let hc = crate::contiguous(h.clone().transpose()).reshape([1, d, t]); // [1, D, T]
            let pad = hp.pos_kernel / 2;
            let parts: Vec<Tensor<B, 3>> = (0..hp.pos_groups)
                .map(|gi| {
                    let xs = hc.clone().slice([0..1, gi * gc..(gi + 1) * gc, 0..t]);
                    let y = conv1d(xs, self.pos_w[gi].clone(), Some(self.pos_b[gi].clone()), ConvOptions::new([1], [pad], [1], 1));
                    y.slice([0..1, 0..gc, 0..t])
                })
                .collect();
            let pos = gelu(Tensor::cat(parts, 1)).squeeze::<2>(0).transpose();
            h = h + pos;

            let heads = hp.n_heads;
            let scale = ((d / heads) as f32).sqrt().recip();
            let eps = hp.eps;
            if hp.stable {
                for b in &self.blocks {
                    let y = b.norm_attn.layer(h.clone(), eps);
                    h = h + b.out.forward(attention(b.q.forward(y.clone()), b.k.forward(y.clone()), b.v.forward(y), heads, scale));
                    let y = b.norm_ffn.layer(h.clone(), eps);
                    h = h + b.fc2.forward(gelu(b.fc1.forward(y)));
                }
                h = self.enc_norm.layer(h, eps);
            } else {
                h = self.enc_norm.layer(h, eps);
                for b in &self.blocks {
                    let a = b.out.forward(attention(b.q.forward(h.clone()), b.k.forward(h.clone()), b.v.forward(h.clone()), heads, scale));
                    h = b.norm_attn.layer(h + a, eps);
                    let f = b.fc2.forward(gelu(b.fc1.forward(h.clone())));
                    h = b.norm_ffn.layer(h + f, eps);
                }
            }
            h
        })
    }

    /// Encoder hidden size.
    pub(crate) fn hidden(&self) -> usize {
        self.hp.hidden
    }
}

/// Greedy CTC over `logits: [t, vocab]`: collapse repeats, drop blanks and the
/// special tokens (ids 1-3: `<s>`, `</s>`, `<unk>`). A blank between two equal
/// tokens keeps both.
#[cfg(test)]
fn greedy_ctc(logits: &[f32], t: usize, vocab: usize, blank: i32) -> (Vec<i32>, Vec<usize>) {
    greedy_ctc_boost(logits, t, vocab, blank, None)
}

fn greedy_ctc_boost(
    logits: &[f32],
    t: usize,
    vocab: usize,
    blank: i32,
    boost: Option<&transcribe_core::phrase_boost::PhraseBoost>,
) -> (Vec<i32>, Vec<usize>) {
    let (mut ids, mut frames) = (Vec::new(), Vec::new());
    let mut prev = -1i32;
    let mut boost_state = transcribe_core::phrase_boost::ROOT;
    let mut scratch = Vec::new();
    for f in 0..t {
        let row = &logits[f * vocab..(f + 1) * vocab];
        let best = match boost {
            Some(b) => b.biased_argmax(boost_state, row, blank as usize, &mut scratch) as i32,
            None => {
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a })
                    .0 as i32
            }
        };
        if best != prev && best != blank && !(1..=3).contains(&best) {
            if let Some(b) = boost {
                boost_state = b.next(boost_state, best);
            }
            ids.push(best);
            frames.push(f);
        }
        prev = best;
    }
    (ids, frames)
}

impl<B: Backend> Wav2Vec2<B> {
    /// Every linear with its GGUF weight name (LoRA training).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<B>)> {
        let mut out = vec![("proj.linear.weight".to_string(), &mut self.proj)];
        for (l, b) in self.blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{l}.{s}.weight");
            out.push((p("attn.q"), &mut b.q));
            out.push((p("attn.k"), &mut b.k));
            out.push((p("attn.v"), &mut b.v));
            out.push((p("attn.out"), &mut b.out));
            out.push((p("ffn.fc1"), &mut b.fc1));
            out.push((p("ffn.fc2"), &mut b.fc2));
        }
        if let Some(h) = self.head.as_mut() {
            out.push(("head.weight".to_string(), h));
        }
        out
    }

    /// CTC label ids of a transcript: characters of the vocabulary (tried
    /// as written, then upper/lower-cased) with words joined by the word
    /// delimiter. Fairseq letter targets (`|`, the 960h checkpoints) close
    /// every word, the last one too, as those models emit it; a space
    /// delimiter (omniASR) only separates words.
    fn char_targets(&self, text: &str) -> Result<Vec<i32>, SessionError> {
        let find = |p: &str| self.tokens.iter().position(|t| t == p).map(|i| i as i32);
        let delim = self.hp.word_delimiter.as_str();
        let sep = find(delim).ok_or_else(|| SessionError::Other(format!("wav2vec2: vocabulary has no word separator {delim:?}")))?;
        let close_last = delim == "|";
        let mut ids = Vec::new();
        let words: Vec<&str> = text.split_whitespace().collect();
        for (wi, word) in words.iter().enumerate() {
            for c in word.chars() {
                let s = c.to_string();
                let id = find(&s).or_else(|| find(&s.to_uppercase())).or_else(|| find(&s.to_lowercase()));
                ids.push(id.ok_or_else(|| SessionError::Other(format!("wav2vec2: character {c:?} is not in the vocabulary")))?);
            }
            if close_last || wi + 1 < words.len() {
                ids.push(sep);
            }
        }
        Ok(ids)
    }
}

/// LoRA training with the CTC loss (whole model in the CPU autodiff graph,
/// weights in their GGUF storage).
pub(crate) struct Wav2Vec2Trainer {
    m: Wav2Vec2<crate::qlora::Ad>,
}

impl Wav2Vec2Trainer {
    pub(crate) fn load(g: &GgufFile) -> Result<Self, SessionError> {
        Ok(Wav2Vec2Trainer { m: Wav2Vec2::load(g, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for Wav2Vec2Trainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let m = &self.m;
        if audio.len() > CHUNK_SECS * m.hp.sample_rate || audio.len() < 400 {
            return Err(SessionError::Other(format!("wav2vec2: training clips must be 0.025-{CHUNK_SECS} s")));
        }
        let targets = m.char_targets(text.trim())?;
        if targets.is_empty() {
            return Err(SessionError::Other("wav2vec2: empty training transcript".into()));
        }
        crate::lora_train::ctc_loss(m.logits(audio), &targets, m.hp.blank_id, &m.device)
    }
}

impl<B: Backend> Session for Wav2Vec2<B> {
    fn arch(&self) -> &'static str {
        "wav2vec2"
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
                    if let Ok(mut ids) = self.char_targets(term) {
                        // Drop a trailing word separator so the phrase matches at utterance end too.
                        if ids.last().and_then(|&id| self.tokens.get(id as usize)).map(String::as_str) == Some(self.hp.word_delimiter.as_str()) {
                            ids.pop();
                        }
                        if !ids.is_empty() {
                            phrases.push(ids);
                        }
                    }
                }
                let b = transcribe_core::phrase_boost::PhraseBoost::new(&phrases, 3.0);
                (!b.is_empty()).then_some(b)
            }
        };
        let chunk = CHUNK_SECS * self.hp.sample_rate;
        // 320 samples per encoder frame.
        let secs_per_frame = 320.0 / self.hp.sample_rate as f64;
        let mut n_tokens = 0usize;
        let mut aborted = false;
        let mut res = stamp_result(
            || {
                let mut words: Vec<Word> = Vec::new();
                let mut token_rows: Vec<transcribe_core::session::Token> = Vec::new();
                let emit_tokens = matches!(params.timestamps, transcribe_core::session::TimestampKind::Token | transcribe_core::session::TimestampKind::Auto);
                let mut cur: Option<Word> = None;
                for (ci, part) in audio.chunks(chunk).enumerate() {
                    if params.aborted() {
                        aborted = true;
                        break;
                    }
                    if part.len() < 400 {
                        continue;
                    }
                    let logits_t = self.logits(part);
                    let t = logits_t.dims()[0];
                    let logits: Vec<f32> = crate::host_vec(&logits_t);
                    let (ids, frames) = greedy_ctc_boost(&logits, t, self.tokens.len(), self.hp.blank_id, boost.as_ref());
                    n_tokens += ids.len();
                    let offset = (ci * chunk) as f64 / self.hp.sample_rate as f64;
                    for (&id, &f) in ids.iter().zip(&frames) {
                        let piece = self.tokens.get(id as usize).map(String::as_str).unwrap_or("");
                        let (start, end) = (offset + f as f64 * secs_per_frame, offset + (f + 1) as f64 * secs_per_frame);
                        if emit_tokens {
                            token_rows.push(transcribe_core::session::Token {
                                id,
                                text: piece.to_string(),
                                start,
                                end,
                                p: 1.0,
                                seg_index: Some(0),
                                word_index: None,
                            });
                        }
                        if piece == self.hp.word_delimiter {
                            words.extend(cur.take());
                        } else {
                            match cur.as_mut() {
                                Some(w) => {
                                    w.text.push_str(piece);
                                    w.end = end;
                                }
                                None => cur = Some(Word { start, end, text: piece.to_string() }),
                            }
                        }
                    }
                    // A chunk boundary ends the word in progress.
                    words.extend(cur.take());
                }
                words.extend(cur.take());
                let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
                let seg = Segment {
                    start: words.first().map_or(0.0, |w| w.start),
                    end: words.last().map_or(0.0, |w| w.end),
                    text: text.clone(),
                    words,
                    speaker: None,
                };
                Ok(Transcript {
                    text,
                    raw_text: None,
                    segments: if n_tokens > 0 { vec![seg] } else { Vec::new() },
                    tokens: token_rows,
                    language: params.language.clone(),
                    tokens_per_second: 0.0,
                    decode_secs: 0.0,
                })
            },
            1,
        )?;
        if res.decode_secs > 0.0 {
            res.tokens_per_second = n_tokens as f64 / res.decode_secs;
        }
        transcribe_core::session::partial(Ok(res), aborted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_collapses_repeats_but_keeps_doubles_across_a_blank() {
        // vocab 7: 0 blank, 1-3 specials, 4 '|', 5 'a', 6 'b'
        let seq = [5, 5, 0, 5, 6, 6, 2, 4, 6, 0, 0];
        let mut logits = vec![0.0f32; seq.len() * 7];
        for (t, &id) in seq.iter().enumerate() {
            logits[t * 7 + id] = 1.0;
        }
        let (ids, frames) = greedy_ctc(&logits, seq.len(), 7, 0);
        assert_eq!(ids, vec![5, 5, 6, 4, 6]);
        assert_eq!(frames, vec![0, 3, 4, 7, 8]);
    }

    #[test]
    fn greedy_ctc_boost_promotes_close_phrase_candidate() {
        // vocab 7: 0 blank, 1-3 specials, 4 '|', 5 'a', 6 'b'
        // First token of a phrase earns 0; once token 5 is emitted, token 6 earns +3.
        let mut logits = vec![0.0f32; 2 * 7];
        logits[5] = 1.0;
        logits[7 + 4] = 1.0;
        logits[7 + 6] = 0.2;
        let boost = transcribe_core::phrase_boost::PhraseBoost::new(&[vec![5, 6]], 3.0);
        let (ids_plain, _) = greedy_ctc(&logits, 2, 7, 0);
        assert_eq!(ids_plain, vec![5, 4]);
        let (ids, frames) = greedy_ctc_boost(&logits, 2, 7, 0, Some(&boost));
        assert_eq!(ids, vec![5, 6]);
        assert_eq!(frames, vec![0, 1]);
    }
}
