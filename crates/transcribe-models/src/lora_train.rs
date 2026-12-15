//! LoRA fine-tuning: train low-rank branches on the linear layers of a
//! model from (audio, transcript) pairs, on the CPU autodiff backend.
//!
//! The base weights stay frozen (and in their GGUF precision); only
//! `A: [rank, in]` and `B: [out, rank]` of the targeted layers are trained,
//! with Adam. The result is a [`LoraAdapter`] that `load_model_with` merges
//! back at load time, on any backend.
//!
//! A family is trainable when it implements [`LoraModel`]: its linears as
//! [`FastLinear`]s and a differentiable loss. Whisper does it directly; the
//! families answering through the shared LLM decoder implement
//! [`PromptFamily`] (their prompt with the audio in place, and the answer
//! tokens) and train that decoder's layers, loaded once and shared with
//! the autodiff copy. Base weights stay in their GGUF storage (QLoRA, see
//! [`crate::qlora`]).

use std::path::Path;

use burn::backend::Autodiff;
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use transcribe_core::backend::Cpu;
use transcribe_core::gguf::GgufFile;
use transcribe_core::lora::{LoraAdapter, LoraPair};
use transcribe_core::session::SessionError;

use crate::fast_linear::{FastLinear, LoraBranch};

type Ad = Autodiff<Cpu>;

/// A model whose linear layers can carry trainable low-rank branches.
pub(crate) trait LoraModel<A: Backend> {
    /// Every linear layer, with the name of its GGUF weight tensor.
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<A>)>;
    /// Differentiable training loss of one sample.
    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<A, 1>, SessionError>;
}

/// Mean cross-entropy of `targets` read from `logits: [rows, vocab]`,
/// target `j` at row `first + j` (teacher forcing: the row before it).
///
/// `TRANSCRIBE_LORA_CHECK=1` reports, per sample, how many targets are not
/// the model's own top choice and the least likely ones. Fed a model's own
/// greedy transcript every position must match; otherwise the targets are
/// tokenized or formatted differently from what the model emits.
pub(crate) fn target_xent<A: Backend>(logits: Tensor<A, 2>, first: usize, targets: &[i32], device: &A::Device) -> Tensor<A, 1> {
    let [_, vocab] = logits.dims();
    let n = targets.len();
    let logp = burn::tensor::activation::log_softmax(logits.slice([first..first + n, 0..vocab]), 1);
    if std::env::var_os("TRANSCRIBE_LORA_CHECK").is_some() {
        let lp = crate::host_vec(&logp);
        let mut miss = 0;
        let mut worst: Vec<(f32, usize)> = Vec::with_capacity(n);
        for (j, &t) in targets.iter().enumerate() {
            let row = &lp[j * vocab..(j + 1) * vocab];
            if crate::qwen3_asr::argmax_f32(row) != t {
                miss += 1;
            }
            worst.push((row[t as usize], j));
        }
        worst.sort_by(|a, b| a.0.total_cmp(&b.0));
        let worst: Vec<String> = worst.iter().take(3).map(|(lp, j)| format!("#{j} {lp:.2}")).collect();
        eprintln!("  check: {miss}/{n} targets are not the model's top choice; least likely: {}", worst.join(", "));
    }
    let idx = Tensor::<A, 2, burn::tensor::Int>::from_data(TensorData::new(targets.to_vec(), [n, 1]), device);
    logp.gather(1, idx).mean().neg()
}

/// A family whose answer comes from the shared LLM decoder
/// ([`crate::qwen3_asr::Qwen3Decoder`]).
pub(crate) trait PromptFamily {
    fn decoder(&self) -> &crate::qwen3_asr::Qwen3Decoder<Cpu>;
    /// Prompt of one training clip and the answer tokens, ending with the
    /// token decoding stops at.
    fn train_example(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, Vec<i32>), SessionError>;
    /// Multiplier of token embeddings (Granite).
    fn embed_mult(&self) -> f32 {
        1.0
    }
}

/// [`LoraModel`] of a [`PromptFamily`]: the family builds prompts (encoder
/// on its inference path), the autodiff copy of its decoder scores answers.
struct PromptTrainer {
    family: Box<dyn PromptFamily>,
    dec: crate::qwen3_asr::Qwen3Decoder<Ad>,
}

impl PromptTrainer {
    fn new(family: Box<dyn PromptFamily>) -> Self {
        let dec = family.decoder().to_autodiff();
        PromptTrainer { family, dec }
    }
}

impl LoraModel<Ad> for PromptTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<Ad>)> {
        self.dec.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<Ad, 1>, SessionError> {
        let (pieces, targets) = self.family.train_example(audio, text, language)?;
        if targets.len() < 2 {
            return Err(SessionError::Other("empty training transcript".into()));
        }
        let dev = Default::default();
        let mult = self.family.embed_mult();
        let prompt = crate::qwen3_asr::embed_prompt(&self.dec, &pieces, mult, &dev);
        Ok(self.dec.sequence_xent(prompt, &targets, mult, &dev))
    }
}

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub rank: usize,
    /// The branch is scaled by `alpha / rank`.
    pub alpha: f32,
    pub lr: f32,
    pub epochs: usize,
    /// Samples per optimizer step (gradients are accumulated).
    pub batch: usize,
    /// Regex over GGUF tensor names selecting the layers to adapt.
    pub targets: String,
    pub weight_decay: f32,
    /// Global gradient-norm clip (0 = off).
    pub clip: f32,
    pub seed: u64,
    /// Language of samples that do not carry their own.
    pub language: Option<String>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            rank: 8,
            alpha: 16.0,
            lr: 1e-3,
            epochs: 3,
            batch: 1,
            // Query and value projections of every attention block: the
            // usual LoRA choice.
            targets: r"attn\.(q|v)\.weight$".into(),
            weight_decay: 0.0,
            clip: 1.0,
            seed: 0,
            language: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainSample {
    /// 16 kHz mono.
    pub audio: Vec<f32>,
    pub text: String,
    pub language: Option<String>,
}

/// Progress of one sample.
#[derive(Debug, Clone, Copy)]
pub struct TrainStep {
    pub epoch: usize,
    /// Sample index within the run, from 0.
    pub sample: usize,
    pub total: usize,
    pub loss: f32,
}

/// One adapted layer: parameters in the layout the forward pass uses
/// (`a_t: [in, rank]`, `b_t: [rank, out]`) and their Adam moments.
struct Param {
    name: String,
    index: usize,
    in_dim: usize,
    out_dim: usize,
    a_t: Vec<f32>,
    b_t: Vec<f32>,
    grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// Architectures [`train_lora`] can fine-tune.
pub const TRAINABLE: &[&str] = &["whisper", "qwen3_asr", "funasr_nano", "canary_qwen", "moss", "granite", "canary", "cohere_asr", "cohere_v2", "moonshine", "moonshine_streaming"];

/// Fine-tune the model at `model` on `samples`. `resume` continues from an
/// adapter (same rank and layers); `on_step` is called after every sample.
pub fn train_lora(
    model: &Path,
    samples: &[TrainSample],
    cfg: &TrainConfig,
    resume: Option<&LoraAdapter>,
    on_step: &mut dyn FnMut(&TrainStep),
) -> Result<LoraAdapter, SessionError> {
    let gguf = GgufFile::open(model)?;
    let arch = gguf.require_str("general.architecture")?.to_string();
    let device = <Ad as Backend>::Device::default();
    let adapter = match arch.as_str() {
        "whisper" => {
            let mut m = crate::whisper::WhisperTrainer::<Ad>::load(&gguf, &device)?;
            train(&mut m, samples, cfg, resume, on_step)?
        }
        "qwen3_asr" | "funasr_nano" | "canary_qwen" | "moss" | "granite" | "granite_speech" => {
            let dev = Default::default();
            let family: Box<dyn PromptFamily> = match arch.as_str() {
                "qwen3_asr" => Box::new(crate::qwen3_asr::Qwen3Asr::<Cpu>::load(&gguf, &dev)?),
                "funasr_nano" => Box::new(crate::funasr_nano::FunasrNano::<Cpu>::load(&gguf, &dev)?),
                "canary_qwen" => Box::new(crate::canary_qwen::CanaryQwen::<Cpu>::load(&gguf, &dev)?),
                "moss" => Box::new(crate::moss::Moss::<Cpu>::load(&gguf, &dev)?),
                _ => Box::new(crate::granite::Granite::<Cpu>::load(&gguf, &dev)?),
            };
            train(&mut PromptTrainer::new(family), samples, cfg, resume, on_step)?
        }
        "canary" => train(&mut crate::canary::CanaryTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "cohere" | "cohere_asr" => train(&mut crate::cohere::CohereTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "cohere_v2" => train(&mut crate::cohere_v2::CohereV2Trainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "moonshine" => train(&mut crate::moonshine::MoonshineTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "moonshine_streaming" => train(&mut crate::moonshine_streaming::MoonshineStreamingTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        other => {
            return Err(SessionError::Unsupported(format!(
                "LoRA training is not implemented for {other}; trainable: {}",
                TRAINABLE.join(", ")
            )))
        }
    };
    Ok(LoraAdapter { base_arch: Some(arch), ..adapter })
}

fn train<M: LoraModel<Ad>>(
    model: &mut M,
    samples: &[TrainSample],
    cfg: &TrainConfig,
    resume: Option<&LoraAdapter>,
    on_step: &mut dyn FnMut(&TrainStep),
) -> Result<LoraAdapter, SessionError> {
    if samples.is_empty() {
        return Err(SessionError::Other("no training samples".into()));
    }
    let re = fancy_regex::Regex::new(&cfg.targets).map_err(|e| SessionError::Other(format!("--targets: {e}")))?;
    let device = <Ad as Backend>::Device::default();
    let rank = cfg.rank.max(1);
    let mut seed = cfg.seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut uniform = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32
    };

    let mut params: Vec<Param> = Vec::new();
    for (index, (name, lin)) in model.linears().into_iter().enumerate() {
        if !re.is_match(&name).unwrap_or(false) {
            continue;
        }
        let (in_dim, out_dim) = lin.dims();
        let (a_t, b_t) = match resume.and_then(|r| r.pairs.get(&name)) {
            Some(p) => {
                if (p.rank, p.in_dim, p.out_dim) != (rank, in_dim, out_dim) {
                    return Err(SessionError::Other(format!(
                        "{name}: the adapter to resume is rank {} [{} x {}], training asks for rank {rank} [{out_dim} x {in_dim}]",
                        p.rank, p.out_dim, p.in_dim
                    )));
                }
                // Fold the adapter's own scale into B so the new alpha applies.
                let fix = p.scale() / (cfg.alpha / rank as f32);
                (transpose(&p.a, rank, in_dim), transpose(&p.b, out_dim, rank).iter().map(|v| v * fix).collect())
            }
            // A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0: the branch starts as a no-op.
            None => {
                let bound = 1.0 / (in_dim as f32).sqrt();
                ((0..in_dim * rank).map(|_| (uniform() * 2.0 - 1.0) * bound).collect(), vec![0.0f32; rank * out_dim])
            }
        };
        let n = a_t.len() + b_t.len();
        params.push(Param { name, index, in_dim, out_dim, a_t, b_t, grad: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n] });
    }
    if params.is_empty() {
        return Err(SessionError::Other(format!("--targets {:?} matches no linear layer of the model", cfg.targets)));
    }

    let scale = cfg.alpha / rank as f32;
    let batch = cfg.batch.max(1);
    let total = cfg.epochs.max(1) * samples.len();
    let steps = total.div_ceil(batch);
    let warmup = (steps / 10).clamp(1, 20);
    let (beta1, beta2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let (mut seen, mut step, mut in_batch) = (0usize, 0usize, 0usize);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    for epoch in 0..cfg.epochs.max(1) {
        // Fisher-Yates with the run's generator.
        for i in (1..order.len()).rev() {
            order.swap(i, (uniform() * (i + 1) as f32) as usize % (i + 1));
        }
        for &si in &order {
            let sample = &samples[si];
            // Fresh leaves for this pass.
            let mut leaves: Vec<(Tensor<Ad, 2>, Tensor<Ad, 2>)> = Vec::with_capacity(params.len());
            {
                let mut linears = model.linears();
                for p in &params {
                    let a = Tensor::<Ad, 2>::from_data(TensorData::new(p.a_t.clone(), [p.in_dim, rank]), &device).require_grad();
                    let b = Tensor::<Ad, 2>::from_data(TensorData::new(p.b_t.clone(), [rank, p.out_dim]), &device).require_grad();
                    linears[p.index].1.set_lora(LoraBranch { a_t: a.clone(), b_t: b.clone(), scale });
                    leaves.push((a, b));
                }
            }
            let lang = sample.language.as_deref().or(cfg.language.as_deref());
            let loss = model.loss(&sample.audio, &sample.text, lang)?;
            let loss_value = crate::host_vec(&loss.clone().inner())[0];
            if !loss_value.is_finite() {
                return Err(SessionError::Other(format!("loss is {loss_value} at sample {seen}: lower --lr")));
            }
            let grads = loss.backward();
            let mut any = false;
            for (p, (a, b)) in params.iter_mut().zip(&leaves) {
                let (Some(ga), Some(gb)) = (a.grad(&grads), b.grad(&grads)) else { continue };
                any = true;
                let (ga, gb) = (crate::host_vec(&ga), crate::host_vec(&gb));
                p.grad.iter_mut().zip(ga.iter().chain(&gb)).for_each(|(g, x)| *g += x);
            }
            if !any {
                return Err(SessionError::Other("no gradient reaches the adapted layers".into()));
            }
            on_step(&TrainStep { epoch, sample: seen, total, loss: loss_value });
            seen += 1;
            in_batch += 1;
            if in_batch < batch && seen < total {
                continue;
            }

            // Adam step on the mean gradient of the batch.
            step += 1;
            let inv = 1.0 / in_batch as f32;
            in_batch = 0;
            let norm = params.iter().flat_map(|p| &p.grad).map(|g| (g * inv) as f64 * (g * inv) as f64).sum::<f64>().sqrt() as f32;
            let clip = if cfg.clip > 0.0 && norm > cfg.clip { cfg.clip / norm } else { 1.0 };
            let lr = cfg.lr * (step as f32 / warmup as f32).min(1.0);
            let (c1, c2) = (1.0 - beta1.powi(step as i32), 1.0 - beta2.powi(step as i32));
            for p in &mut params {
                let na = p.a_t.len();
                for (i, g) in p.grad.iter_mut().enumerate() {
                    let gi = *g * inv * clip;
                    *g = 0.0;
                    p.m[i] = beta1 * p.m[i] + (1.0 - beta1) * gi;
                    p.v[i] = beta2 * p.v[i] + (1.0 - beta2) * gi * gi;
                    let w = if i < na { &mut p.a_t[i] } else { &mut p.b_t[i - na] };
                    *w -= lr * ((p.m[i] / c1) / ((p.v[i] / c2).sqrt() + eps) + cfg.weight_decay * *w);
                }
            }
        }
    }

    let mut adapter = LoraAdapter::default();
    for p in params {
        let pair = LoraPair {
            rank,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            a: transpose(&p.a_t, p.in_dim, rank),
            b: transpose(&p.b_t, rank, p.out_dim),
            alpha: cfg.alpha,
        };
        adapter.pairs.insert(p.name, pair);
    }
    Ok(adapter)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `y = x W^T` regressed onto a target that differs from the frozen
    /// weights by a rank-1 matrix: the branch must learn it.
    struct Toy {
        lin: FastLinear<Ad>,
        target: Vec<f32>,
    }

    const IN: usize = 6;
    const OUT: usize = 4;

    impl LoraModel<Ad> for Toy {
        fn linears(&mut self) -> Vec<(String, &mut FastLinear<Ad>)> {
            vec![("toy.attn.q.weight".into(), &mut self.lin)]
        }
        fn loss(&self, audio: &[f32], _text: &str, _lang: Option<&str>) -> Result<Tensor<Ad, 1>, SessionError> {
            let dev = Default::default();
            let x = Tensor::<Ad, 2>::from_data(TensorData::new(audio.to_vec(), [audio.len() / IN, IN]), &dev);
            let want: Vec<f32> = audio.chunks(IN).flat_map(|r| (0..OUT).map(|o| (0..IN).map(|i| r[i] * self.target[o * IN + i]).sum::<f32>())).collect();
            let y = Tensor::<Ad, 2>::from_data(TensorData::new(want, [audio.len() / IN, OUT]), &dev);
            Ok((self.lin.forward(x) - y).powf_scalar(2.0).mean().reshape([1]))
        }
    }

    #[test]
    fn branch_learns_a_low_rank_change_and_exports_it() {
        let dev = Default::default();
        let w: Vec<f32> = (0..OUT * IN).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1).collect();
        let (u, v) = ([0.5f32, -1.0, 0.25, 0.75], [1.0f32, 0.5, -0.5, 0.25, -1.0, 0.75]);
        let target: Vec<f32> = (0..OUT * IN).map(|i| w[i] + u[i / IN] * v[i % IN]).collect();
        let mut toy = Toy { lin: FastLinear::<Ad>::from_row_major(&w, None, IN, OUT, &dev), target: target.clone() };
        let samples: Vec<TrainSample> = (0..8)
            .map(|s| TrainSample {
                audio: (0..4 * IN).map(|i| (((i + s * 5) * 13 % 17) as f32 - 8.0) * 0.1).collect(),
                text: String::new(),
                language: None,
            })
            .collect();
        let cfg = TrainConfig { rank: 2, alpha: 2.0, lr: 0.05, epochs: 150, clip: 0.0, ..Default::default() };
        let mut losses = Vec::new();
        let adapter = train(&mut toy, &samples, &cfg, None, &mut |s| losses.push(s.loss)).unwrap();
        let (first, last) = (losses[..8].iter().sum::<f32>() / 8.0, losses[losses.len() - 8..].iter().sum::<f32>() / 8.0);
        assert!(last < first * 1e-3, "loss {first} -> {last}");
        // The exported pair reproduces the change of weights.
        let d = adapter.pairs["toy.attn.q.weight"].delta(1.0);
        let err = d.iter().zip(w.iter().zip(&target)).map(|(d, (w, t))| (w + d - t).abs()).fold(0.0, f32::max);
        assert!(err < 0.05, "max err {err}");
        // Resuming keeps the learned branch: the loss starts where it ended.
        let mut again = Vec::new();
        let cfg2 = TrainConfig { epochs: 1, lr: 1e-6, ..cfg.clone() };
        train(&mut toy, &samples, &cfg2, Some(&adapter), &mut |s| again.push(s.loss)).unwrap();
        assert!(again[0] < first * 1e-2, "resumed at {}", again[0]);
        // A filter that matches nothing is an error, not a silent no-op.
        let none = TrainConfig { targets: "nothing".into(), ..cfg };
        assert!(train(&mut toy, &samples, &none, None, &mut |_| {}).is_err());
    }
}
