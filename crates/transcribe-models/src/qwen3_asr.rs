//! Qwen3-ASR family (port of transcribe.cpp/src/arch/qwen3_asr + src/causal_lm).
//!
//! Audio encoder (3x Conv2d subsampler + bidirectional Transformer + post head)
//! + Qwen3 causal LM decoder (GQA, per-head Q/K RMSNorm, NeoX RoPE, SwiGLU,
//! tied lm_head). The Qwen3 decoder primitives are `pub(crate)` for reuse by
//! `funasr_nano`.

use crate::fast_ops::Mm;
use crate::fast_ops::{gelu, silu, softmax};
use transcribe_core::backend::Backend;
use transcribe_core::backend::Cpu;
use crate::conv2d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgmlType, GgufError, GgufFile};
use std::time::Instant;
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

use crate::sensevoice::{layer_norm_eps, load_1d};

const ENC_LAYER_NORM_EPS: f32 = 1e-5;
const DEFAULT_MAX_NEW_TOKENS: usize = 448;
/// Transcript tokens per second of audio the decode budget allows for (transcribe.cpp's
/// `k_transcript_tokens_per_sec`): without it a long clip is cut at the fixed default.
const BUDGET_TOKENS_PER_SEC: f64 = 12.0;
/// Tokens kept free for the answer when checking that a prompt fits the decoder context.
const GEN_RESERVE: usize = 256;

/// Decode budget for `t_enc` audio tokens: the fixed default or 12 tokens per second of
/// audio (each audio token covers `8 * hop` samples), whichever is larger, clamped to what
/// is left of the `ceiling`-token context after the prompt.
fn decode_budget(t_enc: usize, hop: usize, sample_rate: usize, t_prompt: usize, ceiling: usize) -> usize {
    let seconds = t_enc as f64 * 8.0 * hop as f64 / sample_rate.max(1) as f64;
    let predicted = (seconds * BUDGET_TOKENS_PER_SEC) as usize;
    predicted.max(DEFAULT_MAX_NEW_TOKENS).min(ceiling.saturating_sub(t_prompt))
}

// ---------------------------------------------------------------------------
// Shared Qwen3 causal LM decoder (reused by funasr_nano)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct Qwen3DecConfig {
    pub n_layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// Llama-family variations (defaults: plain Qwen3).
    pub variant: DecVariant,
}

/// What separates the Llama-style decoders sharing [`Qwen3Decoder`].
#[derive(Clone, Debug)]
pub(crate) struct DecVariant {
    /// Per-head RMS norm on q and k (Qwen3); off for Llama/Granite.
    pub qk_norm: bool,
    /// Attention score scale; `None` = `1/sqrt(head_dim)`.
    pub attn_scale: Option<f32>,
    /// Scale on each residual branch (Granite `residual_multiplier`).
    pub residual_mult: f32,
    /// Logits are divided by this (Granite `logits_scaling`).
    pub logits_div: f32,
    /// Untied output head tensor; `None` = tied to `dec.token_embd.weight`.
    pub head: Option<&'static str>,
    /// Sliding attention window (Mistral): a query at `p` sees keys `p-W+1..=p`.
    pub sliding_window: Option<usize>,
    /// Ids `>= n` are never sampled (omniASR's language / control tokens,
    /// which its generation config suppresses); `None` = the whole vocabulary.
    pub sample_vocab: Option<usize>,
}

impl Default for DecVariant {
    fn default() -> Self {
        Self { qk_norm: true, attn_scale: None, residual_mult: 1.0, logits_div: 1.0, head: None, sliding_window: None, sample_vocab: None }
    }
}

pub(crate) struct Qwen3DecBlock<B: Backend> {
    pub norm_attn_w: Tensor<B, 1>,
    pub norm_ffn_w: Tensor<B, 1>,
    pub attn_q: crate::fast_linear::FastLinear<B>,
    pub attn_k: crate::fast_linear::FastLinear<B>,
    pub attn_v: crate::fast_linear::FastLinear<B>,
    pub attn_o: crate::fast_linear::FastLinear<B>,
    pub attn_q_norm: Option<Tensor<B, 1>>,
    pub attn_k_norm: Option<Tensor<B, 1>>,
    pub ffn_gate: crate::fast_linear::FastLinear<B>,
    pub ffn_up: crate::fast_linear::FastLinear<B>,
    pub ffn_down: crate::fast_linear::FastLinear<B>,
}

pub(crate) struct Qwen3Decoder<B: Backend> {
    pub cfg: Qwen3DecConfig,
    /// Token embedding + LM head (tied: embedding rows read from the head).
    lm: crate::fast_linear::LmEmbed<B>,
    /// Host KV cache in f16 (see [`crate::KvType`]).
    kv_f16: bool,
    pub blocks: Vec<Qwen3DecBlock<B>>,
    pub final_norm_w: Tensor<B, 1>,
    /// Host copies of the norm weights and RoPE frequencies for the CPU path (empty elsewhere).
    host: Option<HostNorms>,
    /// GGUF prefix of the blocks (`dec.blocks`), for the linears' names.
    layer_prefix: String,
}

/// Norm weights as host vectors: the CPU decoder never builds a tensor per step.
struct HostNorms {
    attn: Vec<Vec<f32>>,
    ffn: Vec<Vec<f32>>,
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    last: Vec<f32>,
    rope_inv_freq: Vec<f64>,
}

/// Per-layer, per-KV-head keys and values, `[position][head_dim]` appended in place.
#[derive(Default)]
pub(crate) struct HostKvLayer {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// The same in half precision when the cache is f16 (`k`/`v` stay empty).
    k16: Vec<Vec<half::f16>>,
    v16: Vec<Vec<half::f16>>,
    /// Absolute position of the first stored key (> 0 once a sliding window trimmed it).
    start: usize,
    hd: usize,
}

impl HostKvLayer {
    fn new(n_kv: usize, hd: usize, f16: bool) -> Self {
        let heads = |on: bool| if on { vec![Vec::new(); n_kv] } else { Vec::new() };
        let heads16 = |on: bool| if on { vec![Vec::new(); n_kv] } else { Vec::new() };
        HostKvLayer { k: heads(!f16), v: heads(!f16), k16: heads16(f16), v16: heads16(f16), start: 0, hd }
    }

    fn is_f16(&self) -> bool {
        !self.k16.is_empty()
    }

    fn push(&mut self, g: usize, k: &[f32], v: &[f32]) {
        if self.is_f16() {
            self.k16[g].extend(k.iter().map(|&x| half::f16::from_f32(x)));
            self.v16[g].extend(v.iter().map(|&x| half::f16::from_f32(x)));
        } else {
            self.k[g].extend_from_slice(k);
            self.v[g].extend_from_slice(v);
        }
    }

    /// Keep elements `from..to` of every head's keys and values.
    fn keep(&mut self, from: usize, to: usize) {
        for x in self.k.iter_mut().chain(&mut self.v) {
            x.truncate(to);
            x.drain(..from.min(x.len()));
        }
        for x in self.k16.iter_mut().chain(&mut self.v16) {
            x.truncate(to);
            x.drain(..from.min(x.len()));
        }
    }

    /// Head `g`'s keys and values as f32 (a copy for an f16 cache).
    fn head_f32(&self, g: usize) -> (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) {
        use std::borrow::Cow;
        if self.is_f16() {
            let widen = |x: &[half::f16]| {
                let mut out = vec![0.0f32; x.len()];
                crate::fast_ops::f16_to_f32_into(x, &mut out);
                Cow::Owned(out)
            };
            (widen(&self.k16[g]), widen(&self.v16[g]))
        } else {
            (Cow::Borrowed(&self.k[g][..]), Cow::Borrowed(&self.v[g][..]))
        }
    }
}

pub(crate) struct KvCache<B: Backend> {
    /// Per-layer `(K, V)` with shape `[n_kv_heads, seq_len, head_dim]` (device path).
    pub layers: Vec<Option<(Tensor<B, 3>, Tensor<B, 3>)>>,
    /// Absolute position of the first key in each device-path layer.
    starts: Vec<usize>,
    /// CPU path: caches grown in place; re-concatenating tensors every token and repeating
    /// them per query head cost more than the weight products on a long prompt.
    host: Vec<HostKvLayer>,
}

impl<B: Backend> KvCache<B> {
    pub fn new(n_layers: usize) -> Self {
        KvCache {
            layers: vec![None; n_layers],
            starts: vec![0; n_layers],
            host: Vec::new(),
        }
    }

    /// Drop every key/value at absolute position `>= len` (rejected
    /// speculative drafts).
    pub fn truncate(&mut self, len: usize) {
        for l in &mut self.host {
            let keep = len.saturating_sub(l.start) * l.hd;
            l.keep(0, keep);
        }
        for (layer, &start) in self.layers.iter_mut().zip(&self.starts) {
            if let Some((k, v)) = layer.take() {
                let [h, t, d] = k.dims();
                let keep = len.saturating_sub(start).min(t);
                *layer = (keep > 0).then(|| (k.slice([0..h, 0..keep, 0..d]), v.slice([0..h, 0..keep, 0..d])));
            }
        }
    }
}

/// Query rows up to which the host decoder attends row by row instead of by GEMM.
const SMALL_T: usize = 16;

/// [`Qwen3Decoder::greedy_batch`] over clips prepared one by one (encoded
/// and prefilled), keeping each clip's context `P` and preparation error.
pub(crate) fn decode_prepared<D: Backend, P>(
    decoder: &Qwen3Decoder<D>,
    prepared: Vec<Result<(BatchSeq<D>, P), SessionError>>,
    embed_mult: f32,
    temperature: f32,
    spec_drafts: Option<usize>,
    stop: &dyn Fn(i32) -> bool,
    abort: Option<&transcribe_core::session::AbortHook>,
    device: &D::Device,
) -> (Vec<Result<(BatchSeq<D>, P), SessionError>>, bool) {
    let (mut seqs, mut ctx, mut out) = (Vec::new(), Vec::new(), Vec::with_capacity(prepared.len()));
    for p in prepared {
        match p {
            Ok((s, c)) => {
                seqs.push(s);
                ctx.push(c);
                out.push(None);
            }
            Err(e) => out.push(Some(Err(e))),
        }
    }
    let aborted = match decoder.decode_batch(&mut seqs, embed_mult, temperature, spec_drafts, stop, abort, device) {
        Ok(a) => a,
        Err(e) => {
            let r = out
                .into_iter()
                .map(|r| match r {
                    Some(Err(prep)) => Err(prep),
                    _ => Err(SessionError::Other(e.to_string())),
                })
                .collect();
            return (r, false);
        }
    };
    let mut done = seqs.into_iter().zip(ctx);
    (out.into_iter().map(|r| r.unwrap_or_else(|| Ok(done.next().expect("one sequence per prepared clip")))).collect(), aborted)
}

/// One stretch of a decoder prompt: token ids (embedded by the decoder,
/// scaled by the family's embedding multiplier) or ready rows (audio
/// embeddings, `[n, hidden]` row-major).
pub(crate) enum PromptPiece {
    Ids(Vec<i32>),
    Rows(Vec<f32>),
}

/// The prompt `[P, hidden]` described by `pieces`.
pub(crate) fn embed_prompt<D: Backend>(dec: &Qwen3Decoder<D>, pieces: &[PromptPiece], embed_mult: f32, device: &D::Device) -> Tensor<D, 2> {
    let h = dec.cfg.hidden;
    let parts: Vec<Tensor<D, 2>> = pieces
        .iter()
        .filter(|p| !matches!(p, PromptPiece::Ids(v) if v.is_empty()) && !matches!(p, PromptPiece::Rows(v) if v.is_empty()))
        .map(|p| match p {
            PromptPiece::Ids(ids) => {
                let e = dec.embed_ids(ids, device);
                if embed_mult != 1.0 {
                    e * embed_mult
                } else {
                    e
                }
            }
            PromptPiece::Rows(r) => Tensor::from_data(TensorData::new(r.clone(), [r.len() / h, h]), device),
        })
        .collect();
    Tensor::cat(parts, 0)
}

impl Qwen3Decoder<Cpu> {
    /// The same decoder on the CPU autodiff backend, sharing the linears'
    /// weights (LoRA training on a loaded model).
    pub(crate) fn to_autodiff(&self) -> Qwen3Decoder<crate::qlora::Ad> {
        let dev = Default::default();
        let t = |x: &Tensor<Cpu, 1>| Tensor::<crate::qlora::Ad, 1>::from_data(TensorData::new(crate::host_vec(x), [x.dims()[0]]), &dev);
        Qwen3Decoder {
            cfg: self.cfg.clone(),
            lm: self.lm.to_autodiff(),
            kv_f16: false,
            blocks: self
                .blocks
                .iter()
                .map(|b| Qwen3DecBlock {
                    norm_attn_w: t(&b.norm_attn_w),
                    norm_ffn_w: t(&b.norm_ffn_w),
                    attn_q: b.attn_q.to_autodiff(),
                    attn_k: b.attn_k.to_autodiff(),
                    attn_v: b.attn_v.to_autodiff(),
                    attn_o: b.attn_o.to_autodiff(),
                    attn_q_norm: b.attn_q_norm.as_ref().map(t),
                    attn_k_norm: b.attn_k_norm.as_ref().map(t),
                    ffn_gate: b.ffn_gate.to_autodiff(),
                    ffn_up: b.ffn_up.to_autodiff(),
                    ffn_down: b.ffn_down.to_autodiff(),
                })
                .collect(),
            final_norm_w: t(&self.final_norm_w),
            host: None,
            layer_prefix: self.layer_prefix.clone(),
        }
    }
}

/// Rows `t` of one sequence at `pos_start`, with its cache (host forward).
struct Span<'a, B: Backend> {
    kv: &'a mut KvCache<B>,
    pos_start: usize,
    t: usize,
}

/// A prefilled sequence for [`Qwen3Decoder::greedy_batch`]: `next` is the
/// token to feed at position `pos`; `generated` collects the fed tokens.
pub(crate) struct BatchSeq<B: Backend> {
    pub kv: KvCache<B>,
    pub pos: usize,
    pub next: i32,
    pub generated: Vec<i32>,
    pub max_new: usize,
}

pub(crate) fn rms_norm_2d<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::rms_norm_gpu(&x, w, eps) {
        return y;
    }
    let ms = x.clone().powf_scalar(2.0).mean_dim(1);
    let inv = (ms + eps).sqrt().recip();
    x * inv * w.clone().unsqueeze::<2>()
}

pub(crate) fn rms_norm_3d<B: Backend>(x: Tensor<B, 3>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 3> {
    let ms = x.clone().powf_scalar(2.0).mean_dim(2);
    let inv = (ms + eps).sqrt().recip();
    x * inv * w.clone().unsqueeze::<3>()
}

/// NeoX (`rotate_half`) RoPE on `[n_heads, T, head_dim]` starting at `pos_start`.
pub(crate) fn build_rope_tables<B: Backend>(
    t: usize,
    head_dim: usize,
    pos_start: usize,
    rope_theta: f32,
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|k| 1.0 / (rope_theta as f64).powf((2 * k) as f64 / head_dim as f64))
        .collect();
    let mut cos_v = Vec::with_capacity(t * half);
    let mut sin_v = Vec::with_capacity(t * half);
    for p in 0..t {
        let pos = (pos_start + p) as f64;
        for &freq in &inv_freq {
            let ang = pos * freq;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    (
        Tensor::<B, 3>::from_data(TensorData::new(cos_v, [1, t, half]), device),
        Tensor::<B, 3>::from_data(TensorData::new(sin_v, [1, t, half]), device),
    )
}

fn apply_rope_neox<B: Backend>(
    x: Tensor<B, 3>,
    cos: &Tensor<B, 3>,
    sin: &Tensor<B, 3>,
) -> Tensor<B, 3> {
    let [n_heads, t, head_dim] = x.dims();
    let half = head_dim / 2;
    let x1 = x.clone().slice([0..n_heads, 0..t, 0..half]);
    let x2 = x.slice([0..n_heads, 0..t, half..head_dim]);
    let o1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let o2 = x2 * cos.clone() + x1 * sin.clone();
    Tensor::cat(vec![o1, o2], 2)
}

fn repeat_kv<B: Backend>(x: Tensor<B, 3>, n_rep: usize) -> Tensor<B, 3> {
    if n_rep == 1 {
        return x;
    }
    let [n_kv, t, hd] = x.dims();
    x.unsqueeze_dim::<4>(1)
        .repeat_dim(1, n_rep)
        .reshape([n_kv * n_rep, t, hd])
}

/// Causal (+ sliding window) mask for queries at `q0..q0+t_q` over keys at `k0..k0+t_kv`.
fn causal_mask<B: Backend>(t_q: usize, t_kv: usize, q0: usize, k0: usize, window: usize, device: &B::Device) -> Tensor<B, 3> {
    let mut m = vec![0.0f32; t_q * t_kv];
    for i in 0..t_q {
        let aq = q0 + i;
        for j in 0..t_kv {
            let ak = k0 + j;
            if ak > aq || aq - ak >= window {
                m[i * t_kv + j] = -1e9;
            }
        }
    }
    Tensor::from_data(TensorData::new(m, [1, t_q, t_kv]), device)
}

impl<B: Backend> Qwen3Decoder<B> {
    pub fn load(
        gguf: &GgufFile,
        cfg: Qwen3DecConfig,
        layer_prefix: &str,
        device: &B::Device,
    ) -> Result<Self, SessionError> {
        let dims = gguf.tensor("dec.token_embd.weight").map(|t| t.dims.clone()).unwrap_or_default();
        if dims != [cfg.hidden, cfg.vocab_size] {
            return Err(SessionError::Other(format!(
                "dec.token_embd.weight: expected [{}, {}], got {dims:?}",
                cfg.hidden, cfg.vocab_size
            )));
        }
        let lm = crate::fast_linear::LmEmbed::load(gguf, "dec.token_embd.weight", cfg.variant.head, cfg.hidden, cfg.vocab_size, device)?;
        let qk_norm = cfg.variant.qk_norm;
        let opt_norm = |name: String| -> Result<Option<Tensor<B, 1>>, SessionError> {
            if qk_norm { load_1d(gguf, &name, cfg.head_dim, device).map(Some) } else { Ok(None) }
        };

        let q_out = cfg.n_heads * cfg.head_dim;
        let kv_out = cfg.n_kv_heads * cfg.head_dim;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(Qwen3DecBlock {
                norm_attn_w: load_1d(gguf, &format!("{layer_prefix}.{i}.norm_attn.weight"), cfg.hidden, device)?,
                norm_ffn_w: load_1d(gguf, &format!("{layer_prefix}.{i}.norm_ffn.weight"), cfg.hidden, device)?,
                attn_q: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.attn.q.weight"), None, cfg.hidden, q_out, device)?,
                attn_k: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.attn.k.weight"), None, cfg.hidden, kv_out, device)?,
                attn_v: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.attn.v.weight"), None, cfg.hidden, kv_out, device)?,
                attn_o: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.attn.o.weight"), None, q_out, cfg.hidden, device)?,
                attn_q_norm: opt_norm(format!("{layer_prefix}.{i}.attn.q_norm.weight"))?,
                attn_k_norm: opt_norm(format!("{layer_prefix}.{i}.attn.k_norm.weight"))?,
                ffn_gate: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.ffn.gate.weight"), None, cfg.hidden, cfg.intermediate, device)?,
                ffn_up: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.ffn.up.weight"), None, cfg.hidden, cfg.intermediate, device)?,
                ffn_down: crate::fast_linear::FastLinear::load(gguf, &format!("{layer_prefix}.{i}.ffn.down.weight"), None, cfg.intermediate, cfg.hidden, device)?,
            });
        }
        let final_norm_w = load_1d(gguf, "dec.output_norm.weight", cfg.hidden, device)?;
        // TRANSCRIBE_QWEN3_TENSOR_DECODER=1 keeps the tensor path on CPU (A/B against the host path).
        let host = (crate::fast_linear::is_cpu_backend::<B>() && std::env::var_os("TRANSCRIBE_QWEN3_TENSOR_DECODER").is_none()).then(|| HostNorms {
            attn: blocks.iter().map(|b| crate::host_vec(&b.norm_attn_w)).collect(),
            ffn: blocks.iter().map(|b| crate::host_vec(&b.norm_ffn_w)).collect(),
            q: blocks.iter().map(|b| b.attn_q_norm.as_ref().map(crate::host_vec).unwrap_or_default()).collect(),
            k: blocks.iter().map(|b| b.attn_k_norm.as_ref().map(crate::host_vec).unwrap_or_default()).collect(),
            last: crate::host_vec(&final_norm_w),
            rope_inv_freq: (0..cfg.head_dim / 2)
                .map(|k| 1.0 / (cfg.rope_theta as f64).powf((2 * k) as f64 / cfg.head_dim as f64))
                .collect(),
        });
        let quantized = gguf
            .tensor(&format!("{layer_prefix}.0.attn.q.weight"))
            .is_some_and(|t| !matches!(t.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16));
        let kv_f16 = crate::load_kv_type().is_f16(quantized);
        Ok(Qwen3Decoder {
            cfg,
            lm,
            kv_f16,
            blocks,
            final_norm_w,
            host,
            layer_prefix: layer_prefix.to_string(),
        })
    }

    /// Sampled vocabulary prefix ([`DecVariant::sample_vocab`]).
    pub(crate) fn sample_vocab(&self) -> usize {
        self.cfg.variant.sample_vocab.unwrap_or(self.cfg.vocab_size).min(self.cfg.vocab_size)
    }

    /// Every linear of the blocks with its GGUF weight name (LoRA training).
    pub(crate) fn linears_mut(&mut self) -> Vec<(String, &mut crate::fast_linear::FastLinear<B>)> {
        let p = &self.layer_prefix;
        let mut out = Vec::with_capacity(self.blocks.len() * 7);
        for (i, b) in self.blocks.iter_mut().enumerate() {
            out.push((format!("{p}.{i}.attn.q.weight"), &mut b.attn_q));
            out.push((format!("{p}.{i}.attn.k.weight"), &mut b.attn_k));
            out.push((format!("{p}.{i}.attn.v.weight"), &mut b.attn_v));
            out.push((format!("{p}.{i}.attn.o.weight"), &mut b.attn_o));
            out.push((format!("{p}.{i}.ffn.gate.weight"), &mut b.ffn_gate));
            out.push((format!("{p}.{i}.ffn.up.weight"), &mut b.ffn_up));
            out.push((format!("{p}.{i}.ffn.down.weight"), &mut b.ffn_down));
        }
        out
    }

    /// Training loss: mean cross-entropy of `targets` (the answer, ending
    /// with its stop token) after `prompt: [P, hidden]` (prompt embeddings
    /// with the audio already in place), teacher-forced in one causal pass
    /// through the tensor path. `embed_mult` scales the target embeddings
    /// as decoding does (Granite).
    pub(crate) fn sequence_xent(&self, prompt: Tensor<B, 2>, targets: &[i32], embed_mult: f32, device: &B::Device) -> Tensor<B, 1> {
        let [p, h] = prompt.dims();
        let n = targets.len();
        assert!(n > 0 && p > 0, "sequence_xent: empty prompt or targets");
        let x = if n > 1 {
            let mut e = self.embed_ids(&targets[..n - 1], device);
            if embed_mult != 1.0 {
                e = e * embed_mult;
            }
            Tensor::cat(vec![prompt, e], 0)
        } else {
            prompt
        };
        let mut kv = KvCache::new(self.cfg.n_layers);
        let hidden = self.forward_hidden(x, 0, &mut kv, device, None);
        // Row `P - 1 + j` predicts `targets[j]`.
        let rows = rms_norm_2d(hidden.slice([p - 1..p - 1 + n, 0..h]), &self.final_norm_w, self.cfg.rms_norm_eps);
        let logits = self.lm.logits(rows) / self.cfg.variant.logits_div;
        crate::lora_train::target_xent(logits, 0, targets, device)
    }

    /// Training loss over a pre-assembled input sequence `x: [T, hidden]` with
    /// optional per-layer FFN scale vectors (`voxtral_realtime`). Row
    /// `first + j` predicts `targets[j]`.
    pub(crate) fn sequence_xent_from_inputs(
        &self,
        x: Tensor<B, 2>,
        first: usize,
        targets: &[i32],
        ffn_scale: Option<&[Vec<f32>]>,
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let [t, h] = x.dims();
        let n = targets.len();
        assert!(n > 0 && first + n <= t, "sequence_xent_from_inputs: invalid target range");
        let mut kv = KvCache::new(self.cfg.n_layers);
        let hidden = self.forward_hidden(x, 0, &mut kv, device, ffn_scale);
        let rows = rms_norm_2d(hidden.slice([first..first + n, 0..h]), &self.final_norm_w, self.cfg.rms_norm_eps);
        let logits = self.lm.logits(rows) / self.cfg.variant.logits_div;
        crate::lora_train::target_xent(logits, 0, targets, device)
    }

    pub fn embed_ids(&self, ids: &[i32], device: &B::Device) -> Tensor<B, 2> {
        self.lm.embed(ids, device)
    }

    /// CPU forward over host slices (see [`HostKvLayer`]); same maths as the tensor path.
    fn forward_host_logits(&self, host: &HostNorms, x: &[f32], pos_start: usize, kv: &mut KvCache<B>, ffn_scale: Option<&[Vec<f32>]>, all_rows: bool) -> Vec<f32> {
        let t = x.len() / self.cfg.hidden;
        self.forward_host_spans(host, x, &mut [Span { kv, pos_start, t }], ffn_scale, all_rows)
    }

    /// CPU forward of several sequences at once (see [`HostKvLayer`]): `x`
    /// holds each span's rows in order, every linear runs once over all rows,
    /// and each span attends to its own cache. Returns logits for every row
    /// (`all_rows`) or for the last row of each span.
    fn forward_host_spans(&self, host: &HostNorms, x: &[f32], spans: &mut [Span<'_, B>], ffn_scale: Option<&[Vec<f32>]>, all_rows: bool) -> Vec<f32> {
        use crate::voxtral::{rms_norm_rows, softmax_row};
        use rayon::prelude::*;
        let (dh, n_heads, n_kv, hd) = (self.cfg.hidden, self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim);
        let t_all = x.len() / dh;
        debug_assert_eq!(t_all, spans.iter().map(|s| s.t).sum::<usize>());
        let n_rep = n_heads / n_kv;
        let scale = self.cfg.variant.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
        let res = self.cfg.variant.residual_mult;
        let eps = self.cfg.rms_norm_eps;
        let window = self.cfg.variant.sliding_window.unwrap_or(usize::MAX);
        for sp in spans.iter_mut() {
            if sp.kv.host.is_empty() {
                sp.kv.host = (0..self.cfg.n_layers).map(|_| HostKvLayer::new(n_kv, hd, self.kv_f16)).collect();
            }
        }
        let half = hd / 2;
        let mut cos = Vec::with_capacity(t_all * half);
        let mut sin = Vec::with_capacity(t_all * half);
        for sp in spans.iter() {
            for p in 0..sp.t {
                let pos = (sp.pos_start + p) as f64;
                for inv in &host.rope_inv_freq {
                    let angle = pos * inv;
                    cos.push(angle.cos() as f32);
                    sin.push(angle.sin() as f32);
                }
            }
        }
        let rope = |v: &mut [f32], heads: usize| {
            for (p, row) in v.chunks_exact_mut(heads * hd).enumerate() {
                let (c, s) = (&cos[p * half..(p + 1) * half], &sin[p * half..(p + 1) * half]);
                for h in row.chunks_exact_mut(hd) {
                    let (x0, x1) = h.split_at_mut(half);
                    for i in 0..half {
                        let (a, b) = (x0[i], x1[i]);
                        x0[i] = a * c[i] - b * s[i];
                        x1[i] = a * s[i] + b * c[i];
                    }
                }
            }
        };

        let mut x = x.to_vec();
        for (il, blk) in self.blocks.iter().enumerate() {
            let y = rms_norm_rows(&x, dh, &host.attn[il], eps);
            let mut q = blk.attn_q.forward_host(&y, t_all);
            let mut k = blk.attn_k.forward_host(&y, t_all);
            if !host.q[il].is_empty() {
                q = rms_norm_rows(&q, hd, &host.q[il], eps);
                k = rms_norm_rows(&k, hd, &host.k[il], eps);
            }
            let v = blk.attn_v.forward_host(&y, t_all);
            rope(&mut q, n_heads);
            rope(&mut k, n_kv);
            let mut attn = vec![0.0f32; t_all * n_heads * hd];
            let mut r0 = 0;
            for sp in spans.iter_mut() {
                let (t, pos_start) = (sp.t, sp.pos_start);
                let seq = pos_start + t;
                let cache = &mut sp.kv.host[il];
                for g in 0..n_kv {
                    for p in r0..r0 + t {
                        let o = (p * n_kv + g) * hd;
                        cache.push(g, &k[o..o + hd], &v[o..o + hd]);
                    }
                }
                // Stored keys cover absolute positions `base..seq`.
                let base = cache.start;
                let n = seq - base;
                let (q, attn) = (&q[r0 * n_heads * hd..(r0 + t) * n_heads * hd], &mut attn[r0 * n_heads * hd..(r0 + t) * n_heads * hd]);
                if t <= SMALL_T {
                    // Decode steps and speculative verification: per query row, each
                    // KV group's visible keys against its n_rep heads (no GEMM forks).
                    let mut scratch = vec![0.0f32; 2 * n_rep * n + hd];
                    for p in 0..t {
                        let a = pos_start + p + 1; // keys at absolute < a are causal
                        let (lo, hi) = (a.saturating_sub(window).max(base) - base, a - base);
                        for g in 0..n_kv {
                            let span = (p * n_heads + g * n_rep) * hd..(p * n_heads + (g + 1) * n_rep) * hd;
                            if cache.is_f16() {
                                crate::fast_ops::attend_shared_kv_f16(
                                    &q[span.clone()],
                                    &cache.k16[g][lo * hd..hi * hd],
                                    &cache.v16[g][lo * hd..hi * hd],
                                    hd,
                                    scale,
                                    &mut scratch,
                                    &mut attn[span],
                                );
                            } else {
                                crate::fast_ops::attend_shared_kv(
                                    &q[span.clone()],
                                    &cache.k[g][lo * hd..hi * hd],
                                    &cache.v[g][lo * hd..hi * hd],
                                    hd,
                                    scale,
                                    &mut scratch,
                                    &mut attn[span],
                                );
                            }
                        }
                    }
                } else {
                    let kv32: Vec<_> = (0..n_kv).map(|g| cache.head_f32(g)).collect();
                    let heads: Vec<Vec<f32>> = (0..n_heads)
                        .into_par_iter()
                        .map(|h| {
                            let (kg, vg) = (&kv32[h / n_rep].0[..], &kv32[h / n_rep].1[..]);
                            let mut qh = Vec::with_capacity(t * hd);
                            for p in 0..t {
                                let o = (p * n_heads + h) * hd;
                                qh.extend_from_slice(&q[o..o + hd]);
                            }
                            let mut scores = crate::fast_linear::matmul_f32_f32_cpu(&qh, t, hd, kg, n, None);
                            for (p, row) in scores.chunks_exact_mut(n).enumerate() {
                                let a = pos_start + p + 1; // keys at absolute < a are causal
                                let (lo, hi) = (a.saturating_sub(window).max(base) - base, a - base);
                                for sc in &mut row[lo..hi] {
                                    *sc *= scale;
                                }
                                softmax_row(&mut row[lo..hi]);
                                row[..lo].fill(0.0);
                                row[hi..].fill(0.0);
                            }
                            let mut vt = vec![0.0f32; hd * n];
                            for (j, vr) in vg.chunks_exact(hd).enumerate() {
                                for (d, &vv) in vr.iter().enumerate() {
                                    vt[d * n + j] = vv;
                                }
                            }
                            crate::fast_linear::matmul_f32_f32_cpu(&scores, t, n, &vt, hd, None)
                        })
                        .collect();
                    for (h, oh) in heads.iter().enumerate() {
                        for p in 0..t {
                            let o = (p * n_heads + h) * hd;
                            attn[o..o + hd].copy_from_slice(&oh[p * hd..(p + 1) * hd]);
                        }
                    }
                }
                // Keep at most 2W keys (amortized trim): the next call needs the last W-1.
                if window != usize::MAX && n > 2 * window {
                    let drop = n - window;
                    cache.keep(drop * hd, usize::MAX);
                    cache.start += drop;
                }
                r0 += t;
            }
            let o = blk.attn_o.forward_host(&attn, t_all);
            for (xv, ov) in x.iter_mut().zip(&o) {
                *xv += ov * res;
            }

            let mut y = rms_norm_rows(&x, dh, &host.ffn[il], eps);
            if let Some(sc) = ffn_scale {
                for row in y.chunks_exact_mut(dh) {
                    row.iter_mut().zip(&sc[il]).for_each(|(v, s)| *v *= s);
                }
            }
            let mut gate = blk.ffn_gate.forward_host(&y, t_all);
            let up = blk.ffn_up.forward_host(&y, t_all);
            let act = |(g, &u): (&mut f32, &f32)| *g = *g / (1.0 + (-*g).exp()) * u;
            if gate.len() >= (1 << 16) {
                gate.par_iter_mut().zip(up.par_iter()).for_each(act);
            } else {
                gate.iter_mut().zip(up.iter()).for_each(act);
            }
            let ffn = blk.ffn_down.forward_host(&gate, t_all);
            for (xv, fv) in x.iter_mut().zip(&ffn) {
                *xv += fv * res;
            }
        }
        let rows: Vec<f32> = if all_rows {
            x
        } else {
            let mut last = Vec::with_capacity(spans.len() * dh);
            let mut r = 0;
            for sp in spans.iter() {
                r += sp.t;
                last.extend_from_slice(&x[(r - 1) * dh..r * dh]);
            }
            last
        };
        let normed = rms_norm_rows(&rows, dh, &host.last, eps);
        let mut logits = self.lm.head.forward_host(&normed, rows.len() / dh);
        let div = self.cfg.variant.logits_div;
        if div != 1.0 {
            logits.iter_mut().for_each(|v| *v /= div);
        }
        logits
    }

    /// Lockstep greedy decode of prefilled sequences: each step feeds every
    /// live sequence's last token as one row of the shared products, so on
    /// the CPU a step for N sequences costs about what one costs (decoder
    /// steps are bound by reading the weights). A sequence stops at
    /// `stop(token)` or after `max_new` tokens; `embed_mult` scales the token
    /// embeddings (Granite). Off the CPU it steps the sequences one by one.
    /// Returns whether `abort` fired (the sequences keep what they decoded).
    pub fn decode_batch(
        &self,
        seqs: &mut [BatchSeq<B>],
        embed_mult: f32,
        temperature: f32,
        spec_drafts: Option<usize>,
        stop: &dyn Fn(i32) -> bool,
        abort: Option<&transcribe_core::session::AbortHook>,
        device: &B::Device,
    ) -> Result<bool, SessionError> {
        let vocab = self.cfg.vocab_size;
        let sv = self.sample_vocab();
        let k_spec = if temperature <= 0.0 && seqs.len() == 1 {
            spec_drafts.unwrap_or(0).min(16)
        } else {
            0
        };
        if k_spec > 0 {
            let s = &mut seqs[0];
            let (mut passes, mut drafted, mut accepted, t0) = (0usize, 0usize, 0usize, std::time::Instant::now());
            let timings = std::env::var_os("TRANSCRIBE_TIMINGS").is_some();
            while !stop(s.next) && s.generated.len() < s.max_new {
                if abort.is_some_and(|a| a.fired()) {
                    return Ok(true);
                }
                s.generated.push(s.next);
                let remaining = s.max_new - s.generated.len();
                let draft = crate::draft_ngram(&s.generated, k_spec.min(remaining));
                let mut ids = Vec::with_capacity(1 + draft.len());
                ids.push(s.next);
                ids.extend_from_slice(&draft);
                let mut x = self.embed_ids(&ids, device);
                if embed_mult != 1.0 {
                    x = x * embed_mult;
                }
                passes += 1;
                drafted += draft.len();
                if draft.is_empty() {
                    let logits = self.forward_last_logits(x, s.pos, &mut s.kv, device)?;
                    s.next = argmax_f32(&logits[..sv]);
                    s.pos += 1;
                } else {
                    let logits = self.forward_all_logits_scaled(x, s.pos, &mut s.kv, device, None)?;
                    let predicted: Vec<i32> = logits.chunks_exact(vocab).map(|r| argmax_f32(&r[..sv])).collect();
                    let mut n_accept = 0;
                    while n_accept < draft.len()
                        && predicted[n_accept] == draft[n_accept]
                        && !stop(draft[n_accept])
                        && s.generated.len() + n_accept < s.max_new
                    {
                        n_accept += 1;
                    }
                    accepted += n_accept;
                    s.generated.extend_from_slice(&draft[..n_accept]);
                    s.next = predicted[n_accept];
                    s.pos += 1 + n_accept;
                    if n_accept < draft.len() {
                        s.kv.truncate(s.pos);
                    }
                }
            }
            if timings {
                let dt = t0.elapsed().as_secs_f64();
                eprintln!("qwen3 spec k={k_spec}: {passes} passes, {accepted}/{drafted} drafts accepted, {:.1} ms/pass", dt * 1e3 / passes.max(1) as f64);
            }
            return Ok(false);
        }
        let mut rng = crate::SampleRng::new(0x5157_454e_3302);
        loop {
            let live: Vec<usize> = (0..seqs.len()).filter(|&i| !stop(seqs[i].next) && seqs[i].generated.len() < seqs[i].max_new).collect();
            if live.is_empty() {
                return Ok(false);
            }
            if abort.is_some_and(|a| a.fired()) {
                return Ok(true);
            }
            for &i in &live {
                let tok = seqs[i].next;
                seqs[i].generated.push(tok);
            }
            let ids: Vec<i32> = live.iter().map(|&i| seqs[i].next).collect();
            let mut x = self.embed_ids(&ids, device);
            if embed_mult != 1.0 {
                x = x * embed_mult;
            }
            match &self.host {
                Some(host) => {
                    let xs = crate::host_vec(&x);
                    let mut spans: Vec<Span<'_, B>> = Vec::with_capacity(live.len());
                    let mut li = live.iter().peekable();
                    for (i, s) in seqs.iter_mut().enumerate() {
                        if li.peek() == Some(&&i) {
                            li.next();
                            spans.push(Span { kv: &mut s.kv, pos_start: s.pos, t: 1 });
                        }
                    }
                    let logits = self.forward_host_spans(host, &xs, &mut spans, None, false);
                    drop(spans);
                    for (j, &i) in live.iter().enumerate() {
                        seqs[i].next = crate::sample_f32(&logits[j * vocab..j * vocab + sv], temperature, &mut rng);
                        seqs[i].pos += 1;
                    }
                }
                None => {
                    for (j, &i) in live.iter().enumerate() {
                        let row = x.clone().slice([j..j + 1, 0..self.cfg.hidden]);
                        let s = &mut seqs[i];
                        s.next = crate::sample_f32(&self.forward_last_logits(row, s.pos, &mut s.kv, device)?[..sv], temperature, &mut rng);
                        s.pos += 1;
                    }
                }
            }
        }
    }

    /// Forward a sequence `[T, hidden]` starting at `pos_start`, updating `kv`.
    /// Returns logits `[vocab_size]` for the LAST token in the sequence.
    pub fn forward_last_logits(
        &self,
        x: Tensor<B, 2>,
        pos_start: usize,
        kv: &mut KvCache<B>,
        device: &B::Device,
    ) -> Result<Vec<f32>, SessionError> {
        self.forward_last_logits_scaled(x, pos_start, kv, device, None)
    }

    /// [`Self::forward_last_logits`] with a per-layer vector multiplied into the
    /// FFN-norm output (Voxtral Realtime's time-conditioned ada scales).
    pub fn forward_last_logits_scaled(
        &self,
        x: Tensor<B, 2>,
        pos_start: usize,
        kv: &mut KvCache<B>,
        device: &B::Device,
        ffn_scale: Option<&[Vec<f32>]>,
    ) -> Result<Vec<f32>, SessionError> {
        self.forward_logits(x, pos_start, kv, device, ffn_scale, false)
    }

    /// Logits of every input row, `[T * vocab_size]` (speculative verification).
    pub fn forward_all_logits_scaled(
        &self,
        x: Tensor<B, 2>,
        pos_start: usize,
        kv: &mut KvCache<B>,
        device: &B::Device,
        ffn_scale: Option<&[Vec<f32>]>,
    ) -> Result<Vec<f32>, SessionError> {
        self.forward_logits(x, pos_start, kv, device, ffn_scale, true)
    }

    fn forward_logits(
        &self,
        x: Tensor<B, 2>,
        pos_start: usize,
        kv: &mut KvCache<B>,
        device: &B::Device,
        ffn_scale: Option<&[Vec<f32>]>,
        all_rows: bool,
    ) -> Result<Vec<f32>, SessionError> {
        if let Some(host) = &self.host {
            let xs = crate::host_vec(&x);
            return Ok(self.forward_host_logits(host, &xs, pos_start, kv, ffn_scale, all_rows));
        }
        let t = x.dims()[0];
        let x = self.forward_hidden(x, pos_start, kv, device, ffn_scale);
        let eps = self.cfg.rms_norm_eps;
        let last = if all_rows { x } else { x.slice([(t - 1)..t, 0..self.cfg.hidden]) };
        let last = rms_norm_2d(last, &self.final_norm_w, eps);
        let logits = self.lm.logits(last) / self.cfg.variant.logits_div;
        logits
            .into_data()
            .to_vec()
            .map_err(|e| SessionError::Other(format!("logits to_vec: {e:?}")))
    }

    /// The blocks over `x: [T, hidden]` on the tensor path (differentiable),
    /// before the final norm.
    fn forward_hidden(
        &self,
        mut x: Tensor<B, 2>,
        pos_start: usize,
        kv: &mut KvCache<B>,
        device: &B::Device,
        ffn_scale: Option<&[Vec<f32>]>,
    ) -> Tensor<B, 2> {
        let [t, _] = x.dims();
        let n_heads = self.cfg.n_heads;
        let n_kv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let n_rep = n_heads / n_kv;
        let scale = self.cfg.variant.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
        let res = self.cfg.variant.residual_mult;
        let eps = self.cfg.rms_norm_eps;
        let window = self.cfg.variant.sliding_window.unwrap_or(usize::MAX);
        let (rope_cos, rope_sin) = build_rope_tables::<B>(t, hd, pos_start, self.cfg.rope_theta, device);

        for (il, blk) in self.blocks.iter().enumerate() {
            let h = rms_norm_2d(x.clone(), &blk.norm_attn_w, eps);
            let q = blk.attn_q.forward(h.clone())
                .reshape([t, n_heads, hd])
                .swap_dims(0, 1); // [H, T, D]
            let k = blk.attn_k.forward(h.clone())
                .reshape([t, n_kv, hd])
                .swap_dims(0, 1); // [Hkv, T, D]
            let v = blk.attn_v.forward(h)
                .reshape([t, n_kv, hd])
                .swap_dims(0, 1); // [Hkv, T, D]

            let (q, k) = match (&blk.attn_q_norm, &blk.attn_k_norm) {
                (Some(qn), Some(kn)) => (rms_norm_3d(q, qn, eps), rms_norm_3d(k, kn, eps)),
                _ => (q, k),
            };
            let q = apply_rope_neox(q, &rope_cos, &rope_sin);
            let k = apply_rope_neox(k, &rope_cos, &rope_sin);

            let (k_all, v_all) = match kv.layers[il].take() {
                Some((kp, vp)) => (Tensor::cat(vec![kp, k], 1), Tensor::cat(vec![vp, v], 1)),
                None => (k, v),
            };
            let k0 = kv.starts[il];
            let t_kv = k_all.dims()[1];
            let mask = (t > 1 || pos_start + t - k0 > window).then(|| causal_mask::<B>(t, t_kv, pos_start, k0, window, device));
            let drop = t_kv.saturating_sub(window);
            kv.layers[il] = Some(if drop > 0 {
                kv.starts[il] += drop;
                (k_all.clone().slice([0..n_kv, drop..t_kv, 0..hd]), v_all.clone().slice([0..n_kv, drop..t_kv, 0..hd]))
            } else {
                (k_all.clone(), v_all.clone())
            });

            let k_rep = repeat_kv(k_all, n_rep);
            let v_rep = repeat_kv(v_all, n_rep);

            let mut scores = q.mm_scaled(k_rep.swap_dims(1, 2), scale);
            if let Some(ref m) = mask {
                scores = scores + m.clone();
            }
            let attn = softmax(scores, 2);
            let o = blk.attn_o.forward(
                attn.mm(v_rep)
                    .swap_dims(0, 1)
                    .reshape([t, n_heads * hd]),
            );
            x = x + o * res;

            let mut h2 = rms_norm_2d(x.clone(), &blk.norm_ffn_w, eps);
            if let Some(sc) = ffn_scale {
                h2 = h2 * Tensor::<B, 2>::from_data(TensorData::new(sc[il].clone(), [1, self.cfg.hidden]), device);
            }
            let gate = silu(blk.ffn_gate.forward(h2.clone()));
            let up = blk.ffn_up.forward(h2);
            let ffn = blk.ffn_down.forward(gate * up);
            x = x + ffn * res;
        }
        x
    }
}

pub(crate) fn argmax_f32(v: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as i32
}

// ---------------------------------------------------------------------------
// Qwen3-ASR audio encoder & model
// ---------------------------------------------------------------------------

struct QwenAsrHParams {
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    enc_ffn_dim: usize,
    enc_num_mel_bins: usize,
    enc_downsample_hidden: usize,
    enc_output_dim: usize,
    enc_n_window: usize,
    /// Post-CNN tokens per attention window; 0 attends over the whole clip.
    enc_attn_window: usize,
    _audio_token_id: i32,
    audio_start_token_id: i32,
    audio_end_token_id: i32,
    eos_token_id: i32,
    /// Decoder context window in tokens (`max_position_embeddings`).
    dec_context: usize,
    fe_sample_rate: usize,
    fe_num_mels: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,
    fe_pad_mode: String,
    fe_window: String,
    fe_normalize: String,
}

struct ChatTokens {
    im_start: i32,
    im_end: i32,
    newline: i32,
    role_system: i32,
    role_user: i32,
    role_assistant: i32,
}

struct EncSubsample<B: Backend> {
    conv0_w: Tensor<B, 4>,
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 4>,
    conv1_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 4>,
    conv2_b: Tensor<B, 1>,
    conv_out: crate::fast_linear::FastLinear<B>,
}

struct EncBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q: crate::fast_linear::FastLinear<B>,
    attn_k: crate::fast_linear::FastLinear<B>,
    attn_v: crate::fast_linear::FastLinear<B>,
    attn_out: crate::fast_linear::FastLinear<B>,
    norm_ffn_w: Tensor<B, 1>,
    norm_ffn_b: Tensor<B, 1>,
    fc1: crate::fast_linear::FastLinear<B>,
    fc2: crate::fast_linear::FastLinear<B>,
}

struct EncHead<B: Backend> {
    ln_post_w: Tensor<B, 1>,
    ln_post_b: Tensor<B, 1>,
    proj1: crate::fast_linear::FastLinear<B>,
    proj2: crate::fast_linear::FastLinear<B>,
}

const QWEN3_ASR_LANGUAGES: &[(&str, &str)] = &[
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
];

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    gguf.get_f32(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn load_conv2d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
    device: &B::Device,
) -> Result<Tensor<B, 4>, SessionError> {
    let data = gguf.load_f32(name)?;
    let expected = out_c * in_c * kh * kw;
    if data.len() != expected {
        return Err(SessionError::Other(format!(
            "{name}: expected {expected} elements, got {}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [out_c, in_c, kh, kw]), device))
}

/// Post-CNN tokens per attention window: `n_window_infer` mel frames, cut at whole
/// `2 * n_window` chunks (13 tokens each at the stock 50 / 800). 0 if there is no window.
fn attn_window_tokens(n_window: usize, n_window_infer: usize) -> usize {
    if n_window == 0 || n_window_infer < 2 * n_window {
        return 0;
    }
    aftercnn_len(2 * n_window) * (n_window_infer / (2 * n_window))
}

fn aftercnn_len(mel_len: usize) -> usize {
    let step = |l: usize| (l + 1) / 2;
    step(step(step(mel_len)))
}

/// 0-based sinusoidal PE `[length, d_model]` (matches `qwen3_asr::build_sinusoid_pe`).
fn build_sinusoid_pe(d_model: usize, length: usize) -> Vec<f32> {
    let mut pe = vec![0.0f32; length * d_model];
    if d_model == 0 || length == 0 || d_model % 2 != 0 {
        return pe;
    }
    let half = d_model / 2;
    let log_ts = 10000.0f64.ln() / (half - 1) as f64;
    for p in 0..length {
        for k in 0..half {
            let inv_ts = (-log_ts * k as f64).exp();
            let scaled = (p as f64) * inv_ts;
            pe[p * d_model + k] = scaled.sin() as f32;
            pe[p * d_model + k + half] = scaled.cos() as f32;
        }
    }
    pe
}

fn resolve_chat_tokens(tok: &Tokenizer) -> Result<ChatTokens, SessionError> {
    let find = |piece: &str| -> Result<i32, SessionError> {
        tok.find(piece).ok_or_else(|| {
            SessionError::Other(format!("qwen3_asr: missing chat token '{piece}'"))
        })
    };
    Ok(ChatTokens {
        im_start: find("<|im_start|>")?,
        im_end: find("<|im_end|>")?,
        newline: find("\u{010A}")?, // "Ċ" = byte-level \n
        role_system: find("system")?,
        role_user: find("user")?,
        role_assistant: find("assistant")?,
    })
}

pub struct Qwen3Asr<B: Backend> {
    device: B::Device,
    hp: QwenAsrHParams,
    tok: Tokenizer,
    chat: ChatTokens,
    frontend: MelFrontend,
    enc_subsample: EncSubsample<B>,
    enc_blocks: Vec<EncBlock<B>>,
    enc_head: EncHead<B>,
    /// The LLM decoder always runs on the host (see [`crate::to_backend`]).
    decoder: Qwen3Decoder<Cpu>,
    dec_device: <Cpu as Backend>::Device,
}

impl<B: Backend> Qwen3Asr<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let tok = Tokenizer::from_gguf(gguf)?;
        let chat = resolve_chat_tokens(&tok)?;
        let eos_token_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .map(|v| v as i32)
            .unwrap_or(chat.im_end);

        let enc_n_layers = req_u32(gguf, "stt.qwen3_asr.encoder.n_layers")?;
        let enc_d_model = req_u32(gguf, "stt.qwen3_asr.encoder.d_model")?;
        let enc_n_heads = req_u32(gguf, "stt.qwen3_asr.encoder.n_heads")?;
        let enc_ffn_dim = req_u32(gguf, "stt.qwen3_asr.encoder.ffn_dim")?;
        let enc_num_mel_bins = req_u32(gguf, "stt.qwen3_asr.encoder.num_mel_bins")?;
        let enc_downsample_hidden = req_u32(gguf, "stt.qwen3_asr.encoder.downsample_hidden")?;
        let enc_output_dim = req_u32(gguf, "stt.qwen3_asr.encoder.output_dim")?;
        let enc_n_window = req_u32(gguf, "stt.qwen3_asr.encoder.n_window")?;
        // Windowed attention (the Hugging Face / vLLM encoder: `n_window_infer` mel frames per
        // block) is opt-in: transcribe.cpp attends over the whole clip. Only clips longer than
        // `n_window_infer` frames (8 s) can tell the two apart. Files from
        // `scripts/convert-qwen3_asr.py` say which one the checkpoint's own runtime uses.
        let windowed = match std::env::var("TRANSCRIBE_QWEN3_WINDOWED").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => gguf.get_bool("stt.qwen3_asr.encoder.windowed_attention").unwrap_or(false),
        };
        let n_window_infer = gguf.get_u32("stt.qwen3_asr.encoder.n_window_infer").unwrap_or(0) as usize;
        let enc_attn_window = if windowed { attn_window_tokens(enc_n_window, n_window_infer) } else { 0 };

        let dec_cfg = Qwen3DecConfig {
            n_layers: req_u32(gguf, "stt.qwen3_asr.decoder.n_layers")?,
            hidden: req_u32(gguf, "stt.qwen3_asr.decoder.hidden_size")?,
            intermediate: req_u32(gguf, "stt.qwen3_asr.decoder.intermediate_size")?,
            n_heads: req_u32(gguf, "stt.qwen3_asr.decoder.n_heads")?,
            n_kv_heads: req_u32(gguf, "stt.qwen3_asr.decoder.n_kv_heads")?,
            head_dim: req_u32(gguf, "stt.qwen3_asr.decoder.head_dim")?,
            vocab_size: req_u32(gguf, "stt.qwen3_asr.decoder.vocab_size")?,
            rms_norm_eps: req_f32(gguf, "stt.qwen3_asr.decoder.rms_norm_eps")?,
            rope_theta: req_f32(gguf, "stt.qwen3_asr.decoder.rope_theta")?,
            variant: DecVariant::default(),
        };

        let hp = QwenAsrHParams {
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_ffn_dim,
            enc_num_mel_bins,
            enc_downsample_hidden,
            enc_output_dim,
            enc_n_window,
            enc_attn_window,
            _audio_token_id: req_u32(gguf, "stt.qwen3_asr.audio_token_id")? as i32,
            audio_start_token_id: req_u32(gguf, "stt.qwen3_asr.audio_start_token_id")? as i32,
            audio_end_token_id: req_u32(gguf, "stt.qwen3_asr.audio_end_token_id")? as i32,
            eos_token_id,
            dec_context: gguf.get_u32("stt.qwen3_asr.decoder.max_position_embeddings").unwrap_or(65536) as usize,
            fe_sample_rate: req_u32(gguf, "stt.frontend.sample_rate")?,
            fe_num_mels: req_u32(gguf, "stt.frontend.num_mels")?,
            fe_n_fft: req_u32(gguf, "stt.frontend.n_fft")?,
            fe_win_length: req_u32(gguf, "stt.frontend.win_length")?,
            fe_hop_length: req_u32(gguf, "stt.frontend.hop_length")?,
            fe_pre_emphasis: req_f32(gguf, "stt.frontend.pre_emphasis")?,
            fe_f_min: req_f32(gguf, "stt.frontend.f_min")?,
            fe_f_max: req_f32(gguf, "stt.frontend.f_max")?,
            fe_pad_mode: gguf.get_str("stt.frontend.pad_mode").unwrap_or("reflect").to_string(),
            fe_window: gguf.require_str("stt.frontend.window")?.to_string(),
            fe_normalize: gguf.require_str("stt.frontend.normalize")?.to_string(),
        };

        let mut mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
            pad_mode: if hp.fe_pad_mode == "constant" {
                PadMode::Constant
            } else {
                PadMode::Reflect
            },
            window_type: if hp.fe_window == "hann_periodic" {
                WindowType::HannPeriodic
            } else {
                WindowType::HannSymmetric
            },
            normalize: if hp.fe_normalize == "per_utterance" {
                NormalizeMode::PerUtterance
            } else {
                NormalizeMode::None
            },
            ..MelConfig::default()
        };
        if gguf.tensor("frontend.mel_filterbank").is_some() {
            mel_cfg.filterbank = gguf.load_f32("frontend.mel_filterbank")?;
        }
        let frontend = MelFrontend::new(mel_cfg);

        let ds_h = hp.enc_downsample_hidden;
        let mel_ds3 = aftercnn_len(hp.enc_num_mel_bins);
        let conv_out_in = ds_h * mel_ds3;
        let enc_subsample = EncSubsample {
            conv0_w: load_conv2d(gguf, "enc.conv.0.weight", ds_h, 1, 3, 3, device)?,
            conv0_b: load_1d(gguf, "enc.conv.0.bias", ds_h, device)?,
            conv1_w: load_conv2d(gguf, "enc.conv.1.weight", ds_h, ds_h, 3, 3, device)?,
            conv1_b: load_1d(gguf, "enc.conv.1.bias", ds_h, device)?,
            conv2_w: load_conv2d(gguf, "enc.conv.2.weight", ds_h, ds_h, 3, 3, device)?,
            conv2_b: load_1d(gguf, "enc.conv.2.bias", ds_h, device)?,
            conv_out: crate::fast_linear::FastLinear::load(gguf, "enc.conv_out.weight", None, conv_out_in, hp.enc_d_model, device)?,
        };

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let dm = hp.enc_d_model;
            let ff = hp.enc_ffn_dim;
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), dm, device)?,
                norm_attn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.bias"), dm, device)?,
                attn_q: crate::fast_linear::FastLinear::load(gguf, &format!("enc.blocks.{i}.attn.q.weight"), Some(&format!("enc.blocks.{i}.attn.q.bias")), dm, dm, device)?,
                attn_k: crate::fast_linear::FastLinear::load(gguf, &format!("enc.blocks.{i}.attn.k.weight"), Some(&format!("enc.blocks.{i}.attn.k.bias")), dm, dm, device)?,
                attn_v: crate::fast_linear::FastLinear::load(gguf, &format!("enc.blocks.{i}.attn.v.weight"), Some(&format!("enc.blocks.{i}.attn.v.bias")), dm, dm, device)?,
                attn_out: crate::fast_linear::FastLinear::load(gguf, &format!("enc.blocks.{i}.attn.out.weight"), Some(&format!("enc.blocks.{i}.attn.out.bias")), dm, dm, device)?,
                norm_ffn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.weight"), dm, device)?,
                norm_ffn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ffn.bias"), dm, device)?,
                fc1: crate::fast_linear::FastLinear::load(gguf, &format!("enc.blocks.{i}.ffn.fc1.weight"), Some(&format!("enc.blocks.{i}.ffn.fc1.bias")), dm, ff, device)?,
                fc2: crate::fast_linear::FastLinear::load(gguf, &format!("enc.blocks.{i}.ffn.fc2.weight"), Some(&format!("enc.blocks.{i}.ffn.fc2.bias")), ff, dm, device)?,
            });
        }

        let enc_head = EncHead {
            ln_post_w: load_1d(gguf, "enc.ln_post.weight", hp.enc_d_model, device)?,
            ln_post_b: load_1d(gguf, "enc.ln_post.bias", hp.enc_d_model, device)?,
            proj1: crate::fast_linear::FastLinear::load(gguf, "enc.proj1.weight", Some("enc.proj1.bias"), hp.enc_d_model, hp.enc_d_model, device)?,
            proj2: crate::fast_linear::FastLinear::load(gguf, "enc.proj2.weight", Some("enc.proj2.bias"), hp.enc_d_model, hp.enc_output_dim, device)?,
        };

        let dec_device = <Cpu as Backend>::Device::default();
        let decoder = Qwen3Decoder::load(gguf, dec_cfg, "dec.blocks", &dec_device)?;

        Ok(Qwen3Asr {
            device: device.clone(),
            hp,
            tok,
            chat,
            frontend,
            enc_subsample,
            enc_blocks,
            enc_head,
            decoder,
            dec_device,
        })
    }

    fn encode_audio(&self, mel: &[f32], n_mels: usize, n_frames: usize) -> Tensor<B, 2> {
        transcribe_core::timing::encode(|| {
            let mel_per_chunk = self.hp.enc_n_window * 2;
            let n_chunks = n_frames.div_ceil(mel_per_chunk);
            let last_real = {
                let rem = n_frames % mel_per_chunk;
                if rem == 0 { mel_per_chunk } else { rem }
            };
            let t_per_chunk = aftercnn_len(mel_per_chunk);
            let t_last = aftercnn_len(last_real);
            let t_enc = (n_chunks - 1) * t_per_chunk + t_last;

            let per_chunk_elems = n_mels * mel_per_chunk;
            let mut packed = vec![0.0f32; n_chunks * per_chunk_elems];
            for c in 0..n_chunks {
                let tail = if c + 1 == n_chunks { last_real } else { mel_per_chunk };
                for m in 0..n_mels {
                    let src_off = m * n_frames + c * mel_per_chunk;
                    let dst_off = c * per_chunk_elems + m * mel_per_chunk;
                    packed[dst_off..dst_off + tail].copy_from_slice(&mel[src_off..src_off + tail]);
                }
            }

            // The conv stem is independent per chunk and its activations are large (conv0 alone is
            // 480 x 64 x 50 f32 per chunk): run it a group of chunks at a time so memory stays flat
            // on long clips (233 s used to be killed by the OOM killer), as the reference does.
            const CONV_GROUP: usize = 16;
            let conv_opts = ConvOptions::new([2, 2], [1, 1], [1, 1], 1);
            let mut groups = Vec::with_capacity(n_chunks.div_ceil(CONV_GROUP));
            let mut w_ds = 0;
            for g0 in (0..n_chunks).step_by(CONV_GROUP) {
                let g = CONV_GROUP.min(n_chunks - g0);
                let x = Tensor::<B, 4>::from_data(
                    TensorData::new(
                        packed[g0 * per_chunk_elems..(g0 + g) * per_chunk_elems].to_vec(),
                        [g, 1, n_mels, mel_per_chunk],
                    ),
                    &self.device,
                );
                let x = gelu(conv2d(x, self.enc_subsample.conv0_w.clone(), Some(self.enc_subsample.conv0_b.clone()), conv_opts.clone()));
                let x = gelu(conv2d(x, self.enc_subsample.conv1_w.clone(), Some(self.enc_subsample.conv1_b.clone()), conv_opts.clone()));
                let x = gelu(conv2d(x, self.enc_subsample.conv2_w.clone(), Some(self.enc_subsample.conv2_b.clone()), conv_opts.clone()));
                let [_, ds_h, mel_ds3, w] = x.dims();
                w_ds = w;
                // [B, C, F, T] -> [B, T, C, F] -> [B*T, C*F]
                groups.push(
                    self.enc_subsample.conv_out.forward(
                        x.permute([0, 3, 1, 2])
                            .reshape([g * w, ds_h * mel_ds3]),
                    ),
                );
            }
            let x = if groups.len() == 1 { groups.pop().unwrap() } else { Tensor::cat(groups, 0) }
                .reshape([n_chunks, w_ds, self.hp.enc_d_model]);

            let pe = build_sinusoid_pe(self.hp.enc_d_model, w_ds);
            let pe_t = Tensor::<B, 3>::from_data(
                TensorData::new(pe, [1, w_ds, self.hp.enc_d_model]),
                &self.device,
            );
            let mut x = (x + pe_t)
                .reshape([n_chunks * w_ds, self.hp.enc_d_model])
                .slice([0..t_enc, 0..self.hp.enc_d_model]);

            let dm = self.hp.enc_d_model;
            let nh = self.hp.enc_n_heads;
            let hd = dm / nh;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let win = self.hp.enc_attn_window;

            for blk in &self.enc_blocks {
                let xn = layer_norm_eps(x.clone(), &blk.norm_attn_w, &blk.norm_attn_b, ENC_LAYER_NORM_EPS);
                let q = blk.attn_q.forward(xn.clone()).reshape([t_enc, nh, hd]).swap_dims(0, 1);
                let k = blk.attn_k.forward(xn.clone()).reshape([t_enc, nh, hd]).swap_dims(0, 1);
                let v = blk.attn_v.forward(xn).reshape([t_enc, nh, hd]).swap_dims(0, 1);
                let ctx = if win == 0 || t_enc <= win {
                    crate::fast_ops::attention_heads(q, k, v, scale)
                } else {
                    let mut parts = Vec::with_capacity(t_enc.div_ceil(win));
                    for a in (0..t_enc).step_by(win) {
                        let b = (a + win).min(t_enc);
                        parts.push(crate::fast_ops::attention_heads(
                            q.clone().slice([0..nh, a..b, 0..hd]),
                            k.clone().slice([0..nh, a..b, 0..hd]),
                            v.clone().slice([0..nh, a..b, 0..hd]),
                            scale,
                        ));
                    }
                    Tensor::cat(parts, 0)
                };
                let o = blk.attn_out.forward(ctx);
                x = x + o;

                let yn = layer_norm_eps(x.clone(), &blk.norm_ffn_w, &blk.norm_ffn_b, ENC_LAYER_NORM_EPS);
                let y = blk.fc2.forward(gelu(blk.fc1.forward(yn)));
                x = x + y;
            }

            x = layer_norm_eps(x, &self.enc_head.ln_post_w, &self.enc_head.ln_post_b, ENC_LAYER_NORM_EPS);
            x = gelu(self.enc_head.proj1.forward(x));
            self.enc_head.proj2.forward(x)
        })
    }
}

fn parse_qwen3_output(raw: &str, user_supplied_lang: bool) -> (String, Option<String>) {
    if let Some(sep) = raw.find("<asr_text>") {
        let mut detected = None;
        if !user_supplied_lang {
            if let Some(ns) = raw[..sep].find("language ") {
                let name = raw[ns + "language ".len()..sep].trim();
                for &(code, pub_name) in QWEN3_ASR_LANGUAGES {
                    if name == pub_name {
                        detected = Some(code.to_string());
                        break;
                    }
                }
            }
        }
        (raw[sep + "<asr_text>".len()..].to_string(), detected)
    } else if let Some((code, text)) = (!user_supplied_lang).then(|| bare_language_header(raw)).flatten() {
        (text.to_string(), Some(code.to_string()))
    } else {
        (raw.to_string(), None)
    }
}

/// Splits off the header Rumble-2-Flash writes without its `<asr_text>`:
/// `language Spanish. Hola`. The lowercase start and the punctuation right
/// after a known name tell it from dictated words.
fn bare_language_header(raw: &str) -> Option<(&'static str, &str)> {
    let rest = raw.trim_start().strip_prefix("language ")?;
    QWEN3_ASR_LANGUAGES.iter().find_map(|&(code, name)| {
        let text = rest.strip_prefix(name)?.strip_prefix(['.', ':', '\n'])?;
        Some((code, text.trim_start()))
    })
}

impl<B: Backend> Session for Qwen3Asr<B> {
    fn arch(&self) -> &'static str {
        "qwen3_asr"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Prompting | Feature::Vocabulary)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        self.run_batch(&[audio], params).pop().unwrap_or_else(|| Err(SessionError::Other("qwen3_asr: no result".into())))
    }

    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        // Encode and prefill each clip, then decode the prefilled ones together.
        let prepared = audios.iter().map(|a| self.prepare(a, params).map(|p| (p.seq, (p.user_lang, p.dur, p.t0)))).collect();
        let (eos, im_end) = (self.hp.eos_token_id, self.chat.im_end);
        let (done, aborted) = decode_prepared(&self.decoder, prepared, 1.0, params.temperature, params.spec_drafts, &|t| t == eos || t == im_end, params.abort.as_ref(), &self.dec_device);
        done.into_iter()
            .map(|r| {
                let (seq, (user_lang, dur, t0)) = r?;
                let raw = self.tok.decode(&seq.generated);
                let (text, detected) = parse_qwen3_output(&raw, user_lang);
                let mut tr = Transcript::new(text.clone());
                tr.raw_text = Some(raw);
                tr.language = detected;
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

impl crate::lora_train::PromptFamily for Qwen3Asr<Cpu> {
    fn decoder(&self) -> &Qwen3Decoder<Cpu> {
        &self.decoder
    }

    /// The language is forced in the prompt (`language X<asr_text>`), so the
    /// answer is the transcript alone.
    fn train_example(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<(Vec<PromptPiece>, Vec<i32>), SessionError> {
        let lang = language.filter(|l| !l.is_empty()).ok_or_else(|| {
            SessionError::Other("qwen3_asr: training samples need a language (manifest column or --language)".into())
        })?;
        let params = RunParams { language: Some(lang.to_string()), ..Default::default() };
        let (pieces, _, _) = self.prompt_pieces(audio, &params)?;
        let mut targets = self.tok.encode(text.trim())?;
        targets.push(self.chat.im_end);
        Ok((pieces, targets))
    }
}

/// A clip encoded and prefilled, ready for [`Qwen3Decoder::greedy_batch`].
struct Prepared {
    seq: BatchSeq<Cpu>,
    user_lang: bool,
    dur: f64,
    t0: Instant,
}

impl<B: Backend> Qwen3Asr<B> {
    /// Encoder, prompt and prefill of one clip.
    fn prepare(&mut self, audio: &[f32], params: &RunParams) -> Result<Prepared, SessionError> {
        let t0 = Instant::now();
        let (pieces, t_enc, t_prompt) = self.prompt_pieces(audio, params)?;
        let prompt_emb = embed_prompt(&self.decoder, &pieces, 1.0, &self.dec_device);
        let user_supplied_lang = params.language.as_deref().is_some_and(|l| !l.is_empty());
                let mut kv = KvCache::new(self.decoder.cfg.n_layers);
                let logits = self.decoder.forward_last_logits(prompt_emb, 0, &mut kv, &self.dec_device)?;
                let mut rng = crate::SampleRng::new(0x5157_454e_3301);
                let next_tok = crate::sample_f32(&logits, params.temperature, &mut rng);

                if t_prompt + GEN_RESERVE > self.hp.dec_context {
                    return Err(SessionError::Other(format!(
                        "qwen3_asr: input too long ({t_enc} audio tokens + prompt leave no room for the answer in the {}-token context); split the audio",
                        self.hp.dec_context
                    )));
                }
                let max_new = params.max_tokens.unwrap_or_else(|| {
                    decode_budget(t_enc, self.hp.fe_hop_length, self.hp.fe_sample_rate, t_prompt, self.hp.dec_context)
                });
                Ok(Prepared {
                    seq: BatchSeq { kv, pos: t_prompt, next: next_tok, generated: Vec::new(), max_new },
                    user_lang: user_supplied_lang,
                    dur: audio.len() as f64 / self.hp.fe_sample_rate as f64,
                    t0,
                })
    }

    /// Prompt of one clip (chat template, audio rows, forced-language
    /// prefix), with the audio and prompt lengths.
    pub(crate) fn prompt_pieces(&self, audio: &[f32], params: &RunParams) -> Result<(Vec<PromptPiece>, usize, usize), SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("qwen3_asr: empty audio".into()));
        }
        let mel = self.frontend.compute(audio, None);
        if mel.n_frames == 0 {
            return Err(SessionError::Other("qwen3_asr: empty mel".into()));
        }

        let enc_out = self.encode_audio(&mel.mel, mel.n_mels, mel.n_frames);
                let [t_enc, _] = enc_out.dims();

                let mut system_ids = Vec::new();
                let mut sys_text = params.phrases.join(" ");
                if let Some(ref p) = params.prompt {
                    if !p.is_empty() {
                        if !sys_text.is_empty() {
                            sys_text.push(' ');
                        }
                        sys_text.push_str(p);
                    }
                }
                if !sys_text.is_empty() && self.tok.has_encoder() {
                    system_ids = self.tok.encode(&sys_text)?;
                }

                let mut lang_prefix_ids = Vec::new();
                if let Some(lang) = params.language.as_deref().filter(|l| !l.is_empty()) {
                    let pub_name = QWEN3_ASR_LANGUAGES
                        .iter()
                        .find(|&&(c, _)| c == lang)
                        .map(|&(_, n)| n)
                        .ok_or_else(|| {
                            SessionError::Unsupported(format!("qwen3_asr: unsupported language '{lang}'"))
                        })?;
                    let asr_text_id = self.tok.find("<asr_text>").ok_or_else(|| {
                        SessionError::Other("qwen3_asr: missing <asr_text> token".into())
                    })?;
                    lang_prefix_ids = self.tok.encode(&format!("language {pub_name}"))?;
                    lang_prefix_ids.push(asr_text_id);
                }

                let ct = &self.chat;
                let mut prefix_ids = Vec::with_capacity(10 + system_ids.len());
                prefix_ids.push(ct.im_start);
                prefix_ids.push(ct.role_system);
                prefix_ids.push(ct.newline);
                prefix_ids.extend_from_slice(&system_ids);
                prefix_ids.push(ct.im_end);
                prefix_ids.push(ct.newline);
                prefix_ids.push(ct.im_start);
                prefix_ids.push(ct.role_user);
                prefix_ids.push(ct.newline);
                prefix_ids.push(self.hp.audio_start_token_id);

                let mut suffix_ids = Vec::with_capacity(6 + lang_prefix_ids.len());
                suffix_ids.push(self.hp.audio_end_token_id);
                suffix_ids.push(ct.im_end);
                suffix_ids.push(ct.newline);
                suffix_ids.push(ct.im_start);
                suffix_ids.push(ct.role_assistant);
                suffix_ids.push(ct.newline);
                suffix_ids.extend_from_slice(&lang_prefix_ids);

                let t_prompt = prefix_ids.len() + t_enc + suffix_ids.len();
                let rows = crate::host_vec(&enc_out);
                Ok((vec![PromptPiece::Ids(prefix_ids), PromptPiece::Rows(rows), PromptPiece::Ids(suffix_ids)], t_enc, t_prompt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aftercnn_len_matches_reference() {
        assert_eq!(aftercnn_len(100), 13);
        assert_eq!(aftercnn_len(128), 16);
        assert_eq!(aftercnn_len(1), 1);
    }

    #[test]
    fn decode_budget_grows_with_audio_and_respects_the_context() {
        // 11 s: 138 audio tokens (80 ms each) -> 132 predicted, the default wins.
        assert_eq!(decode_budget(138, 160, 16000, 160, 65536), 448);
        // 233 s: 2913 audio tokens -> ~2796 tokens, not 448.
        let b = decode_budget(2913, 160, 16000, 2960, 65536);
        assert!((2700..2900).contains(&b), "{b}");
        // never past the context window
        assert_eq!(decode_budget(2913, 160, 16000, 2960, 3000), 40);
    }

    #[test]
    fn attention_window_is_104_tokens_at_stock_settings() {
        // Hugging Face: `max_len_after_cnn (13) * n_window_infer // (n_window * 2) (8)`.
        assert_eq!(attn_window_tokens(50, 800), 104);
        assert_eq!(attn_window_tokens(50, 100), 13);
        assert_eq!(attn_window_tokens(50, 99), 0);
        assert_eq!(attn_window_tokens(0, 800), 0);
    }

    #[test]
    fn parse_qwen3_envelope_extracts_language() {
        let (text, lang) = parse_qwen3_output("language English<asr_text>Hello world", false);
        assert_eq!(text, "Hello world");
        assert_eq!(lang.as_deref(), Some("en"));
        let (text2, lang2) = parse_qwen3_output("Hello world", true);
        assert_eq!(text2, "Hello world");
        assert_eq!(lang2, None);
    }

    #[test]
    fn a_language_header_without_its_marker_is_not_text() {
        let (text, lang) = parse_qwen3_output("language Spanish. Hola, doctor.", false);
        assert_eq!((text.as_str(), lang.as_deref()), ("Hola, doctor.", Some("es")));
        // Dictated words stay, and so does everything when the language was given.
        for (raw, given) in [
            ("Language Spanish. Next.", false),
            ("language Spanish is spoken", false),
            ("language barrier.", false),
            ("language Spanish. Hola", true),
        ] {
            assert_eq!(parse_qwen3_output(raw, given), (raw.to_string(), None));
        }
    }
}
