//! TinyASR (Telegram): Zipformer2 encoder with an RNN-T or TDT decoder,
//! about 60 M parameters per language pack.
//!
//! Ported from <https://github.com/TelegramMessenger/TinyASR> (Apache-2.0),
//! with the beam search of audio.cpp's TinyASR (Apache-2.0). Reads audio.cpp's
//! GGUFs (`general.architecture = "audiocpp"`), whose configuration and
//! vocabulary are JSON files embedded in the metadata.
//!
//! The model runs on the host only: it is small enough that a GPU would spend
//! its time on transfers. Activations are row-major `[frames, channels]`.

use std::cell::OnceCell;
use std::rc::Rc;

use rayon::prelude::*;
use serde_json::Value;
use transcribe_core::fbank::fft_radix2;
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{partial, stamp_result, Feature, RunParams, Segment, Session, SessionError, TimestampKind, Token, Transcript, Word};
use transcribe_core::tensor::Cpu;

use crate::fast_linear::{matmul_f32_f32_cpu, matvec_add, EmbeddingTable, FastLinear};
use crate::fast_ops::exp_shifted;

const SAMPLE_RATE: usize = 16_000;
const MELS: usize = 80;
const HOP: usize = 160;
const WINDOW: usize = 400;
const N_FFT: usize = 512;
/// The convolutional front end needs this many feature frames.
const MIN_FRAMES: usize = 16;
const EMBED_CHANNELS: usize = 128;
/// Samples per encoder output frame (25 Hz).
const FRAME_SAMPLES: usize = 640;
/// Longest segment the model was trained for.
const MAX_SEGMENT: usize = 20 * SAMPLE_RATE;
/// A longer clip is cut at its quietest 100 ms within the last 5 s.
const CUT_SEARCH: usize = 5 * SAMPLE_RATE;
const CUT_WINDOW: usize = SAMPLE_RATE / 10;
const BEAMS: usize = 4;
const MAX_SYMBOLS_PER_FRAME: usize = 10;
const CONTEXT_GROUPS: usize = 128;

fn err(message: impl Into<String>) -> SessionError {
    SessionError::Other(format!("tinyasr: {}", message.into()))
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Config {
    languages: Vec<String>,
    vocab_size: usize,
    shared_tokens: usize,
    tokens_per_language: usize,
    blank_id: usize,
    decoder_dim: usize,
    joiner_dim: usize,
    pos_dim: usize,
    layers: Vec<usize>,
    factors: Vec<usize>,
    dims: Vec<usize>,
    heads: Vec<usize>,
    query_dims: Vec<usize>,
    value_dims: Vec<usize>,
    pos_head_dims: Vec<usize>,
    kernels: Vec<usize>,
}

/// A JSON file embedded in the metadata by audio.cpp's converter.
fn embedded_json(gguf: &GgufFile, name: &str) -> Result<Value, SessionError> {
    let missing = || err(format!("the GGUF embeds no {name}"));
    let names = gguf.get_string_array("audiocpp.embedded_files.names").ok_or_else(missing)?;
    let offsets = gguf.get_uint_array("audiocpp.embedded_files.offsets").ok_or_else(missing)?;
    let data = gguf.get_uint_array("audiocpp.embedded_files.data").ok_or_else(missing)?;
    let i = names.iter().position(|n| *n == name).ok_or_else(missing)?;
    let start = *offsets.get(i).ok_or_else(missing)? as usize;
    let end = offsets.get(i + 1).map_or(data.len(), |&e| e as usize);
    let bytes: Vec<u8> = data.get(start..end).ok_or_else(missing)?.iter().map(|&b| b as u8).collect();
    serde_json::from_slice(&bytes).map_err(|e| err(format!("{name}: {e}")))
}

impl Config {
    fn from_json(json: &Value) -> Result<Self, SessionError> {
        let model_type = json["model_type"].as_str().unwrap_or("");
        if model_type != "tinyasr_zipformer2_tdt" {
            return Err(SessionError::Unsupported(format!("TinyASR model type '{model_type}' (only the Zipformer2 packs are supported)")));
        }
        let int = |key: &str| json[key].as_u64().map(|v| v as usize).ok_or_else(|| err(format!("config.json: missing {key}")));
        let ints = |key: &str| -> Result<Vec<usize>, SessionError> {
            json[key]
                .as_array()
                .and_then(|a| a.iter().map(|v| v.as_u64().map(|v| v as usize)).collect::<Option<Vec<_>>>())
                .ok_or_else(|| err(format!("config.json: missing {key}")))
        };
        let strings = json["languages"].as_array().and_then(|a| a.iter().map(|v| v.as_str().map(str::to_string)).collect::<Option<Vec<_>>>());
        let c = Config {
            languages: strings.filter(|l| !l.is_empty()).ok_or_else(|| err("config.json: missing languages"))?,
            vocab_size: int("vocab_size")?,
            shared_tokens: int("shared_tokens")?,
            tokens_per_language: int("tokens_per_language")?,
            blank_id: int("blank_id")?,
            decoder_dim: int("decoder_dim")?,
            joiner_dim: int("joiner_dim")?,
            pos_dim: int("pos_dim")?,
            layers: ints("num_encoder_layers")?,
            factors: ints("downsampling_factors")?,
            dims: ints("encoder_dims")?,
            heads: ints("num_heads")?,
            query_dims: ints("query_head_dims")?,
            value_dims: ints("value_head_dims")?,
            pos_head_dims: ints("pos_head_dims")?,
            kernels: ints("cnn_module_kernels")?,
        };
        let stacks = c.dims.len();
        let lists = [&c.layers, &c.factors, &c.heads, &c.query_dims, &c.value_dims, &c.pos_head_dims, &c.kernels];
        if stacks == 0
            || lists.iter().any(|l| l.len() != stacks || l.contains(&0))
            || c.blank_id >= c.shared_tokens
            || c.shared_tokens + c.languages.len() * c.tokens_per_language > c.vocab_size
            || c.decoder_dim % CONTEXT_GROUPS != 0
            || c.pos_dim % 2 != 0
        {
            return Err(err("config.json: inconsistent values"));
        }
        Ok(c)
    }

    /// Index of `language` ("es", "es-MX", ...) in the pack. Without one:
    /// English if the pack has it, otherwise its first language; the model
    /// does not detect it.
    fn language_index(&self, language: Option<&str>) -> Result<usize, SessionError> {
        let find = |code: &str| self.languages.iter().position(|l| l.eq_ignore_ascii_case(code));
        let Some(code) = language.filter(|l| !l.is_empty() && *l != "auto") else {
            return Ok(find("en").unwrap_or(0));
        };
        find(code)
            .or_else(|| find(code.split(['-', '_']).next().unwrap_or(code)))
            .ok_or_else(|| SessionError::InvalidArg(format!("language '{code}' is not in this TinyASR pack ({})", self.languages.join(", "))))
    }
}

// ---------------------------------------------------------------------------
// Features: Kaldi log-mel (Povey window, snip_edges = false)
// ---------------------------------------------------------------------------

struct Fbank {
    window: Vec<f64>,
    /// First FFT bin and triangle weights of each mel band.
    mel: Vec<(usize, Vec<f32>)>,
}

impl Fbank {
    fn new() -> Self {
        let window = (0..WINDOW)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (WINDOW - 1) as f64).cos()).powf(0.85))
            .collect();
        let scale = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let (low, high) = (scale(20.0), scale(7600.0));
        let step = (high - low) / (MELS + 1) as f64;
        let mel = (0..MELS)
            .map(|b| {
                let left = low + b as f64 * step;
                let weight = |bin: usize| {
                    let x = (scale((bin * SAMPLE_RATE) as f64 / N_FFT as f64) - left) / step;
                    x.min(2.0 - x)
                };
                let bins: Vec<usize> = (0..N_FFT / 2).filter(|&i| weight(i) > 0.0).collect();
                (bins.first().copied().unwrap_or(0), bins.iter().map(|&i| weight(i) as f32).collect())
            })
            .collect();
        Fbank { window, mel }
    }

    fn compute(&self, pcm: &[f32]) -> Vec<f32> {
        let n = pcm.len() as isize;
        let mut out = vec![0.0f32; (pcm.len() + HOP / 2) / HOP * MELS];
        out.par_chunks_mut(MELS).enumerate().for_each_init(
            || vec![0.0f64; 2 * N_FFT],
            |fft, (i, row)| {
                // Frame i is centred on sample 160 i + 80; both ends are mirrored.
                let start = (i * HOP + HOP / 2) as isize - (WINDOW / 2) as isize;
                let mut frame = [0.0f64; WINDOW];
                for (j, v) in frame.iter_mut().enumerate() {
                    let mut s = start + j as isize;
                    while s < 0 || s >= n {
                        s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
                    }
                    *v = pcm[s as usize] as f64;
                }
                let mean = frame.iter().sum::<f64>() / WINDOW as f64;
                frame.iter_mut().for_each(|v| *v -= mean);
                for j in (1..WINDOW).rev() {
                    frame[j] -= 0.97 * frame[j - 1];
                }
                frame[0] *= 1.0 - 0.97;
                fft.fill(0.0);
                for (j, (v, w)) in frame.iter().zip(&self.window).enumerate() {
                    fft[2 * j] = v * w;
                }
                fft_radix2(fft, N_FFT);
                for (o, (first, weights)) in row.iter_mut().zip(&self.mel) {
                    let energy: f64 = weights
                        .iter()
                        .enumerate()
                        .map(|(k, &w)| {
                            let bin = 2 * (first + k);
                            w as f64 * (fft[bin] * fft[bin] + fft[bin + 1] * fft[bin + 1])
                        })
                        .sum();
                    *o = (energy as f32).max(f32::EPSILON).ln();
                }
            },
        );
        out
    }
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

/// `prefix.weight` with `prefix.bias` when the file has one.
fn linear(gguf: &GgufFile, prefix: &str) -> Result<FastLinear<Cpu>, SessionError> {
    let weight = format!("{prefix}.weight");
    let bias = format!("{prefix}.bias");
    let (input, output) = match gguf.tensor(&weight).map(|t| t.dims.as_slice()) {
        Some(&[i, o]) => (i, o),
        _ => return Err(err(format!("missing or malformed tensor {weight}"))),
    };
    let bias = gguf.tensor(&bias).is_some().then_some(bias.as_str());
    FastLinear::load(gguf, &weight, bias, input, output, &Default::default())
}

fn floats(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != len {
        return Err(err(format!("{name}: {} values, expected {len}", v.len())));
    }
    Ok(v)
}

/// A `[languages, dim]` table; packs reserve more rows than they use.
fn language_table(gguf: &GgufFile, name: &str, dim: usize, languages: usize) -> Result<EmbeddingTable, SessionError> {
    match gguf.tensor(name).map(|t| t.dims.as_slice()) {
        Some(&[d, rows]) if d == dim && rows >= languages => EmbeddingTable::load(gguf, name, dim, rows),
        _ => Err(err(format!("missing or malformed tensor {name}"))),
    }
}

/// `[rows, cols]` to `[cols, rows]`.
fn transpose(x: &[f32], cols: usize) -> Vec<f32> {
    let rows = x.len() / cols;
    let mut out = vec![0.0; x.len()];
    for (r, row) in x.chunks_exact(cols).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `softplus(x - shift) - 0.08 x - offset`.
fn swoosh(x: &mut [f32], shift: f32, offset: f32) {
    x.par_chunks_mut(4096).for_each(|chunk| {
        for v in chunk {
            let u = *v - shift;
            *v = u.max(0.0) + (-u.abs()).exp().ln_1p() - 0.08 * *v - offset;
        }
    });
}

fn swoosh_l(x: &mut [f32]) {
    swoosh(x, 4.0, 0.035);
}

fn swoosh_r(x: &mut [f32]) {
    swoosh(x, 1.0, 0.313_261_7);
}

/// `x = original + (x - original) * scale`, per channel.
fn bypass(original: &[f32], x: &mut [f32], scale: &[f32]) {
    for (o, x) in original.chunks_exact(scale.len()).zip(x.chunks_exact_mut(scale.len())) {
        for ((x, o), s) in x.iter_mut().zip(o).zip(scale) {
            *x = o + (*x - o) * s;
        }
    }
}

struct BiasNorm {
    bias: Vec<f32>,
    scale: f32,
}

impl BiasNorm {
    fn load(gguf: &GgufFile, prefix: &str, dim: usize) -> Result<Self, SessionError> {
        Ok(BiasNorm {
            bias: floats(gguf, &format!("{prefix}.bias"), dim)?,
            scale: floats(gguf, &format!("{prefix}.log_scale"), 1)?[0].exp(),
        })
    }

    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.bias.len()) {
            let sum: f32 = row.iter().zip(&self.bias).map(|(x, b)| (x - b) * (x - b)).sum();
            let gain = self.scale / (sum / row.len() as f32).sqrt();
            row.iter_mut().for_each(|x| *x *= gain);
        }
    }
}

struct FeedForward {
    input: FastLinear<Cpu>,
    output: FastLinear<Cpu>,
}

impl FeedForward {
    fn load(gguf: &GgufFile, prefix: &str) -> Result<Self, SessionError> {
        Ok(FeedForward { input: linear(gguf, &format!("{prefix}.in_proj"))?, output: linear(gguf, &format!("{prefix}.out_proj"))? })
    }

    fn add_to(&self, x: &mut [f32], t: usize) {
        let mut y = self.input.forward_host(x, t);
        swoosh_l(&mut y);
        add(x, &self.output.forward_host(&y, t));
    }
}

/// Columns `from..from + width` of a `[rows, cols]` matrix.
fn columns(x: &[f32], cols: usize, from: usize, width: usize) -> Vec<f32> {
    x.chunks_exact(cols).flat_map(|row| &row[from..from + width]).copied().collect()
}

/// Weighted sums of the rows of `values: [t, dim]` with `attention: [t, t]`.
fn attend(attention: &[f32], values: &[f32], t: usize, dim: usize) -> Vec<f32> {
    matmul_f32_f32_cpu(attention, t, t, &transpose(values, dim), dim, None)
}

struct AttentionWeights {
    input: FastLinear<Cpu>,
    /// `[pos_dim, heads * pos_head_dim]`, without bias.
    position: FastLinear<Cpu>,
    heads: usize,
    query_dim: usize,
    pos_dim: usize,
}

impl AttentionWeights {
    /// One `[t, t]` matrix per head. `encoding`: the relative positions
    /// `-(t - 1)..=t - 1`.
    fn compute(&self, x: &[f32], t: usize, encoding: &[f32]) -> Vec<Vec<f32>> {
        let (h, qd, pd) = (self.heads, self.query_dim, self.pos_dim);
        let cols = h * (2 * qd + pd);
        let z = self.input.forward_host(x, t);
        let span = 2 * t - 1;
        // One row of `span` positions per head and position channel.
        let position = transpose(&self.position.forward_host(encoding, span), h * pd);
        (0..h)
            .into_par_iter()
            .map(|head| {
                let q = columns(&z, cols, head * qd, qd);
                let k = columns(&z, cols, (h + head) * qd, qd);
                let mut scores = matmul_f32_f32_cpu(&q, t, qd, &k, t, None);
                let mut row = vec![0.0f32; t];
                for (i, out) in scores.chunks_exact_mut(t).enumerate() {
                    row.copy_from_slice(out);
                    for c in 0..pd {
                        let p = z[i * cols + 2 * h * qd + head * pd + c];
                        let from = (head * pd + c) * span + t - 1 - i;
                        row.iter_mut().zip(&position[from..from + t]).for_each(|(s, e)| *s += p * e);
                    }
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum = exp_shifted(out, &row, max);
                    out.iter_mut().for_each(|v| *v /= sum);
                }
                scores
            })
            .collect()
    }
}

struct SelfAttention {
    input: FastLinear<Cpu>,
    output: FastLinear<Cpu>,
    value_dim: usize,
}

impl SelfAttention {
    fn load(gguf: &GgufFile, prefix: &str, value_dim: usize) -> Result<Self, SessionError> {
        let ff = FeedForward::load(gguf, prefix)?;
        Ok(SelfAttention { input: ff.input, output: ff.output, value_dim })
    }

    fn add_to(&self, x: &mut [f32], t: usize, attention: &[Vec<f32>]) {
        let (vd, cols) = (self.value_dim, attention.len() * self.value_dim);
        let values = self.input.forward_host(x, t);
        let mut joined = vec![0.0; t * cols];
        for (h, weights) in attention.iter().enumerate() {
            let y = attend(weights, &columns(&values, cols, h * vd, vd), t, vd);
            for (out, y) in joined.chunks_exact_mut(cols).zip(y.chunks_exact(vd)) {
                out[h * vd..(h + 1) * vd].copy_from_slice(y);
            }
        }
        add(x, &self.output.forward_host(&joined, t));
    }
}

struct NonlinAttention(FeedForward);

impl NonlinAttention {
    fn add_to(&self, x: &mut [f32], t: usize, attention: &[f32]) {
        let z = self.0.input.forward_host(x, t);
        let cols = z.len() / t;
        let d = cols / 3;
        let gated: Vec<f32> = z.chunks_exact(cols).flat_map(|r| (0..d).map(|c| r[c].tanh() * r[d + c])).collect();
        let mut y = attend(attention, &gated, t, d);
        for (y, r) in y.chunks_exact_mut(d).zip(z.chunks_exact(cols)) {
            y.iter_mut().zip(&r[2 * d..]).for_each(|(y, r)| *y *= r);
        }
        add(x, &self.0.output.forward_host(&y, t));
    }
}

/// The chunk-causal convolution with the whole segment as its only chunk.
/// Every kernel is stored tap by tap, `[taps, dim]`.
struct Convolution {
    input: FastLinear<Cpu>,
    output: FastLinear<Cpu>,
    causal: Vec<f32>,
    causal_bias: Vec<f32>,
    chunk: Vec<f32>,
    chunk_bias: Vec<f32>,
    /// Gain corrections of the first and the last `kernel` frames.
    left_edge: Vec<f32>,
    right_edge: Vec<f32>,
    kernel: usize,
}

/// Adds the depthwise convolution at frame `i` to `out`; frames outside `x`
/// are zeros.
fn depthwise_row(x: &[f32], weights: &[f32], left: usize, i: usize, out: &mut [f32]) {
    let dim = out.len();
    for (tap, w) in weights.chunks_exact(dim).enumerate() {
        let Some(row) = (i + tap).checked_sub(left).and_then(|s| x.get(s * dim..(s + 1) * dim)) else { continue };
        for ((o, x), w) in out.iter_mut().zip(row).zip(w) {
            *o += x * w;
        }
    }
}

impl Convolution {
    fn load(gguf: &GgufFile, prefix: &str, dim: usize, kernel: usize) -> Result<Self, SessionError> {
        let ff = FeedForward::load(gguf, prefix)?;
        let get = |name: &str, len: usize| floats(gguf, &format!("{prefix}.{name}"), len);
        let edges = get("chunkwise_conv_scale", 2 * dim * kernel)?;
        let (left, right) = edges.split_at(dim * kernel);
        Ok(Convolution {
            input: ff.input,
            output: ff.output,
            causal: transpose(&get("causal_conv.weight", dim * (kernel / 2 + 1))?, kernel / 2 + 1),
            causal_bias: get("causal_conv.bias", dim)?,
            chunk: transpose(&get("chunkwise_conv.weight", dim * kernel)?, kernel),
            chunk_bias: get("chunkwise_conv.bias", dim)?,
            left_edge: transpose(left, kernel),
            right_edge: transpose(right, kernel),
            kernel,
        })
    }

    fn add_to(&self, x: &mut [f32], t: usize) {
        let dim = x.len() / t;
        let gated: Vec<f32> = self
            .input
            .forward_host(x, t)
            .chunks_exact(2 * dim)
            .flat_map(|r| {
                let (value, gate) = r.split_at(dim);
                value.iter().zip(gate).map(|(v, g)| v * sigmoid(*g))
            })
            .collect();
        let mut y = vec![0.0f32; t * dim];
        y.par_chunks_mut(dim).enumerate().for_each(|(i, out)| {
            let mut gain = vec![1.0f32; dim];
            if i < self.kernel {
                add(&mut gain, &self.left_edge[i * dim..(i + 1) * dim]);
            }
            if let Some(k) = (i + self.kernel).checked_sub(t) {
                add(&mut gain, &self.right_edge[k * dim..(k + 1) * dim]);
            }
            out.copy_from_slice(&self.chunk_bias);
            depthwise_row(&gated, &self.chunk, self.kernel / 2, i, out);
            out.iter_mut().zip(&gain).for_each(|(o, g)| *o *= g);
            add(out, &self.causal_bias);
            depthwise_row(&gated, &self.causal, self.kernel / 2, i, out);
        });
        swoosh_r(&mut y);
        add(x, &self.output.forward_host(&y, t));
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

struct Layer {
    weights: AttentionWeights,
    feed_forward: [FeedForward; 3],
    nonlin: NonlinAttention,
    attention: [SelfAttention; 2],
    convolution: [Convolution; 2],
    norm: BiasNorm,
    bypass_mid: Vec<f32>,
    bypass: Vec<f32>,
}

impl Layer {
    fn load(gguf: &GgufFile, prefix: &str, c: &Config, stack: usize) -> Result<Self, SessionError> {
        let (dim, kernel) = (c.dims[stack], c.kernels[stack]);
        let ff = |n: usize| FeedForward::load(gguf, &format!("{prefix}.feed_forward{n}"));
        let attention = |n: usize| SelfAttention::load(gguf, &format!("{prefix}.self_attn{n}"), c.value_dims[stack]);
        let conv = |n: usize| Convolution::load(gguf, &format!("{prefix}.conv_module{n}"), dim, kernel);
        Ok(Layer {
            weights: AttentionWeights {
                input: linear(gguf, &format!("{prefix}.self_attn_weights.in_proj"))?,
                position: linear(gguf, &format!("{prefix}.self_attn_weights.linear_pos"))?,
                heads: c.heads[stack],
                query_dim: c.query_dims[stack],
                pos_dim: c.pos_head_dims[stack],
            },
            feed_forward: [ff(1)?, ff(2)?, ff(3)?],
            nonlin: NonlinAttention(FeedForward::load(gguf, &format!("{prefix}.nonlin_attention"))?),
            attention: [attention(1)?, attention(2)?],
            convolution: [conv(1)?, conv(2)?],
            norm: BiasNorm::load(gguf, &format!("{prefix}.norm"), dim)?,
            bypass_mid: floats(gguf, &format!("{prefix}.bypass_mid.bypass_scale"), dim)?,
            bypass: floats(gguf, &format!("{prefix}.bypass.bypass_scale"), dim)?,
        })
    }

    fn forward(&self, x: &mut [f32], t: usize, encoding: &[f32]) {
        let original = x.to_vec();
        let attention = self.weights.compute(x, t, encoding);
        self.feed_forward[0].add_to(x, t);
        self.nonlin.add_to(x, t, &attention[0]);
        self.attention[0].add_to(x, t, &attention);
        self.convolution[0].add_to(x, t);
        self.feed_forward[1].add_to(x, t);
        bypass(&original, x, &self.bypass_mid);
        self.attention[1].add_to(x, t, &attention);
        self.convolution[1].add_to(x, t);
        self.feed_forward[2].add_to(x, t);
        self.norm.apply(x);
        bypass(&original, x, &self.bypass);
    }
}

/// Compact relative positional encoding of `-(t - 1)..=t - 1`.
fn relative_positions(t: usize, dim: usize) -> Vec<f32> {
    let compress = (dim as f32).sqrt();
    let mut out = vec![0.0; (2 * t - 1) * dim];
    for (i, row) in out.chunks_exact_mut(dim).enumerate() {
        let v = i as f32 - (t - 1) as f32;
        let x = compress * v.signum() * ((v.abs() + compress).ln() - compress.ln());
        let angle = (x * 2.0 * std::f32::consts::PI / dim as f32).atan();
        for (f, pair) in row.chunks_exact_mut(2).enumerate() {
            let (sin, cos) = (angle * (f + 1) as f32).sin_cos();
            pair.copy_from_slice(&[cos, sin]);
        }
        row[dim - 1] = 1.0;
    }
    out
}

/// Weighted average of every `weights.len()` frames; the last frame fills up
/// an incomplete group.
fn downsample(x: &[f32], dim: usize, weights: &[f32]) -> Vec<f32> {
    let t = x.len() / dim;
    let mut out = vec![0.0; t.div_ceil(weights.len()) * dim];
    for (g, row) in out.chunks_exact_mut(dim).enumerate() {
        for (k, w) in weights.iter().enumerate() {
            let s = (g * weights.len() + k).min(t - 1);
            row.iter_mut().zip(&x[s * dim..(s + 1) * dim]).for_each(|(o, x)| *o += w * x);
        }
    }
    out
}

/// The softmax of a downsampling bias.
fn downsample_weights(gguf: &GgufFile, name: &str, factor: usize) -> Result<Vec<f32>, SessionError> {
    let mut w = floats(gguf, name, factor)?;
    w.iter_mut().for_each(|v| *v = v.exp());
    let sum: f32 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= sum);
    Ok(w)
}

struct Stack {
    layers: Vec<Layer>,
    dim: usize,
    /// Averaging weights and bypass scale of a stack that runs downsampled.
    reduced: Option<(Vec<f32>, Vec<f32>)>,
}

struct Conv2d {
    /// `[out, in * 3 * 3]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    input: usize,
    stride: (usize, usize),
    pad_bins: usize,
}

impl Conv2d {
    fn load(gguf: &GgufFile, prefix: &str, input: usize, output: usize, stride: (usize, usize), pad_bins: usize) -> Result<Self, SessionError> {
        Ok(Conv2d {
            weight: floats(gguf, &format!("{prefix}.weight"), output * input * 9)?,
            bias: floats(gguf, &format!("{prefix}.bias"), output)?,
            input,
            stride,
            pad_bins,
        })
    }

    /// 3 x 3 convolution of `x: [t, bins, input]` and SwooshR.
    fn forward(&self, x: &[f32], t: usize, bins: usize) -> (Vec<f32>, usize, usize) {
        let t_out = (t - 3) / self.stride.0 + 1;
        let bins_out = (bins + 2 * self.pad_bins - 3) / self.stride.1 + 1;
        let k = self.input * 9;
        let mut patches = vec![0.0f32; t_out * bins_out * k];
        patches.par_chunks_mut(bins_out * k).enumerate().for_each(|(i, frame)| {
            for (b, patch) in frame.chunks_exact_mut(k).enumerate() {
                for tap in 0..9 {
                    let row = i * self.stride.0 + tap / 3;
                    let Some(bin) = (b * self.stride.1 + tap % 3).checked_sub(self.pad_bins).filter(|&b| b < bins) else { continue };
                    let at = (row * bins + bin) * self.input;
                    for (c, v) in x[at..at + self.input].iter().enumerate() {
                        patch[c * 9 + tap] = *v;
                    }
                }
            }
        });
        let mut y = matmul_f32_f32_cpu(&patches, t_out * bins_out, k, &self.weight, self.bias.len(), Some(&self.bias));
        swoosh_r(&mut y);
        (y, t_out, bins_out)
    }
}

struct Encoder {
    convs: [Conv2d; 3],
    /// ConvNeXt block; the 7 x 7 depthwise kernel is `[49, channels]`.
    depthwise: Vec<f32>,
    depthwise_bias: Vec<f32>,
    pointwise: [FastLinear<Cpu>; 2],
    out: FastLinear<Cpu>,
    out_norm: BiasNorm,
    language: EmbeddingTable,
    stacks: Vec<Stack>,
    output_weights: Vec<f32>,
    pos_dim: usize,
}

impl Encoder {
    fn load(gguf: &GgufFile, c: &Config) -> Result<Self, SessionError> {
        let stacks = (0..c.dims.len())
            .map(|s| {
                let (dim, factor) = (c.dims[s], c.factors[s]);
                let reduced = if factor > 1 {
                    Some((
                        downsample_weights(gguf, &format!("encoder.{s}.downsample.bias"), factor)?,
                        floats(gguf, &format!("encoder.{s}.out_combiner.bypass_scale"), dim)?,
                    ))
                } else {
                    None
                };
                let layers = (0..c.layers[s]).map(|i| Layer::load(gguf, &format!("encoder.{s}.layer.{i}"), c, s)).collect::<Result<_, _>>()?;
                Ok(Stack { layers, dim, reduced })
            })
            .collect::<Result<_, SessionError>>()?;
        let next = "encoder_embed.convnext";
        Ok(Encoder {
            convs: [
                Conv2d::load(gguf, "encoder_embed.conv.0", 1, 8, (1, 1), 1)?,
                Conv2d::load(gguf, "encoder_embed.conv.4", 8, 32, (2, 2), 0)?,
                Conv2d::load(gguf, "encoder_embed.conv.7", 32, EMBED_CHANNELS, (1, 2), 0)?,
            ],
            depthwise: transpose(&floats(gguf, &format!("{next}.depthwise_conv.weight"), EMBED_CHANNELS * 49)?, 49),
            depthwise_bias: floats(gguf, &format!("{next}.depthwise_conv.bias"), EMBED_CHANNELS)?,
            pointwise: [linear(gguf, &format!("{next}.pointwise_conv1"))?, linear(gguf, &format!("{next}.pointwise_conv2"))?],
            out: linear(gguf, "encoder_embed.out")?,
            out_norm: BiasNorm::load(gguf, "encoder_embed.out_norm", c.dims[0])?,
            language: language_table(gguf, "lang_embed.weight", c.dims[0], c.languages.len())?,
            stacks,
            output_weights: downsample_weights(gguf, "encoder.downsample_output.bias", 2)?,
            pos_dim: c.pos_dim,
        })
    }

    /// `[frames, 80]` log-mel features to `[(frames - 7) / 2, dims[0]]`.
    fn embed(&self, features: &[f32]) -> Vec<f32> {
        let (mut x, mut t, mut bins) = (features.to_vec(), features.len() / MELS, MELS);
        for conv in &self.convs {
            (x, t, bins) = conv.forward(&x, t, bins);
        }
        let ch = EMBED_CHANNELS;
        let mut y = vec![0.0f32; x.len()];
        y.par_chunks_mut(bins * ch).enumerate().for_each(|(i, frame)| {
            for (b, out) in frame.chunks_exact_mut(ch).enumerate() {
                out.copy_from_slice(&self.depthwise_bias);
                for (tap, w) in self.depthwise.chunks_exact(ch).enumerate() {
                    let row = (i + tap / 7).checked_sub(3).filter(|&r| r < t);
                    let bin = (b + tap % 7).checked_sub(3).filter(|&b| b < bins);
                    let (Some(row), Some(bin)) = (row, bin) else { continue };
                    let at = (row * bins + bin) * ch;
                    for ((o, x), w) in out.iter_mut().zip(&x[at..at + ch]).zip(w) {
                        *o += x * w;
                    }
                }
            }
        });
        let mut y = self.pointwise[0].forward_host(&y, t * bins);
        swoosh_l(&mut y);
        add(&mut x, &self.pointwise[1].forward_host(&y, t * bins));
        // [t, bins, channels] to [t, channels, bins].
        let x: Vec<f32> = x.chunks_exact(bins * ch).flat_map(|frame| transpose(frame, ch)).collect();
        let mut x = self.out.forward_host(&x, t);
        self.out_norm.apply(&mut x);
        x
    }

    /// `[frames, 80]` features to `[frames', widest stack]` at 25 Hz.
    fn forward(&self, features: &[f32], language: usize) -> Vec<f32> {
        let mut x = self.embed(features);
        let mut embedding = Vec::new();
        self.language.row_into(language, &mut embedding);
        x.chunks_exact_mut(embedding.len()).for_each(|row| add(row, &embedding));

        let mut width = embedding.len();
        let frames = x.len() / width;
        let mut outputs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(self.stacks.len());
        for stack in &self.stacks {
            let mut input = vec![0.0f32; frames * stack.dim];
            let shared = width.min(stack.dim);
            for (o, x) in input.chunks_exact_mut(stack.dim).zip(x.chunks_exact(width)) {
                o[..shared].copy_from_slice(&x[..shared]);
            }
            width = stack.dim;
            x = match &stack.reduced {
                Some((weights, _)) => downsample(&input, width, weights),
                None => input.clone(),
            };
            let t = x.len() / width;
            let encoding = relative_positions(t, self.pos_dim);
            for layer in &stack.layers {
                layer.forward(&mut x, t, &encoding);
            }
            if let Some((weights, scale)) = &stack.reduced {
                x = (0..frames).flat_map(|i| &x[i / weights.len() * width..][..width]).copied().collect();
                bypass(&input, &mut x, scale);
            }
            outputs.push((width, x.clone()));
        }
        // Each channel comes from the last stack wide enough to hold it.
        let full = self.stacks.iter().map(|s| s.dim).max().unwrap_or(width);
        let mut joined = vec![0.0f32; frames * full];
        let mut have = 0;
        for (dim, x) in outputs.iter().rev().filter(|(dim, _)| *dim > 0) {
            if *dim > have {
                for (o, x) in joined.chunks_exact_mut(full).zip(x.chunks_exact(*dim)) {
                    o[have..*dim].copy_from_slice(&x[have..]);
                }
                have = *dim;
            }
        }
        downsample(&joined, full, &self.output_weights)
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// Optional recurrent branch of the predictor.
struct Lstm {
    input: FastLinear<Cpu>,
    hidden: FastLinear<Cpu>,
    output: FastLinear<Cpu>,
    gate: f32,
}

/// The predictor after a token.
#[derive(Clone)]
struct State {
    token: usize,
    hidden: Vec<f32>,
    cell: Vec<f32>,
    projected: Vec<f32>,
}

/// The output layer cut down to the tokens one language may use.
struct Joiner {
    language: usize,
    ids: Vec<usize>,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Decoder {
    embedding: EmbeddingTable,
    /// Grouped convolution over the last two token embeddings,
    /// `[dim, dim / groups, 2]`.
    context: Vec<f32>,
    language: Option<EmbeddingTable>,
    lstm: Option<Lstm>,
    projection: FastLinear<Cpu>,
    encoder_projection: FastLinear<Cpu>,
    output: FastLinear<Cpu>,
    output_bias: Vec<f32>,
    /// TDT: scores of the durations 0, 1, ... frames. A plain transducer has
    /// none: a token stays at its frame and a blank leaves it.
    duration: Option<FastLinear<Cpu>>,
    dim: usize,
    joiner_dim: usize,
    blank: usize,
}

/// A decoded token: id, encoder frame, duration in frames and probability.
#[derive(Clone, Copy)]
struct Emitted {
    id: usize,
    frame: usize,
    duration: usize,
    p: f32,
}

/// Tokens of a hypothesis, newest first; hypotheses share their beginnings.
struct Link {
    token: Emitted,
    previous: Option<Rc<Link>>,
}

/// The predictor after `token`, computed when it is first needed: hypotheses
/// that differ only in the duration of their last token share it.
struct Prediction {
    before: Rc<State>,
    token: usize,
    state: OnceCell<Rc<State>>,
}

#[derive(Clone)]
struct Hypothesis {
    last: Option<Rc<Link>>,
    text_hash: u64,
    score: f64,
    frame: usize,
    /// Tokens emitted without leaving this frame.
    symbols: usize,
    prediction: Rc<Prediction>,
}

/// Adds a hypothesis, merging it with one of the same tokens at the same frame.
fn merge(pool: &mut Vec<Hypothesis>, candidate: Hypothesis) {
    match pool.iter_mut().find(|h| h.frame == candidate.frame && h.text_hash == candidate.text_hash) {
        Some(other) => {
            let (high, low) = (other.score.max(candidate.score), other.score.min(candidate.score));
            if candidate.score > other.score {
                *other = candidate;
            }
            other.score = high + (low - high).exp().ln_1p();
        }
        None => pool.push(candidate),
    }
}

fn best(pool: &[Hypothesis]) -> Option<usize> {
    (0..pool.len()).max_by(|&a, &b| pool[a].score.total_cmp(&pool[b].score))
}

/// Log-probabilities of `scores`.
fn log_softmax(scores: &mut [f32], scratch: &mut Vec<f32>) {
    scratch.resize(scores.len(), 0.0);
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total = max + exp_shifted(scratch, scores, max).ln();
    scores.iter_mut().for_each(|s| *s -= total);
}

impl Decoder {
    fn load(gguf: &GgufFile, c: &Config) -> Result<Self, SessionError> {
        let dim = c.decoder_dim;
        let has = |name: &str| gguf.tensor(name).is_some();
        let lstm = if has("decoder.lstm.weight_ih_l0") {
            let part = |kind: &str| {
                let (weight, bias) = (format!("decoder.lstm.weight_{kind}_l0"), format!("decoder.lstm.bias_{kind}_l0"));
                FastLinear::load(gguf, &weight, Some(&bias), dim, 4 * dim, &Default::default())
            };
            Some(Lstm {
                input: part("ih")?,
                hidden: part("hh")?,
                output: linear(gguf, "decoder.lstm_proj")?,
                gate: floats(gguf, "decoder.lstm_gate_m.g", 1)?[0],
            })
        } else {
            None
        };
        Ok(Decoder {
            embedding: EmbeddingTable::load(gguf, "decoder.embedding.weight", dim, c.vocab_size)?,
            context: floats(gguf, "decoder.conv.weight", dim * (dim / CONTEXT_GROUPS) * 2)?,
            language: has("lang_dec.weight").then(|| language_table(gguf, "lang_dec.weight", dim, c.languages.len())).transpose()?,
            lstm,
            projection: linear(gguf, "joiner.decoder_proj")?,
            encoder_projection: linear(gguf, "joiner.encoder_proj")?,
            output: FastLinear::load(gguf, "joiner.output_linear.weight", None, c.joiner_dim, c.vocab_size, &Default::default())?,
            output_bias: floats(gguf, "joiner.output_linear.bias", c.vocab_size)?,
            duration: has("joiner.duration_linear.weight").then(|| linear(gguf, "joiner.duration_linear")).transpose()?,
            dim,
            joiner_dim: c.joiner_dim,
            blank: c.blank_id,
        })
    }

    /// The predictor after `token`; `before` is None at the start of a segment.
    fn predict(&self, before: Option<&State>, token: usize, language: usize) -> State {
        let dim = self.dim;
        let mut embedded = Vec::with_capacity(2 * dim);
        self.embedding.row_into(before.map_or(self.blank, |s| s.token), &mut embedded);
        self.embedding.row_into(token, &mut embedded);
        let (previous, current) = embedded.split_at(dim);
        let width = dim / CONTEXT_GROUPS;
        let mut out: Vec<f32> = self
            .context
            .chunks_exact(2 * width)
            .enumerate()
            .map(|(o, kernel)| {
                let first = o / width * width;
                let sum: f32 = kernel.chunks_exact(2).enumerate().map(|(i, k)| previous[first + i] * k[0] + current[first + i] * k[1]).sum();
                sum.max(0.0)
            })
            .collect();
        if let Some(table) = &self.language {
            let mut row = Vec::with_capacity(dim);
            table.row_into(language, &mut row);
            add(&mut out, &row);
        }
        let (mut hidden, mut cell) = before.map_or_else(|| (vec![0.0; dim], vec![0.0; dim]), |s| (s.hidden.clone(), s.cell.clone()));
        if let Some(lstm) = &self.lstm {
            // Gates in PyTorch's order: input, forget, cell, output.
            let mut z = lstm.input.forward_host(current, 1);
            add(&mut z, &lstm.hidden.forward_host(&hidden, 1));
            for i in 0..dim {
                cell[i] = sigmoid(z[dim + i]) * cell[i] + sigmoid(z[i]) * z[2 * dim + i].tanh();
                hidden[i] = sigmoid(z[3 * dim + i]) * cell[i].tanh();
            }
            let branch = lstm.output.forward_host(&hidden, 1);
            out.iter_mut().zip(&branch).for_each(|(o, b)| *o += lstm.gate * b);
        }
        State { token, hidden, cell, projected: self.projection.forward_host(&out, 1) }
    }

    /// Beam search over (token, duration) pairs. A token may skip frames, so
    /// hypotheses stand at different frames: those furthest behind are
    /// extended first, best one first, until [`BEAMS`] that have left the
    /// frame are better than the best one still at it.
    fn decode(&self, encoded: &[f32], joiner: &Joiner, params: &RunParams) -> Result<Vec<Emitted>, SessionError> {
        let jd = self.joiner_dim;
        let frames = encoded.len() / jd;
        let first = Rc::new(self.predict(None, self.blank, joiner.language));
        let prediction = Rc::new(Prediction { before: first.clone(), token: self.blank, state: OnceCell::from(first) });
        let mut beam = vec![Hypothesis { last: None, text_hash: 0, score: 0.0, frame: 0, symbols: 0, prediction }];
        let mut scores = vec![0.0f32; joiner.ids.len()];
        let mut scratch = Vec::new();
        while let Some(frame) = beam.iter().map(|h| h.frame).min().filter(|&f| f < frames) {
            if params.aborted() {
                break;
            }
            let (mut active, ahead): (Vec<_>, Vec<_>) = beam.into_iter().partition(|h| h.frame == frame);
            beam = ahead;
            while let Some(top) = best(&active) {
                let hypothesis = active.swap_remove(top);
                if beam.iter().filter(|h| h.score > hypothesis.score).count() >= BEAMS {
                    beam.retain(|h| h.score > hypothesis.score);
                    break;
                }
                let p = &hypothesis.prediction;
                let state = p.state.get_or_init(|| Rc::new(self.predict(Some(&p.before), p.token, joiner.language)));
                let joined: Vec<f32> = encoded[frame * jd..(frame + 1) * jd].iter().zip(&state.projected).map(|(e, d)| (e + d).tanh()).collect();
                matvec_add(&joiner.weight, Some(&joiner.bias), &joined, joiner.ids.len(), jd, &mut scores);
                log_softmax(&mut scores, &mut scratch);
                let mut durations = self.duration.as_ref().map_or_else(|| vec![0.0], |d| d.forward_host(&joined, 1));
                log_softmax(&mut durations, &mut scratch);
                // With a NaN among the scores the beam would never shrink.
                if !scores.iter().chain(&durations).all(|s| s.is_finite()) {
                    return Err(err("the decoder computed non-finite scores"));
                }
                // One token more than the beam: a blank of duration 0 and one
                // of duration 1 are the same hypothesis.
                let mut order: Vec<usize> = (0..scores.len()).collect();
                let count = (BEAMS + 1).min(order.len());
                order.select_nth_unstable_by(count - 1, |&a, &b| scores[b].total_cmp(&scores[a]));
                for &index in &order[..count] {
                    let id = joiner.ids[index];
                    let blank = id == self.blank;
                    let prediction = if blank {
                        hypothesis.prediction.clone()
                    } else {
                        Rc::new(Prediction { before: state.clone(), token: id, state: OnceCell::new() })
                    };
                    for (duration, score) in durations.iter().enumerate() {
                        let mut next = hypothesis.clone();
                        next.score += (scores[index] + score) as f64;
                        let mut step = duration;
                        if blank {
                            step = step.max(1);
                        } else {
                            let token = Emitted { id, frame, duration, p: scores[index].exp() };
                            next.last = Some(Rc::new(Link { token, previous: hypothesis.last.clone() }));
                            next.text_hash = (hypothesis.text_hash ^ id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                            next.text_hash ^= next.text_hash >> 32;
                            next.prediction = prediction.clone();
                            if step == 0 && hypothesis.symbols + 1 == MAX_SYMBOLS_PER_FRAME {
                                step = 1;
                            }
                        }
                        next.symbols = if step == 0 { hypothesis.symbols + 1 } else { 0 };
                        next.frame = (frame + step).min(frames);
                        merge(if step == 0 { &mut active } else { &mut beam }, next);
                    }
                }
            }
        }
        let mut link = best(&beam).and_then(|i| beam[i].last.clone());
        let mut tokens = Vec::new();
        while let Some(l) = link {
            tokens.push(l.token);
            link = l.previous.clone();
        }
        tokens.reverse();
        Ok(tokens)
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// The text of a vocabulary entry. `<dup:es:x>` is `x` in the block of another
/// language; any other `<...>` is a control token without text.
fn token_text(token: &str) -> &str {
    let Some(inner) = token.strip_prefix('<').and_then(|t| t.strip_suffix('>')) else { return token };
    match inner.strip_prefix("dup:").and_then(|t| t.split_once(':')) {
        Some((_, text)) => token_text(text),
        None => "",
    }
}

/// Where the segment starting at `start` ends: at the end of the audio, or at
/// the quietest point near the length limit.
fn segment_end(audio: &[f32], start: usize) -> usize {
    if audio.len() - start <= MAX_SEGMENT {
        return audio.len();
    }
    let energy = |at: usize| audio[at..at + CUT_WINDOW].iter().map(|x| x * x).sum::<f32>();
    let limit = start + MAX_SEGMENT;
    (limit - CUT_SEARCH..=limit - CUT_WINDOW)
        .step_by(HOP)
        .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
        .map_or(limit, |at| at + CUT_WINDOW / 2)
}

/// A TinyASR language pack.
pub struct TinyAsr {
    config: Config,
    vocabulary: Vec<String>,
    fbank: Fbank,
    encoder: Encoder,
    decoder: Decoder,
    /// Output layer of the last language used.
    joiner: Option<Joiner>,
}

impl TinyAsr {
    /// Loads a Zipformer2 pack in audio.cpp's GGUF format.
    pub fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        let config = Config::from_json(&embedded_json(gguf, "config.json")?)?;
        let tokens = embedded_json(gguf, "tokens.json")?;
        let vocabulary: Vec<String> = serde_json::from_value(tokens).map_err(|e| err(format!("tokens.json: {e}")))?;
        if vocabulary.len() != config.vocab_size {
            return Err(err(format!("{} tokens, expected {}", vocabulary.len(), config.vocab_size)));
        }
        Ok(TinyAsr {
            encoder: Encoder::load(gguf, &config)?,
            decoder: Decoder::load(gguf, &config)?,
            fbank: Fbank::new(),
            joiner: None,
            vocabulary,
            config,
        })
    }

    /// Tokens `language` may produce: the shared block, its own one and the
    /// English one, as English words appear in every language of a pack.
    fn allowed_tokens(&self, language: usize) -> Vec<usize> {
        let c = &self.config;
        let block = |l: usize| c.shared_tokens + l * c.tokens_per_language..c.shared_tokens + (l + 1) * c.tokens_per_language;
        // A language without pieces of its own uses those of the first one.
        let own = if self.vocabulary[block(language)].iter().all(|t| t == "<unused>") { 0 } else { language };
        (0..c.shared_tokens)
            .chain((0..c.languages.len()).filter(|&l| l == own || c.languages[l] == "en").flat_map(block))
            // The straight quote marks the end of an utterance; it is not text.
            .filter(|&id| token_text(&self.vocabulary[id]) != "\"")
            .collect()
    }

    fn joiner(&self, language: usize) -> Joiner {
        let ids = self.allowed_tokens(language);
        let mut weight = Vec::with_capacity(ids.len() * self.config.joiner_dim);
        for &id in &ids {
            self.decoder.output.host_row(id, &mut weight);
        }
        Joiner { language, bias: ids.iter().map(|&id| self.decoder.output_bias[id]).collect(), weight, ids }
    }

    fn decode_segment(&self, audio: &[f32], joiner: &Joiner, params: &RunParams) -> Result<Vec<Emitted>, SessionError> {
        let mut padded = Vec::new();
        let audio = if audio.len() < MIN_FRAMES * HOP {
            padded.extend_from_slice(audio);
            padded.resize(MIN_FRAMES * HOP, 0.0);
            &padded
        } else {
            audio
        };
        let encoded = self.encoder.forward(&self.fbank.compute(audio), joiner.language);
        let frames = encoded.len() / self.encoder.stacks.iter().map(|s| s.dim).max().unwrap_or(1);
        self.decoder.decode(&self.decoder.encoder_projection.forward_host(&encoded, frames), joiner, params)
    }

    fn text(&self, tokens: &[Emitted]) -> String {
        let joined: String = tokens.iter().map(|t| token_text(&self.vocabulary[t.id])).collect();
        joined.replace('\u{2581}', " ").trim().to_string()
    }

    fn words(&self, tokens: &[Emitted], offset: f64) -> Vec<Word> {
        let starts = |t: &Emitted| token_text(&self.vocabulary[t.id]).starts_with('\u{2581}');
        tokens
            .chunk_by(|_, next| !starts(next))
            .map(|word| Word { start: start_time(&word[0], offset), end: word.last().map_or(offset, |t| end_time(t, offset)), text: self.text(word) })
            .filter(|w| !w.text.is_empty())
            .collect()
    }
}

fn seconds(frames: usize) -> f64 {
    (frames * FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64
}

fn start_time(token: &Emitted, offset: f64) -> f64 {
    offset + seconds(token.frame)
}

fn end_time(token: &Emitted, offset: f64) -> f64 {
    offset + seconds(token.frame + token.duration.max(1))
}

impl Session for TinyAsr {
    fn arch(&self) -> &'static str {
        "tinyasr"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Timestamps)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        let language = self.config.language_index(params.language.as_deref())?;
        if !audio.iter().all(|s| s.is_finite()) {
            return Err(SessionError::InvalidArg("the audio has non-finite samples".into()));
        }
        let joiner = match self.joiner.take() {
            Some(j) if j.language == language => j,
            _ => self.joiner(language),
        };
        let mut n_tokens = 0;
        let mut aborted = false;
        let result = stamp_result(
            || {
                let mut out = Transcript::new(String::new());
                let mut start = 0;
                while start < audio.len() {
                    aborted = params.aborted();
                    if aborted {
                        break;
                    }
                    let end = segment_end(audio, start);
                    let tokens = self.decode_segment(&audio[start..end], &joiner, params)?;
                    let offset = start as f64 / SAMPLE_RATE as f64;
                    start = end;
                    let text = self.text(&tokens);
                    let (Some(first), Some(last)) = (tokens.first(), tokens.last()) else { continue };
                    if text.is_empty() {
                        continue;
                    }
                    n_tokens += tokens.len();
                    if matches!(params.timestamps, TimestampKind::Token | TimestampKind::Auto) {
                        let seg_index = Some(out.segments.len());
                        out.tokens.extend(tokens.iter().map(|t| Token {
                            id: t.id as i32,
                            text: token_text(&self.vocabulary[t.id]).replace('\u{2581}', " "),
                            start: start_time(t, offset),
                            end: end_time(t, offset),
                            p: t.p,
                            seg_index,
                            word_index: None,
                        }));
                    }
                    let words = if params.timestamps == TimestampKind::None { Vec::new() } else { self.words(&tokens, offset) };
                    if !out.text.is_empty() {
                        out.text.push(' ');
                    }
                    out.text.push_str(&text);
                    out.segments.push(Segment { start: start_time(first, offset), end: end_time(last, offset), text, words, speaker: None });
                }
                aborted |= params.aborted();
                out.language = Some(self.config.languages[language].clone());
                Ok(out)
            },
            0,
        );
        self.joiner = Some(joiner);
        partial(
            result.map(|mut t| {
                t.tokens_per_second = if t.decode_secs > 0.0 { n_tokens as f64 / t.decode_secs } else { 0.0 };
                t
            }),
            aborted,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_text_resolves_duplicates_and_drops_controls() {
        assert_eq!(token_text("▁hola"), "▁hola");
        assert_eq!(token_text("<dup:es:▁de>"), "▁de");
        assert_eq!(token_text("<dup:ru:<unk>>"), "");
        assert_eq!(token_text("<blk>"), "");
    }

    #[test]
    fn long_audio_is_cut_where_it_is_quiet() {
        let mut audio = vec![0.5f32; 30 * SAMPLE_RATE];
        audio[17 * SAMPLE_RATE..17 * SAMPLE_RATE + 2 * CUT_WINDOW].fill(0.0);
        let cut = segment_end(&audio, 0);
        assert!((17 * SAMPLE_RATE..17 * SAMPLE_RATE + 2 * CUT_WINDOW).contains(&cut), "{cut}");
        assert_eq!(segment_end(&audio, cut), audio.len());
    }

    #[test]
    fn downsample_repeats_the_last_frame() {
        assert_eq!(downsample(&[1.0, 3.0, 5.0], 1, &[0.5, 0.5]), vec![2.0, 5.0]);
    }

    /// `TINYASR_GGUF=... TINYASR_WAV=... TINYASR_LANG=es cargo test --release
    /// -p transcribe-models tinyasr -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a model and a recording"]
    fn transcribes_a_recording() {
        let var = |name: &str| std::env::var(name).unwrap();
        let audio = transcribe_core::audio::Audio::load_16k_mono(std::path::Path::new(&var("TINYASR_WAV"))).unwrap().samples;
        let mut session = crate::load_model(std::path::Path::new(&var("TINYASR_GGUF")), transcribe_core::backend::BackendKind::Cpu).unwrap();
        let params = RunParams { language: Some(var("TINYASR_LANG")), ..Default::default() };
        let t = session.run(&audio, &params).unwrap();
        println!("{:.3} s of work for {:.1} s of audio: {}", t.decode_secs, audio.len() as f64 / SAMPLE_RATE as f64, t.text);
        assert!(!t.text.is_empty());
        assert!(t.segments[0].words.windows(2).all(|w| w[0].start <= w[1].start));
    }
}
