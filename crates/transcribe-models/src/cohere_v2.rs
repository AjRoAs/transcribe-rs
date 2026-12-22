//! Cohere Transcribe 2 (`cohere_v2`) family.
//!
//! Port of transcribe.cpp's `src/arch/cohere_v2/`:
//! - Conformer encoder (RMSNorm, NEOX RoPE, QK-RMSNorm, SwiGLU, depthwise Conv + fused BN)
//! - Autoregressive Transformer decoder (Pre-RMSNorm, GQA, NEOX RoPE, QK-RMSNorm, SwiGLU, tied LM head)
//! - CTC head + Word Boundary Head (GroupNorm(1) + dilated Conv1D + GELU(erf))
//! - Forced alignment (torchaudio CTC Viterbi + merge_tokens + boundary placement DP)
//! - Energy-based long-form chunker
//! - TextProcessor (BPE with merges, CTC text normalization, CJK/JA script detection)

use crate::fast_linear::FastLinear;
use crate::fast_ops::Mm;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use crate::fast_ops::sigmoid;
use crate::fast_ops::{gelu, silu, softmax};
use transcribe_core::backend::Backend;
use transcribe_core::backend::Cpu;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufFile, MetaValue};
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, TimestampKind, Transcript, Word,
};

const SP_SPACE: &str = "\u{2581}";
const K_UNREACHABLE: f64 = -1.0e18;
const K_LABEL_MISSING: i32 = -1;

// ===========================================================================
// Hyperparameters
// ===========================================================================

#[derive(Debug, Clone)]
struct HParams {
    // Encoder
    enc_n_layers: usize,
    enc_d_model: usize,
    enc_n_heads: usize,
    enc_head_dim: usize,
    enc_d_ff: usize,
    enc_mlp_bias: bool,
    enc_ffn_scale: f32,
    enc_rms_eps: f32,
    enc_attn_out_bias: bool,
    enc_rope_theta: f32,
    enc_conv_kernel: usize,
    enc_conv_bias: bool,
    enc_bn_eps: f32,
    sub_factor: usize,
    sub_channels: usize,
    sub_kernel: usize,
    sub_stride: usize,
    sub_n_stages: usize,
    n_mels: usize,

    // Decoder
    dec_n_layers: usize,
    dec_d_model: usize,
    dec_n_heads: usize,
    dec_n_kv_heads: usize,
    dec_head_dim: usize,
    dec_d_ff: usize,
    dec_rms_eps: f32,
    dec_rope_theta: f32,
    vocab_size: usize,

    // Decoding
    gen_max_length: usize,
    eos_id: i32,
    #[allow(dead_code)]
    unk_id: i32,

    // Prompt
    prompt_prefix_ids: Vec<i32>,
    prompt_languages: Vec<String>,
    prompt_language_ids: Vec<i32>,
    prompt_auto_language_id: i32,
    prompt_styles: Vec<String>,
    prompt_style_ids: Vec<i32>,
    prompt_default_style: String,
    no_space_languages: Vec<String>,

    // Long-form chunker
    chunk_max_audio_clip_s: f32,
    chunk_overlap_s: f32,
    chunk_energy_window: usize,

    // Word timestamps
    ctc_layer: usize,
    ctc_n_classes: usize,
    ctc_blank_id: i32,
    wbh_layer: usize,
    wbh_hidden: usize,
    wbh_kernel: usize,
    wbh_dilations: Vec<usize>,
    wbh_mel_kernel: usize,
    wbh_gn_eps: f32,
    ts_sub_factor: usize,
    ts_window_frames: usize,
    ts_penalty: f64,
    ts_min_duration: usize,

    // Frontend
    fe_sample_rate: usize,
    fe_n_fft: usize,
    fe_win_length: usize,
    fe_hop_length: usize,
    fe_pre_emphasis: f32,
    fe_f_min: f32,
    fe_f_max: f32,
}

fn req_u32(g: &GgufFile, key: &str) -> Result<usize, SessionError> {
    g.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("cohere_v2: missing u32 KV '{key}'")))
}

fn req_i32_token(g: &GgufFile, key: &str) -> Result<i32, SessionError> {
    if let Some(v) = g.get_u32(key) {
        return Ok(v as i32);
    }
    if let Some(v) = g.get_i32(key) {
        return Ok(v);
    }
    Err(SessionError::Other(format!("cohere_v2: missing token id KV '{key}'")))
}

fn req_f32(g: &GgufFile, key: &str) -> Result<f32, SessionError> {
    g.get_f32(key)
        .ok_or_else(|| SessionError::Other(format!("cohere_v2: missing f32 KV '{key}'")))
}

fn req_str(g: &GgufFile, key: &str) -> Result<String, SessionError> {
    g.get_str(key)
        .map(|s| s.to_string())
        .ok_or_else(|| SessionError::Other(format!("cohere_v2: missing str KV '{key}'")))
}

fn req_strs(g: &GgufFile, key: &str) -> Result<Vec<String>, SessionError> {
    g.get_string_array(key)
        .map(|v| v.into_iter().map(|s| s.to_string()).collect())
        .ok_or_else(|| SessionError::Other(format!("cohere_v2: missing string array KV '{key}'")))
}

fn req_i32s(g: &GgufFile, key: &str) -> Result<Vec<i32>, SessionError> {
    match g.kv.get(key) {
        Some(MetaValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                match it {
                    MetaValue::I32(v) => out.push(*v),
                    MetaValue::U32(v) => out.push(*v as i32),
                    MetaValue::I64(v) => out.push(*v as i32),
                    MetaValue::U64(v) => out.push(*v as i32),
                    _ => return Err(SessionError::Other(format!("cohere_v2: non-int element in '{key}'"))),
                }
            }
            Ok(out)
        }
        _ => Err(SessionError::Other(format!("cohere_v2: missing int array KV '{key}'"))),
    }
}

fn python_float_from_f32(v: f32) -> f64 {
    for prec in 1..=9 {
        let s = format!("{:.prec$}", v as f64, prec = prec);
        if let Ok(parsed_f32) = s.parse::<f32>() {
            if parsed_f32 == v {
                if let Ok(parsed_f64) = s.parse::<f64>() {
                    return parsed_f64;
                }
            }
        }
    }
    v as f64
}

fn read_hparams(g: &GgufFile) -> Result<HParams, SessionError> {
    let enc_n_layers = req_u32(g, "stt.cohere_v2.encoder.n_layers")?;
    let enc_d_model = req_u32(g, "stt.cohere_v2.encoder.d_model")?;
    let enc_n_heads = req_u32(g, "stt.cohere_v2.encoder.n_heads")?;
    let enc_head_dim = req_u32(g, "stt.cohere_v2.encoder.head_dim")?;
    let enc_d_ff = req_u32(g, "stt.cohere_v2.encoder.d_ff")?;
    let enc_mlp_bias = g.get_bool("stt.cohere_v2.encoder.mlp_bias").unwrap_or(true);
    let enc_ffn_scale = req_f32(g, "stt.cohere_v2.encoder.ffn_residual_scale")?;
    let enc_rms_eps = req_f32(g, "stt.cohere_v2.encoder.rms_norm_eps")?;
    let enc_attn_out_bias = g.get_bool("stt.cohere_v2.encoder.attention_output_bias").unwrap_or(true);
    let enc_rope_theta = req_f32(g, "stt.cohere_v2.encoder.rope_theta")?;
    let _enc_max_pos = req_u32(g, "stt.cohere_v2.encoder.max_position_embeddings")?;
    let enc_conv_kernel = req_u32(g, "stt.cohere_v2.encoder.conv_kernel")?;
    let enc_conv_bias = g.get_bool("stt.cohere_v2.encoder.conv_bias").unwrap_or(true);
    let enc_bn_eps = req_f32(g, "stt.cohere_v2.encoder.conv_bn_eps")?;
    let sub_factor = req_u32(g, "stt.cohere_v2.encoder.subsampling_factor")?;
    let sub_channels = req_u32(g, "stt.cohere_v2.encoder.subsampling_channels")?;
    let sub_kernel = req_u32(g, "stt.cohere_v2.encoder.subsampling_kernel")?;
    let sub_stride = req_u32(g, "stt.cohere_v2.encoder.subsampling_stride")?;
    let n_mels = req_u32(g, "stt.cohere_v2.encoder.num_mel_bins")?;

    let mut sub_n_stages = 0usize;
    let mut f = sub_factor;
    while f > 1 {
        sub_n_stages += 1;
        f >>= 1;
    }
    if (1usize << sub_n_stages) != sub_factor {
        return Err(SessionError::Other(format!("cohere_v2: invalid subsampling_factor {sub_factor}")));
    }

    let dec_n_layers = req_u32(g, "stt.cohere_v2.decoder.n_layers")?;
    let dec_d_model = req_u32(g, "stt.cohere_v2.decoder.d_model")?;
    let dec_n_heads = req_u32(g, "stt.cohere_v2.decoder.n_heads")?;
    let dec_n_kv_heads = req_u32(g, "stt.cohere_v2.decoder.n_kv_heads")?;
    let dec_head_dim = req_u32(g, "stt.cohere_v2.decoder.head_dim")?;
    let dec_d_ff = req_u32(g, "stt.cohere_v2.decoder.d_ff")?;
    let dec_rms_eps = req_f32(g, "stt.cohere_v2.decoder.rms_norm_eps")?;
    let dec_rope_theta = req_f32(g, "stt.cohere_v2.decoder.rope_theta")?;
    let _dec_max_pos = req_u32(g, "stt.cohere_v2.decoder.max_position_embeddings")?;
    let vocab_size = req_u32(g, "stt.cohere_v2.decoder.vocab_size")?;

    let _decoder_start = req_u32(g, "stt.cohere_v2.decoder_start_token_id")?;
    let gen_max_length = req_u32(g, "stt.cohere_v2.generation.max_length")?;
    let eos_id = req_i32_token(g, "tokenizer.ggml.eos_token_id")?;
    let unk_id = req_i32_token(g, "tokenizer.ggml.unknown_token_id")?;

    let prompt_prefix_ids = req_i32s(g, "stt.cohere_v2.prompt.prefix_token_ids")?;
    let prompt_languages = req_strs(g, "stt.cohere_v2.prompt.languages")?;
    let prompt_language_ids = req_i32s(g, "stt.cohere_v2.prompt.language_token_ids")?;
    let prompt_auto_language_id = req_i32_token(g, "stt.cohere_v2.prompt.auto_language_token_id")?;
    let prompt_styles = req_strs(g, "stt.cohere_v2.prompt.transcript_styles")?;
    let prompt_style_ids = req_i32s(g, "stt.cohere_v2.prompt.transcript_style_token_ids")?;
    let prompt_default_style = req_str(g, "stt.cohere_v2.prompt.default_transcript_style")?;
    let no_space_languages = req_strs(g, "stt.cohere_v2.no_space_languages")?;

    let chunk_max_audio_clip_s = req_f32(g, "stt.cohere_v2.chunk.max_audio_clip_s")?;
    let chunk_overlap_s = req_f32(g, "stt.cohere_v2.chunk.overlap_s")?;
    let chunk_energy_window = req_u32(g, "stt.cohere_v2.chunk.energy_window_samples")?;

    let ctc_layer = req_u32(g, "stt.cohere_v2.ts.ctc.layer")?;
    let ctc_n_classes = req_u32(g, "stt.cohere_v2.ts.ctc.n_classes")?;
    let ctc_blank_id = req_i32_token(g, "stt.cohere_v2.ctc.blank_id")?;
    let wbh_layer = req_u32(g, "stt.cohere_v2.ts.boundary.layer")?;
    let wbh_hidden = req_u32(g, "stt.cohere_v2.ts.boundary.hidden_size")?;
    let wbh_kernel = req_u32(g, "stt.cohere_v2.ts.boundary.kernel_size")?;
    let wbh_dilations: Vec<usize> = req_i32s(g, "stt.cohere_v2.ts.boundary.dilations")?
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let wbh_mel_kernel = req_u32(g, "stt.cohere_v2.ts.boundary.mel_proj_kernel")?;
    let wbh_gn_eps = req_f32(g, "stt.cohere_v2.ts.boundary.group_norm_eps")?;
    let ts_sub_factor = req_u32(g, "stt.cohere_v2.ts.subsampling_factor")?;
    let ts_window_frames = req_u32(g, "stt.cohere_v2.ts.window_frames")?;
    let ts_min_duration = req_u32(g, "stt.cohere_v2.ts.min_duration_frames")?;
    let ts_penalty = python_float_from_f32(req_f32(g, "stt.cohere_v2.ts.penalty")?);

    let fe_sample_rate = req_u32(g, "stt.frontend.sample_rate")?;
    let fe_n_fft = req_u32(g, "stt.frontend.n_fft")?;
    let fe_win_length = req_u32(g, "stt.frontend.win_length")?;
    let fe_hop_length = req_u32(g, "stt.frontend.hop_length")?;
    let fe_pre_emphasis = req_f32(g, "stt.frontend.pre_emphasis")?;
    let fe_f_min = req_f32(g, "stt.frontend.f_min")?;
    let fe_f_max = req_f32(g, "stt.frontend.f_max")?;

    Ok(HParams {
        enc_n_layers,
        enc_d_model,
        enc_n_heads,
        enc_head_dim,
        enc_d_ff,
        enc_mlp_bias,
        enc_ffn_scale,
        enc_rms_eps,
        enc_attn_out_bias,
        enc_rope_theta,
        enc_conv_kernel,
        enc_conv_bias,
        enc_bn_eps,
        sub_factor,
        sub_channels,
        sub_kernel,
        sub_stride,
        sub_n_stages,
        n_mels,
        dec_n_layers,
        dec_d_model,
        dec_n_heads,
        dec_n_kv_heads,
        dec_head_dim,
        dec_d_ff,
        dec_rms_eps,
        dec_rope_theta,
        vocab_size,
        gen_max_length,
        eos_id,
        unk_id,
        prompt_prefix_ids,
        prompt_languages,
        prompt_language_ids,
        prompt_auto_language_id,
        prompt_styles,
        prompt_style_ids,
        prompt_default_style,
        no_space_languages,
        chunk_max_audio_clip_s,
        chunk_overlap_s,
        chunk_energy_window,
        ctc_layer,
        ctc_n_classes,
        ctc_blank_id,
        wbh_layer,
        wbh_hidden,
        wbh_kernel,
        wbh_dilations,
        wbh_mel_kernel,
        wbh_gn_eps,
        ts_sub_factor,
        ts_window_frames,
        ts_penalty,
        ts_min_duration,
        fe_sample_rate,
        fe_n_fft,
        fe_win_length,
        fe_hop_length,
        fe_pre_emphasis,
        fe_f_min,
        fe_f_max,
    })
}

// ===========================================================================
// Long-form energy chunker (port of longform.cpp)
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChunkSpan {
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, Copy)]
struct ChunkerParams {
    sample_rate: usize,
    max_audio_clip_s: f32,
    overlap_s: f32,
    energy_window: usize,
}

fn py_round(v: f64) -> usize {
    v.round_ties_even().max(0.0) as usize
}

fn fits_single_pass(n_samples: usize, p: &ChunkerParams) -> bool {
    let duration_s = n_samples as f64 / p.sample_rate as f64;
    let threshold = (p.max_audio_clip_s as f64 - p.overlap_s as f64).max(0.0);
    duration_s <= threshold
}

fn find_split_point_energy(pcm: &[f32], start_idx: usize, end_idx: usize, window: usize) -> usize {
    let seg_len = end_idx - start_idx;
    if seg_len <= window {
        return (start_idx + end_idx) / 2;
    }
    let mut min_energy = f32::INFINITY;
    let mut quietest_idx = start_idx;
    let upper = seg_len - window;
    let mut i = 0;
    while i < upper {
        let w = &pcm[start_idx + i..start_idx + i + window];
        let mut acc = 0.0f64;
        for &s in w {
            acc += (s * s) as f64;
        }
        let mean = (acc / window as f64) as f32;
        let energy = mean.sqrt();
        if energy < min_energy {
            min_energy = energy;
            quietest_idx = start_idx + i;
        }
        i += window;
    }
    quietest_idx
}

fn split_audio_chunks_energy(pcm: &[f32], p: &ChunkerParams) -> Vec<ChunkSpan> {
    let total = pcm.len();
    let chunk_size = py_round(p.max_audio_clip_s as f64 * p.sample_rate as f64).max(1);
    let context = py_round(p.overlap_s as f64 * p.sample_rate as f64).max(1);
    let window = p.energy_window.max(1);
    if total <= chunk_size {
        return if total > 0 { vec![ChunkSpan { start: 0, end: total }] } else { Vec::new() };
    }
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < total {
        if idx + chunk_size >= total {
            out.push(ChunkSpan { start: idx, end: total });
            break;
        }
        let search_start = if chunk_size > context { idx + chunk_size - context } else { idx };
        let search_end = (idx + chunk_size).min(total);
        let mut split = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_split_point_energy(pcm, search_start, search_end, window)
        };
        split = split.min(total).max(idx + 1);
        out.push(ChunkSpan { start: idx, end: split });
        idx = split;
    }
    out.retain(|c| c.end > c.start);
    out
}

// ===========================================================================
// Alignment & word boundaries (port of align.cpp)
// ===========================================================================

#[derive(Debug, Clone)]
struct CtcWord {
    text: String,
    labels: Vec<i32>,
}

#[derive(Debug, Clone, Copy)]
struct AlignParams {
    subsampling_factor: usize,
    window_frames: usize,
    penalty: f64,
    min_duration_frames: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AlignedWord {
    text: String,
    start_frame: usize,
    end_frame: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CtcSpan {
    label: i32,
    start: usize,
    end: usize,
}

fn log_softmax_row(row: &[f32]) -> (f32, f32) {
    let mut m = f32::NEG_INFINITY;
    for &v in row {
        if v > m {
            m = v;
        }
    }
    let mut sum = 0.0f32;
    for &v in row {
        let d = v - m;
        if d >= -104.0 {
            sum += d.exp();
        }
    }
    (m, sum.ln())
}

fn log_sigmoid_f32(x: f32) -> f32 {
    let lo = x.min(0.0);
    lo - (-x.abs()).exp().ln_1p()
}

fn forced_align(
    logp: impl Fn(usize, usize) -> f32,
    t_frames: usize,
    n_classes: usize,
    targets: &[i32],
    blank: i32,
) -> Option<Vec<i32>> {
    let l = targets.len();
    if t_frames == 0 || l == 0 || blank < 0 || (blank as usize) >= n_classes {
        return None;
    }
    for &tgt in targets {
        if tgt < 0 || (tgt as usize) >= n_classes || tgt == blank {
            return None;
        }
    }
    let mut r = 0usize;
    for i in 1..l {
        if targets[i] == targets[i - 1] {
            r += 1;
        }
    }
    if t_frames < l + r {
        return None;
    }

    let s = 2 * l + 1;
    let label = |i: usize| -> i32 { if i % 2 == 0 { blank } else { targets[i / 2] } };

    let mut alphas = vec![f32::NEG_INFINITY; 2 * s];
    let mut back = vec![-1i8; t_frames * s];

    let mut start = if t_frames - (l + r) > 0 { 0 } else { 1 };
    let mut end = if s == 1 { 1 } else { 2 };
    for i in start..end {
        alphas[i] = logp(0, label(i) as usize);
    }
    for t in 1..t_frames {
        if t_frames - t <= l + r {
            if (start % 2 == 1) && start / 2 + 1 < l && targets[start / 2] != targets[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if t <= l + r {
            if (end % 2 == 0) && end < 2 * l && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        if start >= s || end > s {
            return None;
        }
        let cur_off = (t % 2) * s;
        let prev_off = ((t - 1) % 2) * s;
        for v in &mut alphas[cur_off..cur_off + s] {
            *v = f32::NEG_INFINITY;
        }
        let mut startloop = start;
        if start == 0 {
            alphas[cur_off] = alphas[prev_off] + logp(t, blank as usize);
            back[t * s] = 0;
            startloop += 1;
        }
        for i in startloop..end {
            let x0 = alphas[prev_off + i];
            let x1 = alphas[prev_off + i - 1];
            let x2 = if i % 2 != 0 && i != 1 && targets[i / 2] != targets[i / 2 - 1] {
                alphas[prev_off + i - 2]
            } else {
                f32::NEG_INFINITY
            };
            let (res, step) = if x2 > x1 && x2 > x0 {
                (x2, 2i8)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1i8)
            } else {
                (x0, 0i8)
            };
            alphas[cur_off + i] = res + logp(t, label(i) as usize);
            back[t * s + i] = step;
        }
    }

    let last_off = ((t_frames - 1) % 2) * s;
    let mut ltr: isize = if alphas[last_off + s - 1] > alphas[last_off + s - 2] {
        (s - 1) as isize
    } else {
        (s - 2) as isize
    };
    let mut path = vec![0i32; t_frames];
    for t in (0..t_frames).rev() {
        if ltr < 0 || (ltr as usize) >= s {
            return None;
        }
        let u = ltr as usize;
        path[t] = label(u);
        ltr -= back[t * s + u] as isize;
    }
    Some(path)
}

fn merge_tokens(path: &[i32], blank: i32) -> Vec<CtcSpan> {
    let mut spans = Vec::new();
    let mut t = 0usize;
    while t < path.len() {
        let s = t;
        while t < path.len() && path[t] == path[s] {
            t += 1;
        }
        if path[s] != blank {
            spans.push(CtcSpan { label: path[s], start: s, end: t });
        }
    }
    spans
}

fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(usize, usize)],
    window: usize,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let n_positions = start_scores.len() as isize;
    let n_boundaries = 2 * anchors.len();
    let mut back_start = vec![0isize; n_boundaries];
    let mut back_index: Vec<Vec<usize>> = vec![Vec::new(); n_boundaries];

    let mut previous_start = 0isize;
    let mut first = true;
    let mut previous_values: Vec<f64> = Vec::new();
    let mut previous_best: Vec<f64> = Vec::new();
    let mut previous_best_index: Vec<usize> = Vec::new();

    for boundary in 0..n_boundaries {
        let a = anchors[boundary / 2];
        let anchor = if boundary % 2 == 0 { a.0 } else { a.1 } as isize;
        let low = (anchor - window as isize).max(0);
        let high = (anchor + window as isize).min(n_positions - 1);
        if low > high {
            return None;
        }
        let len = (high - low + 1) as usize;
        let scores = if boundary % 2 == 0 { start_scores } else { end_scores };

        let mut values = vec![0.0f64; len];
        for k in 0..len {
            let pos = low + k as isize;
            let dist = (pos - anchor).abs() as f64;
            values[k] = scores[pos as usize] - (penalty * dist);
        }
        if !first {
            let gap = if boundary % 2 == 1 { min_duration as isize } else { 0 };
            let prev_last = previous_start + previous_values.len() as isize - 1;
            let mut idx = vec![0usize; len];
            for k in 0..len {
                let pos = low + k as isize;
                let latest = (pos - gap).min(prev_last) - previous_start;
                if latest >= 0 {
                    let li = latest as usize;
                    let best = previous_best[li];
                    values[k] = if best > K_UNREACHABLE / 2.0 { values[k] + best } else { K_UNREACHABLE };
                    idx[k] = previous_best_index[li];
                } else {
                    values[k] = K_UNREACHABLE;
                    idx[k] = 0;
                }
            }
            back_start[boundary] = previous_start;
            back_index[boundary] = idx;
        }
        let vmax = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if vmax < K_UNREACHABLE / 2.0 {
            return None;
        }
        previous_start = low;
        previous_values = values;
        first = false;

        previous_best.resize(len, 0.0);
        previous_best_index.resize(len, 0);
        let mut run = previous_values[0];
        let mut run_idx = 0usize;
        for k in 0..len {
            if previous_values[k] >= run {
                run = previous_values[k];
                run_idx = k;
            }
            previous_best[k] = run;
            previous_best_index[k] = run_idx;
        }
    }

    let mut arg = 0usize;
    for k in 1..previous_values.len() {
        if previous_values[k] > previous_values[arg] {
            arg = k;
        }
    }
    let mut path = vec![0usize; n_boundaries];
    let mut position = previous_start + arg as isize;
    let mut window_start = previous_start;
    path[n_boundaries - 1] = position as usize;
    for boundary in (1..n_boundaries).rev() {
        let st = back_start[boundary];
        let off = (position - window_start) as usize;
        position = st + back_index[boundary][off] as isize;
        window_start = st;
        path[boundary - 1] = position as usize;
    }
    let mut out = Vec::with_capacity(anchors.len());
    for w in 0..anchors.len() {
        out.push((path[2 * w], path[2 * w + 1]));
    }
    Some(out)
}

fn align_row(
    words: &[CtcWord],
    label_error: bool,
    ctc_logits: &[f32],
    n_ctc_frames_total: usize,
    n_classes: usize,
    blank_id: i32,
    wbh_logits: &[f32],
    n_mel_valid: usize,
    params: &AlignParams,
) -> Vec<AlignedWord> {
    if label_error || params.subsampling_factor == 0 || n_mel_valid == 0 {
        return Vec::new();
    }
    let mut labels = Vec::new();
    for w in words {
        labels.extend_from_slice(&w.labels);
    }
    let l = labels.len();
    if l == 0 {
        return Vec::new();
    }
    let n_frames = (n_mel_valid + params.subsampling_factor - 1) / params.subsampling_factor;
    if n_frames > n_ctc_frames_total || n_classes == 0 {
        return Vec::new();
    }

    let mut stats = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let row = &ctc_logits[t * n_classes..(t + 1) * n_classes];
        stats.push(log_softmax_row(row));
    }
    let logp = |t: usize, c: usize| -> f32 {
        let (m, lsum) = stats[t];
        (ctc_logits[t * n_classes + c] - m) - lsum
    };

    let Some(path) = forced_align(logp, n_frames, n_classes, &labels, blank_id) else {
        return Vec::new();
    };
    let spans = merge_tokens(&path, blank_id);

    let mut timed = Vec::new();
    let mut anchors = Vec::new();
    let mut next_span = 0usize;
    for w in words {
        if w.labels.is_empty() {
            continue;
        }
        if next_span + w.labels.len() > spans.len() {
            return Vec::new();
        }
        let first = spans[next_span];
        let last = spans[next_span + w.labels.len() - 1];
        next_span += w.labels.len();
        timed.push(w);
        anchors.push((first.start * params.subsampling_factor, last.end * params.subsampling_factor));
    }

    let mut start_scores = Vec::with_capacity(n_mel_valid + 1);
    let mut end_scores = Vec::with_capacity(n_mel_valid + 1);
    for f in 0..n_mel_valid {
        start_scores.push(log_sigmoid_f32(wbh_logits[2 * f]) as f64);
        end_scores.push(log_sigmoid_f32(wbh_logits[2 * f + 1]) as f64);
    }
    start_scores.push(*start_scores.last().unwrap());
    end_scores.push(*end_scores.last().unwrap());

    let Some(bounds) = place_word_boundaries(
        &start_scores,
        &end_scores,
        &anchors,
        params.window_frames,
        params.penalty,
        params.min_duration_frames,
    ) else {
        return Vec::new();
    };

    timed
        .into_iter()
        .zip(bounds)
        .map(|(w, (s, e))| AlignedWord {
            text: w.text.clone(),
            start_frame: s,
            end_frame: e,
        })
        .collect()
}

// ===========================================================================
// TextProcessor (port of text.cpp)
// ===========================================================================

fn is_no_space_language(lang: &str) -> bool {
    lang == "zh" || lang == "ja"
}

fn is_cjk_or_kana(c: char) -> bool {
    let cp = c as u32;
    (0x3040..=0x309F).contains(&cp)
        || (0x30A0..=0x30FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2FA1F).contains(&cp)
}

fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for c in text.chars() {
        if c.is_alphabetic() {
            letters += 1;
            if is_cjk_or_kana(c) {
                cjk += 1;
            }
        }
    }
    2 * cjk > letters
}

fn normalize_ctc_text(text: &str, keep_spaces: bool, language: &str) -> String {
    let keep_spaces = keep_spaces && !is_no_space_language(language);
    let chars_in: Vec<char> = text.chars().collect();
    let n = chars_in.len();
    let mut out = String::with_capacity(text.len());
    let mut last_sp = false;
    for i in 0..n {
        let c = chars_in[i];
        if c.is_whitespace() {
            if keep_spaces && !out.is_empty() && !last_sp {
                out.push(' ');
                last_sp = true;
            }
            continue;
        }
        last_sp = false;
        if c.is_control() {
            continue;
        }
        if !c.is_alphanumeric() {
            let between_digits = i > 0 && i + 1 < n && chars_in[i - 1].is_numeric() && chars_in[i + 1].is_numeric();
            if (c == '.' || c == '\u{066B}') && (between_digits || !keep_spaces) {
                out.push('.');
            }
            continue;
        }
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    let trimmed = out.trim().to_string();
    if !keep_spaces {
        trimmed.replace(' ', "")
    } else {
        trimmed
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct BpeMerge {
    rank: i32,
    pos: usize,
    new_id: i32,
}

impl Ord for BpeMerge {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap on (rank, pos)
        other.rank.cmp(&self.rank).then_with(|| other.pos.cmp(&self.pos))
    }
}
impl PartialOrd for BpeMerge {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// SentencePiece-style BPE (`▁` word marker, byte fallback) over a token table.
struct Bpe {
    char_to_id: HashMap<char, i32>,
    byte_id: [i32; 256],
    merges: HashMap<(i32, i32), (i32, i32)>, // (left, right) -> (rank, new_id)
    unk_id: i32,
}

impl Bpe {
    fn new<T: AsRef<str>, M: AsRef<str>>(tokens: &[T], merge_lines: &[M], unk_id: i32) -> Bpe {
        let mut piece_to_id: HashMap<&str, i32> = HashMap::with_capacity(tokens.len());
        let mut char_to_id: HashMap<char, i32> = HashMap::new();
        let mut byte_id = [-1i32; 256];
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as i32;
            let tok = tok.as_ref();
            piece_to_id.entry(tok).or_insert(id);
            let mut it = tok.chars();
            if let (Some(ch), None) = (it.next(), it.next()) {
                char_to_id.entry(ch).or_insert(id);
            }
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_id[b as usize] = id;
                }
            }
        }
        let mut merges = HashMap::new();
        for (rank, line) in merge_lines.iter().enumerate() {
            if let Some((a, b)) = line.as_ref().split_once(' ') {
                let merged = format!("{a}{b}");
                if let (Some(&la), Some(&rb), Some(&nid)) =
                    (piece_to_id.get(a), piece_to_id.get(b), piece_to_id.get(merged.as_str()))
                {
                    merges.entry((la, rb)).or_insert((rank as i32, nid));
                }
            }
        }
        Bpe { char_to_id, byte_id, merges, unk_id }
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut norm = String::with_capacity(text.len() + 4);
        norm.push_str(SP_SPACE);
        for ch in text.chars() {
            if ch == ' ' {
                norm.push_str(SP_SPACE);
            } else {
                norm.push(ch);
            }
        }
        #[derive(Clone, Copy)]
        struct Sym {
            c: i32,
            prev: isize,
            next: isize,
            alive: bool,
        }
        let mut syms: Vec<Sym> = Vec::with_capacity(norm.len());
        for ch in norm.chars() {
            if let Some(&id) = self.char_to_id.get(&ch) {
                let n = syms.len() as isize;
                if let Some(last) = syms.last_mut() {
                    last.next = n;
                }
                syms.push(Sym { c: id, prev: n - 1, next: -1, alive: true });
            } else {
                let mut buf = [0u8; 4];
                let bs = ch.encode_utf8(&mut buf).as_bytes();
                if bs.iter().all(|&b| self.byte_id[b as usize] >= 0) {
                    for &b in bs {
                        let n = syms.len() as isize;
                        if let Some(last) = syms.last_mut() {
                            last.next = n;
                        }
                        syms.push(Sym { c: self.byte_id[b as usize], prev: n - 1, next: -1, alive: true });
                    }
                } else {
                    let n = syms.len() as isize;
                    if let Some(last) = syms.last_mut() {
                        last.next = n;
                    }
                    syms.push(Sym { c: self.unk_id, prev: n - 1, next: -1, alive: true });
                }
            }
        }
        let mut heap = BinaryHeap::new();
        for i in 0..syms.len().saturating_sub(1) {
            if let Some(&(rank, new_id)) = self.merges.get(&(syms[i].c, syms[i + 1].c)) {
                heap.push(BpeMerge { rank, pos: i, new_id });
            }
        }
        while let Some(top) = heap.pop() {
            if !syms[top.pos].alive || syms[top.pos].next < 0 {
                continue;
            }
            let next_pos = syms[top.pos].next as usize;
            let Some(&(_, new_id)) = self.merges.get(&(syms[top.pos].c, syms[next_pos].c)) else {
                continue;
            };
            if new_id != top.new_id {
                continue;
            }
            syms[top.pos].c = new_id;
            let after = syms[next_pos].next;
            syms[top.pos].next = after;
            syms[next_pos].alive = false;
            if after >= 0 {
                syms[after as usize].prev = top.pos as isize;
            }
            let prev = syms[top.pos].prev;
            if prev >= 0 {
                if let Some(&(rank, nid)) = self.merges.get(&(syms[prev as usize].c, syms[top.pos].c)) {
                    heap.push(BpeMerge { rank, pos: prev as usize, new_id: nid });
                }
            }
            if after >= 0 {
                if let Some(&(rank, nid)) = self.merges.get(&(syms[top.pos].c, syms[after as usize].c)) {
                    heap.push(BpeMerge { rank, pos: top.pos, new_id: nid });
                }
            }
        }
        syms.into_iter().filter(|s| s.alive).map(|s| s.c).collect()
    }
}

struct TextProcessor {
    tokens: Vec<String>,
    token_type: Vec<i32>,
    token_to_label: Vec<i32>,
    bpe: Bpe,
    /// The word timestamp head's own tokenizer (`alignment_tokenizer/`): its ids are the CTC
    /// labels. Absent in older GGUFs, which map main-tokenizer pieces through `token_to_label`.
    align: Option<Bpe>,
    align_blank: i32,
}

impl TextProcessor {
    fn load(g: &GgufFile) -> Result<Self, SessionError> {
        let tokens = req_strs(g, "tokenizer.ggml.tokens")?;
        let token_type = req_i32s(g, "tokenizer.ggml.token_type")?;
        let token_to_label = req_i32s(g, "stt.cohere_v2.ctc.token_to_label")?;
        let unk_id = req_i32_token(g, "tokenizer.ggml.unknown_token_id")?;
        let merge_lines = g.get_string_array("tokenizer.ggml.merges").unwrap_or_default();
        let bpe = Bpe::new(&tokens, &merge_lines, unk_id);
        let align = match g.get_string_array("stt.cohere_v2.ctc.align.tokens") {
            Some(toks) => {
                let merges = g.get_string_array("stt.cohere_v2.ctc.align.merges").unwrap_or_default();
                let unk = toks.iter().position(|t| *t == "<unk>").unwrap_or(0) as i32;
                Some(Bpe::new(&toks, &merges, unk))
            }
            None => None,
        };
        let align_blank = g.get_u32("stt.cohere_v2.ctc.blank_id").map(|v| v as i32).unwrap_or(-1);
        Ok(TextProcessor { tokens, token_type, token_to_label, bpe, align, align_blank })
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        self.bpe.encode(text)
    }

    fn is_special(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.token_type.len() {
            return true;
        }
        // 3 = control, 4 = user_defined (added special)
        let ty = self.token_type[id as usize];
        ty == 3 || ty == 4
    }

    fn run_decoder(&self, ids: &[i32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id < 0 || (id as usize) >= self.tokens.len() {
                continue;
            }
            if skip_special && self.is_special(id) {
                continue;
            }
            let piece = &self.tokens[id as usize];
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            let replaced = piece.replace(SP_SPACE, " ");
            bytes.extend_from_slice(replaced.as_bytes());
        }
        let mut s = String::from_utf8_lossy(&bytes).into_owned();
        if s.starts_with(' ') {
            s.remove(0);
        }
        s
    }

    fn decode(&self, ids: &[i32]) -> String {
        self.run_decoder(ids, true).trim().to_string()
    }

    fn tokens_to_string(&self, ids: &[i32]) -> String {
        self.run_decoder(ids, false)
    }

    fn map_to_ctc_labels(&self, text: &str, language: &str) -> (Vec<CtcWord>, bool) {
        let ids = self.encode(text);
        let no_space = is_no_space_language(language);
        let mut groups: Vec<Vec<i32>> = Vec::new();
        for id in ids {
            let starts_word = self
                .tokens
                .get(id as usize)
                .map(|s| s.starts_with(SP_SPACE))
                .unwrap_or(false);
            if !no_space && !groups.is_empty() && !starts_word {
                groups.last_mut().unwrap().push(id);
            } else {
                groups.push(vec![id]);
            }
        }
        let mut words = Vec::with_capacity(groups.len());
        let mut label_error = false;
        for g in groups {
            let wtext = self.tokens_to_string(&g);
            let norm = normalize_ctc_text(&wtext, true, language);
            let mut labels = Vec::new();
            if let Some(align) = &self.align {
                // The head's own tokenizer: its ids are the labels (the bare word start is the blank).
                labels.extend(align.encode(&norm).into_iter().filter(|&id| id != self.align_blank));
            } else if !norm.is_empty() {
                for id in self.encode(&norm) {
                    let lbl = self.token_to_label.get(id as usize).copied().unwrap_or(K_LABEL_MISSING);
                    if lbl >= 0 {
                        labels.push(lbl);
                    } else if lbl == K_LABEL_MISSING {
                        label_error = true;
                    }
                }
            }
            words.push(CtcWord { text: wtext, labels });
        }
        (words, label_error)
    }
}

// ===========================================================================
// Weights & Tensor helpers
// ===========================================================================

fn load_1d<B: Backend>(g: &GgufFile, name: &str, len: usize, dev: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let v = g.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!("cohere_v2: {name} len {} != {len}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, [len]), dev))
}

fn load_linear_t<B: Backend>(g: &GgufFile, name: &str, in_dim: usize, out_dim: usize, dev: &B::Device) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(g, name, None, in_dim, out_dim, dev)
}

fn load_conv2d<B: Backend>(g: &GgufFile, name: &str, shape: [usize; 4], dev: &B::Device) -> Result<Tensor<B, 4>, SessionError> {
    let v = g.load_f32(name)?;
    let expected: usize = shape.iter().product();
    if v.len() != expected {
        return Err(SessionError::Other(format!("cohere_v2: {name} len {} != {expected}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, shape), dev))
}

fn load_conv1d<B: Backend>(g: &GgufFile, name: &str, shape: [usize; 3], dev: &B::Device) -> Result<Tensor<B, 3>, SessionError> {
    let v = g.load_f32(name)?;
    let expected: usize = shape.iter().product();
    if v.len() != expected {
        return Err(SessionError::Other(format!("cohere_v2: {name} len {} != {expected}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, shape), dev))
}

struct PreEncodeV2<B: Backend> {
    conv0_w: Tensor<B, 4>,
    conv0_b: Tensor<B, 1>,
    dw_w: Vec<Tensor<B, 4>>,
    dw_b: Vec<Tensor<B, 1>>,
    pw_w: Vec<Tensor<B, 4>>,
    pw_b: Vec<Tensor<B, 1>>,
    out: crate::fast_linear::FastLinear<B>,
}

struct EncBlockV2<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    ff1_gate: crate::fast_linear::FastLinear<B>,
    ff1_up: crate::fast_linear::FastLinear<B>,
    ff1_down: crate::fast_linear::FastLinear<B>,

    norm_attn_w: Tensor<B, 1>,
    attn_q: crate::fast_linear::FastLinear<B>,
    attn_k: crate::fast_linear::FastLinear<B>,
    attn_v: crate::fast_linear::FastLinear<B>,
    attn_out: crate::fast_linear::FastLinear<B>,
    attn_q_norm: Tensor<B, 1>,
    attn_k_norm: Tensor<B, 1>,

    norm_conv_w: Tensor<B, 1>,
    conv_pw1: crate::fast_linear::FastLinear<B>,
    conv_dw_w: Tensor<B, 3>,
    conv_dw_b: Option<Tensor<B, 1>>,
    conv_bn_alpha: Tensor<B, 3>,
    conv_bn_beta: Tensor<B, 3>,
    conv_pw2: crate::fast_linear::FastLinear<B>,

    norm_ff2_w: Tensor<B, 1>,
    ff2_gate: crate::fast_linear::FastLinear<B>,
    ff2_up: crate::fast_linear::FastLinear<B>,
    ff2_down: crate::fast_linear::FastLinear<B>,
}

struct DecBlockV2<B: Backend> {
    norm_self_w: Tensor<B, 1>,
    self_q: crate::fast_linear::FastLinear<B>,
    self_k: crate::fast_linear::FastLinear<B>,
    self_v: crate::fast_linear::FastLinear<B>,
    self_o: crate::fast_linear::FastLinear<B>,
    self_q_norm: Tensor<B, 1>,
    self_k_norm: Tensor<B, 1>,

    norm_cross_w: Tensor<B, 1>,
    cross_q: crate::fast_linear::FastLinear<B>,
    cross_k: crate::fast_linear::FastLinear<B>,
    cross_v: crate::fast_linear::FastLinear<B>,
    cross_o: crate::fast_linear::FastLinear<B>,
    cross_q_norm: Tensor<B, 1>,
    cross_k_norm: Tensor<B, 1>,

    norm_ff_w: Tensor<B, 1>,
    ff_gate: crate::fast_linear::FastLinear<B>,
    ff_up: crate::fast_linear::FastLinear<B>,
    ff_down: crate::fast_linear::FastLinear<B>,
}

struct BoundaryBlockV2<B: Backend> {
    norm_w: Tensor<B, 1>,
    norm_b: Tensor<B, 1>,
    conv_w: Tensor<B, 3>,
    conv_b: Tensor<B, 1>,
    pw_w_t: FastLinear<B>,
    pw_b: Tensor<B, 1>,
}

/// Encoder-side weights live on `B`; decoder weights on `D` (the host backend
/// in practice, see [`crate::to_backend`]).
struct WeightsV2<B: Backend, D: Backend> {
    pre_encode: PreEncodeV2<B>,
    enc_blocks: Vec<EncBlockV2<B>>,
    enc_final_norm: Tensor<B, 1>,
    enc_dec_proj: crate::fast_linear::FastLinear<B>,
    dec_embed: Vec<half::f16>,                         // [V * D] in f16
    dec_embed_t: crate::fast_linear::FastLinear<D>,    // [D, V]
    dec_blocks: Vec<DecBlockV2<D>>,
    dec_final_norm: Tensor<D, 1>,

    ctc_w_t: FastLinear<B>,
    ctc_b: Tensor<B, 1>,
    wbh_enc_proj_w_t: FastLinear<B>,
    wbh_enc_proj_b: Tensor<B, 1>,
    wbh_subframe: Tensor<B, 2>, // [sub_factor, H]
    wbh_mel_proj_w: Tensor<B, 3>,
    wbh_mel_proj_b: Tensor<B, 1>,
    wbh_blocks: Vec<BoundaryBlockV2<B>>,
    wbh_cls_w_t: FastLinear<B>,
    wbh_cls_b: Tensor<B, 1>,
}

fn subsample_stage(l: usize, hp: &HParams) -> usize {
    let p = (hp.sub_kernel - 1) / 2;
    let n = l as isize + 2 * p as isize - hp.sub_kernel as isize;
    let s = hp.sub_stride as isize;
    let q = if n >= 0 { n / s } else { -((-n + s - 1) / s) };
    (q + 1).max(0) as usize
}

fn load_weights<B: Backend, D: Backend>(
    g: &GgufFile,
    hp: &HParams,
    dev: &B::Device,
    dec_dev: &D::Device,
) -> Result<WeightsV2<B, D>, SessionError> {
    let c = hp.sub_channels;
    let k = hp.sub_kernel;
    let d = hp.enc_d_model;
    let ff = hp.enc_d_ff;
    let hd = hp.enc_head_dim;
    let kc = hp.enc_conv_kernel;
    let dm = hp.dec_d_model;
    let qd = hp.dec_n_heads * hp.dec_head_dim;
    let kvd = hp.dec_n_kv_heads * hp.dec_head_dim;
    let dhd = hp.dec_head_dim;
    let dff = hp.dec_d_ff;
    let v = hp.vocab_size;
    let h = hp.wbh_hidden;

    let mut freq = hp.n_mels;
    for _ in 0..hp.sub_n_stages {
        freq = subsample_stage(freq, hp);
    }

    let n_rest = hp.sub_n_stages - 1;
    let mut dw_w = Vec::with_capacity(n_rest);
    let mut dw_b = Vec::with_capacity(n_rest);
    let mut pw_w = Vec::with_capacity(n_rest);
    let mut pw_b = Vec::with_capacity(n_rest);
    for s in 0..n_rest {
        let idw = 3 * (s + 1) - 1;
        let ipw = 3 * (s + 1);
        dw_w.push(load_conv2d(g, &format!("enc.pre_encode.conv.{idw}.weight"), [c, 1, k, k], dev)?);
        dw_b.push(load_1d(g, &format!("enc.pre_encode.conv.{idw}.bias"), c, dev)?);
        pw_w.push(load_conv2d(g, &format!("enc.pre_encode.conv.{ipw}.weight"), [c, c, 1, 1], dev)?);
        pw_b.push(load_1d(g, &format!("enc.pre_encode.conv.{ipw}.bias"), c, dev)?);
    }
    let pre_encode = PreEncodeV2 {
        conv0_w: load_conv2d(g, "enc.pre_encode.conv.0.weight", [c, 1, k, k], dev)?,
        conv0_b: load_1d(g, "enc.pre_encode.conv.0.bias", c, dev)?,
        dw_w,
        dw_b,
        pw_w,
        pw_b,
        out: crate::fast_linear::FastLinear::load(g, "enc.pre_encode.out.weight", Some("enc.pre_encode.out.bias"), c * freq, d, dev)?,
    };

    let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
    for i in 0..hp.enc_n_layers {
        let bn_w = g.load_f32(&format!("enc.blocks.{i}.conv.bn.weight"))?;
        let bn_b = g.load_f32(&format!("enc.blocks.{i}.conv.bn.bias"))?;
        let bn_rm = g.load_f32(&format!("enc.blocks.{i}.conv.bn.running_mean"))?;
        let bn_rv = g.load_f32(&format!("enc.blocks.{i}.conv.bn.running_var"))?;
        let mut alpha = Vec::with_capacity(d);
        let mut beta = Vec::with_capacity(d);
        for j in 0..d {
            let inv_std = 1.0 / (bn_rv[j] + hp.enc_bn_eps).sqrt();
            let a = bn_w[j] * inv_std;
            alpha.push(a);
            beta.push(bn_b[j] - bn_rm[j] * a);
        }
        let load_enc = |w_name: String, b_name: Option<String>, in_d: usize, out_d: usize| {
            crate::fast_linear::FastLinear::load(g, &w_name, b_name.as_deref(), in_d, out_d, dev)
        };
        enc_blocks.push(EncBlockV2 {
            norm_ff1_w: load_1d(g, &format!("enc.blocks.{i}.norm_ff1.weight"), d, dev)?,
            ff1_gate: load_enc(format!("enc.blocks.{i}.ff1.gate_proj.weight"), hp.enc_mlp_bias.then(|| format!("enc.blocks.{i}.ff1.gate_proj.bias")), d, ff)?,
            ff1_up: load_enc(format!("enc.blocks.{i}.ff1.up_proj.weight"), hp.enc_mlp_bias.then(|| format!("enc.blocks.{i}.ff1.up_proj.bias")), d, ff)?,
            ff1_down: load_enc(format!("enc.blocks.{i}.ff1.down_proj.weight"), hp.enc_mlp_bias.then(|| format!("enc.blocks.{i}.ff1.down_proj.bias")), ff, d)?,

            norm_attn_w: load_1d(g, &format!("enc.blocks.{i}.norm_attn.weight"), d, dev)?,
            attn_q: load_enc(format!("enc.blocks.{i}.attn.linear_q.weight"), None, d, d)?,
            attn_k: load_enc(format!("enc.blocks.{i}.attn.linear_k.weight"), None, d, d)?,
            attn_v: load_enc(format!("enc.blocks.{i}.attn.linear_v.weight"), None, d, d)?,
            attn_out: load_enc(format!("enc.blocks.{i}.attn.linear_out.weight"), hp.enc_attn_out_bias.then(|| format!("enc.blocks.{i}.attn.linear_out.bias")), d, d)?,
            attn_q_norm: load_1d(g, &format!("enc.blocks.{i}.attn.q_norm.weight"), hd, dev)?,
            attn_k_norm: load_1d(g, &format!("enc.blocks.{i}.attn.k_norm.weight"), hd, dev)?,

            norm_conv_w: load_1d(g, &format!("enc.blocks.{i}.norm_conv.weight"), d, dev)?,
            conv_pw1: load_enc(format!("enc.blocks.{i}.conv.pointwise1.weight"), hp.enc_conv_bias.then(|| format!("enc.blocks.{i}.conv.pointwise1.bias")), d, 2 * d)?,
            conv_dw_w: load_conv1d(g, &format!("enc.blocks.{i}.conv.depthwise.weight"), [d, 1, kc], dev)?,
            conv_dw_b: if hp.enc_conv_bias { Some(load_1d(g, &format!("enc.blocks.{i}.conv.depthwise.bias"), d, dev)?) } else { None },
            conv_bn_alpha: Tensor::from_data(TensorData::new(alpha, [1, d, 1]), dev),
            conv_bn_beta: Tensor::from_data(TensorData::new(beta, [1, d, 1]), dev),
            conv_pw2: load_enc(format!("enc.blocks.{i}.conv.pointwise2.weight"), hp.enc_conv_bias.then(|| format!("enc.blocks.{i}.conv.pointwise2.bias")), d, d)?,

            norm_ff2_w: load_1d(g, &format!("enc.blocks.{i}.norm_ff2.weight"), d, dev)?,
            ff2_gate: load_enc(format!("enc.blocks.{i}.ff2.gate_proj.weight"), hp.enc_mlp_bias.then(|| format!("enc.blocks.{i}.ff2.gate_proj.bias")), d, ff)?,
            ff2_up: load_enc(format!("enc.blocks.{i}.ff2.up_proj.weight"), hp.enc_mlp_bias.then(|| format!("enc.blocks.{i}.ff2.up_proj.bias")), d, ff)?,
            ff2_down: load_enc(format!("enc.blocks.{i}.ff2.down_proj.weight"), hp.enc_mlp_bias.then(|| format!("enc.blocks.{i}.ff2.down_proj.bias")), ff, d)?,
        });
    }

    let enc_final_norm = load_1d(g, "enc.final_norm.weight", d, dev)?;
    let enc_dec_proj = crate::fast_linear::FastLinear::load(g, "enc_dec_proj.weight", None, d, dm, dev)?;

    let dec_embed_t = crate::fast_linear::FastLinear::load(g, "dec.embed.token.weight", None, dm, v, dec_dev)?;
    let dec_embed: Vec<half::f16> = g
        .load_f32("dec.embed.token.weight")?
        .into_iter()
        .map(half::f16::from_f32)
        .collect();

    let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
    for i in 0..hp.dec_n_layers {
        dec_blocks.push(DecBlockV2 {
            norm_self_w: load_1d(g, &format!("dec.blocks.{i}.norm_self.weight"), dm, dec_dev)?,
            self_q: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.self_attn.q.weight"), None, dm, qd, dec_dev)?,
            self_k: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.self_attn.k.weight"), None, dm, kvd, dec_dev)?,
            self_v: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.self_attn.v.weight"), None, dm, kvd, dec_dev)?,
            self_o: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.self_attn.out.weight"), None, qd, dm, dec_dev)?,
            self_q_norm: load_1d(g, &format!("dec.blocks.{i}.self_attn.q_norm.weight"), dhd, dec_dev)?,
            self_k_norm: load_1d(g, &format!("dec.blocks.{i}.self_attn.k_norm.weight"), dhd, dec_dev)?,

            norm_cross_w: load_1d(g, &format!("dec.blocks.{i}.norm_cross.weight"), dm, dec_dev)?,
            cross_q: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.cross_attn.q.weight"), None, dm, qd, dec_dev)?,
            cross_k: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.cross_attn.k.weight"), None, dm, qd, dec_dev)?,
            cross_v: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.cross_attn.v.weight"), None, dm, qd, dec_dev)?,
            cross_o: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.cross_attn.out.weight"), None, qd, dm, dec_dev)?,
            cross_q_norm: load_1d(g, &format!("dec.blocks.{i}.cross_attn.q_norm.weight"), dhd, dec_dev)?,
            cross_k_norm: load_1d(g, &format!("dec.blocks.{i}.cross_attn.k_norm.weight"), dhd, dec_dev)?,

            norm_ff_w: load_1d(g, &format!("dec.blocks.{i}.norm_ff.weight"), dm, dec_dev)?,
            ff_gate: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.ffn.gate_proj.weight"), None, dm, dff, dec_dev)?,
            ff_up: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.ffn.up_proj.weight"), None, dm, dff, dec_dev)?,
            ff_down: crate::fast_linear::FastLinear::load(g, &format!("dec.blocks.{i}.ffn.down_proj.weight"), None, dff, dm, dec_dev)?,
        });
    }
    let dec_final_norm = load_1d(g, "dec.final_norm.weight", dm, dec_dev)?;

    let ctc_w_t = load_linear_t(g, "ts.ctc.weight", d, hp.ctc_n_classes, dev)?;
    let ctc_b = load_1d(g, "ts.ctc.bias", hp.ctc_n_classes, dev)?;
    let wbh_enc_proj_w_t = load_linear_t(g, "ts.boundary.enc_proj.weight", d, h, dev)?;
    let wbh_enc_proj_b = load_1d(g, "ts.boundary.enc_proj.bias", h, dev)?;
    let subf_v = g.load_f32("ts.boundary.subframe_emb")?;
    let wbh_subframe = Tensor::<B, 2>::from_data(TensorData::new(subf_v, [hp.sub_factor, h]), dev);
    let wbh_mel_proj_w = load_conv1d(g, "ts.boundary.mel_proj.weight", [h, hp.n_mels, hp.wbh_mel_kernel], dev)?;
    let wbh_mel_proj_b = load_1d(g, "ts.boundary.mel_proj.bias", h, dev)?;
    let mut wbh_blocks = Vec::with_capacity(hp.wbh_dilations.len());
    for i in 0..hp.wbh_dilations.len() {
        wbh_blocks.push(BoundaryBlockV2 {
            norm_w: load_1d(g, &format!("ts.boundary.blocks.{i}.norm.weight"), h, dev)?,
            norm_b: load_1d(g, &format!("ts.boundary.blocks.{i}.norm.bias"), h, dev)?,
            conv_w: load_conv1d(g, &format!("ts.boundary.blocks.{i}.conv.weight"), [h, h, hp.wbh_kernel], dev)?,
            conv_b: load_1d(g, &format!("ts.boundary.blocks.{i}.conv.bias"), h, dev)?,
            pw_w_t: load_linear_t(g, &format!("ts.boundary.blocks.{i}.pw.weight"), h, h, dev)?,
            pw_b: load_1d(g, &format!("ts.boundary.blocks.{i}.pw.bias"), h, dev)?,
        });
    }
    let wbh_cls_w_t = load_linear_t(g, "ts.boundary.classifier.weight", h, 2, dev)?;
    let wbh_cls_b = load_1d(g, "ts.boundary.classifier.bias", 2, dev)?;

    Ok(WeightsV2 {
        pre_encode,
        enc_blocks,
        enc_final_norm,
        enc_dec_proj,
        dec_embed,
        dec_embed_t,
        dec_blocks,
        dec_final_norm,
        ctc_w_t,
        ctc_b,
        wbh_enc_proj_w_t,
        wbh_enc_proj_b,
        wbh_subframe,
        wbh_mel_proj_w,
        wbh_mel_proj_b,
        wbh_blocks,
        wbh_cls_w_t,
        wbh_cls_b,
    })
}

// ===========================================================================
// Math helpers (RMSNorm, NEOX RoPE, SwiGLU, GroupNorm(1))
// ===========================================================================

fn rms_norm_2d<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::rms_norm_gpu(&x, w, eps) {
        return y;
    }
    let ms = x.clone().powf_scalar(2.0).mean_dim(1);
    (x / (ms + eps).sqrt()) * w.clone().unsqueeze::<2>()
}

fn rms_norm_3d<B: Backend>(x: Tensor<B, 3>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 3> {
    let ms = x.clone().powf_scalar(2.0).mean_dim(2);
    (x / (ms + eps).sqrt()) * w.clone().unsqueeze::<2>().unsqueeze::<3>()
}

fn linear_opt<B: Backend>(x: Tensor<B, 2>, w: &FastLinear<B>, b: Option<&Tensor<B, 1>>) -> Tensor<B, 2> {
    let y = w.forward(x);
    match b {
        Some(bias) => y + bias.clone().unsqueeze::<2>(),
        None => y,
    }
}

fn rope_tables(theta: f32, d: usize, pos0: usize, n_pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = d / 2;
    let mut inv_freq = vec![0.0f32; half];
    for i in 0..half {
        let e = (2 * i) as f32 / d as f32;
        let p = (theta as f64).powf(e as f64) as f32;
        inv_freq[i] = 1.0 / p;
    }
    let mut cos_out = vec![0.0f32; n_pos * d];
    let mut sin_out = vec![0.0f32; n_pos * d];
    for t in 0..n_pos {
        let pos = (pos0 + t) as f32;
        for i in 0..half {
            let f = (pos * inv_freq[i]) as f64;
            let cv = f.cos() as f32;
            let sv = f.sin() as f32;
            cos_out[t * d + i] = cv;
            cos_out[t * d + i + half] = cv;
            sin_out[t * d + i] = sv;
            sin_out[t * d + i + half] = sv;
        }
    }
    (cos_out, sin_out)
}

/// Apply NEOX RoPE to x [H, T, hd] with cos/sin [1, T, hd].
fn apply_rope<B: Backend>(x: Tensor<B, 3>, cos: &Tensor<B, 3>, sin: &Tensor<B, 3>) -> Tensor<B, 3> {
    let [h, t, hd] = x.dims();
    let half = hd / 2;
    let x1 = x.clone().slice([0..h, 0..t, 0..half]);
    let x2 = x.clone().slice([0..h, 0..t, half..hd]);
    let rot = Tensor::cat(vec![x2.neg(), x1], 2);
    x * cos.clone() + rot * sin.clone()
}

fn group_norm_1<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    // x is [L, H], normalize over all L*H elements
    let mean = x.clone().mean();
    let centered = x - mean.unsqueeze::<2>();
    let var = centered.clone().powf_scalar(2.0).mean();
    let norm = centered / (var + eps).sqrt().unsqueeze::<2>();
    norm * w.clone().unsqueeze::<2>() + b.clone().unsqueeze::<2>()
}

// ===========================================================================
// Encoder + CTC & Boundary Heads
// ===========================================================================

struct EncoderOut<B: Backend> {
    enc_dec_valid: Tensor<B, 2>, // [T_valid, D]
    ctc_logits: Option<Vec<f32>>, // [T_full, n_classes]
    wbh_logits: Option<Vec<f32>>, // [L, 2]
    t_full: usize,
}

fn run_encoder<B: Backend, D: Backend>(
    w: &WeightsV2<B, D>,
    hp: &HParams,
    mel: &[f32],
    n_frames: usize,
    n_valid: usize,
    want_heads: bool,
    dev: &B::Device,
) -> EncoderOut<B> {
    transcribe_core::timing::encode(|| {
        // mel is [n_mels, n_frames]; transpose to [1, 1, n_frames, n_mels]
        let mut mel_t = vec![0.0f32; n_frames * hp.n_mels];
        for m in 0..hp.n_mels {
            for t in 0..n_frames {
                mel_t[t * hp.n_mels + m] = mel[m * n_frames + t];
            }
        }
        let mut x = Tensor::<B, 4>::from_data(TensorData::new(mel_t, [1, 1, n_frames, hp.n_mels]), dev);
        let pad = (hp.sub_kernel - 1) / 2;
        let s = hp.sub_stride;
        let c = hp.sub_channels;

        let mask_time = |t_tensor: Tensor<B, 4>, t_full: usize, t_valid: usize| -> Tensor<B, 4> {
            if t_valid >= t_full {
                return t_tensor;
            }
            let mut m = vec![0.0f32; t_full];
            for v in &mut m[..t_valid] {
                *v = 1.0;
            }
            let mt = Tensor::<B, 4>::from_data(TensorData::new(m, [1, 1, t_full, 1]), dev);
            t_tensor * mt
        };

        let mut t_full = n_frames;
        let mut t_valid = n_valid;
        x = conv2d(x, w.pre_encode.conv0_w.clone(), Some(w.pre_encode.conv0_b.clone()), ConvOptions::new([s, s], [pad, pad], [1, 1], 1));
        t_full = subsample_stage(t_full, hp);
        t_valid = subsample_stage(t_valid, hp);
        x = silu(mask_time(x, t_full, t_valid));

        for st in 0..(hp.sub_n_stages - 1) {
            x = conv2d(x, w.pre_encode.dw_w[st].clone(), Some(w.pre_encode.dw_b[st].clone()), ConvOptions::new([s, s], [pad, pad], [1, 1], c));
            t_full = subsample_stage(t_full, hp);
            t_valid = subsample_stage(t_valid, hp);
            x = mask_time(x, t_full, t_valid);
            x = conv2d(x, w.pre_encode.pw_w[st].clone(), Some(w.pre_encode.pw_b[st].clone()), ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
            x = silu(mask_time(x, t_full, t_valid));
        }

        let [_, ch, t_out, f_out] = x.dims();
        let mut x = x.squeeze::<3>(0).swap_dims(0, 1).reshape([t_out, ch * f_out]);
        x = w.pre_encode.out.forward(x);

        let (cos_v, sin_v) = rope_tables(hp.enc_rope_theta, hp.enc_head_dim, 0, t_full);
        let cos = Tensor::<B, 3>::from_data(TensorData::new(cos_v, [1, t_full, hp.enc_head_dim]), dev);
        let sin = Tensor::<B, 3>::from_data(TensorData::new(sin_v, [1, t_full, hp.enc_head_dim]), dev);

        let attn_mask = if t_valid < t_full {
            let mut m = vec![0.0f32; t_full * t_full];
            for q in 0..t_full {
                for k in t_valid..t_full {
                    m[q * t_full + k] = -1e9;
                }
            }
            Some(Tensor::<B, 3>::from_data(TensorData::new(m, [1, t_full, t_full]), dev))
        } else {
            None
        };
        let conv_mask = if t_valid < t_full {
            let mut m = vec![0.0f32; t_full];
            for v in &mut m[..t_valid] {
                *v = 1.0;
            }
            Some(Tensor::<B, 2>::from_data(TensorData::new(m, [t_full, 1]), dev))
        } else {
            None
        };

        let scale = (hp.enc_head_dim as f32).powf(-0.5);
        let d = hp.enc_d_model;
        let nh = hp.enc_n_heads;
        let hd = hp.enc_head_dim;
        let mut ctc_src: Option<Tensor<B, 2>> = None;
        let mut wbh_src: Option<Tensor<B, 2>> = None;

        for (il, b) in w.enc_blocks.iter().enumerate() {
            // 1. FF1 (SwiGLU)
            {
                let h = rms_norm_2d(x.clone(), &b.norm_ff1_w, hp.enc_rms_eps);
                let g = silu(b.ff1_gate.forward(h.clone()));
                let u = b.ff1_up.forward(h);
                let o = b.ff1_down.forward(g * u);
                x = x + o.mul_scalar(hp.enc_ffn_scale);
            }
            // 2. Attention (QK-RMSNorm + NEOX RoPE)
            {
                let h = rms_norm_2d(x.clone(), &b.norm_attn_w, hp.enc_rms_eps);
                let q = b.attn_q.forward(h.clone()).reshape([t_full, nh, hd]).swap_dims(0, 1);
                let k = b.attn_k.forward(h.clone()).reshape([t_full, nh, hd]).swap_dims(0, 1);
                let v = b.attn_v.forward(h).reshape([t_full, nh, hd]).swap_dims(0, 1);
                let q = apply_rope(rms_norm_3d(q, &b.attn_q_norm, hp.enc_rms_eps), &cos, &sin);
                let k = apply_rope(rms_norm_3d(k, &b.attn_k_norm, hp.enc_rms_eps), &cos, &sin);
                let mut scores = q.mm_scaled(k.swap_dims(1, 2), scale);
                if let Some(ref mask) = attn_mask {
                    scores = scores + mask.clone();
                }
                let out = softmax(scores, 2).mm(v).swap_dims(0, 1).reshape([t_full, d]);
                x = x + b.attn_out.forward(out);
            }
            // 3. Conv module
            {
                let h = rms_norm_2d(x.clone(), &b.norm_conv_w, hp.enc_rms_eps);
                let h = b.conv_pw1.forward(h);
                let ca = h.clone().slice([0..t_full, 0..d]);
                let cb = h.slice([0..t_full, d..(2 * d)]);
                let mut c_act = ca * sigmoid(cb);
                if let Some(ref cm) = conv_mask {
                    c_act = c_act * cm.clone();
                }
                let c_in = c_act.transpose().unsqueeze::<3>();
                let kp = (hp.enc_conv_kernel - 1) / 2;
                let y = conv1d(c_in, b.conv_dw_w.clone(), b.conv_dw_b.clone(), ConvOptions::new([1], [kp], [1], d));
                let y = silu(y * b.conv_bn_alpha.clone() + b.conv_bn_beta.clone());
                let y = y.squeeze::<2>(0).transpose();
                x = x + b.conv_pw2.forward(y);
            }
            // 4. FF2 (SwiGLU)
            {
                let h = rms_norm_2d(x.clone(), &b.norm_ff2_w, hp.enc_rms_eps);
                let g = silu(b.ff2_gate.forward(h.clone()));
                let u = b.ff2_up.forward(h);
                let o = b.ff2_down.forward(g * u);
                x = x + o.mul_scalar(hp.enc_ffn_scale);
            }

            if want_heads && il == hp.ctc_layer {
                ctc_src = Some(x.clone());
            }
            if want_heads && il == hp.wbh_layer {
                wbh_src = Some(x.clone());
            }
        }

        let fin = rms_norm_2d(x, &w.enc_final_norm, hp.enc_rms_eps);
        let enc_dec_full = w.enc_dec_proj.forward(fin);
        let enc_dec_valid = enc_dec_full.slice([0..t_valid, 0..hp.dec_d_model]);

        let (ctc_logits, wbh_logits) = if want_heads {
            let ctc_t = linear_opt(ctc_src.unwrap(), &w.ctc_w_t, Some(&w.ctc_b));
            let ctc_vec = ctc_t.to_data().as_slice::<f32>().unwrap().to_vec();

            // Word boundary head
            let h_dim = hp.wbh_hidden;
            let sf = hp.sub_factor;
            let e = wbh_src.unwrap().slice([0..t_valid, 0..d]);
            let ep = linear_opt(e, &w.wbh_enc_proj_w_t, Some(&w.wbh_enc_proj_b)); // [T_valid, H]
            // [T_valid, 1, H] + [1, sf, H] -> [T_valid * sf, H] -> [:n_valid]
            let hs = (ep.unsqueeze_dim::<3>(1).repeat_dim(1, sf) + w.wbh_subframe.clone().unsqueeze::<3>())
                .reshape([t_valid * sf, h_dim])
                .slice([0..n_valid, 0..h_dim]);

            // mel_proj: Conv1d over mel[:, :n_valid]
            let mut mel_valid = vec![0.0f32; hp.n_mels * n_valid];
            for m in 0..hp.n_mels {
                mel_valid[m * n_valid..(m + 1) * n_valid].copy_from_slice(&mel[m * n_frames..m * n_frames + n_valid]);
            }
            let mel_t = Tensor::<B, 3>::from_data(TensorData::new(mel_valid, [1, hp.n_mels, n_valid]), dev);
            let mp = conv1d(
                mel_t,
                w.wbh_mel_proj_w.clone(),
                Some(w.wbh_mel_proj_b.clone()),
                ConvOptions::new([1], [(hp.wbh_mel_kernel - 1) / 2], [1], 1),
            )
            .squeeze::<2>(0)
            .transpose(); // [n_valid, H]

            let mut hx = hs + mp;
            for (j, bb) in w.wbh_blocks.iter().enumerate() {
                let dil = hp.wbh_dilations[j];
                let n = group_norm_1(hx.clone(), &bb.norm_w, &bb.norm_b, hp.wbh_gn_eps);
                let c_in = n.transpose().unsqueeze::<3>();
                let c_out = conv1d(
                    c_in,
                    bb.conv_w.clone(),
                    Some(bb.conv_b.clone()),
                    ConvOptions::new([1], [dil * (hp.wbh_kernel / 2)], [dil], 1),
                )
                .squeeze::<2>(0)
                .transpose();
                let c_out = linear_opt(gelu(c_out), &bb.pw_w_t, Some(&bb.pw_b));
                hx = hx + c_out;
            }
            let wbh_t = linear_opt(hx, &w.wbh_cls_w_t, Some(&w.wbh_cls_b)); // [n_valid, 2]
            let wbh_vec = wbh_t.to_data().as_slice::<f32>().unwrap().to_vec();
            (Some(ctc_vec), Some(wbh_vec))
        } else {
            (None, None)
        };

        EncoderOut { enc_dec_valid, ctc_logits, wbh_logits, t_full }
    })
}

// ===========================================================================
// Decoder (Pre-RMSNorm, GQA, NEOX RoPE, QK-RMSNorm, SwiGLU)
// ===========================================================================

struct SelfKvV2<B: Backend> {
    k: Option<Tensor<B, 3>>, // [H_kv, T_past, hd]
    v: Option<Tensor<B, 3>>,
}

struct CrossKvV2<B: Backend> {
    k_t: Tensor<B, 3>, // [H, hd, T_enc]
    v: Tensor<B, 3>,   // [H, T_enc, hd]
}

fn repeat_kv<B: Backend>(x: Tensor<B, 3>, n_rep: usize) -> Tensor<B, 3> {
    if n_rep == 1 {
        return x;
    }
    let [h_kv, t, hd] = x.dims();
    x.unsqueeze_dim::<4>(1).repeat_dim(1, n_rep).reshape([h_kv * n_rep, t, hd])
}

fn precompute_cross_kv<B: Backend, D: Backend>(
    enc_out: &Tensor<D, 2>,
    w: &WeightsV2<B, D>,
    hp: &HParams,
) -> Vec<CrossKvV2<D>> {
    let t_enc = enc_out.dims()[0];
    let nh = hp.dec_n_heads;
    let hd = hp.dec_head_dim;
    w.dec_blocks
        .iter()
        .map(|b| {
            let k = b.cross_k.forward(enc_out.clone()).reshape([t_enc, nh, hd]).swap_dims(0, 1);
            let k = rms_norm_3d(k, &b.cross_k_norm, hp.dec_rms_eps).swap_dims(1, 2);
            let v = b.cross_v.forward(enc_out.clone()).reshape([t_enc, nh, hd]).swap_dims(0, 1);
            CrossKvV2 { k_t: k, v }
        })
        .collect()
}

fn decoder_step<B: Backend, D: Backend>(
    tokens: &[i32],
    n_past: usize,
    w: &WeightsV2<B, D>,
    hp: &HParams,
    self_kv: &mut [SelfKvV2<D>],
    cross_kv: &[CrossKvV2<D>],
    dev: &D::Device,
) -> Tensor<D, 2> {
    let n_tok = tokens.len();
    let nh = hp.dec_n_heads;
    let nh_kv = hp.dec_n_kv_heads;
    let n_rep = nh / nh_kv;
    let hd = hp.dec_head_dim;
    let dm = hp.dec_d_model;
    let scale = (hd as f32).powf(-0.5);

    let mut emb = Vec::with_capacity(n_tok * dm);
    for &tok in tokens {
        let off = (tok as usize) * dm;
        emb.extend(w.dec_embed[off..off + dm].iter().map(|v| v.to_f32()));
    }
    let mut x = Tensor::<D, 2>::from_data(TensorData::new(emb, [n_tok, dm]), dev);

    let (cos_v, sin_v) = rope_tables(hp.dec_rope_theta, hd, n_past, n_tok);
    let cos = Tensor::<D, 3>::from_data(TensorData::new(cos_v, [1, n_tok, hd]), dev);
    let sin = Tensor::<D, 3>::from_data(TensorData::new(sin_v, [1, n_tok, hd]), dev);

    let causal_mask = if n_tok > 1 {
        let n_kv = n_past + n_tok;
        let mut m = vec![0.0f32; n_tok * n_kv];
        for q in 0..n_tok {
            for k in 0..n_kv {
                if k > n_past + q {
                    m[q * n_kv + k] = -1e9;
                }
            }
        }
        Some(Tensor::<D, 3>::from_data(TensorData::new(m, [1, n_tok, n_kv]), dev))
    } else {
        None
    };

    for (il, b) in w.dec_blocks.iter().enumerate() {
        // 1. Self-attention (GQA + QK-RMSNorm + NEOX RoPE)
        {
            let h = rms_norm_2d(x.clone(), &b.norm_self_w, hp.dec_rms_eps);
            let q = b.self_q.forward(h.clone()).reshape([n_tok, nh, hd]).swap_dims(0, 1);
            let k_new = b.self_k.forward(h.clone()).reshape([n_tok, nh_kv, hd]).swap_dims(0, 1);
            let v_new = b.self_v.forward(h).reshape([n_tok, nh_kv, hd]).swap_dims(0, 1);
            let q = apply_rope(rms_norm_3d(q, &b.self_q_norm, hp.dec_rms_eps), &cos, &sin);
            let k_new = apply_rope(rms_norm_3d(k_new, &b.self_k_norm, hp.dec_rms_eps), &cos, &sin);

            let k_all = match self_kv[il].k.take() {
                Some(prev) => Tensor::cat(vec![prev, k_new], 1),
                None => k_new,
            };
            let v_all = match self_kv[il].v.take() {
                Some(prev) => Tensor::cat(vec![prev, v_new], 1),
                None => v_new,
            };
            let k_rep = repeat_kv(k_all.clone(), n_rep);
            let v_rep = repeat_kv(v_all.clone(), n_rep);
            let mut scores = q.mm_scaled(k_rep.swap_dims(1, 2), scale);
            if let Some(ref mask) = causal_mask {
                scores = scores + mask.clone();
            }
            let out = softmax(scores, 2).mm(v_rep).swap_dims(0, 1).reshape([n_tok, nh * hd]);
            self_kv[il].k = Some(k_all);
            self_kv[il].v = Some(v_all);
            x = x + b.self_o.forward(out);
        }
        // 2. Cross-attention (QK-RMSNorm, no RoPE)
        {
            let h = rms_norm_2d(x.clone(), &b.norm_cross_w, hp.dec_rms_eps);
            let q = b.cross_q.forward(h).reshape([n_tok, nh, hd]).swap_dims(0, 1);
            let q = rms_norm_3d(q, &b.cross_q_norm, hp.dec_rms_eps);
            let scores = q.mm_scaled(cross_kv[il].k_t.clone(), scale);
            let out = softmax(scores, 2).mm(cross_kv[il].v.clone()).swap_dims(0, 1).reshape([n_tok, nh * hd]);
            x = x + b.cross_o.forward(out);
        }
        // 3. SwiGLU FFN
        {
            let h = rms_norm_2d(x.clone(), &b.norm_ff_w, hp.dec_rms_eps);
            let g = silu(b.ff_gate.forward(h.clone()));
            let u = b.ff_up.forward(h);
            x = x + b.ff_down.forward(g * u);
        }
    }

    let x = rms_norm_2d(x, &w.dec_final_norm, hp.dec_rms_eps);
    w.dec_embed_t.forward(x)
}

/// Lockstep single-token decoder step across `live.len()` chunk sequences.
#[allow(clippy::too_many_arguments)]
fn decoder_step_batch<B: Backend, D: Backend>(
    tokens: &[i32],
    n_pasts: &[usize],
    w: &WeightsV2<B, D>,
    hp: &HParams,
    self_kvs: &mut [Vec<SelfKvV2<D>>],
    cross_kvs: &[Vec<CrossKvV2<D>>],
    live: &[usize],
    dev: &D::Device,
) -> Tensor<D, 2> {
    let b_act = live.len();
    let nh = hp.dec_n_heads;
    let nh_kv = hp.dec_n_kv_heads;
    let n_rep = nh / nh_kv;
    let hd = hp.dec_head_dim;
    let dm = hp.dec_d_model;
    let scale = (hd as f32).powf(-0.5);

    let mut emb = Vec::with_capacity(b_act * dm);
    for &tok in tokens {
        let off = (tok as usize) * dm;
        emb.extend(w.dec_embed[off..off + dm].iter().map(|v| v.to_f32()));
    }
    let mut x = Tensor::<D, 2>::from_data(TensorData::new(emb, [b_act, dm]), dev);

    let ropes: Vec<(Tensor<D, 3>, Tensor<D, 3>)> = n_pasts
        .iter()
        .map(|&p| {
            let (cv, sv) = rope_tables(hp.dec_rope_theta, hd, p, 1);
            (
                Tensor::<D, 3>::from_data(TensorData::new(cv, [1, 1, hd]), dev),
                Tensor::<D, 3>::from_data(TensorData::new(sv, [1, 1, hd]), dev),
            )
        })
        .collect();

    for (il, b) in w.dec_blocks.iter().enumerate() {
        // 1. Self-attention (batched QKV/O projections, per-seq KV + RoPE)
        {
            let h = rms_norm_2d(x.clone(), &b.norm_self_w, hp.dec_rms_eps);
            let q_all = b.self_q.forward(h.clone());
            let k_all = b.self_k.forward(h.clone());
            let v_all = b.self_v.forward(h);
            let mut outs = Vec::with_capacity(b_act);
            for (bi, &s) in live.iter().enumerate() {
                let q = q_all
                    .clone()
                    .slice([bi..bi + 1, 0..nh * hd])
                    .reshape([1, nh, hd])
                    .swap_dims(0, 1);
                let k_new = k_all
                    .clone()
                    .slice([bi..bi + 1, 0..nh_kv * hd])
                    .reshape([1, nh_kv, hd])
                    .swap_dims(0, 1);
                let v_new = v_all
                    .clone()
                    .slice([bi..bi + 1, 0..nh_kv * hd])
                    .reshape([1, nh_kv, hd])
                    .swap_dims(0, 1);
                let (ref cos, ref sin) = ropes[bi];
                let q = apply_rope(rms_norm_3d(q, &b.self_q_norm, hp.dec_rms_eps), cos, sin);
                let k_new = apply_rope(rms_norm_3d(k_new, &b.self_k_norm, hp.dec_rms_eps), cos, sin);

                let k_cat = match self_kvs[s][il].k.take() {
                    Some(prev) => Tensor::cat(vec![prev, k_new], 1),
                    None => k_new,
                };
                let v_cat = match self_kvs[s][il].v.take() {
                    Some(prev) => Tensor::cat(vec![prev, v_new], 1),
                    None => v_new,
                };
                let k_rep = repeat_kv(k_cat.clone(), n_rep);
                let v_rep = repeat_kv(v_cat.clone(), n_rep);
                let scores = q.mm_scaled(k_rep.swap_dims(1, 2), scale);
                let o = softmax(scores, 2)
                    .mm(v_rep)
                    .swap_dims(0, 1)
                    .reshape([1, nh * hd]);
                self_kvs[s][il].k = Some(k_cat);
                self_kvs[s][il].v = Some(v_cat);
                outs.push(o);
            }
            let out = Tensor::cat(outs, 0);
            x = x + b.self_o.forward(out);
        }
        // 2. Cross-attention (batched Q/O projections, per-seq cross KV)
        {
            let h = rms_norm_2d(x.clone(), &b.norm_cross_w, hp.dec_rms_eps);
            let q_all = b.cross_q.forward(h);
            let mut outs = Vec::with_capacity(b_act);
            for (bi, &s) in live.iter().enumerate() {
                let q = q_all
                    .clone()
                    .slice([bi..bi + 1, 0..nh * hd])
                    .reshape([1, nh, hd])
                    .swap_dims(0, 1);
                let q = rms_norm_3d(q, &b.cross_q_norm, hp.dec_rms_eps);
                let scores = q.mm_scaled(cross_kvs[s][il].k_t.clone(), scale);
                let o = softmax(scores, 2)
                    .mm(cross_kvs[s][il].v.clone())
                    .swap_dims(0, 1)
                    .reshape([1, nh * hd]);
                outs.push(o);
            }
            let out = Tensor::cat(outs, 0);
            x = x + b.cross_o.forward(out);
        }
        // 3. SwiGLU FFN (fully batched)
        {
            let h = rms_norm_2d(x.clone(), &b.norm_ff_w, hp.dec_rms_eps);
            let g = silu(b.ff_gate.forward(h.clone()));
            let u = b.ff_up.forward(h);
            x = x + b.ff_down.forward(g * u);
        }
    }

    let x = rms_norm_2d(x, &w.dec_final_norm, hp.dec_rms_eps);
    w.dec_embed_t.forward(x)
}

fn sample_last_row<B: Backend>(logits: Tensor<B, 2>, temperature: f32, rng: &mut crate::SampleRng) -> i32 {
    let [n_tok, vocab] = logits.dims();
    let last = logits.slice([(n_tok - 1)..n_tok, 0..vocab]);
    let data = crate::host_vec(&last);
    crate::sample_f32(&data, temperature, rng)
}

// ===========================================================================
// Session implementation
// ===========================================================================

pub struct CohereV2<B: Backend> {
    hp: HParams,
    text: TextProcessor,
    mel: MelFrontend,
    weights: WeightsV2<B, Cpu>,
    device: B::Device,
    dec_device: <Cpu as Backend>::Device,
}

impl<B: Backend> CohereV2<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let (hp, text, mel) = Self::load_parts(gguf)?;
        let dec_device = <Cpu as Backend>::Device::default();
        let weights = load_weights(gguf, &hp, device, &dec_device)?;
        Ok(CohereV2 {
            hp,
            text,
            mel,
            weights,
            device: device.clone(),
            dec_device,
        })
    }

    /// Hyper-parameters, text processor and mel frontend (no weights).
    fn load_parts(gguf: &GgufFile) -> Result<(HParams, TextProcessor, MelFrontend), SessionError> {
        let hp = read_hparams(gguf)?;
        let text = TextProcessor::load(gguf)?;
        let mut mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.n_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
            pad_mode: PadMode::Constant,
            window_type: WindowType::HannSymmetric,
            normalize: NormalizeMode::PerFeature,
            ..MelConfig::default()
        };
        if let Some(t) = gguf.tensor("frontend.mel_filterbank") {
            let expected = hp.n_mels * (hp.fe_n_fft / 2 + 1);
            if t.n_elements() == expected {
                mel_cfg.filterbank = gguf.load_f32("frontend.mel_filterbank")?;
            }
        }
        Ok((hp, text, MelFrontend::new(mel_cfg)))
    }

    fn build_prompt(&self, params: &RunParams) -> Result<(Vec<i32>, String), SessionError> {
        build_prompt(&self.hp, params)
    }
}

/// Decoder prompt for `params` and the language it names (`auto` when none).
fn build_prompt(hp: &HParams, params: &RunParams) -> Result<(Vec<i32>, String), SessionError> {
    let mut prompt = hp.prompt_prefix_ids.clone();
    let style = match params.transcript_style {
        transcribe_core::session::TranscriptStyle::Verbatim => "verbatim",
        transcribe_core::session::TranscriptStyle::Clean => "clean",
        transcribe_core::session::TranscriptStyle::Default => hp.prompt_default_style.as_str(),
    };
    let style_id = hp
        .prompt_styles
        .iter()
        .position(|s| s == style)
        .map(|i| hp.prompt_style_ids[i])
        .ok_or_else(|| SessionError::InvalidArg(format!("cohere_v2: transcript style \"{style}\" is not in the model's prompt")))?;
    prompt.push(style_id);

    let lang = match params.language.as_deref() {
        None | Some("") | Some("auto") => {
            prompt.push(hp.prompt_auto_language_id);
            "auto".to_string()
        }
        Some(code) => {
            let lang_id = hp
                .prompt_languages
                .iter()
                .position(|l| l == code)
                .map(|i| hp.prompt_language_ids[i])
                .ok_or_else(|| SessionError::Unsupported(format!("cohere_v2: unsupported language '{code}'")))?;
            prompt.push(lang_id);
            code.to_string()
        }
    };
    Ok((prompt, lang))
}

impl<B: Backend, D: Backend> WeightsV2<B, D> {
    /// Encoder and decoder linears with their GGUF weight names (LoRA
    /// training). The tied embedding/head is left out: its embedding side
    /// is a separate table, so an adapter could only change half of it.
    fn linears_mut(&mut self) -> (Vec<(String, &mut FastLinear<B>)>, Vec<(String, &mut FastLinear<D>)>) {
        let mut enc = vec![("enc.pre_encode.out.weight".to_string(), &mut self.pre_encode.out)];
        for (i, b) in self.enc_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            enc.push((p("ff1.gate_proj"), &mut b.ff1_gate));
            enc.push((p("ff1.up_proj"), &mut b.ff1_up));
            enc.push((p("ff1.down_proj"), &mut b.ff1_down));
            enc.push((p("attn.linear_q"), &mut b.attn_q));
            enc.push((p("attn.linear_k"), &mut b.attn_k));
            enc.push((p("attn.linear_v"), &mut b.attn_v));
            enc.push((p("attn.linear_out"), &mut b.attn_out));
            enc.push((p("conv.pointwise1"), &mut b.conv_pw1));
            enc.push((p("conv.pointwise2"), &mut b.conv_pw2));
            enc.push((p("ff2.gate_proj"), &mut b.ff2_gate));
            enc.push((p("ff2.up_proj"), &mut b.ff2_up));
            enc.push((p("ff2.down_proj"), &mut b.ff2_down));
        }
        enc.push(("enc_dec_proj.weight".to_string(), &mut self.enc_dec_proj));
        let mut dec = Vec::new();
        for (i, b) in self.dec_blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("dec.blocks.{i}.{s}.weight");
            dec.push((p("self_attn.q"), &mut b.self_q));
            dec.push((p("self_attn.k"), &mut b.self_k));
            dec.push((p("self_attn.v"), &mut b.self_v));
            dec.push((p("self_attn.out"), &mut b.self_o));
            dec.push((p("cross_attn.q"), &mut b.cross_q));
            dec.push((p("cross_attn.k"), &mut b.cross_k));
            dec.push((p("cross_attn.v"), &mut b.cross_v));
            dec.push((p("cross_attn.out"), &mut b.cross_o));
            dec.push((p("ffn.gate_proj"), &mut b.ff_gate));
            dec.push((p("ffn.up_proj"), &mut b.ff_up));
            dec.push((p("ffn.down_proj"), &mut b.ff_down));
        }
        (enc, dec)
    }
}

/// LoRA training: encoder and decoder in the CPU autodiff graph, weights
/// in their GGUF storage. One window per sample (clips must fit the
/// single-pass length).
pub(crate) struct CohereV2Trainer {
    hp: HParams,
    text: TextProcessor,
    mel: MelFrontend,
    weights: WeightsV2<crate::qlora::Ad, crate::qlora::Ad>,
}

impl CohereV2Trainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        let m = CohereV2::<Cpu>::load_parts(gguf)?;
        let dev = Default::default();
        let weights = load_weights(gguf, &m.0, &dev, &dev)?;
        Ok(CohereV2Trainer { hp: m.0, text: m.1, mel: m.2, weights })
    }

    fn prompt(&self, language: Option<&str>) -> Result<Vec<i32>, SessionError> {
        let params = RunParams { language: language.map(str::to_string), ..Default::default() };
        Ok(build_prompt(&self.hp, &params)?.0)
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for CohereV2Trainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        let (mut enc, dec) = self.weights.linears_mut();
        enc.extend(dec);
        enc
    }

    /// Cross-entropy of `text` + EOS after the prompt (sample's language, or
    /// auto-detect when none).
    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        let chunker = ChunkerParams {
            sample_rate: self.hp.fe_sample_rate,
            max_audio_clip_s: self.hp.chunk_max_audio_clip_s,
            overlap_s: self.hp.chunk_overlap_s,
            energy_window: self.hp.chunk_energy_window,
        };
        if !fits_single_pass(audio.len(), &chunker) {
            return Err(SessionError::Other(format!("cohere_v2: training clips must fit one window ({} s)", self.hp.chunk_max_audio_clip_s)));
        }
        let mut seq = self.prompt(language)?;
        let n_prompt = seq.len();
        let text_ids = self.text.encode(text.trim());
        if text_ids.is_empty() {
            return Err(SessionError::Other("cohere_v2: empty training transcript".into()));
        }
        seq.extend(text_ids);
        seq.push(self.hp.eos_id);
        if seq.len() > self.hp.gen_max_length {
            return Err(SessionError::Other(format!("cohere_v2: transcript of {} tokens exceeds {}", seq.len(), self.hp.gen_max_length)));
        }
        let dev = Default::default();
        let n_valid = audio.len() / self.hp.fe_hop_length;
        let mel_res = self.mel.compute(audio, None);
        let enc = run_encoder(&self.weights, &self.hp, &mel_res.mel, mel_res.n_frames, n_valid.min(mel_res.n_frames), false, &dev);
        let cross_kv = precompute_cross_kv(&enc.enc_dec_valid, &self.weights, &self.hp);
        let mut self_kv: Vec<SelfKvV2<crate::qlora::Ad>> = (0..self.hp.dec_n_layers).map(|_| SelfKvV2 { k: None, v: None }).collect();
        let n_in = seq.len() - 1;
        let logits = decoder_step(&seq[..n_in], 0, &self.weights, &self.hp, &mut self_kv, &cross_kv, &dev);
        Ok(crate::lora_train::target_xent(logits, n_prompt - 1, &seq[n_prompt..], &dev))
    }
}

impl<B: Backend> Session for CohereV2<B> {
    fn arch(&self) -> &'static str {
        "cohere_v2"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Pnc | Feature::Timestamps)
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let t0 = Instant::now();
        let (prompt, lang) = self.build_prompt(params)?;
        let want_words = matches!(
            params.timestamps,
            TimestampKind::Auto | TimestampKind::Word | TimestampKind::Token
        );

        let chunker = ChunkerParams {
            sample_rate: self.hp.fe_sample_rate,
            max_audio_clip_s: self.hp.chunk_max_audio_clip_s,
            overlap_s: self.hp.chunk_overlap_s,
            energy_window: self.hp.chunk_energy_window,
        };
        let chunks = if fits_single_pass(audio.len(), &chunker) {
            vec![ChunkSpan { start: 0, end: audio.len() }]
        } else {
            split_audio_chunks_energy(audio, &chunker)
        };

        let cap = params
            .max_tokens
            .map(|m| (prompt.len() + m).min(self.hp.gen_max_length))
            .unwrap_or(self.hp.gen_max_length);
        let frame_sec = self.hp.fe_hop_length as f64 / self.hp.fe_sample_rate as f64;

        let mut total_gen = 0usize;
        let mut segments = Vec::with_capacity(chunks.len());
        let mut piece_texts = Vec::with_capacity(chunks.len());

        let mut aborted = false;
        for chunk in chunks {
            if aborted || params.aborted() {
                aborted = true;
                break;
            }
            let slice = &audio[chunk.start..chunk.end];
            let n_valid = slice.len() / self.hp.fe_hop_length;
            if n_valid == 0 {
                continue;
            }
            let mel_res = self.mel.compute(slice, None);
            let enc = run_encoder(
                &self.weights,
                &self.hp,
                &mel_res.mel,
                mel_res.n_frames,
                n_valid.min(mel_res.n_frames),
                want_words,
                &self.device,
            );

            let enc_dec = crate::to_backend::<2, B, Cpu>(enc.enc_dec_valid.clone(), &self.dec_device);
            let cross_kv = precompute_cross_kv(&enc_dec, &self.weights, &self.hp);
            let mut self_kv: Vec<SelfKvV2<Cpu>> = (0..self.hp.dec_n_layers)
                .map(|_| SelfKvV2 { k: None, v: None })
                .collect();

            let logits = decoder_step(
                &prompt,
                0,
                &self.weights,
                &self.hp,
                &mut self_kv,
                &cross_kv,
                &self.dec_device,
            );
            let mut rng = crate::SampleRng::new(0x434f_4856_3201);
            let mut next_tok = sample_last_row(logits, params.temperature, &mut rng);
            let mut generated = Vec::new();
            if next_tok != self.hp.eos_id {
                generated.push(next_tok);
            }
            let mut n_past = prompt.len();
            while n_past + 1 < cap && next_tok != self.hp.eos_id {
                if params.aborted() {
                    aborted = true;
                    break;
                }
                let logits = decoder_step(
                    &[next_tok],
                    n_past,
                    &self.weights,
                    &self.hp,
                    &mut self_kv,
                    &cross_kv,
                    &self.dec_device,
                );
                n_past += 1;
                next_tok = sample_last_row(logits, params.temperature, &mut rng);
                if next_tok == self.hp.eos_id {
                    break;
                }
                generated.push(next_tok);
            }
            total_gen += generated.len();

            let piece_text = self.text.decode(&generated);
            let chunk_start_s = chunk.start as f64 / self.hp.fe_sample_rate as f64;
            let chunk_end_s = chunk.end as f64 / self.hp.fe_sample_rate as f64;

            let words = if want_words && !piece_text.is_empty() {
                let (ctc_words, label_err) = self.text.map_to_ctc_labels(&piece_text, &lang);
                let aligned = align_row(
                    &ctc_words,
                    label_err,
                    enc.ctc_logits.as_deref().unwrap_or(&[]),
                    enc.t_full,
                    self.hp.ctc_n_classes,
                    self.hp.ctc_blank_id,
                    enc.wbh_logits.as_deref().unwrap_or(&[]),
                    n_valid.min(mel_res.n_frames),
                    &AlignParams {
                        subsampling_factor: self.hp.ts_sub_factor,
                        window_frames: self.hp.ts_window_frames,
                        penalty: self.hp.ts_penalty,
                        min_duration_frames: self.hp.ts_min_duration,
                    },
                );
                aligned
                    .into_iter()
                    .map(|aw| Word {
                        start: chunk_start_s + aw.start_frame as f64 * frame_sec,
                        end: chunk_start_s + aw.end_frame as f64 * frame_sec,
                        text: aw.text,
                    })
                    .collect()
            } else {
                Vec::new()
            };

            if !piece_text.is_empty() {
                piece_texts.push(piece_text.clone());
                segments.push(Segment {
                    start: chunk_start_s,
                    end: chunk_end_s,
                    text: piece_text,
                    words,
                    speaker: None,
                });
            }
        }

        let no_space = self.hp.no_space_languages.iter().any(|l| l == &lang)
            || (lang == "auto" && piece_texts.iter().any(|t| is_chinese_or_japanese_script(t)));
        let full_text = if no_space {
            piece_texts.join("")
        } else {
            piece_texts.join(" ")
        };

        let mut tr = Transcript::new(full_text);
        tr.segments = segments;
        tr.language = if lang == "auto" { None } else { Some(lang) };
        tr.decode_secs = t0.elapsed().as_secs_f64();
        if tr.decode_secs > 0.0 {
            tr.tokens_per_second = total_gen as f64 / tr.decode_secs;
        }
        transcribe_core::session::partial(Ok(tr), aborted)
    }

    fn run_batch(
        &mut self,
        audios: &[&[f32]],
        params: &RunParams,
    ) -> Vec<Result<Transcript, SessionError>> {
        if audios.is_empty() {
            return Vec::new();
        }
        if audios.len() == 1 {
            return vec![self.run(audios[0], params)];
        }
        let t0 = Instant::now();
        let (prompt, lang) = match self.build_prompt(params) {
            Ok(v) => v,
            Err(e) => return audios.iter().map(|_| Err(SessionError::Other(e.to_string()))).collect(),
        };
        let want_words = matches!(
            params.timestamps,
            TimestampKind::Auto | TimestampKind::Word | TimestampKind::Token
        );
        let chunker = ChunkerParams {
            sample_rate: self.hp.fe_sample_rate,
            max_audio_clip_s: self.hp.chunk_max_audio_clip_s,
            overlap_s: self.hp.chunk_overlap_s,
            energy_window: self.hp.chunk_energy_window,
        };
        let cap = params
            .max_tokens
            .map(|m| (prompt.len() + m).min(self.hp.gen_max_length))
            .unwrap_or(self.hp.gen_max_length);
        let frame_sec = self.hp.fe_hop_length as f64 / self.hp.fe_sample_rate as f64;

        struct ChunkJob {
            audio_idx: usize,
            chunk_start_s: f64,
            chunk_end_s: f64,
            n_valid: usize,
            ctc_logits: Option<Vec<f32>>,
            wbh_logits: Option<Vec<f32>>,
            t_full: usize,
        }

        let mut jobs: Vec<ChunkJob> = Vec::new();
        let mut self_kvs: Vec<Vec<SelfKvV2<Cpu>>> = Vec::new();
        let mut cross_kvs: Vec<Vec<CrossKvV2<Cpu>>> = Vec::new();
        let mut next_toks: Vec<i32> = Vec::new();
        let mut n_pasts: Vec<usize> = Vec::new();
        let mut generated: Vec<Vec<i32>> = Vec::new();
        let mut done: Vec<bool> = Vec::new();
        let mut rngs: Vec<crate::SampleRng> = Vec::new();

        for (audio_idx, audio) in audios.iter().enumerate() {
            if audio.is_empty() {
                continue;
            }
            let chunks = if fits_single_pass(audio.len(), &chunker) {
                vec![ChunkSpan { start: 0, end: audio.len() }]
            } else {
                split_audio_chunks_energy(audio, &chunker)
            };
            for chunk in chunks {
                let slice = &audio[chunk.start..chunk.end];
                let n_valid = slice.len() / self.hp.fe_hop_length;
                if n_valid == 0 {
                    continue;
                }
                let mel_res = self.mel.compute(slice, None);
                let n_valid_clamped = n_valid.min(mel_res.n_frames);
                let enc = run_encoder(
                    &self.weights,
                    &self.hp,
                    &mel_res.mel,
                    mel_res.n_frames,
                    n_valid_clamped,
                    want_words,
                    &self.device,
                );
                let enc_dec = crate::to_backend::<2, B, Cpu>(enc.enc_dec_valid.clone(), &self.dec_device);
                let cross_kv = precompute_cross_kv(&enc_dec, &self.weights, &self.hp);
                let mut self_kv: Vec<SelfKvV2<Cpu>> = (0..self.hp.dec_n_layers)
                    .map(|_| SelfKvV2 { k: None, v: None })
                    .collect();
                let logits = decoder_step(
                    &prompt,
                    0,
                    &self.weights,
                    &self.hp,
                    &mut self_kv,
                    &cross_kv,
                    &self.dec_device,
                );
                let job_id = jobs.len();
                let mut rng = crate::SampleRng::new(0x434f_4856_3202 ^ (job_id as u64 + 1));
                let next = sample_last_row(logits, params.temperature, &mut rng);
                let mut gen = Vec::new();
                let is_done = next == self.hp.eos_id || prompt.len() + 1 >= cap;
                if next != self.hp.eos_id {
                    gen.push(next);
                }
                jobs.push(ChunkJob {
                    audio_idx,
                    chunk_start_s: chunk.start as f64 / self.hp.fe_sample_rate as f64,
                    chunk_end_s: chunk.end as f64 / self.hp.fe_sample_rate as f64,
                    n_valid: n_valid_clamped,
                    ctc_logits: enc.ctc_logits,
                    wbh_logits: enc.wbh_logits,
                    t_full: enc.t_full,
                });
                self_kvs.push(self_kv);
                cross_kvs.push(cross_kv);
                next_toks.push(next);
                n_pasts.push(prompt.len());
                generated.push(gen);
                done.push(is_done);
                rngs.push(rng);
            }
        }

        let mut aborted = false;
        loop {
            let live: Vec<usize> = (0..jobs.len())
                .filter(|&s| !done[s] && n_pasts[s] + 1 < cap)
                .collect();
            if live.is_empty() {
                break;
            }
            if params.aborted() {
                aborted = true;
                break;
            }
            let step_toks: Vec<i32> = live.iter().map(|&s| next_toks[s]).collect();
            let step_pasts: Vec<usize> = live.iter().map(|&s| n_pasts[s]).collect();
            let logits = decoder_step_batch(
                &step_toks,
                &step_pasts,
                &self.weights,
                &self.hp,
                &mut self_kvs,
                &cross_kvs,
                &live,
                &self.dec_device,
            );
            let [b_act, vocab] = logits.dims();
            let data = crate::host_vec(&logits);
            debug_assert_eq!(b_act, live.len());
            for (bi, &s) in live.iter().enumerate() {
                n_pasts[s] += 1;
                let row = &data[bi * vocab..(bi + 1) * vocab];
                let next = crate::sample_f32(row, params.temperature, &mut rngs[s]);
                next_toks[s] = next;
                if next == self.hp.eos_id {
                    done[s] = true;
                    continue;
                }
                generated[s].push(next);
            }
        }

        let mut per_audio_segs: Vec<Vec<Segment>> = vec![Vec::new(); audios.len()];
        let mut per_audio_texts: Vec<Vec<String>> = vec![Vec::new(); audios.len()];
        let mut per_audio_gen: Vec<usize> = vec![0; audios.len()];

        for (s, job) in jobs.into_iter().enumerate() {
            per_audio_gen[job.audio_idx] += generated[s].len();
            let piece_text = self.text.decode(&generated[s]);
            let words = if want_words && !piece_text.is_empty() {
                let (ctc_words, label_err) = self.text.map_to_ctc_labels(&piece_text, &lang);
                let aligned = align_row(
                    &ctc_words,
                    label_err,
                    job.ctc_logits.as_deref().unwrap_or(&[]),
                    job.t_full,
                    self.hp.ctc_n_classes,
                    self.hp.ctc_blank_id,
                    job.wbh_logits.as_deref().unwrap_or(&[]),
                    job.n_valid,
                    &AlignParams {
                        subsampling_factor: self.hp.ts_sub_factor,
                        window_frames: self.hp.ts_window_frames,
                        penalty: self.hp.ts_penalty,
                        min_duration_frames: self.hp.ts_min_duration,
                    },
                );
                aligned
                    .into_iter()
                    .map(|aw| Word {
                        start: job.chunk_start_s + aw.start_frame as f64 * frame_sec,
                        end: job.chunk_start_s + aw.end_frame as f64 * frame_sec,
                        text: aw.text,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if !piece_text.is_empty() {
                per_audio_texts[job.audio_idx].push(piece_text.clone());
                per_audio_segs[job.audio_idx].push(Segment {
                    start: job.chunk_start_s,
                    end: job.chunk_end_s,
                    text: piece_text,
                    words,
                    speaker: None,
                });
            }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        (0..audios.len())
            .map(|i| {
                let no_space = self.hp.no_space_languages.iter().any(|l| l == &lang)
                    || (lang == "auto"
                        && per_audio_texts[i]
                            .iter()
                            .any(|t| is_chinese_or_japanese_script(t)));
                let full_text = if no_space {
                    per_audio_texts[i].join("")
                } else {
                    per_audio_texts[i].join(" ")
                };
                let mut tr = Transcript::new(full_text);
                tr.segments = std::mem::take(&mut per_audio_segs[i]);
                tr.language = if lang == "auto" { None } else { Some(lang.clone()) };
                tr.decode_secs = elapsed;
                if elapsed > 0.0 {
                    tr.tokens_per_second = per_audio_gen[i] as f64 / elapsed;
                }
                transcribe_core::session::partial(Ok(tr), aborted)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_align_and_merge_tokens_basic() {
        // 5 frames, 3 classes (0, 1, blank=2), targets=[0, 1]
        let log_probs: Vec<f32> = vec![
            -0.1, -5.0, -2.0,
            -0.1, -5.0, -2.0,
            -5.0, -5.0, -0.1,
            -5.0, -0.1, -2.0,
            -5.0, -0.1, -2.0,
        ];
        let path = forced_align(|t, c| log_probs[t * 3 + c], 5, 3, &[0, 1], 2).unwrap();
        assert_eq!(path, vec![0, 0, 2, 1, 1]);
        let spans = merge_tokens(&path, 2);
        assert_eq!(
            spans,
            vec![
                CtcSpan { label: 0, start: 0, end: 2 },
                CtcSpan { label: 1, start: 3, end: 5 },
            ]
        );
    }

    #[test]
    fn forced_align_rejects_too_short_for_repeat() {
        // targets=[0, 0] needs at least L + R = 2 + 1 = 3 frames
        let log_probs = vec![-0.5f32; 2 * 3];
        assert!(forced_align(|t, c| log_probs[t * 3 + c], 2, 3, &[0, 0], 2).is_none());
    }

    #[test]
    fn place_word_boundaries_respects_min_duration() {
        let start = vec![0.0; 20];
        let end = vec![0.0; 20];
        let res = place_word_boundaries(&start, &end, &[(2, 4), (10, 12)], 5, 0.05, 6).unwrap();
        assert_eq!(res.len(), 2);
        assert!(res[0].1 >= res[0].0 + 6);
        assert!(res[1].0 >= res[0].1);
        assert!(res[1].1 >= res[1].0 + 6);
    }

    #[test]
    fn normalize_ctc_text_decimal_and_punctuation() {
        assert_eq!(normalize_ctc_text("Hello, world! 3.14.", true, "en"), "hello world 3.14");
        assert_eq!(normalize_ctc_text("  A   B  ", true, "en"), "a b");
        assert_eq!(normalize_ctc_text("你好，世界！", true, "zh"), "你好世界");
    }

    #[test]
    fn bpe_merges_by_rank_and_falls_back_to_bytes() {
        let mut tokens: Vec<String> = ["<unk>", "\u{2581}", "a", "b", "ab", "\u{2581}ab"].iter().map(|s| s.to_string()).collect();
        for b in 0..=255u32 {
            tokens.push(format!("<0x{b:02X}>"));
        }
        let merges = ["a b", "\u{2581} ab"];
        let bpe = Bpe::new(&tokens, &merges, 0);
        // "▁" + "ab" -> "▁ab" through the two merges.
        assert_eq!(bpe.encode("ab"), vec![5]);
        // 'c' is not a piece: its UTF-8 byte is.
        let ids = bpe.encode("c");
        assert_eq!(ids, vec![1, 6 + 0x63]);
    }

    #[test]
    fn cjk_script_detection() {
        assert!(is_chinese_or_japanese_script("こんにちは世界"));
        assert!(!is_chinese_or_japanese_script("Hello world"));
    }

    #[test]
    fn energy_chunker_splits_at_quiet_window() {
        let p = ChunkerParams {
            sample_rate: 100,
            max_audio_clip_s: 1.0,
            overlap_s: 0.4,
            energy_window: 10,
        };
        assert!(fits_single_pass(59, &p));
        assert!(!fits_single_pass(150, &p));
        let mut pcm = vec![1.0f32; 150];
        for s in &mut pcm[70..80] {
            *s = 0.0;
        }
        let chunks = split_audio_chunks_energy(&pcm, &p);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], ChunkSpan { start: 0, end: 70 });
        assert_eq!(chunks[1], ChunkSpan { start: 70, end: 150 });
    }
}
