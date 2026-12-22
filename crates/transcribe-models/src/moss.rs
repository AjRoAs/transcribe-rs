//! MOSS-Transcribe-Diarize family (port of `src/arch/moss/`).
//!
//! Architecture: Whisper-Medium encoder (2x Conv1d stem + learned pos_emb +
//! 24 pre-LN Transformer blocks + final LN) -> 4x time merge -> VQAdaptor
//! (Linear -> SiLU -> Linear -> LN) -> Qwen3-0.6B causal LM (28 layers, GQA
//! 16/8, head_dim 128, per-head Q/K RMSNorm, SwiGLU, NeoX RoPE, tied lm_head)
//! with non-contiguous audio-token injection + time markers.
//!
//! Parses the emergent diarized output `[t0][S01]text[t1]...` into
//! `Segment`s with `speaker` populated and clean dediarized `Transcript.text`.

use crate::fast_linear::{FastLinear, LinExt};
use crate::fast_ops::{gelu, silu};
use crate::qwen3_asr::{KvCache, Qwen3DecConfig, Qwen3Decoder};
use transcribe_core::backend::Backend;
use crate::conv1d;
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile};
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, TimestampKind, Transcript,
};
use transcribe_core::tokenizer::Tokenizer;

const WHISPER_LN_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------
// Hyperparameters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MossHParams {
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_ffn_dim: usize,
    pub enc_num_mel_bins: usize,
    pub enc_max_source_positions: usize,

    pub adaptor_input_dim: usize,
    pub audio_merge_size: usize,

    pub dec_n_layers: usize,
    pub dec_hidden: usize,
    pub dec_intermediate: usize,
    pub dec_n_heads: usize,
    pub dec_n_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_rms_norm_eps: f32,
    pub dec_rope_theta: f32,
    pub dec_max_position_embeddings: usize,
    pub dec_vocab_size: usize,

    pub audio_token_id: u32,
    pub audio_tokens_per_second: f32,
    pub time_marker_every_seconds: usize,
    pub enable_time_marker: bool,

    pub prompt_prefix_tokens: Vec<u32>,
    pub prompt_suffix_tokens: Vec<u32>,
    pub digit_tokens: Vec<u32>,
    /// Instruction split of the suffix (head + encode(instruction) + tail),
    /// for the vocabulary hint; empty on GGUFs that predate it.
    pub prompt_instruction: String,
    pub prompt_instruction_head_tokens: Vec<u32>,
    pub prompt_instruction_tail_tokens: Vec<u32>,

    pub eos_token_id: u32,

    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_chunk_length: usize,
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

fn req_u32_arr(gguf: &GgufFile, key: &str) -> Result<Vec<u32>, SessionError> {
    gguf.get_uint_array(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

impl MossHParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let hp = Self {
            enc_n_layers: req_u32(gguf, "stt.moss.encoder.n_layers")?,
            enc_d_model: req_u32(gguf, "stt.moss.encoder.d_model")?,
            enc_n_heads: req_u32(gguf, "stt.moss.encoder.n_heads")?,
            enc_ffn_dim: req_u32(gguf, "stt.moss.encoder.ffn_dim")?,
            enc_num_mel_bins: req_u32(gguf, "stt.moss.encoder.num_mel_bins")?,
            enc_max_source_positions: req_u32(gguf, "stt.moss.encoder.max_source_positions")?,
            adaptor_input_dim: req_u32(gguf, "stt.moss.adaptor.input_dim")?,
            audio_merge_size: req_u32(gguf, "stt.moss.audio_merge_size")?,
            dec_n_layers: req_u32(gguf, "stt.moss.decoder.n_layers")?,
            dec_hidden: req_u32(gguf, "stt.moss.decoder.hidden_size")?,
            dec_intermediate: req_u32(gguf, "stt.moss.decoder.intermediate_size")?,
            dec_n_heads: req_u32(gguf, "stt.moss.decoder.n_heads")?,
            dec_n_kv_heads: req_u32(gguf, "stt.moss.decoder.n_kv_heads")?,
            dec_head_dim: req_u32(gguf, "stt.moss.decoder.head_dim")?,
            dec_rms_norm_eps: req_f32(gguf, "stt.moss.decoder.rms_norm_eps")?,
            dec_rope_theta: req_f32(gguf, "stt.moss.decoder.rope_theta")?,
            dec_max_position_embeddings: req_u32(gguf, "stt.moss.decoder.max_position_embeddings")?,
            dec_vocab_size: req_u32(gguf, "stt.moss.decoder.vocab_size")?,
            audio_token_id: req_u32(gguf, "stt.moss.audio_token_id")? as u32,
            audio_tokens_per_second: req_f32(gguf, "stt.moss.audio_tokens_per_second")?,
            time_marker_every_seconds: req_u32(gguf, "stt.moss.time_marker_every_seconds")?,
            enable_time_marker: gguf.get_bool("stt.moss.enable_time_marker").unwrap_or(true),
            prompt_prefix_tokens: req_u32_arr(gguf, "stt.moss.prompt_prefix_tokens")?,
            prompt_suffix_tokens: req_u32_arr(gguf, "stt.moss.prompt_suffix_tokens")?,
            digit_tokens: req_u32_arr(gguf, "stt.moss.digit_tokens")?,
            prompt_instruction: gguf.get_str("stt.moss.prompt_instruction").unwrap_or_default().to_string(),
            prompt_instruction_head_tokens: req_u32_arr(gguf, "stt.moss.prompt_instruction_head_tokens").unwrap_or_default(),
            prompt_instruction_tail_tokens: req_u32_arr(gguf, "stt.moss.prompt_instruction_tail_tokens").unwrap_or_default(),
            eos_token_id: gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(151645),
            fe_num_mels: req_u32(gguf, "stt.frontend.num_mels")?,
            fe_sample_rate: req_u32(gguf, "stt.frontend.sample_rate")?,
            fe_n_fft: req_u32(gguf, "stt.frontend.n_fft")?,
            fe_win_length: req_u32(gguf, "stt.frontend.win_length")?,
            fe_hop_length: req_u32(gguf, "stt.frontend.hop_length")?,
            fe_chunk_length: gguf.get_u32("stt.frontend.chunk_length").unwrap_or(30) as usize,
        };
        if hp.digit_tokens.len() != 10 {
            return Err(SessionError::Other("moss: digit_tokens must have 10 entries".into()));
        }
        Ok(hp)
    }
}

// ---------------------------------------------------------------------------
// Prompt & audio-span construction (port of moss/model.cpp)
// ---------------------------------------------------------------------------

fn push_audio_tokens(span_ids: &mut Vec<u32>, audio_offsets: &mut Vec<usize>, audio_id: u32, count: usize) {
    for _ in 0..count {
        audio_offsets.push(span_ids.len());
        span_ids.push(audio_id);
    }
}

pub fn build_audio_span(hp: &MossHParams, audio_seq_len: usize) -> (Vec<u32>, Vec<usize>) {
    let mut span_ids = Vec::new();
    let mut audio_offsets = Vec::new();
    let audio_id = hp.audio_token_id;

    if !hp.enable_time_marker || audio_seq_len == 0 || hp.time_marker_every_seconds == 0 {
        push_audio_tokens(&mut span_ids, &mut audio_offsets, audio_id, audio_seq_len);
        return (span_ids, audio_offsets);
    }
    let tokens_per_marker = (hp.audio_tokens_per_second * hp.time_marker_every_seconds as f32) as usize;
    if tokens_per_marker == 0 {
        push_audio_tokens(&mut span_ids, &mut audio_offsets, audio_id, audio_seq_len);
        return (span_ids, audio_offsets);
    }
    let tme = hp.time_marker_every_seconds;
    let duration = (audio_seq_len as f32 / hp.audio_tokens_per_second) as usize;
    let mut consumed = 0usize;
    let mut sec = tme;
    while sec <= duration {
        let pos = (sec / tme) * tokens_per_marker;
        if pos > consumed {
            let seg = pos - consumed;
            push_audio_tokens(&mut span_ids, &mut audio_offsets, audio_id, seg);
            consumed += seg;
        }
        for b in sec.to_string().bytes() {
            span_ids.push(hp.digit_tokens[(b - b'0') as usize]);
        }
        sec += tme;
    }
    if audio_seq_len > consumed {
        push_audio_tokens(&mut span_ids, &mut audio_offsets, audio_id, audio_seq_len - consumed);
    }
    (span_ids, audio_offsets)
}

pub fn build_prompt_tokens(hp: &MossHParams, audio_seq_len: usize) -> (Vec<u32>, Vec<usize>) {
    let mut ids = hp.prompt_prefix_tokens.clone();
    let prefix_len = ids.len();
    let (span_ids, span_offsets) = build_audio_span(hp, audio_seq_len);
    ids.extend_from_slice(&span_ids);
    let audio_positions: Vec<usize> = span_offsets.into_iter().map(|o| prefix_len + o).collect();
    ids.extend_from_slice(&hp.prompt_suffix_tokens);
    (ids, audio_positions)
}

// ---------------------------------------------------------------------------
// Emergent diarized transcript parser (port of moss/diarize.cpp)
// ---------------------------------------------------------------------------

const UNKNOWN_MS: i64 = -1;

fn try_time(raw: &[u8], i: usize) -> Option<(i64, usize)> {
    let n = raw.len();
    if i >= n || raw[i] != b'[' {
        return None;
    }
    let mut j = i + 1;
    if j >= n || !raw[j].is_ascii_digit() {
        return None;
    }
    let mut int_part: i64 = 0;
    while j < n && raw[j].is_ascii_digit() {
        if int_part > (i64::MAX - 9) / 10 {
            return None;
        }
        int_part = int_part * 10 + (raw[j] - b'0') as i64;
        j += 1;
    }
    let mut frac_ms: i64 = 0;
    let mut n_frac = 0usize;
    let mut round_up = false;
    if j < n && raw[j] == b'.' {
        j += 1;
        if j >= n || !raw[j].is_ascii_digit() {
            return None;
        }
        while j < n && raw[j].is_ascii_digit() {
            if n_frac < 3 {
                frac_ms = frac_ms * 10 + (raw[j] - b'0') as i64;
                n_frac += 1;
            } else if n_frac == 3 {
                round_up = raw[j] >= b'5';
                n_frac += 1;
            }
            j += 1;
        }
    }
    if j >= n || raw[j] != b']' {
        return None;
    }
    while n_frac < 3 {
        frac_ms *= 10;
        n_frac += 1;
    }
    if int_part > (i64::MAX - frac_ms - 1) / 1000 {
        return None;
    }
    let out_ms = int_part * 1000 + frac_ms + if round_up { 1 } else { 0 };
    Some((out_ms, j + 1))
}

fn try_spk(raw: &[u8], i: usize) -> Option<(i32, usize)> {
    let n = raw.len();
    if i + 2 >= n || raw[i] != b'[' || raw[i + 1] != b'S' {
        return None;
    }
    let mut j = i + 2;
    if !raw[j].is_ascii_digit() {
        return None;
    }
    let mut id: i64 = 0;
    while j < n && raw[j].is_ascii_digit() {
        id = id * 10 + (raw[j] - b'0') as i64;
        if id > i32::MAX as i64 {
            return None;
        }
        j += 1;
    }
    if j >= n || raw[j] != b']' || id <= 0 {
        return None;
    }
    Some((id as i32, j + 1))
}

struct Turn {
    t0: i64,
    t1: i64,
    spk: i32,
    text: String,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            t0: UNKNOWN_MS,
            t1: UNKNOWN_MS,
            spk: 0,
            text: String::new(),
        }
    }
}

/// Parse MOSS's `[t0][S01]text[t1]...` output into segments and dediarized text.
/// Returns `None` if no speaker turn was recognized.
pub fn parse_diarized_transcript(raw: &str, audio_ms: i64) -> Option<(Vec<Segment>, String)> {
    let bytes = raw.as_bytes();
    let n = bytes.len();
    let mut turns: Vec<Turn> = Vec::new();
    let mut pre_text = String::new();
    let mut open: Option<Turn> = None;

    let mut i = 0usize;
    while i < n {
        if bytes[i] != b'[' {
            let ch = raw[i..].chars().next().unwrap();
            if let Some(ref mut o) = open {
                o.text.push(ch);
            } else {
                pre_text.push(ch);
            }
            i += ch.len_utf8();
            continue;
        }
        if let Some((t_ms, j)) = try_time(bytes, i) {
            if let Some((spk2, k)) = try_spk(bytes, j) {
                if let Some(mut o) = open.take() {
                    o.t1 = t_ms;
                    turns.push(o);
                }
                open = Some(Turn {
                    t0: t_ms,
                    t1: UNKNOWN_MS,
                    spk: spk2,
                    text: String::new(),
                });
                i = k;
                continue;
            }
            if let Some((t2_ms, m)) = try_time(bytes, j) {
                if let Some((spk2, k)) = try_spk(bytes, m) {
                    if let Some(mut o) = open.take() {
                        o.t1 = t_ms;
                        turns.push(o);
                        open = Some(Turn {
                            t0: t2_ms,
                            t1: UNKNOWN_MS,
                            spk: spk2,
                            text: String::new(),
                        });
                        i = k;
                        continue;
                    }
                    pre_text.push_str(&raw[i..j]);
                    i = j;
                    continue;
                }
            }
            if j >= n {
                if let Some(mut o) = open.take() {
                    o.t1 = t_ms;
                    turns.push(o);
                    i = j;
                    continue;
                }
            }
            if let Some(ref mut o) = open {
                o.text.push_str(&raw[i..j]);
            } else {
                pre_text.push_str(&raw[i..j]);
            }
            i = j;
            continue;
        }
        if let Some((spk, j)) = try_spk(bytes, i) {
            if let Some(mut o) = open.take() {
                o.t1 = UNKNOWN_MS;
                turns.push(o);
            }
            open = Some(Turn {
                t0: UNKNOWN_MS,
                t1: UNKNOWN_MS,
                spk,
                text: String::new(),
            });
            i = j;
            continue;
        }
        if let Some(ref mut o) = open {
            o.text.push('[');
        } else {
            pre_text.push('[');
        }
        i += 1;
    }
    if let Some(mut o) = open.take() {
        o.t1 = UNKNOWN_MS;
        turns.push(o);
    }
    if turns.is_empty() {
        return None;
    }

    for t in 0..turns.len() {
        if turns[t].t0 == UNKNOWN_MS {
            turns[t].t0 = if t == 0 {
                0
            } else if turns[t - 1].t1 != UNKNOWN_MS {
                turns[t - 1].t1
            } else {
                turns[t - 1].t0
            };
        }
        if turns[t].t0 < 0 {
            turns[t].t0 = 0;
        }
    }
    for t in (0..turns.len()).rev() {
        if turns[t].t1 == UNKNOWN_MS {
            turns[t].t1 = if t + 1 < turns.len() {
                turns[t + 1].t0
            } else {
                audio_ms
            };
        }
        if turns[t].t1 < turns[t].t0 {
            turns[t].t1 = turns[t].t0;
        }
    }

    let mut segments = Vec::new();
    let mut full_text = String::new();
    let mut append_text = |piece: &str| {
        if piece.is_empty() {
            return;
        }
        if !full_text.is_empty() {
            full_text.push(' ');
        }
        full_text.push_str(piece);
    };

    let lead = pre_text.trim();
    if !lead.is_empty() {
        segments.push(Segment {
            start: 0.0,
            end: turns[0].t0 as f64 / 1000.0,
            text: lead.to_string(),
            words: Vec::new(),
            speaker: None,
        });
        append_text(lead);
    }
    for turn in turns {
        let text = turn.text.trim().to_string();
        append_text(&text);
        segments.push(Segment {
            start: turn.t0 as f64 / 1000.0,
            end: turn.t1 as f64 / 1000.0,
            text,
            words: Vec::new(),
            speaker: Some(format!("S{:02}", turn.spk)),
        });
    }
    Some((segments, full_text))
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

fn load_1d<B: Backend>(gguf: &GgufFile, name: &str, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    let n = data.len();
    Ok(Tensor::from_data(TensorData::new(data, [n]), device))
}

fn load_linear_w<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

struct EncBlock<B: Backend> {
    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_w: FastLinear<B>,
    attn_q_b: Tensor<B, 1>,
    attn_k_w: FastLinear<B>,
    attn_v_w: FastLinear<B>,
    attn_v_b: Tensor<B, 1>,
    attn_out_w: FastLinear<B>,
    attn_out_b: Tensor<B, 1>,
    norm_ffn_w: Tensor<B, 1>,
    norm_ffn_b: Tensor<B, 1>,
    ffn_fc1_w: FastLinear<B>,
    ffn_fc1_b: Tensor<B, 1>,
    ffn_fc2_w: FastLinear<B>,
    ffn_fc2_b: Tensor<B, 1>,
}

struct MossWeights<B: Backend> {
    conv0_w: Tensor<B, 3>,
    conv0_b: Tensor<B, 1>,
    conv1_w: Tensor<B, 3>,
    conv1_b: Tensor<B, 1>,
    pos_emb_w: Tensor<B, 2>, // [max_source_positions, d_model]
    enc_blocks: Vec<EncBlock<B>>,
    enc_final_norm_w: Tensor<B, 1>,
    enc_final_norm_b: Tensor<B, 1>,

    adaptor_fc1_w: FastLinear<B>,
    adaptor_fc1_b: Tensor<B, 1>,
    adaptor_fc2_w: FastLinear<B>,
    adaptor_fc2_b: Tensor<B, 1>,
    adaptor_norm_w: Tensor<B, 1>,
    adaptor_norm_b: Tensor<B, 1>,

    /// Qwen3 causal LM (shared decoder: host KV cache, integer kernels).
    /// Runs on the host, see [`Backend::Host`].
    decoder: Qwen3Decoder<B::Host>,
}

impl<B: Backend> MossWeights<B> {
    fn load(gguf: &GgufFile, hp: &MossHParams, device: &B::Device) -> Result<Self, SessionError> {
        let ed = hp.enc_d_model;
        let ffn = hp.enc_ffn_dim;
        let nm = hp.enc_num_mel_bins;
        let dh = hp.dec_hidden;

        let c0 = gguf.load_f32("enc.conv.0.weight")?;
        let conv0_w = Tensor::from_data(TensorData::new(c0, [ed, nm, 3]), device);
        let conv0_b = load_1d(gguf, "enc.conv.0.bias", device)?;
        let c1 = gguf.load_f32("enc.conv.1.weight")?;
        let conv1_w = Tensor::from_data(TensorData::new(c1, [ed, ed, 3]), device);
        let conv1_b = load_1d(gguf, "enc.conv.1.bias", device)?;

        let pos_data = gguf.load_f32("enc.pos_emb.weight")?;
        let pos_emb_w = Tensor::from_data(TensorData::new(pos_data, [hp.enc_max_source_positions, ed]), device);

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            enc_blocks.push(EncBlock {
                norm_attn_w: load_1d(gguf, &format!("{p}.norm_attn.weight"), device)?,
                norm_attn_b: load_1d(gguf, &format!("{p}.norm_attn.bias"), device)?,
                attn_q_w: load_linear_w(gguf, &format!("{p}.attn.q.weight"), ed, ed, device)?,
                attn_q_b: load_1d(gguf, &format!("{p}.attn.q.bias"), device)?,
                attn_k_w: load_linear_w(gguf, &format!("{p}.attn.k.weight"), ed, ed, device)?,
                attn_v_w: load_linear_w(gguf, &format!("{p}.attn.v.weight"), ed, ed, device)?,
                attn_v_b: load_1d(gguf, &format!("{p}.attn.v.bias"), device)?,
                attn_out_w: load_linear_w(gguf, &format!("{p}.attn.out.weight"), ed, ed, device)?,
                attn_out_b: load_1d(gguf, &format!("{p}.attn.out.bias"), device)?,
                norm_ffn_w: load_1d(gguf, &format!("{p}.norm_ffn.weight"), device)?,
                norm_ffn_b: load_1d(gguf, &format!("{p}.norm_ffn.bias"), device)?,
                ffn_fc1_w: load_linear_w(gguf, &format!("{p}.ffn.fc1.weight"), ed, ffn, device)?,
                ffn_fc1_b: load_1d(gguf, &format!("{p}.ffn.fc1.bias"), device)?,
                ffn_fc2_w: load_linear_w(gguf, &format!("{p}.ffn.fc2.weight"), ffn, ed, device)?,
                ffn_fc2_b: load_1d(gguf, &format!("{p}.ffn.fc2.bias"), device)?,
            });
        }
        let enc_final_norm_w = load_1d(gguf, "enc.final_norm.weight", device)?;
        let enc_final_norm_b = load_1d(gguf, "enc.final_norm.bias", device)?;

        let adaptor_fc1_w = load_linear_w(gguf, "adaptor.fc1.weight", hp.adaptor_input_dim, dh, device)?;
        let adaptor_fc1_b = load_1d(gguf, "adaptor.fc1.bias", device)?;
        let adaptor_fc2_w = load_linear_w(gguf, "adaptor.fc2.weight", dh, dh, device)?;
        let adaptor_fc2_b = load_1d(gguf, "adaptor.fc2.bias", device)?;
        let adaptor_norm_w = load_1d(gguf, "adaptor.norm_out.weight", device)?;
        let adaptor_norm_b = load_1d(gguf, "adaptor.norm_out.bias", device)?;

        let decoder = Qwen3Decoder::load(
            gguf,
            Qwen3DecConfig {
                n_layers: hp.dec_n_layers,
                hidden: dh,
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
            conv0_w,
            conv0_b,
            conv1_w,
            conv1_b,
            pos_emb_w,
            enc_blocks,
            enc_final_norm_w,
            enc_final_norm_b,
            adaptor_fc1_w,
            adaptor_fc1_b,
            adaptor_fc2_w,
            adaptor_fc2_b,
            adaptor_norm_w,
            adaptor_norm_b,
            decoder,
        })
    }
}

// ---------------------------------------------------------------------------
// Tensor math (Whisper encoder + Qwen3 causal LM decoder)
// ---------------------------------------------------------------------------

fn layer_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(w), Some(b), eps, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let diff = x - mean;
    let var = diff.clone().powf_scalar(2.0).mean_dim(1);
    (diff / (var + eps).sqrt()) * w.clone().unsqueeze::<2>() + b.clone().unsqueeze::<2>()
}

fn linear<B: Backend>(x: Tensor<B, 2>, w: &FastLinear<B>, b: &Tensor<B, 1>) -> Tensor<B, 2> {
    w.forward(x) + b.clone().unsqueeze::<2>()
}


// ---------------------------------------------------------------------------
// Model & Session
// ---------------------------------------------------------------------------

pub struct Moss<B: Backend> {
    hp: MossHParams,
    weights: MossWeights<B>,
    tok: Tokenizer,
    mel: MelFrontend,
    device: B::Device,
    /// The GGUF splits the prompt suffix around its instruction (head +
    /// encode(instruction) + tail reproduces it), so a vocabulary hint can
    /// be appended to the instruction.
    hotword_suffix_ok: bool,
}

/// Generation reserve of transcribe.cpp's moss (`k_max_new`).
const K_MAX_NEW: usize = 256;

impl<B: Backend> Moss<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = MossHParams::from_gguf(gguf)?;
        let weights = MossWeights::load(gguf, &hp, device)?;
        let tok = Tokenizer::from_gguf(gguf)?;
        let mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: (hp.fe_sample_rate / 2) as f32,
            pad_mode: PadMode::Reflect,
            window_type: WindowType::HannPeriodic,
            normalize: NormalizeMode::PerUtterance,
            ..MelConfig::default()
        };
        let mel = MelFrontend::new(mel_cfg);
        let hotword_suffix_ok = !hp.prompt_instruction.is_empty()
            && tok.has_encoder()
            && tok.encode(&hp.prompt_instruction).is_ok_and(|instr| {
                let mut ids = hp.prompt_instruction_head_tokens.clone();
                ids.extend(instr.iter().map(|&i| i as u32));
                ids.extend_from_slice(&hp.prompt_instruction_tail_tokens);
                ids == hp.prompt_suffix_tokens
            });
        Ok(Self {
            hotword_suffix_ok,
            hp,
            weights,
            tok,
            mel,
            device: device.clone(),
        })
    }

    fn encode_chunk(&self, mel_chunk: &[f32], n_mel_frames: usize) -> Tensor<B, 2> {
        let nm = self.hp.enc_num_mel_bins;
        let ed = self.hp.enc_d_model;
        let nh = self.hp.enc_n_heads;
        let hd = ed / nh;
        let scale = 1.0 / (hd as f32).sqrt();

        let x: Tensor<B, 3> = Tensor::from_data(
            TensorData::new(mel_chunk.to_vec(), [1, nm, n_mel_frames]),
            &self.device,
        );
        let x = gelu(conv1d(
            x,
            self.weights.conv0_w.clone(),
            Some(self.weights.conv0_b.clone()),
            ConvOptions::new([1], [1], [1], 1),
        ));
        let x = gelu(conv1d(
            x,
            self.weights.conv1_w.clone(),
            Some(self.weights.conv1_b.clone()),
            ConvOptions::new([2], [1], [1], 1),
        ));
        let mut x = x.squeeze::<2>(0).transpose(); // [T_enc, d_model]
        let t_enc = x.dims()[0];
        let pos = self.weights.pos_emb_w.clone().slice([0..t_enc, 0..ed]);
        x = x + pos;

        for blk in &self.weights.enc_blocks {
            let h = layer_norm(x.clone(), &blk.norm_attn_w, &blk.norm_attn_b, WHISPER_LN_EPS);
            let q = linear(h.clone(), &blk.attn_q_w, &blk.attn_q_b)
                .reshape([t_enc, nh, hd])
                .swap_dims(0, 1);
            let k = h
                .clone()
                .lin(&blk.attn_k_w)
                .reshape([t_enc, nh, hd])
                .swap_dims(0, 1);
            let v = linear(h, &blk.attn_v_w, &blk.attn_v_b)
                .reshape([t_enc, nh, hd])
                .swap_dims(0, 1);
            let o = crate::fast_ops::attention_heads(q, k, v, scale);
            x = x + linear(o, &blk.attn_out_w, &blk.attn_out_b);

            let f = layer_norm(x.clone(), &blk.norm_ffn_w, &blk.norm_ffn_b, WHISPER_LN_EPS);
            let f = linear(gelu(linear(f, &blk.ffn_fc1_w, &blk.ffn_fc1_b)), &blk.ffn_fc2_w, &blk.ffn_fc2_b);
            x = x + f;
        }
        layer_norm(x, &self.weights.enc_final_norm_w, &self.weights.enc_final_norm_b, WHISPER_LN_EPS)
    }

    fn encode_audio(&self, audio: &[f32]) -> Vec<f32> {
        transcribe_core::timing::encode(|| {
            let chunk_samples = self.hp.fe_chunk_length * self.hp.fe_sample_rate;
            let chunk_mel_frames = chunk_samples / self.hp.fe_hop_length;
            let ed = self.hp.enc_d_model;
            let merge = self.hp.audio_merge_size;

            let mut all_enc: Vec<Tensor<B, 2>> = Vec::new();
            let mut off = 0usize;
            while off < audio.len() {
                let end = (off + chunk_samples).min(audio.len());
                let mut chunk = vec![0.0f32; chunk_samples];
                let real_len = end - off;
                chunk[..real_len].copy_from_slice(&audio[off..end]);
                let mel_res = self.mel.compute(&chunk, None);
                let n_frames = mel_res.n_frames.min(chunk_mel_frames);
                let n_frames_even = n_frames - (n_frames % 2);
                let mut mel_c = vec![0.0f32; self.hp.enc_num_mel_bins * n_frames_even];
                for m in 0..self.hp.enc_num_mel_bins {
                    mel_c[m * n_frames_even..(m + 1) * n_frames_even]
                        .copy_from_slice(&mel_res.mel[m * mel_res.n_frames..m * mel_res.n_frames + n_frames_even]);
                }
                let enc = self.encode_chunk(&mel_c, n_frames_even);
                let real_enc = ((real_len + self.hp.fe_hop_length * 2 - 1) / (self.hp.fe_hop_length * 2))
                    .min(enc.dims()[0]);
                all_enc.push(enc.slice([0..real_enc, 0..ed]));
                off = end;
            }
            let cat = Tensor::cat(all_enc, 0);
            let t_total = cat.dims()[0];
            let pad = (merge - (t_total % merge)) % merge;
            let padded = if pad > 0 {
                Tensor::cat(vec![cat, Tensor::zeros([pad, ed], &self.device)], 0)
            } else {
                cat
            };
            let t_enc = padded.dims()[0] / merge;
            let merged = padded.reshape([t_enc, ed * merge]);
            let y = silu(linear(merged, &self.weights.adaptor_fc1_w, &self.weights.adaptor_fc1_b));
            let y = linear(y, &self.weights.adaptor_fc2_w, &self.weights.adaptor_fc2_b);
            let y = layer_norm(y, &self.weights.adaptor_norm_w, &self.weights.adaptor_norm_b, self.hp.dec_rms_norm_eps);
            y.to_data().to_vec().unwrap()
        })
    }
}

impl<B: Backend> Session for Moss<B> {
    fn arch(&self) -> &'static str {
        "moss"
    }

    fn supports(&self, feature: Feature) -> bool {
        match feature {
            Feature::Diarization | Feature::Timestamps | Feature::Prompting => true,
            Feature::Vocabulary => self.hotword_suffix_ok,
            _ => false,
        }
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        self.run_batch(&[audio], params).pop().unwrap_or_else(|| Err(SessionError::Other("moss: no result".into())))
    }

    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        let prepared = audios.iter().map(|a| self.prepare(a, params)).collect();
        let eos = self.hp.eos_token_id as i32;
        let (done, aborted) = crate::qwen3_asr::decode_prepared(&self.weights.decoder, prepared, 1.0, params.temperature, params.spec_drafts, &|t| t == eos, params.abort.as_ref(), &Default::default());
        done.into_iter()
            .map(|r| {
                let (seq, (audio_ms, t0)) = r?;
                if audio_ms < 0 {
                    return Ok(Transcript::new(String::new())); // empty clip
                }
                let raw = self.tok.decode(&seq.generated);
                let mut tr = match parse_diarized_transcript(&raw, audio_ms) {
                    Some((mut segments, full_text)) => {
                        // The inline speaker tags are always parsed (for clean
                        // text); attribution is kept only on request, as
                        // transcribe.cpp apply_result_policy.
                        if params.diarize != transcribe_core::session::Toggle::On {
                            for s in &mut segments {
                                s.speaker = None;
                            }
                        }
                        if matches!(params.timestamps, TimestampKind::None) {
                            for s in &mut segments {
                                s.start = 0.0;
                                s.end = 0.0;
                            }
                        }
                        Transcript { text: full_text, raw_text: Some(raw), segments, tokens: Vec::new(), language: None, tokens_per_second: 0.0, decode_secs: 0.0 }
                    }
                    None => Transcript::new(raw.trim().to_string()),
                };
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

impl<B: Backend> Moss<B> {
    /// The prompt rows `[P, hidden]` of one clip (template embeddings with
    /// the audio embeddings at their positions) and its audio token count.
    fn prompt_rows(&self, audio: &[f32], params: &RunParams) -> Result<(Vec<f32>, usize), SessionError> {
        let enc_host = self.encode_audio(audio);
        let dh = self.hp.dec_hidden;
        let audio_seq_len = enc_host.len() / dh;
        let (mut prompt_ids, audio_positions) = build_prompt_tokens(&self.hp, audio_seq_len);
        if !transcribe_core::prompting::terms(&params.phrases).is_empty() {
            // The suffix follows the audio: swapping it keeps the audio positions.
            let budget = self.hp.dec_max_position_embeddings.saturating_sub(K_MAX_NEW + prompt_ids.len());
            let suffix = self.prompt_suffix(params, budget)?;
            prompt_ids.truncate(prompt_ids.len() - self.hp.prompt_suffix_tokens.len());
            prompt_ids.extend(suffix);
        }
        let prompt_len = prompt_ids.len();
        let ids: Vec<i32> = prompt_ids.iter().map(|&id| id.min(i32::MAX as u32) as i32).collect();
        let mut prompt_emb = crate::host_vec(&self.weights.decoder.embed_ids(&ids, &Default::default()));
        for (j, &pos) in audio_positions.iter().enumerate() {
            if j < audio_seq_len && pos < prompt_len {
                prompt_emb[pos * dh..(pos + 1) * dh].copy_from_slice(&enc_host[j * dh..(j + 1) * dh]);
            }
        }
        Ok((prompt_emb, audio_seq_len))
    }

    /// Prompt suffix with the vocabulary appended to the instruction as
    /// upstream's hotword hint (transcribe.cpp `moss_prompt_suffix`):
    /// "热词提示：{terms}" after a Chinese instruction, " Hotwords: {terms}"
    /// otherwise, terms fitted to `budget` tokens.
    fn prompt_suffix(&self, params: &RunParams, budget: usize) -> Result<Vec<u32>, SessionError> {
        let hp = &self.hp;
        if !self.hotword_suffix_ok {
            eprintln!("moss: this GGUF has no instruction split; ignoring the vocabulary");
            return Ok(hp.prompt_suffix_tokens.clone());
        }
        let terms = transcribe_core::prompting::terms(&params.phrases);
        let cjk = hp.prompt_instruction.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        let lead = if cjk { "热词提示：" } else { " Hotwords: " };
        let fit = transcribe_core::prompting::fit_terms_and_context(
            &self.tok,
            &terms,
            &transcribe_core::prompting::TermsFormat { lead, sep: ", ", trail: "" },
            "",
            budget,
            &|t| Ok(self.tok.encode(t)?),
        )?;
        if let Some(w) = &fit.warning {
            eprintln!("moss: {w}");
        }
        if fit.n_terms == 0 {
            return Ok(hp.prompt_suffix_tokens.clone());
        }
        let instr = self.tok.encode(&format!("{}{}", hp.prompt_instruction, fit.terms_text))?;
        let mut out = hp.prompt_instruction_head_tokens.clone();
        out.extend(instr.iter().map(|&i| i as u32));
        out.extend_from_slice(&hp.prompt_instruction_tail_tokens);
        Ok(out)
    }

    /// Encoder, prompt and prefill of one clip (`audio_ms < 0`: empty clip,
    /// nothing to decode).
    #[allow(clippy::type_complexity)]
    fn prepare(&mut self, audio: &[f32], params: &RunParams) -> Result<(crate::qwen3_asr::BatchSeq<B::Host>, (i64, std::time::Instant)), SessionError> {
        let t0 = std::time::Instant::now();
        // transcribe.cpp's budget: room for the [t]/[Sxx] markers, at least
        // K_MAX_NEW, within the context (set below once the prompt is known).
        let max_new = params.max_tokens;
        if audio.is_empty() {
            let seq = crate::qwen3_asr::BatchSeq { kv: KvCache::new(0), pos: 0, next: self.hp.eos_token_id as i32, generated: Vec::new(), max_new: 0 };
            return Ok((seq, (-1, t0)));
        }
        let audio_ms = (audio.len() as i64 * 1000) / self.hp.fe_sample_rate as i64;
        let (prompt_emb, t_enc) = self.prompt_rows(audio, params)?;
        let dh = self.hp.dec_hidden;
        let prompt_len = prompt_emb.len() / dh;
        let ceiling = self.hp.dec_max_position_embeddings;
        if prompt_len + K_MAX_NEW > ceiling {
            return Err(SessionError::Other(format!("moss: input too long — {prompt_len} prompt + {K_MAX_NEW} generation exceed the {ceiling}-token context")));
        }
        let max_new = max_new.unwrap_or_else(|| (2 * t_enc + 128).max(K_MAX_NEW)).min(ceiling - prompt_len);

        let mut cache = KvCache::new(self.hp.dec_n_layers);
        let x0: Tensor<B::Host, 2> = Tensor::from_data(TensorData::new(prompt_emb, [prompt_len, dh]), &Default::default());
        let logits = self.weights.decoder.forward_last_logits(x0, 0, &mut cache, &Default::default())?;
        let mut rng = crate::SampleRng::new(0x4d4f_5353_0001);
        let next = crate::sample_f32(&logits, params.temperature, &mut rng);
        let seq = crate::qwen3_asr::BatchSeq { kv: cache, pos: prompt_len, next, generated: Vec::new(), max_new };
        Ok((seq, (audio_ms, t0)))
    }
}

/// Token ids of a MOSS transcript as the model emits them: the canonical
/// encoding except that every speaker tag (`[S01]`, a `[` followed by a
/// letter) starts a new piece — MOSS writes `]` `[S` where BPE over the whole
/// string would merge `][` `S`. Timestamps (`[` + digit) stay inside their
/// piece (`,[`, `][` merge as usual).
fn encode_marked(tok: &Tokenizer, text: &str) -> Result<Vec<i32>, SessionError> {
    let starts_tag = |s: &str| s.starts_with('[') && s[1..].chars().next().is_some_and(char::is_alphabetic);
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let cut = rest.char_indices().skip(1).find(|&(i, _)| starts_tag(&rest[i..])).map_or(rest.len(), |(i, _)| i);
        out.extend(tok.encode(&rest[..cut])?);
        rest = &rest[cut..];
    }
    Ok(out)
}

impl crate::lora_train::PromptFamily for Moss<transcribe_core::backend::Cpu> {
    fn decoder(&self) -> &Qwen3Decoder<transcribe_core::backend::Cpu> {
        &self.weights.decoder
    }

    /// Targets are in MOSS's own output format (`[t0][S01]text[t1]...`):
    /// plain text would teach it to drop timestamps and speakers.
    fn train_example(&self, audio: &[f32], text: &str, _language: Option<&str>) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, Vec<i32>), SessionError> {
        if audio.is_empty() {
            return Err(SessionError::Other("moss: empty training clip".into()));
        }
        let mut targets = encode_marked(&self.tok, text.trim())?;
        targets.push(self.hp.eos_token_id as i32);
        Ok((vec![crate::qwen3_asr::PromptPiece::Rows(self.prompt_rows(audio, &RunParams::default())?.0)], targets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_diarized_transcript_turns() {
        let raw = "[0.48][S01]Welcome.[1.66][1.70][S02]Thanks for having me.[3.20]";
        let (segs, text) = parse_diarized_transcript(raw, 4000).unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("S01"));
        assert!((segs[0].start - 0.48).abs() < 1e-6);
        assert!((segs[0].end - 1.66).abs() < 1e-6);
        assert_eq!(segs[0].text, "Welcome.");
        assert_eq!(segs[1].speaker.as_deref(), Some("S02"));
        assert!((segs[1].start - 1.70).abs() < 1e-6);
        assert!((segs[1].end - 3.20).abs() < 1e-6);
        assert_eq!(segs[1].text, "Thanks for having me.");
        assert_eq!(text, "Welcome. Thanks for having me.");
    }

    #[test]
    fn test_parse_diarized_transcript_verbatim_brackets() {
        let raw = "[0.10][S01]See [42] and [S0] here.[2.00]";
        let (segs, text) = parse_diarized_transcript(raw, 2000).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "See [42] and [S0] here.");
        assert_eq!(text, "See [42] and [S0] here.");
    }

    #[test]
    fn test_parse_diarized_transcript_no_turns_returns_none() {
        assert!(parse_diarized_transcript("Plain text without turns", 1000).is_none());
    }
}
