//! Family-specific C ABI extensions (`include/transcribe/{whisper,parakeet,voxtral_realtime,moonshine_streaming}.h`).

use std::ffi::{c_char, c_int, CStr};

use crate::sys::*;
use crate::{init_sized, model_ref, sess_ref, write_sized, zeroed};
use transcribe_core::session::{
    MoonshineStreamingStreamExt, ParakeetBufferedStreamExt, ParakeetStreamExt, StreamExt,
    VoxtralRealtimeStreamExt, WhisperPromptCondition, WhisperRunExt,
};

pub const TRANSCRIBE_EXT_KIND_WHISPER_RUN: u32 = 0x4E524857;
pub const TRANSCRIBE_EXT_KIND_PARAKEET_STREAM: u32 = 0x54534B50;
pub const TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM: u32 = 0x53424B50;
pub const TRANSCRIBE_EXT_KIND_VOXTRAL_REALTIME_STREAM: u32 = 0x54535256;
pub const TRANSCRIBE_EXT_KIND_MOONSHINE_STREAMING_STREAM: u32 = 0x5453534D;
/// 'SFDR' (include/transcribe/sortformer.h, DIARIZE_RUN slot).
pub const TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE: u32 = 0x52444653;
/// 'N3DD' (include/transcribe/nemotron3_diar.h, DIARIZE_RUN slot).
pub const TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE: u32 = 0x4444334E;

/// `struct transcribe_sortformer_diarize_ext`: `preset` is
/// `transcribe_sortformer_preset` (0 DEFAULT .. 3 LOW_LATENCY).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_sortformer_diarize_ext {
    pub ext: transcribe_ext,
    pub preset: i32,
}

/// `struct transcribe_nemotron3_diar_diarize_ext`: `preset` is
/// `transcribe_nemotron3_diar_preset` (0 DEFAULT .. 4 ULTRA_LOW_LATENCY).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_nemotron3_diar_diarize_ext {
    pub ext: transcribe_ext,
    pub preset: i32,
}

pub const TRANSCRIBE_WHISPER_PROMPT_FIRST_SEGMENT: u32 = 0;
pub const TRANSCRIBE_WHISPER_PROMPT_ALL_SEGMENTS: u32 = 1;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_whisper_run_ext {
    pub ext: transcribe_ext,
    pub initial_prompt: *const c_char,
    pub prompt_tokens: *const i32,
    pub n_prompt_tokens: usize,
    pub prompt_condition: u32,
    pub condition_on_prev_tokens: bool,
    pub max_prev_context_tokens: i32,
    pub temperature: f32,
    pub temperature_inc: f32,
    pub compression_ratio_thold: f32,
    pub logprob_thold: f32,
    pub no_speech_thold: f32,
    pub seed: u32,
    pub max_initial_timestamp: f32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_whisper_chunk_trace {
    pub struct_size: u64,
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub temperature_used: f32,
    pub compression_ratio: f32,
    pub avg_logprob: f32,
    pub no_speech_prob: f32,
    pub no_speech_triggered: bool,
    pub n_fallbacks: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_parakeet_stream_ext {
    pub ext: transcribe_ext,
    pub att_context_right: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_parakeet_buffered_stream_ext {
    pub ext: transcribe_ext,
    pub left_ms: i32,
    pub chunk_ms: i32,
    pub right_ms: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_voxtral_realtime_stream_ext {
    pub ext: transcribe_ext,
    pub num_delay_tokens: i32,
    pub min_decode_interval_ms: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_moonshine_streaming_stream_ext {
    pub ext: transcribe_ext,
    pub min_decode_interval_ms: i32,
}

// ---------------------------------------------------------------------------
// Generic extension checks
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn transcribe_ext_check(
    ext: *const transcribe_ext,
    expected_kind: u32,
    min_size: u64,
) -> transcribe_status {
    if ext.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let hdr = *ext;
    if hdr.size < min_size || hdr.size < std::mem::size_of::<transcribe_ext>() as u64 {
        return TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
    }
    if hdr.kind != expected_kind {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    TRANSCRIBE_OK
}

#[no_mangle]
pub extern "C" fn transcribe_model_accepts_ext_kind(
    model: *const transcribe_model,
    slot: transcribe_ext_slot,
    kind: u32,
) -> bool {
    let Some(m) = model_ref(model) else { return false };
    let arch = m.arch.to_str().unwrap_or("");
    match (arch, slot, kind) {
        ("whisper", TRANSCRIBE_EXT_SLOT_RUN, TRANSCRIBE_EXT_KIND_WHISPER_RUN) => true,
        ("parakeet", TRANSCRIBE_EXT_SLOT_STREAM, TRANSCRIBE_EXT_KIND_PARAKEET_STREAM)
        | ("parakeet", TRANSCRIBE_EXT_SLOT_STREAM, TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM) => true,
        ("voxtral_realtime", TRANSCRIBE_EXT_SLOT_STREAM, TRANSCRIBE_EXT_KIND_VOXTRAL_REALTIME_STREAM) => true,
        ("moonshine_streaming", TRANSCRIBE_EXT_SLOT_STREAM, TRANSCRIBE_EXT_KIND_MOONSHINE_STREAMING_STREAM) => true,
        ("sortformer", TRANSCRIBE_EXT_SLOT_DIARIZE_RUN, TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE) => true,
        ("nemotron3_diar", TRANSCRIBE_EXT_SLOT_DIARIZE_RUN, TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Init functions
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn transcribe_sortformer_diarize_ext_init(ext: *mut transcribe_sortformer_diarize_ext) {
    if ext.is_null() {
        return;
    }
    std::ptr::write_bytes(ext as *mut u8, 0, std::mem::size_of::<transcribe_sortformer_diarize_ext>());
    (*ext).ext.size = std::mem::size_of::<transcribe_sortformer_diarize_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE;
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_nemotron3_diar_diarize_ext_init(ext: *mut transcribe_nemotron3_diar_diarize_ext) {
    if ext.is_null() {
        return;
    }
    std::ptr::write_bytes(ext as *mut u8, 0, std::mem::size_of::<transcribe_nemotron3_diar_diarize_ext>());
    (*ext).ext.size = std::mem::size_of::<transcribe_nemotron3_diar_diarize_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE;
}

/// The diarize preset carried by `transcribe_diarize_params::family` for
/// `arch` (0 when `family` is NULL). A kind for another family, a short
/// struct or an out-of-range preset is rejected before anything runs.
pub(crate) unsafe fn parse_diarize_ext(family: *const transcribe_ext, arch: &str) -> Result<u32, transcribe_status> {
    if family.is_null() {
        return Ok(0);
    }
    let (kind, size, max) = match arch {
        "sortformer" => (TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE, std::mem::size_of::<transcribe_sortformer_diarize_ext>(), 3),
        "nemotron3_diar" => (TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE, std::mem::size_of::<transcribe_nemotron3_diar_diarize_ext>(), 4),
        _ => return Err(TRANSCRIBE_ERR_INVALID_ARG),
    };
    let st = transcribe_ext_check(family, kind, size as u64);
    if st != TRANSCRIBE_OK {
        return Err(st);
    }
    // Both structs are `{ transcribe_ext, int preset }` (same layout); the
    // preset is read as a raw int so an out-of-range value never becomes an enum.
    let preset = (*(family as *const transcribe_sortformer_diarize_ext)).preset;
    if !(0..=max).contains(&preset) {
        return Err(TRANSCRIBE_ERR_INVALID_ARG);
    }
    Ok(preset as u32)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_whisper_run_ext_init(ext: *mut transcribe_whisper_run_ext) {
    if ext.is_null() {
        return;
    }
    std::ptr::write_bytes(ext as *mut u8, 0, std::mem::size_of::<transcribe_whisper_run_ext>());
    (*ext).ext.size = std::mem::size_of::<transcribe_whisper_run_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_WHISPER_RUN;
    (*ext).prompt_condition = TRANSCRIBE_WHISPER_PROMPT_FIRST_SEGMENT;
    (*ext).condition_on_prev_tokens = true;
    (*ext).max_prev_context_tokens = 223;
    (*ext).temperature = 0.0;
    (*ext).temperature_inc = 0.2;
    (*ext).compression_ratio_thold = 2.4;
    (*ext).logprob_thold = -1.0;
    (*ext).no_speech_thold = 0.6;
    (*ext).seed = 0;
    (*ext).max_initial_timestamp = 1.0;
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_whisper_chunk_trace_init(out: *mut transcribe_whisper_chunk_trace) {
    init_sized(out)
}

#[no_mangle]
pub extern "C" fn transcribe_get_whisper_chunk_count(session: *const transcribe_session) -> c_int {
    sess_ref(session).map_or(0, |s| s.inner.whisper_chunk_traces().len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_get_whisper_chunk_trace(
    session: *const transcribe_session,
    i: c_int,
    out_trace: *mut transcribe_whisper_chunk_trace,
) -> transcribe_status {
    if out_trace.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let size = *(out_trace as *const u64);
    if size == 0 {
        return TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
    }
    let Some(s) = sess_ref(session) else {
        return TRANSCRIBE_OK;
    };
    let traces = s.inner.whisper_chunk_traces();
    let Some(tr) = usize::try_from(i).ok().and_then(|idx| traces.get(idx)) else {
        return TRANSCRIBE_OK;
    };
    let mut o: transcribe_whisper_chunk_trace = zeroed();
    o.t0_ms = tr.t0_ms;
    o.t1_ms = tr.t1_ms;
    o.temperature_used = tr.temperature_used;
    o.compression_ratio = tr.compression_ratio;
    o.avg_logprob = tr.avg_logprob;
    o.no_speech_prob = tr.no_speech_prob;
    o.no_speech_triggered = tr.no_speech_triggered;
    o.n_fallbacks = tr.n_fallbacks;
    write_sized(out_trace, o)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_parakeet_stream_ext_init(ext: *mut transcribe_parakeet_stream_ext) {
    if ext.is_null() {
        return;
    }
    (*ext).ext.size = std::mem::size_of::<transcribe_parakeet_stream_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_PARAKEET_STREAM;
    (*ext).att_context_right = -1;
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_parakeet_buffered_stream_ext_init(
    ext: *mut transcribe_parakeet_buffered_stream_ext,
) {
    if ext.is_null() {
        return;
    }
    (*ext).ext.size = std::mem::size_of::<transcribe_parakeet_buffered_stream_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM;
    (*ext).left_ms = -1;
    (*ext).chunk_ms = -1;
    (*ext).right_ms = -1;
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_voxtral_realtime_stream_ext_init(
    ext: *mut transcribe_voxtral_realtime_stream_ext,
) {
    if ext.is_null() {
        return;
    }
    (*ext).ext.size = std::mem::size_of::<transcribe_voxtral_realtime_stream_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_VOXTRAL_REALTIME_STREAM;
    (*ext).num_delay_tokens = -1;
    (*ext).min_decode_interval_ms = -1;
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_moonshine_streaming_stream_ext_init(
    ext: *mut transcribe_moonshine_streaming_stream_ext,
) {
    if ext.is_null() {
        return;
    }
    (*ext).ext.size = std::mem::size_of::<transcribe_moonshine_streaming_stream_ext>() as u64;
    (*ext).ext.kind = TRANSCRIBE_EXT_KIND_MOONSHINE_STREAMING_STREAM;
    (*ext).min_decode_interval_ms = -1;
}

// ---------------------------------------------------------------------------
// Parsers for RunParams::whisper and StreamConfig::ext
// ---------------------------------------------------------------------------

pub(crate) unsafe fn parse_whisper_run_ext(
    ext: *const transcribe_ext,
    arch: &str,
    rp: &mut transcribe_core::session::RunParams,
) -> Result<(), transcribe_status> {
    if ext.is_null() {
        return Ok(());
    }
    if arch != "whisper" {
        return Err(TRANSCRIBE_ERR_INVALID_ARG);
    }
    let st = transcribe_ext_check(
        ext,
        TRANSCRIBE_EXT_KIND_WHISPER_RUN,
        std::mem::size_of::<transcribe_whisper_run_ext>() as u64,
    );
    if st != TRANSCRIBE_OK {
        return Err(st);
    }
    let w = *(ext as *const transcribe_whisper_run_ext);
    let prompt_condition = match w.prompt_condition {
        TRANSCRIBE_WHISPER_PROMPT_FIRST_SEGMENT => WhisperPromptCondition::FirstSegment,
        TRANSCRIBE_WHISPER_PROMPT_ALL_SEGMENTS => {
            if !w.condition_on_prev_tokens {
                return Err(TRANSCRIBE_ERR_INVALID_ARG);
            }
            WhisperPromptCondition::AllSegments
        }
        _ => return Err(TRANSCRIBE_ERR_INVALID_ARG),
    };
    let prompt_tokens = if !w.prompt_tokens.is_null() {
        Some(std::slice::from_raw_parts(w.prompt_tokens, w.n_prompt_tokens).to_vec())
    } else {
        None
    };
    if prompt_tokens.is_none() && !w.initial_prompt.is_null() {
        let s = CStr::from_ptr(w.initial_prompt).to_string_lossy().into_owned();
        if !s.is_empty() {
            rp.prompt = Some(s);
        }
    }
    if w.temperature.is_finite() && w.temperature >= 0.0 {
        rp.temperature = w.temperature;
    }
    rp.condition_on_prev = w.condition_on_prev_tokens;
    rp.whisper = Some(WhisperRunExt {
        prompt_tokens,
        prompt_condition,
        max_prev_context_tokens: (w.max_prev_context_tokens > 0).then_some(w.max_prev_context_tokens as usize),
        temperature_inc: w.temperature_inc,
        compression_ratio_thold: w.compression_ratio_thold,
        logprob_thold: w.logprob_thold,
        no_speech_thold: w.no_speech_thold,
        seed: w.seed,
        max_initial_timestamp: w.max_initial_timestamp,
    });
    Ok(())
}

pub(crate) unsafe fn parse_stream_ext(
    ext: *const transcribe_ext,
    arch: &str,
) -> Result<Option<StreamExt>, transcribe_status> {
    if ext.is_null() {
        return Ok(None);
    }
    let hdr = *ext;
    match hdr.kind {
        TRANSCRIBE_EXT_KIND_PARAKEET_STREAM => {
            if arch != "parakeet" {
                return Err(TRANSCRIBE_ERR_INVALID_ARG);
            }
            let st = transcribe_ext_check(ext, hdr.kind, std::mem::size_of::<transcribe_parakeet_stream_ext>() as u64);
            if st != TRANSCRIBE_OK {
                return Err(st);
            }
            let p = *(ext as *const transcribe_parakeet_stream_ext);
            Ok(Some(StreamExt::Parakeet(ParakeetStreamExt {
                att_context_right: (p.att_context_right >= 0).then_some(p.att_context_right),
            })))
        }
        TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM => {
            if arch != "parakeet" {
                return Err(TRANSCRIBE_ERR_INVALID_ARG);
            }
            let st = transcribe_ext_check(
                ext,
                hdr.kind,
                std::mem::size_of::<transcribe_parakeet_buffered_stream_ext>() as u64,
            );
            if st != TRANSCRIBE_OK {
                return Err(st);
            }
            let p = *(ext as *const transcribe_parakeet_buffered_stream_ext);
            Ok(Some(StreamExt::ParakeetBuffered(ParakeetBufferedStreamExt {
                left_ms: (p.left_ms >= 0).then_some(p.left_ms),
                chunk_ms: (p.chunk_ms >= 0).then_some(p.chunk_ms),
                right_ms: (p.right_ms >= 0).then_some(p.right_ms),
            })))
        }
        TRANSCRIBE_EXT_KIND_VOXTRAL_REALTIME_STREAM => {
            if arch != "voxtral_realtime" {
                return Err(TRANSCRIBE_ERR_INVALID_ARG);
            }
            let st = transcribe_ext_check(
                ext,
                hdr.kind,
                std::mem::size_of::<transcribe_voxtral_realtime_stream_ext>() as u64,
            );
            if st != TRANSCRIBE_OK {
                return Err(st);
            }
            let v = *(ext as *const transcribe_voxtral_realtime_stream_ext);
            Ok(Some(StreamExt::VoxtralRealtime(VoxtralRealtimeStreamExt {
                num_delay_tokens: (v.num_delay_tokens >= 0).then_some(v.num_delay_tokens),
                min_decode_interval_ms: (v.min_decode_interval_ms >= 0).then_some(v.min_decode_interval_ms),
            })))
        }
        TRANSCRIBE_EXT_KIND_MOONSHINE_STREAMING_STREAM => {
            if arch != "moonshine_streaming" {
                return Err(TRANSCRIBE_ERR_INVALID_ARG);
            }
            let st = transcribe_ext_check(
                ext,
                hdr.kind,
                std::mem::size_of::<transcribe_moonshine_streaming_stream_ext>() as u64,
            );
            if st != TRANSCRIBE_OK {
                return Err(st);
            }
            let m = *(ext as *const transcribe_moonshine_streaming_stream_ext);
            Ok(Some(StreamExt::MoonshineStreaming(MoonshineStreamingStreamExt {
                min_decode_interval_ms: (m.min_decode_interval_ms >= 0).then_some(m.min_decode_interval_ms),
            })))
        }
        _ => Err(TRANSCRIBE_ERR_INVALID_ARG),
    }
}
