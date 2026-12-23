//! Non-ASR role C ABI entry points: VAD, Diarize, LangID, Turn
//! (`include/transcribe/{vad,diarize,langid,turn}.h`).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::time::Instant;

use crate::sys::*;
use crate::{
    cstring, guard, init_sized, load, model_ref, read_sized, speaker_id, status_of,
    write_sized, zeroed, Model,
};
use transcribe_core::session::{LangidCandidate, Session, VadParams, VadSegment};
use transcribe_models::KvType;

// ===========================================================================
// Shared role helper
// ===========================================================================

pub(crate) fn roles_for_arch(arch: &str) -> u32 {
    match arch {
        "silero_vad" => TRANSCRIBE_ROLE_VAD,
        "sortformer" | "nemotron3_diar" => TRANSCRIBE_ROLE_DIARIZE,
        "ecapa_tdnn" => TRANSCRIBE_ROLE_LANGID,
        "smart_turn" => TRANSCRIBE_ROLE_TURN,
        "sava" => TRANSCRIBE_ROLE_TURN | TRANSCRIBE_ROLE_VAD,
        _ => TRANSCRIBE_ROLE_ASR,
    }
}

fn open_role_inner(m: &Model, n_threads: i32) -> Result<Box<dyn Session>, transcribe_status> {
    if n_threads < 0 {
        return Err(TRANSCRIBE_ERR_INVALID_ARG);
    }
    if n_threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n_threads as usize).build_global();
    }
    let preloaded = m.preloaded.lock().ok().and_then(|mut g| g.take());
    match preloaded {
        Some(s) => Ok(s),
        None => load(&m.path, m.backend, m.gpu_device, KvType::Auto),
    }
}

// ===========================================================================
// VAD (`include/transcribe/vad.h`)
// ===========================================================================

#[repr(C)]
pub struct transcribe_vad_session {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_vad_info {
    pub struct_size: u64,
    pub sample_rate: i32,
    pub frame_samples: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_vad_session_params {
    pub struct_size: u64,
    pub n_threads: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_vad_params {
    pub struct_size: u64,
    pub threshold: f64,
    pub neg_threshold: f64,
    pub min_speech_ms: i32,
    pub min_silence_ms: i32,
    pub speech_pad_ms: i32,
    pub max_speech_ms: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_vad_result {
    pub struct_size: u64,
    pub n_probs: i32,
    pub first_frame: i64,
    pub n_segments: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_vad_segment {
    pub struct_size: u64,
    pub start_sample: i64,
    pub end_sample: i64,
}

struct VadSess {
    inner: Box<dyn Session>,
    model: *mut Model,
    abort: Option<(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void)>,
    segments: Vec<VadSegment>,
    probs: Vec<f32>,
    first_frame: i64,
    stream_buf: Vec<f32>,
    stream_frames: i64,
    decode_ms: f32,
}

fn vad_ref<'a>(s: *const transcribe_vad_session) -> Option<&'a VadSess> {
    unsafe { (s as *const VadSess).as_ref() }
}
fn vad_mut<'a>(s: *mut transcribe_vad_session) -> Option<&'a mut VadSess> {
    unsafe { (s as *mut VadSess).as_mut() }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_info_init(out: *mut transcribe_vad_info) {
    init_sized(out)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_session_params_init(p: *mut transcribe_vad_session_params) {
    init_sized(p)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_params_init(p: *mut transcribe_vad_params) {
    if p.is_null() {
        return;
    }
    (*p).struct_size = std::mem::size_of::<transcribe_vad_params>() as u64;
    (*p).threshold = 0.5;
    (*p).neg_threshold = -1.0;
    (*p).min_speech_ms = 250;
    (*p).min_silence_ms = 100;
    (*p).speech_pad_ms = 30;
    (*p).max_speech_ms = 0;
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_result_init(out: *mut transcribe_vad_result) {
    init_sized(out)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_segment_init(out: *mut transcribe_vad_segment) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_get_info(
    model: *const transcribe_model,
    out: *mut transcribe_vad_info,
) -> transcribe_status {
    let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let arch = m.arch.to_str().unwrap_or("");
    if roles_for_arch(arch) & TRANSCRIBE_ROLE_VAD == 0 {
        return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
    }
    let mut info: transcribe_vad_info = zeroed();
    info.sample_rate = 16000;
    info.frame_samples = if arch == "silero_vad" { 512 } else { 160 };
    write_sized(out, info)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_session_init(
    model: *mut transcribe_model,
    params: *const transcribe_vad_session_params,
    out_session: *mut *mut transcribe_vad_session,
) -> transcribe_status {
    guard(|| {
        if out_session.is_null() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        *out_session = std::ptr::null_mut();
        let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if roles_for_arch(m.arch.to_str().unwrap_or("")) & TRANSCRIBE_ROLE_VAD == 0 {
            return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
        }
        let mut defs: transcribe_vad_session_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_vad_session_params>() as u64;
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let inner = match open_role_inner(m, p.n_threads) {
            Ok(s) => s,
            Err(st) => return st,
        };
        let sess = Box::new(VadSess {
            inner,
            model: model as *mut Model,
            abort: None,
            segments: Vec::new(),
            probs: Vec::new(),
            first_frame: 0,
            stream_buf: Vec::new(),
            stream_frames: 0,
            decode_ms: 0.0,
        });
        *out_session = Box::into_raw(sess) as *mut transcribe_vad_session;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_session_free(session: *mut transcribe_vad_session) {
    if !session.is_null() {
        drop(Box::from_raw(session as *mut VadSess));
    }
}

#[no_mangle]
pub extern "C" fn transcribe_vad_set_abort_callback(
    session: *mut transcribe_vad_session,
    cb: transcribe_abort_callback,
    user_data: *mut c_void,
) {
    if let Some(s) = vad_mut(session) {
        s.abort = cb.map(|f| (f, user_data));
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_run(
    session: *mut transcribe_vad_session,
    pcm: *const f32,
    n_samples: c_int,
    params: *const transcribe_vad_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = vad_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if pcm.is_null() || n_samples <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let audio = std::slice::from_raw_parts(pcm, n_samples as usize);
        if audio.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let mut defs: transcribe_vad_params = zeroed();
        transcribe_vad_params_init(&mut defs);
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        if !(0.0..=1.0).contains(&p.threshold)
            || p.min_speech_ms < 0
            || p.min_silence_ms < 0
            || p.speech_pad_ms < 0
            || p.max_speech_ms < 0
        {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if s.abort.is_some_and(|(cb, ud)| cb(ud)) {
            s.segments.clear();
            s.probs.clear();
            return TRANSCRIBE_ERR_ABORTED;
        }
        let vp = VadParams {
            threshold: p.threshold,
            neg_threshold: p.neg_threshold,
            min_speech_ms: p.min_speech_ms as i64,
            min_silence_ms: p.min_silence_ms as i64,
            speech_pad_ms: p.speech_pad_ms as i64,
            max_speech_ms: p.max_speech_ms as i64,
        };
        s.stream_buf.clear();
        s.stream_frames = 0;
        let t0 = Instant::now();
        match s.inner.vad(audio, &vp) {
            Ok(segs) => {
                s.decode_ms = t0.elapsed().as_secs_f32() * 1e3;
                s.segments = segs;
                s.probs.clear();
                s.first_frame = 0;
                TRANSCRIBE_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_stream_feed(
    session: *mut transcribe_vad_session,
    pcm: *const f32,
    n_samples: c_int,
) -> transcribe_status {
    guard(|| {
        let Some(s) = vad_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if n_samples < 0 || (n_samples > 0 && pcm.is_null()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let chunk = if n_samples == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(pcm, n_samples as usize)
        };
        if chunk.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        s.stream_buf.extend_from_slice(chunk);
        let frame = 512usize;
        let n_complete = s.stream_buf.len() / frame;
        s.first_frame = s.stream_frames;
        s.probs.clear();
        s.segments.clear();
        if n_complete == 0 {
            return TRANSCRIBE_OK;
        }
        let take = n_complete * frame;
        let slice: Vec<f32> = s.stream_buf.drain(..take).collect();
        let t0 = Instant::now();
        match s.inner.vad(&slice, &VadParams::default()) {
            Ok(segs) => {
                s.decode_ms = t0.elapsed().as_secs_f32() * 1e3;
                // Synthesize per-frame binary speech indicator from returned segments.
                s.probs = vec![0.0; n_complete];
                for seg in segs {
                    let f0 = (seg.start_sample.max(0) as usize) / frame;
                    let f1 = ((seg.end_sample.max(0) as usize) + frame - 1) / frame;
                    for p in &mut s.probs[f0.min(n_complete)..f1.min(n_complete)] {
                        *p = 1.0;
                    }
                }
                s.stream_frames += n_complete as i64;
                TRANSCRIBE_OK
            }
            Err(e) => {
                s.stream_buf.clear();
                s.stream_frames = 0;
                status_of(&e)
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_stream_flush(session: *mut transcribe_vad_session) -> transcribe_status {
    guard(|| {
        let Some(s) = vad_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        s.first_frame = s.stream_frames;
        s.probs.clear();
        s.segments.clear();
        if !s.stream_buf.is_empty() {
            let mut rem = std::mem::take(&mut s.stream_buf);
            if rem.len() < 512 {
                rem.resize(512, 0.0);
            }
            if let Ok(segs) = s.inner.vad(&rem, &VadParams::default()) {
                s.probs = vec![if segs.is_empty() { 0.0 } else { 1.0 }];
            }
        }
        s.stream_frames = 0;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub extern "C" fn transcribe_vad_stream_reset(session: *mut transcribe_vad_session) {
    if let Some(s) = vad_mut(session) {
        s.stream_buf.clear();
        s.stream_frames = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_get_result(
    session: *const transcribe_vad_session,
    out: *mut transcribe_vad_result,
) -> transcribe_status {
    let Some(s) = vad_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut r: transcribe_vad_result = zeroed();
    r.n_probs = s.probs.len() as i32;
    r.first_frame = s.first_frame;
    r.n_segments = s.segments.len() as i32;
    write_sized(out, r)
}

#[no_mangle]
pub extern "C" fn transcribe_vad_probs(session: *const transcribe_vad_session) -> *const f32 {
    vad_ref(session).filter(|s| !s.probs.is_empty()).map_or(std::ptr::null(), |s| s.probs.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_get_segment(
    session: *const transcribe_vad_session,
    i: c_int,
    out: *mut transcribe_vad_segment,
) -> transcribe_status {
    let Some(s) = vad_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut o: transcribe_vad_segment = zeroed();
    if let Some(seg) = usize::try_from(i).ok().and_then(|idx| s.segments.get(idx)) {
        o.start_sample = seg.start_sample;
        o.end_sample = seg.end_sample;
    }
    write_sized(out, o)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_vad_get_timings(
    session: *const transcribe_vad_session,
    out: *mut transcribe_timings,
) -> transcribe_status {
    let Some(s) = vad_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut t: transcribe_timings = zeroed();
    t.load_ms = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    t.decode_ms = s.decode_ms;
    write_sized(out, t)
}

// ===========================================================================
// DIARIZE (`include/transcribe/diarize.h`)
// ===========================================================================

#[repr(C)]
pub struct transcribe_diarize_session {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_diarize_info {
    pub struct_size: u64,
    pub sample_rate: i32,
    pub max_speakers: i32,
    pub supports_streaming: bool,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_diarize_session_params {
    pub struct_size: u64,
    pub n_threads: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_diarize_params {
    pub struct_size: u64,
    pub family: *const transcribe_ext,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_diarize_result {
    pub struct_size: u64,
    pub processed_ms: i64,
    pub n_segments: i32,
}

struct DiarSeg {
    t0_ms: i64,
    t1_ms: i64,
    speaker_id: i32,
    p: f32,
}

struct DiarizeSess {
    inner: Box<dyn Session>,
    model: *mut Model,
    abort: Option<(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void)>,
    segs: Vec<DiarSeg>,
    processed_ms: i64,
    stream_active: bool,
    stream_pcm: Vec<f32>,
    decode_ms: f32,
}

fn diar_ref<'a>(s: *const transcribe_diarize_session) -> Option<&'a DiarizeSess> {
    unsafe { (s as *const DiarizeSess).as_ref() }
}
fn diar_mut<'a>(s: *mut transcribe_diarize_session) -> Option<&'a mut DiarizeSess> {
    unsafe { (s as *mut DiarizeSess).as_mut() }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_info_init(out: *mut transcribe_diarize_info) {
    init_sized(out)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_session_params_init(p: *mut transcribe_diarize_session_params) {
    init_sized(p)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_params_init(p: *mut transcribe_diarize_params) {
    init_sized(p)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_result_init(out: *mut transcribe_diarize_result) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_get_info(
    model: *const transcribe_model,
    out: *mut transcribe_diarize_info,
) -> transcribe_status {
    let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let arch = m.arch.to_str().unwrap_or("");
    if roles_for_arch(arch) & TRANSCRIBE_ROLE_DIARIZE == 0 {
        return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
    }
    let mut info: transcribe_diarize_info = zeroed();
    info.sample_rate = 16000;
    info.max_speakers = 4;
    info.supports_streaming = true;
    write_sized(out, info)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_session_init(
    model: *mut transcribe_model,
    params: *const transcribe_diarize_session_params,
    out_session: *mut *mut transcribe_diarize_session,
) -> transcribe_status {
    guard(|| {
        if out_session.is_null() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        *out_session = std::ptr::null_mut();
        let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if roles_for_arch(m.arch.to_str().unwrap_or("")) & TRANSCRIBE_ROLE_DIARIZE == 0 {
            return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
        }
        let mut defs: transcribe_diarize_session_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_diarize_session_params>() as u64;
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let inner = match open_role_inner(m, p.n_threads) {
            Ok(s) => s,
            Err(st) => return st,
        };
        let sess = Box::new(DiarizeSess {
            inner,
            model: model as *mut Model,
            abort: None,
            segs: Vec::new(),
            processed_ms: 0,
            stream_active: false,
            stream_pcm: Vec::new(),
            decode_ms: 0.0,
        });
        *out_session = Box::into_raw(sess) as *mut transcribe_diarize_session;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_session_free(session: *mut transcribe_diarize_session) {
    if !session.is_null() {
        drop(Box::from_raw(session as *mut DiarizeSess));
    }
}

#[no_mangle]
pub extern "C" fn transcribe_diarize_set_abort_callback(
    session: *mut transcribe_diarize_session,
    cb: transcribe_abort_callback,
    user_data: *mut c_void,
) {
    if let Some(s) = diar_mut(session) {
        s.abort = cb.map(|f| (f, user_data));
    }
}

/// Parse the family diarize extension and hand its preset to the model.
unsafe fn apply_diarize_preset(s: &mut DiarizeSess, family: *const transcribe_ext) -> Result<(), transcribe_status> {
    let arch = s.inner.arch();
    let preset = crate::ext::parse_diarize_ext(family, arch)?;
    s.inner.set_diarize_preset(preset).map_err(|e| status_of(&e))
}

fn run_diarize_into(s: &mut DiarizeSess, audio: &[f32]) -> transcribe_status {
    let t0 = Instant::now();
    match s.inner.diarize(audio) {
        Ok(segs) => {
            s.decode_ms = t0.elapsed().as_secs_f32() * 1e3;
            s.processed_ms = ((audio.len() as f64) * 1000.0 / 16000.0).round() as i64;
            s.segs = segs
                .iter()
                .map(|seg| DiarSeg {
                    t0_ms: (seg.start * 1000.0).round() as i64,
                    t1_ms: (seg.end * 1000.0).round() as i64,
                    speaker_id: speaker_id(&seg.speaker),
                    // The diarizers report no per-turn confidence.
                    p: f32::NAN,
                })
                .collect();
            TRANSCRIBE_OK
        }
        Err(e) => status_of(&e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_run(
    session: *mut transcribe_diarize_session,
    pcm: *const f32,
    n_samples: c_int,
    params: *const transcribe_diarize_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = diar_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if pcm.is_null() || n_samples <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let audio = std::slice::from_raw_parts(pcm, n_samples as usize);
        if audio.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let mut defs: transcribe_diarize_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_diarize_params>() as u64;
        let dp = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        // Validated before the previous result is cleared, as transcribe.cpp.
        if let Err(st) = apply_diarize_preset(s, dp.family) {
            return st;
        }
        s.stream_active = false;
        s.stream_pcm.clear();
        if s.abort.is_some_and(|(cb, ud)| cb(ud)) {
            s.segs.clear();
            s.processed_ms = 0;
            return TRANSCRIBE_ERR_ABORTED;
        }
        run_diarize_into(s, audio)
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_stream_begin(
    session: *mut transcribe_diarize_session,
    params: *const transcribe_diarize_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = diar_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        let mut defs: transcribe_diarize_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_diarize_params>() as u64;
        let dp = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        if let Err(st) = apply_diarize_preset(s, dp.family) {
            return st;
        }
        s.stream_active = true;
        s.stream_pcm.clear();
        s.segs.clear();
        s.processed_ms = 0;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_stream_feed(
    session: *mut transcribe_diarize_session,
    pcm: *const f32,
    n_samples: c_int,
) -> transcribe_status {
    guard(|| {
        let Some(s) = diar_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if !s.stream_active || n_samples < 0 || (n_samples > 0 && pcm.is_null()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if n_samples == 0 {
            return TRANSCRIBE_OK;
        }
        let chunk = std::slice::from_raw_parts(pcm, n_samples as usize);
        if chunk.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        s.stream_pcm.extend_from_slice(chunk);
        if s.stream_pcm.len() < 1600 {
            return TRANSCRIBE_OK;
        }
        let pcm_copy = s.stream_pcm.clone();
        run_diarize_into(s, &pcm_copy)
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_stream_flush(session: *mut transcribe_diarize_session) -> transcribe_status {
    guard(|| {
        let Some(s) = diar_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if !s.stream_active {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        s.stream_active = false;
        let pcm = std::mem::take(&mut s.stream_pcm);
        if pcm.len() < 160 {
            s.segs.clear();
            s.processed_ms = 0;
            return TRANSCRIBE_OK;
        }
        run_diarize_into(s, &pcm)
    })
}

#[no_mangle]
pub extern "C" fn transcribe_diarize_stream_reset(session: *mut transcribe_diarize_session) {
    if let Some(s) = diar_mut(session) {
        s.stream_active = false;
        s.stream_pcm.clear();
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_get_result(
    session: *const transcribe_diarize_session,
    out: *mut transcribe_diarize_result,
) -> transcribe_status {
    let Some(s) = diar_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut r: transcribe_diarize_result = zeroed();
    r.processed_ms = s.processed_ms;
    r.n_segments = s.segs.len() as i32;
    write_sized(out, r)
}

#[no_mangle]
pub extern "C" fn transcribe_diarize_n_segments(session: *const transcribe_diarize_session) -> c_int {
    diar_ref(session).map_or(0, |s| s.segs.len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_get_segment(
    session: *const transcribe_diarize_session,
    i: c_int,
    out: *mut transcribe_speaker_segment,
) -> transcribe_status {
    let Some(s) = diar_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut o: transcribe_speaker_segment = zeroed();
    if let Some(seg) = usize::try_from(i).ok().and_then(|idx| s.segs.get(idx)) {
        o.t0_ms = seg.t0_ms;
        o.t1_ms = seg.t1_ms;
        o.speaker_id = seg.speaker_id;
        o.p = seg.p;
    }
    write_sized(out, o)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_diarize_get_timings(
    session: *const transcribe_diarize_session,
    out: *mut transcribe_timings,
) -> transcribe_status {
    let Some(s) = diar_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut t: transcribe_timings = zeroed();
    t.load_ms = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    t.decode_ms = s.decode_ms;
    write_sized(out, t)
}

// ===========================================================================
// LANGID (`include/transcribe/langid.h`)
// ===========================================================================

#[repr(C)]
pub struct transcribe_langid_session {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_langid_info {
    pub struct_size: u64,
    pub sample_rate: i32,
    pub n_labels: i32,
    pub min_audio_ms: i32,
    pub max_audio_ms: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_langid_session_params {
    pub struct_size: u64,
    pub n_threads: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_langid_params {
    pub struct_size: u64,
    pub allowed: *const *const c_char,
    pub n_allowed: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_langid_result {
    pub struct_size: u64,
    pub n_candidates: i32,
    pub allowed_mass: f32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_langid_candidate {
    pub struct_size: u64,
    pub index: i32,
    pub code: *const c_char,
    pub name: *const c_char,
    pub p: f32,
    pub logit: f32,
}

struct LangidCandRec {
    index: i32,
    code: CString,
    name: CString,
    p: f32,
    logit: f32,
}

struct LangidSess {
    inner: Box<dyn Session>,
    model: *mut Model,
    abort: Option<(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void)>,
    cands: Vec<LangidCandRec>,
    allowed_mass: f32,
    decode_ms: f32,
}

fn lid_ref<'a>(s: *const transcribe_langid_session) -> Option<&'a LangidSess> {
    unsafe { (s as *const LangidSess).as_ref() }
}
fn lid_mut<'a>(s: *mut transcribe_langid_session) -> Option<&'a mut LangidSess> {
    unsafe { (s as *mut LangidSess).as_mut() }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_info_init(out: *mut transcribe_langid_info) {
    init_sized(out)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_session_params_init(p: *mut transcribe_langid_session_params) {
    init_sized(p)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_params_init(p: *mut transcribe_langid_params) {
    init_sized(p)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_result_init(out: *mut transcribe_langid_result) {
    init_sized(out)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_candidate_init(out: *mut transcribe_langid_candidate) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_get_info(
    model: *const transcribe_model,
    out: *mut transcribe_langid_info,
) -> transcribe_status {
    let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
    if roles_for_arch(m.arch.to_str().unwrap_or("")) & TRANSCRIBE_ROLE_LANGID == 0 {
        return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
    }
    let mut info: transcribe_langid_info = zeroed();
    info.sample_rate = 16000;
    info.n_labels = 107;
    info.min_audio_ms = 25;
    info.max_audio_ms = 30000;
    write_sized(out, info)
}

#[no_mangle]
pub extern "C" fn transcribe_langid_label_code(_model: *const transcribe_model, _i: i32) -> *const c_char {
    std::ptr::null()
}
#[no_mangle]
pub extern "C" fn transcribe_langid_label_name(_model: *const transcribe_model, _i: i32) -> *const c_char {
    std::ptr::null()
}
#[no_mangle]
pub extern "C" fn transcribe_langid_label_index(_model: *const transcribe_model, _code: *const c_char) -> i32 {
    -1
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_session_init(
    model: *mut transcribe_model,
    params: *const transcribe_langid_session_params,
    out_session: *mut *mut transcribe_langid_session,
) -> transcribe_status {
    guard(|| {
        if out_session.is_null() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        *out_session = std::ptr::null_mut();
        let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if roles_for_arch(m.arch.to_str().unwrap_or("")) & TRANSCRIBE_ROLE_LANGID == 0 {
            return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
        }
        let mut defs: transcribe_langid_session_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_langid_session_params>() as u64;
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let inner = match open_role_inner(m, p.n_threads) {
            Ok(s) => s,
            Err(st) => return st,
        };
        let sess = Box::new(LangidSess {
            inner,
            model: model as *mut Model,
            abort: None,
            cands: Vec::new(),
            allowed_mass: 0.0,
            decode_ms: 0.0,
        });
        *out_session = Box::into_raw(sess) as *mut transcribe_langid_session;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_session_free(session: *mut transcribe_langid_session) {
    if !session.is_null() {
        drop(Box::from_raw(session as *mut LangidSess));
    }
}

#[no_mangle]
pub extern "C" fn transcribe_langid_set_abort_callback(
    session: *mut transcribe_langid_session,
    cb: transcribe_abort_callback,
    user_data: *mut c_void,
) {
    if let Some(s) = lid_mut(session) {
        s.abort = cb.map(|f| (f, user_data));
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_run(
    session: *mut transcribe_langid_session,
    pcm: *const f32,
    n_samples: c_int,
    params: *const transcribe_langid_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = lid_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if pcm.is_null() || n_samples <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let audio = std::slice::from_raw_parts(pcm, n_samples as usize);
        if audio.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let mut defs: transcribe_langid_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_langid_params>() as u64;
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let mut allowed = Vec::new();
        if p.allowed.is_null() && p.n_allowed != 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if !p.allowed.is_null() && p.n_allowed <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if !p.allowed.is_null() {
            for i in 0..p.n_allowed as usize {
                let ptr = *p.allowed.add(i);
                if ptr.is_null() {
                    return TRANSCRIBE_ERR_INVALID_ARG;
                }
                allowed.push(CStr::from_ptr(ptr).to_string_lossy().into_owned());
            }
        }
        if s.abort.is_some_and(|(cb, ud)| cb(ud)) {
            s.cands.clear();
            s.allowed_mass = 0.0;
            return TRANSCRIBE_ERR_ABORTED;
        }
        let t0 = Instant::now();
        match s.inner.langid(audio, &allowed) {
            Ok(cands) => {
                s.decode_ms = t0.elapsed().as_secs_f32() * 1e3;
                s.allowed_mass = if allowed.is_empty() { 1.0 } else { cands.iter().map(|c| c.p).sum::<f32>().min(1.0) };
                s.cands = cands
                    .into_iter()
                    .map(|c: LangidCandidate| LangidCandRec {
                        index: c.index,
                        code: cstring(&c.code),
                        name: cstring(&c.name),
                        p: c.p,
                        logit: c.logit,
                    })
                    .collect();
                TRANSCRIBE_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_get_result(
    session: *const transcribe_langid_session,
    out: *mut transcribe_langid_result,
) -> transcribe_status {
    let Some(s) = lid_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut r: transcribe_langid_result = zeroed();
    r.n_candidates = s.cands.len() as i32;
    r.allowed_mass = s.allowed_mass;
    write_sized(out, r)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_get_candidate(
    session: *const transcribe_langid_session,
    i: c_int,
    out: *mut transcribe_langid_candidate,
) -> transcribe_status {
    let Some(s) = lid_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut o: transcribe_langid_candidate = zeroed();
    if let Some(c) = usize::try_from(i).ok().and_then(|idx| s.cands.get(idx)) {
        o.index = c.index;
        o.code = c.code.as_ptr();
        o.name = c.name.as_ptr();
        o.p = c.p;
        o.logit = c.logit;
    }
    write_sized(out, o)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_langid_get_timings(
    session: *const transcribe_langid_session,
    out: *mut transcribe_timings,
) -> transcribe_status {
    let Some(s) = lid_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut t: transcribe_timings = zeroed();
    t.load_ms = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    t.encode_ms = s.decode_ms;
    write_sized(out, t)
}

// ===========================================================================
// TURN (`include/transcribe/turn.h`)
// ===========================================================================

#[repr(C)]
pub struct transcribe_turn_session {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_turn_info {
    pub struct_size: u64,
    pub sample_rate: i32,
    pub max_audio_ms: i32,
    pub frame_samples: i32,
    pub has_speech: bool,
    pub threshold: f64,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_turn_session_params {
    pub struct_size: u64,
    pub n_threads: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_turn_params {
    pub struct_size: u64,
    pub threshold: f64,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct transcribe_turn_result {
    pub struct_size: u64,
    pub p: f32,
    pub ended: bool,
    pub n_probs: i32,
    pub first_frame: i64,
    pub n_speech_probs: i32,
    pub speech_first_frame: i64,
}

struct TurnSess {
    inner: Box<dyn Session>,
    model: *mut Model,
    abort: Option<(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void)>,
    p: f32,
    ended: bool,
    probs: Vec<f32>,
    first_frame: i64,
    speech_probs: Vec<f32>,
    speech_first_frame: i64,
    stream_buf: Vec<f32>,
    stream_frames: i64,
    encode_ms: f32,
}

fn turn_ref<'a>(s: *const transcribe_turn_session) -> Option<&'a TurnSess> {
    unsafe { (s as *const TurnSess).as_ref() }
}
fn turn_mut<'a>(s: *mut transcribe_turn_session) -> Option<&'a mut TurnSess> {
    unsafe { (s as *mut TurnSess).as_mut() }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_info_init(out: *mut transcribe_turn_info) {
    init_sized(out)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_session_params_init(p: *mut transcribe_turn_session_params) {
    init_sized(p)
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_params_init(p: *mut transcribe_turn_params) {
    if p.is_null() {
        return;
    }
    (*p).struct_size = std::mem::size_of::<transcribe_turn_params>() as u64;
    (*p).threshold = -1.0;
}
#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_result_init(out: *mut transcribe_turn_result) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_get_info(
    model: *const transcribe_model,
    out: *mut transcribe_turn_info,
) -> transcribe_status {
    let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let arch = m.arch.to_str().unwrap_or("");
    if roles_for_arch(arch) & TRANSCRIBE_ROLE_TURN == 0 {
        return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
    }
    let mut info: transcribe_turn_info = zeroed();
    info.sample_rate = 16000;
    if arch == "sava" {
        info.max_audio_ms = 0;
        info.frame_samples = 160;
        info.has_speech = true;
        info.threshold = 0.5;
    } else {
        info.max_audio_ms = 8000;
        info.frame_samples = 0;
        info.has_speech = false;
        info.threshold = 0.5;
    }
    write_sized(out, info)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_session_init(
    model: *mut transcribe_model,
    params: *const transcribe_turn_session_params,
    out_session: *mut *mut transcribe_turn_session,
) -> transcribe_status {
    guard(|| {
        if out_session.is_null() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        *out_session = std::ptr::null_mut();
        let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if roles_for_arch(m.arch.to_str().unwrap_or("")) & TRANSCRIBE_ROLE_TURN == 0 {
            return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
        }
        let mut defs: transcribe_turn_session_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_turn_session_params>() as u64;
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let inner = match open_role_inner(m, p.n_threads) {
            Ok(s) => s,
            Err(st) => return st,
        };
        let sess = Box::new(TurnSess {
            inner,
            model: model as *mut Model,
            abort: None,
            p: 0.0,
            ended: false,
            probs: Vec::new(),
            first_frame: 0,
            speech_probs: Vec::new(),
            speech_first_frame: 0,
            stream_buf: Vec::new(),
            stream_frames: 0,
            encode_ms: 0.0,
        });
        *out_session = Box::into_raw(sess) as *mut transcribe_turn_session;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_session_free(session: *mut transcribe_turn_session) {
    if !session.is_null() {
        drop(Box::from_raw(session as *mut TurnSess));
    }
}

#[no_mangle]
pub extern "C" fn transcribe_turn_set_abort_callback(
    session: *mut transcribe_turn_session,
    cb: transcribe_abort_callback,
    user_data: *mut c_void,
) {
    if let Some(s) = turn_mut(session) {
        s.abort = cb.map(|f| (f, user_data));
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_run(
    session: *mut transcribe_turn_session,
    pcm: *const f32,
    n_samples: c_int,
    params: *const transcribe_turn_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = turn_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if pcm.is_null() || n_samples <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let audio = std::slice::from_raw_parts(pcm, n_samples as usize);
        if audio.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let mut defs: transcribe_turn_params = zeroed();
        transcribe_turn_params_init(&mut defs);
        let p = match read_sized(params, defs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        if p.threshold > 1.0 || p.threshold.is_nan() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        s.stream_buf.clear();
        s.stream_frames = 0;
        if s.abort.is_some_and(|(cb, ud)| cb(ud)) {
            s.p = 0.0;
            s.ended = false;
            return TRANSCRIBE_ERR_ABORTED;
        }
        let thr = if p.threshold < 0.0 { 0.5 } else { p.threshold };
        let t0 = Instant::now();
        match s.inner.turn(audio, p.threshold) {
            Ok(prob) => {
                s.encode_ms = t0.elapsed().as_secs_f32() * 1e3;
                s.p = prob as f32;
                s.ended = prob >= thr;
                s.probs.clear();
                s.speech_probs.clear();
                s.first_frame = 0;
                s.speech_first_frame = 0;
                TRANSCRIBE_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_stream_feed(
    session: *mut transcribe_turn_session,
    pcm: *const f32,
    n_samples: c_int,
) -> transcribe_status {
    guard(|| {
        let Some(s) = turn_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if s.inner.arch() != "sava" {
            return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
        }
        if n_samples < 0 || (n_samples > 0 && pcm.is_null()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if n_samples > 0 {
            let chunk = std::slice::from_raw_parts(pcm, n_samples as usize);
            if chunk.iter().any(|v| !v.is_finite()) {
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
            s.stream_buf.extend_from_slice(chunk);
        }
        let frame = 160usize;
        let n_new = s.stream_buf.len() / frame;
        s.first_frame = s.stream_frames;
        s.probs.clear();
        s.speech_probs.clear();
        if n_new == 0 {
            return TRANSCRIBE_OK;
        }
        let t0 = Instant::now();
        match s.inner.turn(&s.stream_buf, -1.0) {
            Ok(prob) => {
                s.encode_ms = t0.elapsed().as_secs_f32() * 1e3;
                s.p = 0.0;
                s.ended = false;
                s.probs = vec![prob as f32; n_new];
                s.stream_frames += n_new as i64;
                TRANSCRIBE_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_stream_feed_batch(
    sessions: *const *mut transcribe_turn_session,
    pcm: *const *const f32,
    n_samples: *const c_int,
    n: c_int,
) -> transcribe_status {
    if sessions.is_null() || pcm.is_null() || n_samples.is_null() || n <= 0 {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    for i in 0..n as usize {
        let st = transcribe_turn_stream_feed(*sessions.add(i), *pcm.add(i), *n_samples.add(i));
        if st != TRANSCRIBE_OK {
            return st;
        }
    }
    TRANSCRIBE_OK
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_stream_flush(session: *mut transcribe_turn_session) -> transcribe_status {
    guard(|| {
        let Some(s) = turn_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if s.inner.arch() != "sava" {
            return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
        }
        s.stream_buf.clear();
        s.stream_frames = 0;
        s.probs.clear();
        s.speech_probs.clear();
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub extern "C" fn transcribe_turn_stream_reset(session: *mut transcribe_turn_session) {
    if let Some(s) = turn_mut(session) {
        s.stream_buf.clear();
        s.stream_frames = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_get_result(
    session: *const transcribe_turn_session,
    out: *mut transcribe_turn_result,
) -> transcribe_status {
    let Some(s) = turn_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut r: transcribe_turn_result = zeroed();
    r.p = s.p;
    r.ended = s.ended;
    r.n_probs = s.probs.len() as i32;
    r.first_frame = s.first_frame;
    r.n_speech_probs = s.speech_probs.len() as i32;
    r.speech_first_frame = s.speech_first_frame;
    write_sized(out, r)
}

#[no_mangle]
pub extern "C" fn transcribe_turn_probs(session: *const transcribe_turn_session) -> *const f32 {
    turn_ref(session).filter(|s| !s.probs.is_empty()).map_or(std::ptr::null(), |s| s.probs.as_ptr())
}

#[no_mangle]
pub extern "C" fn transcribe_turn_speech_probs(session: *const transcribe_turn_session) -> *const f32 {
    turn_ref(session).filter(|s| !s.speech_probs.is_empty()).map_or(std::ptr::null(), |s| s.speech_probs.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_turn_get_timings(
    session: *const transcribe_turn_session,
    out: *mut transcribe_timings,
) -> transcribe_status {
    let Some(s) = turn_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut t: transcribe_timings = zeroed();
    t.load_ms = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    t.encode_ms = s.encode_ms;
    write_sized(out, t)
}
