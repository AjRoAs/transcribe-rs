//! C ABI: a drop-in subset of transcribe.cpp's `include/transcribe.h`.
//!
//! The structs come from that header through bindgen (`sys.rs`, with
//! compile-time size/offset checks), so a C program built against
//! `include/transcribe.h` links against this library unchanged for the
//! functions below. Covered: version/status/ABI queries, model and session
//! lifetime (`transcribe_open`/`close`, `model_load_file`, `session_init`),
//! `transcribe_run` and `transcribe_run_batch`, the result accessors
//! (text, language, segments, words) for single and batch runs, the abort
//! callback, timings and feature probes. Not covered yet: streaming, tokens,
//! devices, family extensions, diarization/langid/VAD entry points (they are
//! not exported, so a program using them fails at link time, not at run time).
//!
//! Conventions follow the header: every caller-owned struct is read as the
//! library defaults overlaid with the caller's `struct_size` prefix
//! (`struct_size == 0` is `TRANSCRIBE_ERR_BAD_STRUCT_SIZE`), returned strings
//! stay valid until the next run on the same session, and a panic inside the
//! library is reported as `TRANSCRIBE_ERR_BACKEND` instead of unwinding into C.

#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, clippy::missing_safety_doc)]

#[allow(dead_code, clippy::all)]
mod sys;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use sys::*;
use transcribe_core::backend::BackendKind;
use transcribe_core::session::{AbortHook, Feature, RunParams, Session, SessionError, Task, TimestampKind, Transcript};
use transcribe_models::{load_model_with, KvType, LoadOptions};

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

struct Model {
    path: PathBuf,
    backend: BackendKind,
    arch: CString,
    /// `1 << transcribe_feature` for each supported feature.
    features: u32,
    /// The instance loaded by `transcribe_model_load_file` (kv_type auto),
    /// handed to the first session that can use it.
    preloaded: Mutex<Option<Box<dyn Session>>>,
    load_ms: f32,
}

#[derive(Default)]
struct Res {
    text: CString,
    lang: Option<CString>,
    segs: Vec<Seg>,
    words: Vec<WordRec>,
    ts: transcribe_timestamp_kind,
}

struct Seg {
    t0_ms: i64,
    t1_ms: i64,
    first_word: c_int,
    n_words: c_int,
    text: CString,
    speaker: i32,
}

struct WordRec {
    t0_ms: i64,
    t1_ms: i64,
    seg: c_int,
    text: CString,
}

struct Sess {
    inner: Box<dyn Session>,
    model: *mut Model,
    owns_model: bool,
    result: Res,
    batch: Vec<(transcribe_status, Res)>,
    abort: Option<(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void)>,
    aborted: bool,
    decode_ms: f32,
}

/// The caller's callback and pointer, polled from the run thread only.
struct CallerAbort(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void);
// SAFETY: the header's threading contract: the callback fires on the run
// thread and the caller makes its user_data safe to read there.
unsafe impl Send for CallerAbort {}
unsafe impl Sync for CallerAbort {}

impl CallerAbort {
    fn fire(&self) -> bool {
        // SAFETY: the caller's function pointer and user_data, per the header.
        unsafe { (self.0)(self.1) }
    }
}

fn model_ref<'a>(m: *const transcribe_model) -> Option<&'a Model> {
    // SAFETY: handles come from this library (Box::into_raw) and stay alive
    // until the matching free, per the header's lifetime rules.
    unsafe { (m as *const Model).as_ref() }
}

fn sess_ref<'a>(s: *const transcribe_session) -> Option<&'a Sess> {
    // SAFETY: as in `model_ref`.
    unsafe { (s as *const Sess).as_ref() }
}

fn sess_mut<'a>(s: *mut transcribe_session) -> Option<&'a mut Sess> {
    // SAFETY: as in `model_ref`; one thread at a time per session.
    unsafe { (s as *mut Sess).as_mut() }
}

/// Run `f`, turning a panic into `TRANSCRIBE_ERR_BACKEND`.
fn guard(f: impl FnOnce() -> transcribe_status) -> transcribe_status {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(TRANSCRIBE_ERR_BACKEND)
}

// ---------------------------------------------------------------------------
// Caller-owned structs
// ---------------------------------------------------------------------------

/// Defaults overlaid with the caller's `struct_size` prefix (`None`: the
/// defaults; `Err`: `struct_size` is zero).
unsafe fn read_sized<T: Copy>(p: *const T, defaults: T) -> Result<T, transcribe_status> {
    if p.is_null() {
        return Ok(defaults);
    }
    let size = *(p as *const u64);
    if size == 0 {
        return Err(TRANSCRIBE_ERR_BAD_STRUCT_SIZE);
    }
    let mut out = defaults;
    let n = (size as usize).min(std::mem::size_of::<T>());
    std::ptr::copy_nonoverlapping(p as *const u8, &mut out as *mut T as *mut u8, n);
    // The library's view keeps its own size.
    *(&mut out as *mut T as *mut u64) = std::mem::size_of::<T>() as u64;
    Ok(out)
}

/// Write `value` into the caller's struct, at most its `struct_size` bytes.
unsafe fn write_sized<T: Copy>(out: *mut T, value: T) -> transcribe_status {
    if out.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let size = *(out as *const u64);
    if size == 0 {
        return TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
    }
    let n = (size as usize).min(std::mem::size_of::<T>());
    std::ptr::copy_nonoverlapping(&value as *const T as *const u8, out as *mut u8, n);
    *(out as *mut u64) = size;
    TRANSCRIBE_OK
}

unsafe fn init_sized<T>(p: *mut T) {
    if !p.is_null() {
        std::ptr::write_bytes(p as *mut u8, 0, std::mem::size_of::<T>());
        *(p as *mut u64) = std::mem::size_of::<T>() as u64;
    }
}

fn zeroed<T>() -> T {
    // SAFETY: the sys structs are plain C data; all-zero is their
    // `*_init` state apart from `struct_size`.
    unsafe { std::mem::zeroed() }
}

unsafe fn opt_str(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned()).filter(|s| !s.is_empty())
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Status and version
// ---------------------------------------------------------------------------

fn status_of(e: &SessionError) -> transcribe_status {
    match e {
        SessionError::Aborted(_) => TRANSCRIBE_ERR_ABORTED,
        SessionError::Gguf(_) => TRANSCRIBE_ERR_GGUF,
        SessionError::UnknownArch(_) => TRANSCRIBE_ERR_UNSUPPORTED_ARCH,
        SessionError::InvalidArg(_) => TRANSCRIBE_ERR_INVALID_ARG,
        SessionError::Unsupported(m) => {
            let m = m.to_ascii_lowercase();
            if m.contains("language") {
                TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE
            } else if m.contains("task") || m.contains("translat") || m.contains("instruct") {
                TRANSCRIBE_ERR_UNSUPPORTED_TASK
            } else if m.contains("timestamp") {
                TRANSCRIBE_ERR_UNSUPPORTED_TIMESTAMPS
            } else {
                TRANSCRIBE_ERR_NOT_IMPLEMENTED
            }
        }
        SessionError::Other(m) => {
            let m = m.to_ascii_lowercase();
            if m.contains("too long") || m.contains("exceeds") {
                TRANSCRIBE_ERR_INPUT_TOO_LONG
            } else if m.contains("too short") || m.contains("empty") {
                TRANSCRIBE_ERR_INPUT_TOO_SHORT
            } else {
                TRANSCRIBE_ERR_BACKEND
            }
        }
        #[allow(unreachable_patterns)]
        _ => TRANSCRIBE_ERR_BACKEND,
    }
}

#[no_mangle]
pub extern "C" fn transcribe_status_string(status: c_int) -> *const c_char {
    let s: &'static CStr = match status as transcribe_status {
        TRANSCRIBE_OK => c"ok",
        TRANSCRIBE_ERR_INVALID_ARG => c"invalid argument",
        TRANSCRIBE_ERR_NOT_IMPLEMENTED => c"not implemented",
        TRANSCRIBE_ERR_FILE_NOT_FOUND => c"file not found",
        TRANSCRIBE_ERR_GGUF => c"gguf load error",
        TRANSCRIBE_ERR_UNSUPPORTED_ARCH => c"unsupported architecture",
        TRANSCRIBE_ERR_UNSUPPORTED_VARIANT => c"unsupported variant",
        TRANSCRIBE_ERR_OOM => c"out of memory",
        TRANSCRIBE_ERR_BACKEND => c"backend error",
        TRANSCRIBE_ERR_SAMPLE_RATE => c"sample rate mismatch",
        TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE => c"unsupported language",
        TRANSCRIBE_ERR_UNSUPPORTED_TASK => c"unsupported task",
        TRANSCRIBE_ERR_UNSUPPORTED_TIMESTAMPS => c"unsupported timestamp granularity",
        TRANSCRIBE_ERR_ABORTED => c"aborted by callback",
        TRANSCRIBE_ERR_BAD_STRUCT_SIZE => c"caller-owned struct missing or has bad struct_size",
        TRANSCRIBE_ERR_UNSUPPORTED_PNC => c"model does not support runtime PNC control (reserved; not currently returned)",
        TRANSCRIBE_ERR_UNSUPPORTED_ITN => c"model does not support runtime ITN control (reserved; not currently returned)",
        TRANSCRIBE_ERR_INPUT_TOO_LONG => c"input audio too long for model context",
        TRANSCRIBE_ERR_OUTPUT_TRUNCATED => c"output truncated: decode hit the context/generation cap before end-of-stream",
        TRANSCRIBE_ERR_OUTPUT_REPETITION => c"output repetition: decode stopped when the output began repeating itself",
        TRANSCRIBE_ERR_UNSUPPORTED_ROLE => c"model does not serve the requested role",
        TRANSCRIBE_ERR_INPUT_TOO_SHORT => c"input audio too short",
        _ => c"unknown status",
    };
    s.as_ptr()
}

/// The header version this library implements.
#[no_mangle]
pub extern "C" fn transcribe_version() -> *const c_char {
    c"0.6.0".as_ptr()
}

#[no_mangle]
pub extern "C" fn transcribe_version_commit() -> *const c_char {
    concat!("transcribe-rs ", env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

fn abi_layout(which: transcribe_abi_struct) -> Option<(usize, usize)> {
    use std::mem::{align_of, size_of};
    macro_rules! l {
        ($t:ty) => {
            Some((size_of::<$t>(), align_of::<$t>()))
        };
    }
    match which {
        TRANSCRIBE_ABI_MODEL_LOAD_PARAMS => l!(transcribe_model_load_params),
        TRANSCRIBE_ABI_SESSION_PARAMS => l!(transcribe_session_params),
        TRANSCRIBE_ABI_RUN_PARAMS => l!(transcribe_run_params),
        TRANSCRIBE_ABI_STREAM_PARAMS => l!(transcribe_stream_params),
        TRANSCRIBE_ABI_CAPABILITIES => l!(transcribe_capabilities),
        TRANSCRIBE_ABI_TIMINGS => l!(transcribe_timings),
        TRANSCRIBE_ABI_SEGMENT => l!(transcribe_segment),
        TRANSCRIBE_ABI_WORD => l!(transcribe_word),
        TRANSCRIBE_ABI_TOKEN => l!(transcribe_token),
        TRANSCRIBE_ABI_STREAM_UPDATE => l!(transcribe_stream_update),
        TRANSCRIBE_ABI_STREAM_TEXT => l!(transcribe_stream_text),
        _ => None,
    }
}

#[no_mangle]
pub extern "C" fn transcribe_abi_struct_size(which: transcribe_abi_struct) -> usize {
    abi_layout(which).map_or(0, |l| l.0)
}

#[no_mangle]
pub extern "C" fn transcribe_abi_struct_align(which: transcribe_abi_struct) -> usize {
    abi_layout(which).map_or(0, |l| l.1)
}

// ---------------------------------------------------------------------------
// Params init
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn transcribe_model_load_params_init(p: *mut transcribe_model_load_params) {
    init_sized(p)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_session_params_init(p: *mut transcribe_session_params) {
    init_sized(p)
}

fn run_params_defaults() -> transcribe_run_params {
    let mut p: transcribe_run_params = zeroed();
    p.struct_size = std::mem::size_of::<transcribe_run_params>() as u64;
    p.spec_k_drafts = -1;
    p.timestamps = TRANSCRIBE_TIMESTAMPS_AUTO;
    p
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_run_params_init(p: *mut transcribe_run_params) {
    if !p.is_null() {
        *p = run_params_defaults();
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_segment_init(p: *mut transcribe_segment) {
    init_sized(p)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_word_init(p: *mut transcribe_word) {
    init_sized(p)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_timings_init(p: *mut transcribe_timings) {
    init_sized(p)
}

// ---------------------------------------------------------------------------
// Model and session lifetime
// ---------------------------------------------------------------------------

const FEATURES: &[(transcribe_feature, Feature)] = &[
    (TRANSCRIBE_FEATURE_INITIAL_PROMPT, Feature::Prompting),
    (TRANSCRIBE_FEATURE_CONTEXT_PROMPT, Feature::Prompting),
    (TRANSCRIBE_FEATURE_PNC, Feature::Pnc),
    (TRANSCRIBE_FEATURE_ITN, Feature::Itn),
    (TRANSCRIBE_FEATURE_DIARIZATION, Feature::Diarization),
    (TRANSCRIBE_FEATURE_VOCABULARY, Feature::Vocabulary),
    (TRANSCRIBE_FEATURE_INSTRUCT, Feature::Instruct),
    (TRANSCRIBE_FEATURE_TRANSCRIPT_PREFIX, Feature::Prefix),
];

/// Families whose decode loop polls the abort callback between steps.
const CANCELLABLE: &[&str] = &["qwen3_asr", "funasr_nano", "canary_qwen", "moss", "granite"];

fn load(path: &std::path::Path, backend: BackendKind, kv: KvType) -> Result<Box<dyn Session>, transcribe_status> {
    let opts = LoadOptions { kv_type: kv, ..Default::default() };
    load_model_with(path, backend, &opts).map_err(|e| match e {
        SessionError::Gguf(transcribe_core::gguf::GgufError::Io(_)) => TRANSCRIBE_ERR_GGUF,
        e => status_of(&e),
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_model_load_file(
    path: *const c_char,
    params: *const transcribe_model_load_params,
    out_model: *mut *mut transcribe_model,
) -> transcribe_status {
    guard(|| {
        if path.is_null() || out_model.is_null() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        *out_model = std::ptr::null_mut();
        let mut defaults: transcribe_model_load_params = zeroed();
        defaults.struct_size = std::mem::size_of::<transcribe_model_load_params>() as u64;
        let p = match read_sized(params, defaults) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let backend = match p.backend {
            TRANSCRIBE_BACKEND_AUTO | TRANSCRIBE_BACKEND_CPU | TRANSCRIBE_BACKEND_CPU_ACCEL => BackendKind::Cpu,
            TRANSCRIBE_BACKEND_VULKAN => BackendKind::Gpu,
            _ => return TRANSCRIBE_ERR_BACKEND,
        };
        let path = PathBuf::from(CStr::from_ptr(path).to_string_lossy().into_owned());
        if !path.is_file() {
            return TRANSCRIBE_ERR_FILE_NOT_FOUND;
        }
        let t0 = Instant::now();
        let session = match load(&path, backend, KvType::Auto) {
            Ok(s) => s,
            Err(st) => return st,
        };
        let mut features = 0u32;
        for &(bit, f) in FEATURES {
            if session.supports(f) {
                features |= 1 << bit;
            }
        }
        if CANCELLABLE.contains(&session.arch()) {
            features |= 1 << TRANSCRIBE_FEATURE_CANCELLATION;
        }
        if session.arch() == "whisper" {
            features |= 1 << TRANSCRIBE_FEATURE_LONG_FORM;
        }
        let model = Box::new(Model {
            path,
            backend,
            arch: cstring(session.arch()),
            features,
            preloaded: Mutex::new(Some(session)),
            load_ms: t0.elapsed().as_secs_f32() * 1e3,
        });
        *out_model = Box::into_raw(model) as *mut transcribe_model;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_model_free(model: *mut transcribe_model) {
    if !model.is_null() {
        drop(Box::from_raw(model as *mut Model));
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_session_init(
    model: *mut transcribe_model,
    params: *const transcribe_session_params,
    out_session: *mut *mut transcribe_session,
) -> transcribe_status {
    guard(|| {
        let Some(m) = model_ref(model) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if out_session.is_null() {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        *out_session = std::ptr::null_mut();
        let mut defaults: transcribe_session_params = zeroed();
        defaults.struct_size = std::mem::size_of::<transcribe_session_params>() as u64;
        let p = match read_sized(params, defaults) {
            Ok(p) => p,
            Err(st) => return st,
        };
        if p.n_threads < 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if p.n_threads > 0 {
            // Effective once per process (Rayon's global pool).
            let _ = rayon::ThreadPoolBuilder::new().num_threads(p.n_threads as usize).build_global();
        }
        let kv = match p.kv_type {
            TRANSCRIBE_KV_TYPE_AUTO => KvType::Auto,
            TRANSCRIBE_KV_TYPE_F32 => KvType::F32,
            TRANSCRIBE_KV_TYPE_F16 => KvType::F16,
            _ => return TRANSCRIBE_ERR_INVALID_ARG,
        };
        let preloaded = if kv == KvType::Auto { m.preloaded.lock().ok().and_then(|mut g| g.take()) } else { None };
        let inner = match preloaded {
            Some(s) => s,
            None => match load(&m.path, m.backend, kv) {
                Ok(s) => s,
                Err(st) => return st,
            },
        };
        let sess = Box::new(Sess {
            inner,
            model: model as *mut Model,
            owns_model: false,
            result: Res::default(),
            batch: Vec::new(),
            abort: None,
            aborted: false,
            decode_ms: 0.0,
        });
        *out_session = Box::into_raw(sess) as *mut transcribe_session;
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_session_free(session: *mut transcribe_session) {
    if !session.is_null() {
        drop(Box::from_raw(session as *mut Sess));
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_open(
    path: *const c_char,
    load_params: *const transcribe_model_load_params,
    session_params: *const transcribe_session_params,
    out_session: *mut *mut transcribe_session,
) -> transcribe_status {
    if out_session.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let mut model = std::ptr::null_mut();
    let st = transcribe_model_load_file(path, load_params, &mut model);
    if st != TRANSCRIBE_OK {
        *out_session = std::ptr::null_mut();
        return st;
    }
    let st = transcribe_session_init(model, session_params, out_session);
    if st != TRANSCRIBE_OK {
        transcribe_model_free(model);
        return st;
    }
    if let Some(s) = sess_mut(*out_session) {
        s.owns_model = true;
    }
    TRANSCRIBE_OK
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_close(session: *mut transcribe_session) {
    if let Some(s) = sess_mut(session) {
        let (model, owns) = (s.model, s.owns_model);
        transcribe_session_free(session);
        if owns {
            transcribe_model_free(model as *mut transcribe_model);
        }
    }
}

#[no_mangle]
pub extern "C" fn transcribe_get_model(session: *const transcribe_session) -> *const transcribe_model {
    sess_ref(session).map_or(std::ptr::null(), |s| s.model as *const transcribe_model)
}

#[no_mangle]
pub extern "C" fn transcribe_model_supports(model: *const transcribe_model, feature: transcribe_feature) -> bool {
    model_ref(model).is_some_and(|m| feature < 32 && m.features & (1 << feature) != 0)
}

#[no_mangle]
pub extern "C" fn transcribe_model_arch_string(model: *const transcribe_model) -> *const c_char {
    model_ref(model).map_or(std::ptr::null(), |m| m.arch.as_ptr())
}

#[no_mangle]
pub extern "C" fn transcribe_model_backend(model: *const transcribe_model) -> *const c_char {
    model_ref(model).map_or(std::ptr::null(), |m| match m.backend {
        BackendKind::Cpu => c"CPU".as_ptr(),
        BackendKind::Gpu => c"Vulkan".as_ptr(),
    })
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

unsafe fn run_params(p: *const transcribe_run_params, abort: Option<AbortHook>) -> Result<RunParams, transcribe_status> {
    let p = read_sized(p, run_params_defaults())?;
    let mut rp = RunParams::default();
    rp.task = match p.task {
        TRANSCRIBE_TASK_TRANSCRIBE => Task::Transcribe,
        TRANSCRIBE_TASK_TRANSLATE => Task::Translate,
        TRANSCRIBE_TASK_INSTRUCT => Task::Instruct,
        _ => return Err(TRANSCRIBE_ERR_INVALID_ARG),
    };
    rp.timestamps = match p.timestamps {
        TRANSCRIBE_TIMESTAMPS_NONE => TimestampKind::None,
        TRANSCRIBE_TIMESTAMPS_AUTO => TimestampKind::Auto,
        TRANSCRIBE_TIMESTAMPS_SEGMENT => TimestampKind::Segment,
        TRANSCRIBE_TIMESTAMPS_WORD => TimestampKind::Word,
        TRANSCRIBE_TIMESTAMPS_TOKEN => TimestampKind::Token,
        _ => return Err(TRANSCRIBE_ERR_INVALID_ARG),
    };
    rp.language = opt_str(p.language);
    rp.prompt = opt_str(p.prompt);
    rp.prefix = opt_str(p.prefix);
    if !p.vocabulary.is_null() && p.n_vocabulary > 0 {
        rp.phrases = (0..p.n_vocabulary as usize).filter_map(|i| opt_str(*p.vocabulary.add(i))).collect();
    }
    rp.spec_drafts = (p.spec_k_drafts >= 0).then_some(p.spec_k_drafts as usize);
    rp.abort = abort;
    Ok(rp)
}

fn abort_hook(s: &Sess) -> Option<AbortHook> {
    s.abort.map(|(cb, ud)| {
        let caller = CallerAbort(cb, ud);
        AbortHook(std::sync::Arc::new(move || caller.fire()))
    })
}

fn speaker_id(s: &Option<String>) -> i32 {
    s.as_deref()
        .and_then(|s| s.trim_start_matches(|c: char| !c.is_ascii_digit()).parse::<i32>().ok())
        .map_or(-1, |n| n.saturating_sub(1).max(0))
}

fn result_of(tr: &Transcript) -> Res {
    let ms = |s: f64| (s * 1000.0).round() as i64;
    let mut r = Res { text: cstring(&tr.text), lang: tr.language.as_deref().map(cstring), ..Default::default() };
    for (si, seg) in tr.segments.iter().enumerate() {
        let first = r.words.len() as c_int;
        for w in &seg.words {
            r.words.push(WordRec { t0_ms: ms(w.start), t1_ms: ms(w.end), seg: si as c_int, text: cstring(&w.text) });
        }
        r.segs.push(Seg {
            t0_ms: ms(seg.start),
            t1_ms: ms(seg.end),
            first_word: first,
            n_words: seg.words.len() as c_int,
            text: cstring(&seg.text),
            speaker: speaker_id(&seg.speaker),
        });
    }
    r.ts = if !r.words.is_empty() {
        TRANSCRIBE_TIMESTAMPS_WORD
    } else if r.segs.iter().any(|s| s.t1_ms > 0) {
        TRANSCRIBE_TIMESTAMPS_SEGMENT
    } else {
        TRANSCRIBE_TIMESTAMPS_NONE
    };
    r
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_run(
    session: *mut transcribe_session,
    pcm: *const f32,
    n_samples: c_int,
    params: *const transcribe_run_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = sess_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if pcm.is_null() || n_samples <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let audio = std::slice::from_raw_parts(pcm, n_samples as usize);
        if audio.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG; // previous result preserved
        }
        let hook = abort_hook(s);
        let rp = match run_params(params, hook.clone()) {
            Ok(p) => p,
            Err(st) => return st,
        };
        s.aborted = false;
        s.result = Res::default();
        if hook.as_ref().is_some_and(|h| h.fired()) {
            s.aborted = true;
            return TRANSCRIBE_ERR_ABORTED;
        }
        let t0 = Instant::now();
        let out = s.inner.run(audio, &rp);
        s.decode_ms = t0.elapsed().as_secs_f32() * 1e3;
        match out {
            Ok(tr) => {
                s.result = result_of(&tr);
                TRANSCRIBE_OK
            }
            Err(e) => {
                // An aborted run keeps what was decoded readable, as in transcribe.cpp.
                if let SessionError::Aborted(tr) = &e {
                    s.aborted = true;
                    s.result = result_of(tr);
                }
                status_of(&e)
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_run_batch(
    session: *mut transcribe_session,
    pcm: *const *const f32,
    n_samples: *const c_int,
    n: c_int,
    params: *const transcribe_run_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = sess_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if pcm.is_null() || n_samples.is_null() || n <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let n = n as usize;
        // Malformed utterances fail alone; a non-finite sample fails the call.
        let clips: Vec<Option<&[f32]>> = (0..n)
            .map(|i| {
                let (p, len) = (*pcm.add(i), *n_samples.add(i));
                (!p.is_null() && len > 0).then(|| std::slice::from_raw_parts(p, len as usize))
            })
            .collect();
        if clips.iter().flatten().any(|c| c.iter().any(|v| !v.is_finite())) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let hook = abort_hook(s);
        let rp = match run_params(params, hook.clone()) {
            Ok(p) => p,
            Err(st) => return st,
        };
        s.aborted = false;
        s.batch = Vec::with_capacity(n);
        if hook.as_ref().is_some_and(|h| h.fired()) {
            s.aborted = true;
            s.batch = (0..n).map(|_| (TRANSCRIBE_ERR_ABORTED, Res::default())).collect();
            return TRANSCRIBE_ERR_ABORTED;
        }
        let valid: Vec<&[f32]> = clips.iter().flatten().copied().collect();
        let t0 = Instant::now();
        let mut outs = s.inner.run_batch(&valid, &rp).into_iter();
        s.decode_ms = t0.elapsed().as_secs_f32() * 1e3;
        for c in &clips {
            s.batch.push(match c {
                None => (TRANSCRIBE_ERR_INVALID_ARG, Res::default()),
                Some(_) => match outs.next() {
                    Some(Ok(tr)) => (TRANSCRIBE_OK, result_of(&tr)),
                    Some(Err(e)) => match &e {
                        SessionError::Aborted(tr) => (TRANSCRIBE_ERR_ABORTED, result_of(tr)),
                        _ => (status_of(&e), Res::default()),
                    },
                    None => (TRANSCRIBE_ERR_BACKEND, Res::default()),
                },
            });
        }
        if s.batch.iter().any(|(st, _)| *st == TRANSCRIBE_ERR_ABORTED) {
            s.aborted = true;
            return TRANSCRIBE_ERR_ABORTED;
        }
        TRANSCRIBE_OK
    })
}

#[no_mangle]
pub extern "C" fn transcribe_set_abort_callback(session: *mut transcribe_session, cb: transcribe_abort_callback, user_data: *mut c_void) {
    if let Some(s) = sess_mut(session) {
        s.abort = cb.map(|f| (f, user_data));
    }
}

#[no_mangle]
pub extern "C" fn transcribe_was_aborted(session: *const transcribe_session) -> bool {
    sess_ref(session).is_some_and(|s| s.aborted)
}

#[no_mangle]
pub extern "C" fn transcribe_was_truncated(_session: *const transcribe_session) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_get_timings(session: *const transcribe_session, out: *mut transcribe_timings) -> transcribe_status {
    let Some(s) = sess_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let mut t: transcribe_timings = zeroed();
    t.struct_size = std::mem::size_of::<transcribe_timings>() as u64;
    t.load_ms = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    t.decode_ms = s.decode_ms;
    write_sized(out, t)
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

fn text_ptr(r: Option<&Res>) -> *const c_char {
    r.map_or(c"".as_ptr(), |r| r.text.as_ptr())
}

fn lang_ptr(r: Option<&Res>) -> *const c_char {
    r.and_then(|r| r.lang.as_ref()).map_or(std::ptr::null(), |l| l.as_ptr())
}

unsafe fn put_segment(r: Option<&Res>, j: c_int, out: *mut transcribe_segment) -> transcribe_status {
    let Some(seg) = r.and_then(|r| usize::try_from(j).ok().and_then(|j| r.segs.get(j))) else {
        return TRANSCRIBE_ERR_INVALID_ARG;
    };
    let mut o: transcribe_segment = zeroed();
    o.t0_ms = seg.t0_ms;
    o.t1_ms = seg.t1_ms;
    o.first_word = seg.first_word;
    o.n_words = seg.n_words;
    o.text = seg.text.as_ptr();
    o.speaker_id = seg.speaker;
    write_sized(out, o)
}

unsafe fn put_word(r: Option<&Res>, j: c_int, out: *mut transcribe_word) -> transcribe_status {
    let Some(w) = r.and_then(|r| usize::try_from(j).ok().and_then(|j| r.words.get(j))) else {
        return TRANSCRIBE_ERR_INVALID_ARG;
    };
    let mut o: transcribe_word = zeroed();
    o.t0_ms = w.t0_ms;
    o.t1_ms = w.t1_ms;
    o.seg_index = w.seg;
    o.text = w.text.as_ptr();
    write_sized(out, o)
}

fn single(session: *const transcribe_session) -> Option<&'static Res> {
    sess_ref(session).map(|s| &s.result)
}

fn batch_at(session: *const transcribe_session, i: c_int) -> Option<&'static (transcribe_status, Res)> {
    sess_ref(session).and_then(|s| usize::try_from(i).ok().and_then(|i| s.batch.get(i)))
}

#[no_mangle]
pub extern "C" fn transcribe_full_text(session: *const transcribe_session) -> *const c_char {
    text_ptr(single(session))
}

#[no_mangle]
pub extern "C" fn transcribe_raw_text(session: *const transcribe_session) -> *const c_char {
    text_ptr(single(session))
}

#[no_mangle]
pub extern "C" fn transcribe_detected_language(session: *const transcribe_session) -> *const c_char {
    lang_ptr(single(session))
}

#[no_mangle]
pub extern "C" fn transcribe_returned_timestamp_kind(session: *const transcribe_session) -> transcribe_timestamp_kind {
    single(session).map_or(TRANSCRIBE_TIMESTAMPS_NONE, |r| r.ts)
}

#[no_mangle]
pub extern "C" fn transcribe_n_segments(session: *const transcribe_session) -> c_int {
    single(session).map_or(0, |r| r.segs.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_n_words(session: *const transcribe_session) -> c_int {
    single(session).map_or(0, |r| r.words.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_n_tokens(_session: *const transcribe_session) -> c_int {
    0
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_get_segment(session: *const transcribe_session, i: c_int, out: *mut transcribe_segment) -> transcribe_status {
    put_segment(single(session), i, out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_get_word(session: *const transcribe_session, i: c_int, out: *mut transcribe_word) -> transcribe_status {
    put_word(single(session), i, out)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_n_results(session: *const transcribe_session) -> c_int {
    sess_ref(session).map_or(0, |s| s.batch.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_status(session: *const transcribe_session, i: c_int) -> transcribe_status {
    batch_at(session, i).map_or(TRANSCRIBE_ERR_INVALID_ARG, |b| b.0)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_full_text(session: *const transcribe_session, i: c_int) -> *const c_char {
    text_ptr(batch_at(session, i).map(|b| &b.1))
}

#[no_mangle]
pub extern "C" fn transcribe_batch_raw_text(session: *const transcribe_session, i: c_int) -> *const c_char {
    text_ptr(batch_at(session, i).map(|b| &b.1))
}

#[no_mangle]
pub extern "C" fn transcribe_batch_detected_language(session: *const transcribe_session, i: c_int) -> *const c_char {
    lang_ptr(batch_at(session, i).map(|b| &b.1))
}

#[no_mangle]
pub extern "C" fn transcribe_batch_returned_timestamp_kind(session: *const transcribe_session, i: c_int) -> transcribe_timestamp_kind {
    batch_at(session, i).map_or(TRANSCRIBE_TIMESTAMPS_NONE, |b| b.1.ts)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_n_segments(session: *const transcribe_session, i: c_int) -> c_int {
    batch_at(session, i).map_or(0, |b| b.1.segs.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_n_words(session: *const transcribe_session, i: c_int) -> c_int {
    batch_at(session, i).map_or(0, |b| b.1.words.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_n_tokens(_session: *const transcribe_session, _i: c_int) -> c_int {
    0
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_segment(session: *const transcribe_session, i: c_int, j: c_int, out: *mut transcribe_segment) -> transcribe_status {
    put_segment(batch_at(session, i).map(|b| &b.1), j, out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_word(session: *const transcribe_session, i: c_int, j: c_int, out: *mut transcribe_word) -> transcribe_status {
    put_word(batch_at(session, i).map(|b| &b.1), j, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_structs_keep_defaults_and_zero_size_is_rejected() {
        let mut caller = run_params_defaults();
        caller.task = TRANSCRIBE_TASK_TRANSLATE;
        // A caller built against an older header: only the first 16 bytes.
        caller.struct_size = 16;
        caller.spec_k_drafts = 7; // beyond its struct_size: must not be read
        let got = unsafe { read_sized(&caller, run_params_defaults()) }.unwrap();
        assert_eq!((got.task, got.spec_k_drafts, got.timestamps), (TRANSCRIBE_TASK_TRANSLATE, -1, TRANSCRIBE_TIMESTAMPS_AUTO));
        caller.struct_size = 0;
        assert_eq!(unsafe { read_sized(&caller, run_params_defaults()) }.err(), Some(TRANSCRIBE_ERR_BAD_STRUCT_SIZE));
    }

    #[test]
    fn status_strings_match_the_reference_table() {
        let s = |st| unsafe { CStr::from_ptr(transcribe_status_string(st as c_int)) }.to_str().unwrap();
        assert_eq!(s(TRANSCRIBE_OK), "ok");
        assert_eq!(s(TRANSCRIBE_ERR_INPUT_TOO_SHORT), "input audio too short");
        assert_eq!(s(999), "unknown status");
    }

    #[test]
    fn speaker_ids_are_zero_based() {
        assert_eq!(speaker_id(&Some("S01".into())), 0);
        assert_eq!(speaker_id(&Some("Speaker 2".into())), 1);
        assert_eq!(speaker_id(&None), -1);
    }
}
