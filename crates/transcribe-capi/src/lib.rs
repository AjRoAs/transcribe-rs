//! C ABI: a drop-in subset of transcribe.cpp's `include/transcribe.h`.
//!
//! The structs come from that header through bindgen (`sys.rs`, with
//! compile-time size/offset checks), so a C program built against
//! `include/transcribe.h` links against this library unchanged for the
//! Covered: version/status/ABI queries, device enumeration, model and session
//! lifetime (`transcribe_open`/`close`, `model_load_file`, `session_init`),
//! `transcribe_run` and `transcribe_run_batch`, streaming (`transcribe_stream_*`),
//! result accessors (text, raw_text, language, segments, words, tokens) for
//! single and batch runs, the abort callback, timings, capabilities/feature
//! probes, family extensions (`whisper`, `parakeet`, `voxtral_realtime`,
//! `moonshine_streaming`), and non-ASR roles (`vad`, `diarize`, `langid`, `turn`).
//!
//! Conventions follow the header: every caller-owned struct is read as the
//! library defaults overlaid with the caller's `struct_size` prefix
//! (`struct_size == 0` is `TRANSCRIBE_ERR_BAD_STRUCT_SIZE`), returned strings
//! stay valid until the next run on the same session, and a panic inside the
//! library is reported as `TRANSCRIBE_ERR_BACKEND` instead of unwinding into C.

#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, clippy::missing_safety_doc)]

#[allow(dead_code, clippy::all)]
mod sys;
mod ext;
mod roles;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use sys::*;
use transcribe_core::backend::{list_devices, BackendKind};
use transcribe_core::session::{AbortHook, Feature, RunParams, Session, SessionError, Task, TimestampKind, Toggle, Transcript, TranscriptStyle};
use transcribe_core::stream::{StreamConfig, Streamer};
use transcribe_models::limits::Limits;
use transcribe_models::{load_model_with, KvType, LoadOptions};

// ---------------------------------------------------------------------------
// Device registry
// ---------------------------------------------------------------------------

struct RegDevice {
    name: CString,
    description: CString,
    kind: CString,
    device_type: transcribe_device_type,
    backend: BackendKind,
    /// Position in `list_devices` (a masked GPU leaves a gap here).
    index: usize,
}

static DEVICES: OnceLock<Vec<RegDevice>> = OnceLock::new();

fn devices() -> &'static [RegDevice] {
    DEVICES.get_or_init(|| {
        // Static build: the first device query registers the backends, which
        // fixes the allowed mask (transcribe.h). A GPU outside it is skipped.
        let _ = fix_backend_mask(TRANSCRIBE_BACKEND_MASK_ALL);
        let gpu_ok = transcribe_allowed_backends() & TRANSCRIBE_BACKEND_MASK_VULKAN != 0;
        list_devices()
            .into_iter()
            .enumerate()
            .filter(|(_, d)| gpu_ok || d.kind != BackendKind::Gpu)
            .map(|(index, d)| match d.kind {
                BackendKind::Cpu => RegDevice {
                    name: cstring("CPU"),
                    description: cstring(&d.name),
                    kind: cstring("cpu"),
                    device_type: TRANSCRIBE_DEVICE_TYPE_CPU,
                    backend: BackendKind::Cpu,
                    index,
                },
                BackendKind::Gpu => RegDevice {
                    name: cstring("Vulkan"),
                    description: cstring(&d.name),
                    kind: cstring("vulkan"),
                    device_type: TRANSCRIBE_DEVICE_TYPE_GPU,
                    backend: BackendKind::Gpu,
                    index,
                },
            })
            .collect()
    })
}

#[no_mangle]
pub extern "C" fn transcribe_device_count() -> c_int {
    devices().len() as c_int
}

#[no_mangle]
pub extern "C" fn transcribe_device_get(index: c_int) -> transcribe_device_t {
    let Ok(i) = usize::try_from(index) else {
        return std::ptr::null_mut();
    };
    let devs = devices();
    if i < devs.len() {
        &devs[i] as *const RegDevice as transcribe_device_t
    } else {
        std::ptr::null_mut()
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_device_info_init(p: *mut transcribe_device_info) {
    init_sized(p)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_device_get_info(
    device: transcribe_device_t,
    out: *mut transcribe_device_info,
) -> transcribe_status {
    if device.is_null() || out.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let devs = devices();
    let Some(d) = devs.iter().find(|d| (*d as *const RegDevice as transcribe_device_t) == device) else {
        return TRANSCRIBE_ERR_INVALID_ARG;
    };
    let mut info: transcribe_device_info = zeroed();
    info.name = d.name.as_ptr();
    info.description = d.description.as_ptr();
    info.kind = d.kind.as_ptr();
    info.device_type = d.device_type;
    write_sized(out, info)
}

#[no_mangle]
pub extern "C" fn transcribe_backend_available(kind: transcribe_backend_request) -> bool {
    let devs = devices();
    match kind {
        TRANSCRIBE_BACKEND_AUTO => !devs.is_empty(),
        TRANSCRIBE_BACKEND_CPU | TRANSCRIBE_BACKEND_CPU_ACCEL => devs.iter().any(|d| d.backend == BackendKind::Cpu),
        TRANSCRIBE_BACKEND_VULKAN => devs.iter().any(|d| d.backend == BackendKind::Gpu),
        _ => false,
    }
}

#[no_mangle]
pub extern "C" fn transcribe_model_device(model: *const transcribe_model) -> transcribe_device_t {
    let Some(m) = model_ref(model) else {
        return std::ptr::null_mut();
    };
    devices()
        .iter()
        .find(|d| d.backend == m.backend && m.gpu_device.is_none_or(|i| i == d.index))
        .map_or(std::ptr::null_mut(), |d| d as *const RegDevice as transcribe_device_t)
}

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

pub(crate) struct Model {
    pub(crate) path: PathBuf,
    pub(crate) backend: BackendKind,
    /// The GPU it runs on (`LoadOptions::gpu_device`), fixed at load.
    pub(crate) gpu_device: Option<usize>,
    pub(crate) arch: CString,
    /// `1 << transcribe_feature` for each supported feature.
    pub(crate) features: u32,
    /// Whether `native_stream()` is available on this model.
    pub(crate) supports_streaming: bool,
    /// The instance loaded by `transcribe_model_load_file` (kv_type auto),
    /// handed to the first session that can use it.
    pub(crate) preloaded: Mutex<Option<Box<dyn Session>>>,
    pub(crate) load_ms: f32,
    /// `stt.variant` ("" when absent).
    pub(crate) variant: CString,
    /// Scalar-string GGUF metadata (`transcribe_model_meta_val_str`).
    pub(crate) meta: std::collections::HashMap<String, CString>,
    /// The vocabulary's encoder (`transcribe_tokenize`), when it has one.
    pub(crate) tokenizer: Option<transcribe_core::Tokenizer>,
    /// Input and decoder-context bounds (transcribe.cpp's formulas).
    pub(crate) limits: Limits,
}

#[derive(Default)]
struct Res {
    text: CString,
    raw_text: Option<CString>,
    lang: Option<CString>,
    segs: Vec<Seg>,
    words: Vec<WordRec>,
    tokens: Vec<TokenRec>,
    ts: transcribe_timestamp_kind,
    /// Speaker rows (`transcribe_speaker_segment`), in emission order.
    speakers: Vec<SpeakerRec>,
    /// This result's own decode time (`Transcript::decode_secs`), ms.
    decode_ms: f32,
}

struct SpeakerRec {
    t0_ms: i64,
    t1_ms: i64,
    id: i32,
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

struct TokenRec {
    id: c_int,
    p: f32,
    t0_ms: i64,
    t1_ms: i64,
    seg: c_int,
    word: c_int,
    text: CString,
}

struct StreamBox {
    streamer: Streamer,
    state: transcribe_stream_state,
    revision: i32,
    last_status: transcribe_status,
    input_samples: usize,
    full_text: CString,
    committed_text: CString,
    tentative_text: CString,
}

pub(crate) struct Sess {
    pub(crate) inner: Box<dyn Session>,
    model: *mut Model,
    owns_model: bool,
    result: Res,
    batch: Vec<(transcribe_status, Res)>,
    stream: Option<StreamBox>,
    stream_state: transcribe_stream_state,
    stream_revision: i32,
    stream_last_status: transcribe_status,
    abort: Option<(unsafe extern "C" fn(*mut c_void) -> bool, *mut c_void)>,
    aborted: bool,
    /// Stage times of the last run (`transcribe_timings`), ms.
    mel_ms: f32,
    encode_ms: f32,
    decode_ms: f32,
    /// `transcribe_session_params::n_ctx` (0 = model maximum).
    n_ctx: i32,
    /// An explicit F32 KV cache (AUTO and F16 store f16).
    kv_f32: bool,
}

impl Sess {
    /// Split the run that started at `t0` into front end, encoder (as the
    /// families recorded them) and the rest, decoding.
    fn set_stage_times(&mut self, t0: Instant) {
        let total = t0.elapsed().as_secs_f64();
        let (mel, enc) = transcribe_core::timing::stages();
        self.mel_ms = (mel * 1e3) as f32;
        self.encode_ms = (enc * 1e3) as f32;
        self.decode_ms = ((total - mel - enc).max(0.0) * 1e3) as f32;
    }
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

pub(crate) fn model_ref<'a>(m: *const transcribe_model) -> Option<&'a Model> {
    // SAFETY: handles come from this library (Box::into_raw) and stay alive
    // until the matching free, per the header's lifetime rules.
    unsafe { (m as *const Model).as_ref() }
}

pub(crate) fn sess_ref<'a>(s: *const transcribe_session) -> Option<&'a Sess> {
    // SAFETY: as in `model_ref`.
    unsafe { (s as *const Sess).as_ref() }
}

fn sess_mut<'a>(s: *mut transcribe_session) -> Option<&'a mut Sess> {
    // SAFETY: as in `model_ref`; one thread at a time per session.
    unsafe { (s as *mut Sess).as_mut() }
}

/// Run `f`, turning a panic into `TRANSCRIBE_ERR_BACKEND`.
pub(crate) fn guard(f: impl FnOnce() -> transcribe_status) -> transcribe_status {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(TRANSCRIBE_ERR_BACKEND)
}

// ---------------------------------------------------------------------------
// Caller-owned structs
// ---------------------------------------------------------------------------

/// Defaults overlaid with the caller's `struct_size` prefix (`None`: the
/// defaults; `Err`: `struct_size` is zero).
pub(crate) unsafe fn read_sized<T: Copy>(p: *const T, defaults: T) -> Result<T, transcribe_status> {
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
pub(crate) unsafe fn write_sized<T: Copy>(out: *mut T, value: T) -> transcribe_status {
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

pub(crate) unsafe fn init_sized<T>(p: *mut T) {
    if !p.is_null() {
        std::ptr::write_bytes(p as *mut u8, 0, std::mem::size_of::<T>());
        *(p as *mut u64) = std::mem::size_of::<T>() as u64;
    }
}

pub(crate) fn zeroed<T>() -> T {
    // SAFETY: the sys structs are plain C data; all-zero is their
    // `*_init` state apart from `struct_size`.
    unsafe { std::mem::zeroed() }
}

pub(crate) unsafe fn opt_str(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned()).filter(|s| !s.is_empty())
}

pub(crate) fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Status and version
// ---------------------------------------------------------------------------

pub(crate) fn status_of(e: &SessionError) -> transcribe_status {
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

/// GGUF facts the model handle reports without a session: variant,
/// scalar-string metadata, tokenizer, input and context bounds.
fn model_facts(path: &std::path::Path, arch: &str) -> (CString, std::collections::HashMap<String, CString>, Option<transcribe_core::Tokenizer>, Limits) {
    let Ok(g) = transcribe_core::gguf::GgufFile::open(path) else {
        return (CString::default(), Default::default(), None, Limits::default());
    };
    let meta = g
        .kv
        .iter()
        .filter_map(|(k, v)| match v {
            transcribe_core::gguf::MetaValue::String(s) => Some((k.clone(), cstring(s))),
            _ => None,
        })
        .collect::<std::collections::HashMap<_, _>>();
    let variant = meta.get("stt.variant").cloned().unwrap_or_default();
    let tok = transcribe_core::Tokenizer::from_gguf(&g).ok();
    (variant, meta, tok, transcribe_models::limits::model_limits(&g, arch))
}

pub(crate) fn load(path: &std::path::Path, backend: BackendKind, gpu_device: Option<usize>, kv: KvType) -> Result<Box<dyn Session>, transcribe_status> {
    let opts = LoadOptions { kv_type: kv, gpu_device, ..Default::default() };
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
        let mut backend = match p.backend {
            TRANSCRIBE_BACKEND_AUTO | TRANSCRIBE_BACKEND_CPU | TRANSCRIBE_BACKEND_CPU_ACCEL => BackendKind::Cpu,
            TRANSCRIBE_BACKEND_VULKAN => BackendKind::Gpu,
            _ => return TRANSCRIBE_ERR_BACKEND,
        };
        if backend == BackendKind::Gpu && !devices().iter().any(|d| d.backend == BackendKind::Gpu) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        let mut gpu_device = None;
        if !p.device.is_null() {
            let Some(d) = devices().iter().find(|d| (*d as *const RegDevice as transcribe_device_t) == p.device) else {
                return TRANSCRIBE_ERR_INVALID_ARG;
            };
            if p.backend != TRANSCRIBE_BACKEND_AUTO && d.backend != backend {
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
            backend = d.backend;
            gpu_device = (backend == BackendKind::Gpu).then_some(d.index);
        } else if backend == BackendKind::Gpu {
            gpu_device = match transcribe_core::backend::gpu_device_from_env() {
                Ok(i) => i,
                Err(_) => return TRANSCRIBE_ERR_INVALID_ARG,
            };
        }
        let path = PathBuf::from(CStr::from_ptr(path).to_string_lossy().into_owned());
        if !path.is_file() {
            return TRANSCRIBE_ERR_FILE_NOT_FOUND;
        }
        let t0 = Instant::now();
        let mut session = match load(&path, backend, gpu_device, KvType::Auto) {
            Ok(s) => s,
            Err(st) => return st,
        };
        let mut features = 0u32;
        for &(bit, f) in FEATURES {
            if session.supports(f) {
                features |= 1 << bit;
            }
        }
        // Every decoding family polls the abort callback (partial results).
        if roles::roles_for_arch(session.arch()) & TRANSCRIBE_ROLE_ASR != 0 {
            features |= 1 << TRANSCRIBE_FEATURE_CANCELLATION;
        }
        if session.arch() == "whisper" {
            features |= 1 << TRANSCRIBE_FEATURE_LONG_FORM;
        }
        let supports_streaming = session.native_stream().is_some();
        let (variant, meta, tokenizer, limits) = model_facts(&path, session.arch());
        let model = Box::new(Model {
            path,
            backend,
            gpu_device,
            arch: cstring(session.arch()),
            features,
            supports_streaming,
            preloaded: Mutex::new(Some(session)),
            load_ms: t0.elapsed().as_secs_f32() * 1e3,
            variant,
            meta,
            tokenizer,
            limits,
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
            None => match load(&m.path, m.backend, m.gpu_device, kv) {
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
            stream: None,
            stream_state: TRANSCRIBE_STREAM_IDLE,
            stream_revision: 0,
            stream_last_status: TRANSCRIBE_OK,
            abort: None,
            aborted: false,
            mel_ms: 0.0,
            encode_ms: 0.0,
            decode_ms: 0.0,
            n_ctx: p.n_ctx.max(0),
            kv_f32: kv == KvType::F32,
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

#[no_mangle]
pub extern "C" fn transcribe_model_roles(model: *const transcribe_model) -> u32 {
    model_ref(model).map_or(0, |m| roles::roles_for_arch(m.arch.to_str().unwrap_or("")))
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_capabilities_init(out: *mut transcribe_capabilities) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_model_get_capabilities(
    model: *const transcribe_model,
    out_caps: *mut transcribe_capabilities,
) -> transcribe_status {
    let Some(m) = model_ref(model) else {
        return TRANSCRIBE_ERR_INVALID_ARG;
    };
    let arch = m.arch.to_str().unwrap_or("");
    if roles::roles_for_arch(arch) & TRANSCRIBE_ROLE_ASR == 0 {
        return TRANSCRIBE_ERR_UNSUPPORTED_ROLE;
    }
    let mut c: transcribe_capabilities = zeroed();
    c.native_sample_rate = 16000;
    c.max_timestamp_kind = match arch {
        "whisper" | "parakeet" | "granite5_ctc" | "medasr" | "gigaam" | "wav2vec2" | "tinyasr" => TRANSCRIBE_TIMESTAMPS_TOKEN,
        "sensevoice" | "canary" => TRANSCRIBE_TIMESTAMPS_WORD,
        _ => TRANSCRIBE_TIMESTAMPS_NONE,
    };
    c.supports_language_detect = matches!(arch, "whisper" | "qwen3_asr" | "sensevoice" | "voxtral");
    c.supports_translate = matches!(arch, "whisper" | "canary" | "granite" | "qwen3_asr");
    c.supports_streaming = m.supports_streaming || arch == "parakeet";
    // voxtral_realtime by default; the shared Qwen3 decoder opt-in (spec_k_drafts > 0).
    c.supports_spec_decode = matches!(arch, "voxtral_realtime" | "qwen3_asr" | "granite" | "voxtral" | "funasr_nano" | "moss" | "canary_qwen");
    c.max_audio_ms = m.limits.max_audio_ms;
    write_sized(out_caps, c)
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

unsafe fn run_params(
    p: *const transcribe_run_params,
    arch: &str,
    abort: Option<AbortHook>,
) -> Result<RunParams, transcribe_status> {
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
    let toggle = |v: u32| match v {
        0 => Ok(Toggle::Default),
        1 => Ok(Toggle::Off),
        2 => Ok(Toggle::On),
        _ => Err(TRANSCRIBE_ERR_INVALID_ARG),
    };
    rp.pnc = toggle(p.pnc as u32)?;
    rp.itn = toggle(p.itn as u32)?;
    rp.diarize = toggle(p.diarize as u32)?;
    rp.target_language = opt_str(p.target_language).filter(|s| !s.is_empty());
    rp.keep_special_tags = p.keep_special_tags;
    rp.transcript_style = match p.transcript_style {
        TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT => TranscriptStyle::Default,
        TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM => TranscriptStyle::Verbatim,
        TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN => TranscriptStyle::Clean,
        _ => return Err(TRANSCRIBE_ERR_INVALID_ARG),
    };
    if !p.family.is_null() {
        ext::parse_whisper_run_ext(p.family, arch, &mut rp)?;
    }
    rp.abort = abort;
    Ok(rp)
}

fn abort_hook(s: &Sess) -> Option<AbortHook> {
    s.abort.map(|(cb, ud)| {
        let caller = CallerAbort(cb, ud);
        AbortHook(std::sync::Arc::new(move || caller.fire()))
    })
}

/// `speaker_id` of the C ABI: 1-based, 0 = no attribution. The families
/// label speakers 1-based already (`S01`, `Speaker 1`, `SPEAKER_01`).
pub(crate) fn speaker_id(s: &Option<String>) -> i32 {
    s.as_deref()
        .and_then(|s| s.trim_start_matches(|c: char| !c.is_ascii_digit()).parse::<i32>().ok())
        .map_or(0, |n| n.max(0))
}

fn result_of(tr: &Transcript) -> Res {
    let ms = |s: f64| (s * 1000.0).round() as i64;
    let mut r = Res {
        text: cstring(&tr.text),
        raw_text: tr.raw_text.as_deref().map(cstring),
        lang: tr.language.as_deref().map(cstring),
        ..Default::default()
    };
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
        let id = speaker_id(&seg.speaker);
        if id > 0 {
            r.speakers.push(SpeakerRec { t0_ms: ms(seg.start), t1_ms: ms(seg.end), id });
        }
    }
    r.decode_ms = (tr.decode_secs * 1e3) as f32;
    for t in &tr.tokens {
        r.tokens.push(TokenRec {
            id: t.id,
            p: t.p,
            t0_ms: ms(t.start),
            t1_ms: ms(t.end),
            seg: t.seg_index.map_or(-1, |v| v as c_int),
            word: t.word_index.map_or(-1, |v| v as c_int),
            text: cstring(&t.text),
        });
    }
    r.ts = if !r.tokens.is_empty() {
        TRANSCRIBE_TIMESTAMPS_TOKEN
    } else if !r.words.is_empty() {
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
        let arch = s.inner.arch().to_string();
        let rp = match run_params(params, &arch, hook.clone()) {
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
        transcribe_core::timing::reset();
        let out = s.inner.run(audio, &rp);
        s.set_stage_times(t0);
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
        let arch = s.inner.arch().to_string();
        let rp = match run_params(params, &arch, hook.clone()) {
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
        transcribe_core::timing::reset();
        let mut outs = s.inner.run_batch(&valid, &rp).into_iter();
        s.set_stage_times(t0);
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
    t.mel_ms = s.mel_ms;
    t.encode_ms = s.encode_ms;
    t.decode_ms = s.decode_ms;
    write_sized(out, t)
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

fn text_ptr(r: Option<&Res>) -> *const c_char {
    r.map_or(c"".as_ptr(), |r| r.text.as_ptr())
}

fn raw_text_ptr(r: Option<&Res>) -> *const c_char {
    r.map_or(c"".as_ptr(), |r| r.raw_text.as_ref().unwrap_or(&r.text).as_ptr())
}

fn lang_ptr(r: Option<&Res>) -> *const c_char {
    r.and_then(|r| r.lang.as_ref()).map_or(std::ptr::null(), |l| l.as_ptr())
}

unsafe fn put_segment(r: Option<&Res>, j: c_int, out: *mut transcribe_segment) -> transcribe_status {
    let Some(seg) = r.and_then(|r| usize::try_from(j).ok().and_then(|j| r.segs.get(j))) else {
        // Out of range / no result: OK with the caller's struct untouched.
        return check_out(out);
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
        // Out of range / no result: OK with the caller's struct untouched.
        return check_out(out);
    };
    let mut o: transcribe_word = zeroed();
    o.t0_ms = w.t0_ms;
    o.t1_ms = w.t1_ms;
    o.seg_index = w.seg;
    o.text = w.text.as_ptr();
    write_sized(out, o)
}

unsafe fn put_token(r: Option<&Res>, j: c_int, out: *mut transcribe_token) -> transcribe_status {
    let Some(t) = r.and_then(|r| usize::try_from(j).ok().and_then(|j| r.tokens.get(j))) else {
        // Out of range / no result: OK with the caller's struct untouched.
        return check_out(out);
    };
    let mut o: transcribe_token = zeroed();
    o.id = t.id;
    o.p = t.p;
    o.t0_ms = t.t0_ms;
    o.t1_ms = t.t1_ms;
    o.seg_index = t.seg;
    o.word_index = t.word;
    o.text = t.text.as_ptr();
    write_sized(out, o)
}

/// Row-accessor validation without a row to write: INVALID_ARG on NULL,
/// BAD_STRUCT_SIZE on an uninitialized struct, otherwise OK.
unsafe fn check_out<T>(out: *mut T) -> transcribe_status {
    if out.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if *(out as *const u64) == 0 {
        return TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
    }
    TRANSCRIBE_OK
}

unsafe fn put_speaker(r: Option<&Res>, j: c_int, out: *mut transcribe_speaker_segment) -> transcribe_status {
    let Some(sp) = r.and_then(|r| usize::try_from(j).ok().and_then(|j| r.speakers.get(j))) else {
        return check_out(out);
    };
    let mut o: transcribe_speaker_segment = zeroed();
    o.t0_ms = sp.t0_ms;
    o.t1_ms = sp.t1_ms;
    o.speaker_id = sp.id;
    // No family reports an attribution confidence.
    o.p = f32::NAN;
    write_sized(out, o)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_token_init(out: *mut transcribe_token) {
    init_sized(out)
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
    raw_text_ptr(single(session))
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
pub extern "C" fn transcribe_n_tokens(session: *const transcribe_session) -> c_int {
    single(session).map_or(0, |r| r.tokens.len() as c_int)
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
pub unsafe extern "C" fn transcribe_get_token(session: *const transcribe_session, i: c_int, out: *mut transcribe_token) -> transcribe_status {
    put_token(single(session), i, out)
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
    raw_text_ptr(batch_at(session, i).map(|b| &b.1))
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
pub extern "C" fn transcribe_batch_n_tokens(session: *const transcribe_session, i: c_int) -> c_int {
    batch_at(session, i).map_or(0, |b| b.1.tokens.len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_segment(session: *const transcribe_session, i: c_int, j: c_int, out: *mut transcribe_segment) -> transcribe_status {
    put_segment(batch_at(session, i).map(|b| &b.1), j, out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_word(session: *const transcribe_session, i: c_int, j: c_int, out: *mut transcribe_word) -> transcribe_status {
    put_word(batch_at(session, i).map(|b| &b.1), j, out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_token(session: *const transcribe_session, i: c_int, j: c_int, out: *mut transcribe_token) -> transcribe_status {
    put_token(batch_at(session, i).map(|b| &b.1), j, out)
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_params_init(params: *mut transcribe_stream_params) {
    init_sized(params)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_update_init(out: *mut transcribe_stream_update) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_text_init(out: *mut transcribe_stream_text) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_get_text(
    session: *const transcribe_session,
    out: *mut transcribe_stream_text,
) -> transcribe_status {
    if out.is_null() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let mut o: transcribe_stream_text = zeroed();
    if let Some(s) = sess_ref(session) {
        if let Some(sb) = &s.stream {
            o.full_text = sb.full_text.as_ptr();
            o.full_text_bytes = sb.full_text.as_bytes().len() as u64;
            o.committed_text = sb.committed_text.as_ptr();
            o.committed_text_bytes = sb.committed_text.as_bytes().len() as u64;
            o.tentative_text = sb.tentative_text.as_ptr();
            o.tentative_text_bytes = sb.tentative_text.as_bytes().len() as u64;
            o.raw_tentative_start_bytes = sb.committed_text.as_bytes().len() as u64;
        } else {
            o.full_text = s.result.text.as_ptr();
            o.full_text_bytes = s.result.text.as_bytes().len() as u64;
            o.committed_text = c"".as_ptr();
            o.tentative_text = c"".as_ptr();
        }
    } else {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    write_sized(out, o)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_begin(
    session: *mut transcribe_session,
    run_params_in: *const transcribe_run_params,
    stream_params_in: *const transcribe_stream_params,
) -> transcribe_status {
    guard(|| {
        let Some(s) = sess_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if s.stream_state == TRANSCRIBE_STREAM_ACTIVE {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let hook = abort_hook(s);
        let arch = s.inner.arch().to_string();
        let rp = match run_params(run_params_in, &arch, hook) {
            Ok(p) => p,
            Err(st) => return st,
        };
        if rp.task == Task::Translate {
            return TRANSCRIBE_ERR_UNSUPPORTED_TASK;
        }
        let mut sdefs: transcribe_stream_params = zeroed();
        sdefs.struct_size = std::mem::size_of::<transcribe_stream_params>() as u64;
        let sp = match read_sized(stream_params_in, sdefs) {
            Ok(p) => p,
            Err(st) => return st,
        };
        let stream_ext = match ext::parse_stream_ext(sp.family, &arch) {
            Ok(e) => e,
            Err(st) => return st,
        };
        if let Some(ref e) = stream_ext {
            if let Err(err) = s.inner.configure_stream(e) {
                return status_of(&err);
            }
        }
        let cfg = StreamConfig { ext: stream_ext, ..StreamConfig::default() };
        s.result = Res::default();
        s.aborted = false;
        s.stream_state = TRANSCRIBE_STREAM_ACTIVE;
        s.stream_revision = 0;
        s.stream_last_status = TRANSCRIBE_OK;
        s.stream = Some(StreamBox {
            streamer: Streamer::new(cfg, rp),
            state: TRANSCRIBE_STREAM_ACTIVE,
            revision: 0,
            last_status: TRANSCRIBE_OK,
            input_samples: 0,
            full_text: CString::default(),
            committed_text: CString::default(),
            tentative_text: CString::default(),
        });
        TRANSCRIBE_OK
    })
}

fn sync_stream_text(s: &mut Sess, committed: &str, tentative: &str) -> (bool, bool) {
    let sb = s.stream.as_mut().unwrap();
    let prev_c = sb.committed_text.as_bytes().to_vec();
    let prev_t = sb.tentative_text.as_bytes().to_vec();
    let full = if committed.is_empty() {
        tentative.to_string()
    } else if tentative.is_empty() {
        committed.to_string()
    } else {
        format!("{committed} {tentative}")
    };
    sb.full_text = cstring(&full);
    sb.committed_text = cstring(committed);
    sb.tentative_text = cstring(tentative);
    s.result.text = cstring(&full);
    let c_changed = sb.committed_text.as_bytes() != prev_c.as_slice();
    let t_changed = sb.tentative_text.as_bytes() != prev_t.as_slice();
    (c_changed, t_changed)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_feed(
    session: *mut transcribe_session,
    pcm: *const f32,
    n_samples: c_int,
    update: *mut transcribe_stream_update,
) -> transcribe_status {
    guard(|| {
        if !update.is_null() {
            let sz = *(update as *const u64);
            if sz == 0 {
                return TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
            }
            let _ = write_sized(update, zeroed::<transcribe_stream_update>());
        }
        let Some(s) = sess_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if s.stream_state != TRANSCRIBE_STREAM_ACTIVE || pcm.is_null() || n_samples <= 0 {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let audio = std::slice::from_raw_parts(pcm, n_samples as usize);
        if audio.iter().any(|v| !v.is_finite()) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let mut sb = match s.stream.take() {
            Some(sb) => sb,
            None => return TRANSCRIBE_ERR_INVALID_ARG,
        };
        sb.input_samples += audio.len();
        let res = sb.streamer.feed(s.inner.as_mut(), audio);
        let committed_str = sb.streamer.committed_text().to_string();
        s.stream = Some(sb);
        match res {
            Ok(opt_upd) => {
                let (c_changed, t_changed) = if let Some(upd) = &opt_upd {
                    sync_stream_text(s, &committed_str, &upd.tentative)
                } else {
                    (false, false)
                };
                let changed = opt_upd.is_some() && (c_changed || t_changed);
                if changed {
                    s.stream_revision += 1;
                }
                let sb = s.stream.as_mut().unwrap();
                sb.revision = s.stream_revision;
                if !update.is_null() {
                    let mut u: transcribe_stream_update = zeroed();
                    u.result_changed = changed;
                    u.is_final = false;
                    u.revision = s.stream_revision;
                    u.input_received_ms = (sb.input_samples as i64 * 1000) / 16000;
                    u.committed_changed = c_changed;
                    u.tentative_changed = t_changed;
                    let _ = write_sized(update, u);
                }
                TRANSCRIBE_OK
            }
            Err(e) => {
                let st = status_of(&e);
                if matches!(e, SessionError::Aborted(_)) {
                    s.aborted = true;
                }
                s.stream_state = TRANSCRIBE_STREAM_FAILED;
                s.stream_last_status = st;
                if let Some(sb) = &mut s.stream {
                    sb.state = TRANSCRIBE_STREAM_FAILED;
                    sb.last_status = st;
                }
                st
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_stream_finalize(
    session: *mut transcribe_session,
    update: *mut transcribe_stream_update,
) -> transcribe_status {
    guard(|| {
        if !update.is_null() {
            let sz = *(update as *const u64);
            if sz == 0 {
                return TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
            }
            let _ = write_sized(update, zeroed::<transcribe_stream_update>());
        }
        let Some(s) = sess_mut(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
        if s.stream_state != TRANSCRIBE_STREAM_ACTIVE {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        let mut sb = match s.stream.take() {
            Some(sb) => sb,
            None => return TRANSCRIBE_ERR_INVALID_ARG,
        };
        let res = sb.streamer.finish(s.inner.as_mut());
        let committed_str = sb.streamer.committed_text().to_string();
        s.stream = Some(sb);
        match res {
            Ok(_) => {
                let (c_changed, t_changed) = sync_stream_text(s, &committed_str, "");
                s.stream_revision += 1;
                s.stream_state = TRANSCRIBE_STREAM_FINISHED;
                let sb = s.stream.as_mut().unwrap();
                sb.state = TRANSCRIBE_STREAM_FINISHED;
                sb.revision = s.stream_revision;
                if !update.is_null() {
                    let mut u: transcribe_stream_update = zeroed();
                    u.result_changed = true;
                    u.is_final = true;
                    u.revision = s.stream_revision;
                    u.input_received_ms = (sb.input_samples as i64 * 1000) / 16000;
                    u.audio_committed_ms = u.input_received_ms;
                    u.committed_changed = c_changed;
                    u.tentative_changed = t_changed;
                    let _ = write_sized(update, u);
                }
                TRANSCRIBE_OK
            }
            Err(e) => {
                let st = status_of(&e);
                if matches!(e, SessionError::Aborted(_)) {
                    s.aborted = true;
                }
                s.stream_state = TRANSCRIBE_STREAM_FAILED;
                s.stream_last_status = st;
                if let Some(sb) = &mut s.stream {
                    sb.state = TRANSCRIBE_STREAM_FAILED;
                    sb.last_status = st;
                }
                st
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn transcribe_stream_reset(session: *mut transcribe_session) {
    if let Some(s) = sess_mut(session) {
        s.stream = None;
        s.stream_state = TRANSCRIBE_STREAM_IDLE;
        s.stream_revision = 0;
        s.stream_last_status = TRANSCRIBE_OK;
        s.result = Res::default();
        s.aborted = false;
    }
}

#[no_mangle]
pub extern "C" fn transcribe_stream_get_state(session: *const transcribe_session) -> transcribe_stream_state {
    sess_ref(session).map_or(TRANSCRIBE_STREAM_IDLE, |s| s.stream_state)
}

#[no_mangle]
pub extern "C" fn transcribe_stream_revision(session: *const transcribe_session) -> c_int {
    sess_ref(session).map_or(0, |s| s.stream_revision)
}

#[no_mangle]
pub extern "C" fn transcribe_stream_n_committed_segments(session: *const transcribe_session) -> c_int {
    sess_ref(session).map_or(0, |s| s.result.segs.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_stream_n_committed_words(session: *const transcribe_session) -> c_int {
    sess_ref(session).map_or(0, |s| s.result.words.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_stream_n_committed_tokens(session: *const transcribe_session) -> c_int {
    sess_ref(session).map_or(0, |s| s.result.tokens.len() as c_int)
}

#[no_mangle]
pub extern "C" fn transcribe_stream_last_status(session: *const transcribe_session) -> transcribe_status {
    sess_ref(session).map_or(TRANSCRIBE_OK, |s| s.stream_last_status)
}

// ---------------------------------------------------------------------------
// Speaker segments
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn transcribe_speaker_segment_init(out: *mut transcribe_speaker_segment) {
    init_sized(out)
}

#[no_mangle]
pub extern "C" fn transcribe_n_speaker_segments(session: *const transcribe_session) -> c_int {
    single(session).map_or(0, |r| r.speakers.len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_get_speaker_segment(
    session: *const transcribe_session,
    i: c_int,
    out: *mut transcribe_speaker_segment,
) -> transcribe_status {
    put_speaker(single(session), i, out)
}

#[no_mangle]
pub extern "C" fn transcribe_batch_n_speaker_segments(session: *const transcribe_session, i: c_int) -> c_int {
    batch_at(session, i).map_or(0, |b| b.1.speakers.len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_speaker_segment(
    session: *const transcribe_session,
    i: c_int,
    j: c_int,
    out: *mut transcribe_speaker_segment,
) -> transcribe_status {
    put_speaker(batch_at(session, i).map(|b| &b.1), j, out)
}

// ---------------------------------------------------------------------------
// Timings
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn transcribe_batch_get_timings(
    session: *const transcribe_session,
    i: c_int,
    out: *mut transcribe_timings,
) -> transcribe_status {
    let Some(s) = sess_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    if usize::try_from(i).ok().and_then(|i| s.batch.get(i)).is_none() {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    let mut t: transcribe_timings = zeroed();
    t.struct_size = std::mem::size_of::<transcribe_timings>() as u64;
    t.load_ms = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    // The batch's stage times amortized over the utterances (the encoders
    // and the lockstep decode serve them all at once).
    let n = s.batch.len().max(1) as f32;
    t.mel_ms = s.mel_ms / n;
    t.encode_ms = s.encode_ms / n;
    t.decode_ms = s.decode_ms / n;
    write_sized(out, t)
}

#[no_mangle]
pub extern "C" fn transcribe_print_timings(session: *const transcribe_session) {
    let Some(s) = sess_ref(session) else { return };
    let load = model_ref(s.model as *const transcribe_model).map_or(0.0, |m| m.load_ms);
    log_msg(
        TRANSCRIBE_LOG_LEVEL_INFO,
        &format!("transcribe timings: load {load:.2} ms, mel {:.2} ms, encode {:.2} ms, decode {:.2} ms\n", s.mel_ms, s.encode_ms, s.decode_ms),
    );
}

#[no_mangle]
pub extern "C" fn transcribe_reset_timings(session: *mut transcribe_session) {
    if let Some(s) = sess_mut(session) {
        s.mel_ms = 0.0;
        s.encode_ms = 0.0;
        s.decode_ms = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------

enum LogSink {
    /// Nothing installed: messages go to stderr.
    Stderr,
    /// `transcribe_log_set(NULL, ..)`: dropped.
    Off,
    Callback(unsafe extern "C" fn(transcribe_log_level, *const c_char, *mut c_void), usize),
}

static LOG: Mutex<LogSink> = Mutex::new(LogSink::Stderr);

#[no_mangle]
pub extern "C" fn transcribe_log_set(cb: transcribe_log_callback, userdata: *mut c_void) {
    if let Ok(mut g) = LOG.lock() {
        *g = match cb {
            Some(f) => LogSink::Callback(f, userdata as usize),
            None => LogSink::Off,
        };
    }
}

/// Emit `msg` through the installed sink (stderr by default).
pub(crate) fn log_msg(level: transcribe_log_level, msg: &str) {
    let Ok(g) = LOG.lock() else { return };
    match *g {
        LogSink::Stderr => eprint!("{msg}"),
        LogSink::Off => {}
        LogSink::Callback(f, ud) => {
            let c = cstring(msg);
            // A panic in a C callback cannot unwind into us; contain anything Rust-side.
            let _ = std::panic::catch_unwind(|| unsafe { f(level, c.as_ptr(), ud as *mut c_void) });
        }
    }
}

// ---------------------------------------------------------------------------
// Backend initialization (static build: backends are compiled in)
// ---------------------------------------------------------------------------

/// The mask fixed by the first init call (`u64::MAX`: not fixed yet).
static BACKEND_MASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// `TRANSCRIBE_BACKENDS=cpu,vulkan,...` narrowing (`all` when unset).
fn env_backend_mask() -> u32 {
    let Ok(v) = std::env::var("TRANSCRIBE_BACKENDS") else { return TRANSCRIBE_BACKEND_MASK_ALL };
    let mut m = 0u32;
    for t in v.split(',').map(|t| t.trim().to_ascii_lowercase()) {
        m |= match t.as_str() {
            "cpu" => TRANSCRIBE_BACKEND_MASK_CPU,
            "metal" => TRANSCRIBE_BACKEND_MASK_METAL,
            "vulkan" => TRANSCRIBE_BACKEND_MASK_VULKAN,
            "cuda" => TRANSCRIBE_BACKEND_MASK_CUDA,
            "rocm" => TRANSCRIBE_BACKEND_MASK_ROCM,
            "other" => TRANSCRIBE_BACKEND_MASK_OTHER,
            "all" => TRANSCRIBE_BACKEND_MASK_ALL,
            _ => 0,
        };
    }
    m
}

#[no_mangle]
pub extern "C" fn transcribe_allowed_backends() -> u32 {
    let fixed = BACKEND_MASK.load(std::sync::atomic::Ordering::Acquire);
    let host = if fixed == u64::MAX { TRANSCRIBE_BACKEND_MASK_ALL } else { fixed as u32 };
    // CPU is always allowed.
    (host & env_backend_mask()) | TRANSCRIBE_BACKEND_MASK_CPU
}

/// Fix the mask (first call wins; a different later mask is an error).
fn fix_backend_mask(mask: u32) -> transcribe_status {
    use std::sync::atomic::Ordering;
    match BACKEND_MASK.compare_exchange(u64::MAX, mask as u64, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => TRANSCRIBE_OK,
        Err(prev) if prev as u32 == mask => TRANSCRIBE_OK,
        Err(_) => TRANSCRIBE_ERR_BACKEND,
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_init_backends(artifact_dir: *const c_char) -> transcribe_status {
    let Some(dir) = opt_str(artifact_dir).filter(|d| !d.is_empty()) else {
        return TRANSCRIBE_ERR_INVALID_ARG;
    };
    if !std::path::Path::new(&dir).is_dir() {
        return TRANSCRIBE_ERR_FILE_NOT_FOUND;
    }
    transcribe_init_backends_default()
}

#[no_mangle]
pub extern "C" fn transcribe_init_backends_default() -> transcribe_status {
    // Backends are compiled in: nothing to load. Fix the mask in effect.
    let _ = fix_backend_mask(TRANSCRIBE_BACKEND_MASK_ALL);
    if devices().is_empty() {
        TRANSCRIBE_ERR_BACKEND
    } else {
        TRANSCRIBE_OK
    }
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_backend_init_params_init(p: *mut transcribe_backend_init_params) {
    if p.is_null() {
        return;
    }
    let mut v: transcribe_backend_init_params = zeroed();
    v.struct_size = std::mem::size_of::<transcribe_backend_init_params>() as u64;
    v.allowed_backends = TRANSCRIBE_BACKEND_MASK_ALL;
    *p = v;
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_init_backends_ex(params: *const transcribe_backend_init_params) -> transcribe_status {
    guard(|| {
        let mut defs: transcribe_backend_init_params = zeroed();
        defs.struct_size = std::mem::size_of::<transcribe_backend_init_params>() as u64;
        defs.allowed_backends = TRANSCRIBE_BACKEND_MASK_ALL;
        let p = if params.is_null() {
            defs
        } else {
            match read_sized(params, defs) {
                Ok(p) => p,
                Err(st) => return st,
            }
        };
        let st = fix_backend_mask(p.allowed_backends);
        if st != TRANSCRIBE_OK {
            return st;
        }
        if p.artifact_dir.is_null() {
            transcribe_init_backends_default()
        } else {
            transcribe_init_backends(p.artifact_dir)
        }
    })
}

// ---------------------------------------------------------------------------
// Model metadata, limits, tokenization
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn transcribe_model_variant_string(model: *const transcribe_model) -> *const c_char {
    model_ref(model).map_or(c"".as_ptr(), |m| m.variant.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_model_meta_val_str(model: *const transcribe_model, key: *const c_char) -> *const c_char {
    let (Some(m), Some(k)) = (model_ref(model), opt_str(key)) else { return c"".as_ptr() };
    m.meta.get(&k).map_or(c"".as_ptr(), |v| v.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_session_limits_init(out: *mut transcribe_session_limits) {
    init_sized(out)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_session_get_limits(
    session: *const transcribe_session,
    out: *mut transcribe_session_limits,
) -> transcribe_status {
    let Some(s) = sess_ref(session) else { return TRANSCRIBE_ERR_INVALID_ARG };
    let limits = model_ref(s.model as *const transcribe_model).map_or(Limits::default(), |m| m.limits);
    let e = limits.effective(s.n_ctx, s.kv_f32);
    let mut l: transcribe_session_limits = zeroed();
    l.struct_size = std::mem::size_of::<transcribe_session_limits>() as u64;
    l.effective_n_ctx = e.n_ctx;
    l.effective_max_audio_ms = e.max_audio_ms;
    l.max_kv_bytes = e.max_kv_bytes;
    write_sized(out, l)
}

#[no_mangle]
pub unsafe extern "C" fn transcribe_tokenize(
    model: *const transcribe_model,
    text: *const c_char,
    tokens: *mut i32,
    n_max: usize,
) -> c_int {
    let (Some(m), false) = (model_ref(model), text.is_null()) else { return c_int::MIN };
    let Some(tok) = m.tokenizer.as_ref() else { return c_int::MIN };
    let text = CStr::from_ptr(text).to_string_lossy();
    let Ok(ids) = tok.encode(&text) else { return c_int::MIN };
    if ids.len() > c_int::MAX as usize {
        return c_int::MIN;
    }
    if ids.len() > n_max || (tokens.is_null() && !ids.is_empty()) {
        return -(ids.len() as c_int);
    }
    std::ptr::copy_nonoverlapping(ids.as_ptr(), tokens, ids.len());
    ids.len() as c_int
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
        assert_eq!(speaker_id(&Some("S01".into())), 1);
        assert_eq!(speaker_id(&Some("Speaker 2".into())), 2);
        assert_eq!(speaker_id(&Some("SPEAKER_03".into())), 3);
        assert_eq!(speaker_id(&None), 0);
    }

    #[test]
    fn device_enumeration_exposes_cpu() {
        let n = transcribe_device_count();
        assert!(n >= 1);
        assert!(transcribe_backend_available(TRANSCRIBE_BACKEND_CPU));
        let dev = transcribe_device_get(0);
        assert!(!dev.is_null());
        assert!(transcribe_device_get(-1).is_null());
        assert!(transcribe_device_get(n).is_null());
        let mut info: transcribe_device_info = zeroed();
        unsafe {
            transcribe_device_info_init(&mut info);
            assert_eq!(transcribe_device_get_info(dev, &mut info), TRANSCRIBE_OK);
            let kind = CStr::from_ptr(info.kind).to_str().unwrap();
            assert_eq!(kind, "cpu");
            assert_eq!(info.device_type, TRANSCRIBE_DEVICE_TYPE_CPU);
        }
    }

    #[test]
    fn family_ext_init_and_check_match_fourcc() {
        let mut w: ext::transcribe_whisper_run_ext = zeroed();
        unsafe {
            ext::transcribe_whisper_run_ext_init(&mut w);
            assert_eq!(w.ext.kind, ext::TRANSCRIBE_EXT_KIND_WHISPER_RUN);
            assert_eq!(
                ext::transcribe_ext_check(
                    &w.ext,
                    ext::TRANSCRIBE_EXT_KIND_WHISPER_RUN,
                    std::mem::size_of::<ext::transcribe_whisper_run_ext>() as u64
                ),
                TRANSCRIBE_OK
            );
            assert_eq!(
                ext::transcribe_ext_check(&w.ext, ext::TRANSCRIBE_EXT_KIND_PARAKEET_STREAM, 16),
                TRANSCRIBE_ERR_INVALID_ARG
            );
        }
    }

    #[test]
    fn result_of_populates_tokens_and_raw_text() {
        let mut tr = Transcript::new("hello world".to_string());
        tr.raw_text = Some("<|en|>hello world".into());
        tr.tokens.push(transcribe_core::session::Token {
            id: 42,
            text: "hello".into(),
            start: 0.1,
            end: 0.5,
            p: 0.9,
            seg_index: Some(0),
            word_index: Some(0),
        });
        let r = result_of(&tr);
        assert_eq!(r.ts, TRANSCRIBE_TIMESTAMPS_TOKEN);
        assert_eq!(r.tokens.len(), 1);
        assert_eq!(r.tokens[0].id, 42);
        assert_eq!(r.tokens[0].t0_ms, 100);
        assert_eq!(r.tokens[0].t1_ms, 500);
        assert_eq!(r.raw_text.as_deref().unwrap().to_str().unwrap(), "<|en|>hello world");
    }

    #[test]
    fn role_bitmasks_cover_all_non_asr_arches() {
        assert_eq!(roles::roles_for_arch("whisper"), TRANSCRIBE_ROLE_ASR);
        assert_eq!(roles::roles_for_arch("silero_vad"), TRANSCRIBE_ROLE_VAD);
        assert_eq!(roles::roles_for_arch("sortformer"), TRANSCRIBE_ROLE_DIARIZE);
        assert_eq!(roles::roles_for_arch("nemotron3_diar"), TRANSCRIBE_ROLE_DIARIZE);
        assert_eq!(roles::roles_for_arch("ecapa_tdnn"), TRANSCRIBE_ROLE_LANGID);
        assert_eq!(roles::roles_for_arch("smart_turn"), TRANSCRIBE_ROLE_TURN);
        assert_eq!(roles::roles_for_arch("sava"), TRANSCRIBE_ROLE_TURN | TRANSCRIBE_ROLE_VAD);
    }
}
