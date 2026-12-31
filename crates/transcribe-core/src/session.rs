//! Public session API: run params, results, traits, and the model registry.
//!
//! Mirrors transcribe.cpp's public C API (`transcribe.h`): load a GGUF
//! model, run it over 16 kHz mono audio, get a transcript back. Rust
//! flavor: families are generic over the backend; `load_model`
//! dispatches Cpu/Gpu at the boundary and erases the backend behind
//! `Box<dyn Session>`.

use std::time::Instant;

use crate::gguf::GgufError;

/// Decode task (whisper-style task tokens; other families ignore).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    #[default]
    Transcribe,
    Translate,
    Instruct,
}

/// Timestamp granularity requested by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimestampKind {
    None,
    /// Richest granularity the model supports.
    #[default]
    Auto,
    Segment,
    Word,
    Token,
}

/// A per-run switch whose default is the model's (`transcribe_pnc_mode`,
/// `transcribe_itn_mode`, `transcribe_diarize_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Toggle {
    #[default]
    Default,
    Off,
    On,
}

impl Toggle {
    /// On/off, `default` when the caller left it to the model.
    pub fn resolve(self, default: bool) -> bool {
        match self {
            Toggle::Default => default,
            Toggle::Off => false,
            Toggle::On => true,
        }
    }
}

/// Transcript style (`transcribe_transcript_style`), for models that take
/// one (cohere_v2): verbatim keeps fillers and repetitions, clean drops them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptStyle {
    #[default]
    Default,
    Verbatim,
    Clean,
}

/// How an initial prompt composes with `condition_on_prev` on long-form Whisper runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WhisperPromptCondition {
    #[default]
    FirstSegment,
    AllSegments,
}

/// Whisper-specific run options (mirrors `transcribe_whisper_run_ext`).
#[derive(Debug, Clone)]
pub struct WhisperRunExt {
    /// Pre-tokenized initial prompt (takes precedence over `RunParams::prompt`).
    pub prompt_tokens: Option<Vec<i32>>,
    /// How the initial prompt composes with `condition_on_prev`.
    pub prompt_condition: WhisperPromptCondition,
    /// Cap for carried previous context tokens (`None` = default 223).
    pub max_prev_context_tokens: Option<usize>,
    /// Temperature fallback step (default 0.2; 0.0 disables fallback).
    pub temperature_inc: f32,
    /// Compression ratio fallback threshold (default 2.4; `+INF` disables).
    pub compression_ratio_thold: f32,
    /// Avg logprob fallback threshold (default -1.0; `-INF` disables).
    pub logprob_thold: f32,
    /// No-speech probability threshold (default 0.6; `+INF` disables).
    pub no_speech_thold: f32,
    /// Sampler seed when temperature > 0 (`0` = default seed).
    pub seed: u32,
    /// Max initial timestamp in seconds (default 1.0).
    pub max_initial_timestamp: f32,
}

impl Default for WhisperRunExt {
    fn default() -> Self {
        Self {
            prompt_tokens: None,
            prompt_condition: WhisperPromptCondition::FirstSegment,
            max_prev_context_tokens: None,
            temperature_inc: 0.2,
            compression_ratio_thold: 2.4,
            logprob_thold: -1.0,
            no_speech_thold: 0.6,
            seed: 0,
            max_initial_timestamp: 1.0,
        }
    }
}

/// Per-chunk Whisper observability (mirrors `transcribe_whisper_chunk_trace`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WhisperChunkTrace {
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub temperature_used: f32,
    pub compression_ratio: f32,
    pub avg_logprob: f32,
    pub no_speech_prob: f32,
    pub no_speech_triggered: bool,
    pub n_fallbacks: i32,
}

/// Cache-aware Parakeet streaming options (`transcribe_parakeet_stream_ext`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ParakeetStreamExt {
    /// Right-context lookahead in encoder frames (`None` or `-1` = model default).
    pub att_context_right: Option<i32>,
}

/// Buffered Parakeet streaming options (`transcribe_parakeet_buffered_stream_ext`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ParakeetBufferedStreamExt {
    /// Left context in ms (`None` or `-1` = model default).
    pub left_ms: Option<i32>,
    /// Chunk step in ms (`None` or `-1` = model default).
    pub chunk_ms: Option<i32>,
    /// Right lookahead in ms (`None` or `-1` = model default).
    pub right_ms: Option<i32>,
}

/// Voxtral Realtime streaming options (`transcribe_voxtral_realtime_stream_ext`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VoxtralRealtimeStreamExt {
    /// Transcription delay in 80 ms tokens (`1..=15` or `30`; `None` or `-1` = default).
    pub num_delay_tokens: Option<i32>,
    /// Minimum audio-time interval (ms) between tentative decodes (`None` or `-1` = default).
    pub min_decode_interval_ms: Option<i32>,
}

/// Moonshine Streaming options (`transcribe_moonshine_streaming_stream_ext`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MoonshineStreamingStreamExt {
    /// Minimum audio-time interval (ms) between tentative decodes (`None` or `-1` = default).
    pub min_decode_interval_ms: Option<i32>,
}

/// GigaAM streaming options (v4 and Multilingual v2).
#[derive(Debug, Clone, Copy, Default)]
pub struct GigaamStreamExt {
    /// Audio decoded at a time: 160, 320 or 640 ms (`None` = 640, the most accurate).
    pub future_context_ms: Option<u32>,
}

/// Family-specific streaming extension knobs.
#[derive(Debug, Clone, Copy)]
pub enum StreamExt {
    Parakeet(ParakeetStreamExt),
    ParakeetBuffered(ParakeetBufferedStreamExt),
    VoxtralRealtime(VoxtralRealtimeStreamExt),
    MoonshineStreaming(MoonshineStreamingStreamExt),
    Gigaam(GigaamStreamExt),
}

/// Per-run decoding options (mirrors `transcribe_run_params`).
#[derive(Debug, Clone)]
pub struct RunParams {
    pub task: Task,
    /// Whisper language hint (e.g. "es"); None = auto-detect.
    pub language: Option<String>,
    /// Context text for the model's conditioning slot; under
    /// [`Task::Instruct`], the instruction that replaces the transcription
    /// request.
    pub prompt: Option<String>,
    /// Transcript text the model continues from (the audio must contain its
    /// speech). An error on models without [`Feature::Prefix`].
    pub prefix: Option<String>,
    pub timestamps: TimestampKind,
    pub max_tokens: Option<usize>,
    pub temperature: f32,
    /// Suppress blanks/non-speech tokens (CTC families).
    pub suppress_blank: bool,
    /// Log-mel padding: pad audio to this many seconds (whisper: 30).
    pub pad_to_seconds: Option<f32>,
    /// Long-form: feed each window the text of the previous ones (whisper).
    /// Off by default, as upstream: it helps consistency but lets one bad
    /// window derail the following ones.
    pub condition_on_prev: bool,
    /// Custom vocabulary: terms in priority order, rendered the way each
    /// family takes them (prompt text, hotword block, phrase boosting).
    pub phrases: Vec<String>,
    /// Speculative decoding: draft tokens verified per decoder pass (greedy,
    /// output unchanged). `None` = the family default, `Some(0)` = off.
    pub spec_drafts: Option<usize>,
    /// Polled between decoder steps by families that support cancellation;
    /// returning true ends the run with [`SessionError::Aborted`].
    pub abort: Option<AbortHook>,
    /// Punctuation and capitalization (canary).
    pub pnc: Toggle,
    /// Inverse text normalization (sensevoice, funasr_nano).
    pub itn: Toggle,
    /// Speaker attribution (moss, granite -plus). Off unless `On`, as the
    /// library contract.
    pub diarize: Toggle,
    /// Output language of [`Task::Translate`] (canary, granite, voxtral).
    pub target_language: Option<String>,
    /// Keep control tokens (language tags, `<unk>`, sensevoice's
    /// `<|...|>` tags) in the text instead of stripping them.
    pub keep_special_tags: bool,
    pub transcript_style: TranscriptStyle,
    /// Whisper-specific run options (`whisper.h`).
    pub whisper: Option<WhisperRunExt>,
}

/// A cancellation callback (`transcribe_abort_callback`).
#[derive(Clone)]
pub struct AbortHook(pub std::sync::Arc<dyn Fn() -> bool + Send + Sync>);

impl AbortHook {
    pub fn fired(&self) -> bool {
        (self.0)()
    }
}

impl std::fmt::Debug for AbortHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AbortHook")
    }
}

impl RunParams {
    /// Whether the abort callback asks to stop now.
    pub fn aborted(&self) -> bool {
        self.abort.as_ref().is_some_and(AbortHook::fired)
    }
}

impl Default for RunParams {
    fn default() -> Self {
        RunParams {
            task: Task::default(),
            language: None,
            prompt: None,
            prefix: None,
            condition_on_prev: false,
            timestamps: TimestampKind::Auto,
            max_tokens: None,
            temperature: 0.0,
            suppress_blank: true,
            pad_to_seconds: None,
            phrases: Vec::new(),
            spec_drafts: None,
            abort: None,
            pnc: Toggle::Default,
            itn: Toggle::Default,
            diarize: Toggle::Default,
            target_language: None,
            keep_special_tags: false,
            transcript_style: TranscriptStyle::Default,
            whisper: None,
        }
    }
}

/// One decoded word with timing.
#[derive(Debug, Clone)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// One decoded token with timing (mirrors `transcribe_token`).
#[derive(Debug, Clone)]
pub struct Token {
    pub id: i32,
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub p: f32,
    pub seg_index: Option<usize>,
    pub word_index: Option<usize>,
}

/// One VAD speech segment (sample indices at 16 kHz).
#[derive(Debug, Clone)]
pub struct VadSegment {
    pub start_sample: i64,
    pub end_sample: i64,
}

/// VAD parameters (mirrors `transcribe_vad_params`; negative neg_threshold
/// resolves to max(threshold - 0.15, 0.01)).
#[derive(Debug, Clone)]
pub struct VadParams {
    pub threshold: f64,
    pub neg_threshold: f64,
    pub min_speech_ms: i64,
    pub min_silence_ms: i64,
    pub speech_pad_ms: i64,
    /// 0 = no limit.
    pub max_speech_ms: i64,
}

impl Default for VadParams {
    fn default() -> Self {
        VadParams {
            threshold: 0.5,
            neg_threshold: -1.0,
            min_speech_ms: 250,
            min_silence_ms: 100,
            speech_pad_ms: 30,
            max_speech_ms: 0,
        }
    }
}

/// One ranked language candidate (mirrors `transcribe_langid_candidate`).
#[derive(Debug, Clone)]
pub struct LangidCandidate {
    pub index: i32,
    pub code: String,
    pub name: String,
    /// Softmax probability over the allowed set.
    pub p: f32,
    pub logit: f32,
}

/// One transcript segment with timing and optional speaker.
#[derive(Debug, Clone)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<Word>,
    pub speaker: Option<String>,
}

/// Full transcription result (mirrors the C++ result accessors).
#[derive(Debug, Clone)]
pub struct Transcript {
    /// Clean full text (segments joined).
    pub text: String,
    /// Pre-cleanup raw decoded text (includes special tags / chat envelope
    /// when different from `text`; `None` falls back to `text` via [`Self::raw_text`]).
    pub raw_text: Option<String>,
    pub segments: Vec<Segment>,
    /// Token-level rows when `TimestampKind::Token` / `Auto` is populated.
    pub tokens: Vec<Token>,
    /// Detected/requested language (whisper langid, etc.).
    pub language: Option<String>,
    /// Decode throughput: tokens per second.
    pub tokens_per_second: f64,
    /// Wall-clock decode time.
    pub decode_secs: f64,
}

impl Transcript {
    pub fn new(text: String) -> Transcript {
        Transcript {
            text,
            raw_text: None,
            segments: Vec::new(),
            tokens: Vec::new(),
            language: None,
            tokens_per_second: 0.0,
            decode_secs: 0.0,
        }
    }

    /// Pre-cleanup raw text, falling back to `self.text` when identical.
    pub fn raw_text(&self) -> &str {
        self.raw_text.as_deref().unwrap_or(&self.text)
    }
}

/// Errors from the session layer.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("gguf: {0}")]
    Gguf(#[from] GgufError),
    #[error("unknown architecture: {0}")]
    UnknownArch(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// A run parameter the model cannot take as given.
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("{0}")]
    Other(String),
    /// The abort callback fired; carries what was decoded until then (the
    /// C API keeps it readable, as transcribe.cpp does).
    #[error("aborted by callback")]
    Aborted(Box<Transcript>),
}

impl SessionError {
    /// Aborted before anything was decoded.
    pub fn aborted_empty() -> Self {
        SessionError::Aborted(Box::new(Transcript::new(String::new())))
    }
}

/// A finished result, as [`SessionError::Aborted`] when the run was cut
/// short by the abort callback.
pub fn partial(r: Result<Transcript, SessionError>, aborted: bool) -> Result<Transcript, SessionError> {
    match r {
        Ok(tr) if aborted => Err(SessionError::Aborted(Box::new(tr))),
        r => r,
    }
}

/// Object-safe session trait: run transcription over 16 kHz mono audio.
pub trait Session: Send {
    /// Family name (the `general.architecture` value).
    fn arch(&self) -> &'static str;
    /// Transcribe one utterance.
    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError>;

    /// Transcribe several clips with one set of parameters, one result per
    /// clip in order. Families with a shared autoregressive decoder decode
    /// the clips in lockstep (on the CPU a step for N clips costs about what
    /// one does); the default runs them one after another.
    fn run_batch(&mut self, audios: &[&[f32]], params: &RunParams) -> Vec<Result<Transcript, SessionError>> {
        audios.iter().map(|a| self.run(a, params)).collect()
    }
    /// Feature probes (PNC/ITN/diarization/support flags).
    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Timestamps | Feature::Prompting)
    }
    /// VAD role: speech segments (sample indices at 16 kHz). Families
    /// without the VAD role return Unsupported.
    fn vad(&mut self, _audio: &[f32], _params: &VadParams) -> Result<Vec<VadSegment>, SessionError> {
        Err(SessionError::Unsupported(format!("{}: rol VAD", self.arch())))
    }
    /// LANGID role: ranked language candidates. `allowed` restricts the
    /// decision to those codes (empty = every label).
    fn langid(&mut self, _audio: &[f32], _allowed: &[String]) -> Result<Vec<LangidCandidate>, SessionError> {
        Err(SessionError::Unsupported(format!("{}: rol LANGID", self.arch())))
    }
    /// TURN role: probability that the speaker finished the turn.
    /// `threshold` negative = the model's recommended cut-off.
    fn turn(&mut self, _audio: &[f32], _threshold: f64) -> Result<f64, SessionError> {
        Err(SessionError::Unsupported(format!("{}: rol TURN", self.arch())))
    }
    /// The model's own streaming mode, when it has one that emits text as
    /// audio arrives. Models without it stream through
    /// [`crate::stream::Streamer`]'s windowed mode.
    fn native_stream(&mut self) -> Option<&mut dyn StreamSession> {
        None
    }
    /// Diarization operating point for the next `diarize` call
    /// (transcribe.cpp's `*_diarize_ext.preset`): 0 keeps the GGUF-shipped
    /// configuration, other values are the family's named latency presets.
    fn set_diarize_preset(&mut self, preset: u32) -> Result<(), SessionError> {
        if preset == 0 {
            Ok(())
        } else {
            Err(SessionError::Unsupported(format!("{}: no diarization presets", self.arch())))
        }
    }
    /// Configure family-specific streaming knobs before starting a native stream.
    fn configure_stream(&mut self, ext: &StreamExt) -> Result<(), SessionError> {
        Err(SessionError::Unsupported(format!(
            "{}: stream extension {:?} not supported",
            self.arch(),
            ext
        )))
    }
    /// Per-chunk Whisper observability traces from the most recent `run()`.
    fn whisper_chunk_traces(&self) -> &[WhisperChunkTrace] {
        &[]
    }
    /// DIARIZE role: speaker turns over the recording.
    fn diarize(&mut self, _audio: &[f32]) -> Result<Vec<Segment>, SessionError> {
        Err(SessionError::Unsupported(format!("{}: rol DIARIZE", self.arch())))
    }
}

/// Model capability probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    Pnc,
    Itn,
    Diarization,
    Timestamps,
    /// `RunParams::prompt` as context text.
    Prompting,
    Streaming,
    /// `RunParams::phrases` (custom vocabulary).
    Vocabulary,
    /// `Task::Instruct` with `RunParams::prompt` as the instruction.
    Instruct,
    /// `RunParams::prefix`.
    Prefix,
}

/// Streaming session trait (moonshine_streaming, voxtral_realtime,
/// parakeet chunked). Feed audio incrementally; get partial transcripts.
pub trait StreamSession: Send {
    /// Called before the first `feed` of a stream with the run's parameters
    /// (language, ...).
    fn begin(&mut self, _params: &RunParams) {}
    /// Feed a chunk of 16 kHz mono audio. Returns the hypothesis for the
    /// whole stream so far when it changed.
    fn feed(&mut self, audio: &[f32]) -> Result<Option<String>, SessionError>;
    /// Flush remaining state into the final transcript and reset the stream.
    fn flush(&mut self) -> Result<Transcript, SessionError>;
    /// True when hypotheses only ever grow (emitted text is never revised).
    fn append_only(&self) -> bool {
        false
    }
}

// ---- registry lives in transcribe-models (families depend on core) -----

/// Time a closure and stamp tokens_per_second / decode_secs onto a result.
pub fn stamp_result<F>(f: F, n_tokens: usize) -> Result<Transcript, SessionError>
where
    F: FnOnce() -> Result<Transcript, SessionError>,
{
    let t0 = Instant::now();
    let mut tr = f()?;
    tr.decode_secs = t0.elapsed().as_secs_f64();
    if tr.decode_secs > 0.0 {
        tr.tokens_per_second = n_tokens as f64 / tr.decode_secs;
    }
    Ok(tr)
}