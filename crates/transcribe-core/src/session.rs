//! Public session API: run params, results, traits, and the model registry.
//!
//! Mirrors transcribe.cpp's public C API (`transcribe.h`): load a GGUF
//! model, run it over 16 kHz mono audio, get a transcript back. Rust
//! flavor: families are generic over the burn backend; `load_model`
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
    pub segments: Vec<Segment>,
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
            segments: Vec::new(),
            language: None,
            tokens_per_second: 0.0,
            decode_secs: 0.0,
        }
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