//! transcribe-core: the runtime core of the pure-Rust transcribe port.
//!
//! Modules:
//! - [`gguf`]: pure-Rust GGUF reader + dequantization (f32/f16/bf16/Q*_0/
//!   Q8_*/Q*_K) mirroring ggml-quants.c.
//! - [`backend`]: CPU (ndarray) and GPU (wgpu → Vulkan/Metal/DX12) selection.
//! - [`audio`]: symphonia-based decoding to 16 kHz mono f32.
//! - [`fbank`]: log-mel frontends (NeMo/Whisper/Voxtral/SpeechBrain configs
//!   + Kaldi fbank with LFR/CMVN).
//! - [`tokenizer`]: GPT-2 byte-level BPE, SentencePiece BPE/unigram, charwise.
//! - [`lora`]: LoRA adapters (GGUF / PEFT safetensors), merge at load time.
//! - [`stream`]: incremental transcription with interim results.
//! - [`session`]: RunParams / Transcript / Session trait.
//!
//! Family implementations live in `transcribe-models`.

pub mod audio;
pub mod backend;
pub mod fbank;
pub mod gguf;
pub mod lora;
pub mod phrase_boost;
pub mod prompting;
pub mod session;
pub mod stream;
pub mod tensor;
pub mod timing;
pub mod tokenizer;

pub use session::{AbortHook, Feature, RunParams, Segment, Session, SessionError, StreamSession, Task, TimestampKind, Transcript, Word};
pub use tokenizer::{DecodeMode, Pretokenizer, Tokenizer};