//! transcribe-models: the 25 STT model families + the load registry.
//!
//! Each family module ports one `src/arch/<family>/` from transcribe.cpp.
//! `load_model` reads `general.architecture` from the GGUF and dispatches
//! to the family constructor for the chosen backend.

pub mod canary;
pub mod canary_qwen;
pub mod cohere;
pub mod cohere_v2;
pub mod ecapa_tdnn;
pub(crate) mod fast_linear;
pub(crate) mod fast_ops;
pub(crate) mod gpu;
pub(crate) mod npu;
pub(crate) mod quant_cpu;
pub mod funasr_nano;
pub mod gigaam;
pub mod granite;
pub mod granite5_ctc;
pub mod granite_nar;
pub mod import;
pub mod lora_train;
mod qlora;
pub mod medasr;
pub mod tinyasr;
pub mod moonshine;
pub mod moonshine_streaming;
pub mod limits;
pub mod moss;
pub mod nemotron3_diar;
pub mod omniasr;
pub mod parakeet;
pub mod qwen3_asr;
pub mod sava;
pub mod sensevoice;
pub mod silero_vad;
pub mod smart_turn;
pub mod sortformer;
pub mod voxtral;
pub mod voxtral_realtime;
pub mod wav2vec2;
pub mod whisper;

use std::path::{Path, PathBuf};

use transcribe_core::backend::Backend;
use transcribe_core::tensor::{ConvOptions, Tensor, TensorData};
use transcribe_core::backend::{BackendKind, Cpu, Gpu};
use transcribe_core::gguf::{GgufError, GgufFile};
use transcribe_core::session::{Session, SessionError};

/// 1-D convolution on the fastest path for its shape: host GEMM, matrix
/// product, or the direct loops of [`transcribe_core::tensor::module`].
#[inline]
pub(crate) fn conv1d<B: Backend>(
    x: Tensor<B, 3>,
    weight: Tensor<B, 3>,
    bias: Option<Tensor<B, 1>>,
    options: ConvOptions<1>,
) -> Tensor<B, 3> {
    let [_, _, t] = x.dims();
    let [o, c, k] = weight.dims();
    let t_out = (t + 2 * options.padding[0]).saturating_sub(options.dilation[0] * (k - 1) + 1)
        / options.stride[0]
        + 1;
    if fast_ops::conv_fast_path::<B>(
        x.dims()[0] * t_out,
        [o, c, 1, k],
        [1, options.dilation[0]],
        options.groups,
    ) {
        // Host path: a 1-D convolution is a 2-D one over a single row.
        let opt2 = ConvOptions::new([1, options.stride[0]], [0, options.padding[0]], [1, 1], 1);
        let y = fast_ops::conv2d_host(x.unsqueeze_dim::<4>(2), weight.unsqueeze_dim::<4>(2), bias, &opt2);
        let [n, o, _, t_out] = y.dims();
        return y.reshape([n, o, t_out]);
    }
    if fast_ops::pointwise_as_matmul::<B>([1, k], [1, options.stride[0]], [0, options.padding[0]], options.groups) {
        let y = fast_ops::pointwise_conv2d(x.unsqueeze_dim::<4>(2), weight.unsqueeze_dim::<4>(2), bias);
        let [n, o, _, t_out] = y.dims();
        return y.reshape([n, o, t_out]);
    }
    let y = transcribe_core::tensor::module::conv1d(x, weight, bias, options);
    let dims = y.dims();
    y.reshape(dims)
}

/// 2-D convolution, see [`conv1d`].
#[inline]
pub(crate) fn conv2d<B: Backend>(
    x: Tensor<B, 4>,
    weight: Tensor<B, 4>,
    bias: Option<Tensor<B, 1>>,
    options: ConvOptions<2>,
) -> Tensor<B, 4> {
    let [n, _, h, w] = x.dims();
    let wd = weight.dims();
    let oh = (h + 2 * options.padding[0]).saturating_sub(options.dilation[0] * (wd[2] - 1) + 1)
        / options.stride[0]
        + 1;
    let ow = (w + 2 * options.padding[1]).saturating_sub(options.dilation[1] * (wd[3] - 1) + 1)
        / options.stride[1]
        + 1;
    if fast_ops::conv_fast_path::<B>(n * oh * ow, wd, options.dilation, options.groups) {
        return fast_ops::conv2d_host(x, weight, bias, &options);
    }
    if fast_ops::pointwise_as_matmul::<B>([wd[2], wd[3]], options.stride, options.padding, options.groups) {
        return fast_ops::pointwise_conv2d(x, weight, bias);
    }
    let y = transcribe_core::tensor::module::conv2d(x, weight, bias, options);
    let dims = y.dims();
    y.reshape(dims)
}

/// Transpose a row-major `[out_dim, in_dim]` weight slice into a contiguous
/// `[in_dim, out_dim]` tensor on `device`, so that products do not have to
/// copy a lazy transpose every time.
pub(crate) fn tensor_from_row_major_t<B: Backend>(
    v: &[f32],
    out_dim: usize,
    in_dim: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let mut t = vec![0.0f32; out_dim * in_dim];
    const BLK: usize = 32;
    let mut r0 = 0;
    while r0 < out_dim {
        let r1 = (r0 + BLK).min(out_dim);
        let mut c0 = 0;
        while c0 < in_dim {
            let c1 = (c0 + BLK).min(in_dim);
            for r in r0..r1 {
                let src = r * in_dim;
                for c in c0..c1 {
                    t[c * out_dim + r] = v[src + c];
                }
            }
            c0 = c1;
        }
        r0 = r1;
    }
    Tensor::from_data(TensorData::new(t, [in_dim, out_dim]), device)
}

/// Materialize a (possibly lazily permuted) tensor in standard layout.
///
/// Weights left as lazy transposes get re-packed by every kernel that needs
/// them contiguous.
pub(crate) fn contiguous<const D: usize, B: Backend>(t: Tensor<B, D>) -> Tensor<B, D> {
    t.contiguous()
}

/// Copy a tensor's contents to a host `Vec`.
pub(crate) fn host_vec<const D: usize, B: Backend>(t: &Tensor<B, D>) -> Vec<f32> {
    t.to_data().into_vec().expect("host_vec: f32 tensor")
}

/// Move a tensor to another backend through host memory.
///
/// Used to hand encoder output to a host-side autoregressive decoder: a
/// decoder step is a few small GEMVs, which the CPU finishes faster than a
/// GPU backend can even dispatch the ~80 kernels it takes (measured 2.8 vs
/// ~6 ms per token for whisper-tiny).
pub(crate) fn to_backend<const D: usize, B1: Backend, B2: Backend>(
    t: Tensor<B1, D>,
    device: &B2::Device,
) -> Tensor<B2, D> {
    Tensor::from_data(t.into_data(), device)
}

/// `[cols, pad_l + rows + pad_r]`: the transpose of a `[rows, cols]` tensor
/// with zero columns on each side (the input of a padded depthwise conv1d
/// over time).
pub(crate) fn transpose_pad_cols<B: Backend>(t: Tensor<B, 2>, pad_l: usize, pad_r: usize) -> Tensor<B, 2> {
    let cols = t.dims()[1];
    let device = t.device();
    let mut parts = Vec::with_capacity(3);
    if pad_l > 0 {
        parts.push(Tensor::zeros([cols, pad_l], &device));
    }
    parts.push(t.transpose());
    if pad_r > 0 {
        parts.push(Tensor::zeros([cols, pad_r], &device));
    }
    Tensor::cat(parts, 1)
}

/// Materialize a contiguous `[cols, rows]` transpose from a `[rows, cols]` tensor.
#[inline]
pub(crate) fn transpose_contiguous<B: Backend>(t: Tensor<B, 2>) -> Tensor<B, 2> {
    contiguous(t.transpose())
}

pub use transcribe_core::{
    audio, backend, fbank, gguf, session, tokenizer, Feature, RunParams, Segment, Session as _,
    StreamSession, Task, TimestampKind, Transcript, Word,
};

/// Options for [`load_model_with`].
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// LoRA adapters (GGUF, or PEFT safetensors for architectures with
    /// built-in name rules) merged into the weights at load, each with a
    /// strength (1.0 = as trained). Applied in order.
    pub loras: Vec<(PathBuf, f32)>,
    /// Precision of the decoder KV caches (the host LLM decoders).
    pub kv_type: KvType,
    /// Which GPU a `BackendKind::Gpu` load runs on: a position in
    /// [`backend::list_devices`]. `None`: `TRANSCRIBE_GPU_DEVICE`, else the best one.
    pub gpu_device: Option<usize>,
}

/// KV cache precision (`transcribe_kv_type`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KvType {
    /// f16 when the model's weights are quantized, f32 otherwise (transcribe.cpp's rule).
    #[default]
    Auto,
    F32,
    F16,
}

impl KvType {
    /// Whether the cache is f16 for a model whose weights are (not) quantized.
    pub fn is_f16(self, quantized_weights: bool) -> bool {
        match self {
            KvType::Auto => quantized_weights,
            KvType::F32 => false,
            KvType::F16 => true,
        }
    }
}

thread_local! {
    /// The options of the load in progress on this thread, for components
    /// that read them while the family constructors run.
    static LOAD_KV_TYPE: std::cell::Cell<KvType> = const { std::cell::Cell::new(KvType::Auto) };
}

/// [`LoadOptions::kv_type`] of the load in progress (Auto outside a load).
pub(crate) fn load_kv_type() -> KvType {
    LOAD_KV_TYPE.with(|k| k.get())
}

/// Load a model from a GGUF file onto the given backend.
pub fn load_model(path: &Path, backend: BackendKind) -> Result<Box<dyn Session>, SessionError> {
    load_model_with(path, backend, &LoadOptions::default())
}

fn open_with_arch(path: &Path) -> Result<(GgufFile, String), SessionError> {
    let gguf = GgufFile::open(path)?;
    let arch = gguf
        .require_str("general.architecture")
        .map_err(|e| match e {
            GgufError::MissingKey(_) => SessionError::UnknownArch("<missing general.architecture>".into()),
            other => SessionError::Gguf(other),
        })?;
    // audio.cpp puts its own name there and the family in a key of its own.
    let arch = match arch {
        "audiocpp" => gguf.get_str("audiocpp.model_spec.family").unwrap_or(arch),
        arch => arch,
    }
    .to_string();
    Ok((gguf, arch))
}

fn apply_loras(gguf: &mut GgufFile, arch: &str, loras: &[(PathBuf, f32)]) -> Result<(), SessionError> {
    for (lora, strength) in loras {
        let adapter = transcribe_core::lora::LoraAdapter::load(lora, Some(arch))?;
        if let Some(base) = adapter.base_arch.as_deref().filter(|b| *b != arch) {
            return Err(SessionError::Other(format!("{}: adapter is for architecture {base}, the model is {arch}", lora.display())));
        }
        let report = gguf.apply_lora_unmerged(&adapter, *strength)?;
        if !report.missing.is_empty() {
            return Err(SessionError::Other(format!(
                "{}: {} adapter tensor(s) are not in the model, e.g. {}",
                lora.display(),
                report.missing.len(),
                report.missing[0]
            )));
        }
    }
    Ok(())
}

/// Whether the model at `path` takes the adapter `lora`: the checks (and the
/// errors) of [`load_model_with`], without building the model.
pub fn check_lora(path: &Path, lora: &Path) -> Result<(), SessionError> {
    let (mut gguf, arch) = open_with_arch(path)?;
    apply_loras(&mut gguf, &arch, &[(lora.to_path_buf(), 1.0)])
}

/// [`load_model`] with adapters.
pub fn load_model_with(path: &Path, kind: BackendKind, opts: &LoadOptions) -> Result<Box<dyn Session>, SessionError> {
    transcribe_core::backend::tune_allocator();
    let (mut gguf, arch) = open_with_arch(path)?;
    apply_loras(&mut gguf, &arch, &opts.loras)?;
    let mut gpu = Default::default();
    if kind == BackendKind::Gpu {
        let index = match opts.gpu_device {
            Some(i) => Some(i),
            None => backend::gpu_device_from_env().map_err(SessionError::InvalidArg)?,
        };
        let (device, memory) = backend::init_gpu(index).map_err(SessionError::InvalidArg)?;
        gpu = device;
        let size = std::fs::metadata(path).map_or(0, |m| m.len());
        if let Some(m) = memory.filter(|m| size > m.free) {
            eprintln!(
                "warning: the model is {} MiB and the GPU has {} of {} MiB free; it may spill to system memory and run many times slower",
                size >> 20,
                m.free >> 20,
                m.total >> 20
            );
        }
    }
    LOAD_KV_TYPE.with(|k| k.set(opts.kv_type));
    let session = match kind {
        BackendKind::Cpu => load_arch::<Cpu>(&gguf, &arch, Default::default()),
        BackendKind::Gpu => load_arch::<Gpu>(&gguf, &arch, gpu),
    };
    LOAD_KV_TYPE.with(|k| k.set(KvType::Auto));
    session
}

fn load_arch<B: Backend>(gguf: &GgufFile, arch: &str, device: B::Device) -> Result<Box<dyn Session>, SessionError> {
    match arch {
        "whisper" => Ok(Box::new(whisper::Whisper::<B>::load(gguf, &device)?)),
        "parakeet" => Ok(Box::new(parakeet::Parakeet::<B>::load(gguf, &device)?)),
        "moonshine" => Ok(Box::new(moonshine::Moonshine::<B>::load(gguf, &device)?)),
        "moonshine_streaming" => {
            Ok(Box::new(moonshine_streaming::MoonshineStreaming::<B>::load(gguf, &device)?))
        }
        "voxtral" => Ok(Box::new(voxtral::Voxtral::<B>::load(gguf, &device)?)),
        "voxtral_realtime" => {
            Ok(Box::new(voxtral_realtime::VoxtralRealtime::<B>::load(gguf, &device)?))
        }
        "canary" => Ok(Box::new(canary::Canary::<B>::load(gguf, &device)?)),
        "canary_qwen" => Ok(Box::new(canary_qwen::CanaryQwen::<B>::load(gguf, &device)?)),
        "qwen3_asr" => Ok(Box::new(qwen3_asr::Qwen3Asr::<B>::load(gguf, &device)?)),
        // transcribe.cpp publishes these families under their `*_asr` / `*_speech*`
        // names; tensors and `stt.<family>.*` keys are the same.
        "cohere" | "cohere_asr" => Ok(Box::new(cohere::Cohere::<B>::load(gguf, &device)?)),
        "cohere_v2" => Ok(Box::new(cohere_v2::CohereV2::<B>::load(gguf, &device)?)),
        "granite" | "granite_speech" => Ok(Box::new(granite::Granite::<B>::load(gguf, &device)?)),
        "granite_nar" | "granite_speech_nar" => Ok(Box::new(granite_nar::GraniteNar::<B>::load(gguf, &device)?)),
        "granite5_ctc" | "granite_speech5_ctc" => Ok(Box::new(granite5_ctc::Granite5Ctc::<B>::load(gguf, &device)?)),
        "sensevoice" => Ok(Box::new(sensevoice::SenseVoice::<B>::load(gguf, &device)?)),
        "funasr_nano" => Ok(Box::new(funasr_nano::FunasrNano::<B>::load(gguf, &device)?)),
        "gigaam" => Ok(Box::new(gigaam::Gigaam::<B>::load(gguf, &device)?)),
        "medasr" => Ok(Box::new(medasr::MedAsr::<B>::load(gguf, &device)?)),
        "tinyasr" => Ok(Box::new(tinyasr::TinyAsr::load(gguf)?)),
        "wav2vec2" => Ok(Box::new(wav2vec2::Wav2Vec2::<B>::load(gguf, &device)?)),
        "omniasr" => Ok(Box::new(omniasr::OmniAsr::<B>::load(gguf, &device)?)),
        "sava" => Ok(Box::new(sava::Sava::<B>::load(gguf, &device)?)),
        "sortformer" => Ok(Box::new(sortformer::Sortformer::<B>::load(gguf, &device)?)),
        "moss" => Ok(Box::new(moss::Moss::<B>::load(gguf, &device)?)),
        "nemotron3_diar" => Ok(Box::new(nemotron3_diar::Nemotron3Diar::<B>::load(gguf, &device)?)),
        "ecapa_tdnn" => Ok(Box::new(ecapa_tdnn::EcapaTdnn::<B>::load(gguf, &device)?)),
        "silero_vad" => Ok(Box::new(silero_vad::SileroVad::<B>::load(gguf, &device)?)),
        "smart_turn" => Ok(Box::new(smart_turn::SmartTurn::<B>::load(gguf, &device)?)),
        other => Err(SessionError::UnknownArch(other.to_string())),
    }
}

/// What a model file says of itself, see [`describe_model`].
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// `asr`, `diarize`, `langid`, `vad` or `turn`, as the subcommands of the CLI.
    pub tasks: Vec<&'static str>,
    /// Codes of the languages it knows; empty when the file does not say.
    pub languages: Vec<String>,
}

/// Reads the metadata of the model at `path`, without its weights.
pub fn describe_model(path: &Path) -> Result<ModelInfo, SessionError> {
    let (gguf, arch) = open_with_arch(path)?;
    let mut tasks = vec![match arch.as_str() {
        "silero_vad" => "vad",
        "ecapa_tdnn" => "langid",
        "smart_turn" => "turn",
        "sortformer" | "nemotron3_diar" => "diarize",
        "whisper" | "parakeet" | "moonshine" | "moonshine_streaming" | "voxtral" | "voxtral_realtime" | "canary"
        | "canary_qwen" | "qwen3_asr" | "cohere" | "cohere_asr" | "cohere_v2" | "granite" | "granite_speech"
        | "granite_nar" | "granite_speech_nar" | "granite5_ctc" | "granite_speech5_ctc" | "sensevoice"
        | "funasr_nano" | "gigaam" | "medasr" | "tinyasr" | "wav2vec2" | "omniasr" | "sava" | "moss" => "asr",
        _ => return Err(SessionError::UnknownArch(arch)),
    }];
    if tasks == ["asr"] && gguf.get_bool("stt.capability.speaker_diarization") == Some(true) {
        tasks.push("diarize");
    }
    let languages = gguf.get_string_array("general.languages").unwrap_or_default();
    Ok(ModelInfo { tasks, languages: languages.into_iter().map(String::from).collect() })
}

/// Deterministic xorshift64 PRNG for temperature sampling across AR decoders.
pub(crate) struct SampleRng(u64);

impl SampleRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Argmax when `temperature <= 0.0`, otherwise categorical sampling from
/// `softmax(logits / temperature)`.
pub(crate) fn sample_f32(logits: &[f32], temperature: f32, rng: &mut SampleRng) -> i32 {
    if temperature <= 0.0 {
        return qwen3_asr::argmax_f32(logits);
    }
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return 0;
    }
    let inv_t = 1.0 / (temperature as f64);
    let mut sum = 0.0f64;
    for &l in logits {
        if l.is_finite() {
            sum += ((l - max_l) as f64 * inv_t).exp();
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return qwen3_asr::argmax_f32(logits);
    }
    let r = rng.next_f64() * sum;
    let mut acc = 0.0f64;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() {
            acc += ((l - max_l) as f64 * inv_t).exp();
            if acc >= r {
                return i as i32;
            }
        }
    }
    logits.len().saturating_sub(1) as i32
}

/// Prompt-lookup / n-gram speculative drafter (greedy-equivalent).
/// Matches the longest suffix of `history` (3-, 2-, or 1-gram) against an
/// earlier occurrence in `history` and copies up to `max_drafts` following
/// tokens. Returns empty when no match exists so unmatched steps pay zero
/// verification overhead.
pub(crate) fn draft_ngram(history: &[i32], max_drafts: usize) -> Vec<i32> {
    if max_drafts == 0 || history.len() < 2 {
        return Vec::new();
    }
    let max_n = 3.min(history.len() - 1);
    for n in (1..=max_n).rev() {
        let needle = &history[history.len() - n..];
        let search_end = history.len() - n;
        for start in (0..search_end).rev() {
            if &history[start..start + n] == needle {
                let follow_start = start + n;
                let avail = (history.len() - follow_start).min(max_drafts);
                if avail > 0 {
                    return history[follow_start..follow_start + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn sample_f32_greedy_and_temperature() {
        let logits = [0.1f32, 2.0, 1.9, -3.0];
        let mut rng = SampleRng::new(42);
        assert_eq!(sample_f32(&logits, 0.0, &mut rng), 1);
        let mut counts = [0usize; 4];
        for _ in 0..400 {
            let id = sample_f32(&logits, 1.0, &mut rng) as usize;
            counts[id] += 1;
        }
        assert!(counts[1] > 50 && counts[2] > 50, "counts={counts:?}");
        assert!(counts[1] + counts[2] > counts[0] + counts[3]);
    }

    #[test]
    fn draft_ngram_matches_longest_recent_suffix() {
        assert!(draft_ngram(&[1], 4).is_empty());
        assert!(draft_ngram(&[1, 2, 3], 4).is_empty());
        assert_eq!(draft_ngram(&[1, 2, 3, 4, 5, 6, 2, 3], 3), vec![4, 5, 6]);
        assert_eq!(draft_ngram(&[1, 2, 3, 4, 5, 6, 2, 3], 2), vec![4, 5]);
        assert_eq!(draft_ngram(&[7, 8, 10, 7, 8, 20, 7, 8], 1), vec![20]);
    }
}