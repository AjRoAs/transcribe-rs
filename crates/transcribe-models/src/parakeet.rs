//! Parakeet family — pure-Rust port of `transcribe.cpp/src/arch/parakeet/`.
//!
//! Supports all Parakeet variants auto-detected from GGUF metadata:
//! - Decoder heads: TDT (`tdt`), RNN-T (`rnnt`), CTC (`ctc`)
//! - Attention styles: Regular (full / local window), ChunkedLimited (cache-aware
//!   streaming), ChunkedLimitedWithRc (buffered streaming / unified)
//! - Conv module norms: BatchNorm (fused at load) and LayerNorm (streaming)
//! - Optional modules: Prompt MLP (multilingual), Speaker-kernel FF (multitalker),
//!   VAD head + long-form pause segmenter (kestrel/ultra)
//! - Streaming via `StreamSession` (`feed` / `flush`)

use crate::fast_linear::FastLinear;
use crate::fast_ops::Mm;
use std::f32::consts::LN_10;

use transcribe_core::tensor::activation::relu;
use crate::fast_ops::{add_scaled, sigmoid};
use crate::fast_ops::{silu, softmax};
use transcribe_core::backend::Backend;
use crate::{conv1d, conv2d};
use transcribe_core::tensor::ConvOptions;
use transcribe_core::tensor::{Tensor, TensorData};

use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile, MetaValue};
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, StreamSession, TimestampKind, Toggle,
    Transcript, Word,
};
use transcribe_core::phrase_boost::{self, PhraseBoost};
use transcribe_core::tokenizer::Tokenizer;

const K_LONGFORM_ATT_CONTEXT: i32 = 256;
const K_OFFLINE_FULL_ATTENTION_MAX_SECONDS: f64 = 120.0;
const K_LN_EPS: f32 = 1e-5;
const K_BN_EPS: f32 = 1e-5;
const K_PAUSE_EPSILON: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadKind {
    Tdt,
    Rnnt,
    Ctc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttContextStyle {
    Regular,
    ChunkedLimited,
    ChunkedLimitedWithRc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvNormType {
    BatchNorm,
    LayerNorm,
}

#[derive(Debug, Clone)]
pub struct ParakeetHParams {
    pub head_kind: HeadKind,
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_d_ff: usize,
    pub enc_conv_kernel: usize,
    pub enc_subsampling_factor: usize,
    pub enc_subsampling_channels: usize,
    pub enc_pos_emb_max_len: usize,
    pub enc_use_bias: bool,
    pub enc_xscaling: bool,
    pub enc_att_context_left: i32,
    pub enc_att_context_right: i32,
    pub enc_att_context_size_choices: Vec<(i32, i32)>,
    pub enc_att_chunk_left_choices: Vec<i32>,
    pub enc_att_chunk_chunk_choices: Vec<i32>,
    pub enc_att_chunk_right_choices: Vec<i32>,
    pub enc_att_context_style: AttContextStyle,
    pub enc_conv_context_left: i32,
    pub enc_conv_context_right: i32,
    pub enc_conv_norm_type: ConvNormType,
    pub enc_stream_pre_encode_cache_size: usize,
    pub enc_stream_drop_extra_pre_encoded: usize,
    pub enc_stream_sampling_frames_first: usize,
    pub pred_hidden: usize,
    pub pred_n_layers: usize,
    pub pred_vocab: usize,
    pub joint_hidden: usize,
    pub joint_num_extra_outputs: usize,
    pub joint_activation: String,
    pub tdt_durations: Vec<i32>,
    pub tdt_max_symbols: usize,
    pub tdt_global_symbol_budget: bool,
    pub kestrel_length_masking: bool,
    pub mask_after_pointwise: bool,
    pub has_vad_head: bool,
    pub vad_hidden: usize,
    pub vad_context_kernel: usize,
    pub vad_speech_threshold: f32,
    pub vad_min_speech_seconds: f32,
    pub vad_min_gap_seconds: f32,
    pub seg_max_segment_seconds: f32,
    pub seg_min_segment_seconds: f32,
    pub seg_min_pause_seconds: f32,
    pub seg_scan_block_seconds: f32,
    pub fe_type: String,
    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_window: String,
    pub fe_normalize: String,
    pub fe_dither: f32,
    pub fe_pre_emphasis: f32,
    pub fe_f_min: f32,
    pub fe_f_max: f32,
    pub head_ctc_n_classes: usize,
    pub has_prompt: bool,
    pub prompt_num_prompts: usize,
    pub prompt_hidden: usize,
    pub prompt_field: String,
    pub prompt_activation: String,
    pub prompt_dictionary_locales: Vec<String>,
    pub prompt_dictionary_indices: Vec<i32>,
    pub prompt_auto_id: i32,
    pub has_spk_kernel: bool,
    pub spk_kernel_type: String,
    pub spk_kernel_layers: Vec<i32>,
    pub add_bg_spk_kernel: bool,
    pub cap_pnc: bool,
    pub cap_itn: bool,
    pub cap_streaming: bool,
    pub cap_diarizer_embedded: bool,
}

impl ParakeetHParams {
    pub fn enc_head_dim(&self) -> usize {
        if self.enc_n_heads > 0 {
            self.enc_d_model / self.enc_n_heads
        } else {
            0
        }
    }

    pub fn joint_n_classes(&self) -> usize {
        self.pred_vocab.saturating_sub(1) + self.joint_num_extra_outputs + 1
    }

    pub fn frame_seconds(&self) -> f64 {
        (self.enc_subsampling_factor * self.fe_hop_length) as f64 / self.fe_sample_rate as f64
    }

    pub fn is_causal_pre_encode(&self) -> bool {
        self.enc_att_context_style == AttContextStyle::ChunkedLimited
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let req_u32 = |k: &str| -> Result<usize, SessionError> {
            gguf.get_u32(k)
                .map(|v| v as usize)
                .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(k.to_string())))
        };
        let req_str = |k: &str| -> Result<String, SessionError> {
            gguf.require_str(k)
                .map(|s| s.to_string())
                .map_err(SessionError::Gguf)
        };
        let req_f32 = |k: &str| -> Result<f32, SessionError> {
            gguf.get_f32(k)
                .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(k.to_string())))
        };
        let opt_i32 = |k: &str, default: i32| -> i32 {
            match gguf.kv.get(k) {
                Some(MetaValue::I32(v)) => *v,
                Some(MetaValue::U32(v)) => *v as i32,
                _ => default,
            }
        };
        let read_i32_array = |k: &str| -> Option<Vec<i32>> {
            match gguf.kv.get(k) {
                Some(MetaValue::Array(items)) => {
                    let mut out = Vec::with_capacity(items.len());
                    for v in items {
                        match v {
                            MetaValue::I32(x) => out.push(*x),
                            MetaValue::U32(x) => out.push(*x as i32),
                            _ => return None,
                        }
                    }
                    Some(out)
                }
                _ => None,
            }
        };

        let enc_n_layers = req_u32("stt.parakeet.encoder.n_layers")?;
        let enc_d_model = req_u32("stt.parakeet.encoder.d_model")?;
        let enc_n_heads = req_u32("stt.parakeet.encoder.n_heads")?;
        let enc_d_ff = req_u32("stt.parakeet.encoder.d_ff")?;
        let enc_conv_kernel = req_u32("stt.parakeet.encoder.conv_kernel")?;
        let enc_subsampling_factor = req_u32("stt.parakeet.encoder.subsampling_factor")?;
        let enc_subsampling_channels = req_u32("stt.parakeet.encoder.subsampling_channels")?;
        let enc_pos_emb_max_len = req_u32("stt.parakeet.encoder.pos_emb_max_len")?;

        let enc_use_bias = gguf.get_bool("stt.parakeet.encoder.use_bias").unwrap_or(false);
        let enc_xscaling = gguf.get_bool("stt.parakeet.encoder.xscaling").unwrap_or(false);
        let mut enc_att_context_left = opt_i32("stt.parakeet.encoder.att_context_left", -1);
        let mut enc_att_context_right = opt_i32("stt.parakeet.encoder.att_context_right", -1);

        let mut enc_att_context_size_choices = Vec::new();
        if let Some(flat) = read_i32_array("stt.parakeet.encoder.att_context_size_choices") {
            if flat.is_empty() || flat.len() % 2 != 0 {
                return Err(SessionError::Other(
                    "parakeet: att_context_size_choices must be non-empty pairs".into(),
                ));
            }
            for pair in flat.chunks_exact(2) {
                enc_att_context_size_choices.push((pair[0], pair[1]));
            }
        } else {
            enc_att_context_size_choices.push((enc_att_context_left, enc_att_context_right));
        }

        let enc_att_chunk_left_choices =
            read_i32_array("stt.parakeet.encoder.att_chunk_left_choices").unwrap_or_default();
        let enc_att_chunk_chunk_choices =
            read_i32_array("stt.parakeet.encoder.att_chunk_chunk_choices").unwrap_or_default();
        let enc_att_chunk_right_choices =
            read_i32_array("stt.parakeet.encoder.att_chunk_right_choices").unwrap_or_default();

        let enc_att_context_style = match gguf
            .get_str("stt.parakeet.encoder.att_context_style")
            .unwrap_or("regular")
        {
            "regular" => AttContextStyle::Regular,
            "chunked_limited" => AttContextStyle::ChunkedLimited,
            "chunked_limited_with_rc" => AttContextStyle::ChunkedLimitedWithRc,
            other => {
                return Err(SessionError::Other(format!(
                    "parakeet: unsupported att_context_style {other:?}"
                )));
            }
        };

        let enc_conv_context_left = opt_i32("stt.parakeet.encoder.conv_context_left", -1);
        let enc_conv_context_right = opt_i32("stt.parakeet.encoder.conv_context_right", -1);

        let enc_conv_norm_type = match gguf
            .get_str("stt.parakeet.encoder.conv_norm_type")
            .unwrap_or("batch_norm")
        {
            "batch_norm" => ConvNormType::BatchNorm,
            "layer_norm" => ConvNormType::LayerNorm,
            other => {
                return Err(SessionError::Other(format!(
                    "parakeet: unsupported conv_norm_type {other:?}"
                )));
            }
        };

        let enc_stream_pre_encode_cache_size =
            opt_i32("stt.parakeet.encoder.streaming.pre_encode_cache_size", 0).max(0) as usize;
        let enc_stream_drop_extra_pre_encoded =
            opt_i32("stt.parakeet.encoder.streaming.drop_extra_pre_encoded", 0).max(0) as usize;
        let enc_stream_sampling_frames_first =
            opt_i32("stt.parakeet.encoder.streaming.sampling_frames_first", 0).max(0) as usize;

        let head_kind = match gguf.get_str("stt.parakeet.head_kind").unwrap_or("tdt") {
            "tdt" => HeadKind::Tdt,
            "rnnt" => HeadKind::Rnnt,
            "ctc" => HeadKind::Ctc,
            other => {
                return Err(SessionError::Other(format!(
                    "parakeet: unsupported head_kind {other:?}"
                )));
            }
        };

        let (pred_hidden, pred_n_layers, pred_vocab, joint_hidden, joint_num_extra_outputs, joint_activation) =
            if head_kind != HeadKind::Ctc {
                (
                    req_u32("stt.parakeet.predictor.hidden")?,
                    req_u32("stt.parakeet.predictor.n_layers")?,
                    req_u32("stt.parakeet.predictor.vocab")?,
                    req_u32("stt.parakeet.joint.hidden")?,
                    req_u32("stt.parakeet.joint.num_extra_outputs")?,
                    req_str("stt.parakeet.joint.activation")?,
                )
            } else {
                (0, 0, 0, 0, 0, String::new())
            };

        let (tdt_durations, tdt_max_symbols) = match head_kind {
            HeadKind::Tdt => {
                let durs = read_i32_array("stt.parakeet.tdt.durations").ok_or_else(|| {
                    SessionError::Gguf(GgufError::MissingKey("stt.parakeet.tdt.durations".into()))
                })?;
                let max_sym = gguf.get_u32("stt.parakeet.tdt.max_symbols").unwrap_or(10) as usize;
                (durs, max_sym)
            }
            HeadKind::Rnnt => (Vec::new(), 10),
            HeadKind::Ctc => (Vec::new(), 0),
        };

        let fe_type = req_str("stt.frontend.type")?;
        let fe_num_mels = req_u32("stt.frontend.num_mels")?;
        let fe_sample_rate = req_u32("stt.frontend.sample_rate")?;
        let fe_n_fft = req_u32("stt.frontend.n_fft")?;
        let fe_win_length = req_u32("stt.frontend.win_length")?;
        let fe_hop_length = req_u32("stt.frontend.hop_length")?;
        let fe_window = req_str("stt.frontend.window")?;
        let fe_normalize = req_str("stt.frontend.normalize")?;
        let fe_dither = req_f32("stt.frontend.dither")?;
        let fe_pre_emphasis = req_f32("stt.frontend.pre_emphasis")?;
        let fe_f_min = req_f32("stt.frontend.f_min")?;
        let fe_f_max = req_f32("stt.frontend.f_max")?;

        let masking = gguf
            .get_str("stt.parakeet.encoder.length_masking")
            .unwrap_or("none");
        let kestrel_length_masking = masking != "none";
        let mask_after_pointwise = masking == "transformers";

        let tdt_global_symbol_budget = gguf
            .get_str("stt.parakeet.tdt.symbol_budget")
            .unwrap_or("per_frame")
            == "global";

        if enc_att_context_style == AttContextStyle::Regular
            && enc_att_context_left < 0
            && enc_att_context_right < 0
            && !kestrel_length_masking
        {
            enc_att_context_left = K_LONGFORM_ATT_CONTEXT;
            enc_att_context_right = K_LONGFORM_ATT_CONTEXT;
            enc_att_context_size_choices = vec![(K_LONGFORM_ATT_CONTEXT, K_LONGFORM_ATT_CONTEXT)];
        }

        let mut has_prompt = false;
        let mut prompt_num_prompts = 0;
        let mut prompt_hidden = 0;
        let mut prompt_field = String::new();
        let mut prompt_activation = String::new();
        let mut prompt_dictionary_locales = Vec::new();
        let mut prompt_dictionary_indices = Vec::new();
        let mut prompt_auto_id = -1;
        if let Some(n) = gguf.get_u32("stt.parakeet.prompt.num_prompts") {
            if n > 0 {
                has_prompt = true;
                prompt_num_prompts = n as usize;
                prompt_hidden = req_u32("stt.parakeet.prompt.hidden")?;
                prompt_field = req_str("stt.parakeet.prompt.field")?;
                prompt_activation = req_str("stt.parakeet.prompt.activation")?;
                prompt_dictionary_locales = gguf
                    .get_string_array("stt.parakeet.prompt.dictionary.locales")
                    .unwrap_or_default()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect();
                prompt_dictionary_indices =
                    read_i32_array("stt.parakeet.prompt.dictionary.indices").unwrap_or_default();
                prompt_auto_id = opt_i32("stt.parakeet.prompt.auto_id", -1);
            }
        }

        let mut has_vad_head = false;
        let mut vad_hidden = 0;
        let mut vad_context_kernel = 0;
        let mut vad_speech_threshold = 0.5;
        let mut vad_min_speech_seconds = 0.1;
        let mut vad_min_gap_seconds = 0.1;
        let mut seg_max_segment_seconds = 30.0;
        let mut seg_min_segment_seconds = 1.0;
        let mut seg_min_pause_seconds = 0.2;
        let mut seg_scan_block_seconds = 120.0;
        if let Some(h) = gguf.get_u32("stt.parakeet.vad.hidden") {
            has_vad_head = true;
            vad_hidden = h as usize;
            vad_context_kernel = req_u32("stt.parakeet.vad.context_kernel")?;
            vad_speech_threshold = req_f32("stt.parakeet.vad.speech_threshold")?;
            vad_min_speech_seconds = req_f32("stt.parakeet.vad.min_speech_seconds")?;
            vad_min_gap_seconds = req_f32("stt.parakeet.vad.min_gap_seconds")?;
            seg_max_segment_seconds = req_f32("stt.parakeet.segmenter.max_segment_seconds")?;
            seg_min_segment_seconds = req_f32("stt.parakeet.segmenter.min_segment_seconds")?;
            seg_min_pause_seconds = req_f32("stt.parakeet.segmenter.min_pause_seconds")?;
            seg_scan_block_seconds = req_f32("stt.parakeet.segmenter.scan_block_seconds")?;
        }

        let mut has_spk_kernel = false;
        let mut spk_kernel_type = String::new();
        let mut spk_kernel_layers = Vec::new();
        let mut add_bg_spk_kernel = false;
        if let Some(layers) = read_i32_array("stt.parakeet.encoder.spk_kernel_layers") {
            if !layers.is_empty() {
                has_spk_kernel = true;
                spk_kernel_layers = layers;
                spk_kernel_type = req_str("stt.parakeet.encoder.spk_kernel_type")?;
                add_bg_spk_kernel = gguf
                    .get_bool("stt.parakeet.encoder.add_bg_spk_kernel")
                    .unwrap_or(false);
            }
        }

        if enc_n_layers == 0 || enc_d_model == 0 || enc_n_heads == 0 || enc_d_model % enc_n_heads != 0 {
            return Err(SessionError::Other(
                "parakeet: invalid encoder dimensions".into(),
            ));
        }
        if head_kind == HeadKind::Tdt && tdt_durations.len() != joint_num_extra_outputs {
            return Err(SessionError::Other(
                "parakeet: tdt.durations length != joint.num_extra_outputs".into(),
            ));
        }
        if fe_type != "mel" || fe_window != "hann" {
            return Err(SessionError::Other(format!(
                "parakeet: unsupported frontend {fe_type}/{fe_window}"
            )));
        }

        let cap_pnc = gguf.get_bool("stt.capability.pnc").unwrap_or(false);
        let cap_itn = gguf.get_bool("stt.capability.itn").unwrap_or(false);
        let cap_streaming = gguf.get_bool("stt.capability.streaming").unwrap_or(
            matches!(
                enc_att_context_style,
                AttContextStyle::ChunkedLimited | AttContextStyle::ChunkedLimitedWithRc
            ),
        );
        let cap_diarizer_embedded = gguf
            .get_bool("stt.parakeet.diarizer.embedded")
            .unwrap_or(false);

        Ok(ParakeetHParams {
            head_kind,
            enc_n_layers,
            enc_d_model,
            enc_n_heads,
            enc_d_ff,
            enc_conv_kernel,
            enc_subsampling_factor,
            enc_subsampling_channels,
            enc_pos_emb_max_len,
            enc_use_bias,
            enc_xscaling,
            enc_att_context_left,
            enc_att_context_right,
            enc_att_context_size_choices,
            enc_att_chunk_left_choices,
            enc_att_chunk_chunk_choices,
            enc_att_chunk_right_choices,
            enc_att_context_style,
            enc_conv_context_left,
            enc_conv_context_right,
            enc_conv_norm_type,
            enc_stream_pre_encode_cache_size,
            enc_stream_drop_extra_pre_encoded,
            enc_stream_sampling_frames_first,
            pred_hidden,
            pred_n_layers,
            pred_vocab,
            joint_hidden,
            joint_num_extra_outputs,
            joint_activation,
            tdt_durations,
            tdt_max_symbols,
            tdt_global_symbol_budget,
            kestrel_length_masking,
            mask_after_pointwise,
            has_vad_head,
            vad_hidden,
            vad_context_kernel,
            vad_speech_threshold,
            vad_min_speech_seconds,
            vad_min_gap_seconds,
            seg_max_segment_seconds,
            seg_min_segment_seconds,
            seg_min_pause_seconds,
            seg_scan_block_seconds,
            fe_type,
            fe_num_mels,
            fe_sample_rate,
            fe_n_fft,
            fe_win_length,
            fe_hop_length,
            fe_window,
            fe_normalize,
            fe_dither,
            fe_pre_emphasis,
            fe_f_min,
            fe_f_max,
            head_ctc_n_classes: 0,
            has_prompt,
            prompt_num_prompts,
            prompt_hidden,
            prompt_field,
            prompt_activation,
            prompt_dictionary_locales,
            prompt_dictionary_indices,
            prompt_auto_id,
            has_spk_kernel,
            spk_kernel_type,
            spk_kernel_layers,
            add_bg_spk_kernel,
            cap_pnc,
            cap_itn,
            cap_streaming,
            cap_diarizer_embedded,
        })
    }
}

fn load_1d<B: Backend>(gguf: &GgufFile, name: &str, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let data = gguf.load_f32(name)?;
    let n = data.len();
    Ok(Tensor::from_data(TensorData::new(data, [n]), device))
}

fn load_linear_t<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<FastLinear<B>, SessionError> {
    FastLinear::load(gguf, name, None, in_dim, out_dim, device)
}

fn load_conv2d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
    device: &B::Device,
) -> Result<Tensor<B, 4>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != out_c * in_c * kh * kw {
        return Err(SessionError::Other(format!(
            "parakeet: conv2d {name} size {} != {out_c}*{in_c}*{kh}*{kw}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [out_c, in_c, kh, kw]), device))
}

fn load_conv1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
    device: &B::Device,
) -> Result<Tensor<B, 3>, SessionError> {
    let data = gguf.load_f32(name)?;
    if data.len() != out_c * in_c * k {
        return Err(SessionError::Other(format!(
            "parakeet: conv1d {name} size {} != {out_c}*{in_c}*{k}",
            data.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(data, [out_c, in_c, k]), device))
}

fn load_opt_1d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    use_bias: bool,
    device: &B::Device,
) -> Result<Option<Tensor<B, 1>>, SessionError> {
    if use_bias {
        Ok(Some(load_1d(gguf, name, device)?))
    } else {
        Ok(None)
    }
}

struct PreEncodeWeights<B: Backend> {
    conv0_w: Tensor<B, 4>,
    conv0_b: Tensor<B, 1>,
    conv2_w: Tensor<B, 4>,
    conv2_b: Tensor<B, 1>,
    conv3_w: Tensor<B, 4>,
    conv3_b: Tensor<B, 1>,
    conv5_w: Tensor<B, 4>,
    conv5_b: Tensor<B, 1>,
    conv6_w: Tensor<B, 4>,
    conv6_b: Tensor<B, 1>,
    out_w_t: FastLinear<B>,
    out_b: Tensor<B, 1>,
}

/// Fluid Speech's residual block between the subsampling and the first
/// Conformer layer: LayerNorm, linear, depthwise conv over time, GELU, linear.
struct PreBlock<B: Backend> {
    norm_w: Tensor<B, 1>,
    norm_b: Tensor<B, 1>,
    down: FastLinear<B>,
    down_b: Tensor<B, 1>,
    mix_w: Tensor<B, 3>,
    mix_b: Tensor<B, 1>,
    up: FastLinear<B>,
    up_b: Tensor<B, 1>,
}

impl<B: Backend> PreBlock<B> {
    /// `None` for the models without the block, which don't write its keys.
    fn load(gguf: &GgufFile, d_model: usize, device: &B::Device) -> Result<Option<Self>, SessionError> {
        let Some(kernel) = gguf.get_u32("stt.parakeet.encoder.pre_block_kernel") else {
            return Ok(None);
        };
        if kernel % 2 == 0 {
            return Err(SessionError::Other(format!("parakeet: pre_block_kernel {kernel} is not odd")));
        }
        let dim = gguf.get_u32("stt.parakeet.encoder.pre_block_dim").map_or(d_model, |d| d as usize);
        Ok(Some(Self {
            norm_w: load_1d(gguf, "enc.pre_block.norm.weight", device)?,
            norm_b: load_1d(gguf, "enc.pre_block.norm.bias", device)?,
            down: load_linear_t(gguf, "enc.pre_block.down.weight", d_model, dim, device)?,
            down_b: load_1d(gguf, "enc.pre_block.down.bias", device)?,
            mix_w: load_conv1d(gguf, "enc.pre_block.mix.weight", dim, 1, kernel as usize, device)?,
            mix_b: load_1d(gguf, "enc.pre_block.mix.bias", device)?,
            up: load_linear_t(gguf, "enc.pre_block.up.weight", dim, d_model, device)?,
            up_b: load_1d(gguf, "enc.pre_block.up.bias", device)?,
        }))
    }

    /// `x`: `[T, d_model]`.
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let h = layer_norm_2d(x.clone(), &self.norm_w, &self.norm_b);
        let h = linear_2d(h, &self.down, Some(&self.down_b));
        let [dim, _, kernel] = self.mix_w.dims();
        let opt = ConvOptions::new([1], [kernel / 2], [1], dim);
        let h = conv1d(h.transpose().unsqueeze::<3>(), self.mix_w.clone(), Some(self.mix_b.clone()), opt)
            .squeeze::<2>(0)
            .transpose();
        x + linear_2d(crate::fast_ops::gelu(h), &self.up, Some(&self.up_b))
    }
}

struct ConformerBlockWeights<B: Backend> {
    norm_ff1_w: Tensor<B, 1>,
    norm_ff1_b: Tensor<B, 1>,
    ff1_lin1_w_t: FastLinear<B>,
    ff1_lin1_b: Option<Tensor<B, 1>>,
    ff1_lin2_w_t: FastLinear<B>,
    ff1_lin2_b: Option<Tensor<B, 1>>,
    norm_attn_w: Tensor<B, 1>,
    norm_attn_b: Tensor<B, 1>,
    attn_q_w_t: FastLinear<B>,
    attn_q_b: Option<Tensor<B, 1>>,
    attn_k_w_t: FastLinear<B>,
    attn_k_b: Option<Tensor<B, 1>>,
    attn_v_w_t: FastLinear<B>,
    attn_v_b: Option<Tensor<B, 1>>,
    attn_out_w_t: FastLinear<B>,
    attn_out_b: Option<Tensor<B, 1>>,
    attn_pos_w_t: FastLinear<B>,
    attn_pos_u: Tensor<B, 3>,
    attn_pos_v: Tensor<B, 3>,
    norm_conv_w: Tensor<B, 1>,
    norm_conv_b: Tensor<B, 1>,
    conv_pw1_w_t: FastLinear<B>,
    conv_pw1_b: Option<Tensor<B, 1>>,
    conv_dw_w: Tensor<B, 3>,
    conv_dw_b: Option<Tensor<B, 1>>,
    conv_pw2_w_t: FastLinear<B>,
    conv_pw2_b: Option<Tensor<B, 1>>,
    conv_norm_w: Tensor<B, 1>,
    conv_norm_b: Tensor<B, 1>,
    norm_ff2_w: Tensor<B, 1>,
    norm_ff2_b: Tensor<B, 1>,
    ff2_lin1_w_t: FastLinear<B>,
    ff2_lin1_b: Option<Tensor<B, 1>>,
    ff2_lin2_w_t: FastLinear<B>,
    ff2_lin2_b: Option<Tensor<B, 1>>,
    norm_out_w: Tensor<B, 1>,
    norm_out_b: Tensor<B, 1>,
}

struct PromptMlpWeights<B: Backend> {
    mlp0_w_t: FastLinear<B>,
    mlp0_b: Tensor<B, 1>,
    mlp2_w_t: FastLinear<B>,
    mlp2_b: Tensor<B, 1>,
}

struct SpkKernelFfWeights<B: Backend> {
    lin0_w_t: FastLinear<B>,
    lin0_b: Tensor<B, 1>,
    lin3_w_t: FastLinear<B>,
    lin3_b: Tensor<B, 1>,
}

struct SpkKernelWeights<B: Backend> {
    layer: i32,
    spk: SpkKernelFfWeights<B>,
    bg: Option<SpkKernelFfWeights<B>>,
}

struct VadHeadWeights<B: Backend> {
    proj_w: Tensor<B, 3>,
    proj_b: Tensor<B, 1>,
    ctx_w: Tensor<B, 3>,
    ctx_b: Tensor<B, 1>,
    out_w: Tensor<B, 3>,
    out_b: Tensor<B, 1>,
}

struct HostLstmLayer {
    wx: Vec<f32>,
    wh: Vec<f32>,
    b: Vec<f32>,
}

struct HostPredictor {
    pred_hidden: usize,
    pred_vocab: usize,
    embed_w: Vec<f32>,
    lstm: Vec<HostLstmLayer>,
}

struct HostJoint {
    d_enc: usize,
    pred_hidden: usize,
    joint_h: usize,
    joint_n: usize,
    activation: String,
    enc_w: Vec<f32>,
    enc_b: Vec<f32>,
    pred_w: Vec<f32>,
    pred_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

struct HostCtcHead {
    n_classes: usize,
    blank_id: usize,
    d_enc: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct HostDecoderWeights {
    head_kind: HeadKind,
    predictor: Option<HostPredictor>,
    joint: Option<HostJoint>,
    ctc_head: Option<HostCtcHead>,
    tdt_durations: Vec<i32>,
    tdt_max_symbols: usize,
    tdt_global_symbol_budget: bool,
    blank_id: usize,
}

#[derive(Debug, Clone)]
pub struct LstmState {
    pub h: Vec<Vec<f32>>,
    pub c: Vec<Vec<f32>>,
}

impl LstmState {
    pub fn new(n_layers: usize, hidden: usize) -> Self {
        LstmState {
            h: vec![vec![0.0; hidden]; n_layers],
            c: vec![vec![0.0; hidden]; n_layers],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TdtToken {
    pub id: i32,
    pub step_at_emit: usize,
    pub duration_frames: usize,
}

#[inline]
pub fn pre_encode_time_out(input_frames: usize, causal: bool) -> usize {
    if causal {
        input_frames / 2 + 1
    } else {
        (input_frames.saturating_sub(1)) / 2 + 1
    }
}

fn pre_encode_freq_out(n_mels: usize, causal: bool) -> usize {
    let mut f = n_mels;
    for _ in 0..3 {
        f = pre_encode_time_out(f, causal);
    }
    f
}

fn layer_norm_2d<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>) -> Tensor<B, 2> {
    if let Some(y) = crate::fast_ops::layer_norm_rows(&x, Some(w), Some(b), K_LN_EPS, crate::fast_ops::LnScale::Div) {
        return y;
    }
    let mean = x.clone().mean_dim(1);
    let diff = x - mean;
    let var = diff.clone().powf_scalar(2.0).mean_dim(1);
    let norm = diff / (var + K_LN_EPS).sqrt();
    norm * w.clone().unsqueeze::<2>() + b.clone().unsqueeze::<2>()
}

fn linear_2d<B: Backend>(
    x: Tensor<B, 2>,
    w: &FastLinear<B>,
    b: Option<&Tensor<B, 1>>,
) -> Tensor<B, 2> {
    w.forward_bias(x, b)
}

pub fn compute_sinusoidal_pos_emb(pos_len: usize, d_model: usize, zero_index: i32) -> Vec<f32> {
    let mut out = vec![0.0f32; pos_len * d_model];
    let half = d_model / 2;
    let ln_10000 = 4.0 * LN_10;
    let mut div_term = vec![0.0f32; half];
    for k in 0..half {
        div_term[k] = ((2 * k) as f32 * (-ln_10000 / d_model as f32)).exp();
    }
    for i in 0..pos_len {
        let pos = (zero_index - i as i32) as f32;
        let row = &mut out[i * d_model..(i + 1) * d_model];
        for k in 0..half {
            let ang = pos * div_term[k];
            row[2 * k] = ang.sin();
            row[2 * k + 1] = ang.cos();
        }
    }
    out
}

pub fn compute_chunked_limited_with_rc_mask(
    t: usize,
    left_context_frames: usize,
    chunk_size_frames: usize,
    right_context_frames: usize,
    pad_length: usize,
) -> Vec<f32> {
    let mut out = vec![f32::NEG_INFINITY; t * t];
    let p = pad_length.min(t);
    for q in 0..t {
        let c_q = q / chunk_size_frames;
        let w_start = (c_q * chunk_size_frames).saturating_sub(left_context_frames);
        let w_end = (c_q * chunk_size_frames + chunk_size_frames - 1 + right_context_frames).min(t - 1);
        let q_padded = q >= p;
        for k in 0..t {
            let k_padded = k >= p;
            if k >= w_start && k <= w_end && !q_padded && !k_padded {
                out[q * t + k] = 0.0;
            }
        }
    }
    out
}

fn compute_dense_attn_mask(
    t_q: usize,
    t_kv: usize,
    hp: &ParakeetHParams,
    streaming_valid_cache: Option<usize>,
) -> Option<Vec<f32>> {
    if let Some(valid_cache) = streaming_valid_cache {
        let t_cache = t_kv.saturating_sub(t_q);
        let invalid_prefix = t_cache.saturating_sub(valid_cache);
        if invalid_prefix == 0 {
            return None;
        }
        let mut mask = vec![0.0f32; t_q * t_kv];
        for q in 0..t_q {
            for k in 0..invalid_prefix {
                mask[q * t_kv + k] = f32::NEG_INFINITY;
            }
        }
        return Some(mask);
    }

    match hp.enc_att_context_style {
        AttContextStyle::ChunkedLimited => {
            let chunk_size = (hp.enc_att_context_right + 1).max(1) as usize;
            let left_chunks = (hp.enc_att_context_left.max(0) as usize) / chunk_size;
            let mut mask = vec![f32::NEG_INFINITY; t_q * t_kv];
            for q in 0..t_q {
                let q_chunk = q / chunk_size;
                let k_min = q_chunk.saturating_sub(left_chunks) * chunk_size;
                let k_max = ((q_chunk + 1) * chunk_size).min(t_kv);
                for k in k_min..k_max {
                    mask[q * t_kv + k] = 0.0;
                }
            }
            Some(mask)
        }
        AttContextStyle::Regular => {
            if hp.enc_att_context_left >= 0 && hp.enc_att_context_right >= 0 {
                let left = hp.enc_att_context_left as usize;
                let right = hp.enc_att_context_right as usize;
                if t_q.saturating_sub(1) <= left.min(right) {
                    return None;
                }
                let mut mask = vec![f32::NEG_INFINITY; t_q * t_kv];
                for q in 0..t_q {
                    let k_lo = q.saturating_sub(left);
                    let k_hi = (q + right + 1).min(t_kv);
                    for k in k_lo..k_hi {
                        mask[q * t_kv + k] = 0.0;
                    }
                }
                Some(mask)
            } else {
                None
            }
        }
        AttContextStyle::ChunkedLimitedWithRc => None,
    }
}

fn rel_shift<B: Backend>(
    bd_raw: Tensor<B, 3>,
    t_q: usize,
    t_kv: usize,
    pos_len: usize,
    zero_index: i32,
    q_offset: i32,
    device: &B::Device,
) -> Tensor<B, 3> {
    let [n_heads, _, _] = bd_raw.dims();
    let cpu = crate::fast_linear::is_cpu_backend::<B>();
    // Fast device-side path for full-context self-attention (avoids GPU<->CPU
    // sync per layer). On the CPU the gather below is cheaper.
    if !cpu && q_offset == 0 && t_q == t_kv && pos_len == 2 * t_kv - 1 && zero_index == (t_kv - 1) as i32 {
        let zeros = Tensor::<B, 3>::zeros([n_heads, t_q, 1], device);
        let y = Tensor::cat(vec![zeros, bd_raw], 2)
            .reshape([n_heads, pos_len + 1, t_q])
            .slice([0..n_heads, 1..(pos_len + 1), 0..t_q])
            .reshape([n_heads, t_q, pos_len])
            .slice([0..n_heads, 0..t_q, 0..t_kv]);
        return y;
    }
    // out[h, q, k] = raw[h, q, zero_index - (q_offset + q - k)], zero outside.
    let gather = |raw: &[f32]| {
        use rayon::prelude::*;
        let mut out = vec![0.0f32; n_heads * t_q * t_kv];
        out.par_chunks_mut(t_kv).enumerate().for_each(|(row, o)| {
            let row_in = row * pos_len; // row = h * t_q + q
            let q_abs = q_offset + (row % t_q) as i32;
            for (k, o) in o.iter_mut().enumerate() {
                let idx = zero_index - (q_abs - k as i32);
                if idx >= 0 && (idx as usize) < pos_len {
                    *o = raw[row_in + idx as usize];
                }
            }
        });
        out
    };
    let out = if cpu { crate::fast_linear::with_host_slice(&bd_raw, gather) } else { gather(&crate::host_vec(&bd_raw)) };
    Tensor::from_data(TensorData::new(out, [n_heads, t_q, t_kv]), device)
}

pub mod longform {
    use super::K_PAUSE_EPSILON;

    #[derive(Debug, Clone)]
    pub struct Params {
        pub sample_rate: usize,
        pub frame_seconds: f64,
        pub speech_threshold: f32,
        pub min_speech_seconds: f64,
        pub min_gap_seconds: f64,
        pub max_segment_seconds: f64,
        pub min_segment_seconds: f64,
        pub min_pause_seconds: f64,
        pub scan_block_seconds: f64,
        pub boundary_window_secs: f64,
        pub min_tail_seconds: f64,
        pub min_feature_samples: usize,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct AudioSegment {
        pub start: usize,
        pub n_samples: usize,
    }

    pub fn round_half_even(x: f64) -> i64 {
        x.round_ties_even() as i64
    }

    fn samples_for(seconds: f64, rate: usize) -> usize {
        round_half_even(seconds * rate as f64).max(0) as usize
    }

    fn has_speech(regions: &[(f64, f64)], seconds: f64) -> bool {
        regions.iter().any(|&(s, e)| e > 0.0 && s < seconds)
    }

    pub fn speech_regions(probs: &[f32], p: &Params) -> Vec<(f64, f64)> {
        let n_frames = probs.len();
        let mut regions: Vec<(f64, f64)> = Vec::new();
        let mut run_start: Option<usize> = None;
        for i in 0..=n_frames {
            let speaking = i < n_frames && probs[i] >= p.speech_threshold;
            if speaking && run_start.is_none() {
                run_start = Some(i);
            } else if !speaking {
                if let Some(rs) = run_start.take() {
                    let start = rs as f64 * p.frame_seconds;
                    let end = i as f64 * p.frame_seconds;
                    if let Some(last) = regions.last_mut() {
                        if start - last.1 < p.min_gap_seconds {
                            last.1 = end;
                            continue;
                        }
                    }
                    regions.push((start, end));
                }
            }
        }
        regions
            .into_iter()
            .filter(|&(s, e)| e - s >= p.min_speech_seconds)
            .collect()
    }

    pub fn pauses_from_speech(mut speech: Vec<(f64, f64)>, duration: f64, p: &Params) -> Vec<(f64, f64)> {
        let least = p.min_pause_seconds - K_PAUSE_EPSILON;
        speech.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut pauses = Vec::new();
        let mut previous = 0.0f64;
        for (s, e) in speech {
            if s - previous >= least {
                pauses.push((previous, s));
            }
            previous = previous.max(e);
        }
        if duration - previous >= least {
            pauses.push((previous, duration));
        }
        pauses
    }

    pub fn next_cut(pauses: &[(f64, f64)], p: &Params) -> f64 {
        let mut last: Option<(f64, f64)> = None;
        for &r in pauses {
            if r.0 >= p.min_segment_seconds && r.1 <= p.max_segment_seconds {
                last = Some(r);
            }
        }
        if last.is_none() {
            for &r in pauses {
                let mid = (r.0 + r.1) / 2.0;
                if p.min_segment_seconds <= mid && mid <= p.max_segment_seconds {
                    last = Some(r);
                }
            }
        }
        match last {
            Some((a, b)) => (a + b) / 2.0,
            None => p.max_segment_seconds,
        }
    }

    pub fn fits_one_segment(n_samples: usize, p: &Params) -> bool {
        n_samples <= samples_for(p.max_segment_seconds, p.sample_rate)
    }

    pub fn scan_block_sizes(n_samples: usize, p: &Params) -> Vec<usize> {
        let max_frames = samples_for(p.scan_block_seconds, p.sample_rate);
        let window_frames = 4usize.max(samples_for(p.boundary_window_secs, p.sample_rate));
        let min_tail_frames = window_frames.max(samples_for(p.min_tail_seconds, p.sample_rate));
        let mut sizes = Vec::new();
        let mut emitted = 0usize;
        while emitted < n_samples {
            let remaining = n_samples - emitted;
            let boundary = if remaining <= max_frames {
                remaining
            } else {
                max_frames.min(remaining.saturating_sub(min_tail_frames))
            };
            sizes.push(boundary);
            emitted += boundary;
        }
        sizes
    }

    pub fn pause_segments<F>(
        n_samples: usize,
        p: &Params,
        mut speech_fn: F,
    ) -> Vec<AudioSegment>
    where
        F: FnMut(usize, usize) -> Vec<(f64, f64)>,
    {
        if n_samples == 0 {
            return Vec::new();
        }
        if fits_one_segment(n_samples, p) {
            return vec![AudioSegment { start: 0, n_samples }];
        }
        let rate = p.sample_rate as f64;
        let cap_samples = samples_for(p.max_segment_seconds, p.sample_rate);
        let mut out = Vec::new();
        let mut regions: Vec<(f64, f64)> = Vec::new();
        let mut consumed = 0usize;
        let mut carry_len = 0usize;
        let mut block_start = 0usize;
        let mut cuts = 0usize;

        for block_len in scan_block_sizes(n_samples, p) {
            let offset = carry_len as f64 / rate;
            let block_regions = speech_fn(block_start, block_len);
            for (s, e) in block_regions {
                regions.push((s + offset, e + offset));
            }
            carry_len += block_len;
            block_start += block_len;
            while carry_len > cap_samples {
                let cut = next_cut(&pauses_from_speech(regions.clone(), carry_len as f64 / rate, p), p);
                let index = (round_half_even(cut * rate).max(1) as usize).min(carry_len);
                let seconds = index as f64 / rate;
                if has_speech(&regions, seconds) {
                    out.push(AudioSegment { start: consumed, n_samples: index });
                }
                consumed += index;
                carry_len -= index;
                cuts += 1;
                regions = regions
                    .into_iter()
                    .filter_map(|(s, e)| {
                        if e > seconds {
                            Some(((s - seconds).max(0.0), e - seconds))
                        } else {
                            None
                        }
                    })
                    .collect();
            }
        }
        if cuts > 0 && (carry_len < p.min_feature_samples || !has_speech(&regions, carry_len as f64 / rate)) {
            return out;
        }
        out.push(AudioSegment { start: consumed, n_samples: carry_len });
        out
    }
}

#[inline]
fn matvec_add(w: &[f32], x: &[f32], b: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    crate::fast_linear::matvec_add(w, Some(b), x, rows, cols, out);
}

fn predictor_step(
    pred: &HostPredictor,
    last_token: i32,
    prev: &LstmState,
    next: &mut LstmState,
) -> Vec<f32> {
    let h_dim = pred.pred_hidden;
    let mut x = vec![0.0f32; h_dim];
    if last_token >= 0 && (last_token as usize) < pred.pred_vocab {
        let off = last_token as usize * h_dim;
        x.copy_from_slice(&pred.embed_w[off..off + h_dim]);
    }

    let mut gates = vec![0.0f32; 4 * h_dim];
    for (l, layer) in pred.lstm.iter().enumerate() {
        let ph = &prev.h[l];
        let pc = &prev.c[l];
        let gate = |r: usize| {
            let wx_r = &layer.wx[r * h_dim..(r + 1) * h_dim];
            let wh_r = &layer.wh[r * h_dim..(r + 1) * h_dim];
            layer.b[r] + crate::fast_linear::dot(wx_r, &x) + crate::fast_linear::dot(wh_r, ph)
        };
        // Rows in parallel once the layer is big enough (each row is the
        // same two dots either way): a 640-wide layer is 3.3 M multiply-adds
        // per emitted token.
        if 8 * h_dim * h_dim >= 1 << 19 {
            use rayon::prelude::*;
            gates.par_chunks_mut(64).enumerate().for_each(|(ci, g)| {
                for (j, o) in g.iter_mut().enumerate() {
                    *o = gate(ci * 64 + j);
                }
            });
        } else {
            for (r, o) in gates.iter_mut().enumerate() {
                *o = gate(r);
            }
        }
        for j in 0..h_dim {
            let i_g = 1.0 / (1.0 + (-gates[j]).exp());
            let f_g = 1.0 / (1.0 + (-gates[h_dim + j]).exp());
            let g_g = gates[2 * h_dim + j].tanh();
            let o_g = 1.0 / (1.0 + (-gates[3 * h_dim + j]).exp());
            let nc = f_g * pc[j] + i_g * g_g;
            let nh = o_g * nc.tanh();
            next.c[l][j] = nc;
            next.h[l][j] = nh;
        }
        x.copy_from_slice(&next.h[l]);
    }
    x
}

fn precompute_enc_proj(joint: &HostJoint, enc_out: &[f32], t_enc: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out = vec![0.0f32; t_enc * joint.joint_h];
    out.par_chunks_mut(joint.joint_h).enumerate().for_each(|(t, dst)| {
        let frame = &enc_out[t * joint.d_enc..(t + 1) * joint.d_enc];
        matvec_add(&joint.enc_w, frame, &joint.enc_b, joint.joint_h, joint.d_enc, dst);
    });
    out
}

/// The predictor half of the joint, `pred_w @ pred_out + pred_b`: it only
/// changes when a token is emitted, so the decoders compute it then, not
/// per frame.
fn joint_pred_proj(joint: &HostJoint, pred_out: &[f32], pred_proj: &mut [f32]) {
    matvec_add(&joint.pred_w, pred_out, &joint.pred_b, joint.joint_h, joint.pred_hidden, pred_proj);
}

fn joint_step(joint: &HostJoint, enc_proj: &[f32], pred_proj: &[f32], hidden: &mut [f32], logits: &mut [f32]) {
    let act: fn(f32) -> f32 = match joint.activation.as_str() {
        "sigmoid" => |s| 1.0 / (1.0 + (-s).exp()),
        "tanh" => |s| s.tanh(),
        _ => |s| s.max(0.0),
    };
    for ((h, &e), &p) in hidden.iter_mut().zip(enc_proj).zip(pred_proj) {
        *h = act(e + p);
    }
    matvec_add(&joint.out_w, hidden, &joint.out_b, joint.joint_n, joint.joint_h, logits);
}

#[inline]
fn argmax(slice: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn decode_tdt_greedy(w: &HostDecoderWeights, enc_out: &[f32], t_enc: usize, boost: Option<&PhraseBoost>) -> Result<Vec<TdtToken>, SessionError> {
    let mut boost_state = phrase_boost::ROOT;
    let mut boosted = Vec::new();
    let pred = w.predictor.as_ref().ok_or_else(|| SessionError::Other("missing predictor".into()))?;
    let joint = w.joint.as_ref().ok_or_else(|| SessionError::Other("missing joint".into()))?;
    let n_token_cls = pred.pred_vocab;
    let n_dur = w.tdt_durations.len();
    let blank_id = w.blank_id;

    let enc_proj_all = precompute_enc_proj(joint, enc_out, t_enc);
    let mut state = LstmState::new(pred.lstm.len(), pred.pred_hidden);
    let mut next_state = LstmState::new(pred.lstm.len(), pred.pred_hidden);
    let mut pred_proj = vec![0.0f32; joint.joint_h];
    let mut hidden = vec![0.0f32; joint.joint_h];
    let mut logits = vec![0.0f32; joint.joint_n];

    let mut out_tokens = Vec::new();
    let mut last_token: i32 = -1;
    let mut step: usize = 0;
    let mut new_symbols: usize = 0;
    let max_iters = 16 * t_enc + 1024;
    let mut iter = 0usize;
    let mut predictor_dirty = true;

    let global_budget = w.tdt_global_symbol_budget;
    let mut steps_remaining = w.tdt_max_symbols * t_enc;

    while step < t_enc && iter < max_iters && (!global_budget || steps_remaining > 0) {
        iter += 1;
        if predictor_dirty {
            let decoder_out = predictor_step(pred, last_token, &state, &mut next_state);
            joint_pred_proj(joint, &decoder_out, &mut pred_proj);
            predictor_dirty = false;
        }
        let enc_proj = &enc_proj_all[step * joint.joint_h..(step + 1) * joint.joint_h];
        joint_step(joint, enc_proj, &pred_proj, &mut hidden, &mut logits);

        let pred_token = match boost {
            Some(b) => b.biased_argmax(boost_state, &logits[..n_token_cls], blank_id, &mut boosted),
            None => argmax(&logits[..n_token_cls]),
        };
        let decision = argmax(&logits[n_token_cls..n_token_cls + n_dur]);
        let duration = w.tdt_durations[decision].max(0) as usize;
        let is_blank = pred_token == blank_id;

        if !is_blank {
            out_tokens.push(TdtToken {
                id: pred_token as i32,
                step_at_emit: step,
                duration_frames: duration,
            });
            last_token = pred_token as i32;
            std::mem::swap(&mut state, &mut next_state);
            predictor_dirty = true;
            if let Some(b) = boost {
                boost_state = b.next(boost_state, pred_token as i32);
            }
        }

        if global_budget {
            step += if is_blank && duration == 0 { 1 } else { duration };
            steps_remaining = steps_remaining.saturating_sub(1);
            continue;
        }

        step += duration;
        new_symbols += 1;
        if duration != 0 {
            new_symbols = 0;
        } else if w.tdt_max_symbols > 0 && new_symbols >= w.tdt_max_symbols {
            step += 1;
            new_symbols = 0;
        } else if is_blank && w.tdt_max_symbols > 0 {
            let skip = w.tdt_max_symbols.saturating_sub(new_symbols);
            if skip > 0 && iter + skip < max_iters {
                iter += skip;
                step += 1;
                new_symbols = 0;
            }
        }
    }
    Ok(out_tokens)
}

fn decode_rnnt_greedy_impl(
    w: &HostDecoderWeights,
    enc_out: &[f32],
    t_enc: usize,
    state_io: &mut LstmState,
    last_token_io: &mut i32,
    frame_offset: usize,
    out_tokens: &mut Vec<TdtToken>,
    boost: Option<&PhraseBoost>,
) -> Result<(), SessionError> {
    let mut boost_state = phrase_boost::ROOT;
    let mut boosted = Vec::new();
    let pred = w.predictor.as_ref().ok_or_else(|| SessionError::Other("missing predictor".into()))?;
    let joint = w.joint.as_ref().ok_or_else(|| SessionError::Other("missing joint".into()))?;
    let n_token_cls = pred.pred_vocab;
    let blank_id = w.blank_id;

    let enc_proj_all = precompute_enc_proj(joint, enc_out, t_enc);
    let mut next_state = LstmState::new(pred.lstm.len(), pred.pred_hidden);
    let mut pred_proj = vec![0.0f32; joint.joint_h];
    let mut hidden = vec![0.0f32; joint.joint_h];
    let mut logits = vec![0.0f32; joint.joint_n];

    let mut step = 0usize;
    let mut new_symbols = 0usize;
    let max_iters = 16 * t_enc + 1024;
    let mut iter = 0usize;
    let mut predictor_dirty = true;

    while step < t_enc && iter < max_iters {
        iter += 1;
        if predictor_dirty {
            let decoder_out = predictor_step(pred, *last_token_io, state_io, &mut next_state);
            joint_pred_proj(joint, &decoder_out, &mut pred_proj);
            predictor_dirty = false;
        }
        let enc_proj = &enc_proj_all[step * joint.joint_h..(step + 1) * joint.joint_h];
        joint_step(joint, enc_proj, &pred_proj, &mut hidden, &mut logits);

        let pred_token = match boost {
            Some(b) => b.biased_argmax(boost_state, &logits[..n_token_cls], blank_id, &mut boosted),
            None => argmax(&logits[..n_token_cls]),
        };
        if pred_token == blank_id {
            step += 1;
            new_symbols = 0;
        } else {
            out_tokens.push(TdtToken {
                id: pred_token as i32,
                step_at_emit: frame_offset + step,
                duration_frames: 1,
            });
            *last_token_io = pred_token as i32;
            std::mem::swap(state_io, &mut next_state);
            predictor_dirty = true;
            if let Some(b) = boost {
                boost_state = b.next(boost_state, pred_token as i32);
            }
            new_symbols += 1;
            if w.tdt_max_symbols > 0 && new_symbols >= w.tdt_max_symbols {
                step += 1;
                new_symbols = 0;
            }
        }
    }
    Ok(())
}

fn decode_ctc_greedy(w: &HostDecoderWeights, enc_out: &[f32], t_enc: usize) -> Result<Vec<TdtToken>, SessionError> {
    let ctc = w.ctc_head.as_ref().ok_or_else(|| SessionError::Other("missing ctc_head".into()))?;
    let mut logits = vec![0.0f32; ctc.n_classes];
    let mut out_tokens = Vec::new();
    let mut prev_id: Option<usize> = None;
    for t in 0..t_enc {
        let frame = &enc_out[t * ctc.d_enc..(t + 1) * ctc.d_enc];
        matvec_add(&ctc.weight, frame, &ctc.bias, ctc.n_classes, ctc.d_enc, &mut logits);
        let id = argmax(&logits);
        if prev_id != Some(id) {
            if id != ctc.blank_id {
                out_tokens.push(TdtToken {
                    id: id as i32,
                    step_at_emit: t,
                    duration_frames: 1,
                });
            }
            prev_id = Some(id);
        }
    }
    Ok(out_tokens)
}

struct StreamingState<B: Backend> {
    last_channel: Vec<Tensor<B, 2>>,
    last_time: Vec<Tensor<B, 2>>,
    valid_cache_len: usize,
    mel_history: Vec<f32>,
    started: bool,
    pcm_buf: Vec<f32>,
    lstm_state: Option<LstmState>,
    last_token: i32,
    frame_offset: usize,
    emitted_tokens: Vec<TdtToken>,
}

pub struct Parakeet<B: Backend> {
    device: B::Device,
    hp: ParakeetHParams,
    tok: Tokenizer,
    mel: MelFrontend,
    pre_encode: PreEncodeWeights<B>,
    pre_block: Option<PreBlock<B>>,
    blocks: Vec<ConformerBlockWeights<B>>,
    prompt_mlp: Option<PromptMlpWeights<B>>,
    spk_kernels: Vec<SpkKernelWeights<B>>,
    vad_head: Option<VadHeadWeights<B>>,
    decoder: HostDecoderWeights,
    stream: Option<StreamingState<B>>,
    stream_att_context_right: Option<i32>,
    /// Language of the native stream (`StreamSession::begin`).
    stream_language: Option<String>,
    /// Buffered streaming window `(left_samples, chunk_samples, right_samples)`.
    stream_buffered_samples: Option<(usize, usize, usize)>,
    stream_buffered_pos: usize,
    /// Multitalker bundle: the embedded streaming Sortformer
    /// (`stt.parakeet.diarizer.embedded`, tensors under its prefix).
    diar: Option<crate::sortformer::Sortformer<B>>,
}

/// One multitalker speaker pass: the target speaker's supervision.
struct MtPass {
    /// Target speaker's per-diar-frame activity (kernel mask).
    spk: Vec<f32>,
    /// Union of the other active speakers, binarized (background mask).
    bg: Vec<f32>,
    /// Encoder frames of the chunks this speaker is active in (chunk gating).
    keep: Vec<usize>,
}

/// NeMo `solve_length_mismatch`: pad left with `default` when `src` is
/// short, keep its last `t` frames when long.
fn align_supervision(src: &[f32], t: usize, default: f32) -> Vec<f32> {
    if src.len() >= t {
        src[src.len() - t..].to_vec()
    } else {
        let mut v = vec![default; t - src.len()];
        v.extend_from_slice(src);
        v
    }
}

/// Per-frame activity above which a speaker counts as speaking.
const MT_ACTIVE: f32 = 0.5;

impl<B: Backend> Parakeet<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let mut hp = ParakeetHParams::from_gguf(gguf)?;
        let tok = Tokenizer::from_gguf(gguf)?;

        let mel_cfg = MelConfig {
            sample_rate: hp.fe_sample_rate,
            num_mels: hp.fe_num_mels,
            n_fft: hp.fe_n_fft,
            win_length: hp.fe_win_length,
            hop_length: hp.fe_hop_length,
            pre_emphasis: hp.fe_pre_emphasis,
            f_min: hp.fe_f_min,
            f_max: hp.fe_f_max,
            pad_mode: PadMode::Reflect,
            window_type: WindowType::HannSymmetric,
            normalize: if hp.fe_normalize == "none" {
                NormalizeMode::None
            } else {
                NormalizeMode::PerFeature
            },
            ..MelConfig::default()
        };
        let mel = MelFrontend::new(mel_cfg);

        let d_model = hp.enc_d_model;
        let d_ff = hp.enc_d_ff;
        let n_heads = hp.enc_n_heads;
        let head_dim = hp.enc_head_dim();
        let k = hp.enc_conv_kernel;
        let ch = hp.enc_subsampling_channels;
        let f_prime = pre_encode_freq_out(hp.fe_num_mels, hp.is_causal_pre_encode());
        let pre_encode_in = ch * f_prime;

        let pre_encode = PreEncodeWeights {
            conv0_w: load_conv2d(gguf, "enc.pre_encode.conv.0.weight", ch, 1, 3, 3, device)?,
            conv0_b: load_1d(gguf, "enc.pre_encode.conv.0.bias", device)?,
            conv2_w: load_conv2d(gguf, "enc.pre_encode.conv.2.weight", ch, 1, 3, 3, device)?,
            conv2_b: load_1d(gguf, "enc.pre_encode.conv.2.bias", device)?,
            conv3_w: load_conv2d(gguf, "enc.pre_encode.conv.3.weight", ch, ch, 1, 1, device)?,
            conv3_b: load_1d(gguf, "enc.pre_encode.conv.3.bias", device)?,
            conv5_w: load_conv2d(gguf, "enc.pre_encode.conv.5.weight", ch, 1, 3, 3, device)?,
            conv5_b: load_1d(gguf, "enc.pre_encode.conv.5.bias", device)?,
            conv6_w: load_conv2d(gguf, "enc.pre_encode.conv.6.weight", ch, ch, 1, 1, device)?,
            conv6_b: load_1d(gguf, "enc.pre_encode.conv.6.bias", device)?,
            out_w_t: load_linear_t(gguf, "enc.pre_encode.out.weight", pre_encode_in, d_model, device)?,
            out_b: load_1d(gguf, "enc.pre_encode.out.bias", device)?,
        };

        let mut blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let ub = hp.enc_use_bias;
            let pos_u_raw = gguf.load_f32(&format!("enc.blocks.{i}.attn.pos_bias_u"))?;
            let pos_v_raw = gguf.load_f32(&format!("enc.blocks.{i}.attn.pos_bias_v"))?;
            let attn_pos_u = Tensor::from_data(TensorData::new(pos_u_raw, [n_heads, 1, head_dim]), device);
            let attn_pos_v = Tensor::from_data(TensorData::new(pos_v_raw, [n_heads, 1, head_dim]), device);

            let (conv_norm_w, conv_norm_b) = match hp.enc_conv_norm_type {
                ConvNormType::BatchNorm => {
                    let w = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.weight"))?;
                    let b = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.bias"))?;
                    let rm = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.running_mean"))?;
                    let rv = gguf.load_f32(&format!("enc.blocks.{i}.conv.bn.running_var"))?;
                    let mut f_scale = vec![0.0f32; d_model];
                    let mut f_bias = vec![0.0f32; d_model];
                    for c in 0..d_model {
                        let s = w[c] / (rv[c] + K_BN_EPS).sqrt();
                        f_scale[c] = s;
                        f_bias[c] = b[c] - rm[c] * s;
                    }
                    (
                        Tensor::from_data(TensorData::new(f_scale, [d_model]), device),
                        Tensor::from_data(TensorData::new(f_bias, [d_model]), device),
                    )
                }
                ConvNormType::LayerNorm => (
                    load_1d(gguf, &format!("enc.blocks.{i}.conv.bn.weight"), device)?,
                    load_1d(gguf, &format!("enc.blocks.{i}.conv.bn.bias"), device)?,
                ),
            };

            blocks.push(ConformerBlockWeights {
                norm_ff1_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff1.weight"), device)?,
                norm_ff1_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff1.bias"), device)?,
                ff1_lin1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff1.linear1.weight"), d_model, d_ff, device)?,
                ff1_lin1_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.ff1.linear1.bias"), ub, device)?,
                ff1_lin2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff1.linear2.weight"), d_ff, d_model, device)?,
                ff1_lin2_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.ff1.linear2.bias"), ub, device)?,
                norm_attn_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.weight"), device)?,
                norm_attn_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_attn.bias"), device)?,
                attn_q_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_q.weight"), d_model, d_model, device)?,
                attn_q_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.attn.linear_q.bias"), ub, device)?,
                attn_k_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_k.weight"), d_model, d_model, device)?,
                attn_k_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.attn.linear_k.bias"), ub, device)?,
                attn_v_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_v.weight"), d_model, d_model, device)?,
                attn_v_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.attn.linear_v.bias"), ub, device)?,
                attn_out_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_out.weight"), d_model, d_model, device)?,
                attn_out_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.attn.linear_out.bias"), ub, device)?,
                attn_pos_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.attn.linear_pos.weight"), d_model, d_model, device)?,
                attn_pos_u,
                attn_pos_v,
                norm_conv_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_conv.weight"), device)?,
                norm_conv_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_conv.bias"), device)?,
                conv_pw1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.conv.pointwise1.weight"), d_model, 2 * d_model, device)?,
                conv_pw1_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.conv.pointwise1.bias"), ub, device)?,
                conv_dw_w: load_conv1d(gguf, &format!("enc.blocks.{i}.conv.depthwise.weight"), d_model, 1, k, device)?,
                conv_dw_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.conv.depthwise.bias"), ub, device)?,
                conv_pw2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.conv.pointwise2.weight"), d_model, d_model, device)?,
                conv_pw2_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.conv.pointwise2.bias"), ub, device)?,
                conv_norm_w,
                conv_norm_b,
                norm_ff2_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff2.weight"), device)?,
                norm_ff2_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_ff2.bias"), device)?,
                ff2_lin1_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff2.linear1.weight"), d_model, d_ff, device)?,
                ff2_lin1_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.ff2.linear1.bias"), ub, device)?,
                ff2_lin2_w_t: load_linear_t(gguf, &format!("enc.blocks.{i}.ff2.linear2.weight"), d_ff, d_model, device)?,
                ff2_lin2_b: load_opt_1d(gguf, &format!("enc.blocks.{i}.ff2.linear2.bias"), ub, device)?,
                norm_out_w: load_1d(gguf, &format!("enc.blocks.{i}.norm_out.weight"), device)?,
                norm_out_b: load_1d(gguf, &format!("enc.blocks.{i}.norm_out.bias"), device)?,
            });
        }

        let prompt_mlp = if hp.has_prompt {
            let in_dim = d_model + hp.prompt_num_prompts;
            Some(PromptMlpWeights {
                mlp0_w_t: load_linear_t(gguf, "prompt.mlp.0.weight", in_dim, hp.prompt_hidden, device)?,
                mlp0_b: load_1d(gguf, "prompt.mlp.0.bias", device)?,
                mlp2_w_t: load_linear_t(gguf, "prompt.mlp.2.weight", hp.prompt_hidden, d_model, device)?,
                mlp2_b: load_1d(gguf, "prompt.mlp.2.bias", device)?,
            })
        } else {
            None
        };

        let mut spk_kernels = Vec::new();
        if hp.has_spk_kernel {
            for &layer in &hp.spk_kernel_layers {
                let spk = SpkKernelFfWeights {
                    lin0_w_t: load_linear_t(gguf, &format!("enc.spk_kernel.{layer}.0.weight"), d_model, d_model, device)?,
                    lin0_b: load_1d(gguf, &format!("enc.spk_kernel.{layer}.0.bias"), device)?,
                    lin3_w_t: load_linear_t(gguf, &format!("enc.spk_kernel.{layer}.3.weight"), d_model, d_model, device)?,
                    lin3_b: load_1d(gguf, &format!("enc.spk_kernel.{layer}.3.bias"), device)?,
                };
                let bg = if hp.add_bg_spk_kernel {
                    Some(SpkKernelFfWeights {
                        lin0_w_t: load_linear_t(gguf, &format!("enc.bg_spk_kernel.{layer}.0.weight"), d_model, d_model, device)?,
                        lin0_b: load_1d(gguf, &format!("enc.bg_spk_kernel.{layer}.0.bias"), device)?,
                        lin3_w_t: load_linear_t(gguf, &format!("enc.bg_spk_kernel.{layer}.3.weight"), d_model, d_model, device)?,
                        lin3_b: load_1d(gguf, &format!("enc.bg_spk_kernel.{layer}.3.bias"), device)?,
                    })
                } else {
                    None
                };
                spk_kernels.push(SpkKernelWeights { layer, spk, bg });
            }
        }

        let vad_head = if hp.has_vad_head {
            Some(VadHeadWeights {
                proj_w: load_conv1d(gguf, "vad.proj.weight", hp.vad_hidden, d_model, 1, device)?,
                proj_b: load_1d(gguf, "vad.proj.bias", device)?,
                ctx_w: load_conv1d(gguf, "vad.ctx.weight", hp.vad_hidden, hp.vad_hidden, hp.vad_context_kernel, device)?,
                ctx_b: load_1d(gguf, "vad.ctx.bias", device)?,
                out_w: load_conv1d(gguf, "vad.out.weight", 1, hp.vad_hidden, 1, device)?,
                out_b: load_1d(gguf, "vad.out.bias", device)?,
            })
        } else {
            None
        };

        let decoder = match hp.head_kind {
            HeadKind::Ctc => {
                let t_info = gguf
                    .tensor("head.ctc.weight")
                    .ok_or_else(|| SessionError::Gguf(GgufError::UnknownTensor("head.ctc.weight".into())))?;
                let n_classes = *t_info.dims.last().unwrap_or(&0);
                hp.head_ctc_n_classes = n_classes;
                HostDecoderWeights {
                    head_kind: HeadKind::Ctc,
                    predictor: None,
                    joint: None,
                    ctc_head: Some(HostCtcHead {
                        n_classes,
                        blank_id: n_classes - 1,
                        d_enc: d_model,
                        weight: gguf.load_f32("head.ctc.weight")?,
                        bias: gguf.load_f32("head.ctc.bias")?,
                    }),
                    tdt_durations: Vec::new(),
                    tdt_max_symbols: 0,
                    tdt_global_symbol_budget: false,
                    blank_id: n_classes - 1,
                }
            }
            HeadKind::Tdt | HeadKind::Rnnt => {
                let mut lstm = Vec::with_capacity(hp.pred_n_layers);
                for i in 0..hp.pred_n_layers {
                    lstm.push(HostLstmLayer {
                        wx: gguf.load_f32(&format!("pred.lstm.{i}.Wx"))?,
                        wh: gguf.load_f32(&format!("pred.lstm.{i}.Wh"))?,
                        b: gguf.load_f32(&format!("pred.lstm.{i}.bias"))?,
                    });
                }
                let predictor = HostPredictor {
                    pred_hidden: hp.pred_hidden,
                    pred_vocab: hp.pred_vocab,
                    embed_w: gguf.load_f32("pred.embed.weight")?,
                    lstm,
                };
                let joint = HostJoint {
                    d_enc: d_model,
                    pred_hidden: hp.pred_hidden,
                    joint_h: hp.joint_hidden,
                    joint_n: hp.joint_n_classes(),
                    activation: hp.joint_activation.clone(),
                    enc_w: gguf.load_f32("joint.enc.weight")?,
                    enc_b: gguf.load_f32("joint.enc.bias")?,
                    pred_w: gguf.load_f32("joint.pred.weight")?,
                    pred_b: gguf.load_f32("joint.pred.bias")?,
                    out_w: gguf.load_f32("joint.out.weight")?,
                    out_b: gguf.load_f32("joint.out.bias")?,
                };
                HostDecoderWeights {
                    head_kind: hp.head_kind,
                    predictor: Some(predictor),
                    joint: Some(joint),
                    ctc_head: None,
                    tdt_durations: hp.tdt_durations.clone(),
                    tdt_max_symbols: hp.tdt_max_symbols,
                    tdt_global_symbol_budget: hp.tdt_global_symbol_budget,
                    blank_id: hp.pred_vocab - 1,
                }
            }
        };

        let diar = if gguf.get_bool("stt.parakeet.diarizer.embedded").unwrap_or(false) {
            if !hp.has_spk_kernel {
                return Err(SessionError::Other("parakeet: embedded diarizer without speaker kernels".into()));
            }
            let prefix = gguf.get_str("stt.parakeet.diarizer.tensor_prefix").unwrap_or("sortformer.");
            Some(crate::sortformer::Sortformer::load(&gguf.subset(prefix), device)?)
        } else {
            None
        };

        Ok(Parakeet {
            device: device.clone(),
            hp,
            tok,
            mel,
            pre_encode,
            pre_block: PreBlock::load(gguf, d_model, device)?,
            blocks,
            prompt_mlp,
            spk_kernels,
            vad_head,
            decoder,
            stream: None,
            stream_att_context_right: None,
            stream_language: None,
            stream_buffered_samples: None,
            stream_buffered_pos: 0,
            diar,
        })
    }

    fn run_pre_encode(&self, mel_data: &[f32], n_mels: usize, n_frames: usize) -> Tensor<B, 2> {
        let mel_t = Tensor::<B, 2>::from_data(
            TensorData::new(mel_data.to_vec(), [n_mels, n_frames]),
            &self.device,
        )
        .transpose()
        .unsqueeze::<4>();

        let causal = self.hp.is_causal_pre_encode();
        let pad = if causal { 2 } else { 1 };
        let opt_s2 = ConvOptions::new([2, 2], [pad, pad], [1, 1], 1);
        let opt_dw = ConvOptions::new([2, 2], [pad, pad], [1, 1], self.hp.enc_subsampling_channels);
        let opt_pw = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);

        let mut want_h = n_frames;
        let mut want_w = n_mels;
        let slice_causal = |t: Tensor<B, 4>, wh: &mut usize, ww: &mut usize| -> Tensor<B, 4> {
            if !causal {
                return t;
            }
            *wh = *wh / 2 + 1;
            *ww = *ww / 2 + 1;
            let [n, c, h, w] = t.dims();
            if h != *wh || w != *ww {
                t.slice([0..n, 0..c, 0..*wh, 0..*ww])
            } else {
                t
            }
        };

        let x = conv2d(mel_t, self.pre_encode.conv0_w.clone(), Some(self.pre_encode.conv0_b.clone()), opt_s2);
        let x = relu(x);
        let x = slice_causal(x, &mut want_h, &mut want_w);

        let x = conv2d(x, self.pre_encode.conv2_w.clone(), Some(self.pre_encode.conv2_b.clone()), opt_dw.clone());
        let x = conv2d(x, self.pre_encode.conv3_w.clone(), Some(self.pre_encode.conv3_b.clone()), opt_pw.clone());
        let x = relu(x);
        let x = slice_causal(x, &mut want_h, &mut want_w);

        let x = conv2d(x, self.pre_encode.conv5_w.clone(), Some(self.pre_encode.conv5_b.clone()), opt_dw);
        let x = conv2d(x, self.pre_encode.conv6_w.clone(), Some(self.pre_encode.conv6_b.clone()), opt_pw);
        let x = relu(x);
        let x = slice_causal(x, &mut want_h, &mut want_w);

        let [_, c, t_enc, f_prime] = x.dims();
        let flat = x.squeeze::<3>(0).swap_dims(0, 1).reshape([t_enc, c * f_prime]);
        let mut out = linear_2d(flat, &self.pre_encode.out_w_t, Some(&self.pre_encode.out_b));
        if let Some(block) = &self.pre_block {
            out = block.forward(out);
        }
        if self.hp.enc_xscaling {
            out = out * (self.hp.enc_d_model as f32).sqrt();
        }
        out
    }

    /// Multitalker injection (NeMo `mask_with_speaker_targets`): the speaker
    /// kernel sees `x * spk`, the background kernel `x' * bg` on the updated
    /// `x'`; masks are per encoder frame.
    fn apply_spk_kernels_masked(&self, mut x: Tensor<B, 2>, spk: &[f32], bg: &[f32]) -> Tensor<B, 2> {
        let t = x.dims()[0];
        let col = |m: &[f32]| Tensor::<B, 2>::from_data(TensorData::new(m.to_vec(), [t, 1]), &self.device);
        let (m_spk, m_bg) = (col(spk), col(bg));
        for k in &self.spk_kernels {
            if k.layer != 0 {
                continue;
            }
            let h = relu(linear_2d(x.clone() * m_spk.clone(), &k.spk.lin0_w_t, Some(&k.spk.lin0_b)));
            x = x.clone() + linear_2d(h, &k.spk.lin3_w_t, Some(&k.spk.lin3_b));
            if let Some(bg) = &k.bg {
                let hb = relu(linear_2d(x.clone() * m_bg.clone(), &bg.lin0_w_t, Some(&bg.lin0_b)));
                x = x.clone() + linear_2d(hb, &bg.lin3_w_t, Some(&bg.lin3_b));
            }
        }
        x
    }

    fn apply_spk_kernels(&self, mut x: Tensor<B, 2>) -> Tensor<B, 2> {
        if !self.hp.has_spk_kernel {
            return x;
        }
        for k in &self.spk_kernels {
            if k.layer != 0 {
                continue;
            }
            let h = relu(linear_2d(x.clone(), &k.spk.lin0_w_t, Some(&k.spk.lin0_b)));
            let x_spk = linear_2d(h, &k.spk.lin3_w_t, Some(&k.spk.lin3_b));
            x = x + x_spk;
            if let Some(bg) = &k.bg {
                let hb = relu(bg.lin0_b.clone().unsqueeze::<2>());
                let c_bg = linear_2d(hb, &bg.lin3_w_t, Some(&bg.lin3_b));
                x = x + c_bg;
            }
        }
        x
    }

    fn run_conformer_block(
        &self,
        blk: &ConformerBlockWeights<B>,
        mut x: Tensor<B, 2>,
        pos_emb: &Tensor<B, 2>,
        zero_index: i32,
        q_offset: i32,
        attn_mask: Option<&Tensor<B, 3>>,
        mut cache_ch: Option<&mut Tensor<B, 2>>,
        mut cache_tm: Option<&mut Tensor<B, 2>>,
    ) -> Tensor<B, 2> {
        let d_model = self.hp.enc_d_model;
        let n_heads = self.hp.enc_n_heads;
        let head_dim = self.hp.enc_head_dim();
        let [t_q, _] = x.dims();

        // 1. Macaron FF1
        {
            let xn = layer_norm_2d(x.clone(), &blk.norm_ff1_w, &blk.norm_ff1_b);
            let h = silu(linear_2d(xn, &blk.ff1_lin1_w_t, blk.ff1_lin1_b.as_ref()));
            let ff = linear_2d(h, &blk.ff1_lin2_w_t, blk.ff1_lin2_b.as_ref());
            x = add_scaled(x, ff, 0.5);
        }

        // 2. RelPos MHSA
        {
            let x_norm_q = layer_norm_2d(x.clone(), &blk.norm_attn_w, &blk.norm_attn_b);
            let x_norm_kv = if let Some(ch_cache) = cache_ch.as_deref_mut() {
                let [t_cache, _] = ch_cache.dims();
                let full = Tensor::cat(vec![ch_cache.clone(), x_norm_q.clone()], 0);
                if t_q < t_cache {
                    let tail = ch_cache.clone().slice([t_q..t_cache, 0..d_model]);
                    *ch_cache = Tensor::cat(vec![tail, x_norm_q.clone()], 0);
                } else {
                    *ch_cache = x_norm_q.clone().slice([(t_q - t_cache)..t_q, 0..d_model]);
                }
                full
            } else {
                x_norm_q.clone()
            };
            let [t_kv, _] = x_norm_kv.dims();
            let [pos_len, _] = pos_emb.dims();

            let q = linear_2d(x_norm_q, &blk.attn_q_w_t, blk.attn_q_b.as_ref())
                .reshape([t_q, n_heads, head_dim])
                .swap_dims(0, 1);
            let k = linear_2d(x_norm_kv.clone(), &blk.attn_k_w_t, blk.attn_k_b.as_ref())
                .reshape([t_kv, n_heads, head_dim])
                .swap_dims(0, 1);
            let v = linear_2d(x_norm_kv, &blk.attn_v_w_t, blk.attn_v_b.as_ref())
                .reshape([t_kv, n_heads, head_dim])
                .swap_dims(0, 1);
            let p = linear_2d(pos_emb.clone(), &blk.attn_pos_w_t, None)
                .reshape([pos_len, n_heads, head_dim])
                .swap_dims(0, 1);

            let q_u = q.clone() + blk.attn_pos_u.clone();
            let q_v = q + blk.attn_pos_v.clone();

            let ac = q_u.mm(k.swap_dims(1, 2));
            let bd_raw = q_v.mm(p.swap_dims(1, 2));
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut scores = if crate::fast_linear::is_gpu_backend::<B>() {
                crate::fast_ops::rel_scores_gpu(&ac, &bd_raw, zero_index - q_offset, scale)
            } else {
                (ac + rel_shift(bd_raw, t_q, t_kv, pos_len, zero_index, q_offset, &self.device)) * scale
            };
            if let Some(m) = attn_mask {
                scores = scores + m.clone();
            }
            let attn = softmax(scores, 2)
                .mm(v)
                .swap_dims(0, 1)
                .reshape([t_q, d_model]);
            let attn_out = linear_2d(attn, &blk.attn_out_w_t, blk.attn_out_b.as_ref());
            x = add_scaled(x, attn_out, 1.0);
        }

        // 3. Convolution module
        {
            let xn = layer_norm_2d(x.clone(), &blk.norm_conv_w, &blk.norm_conv_b);
            let pw1 = linear_2d(xn, &blk.conv_pw1_w_t, blk.conv_pw1_b.as_ref());
            let glu = crate::fast_ops::glu(pw1);

            let k_sz = self.hp.enc_conv_kernel;
            let (pad_l, pad_r) = if self.hp.enc_conv_context_left >= 0 && self.hp.enc_conv_context_right >= 0 {
                (self.hp.enc_conv_context_left as usize, self.hp.enc_conv_context_right as usize)
            } else {
                ((k_sz - 1) / 2, (k_sz - 1) / 2)
            };

            // Offline with BatchNorm: the conv and the norm in one host pass
            // over [T, d], no channel-major transposes.
            let fused = match (cache_tm.is_none(), self.hp.enc_conv_norm_type) {
                (true, ConvNormType::BatchNorm) => crate::fast_ops::depthwise_conv_rows(
                    &glu,
                    &blk.conv_dw_w,
                    blk.conv_dw_b.as_ref(),
                    pad_l,
                    pad_r,
                    1,
                    Some((&blk.conv_norm_w, &blk.conv_norm_b)),
                ),
                _ => None,
            };
            let act = if let Some(y) = fused {
                silu(y)
            } else {
                let padded_2d = if let Some(tm_cache) = cache_tm.as_deref_mut() {
                    let dw_in_2d = glu.transpose();
                    let full = Tensor::cat(vec![tm_cache.clone(), dw_in_2d.clone()], 1);
                    let [_, full_t] = full.dims();
                    let keep = k_sz - 1;
                    *tm_cache = full.clone().slice([0..d_model, (full_t - keep)..full_t]);
                    full
                } else {
                    crate::transpose_pad_cols(glu, pad_l, pad_r)
                };

                let dw_opt = ConvOptions::new([1], [0], [1], d_model);
                let dw_out = conv1d(padded_2d.unsqueeze::<3>(), blk.conv_dw_w.clone(), blk.conv_dw_b.clone(), dw_opt)
                    .squeeze::<2>(0)
                    .transpose();

                match self.hp.enc_conv_norm_type {
                    ConvNormType::BatchNorm => {
                        crate::fast_ops::affine_silu(dw_out, &blk.conv_norm_w, &blk.conv_norm_b)
                    }
                    ConvNormType::LayerNorm => silu(layer_norm_2d(dw_out, &blk.conv_norm_w, &blk.conv_norm_b)),
                }
            };
            let pw2 = linear_2d(act, &blk.conv_pw2_w_t, blk.conv_pw2_b.as_ref());
            x = add_scaled(x, pw2, 1.0);
        }

        // 4. Macaron FF2
        {
            let xn = layer_norm_2d(x.clone(), &blk.norm_ff2_w, &blk.norm_ff2_b);
            let h = silu(linear_2d(xn, &blk.ff2_lin1_w_t, blk.ff2_lin1_b.as_ref()));
            let ff = linear_2d(h, &blk.ff2_lin2_w_t, blk.ff2_lin2_b.as_ref());
            x = add_scaled(x, ff, 0.5);
        }

        // 5. Final LayerNorm
        layer_norm_2d(x, &blk.norm_out_w, &blk.norm_out_b)
    }

    fn resolve_prompt_id(&self, language: Option<&str>) -> Option<usize> {
        if !self.hp.has_prompt {
            return None;
        }
        if let Some(lang) = language {
            let norm = lang.to_lowercase().replace('_', "-");
            for (loc, &idx) in self
                .hp
                .prompt_dictionary_locales
                .iter()
                .zip(self.hp.prompt_dictionary_indices.iter())
            {
                if loc.to_lowercase() == norm || loc.to_lowercase().starts_with(&format!("{norm}-")) {
                    return Some(idx as usize);
                }
            }
        }
        if self.hp.prompt_auto_id >= 0 {
            Some(self.hp.prompt_auto_id as usize)
        } else {
            self.hp.prompt_dictionary_indices.first().map(|&i| i as usize)
        }
    }

    fn apply_prompt_mlp(&self, x: Tensor<B, 2>, language: Option<&str>) -> Tensor<B, 2> {
        let Some(mlp) = &self.prompt_mlp else {
            return x;
        };
        let Some(pid) = self.resolve_prompt_id(language) else {
            return x;
        };
        let [t_enc, _] = x.dims();
        let n_p = self.hp.prompt_num_prompts;
        let mut one_hot = vec![0.0f32; t_enc * n_p];
        if pid < n_p {
            for t in 0..t_enc {
                one_hot[t * n_p + pid] = 1.0;
            }
        }
        let oh_t = Tensor::<B, 2>::from_data(TensorData::new(one_hot, [t_enc, n_p]), &self.device);
        let cat = Tensor::cat(vec![x, oh_t], 1);
        let h = relu(linear_2d(cat, &mlp.mlp0_w_t, Some(&mlp.mlp0_b)));
        linear_2d(h, &mlp.mlp2_w_t, Some(&mlp.mlp2_b))
    }

    fn run_vad_head(&self, pre_enc_out: &Tensor<B, 2>) -> Option<Vec<f32>> {
        let vad = self.vad_head.as_ref()?;
        let x = pre_enc_out.clone().transpose().unsqueeze::<3>();
        let h = silu(conv1d(x, vad.proj_w.clone(), Some(vad.proj_b.clone()), ConvOptions::new([1], [0], [1], 1)));
        let pad = (self.hp.vad_context_kernel - 1) / 2;
        let h = silu(conv1d(h, vad.ctx_w.clone(), Some(vad.ctx_b.clone()), ConvOptions::new([1], [pad], [1], 1)));
        let out = sigmoid(conv1d(h, vad.out_w.clone(), Some(vad.out_b.clone()), ConvOptions::new([1], [0], [1], 1)));
        Some(crate::host_vec(&out))
    }

    /// Encoder output `[t_enc, d_model]` of a whole clip (`None` when it
    /// yields no frames).
    fn encode_tensor(&self, pcm: &[f32], language: Option<&str>) -> Result<Option<Tensor<B, 2>>, SessionError> {
        self.encode_tensor_mt(pcm, language, None)
    }

    /// [`Self::encode_tensor`] under multitalker supervision: the pre-encode
    /// output is gathered to the speaker's kept frames (chunk gating, after
    /// xscaling) and the layer-0 kernels take its masks.
    fn encode_tensor_mt(&self, pcm: &[f32], language: Option<&str>, mt: Option<&MtPass>) -> Result<Option<Tensor<B, 2>>, SessionError> {
        transcribe_core::timing::encode(|| {
            let mel_res = self.mel.compute(pcm, None);
            if mel_res.n_frames == 0 {
                return Ok(None);
            }
            let mut x = self.run_pre_encode(&mel_res.mel, mel_res.n_mels, mel_res.n_frames);
            x = match mt {
                None => self.apply_spk_kernels(x),
                Some(mt) => {
                    let t_full = x.dims()[0];
                    let spk = align_supervision(&mt.spk, t_full, 1.0);
                    let bg = align_supervision(&mt.bg, t_full, 0.0);
                    let keep: Vec<usize> = mt.keep.iter().copied().filter(|&i| i < t_full).collect();
                    if keep.is_empty() {
                        return Ok(None);
                    }
                    let idx = Tensor::<B, 1, transcribe_core::tensor::Int>::from_data(
                        TensorData::new(keep.iter().map(|&i| i as i64).collect::<Vec<_>>(), [keep.len()]),
                        &self.device,
                    );
                    let gs: Vec<f32> = keep.iter().map(|&i| spk[i]).collect();
                    let gb: Vec<f32> = keep.iter().map(|&i| bg[i]).collect();
                    self.apply_spk_kernels_masked(x.select(0, idx), &gs, &gb)
                }
            };
            let [t_enc, d_model] = x.dims();
            if t_enc == 0 {
                return Ok(None);
            }

            let mut hp_run = self.hp.clone();
            let dur_s = pcm.len() as f64 / self.hp.fe_sample_rate as f64;
            if hp_run.enc_att_context_style == AttContextStyle::ChunkedLimitedWithRc
                && dur_s > K_OFFLINE_FULL_ATTENTION_MAX_SECONDS
            {
                hp_run.enc_att_context_style = AttContextStyle::Regular;
                hp_run.enc_att_context_left = K_LONGFORM_ATT_CONTEXT;
                hp_run.enc_att_context_right = K_LONGFORM_ATT_CONTEXT;
            }

            let pos_len = 2 * t_enc - 1;
            let zero_index = (t_enc - 1) as i32;
            let pos_data = compute_sinusoidal_pos_emb(pos_len, d_model, zero_index);
            let pos_emb = Tensor::<B, 2>::from_data(TensorData::new(pos_data, [pos_len, d_model]), &self.device);

            let attn_mask = compute_dense_attn_mask(t_enc, t_enc, &hp_run, None)
                .map(|m| Tensor::<B, 3>::from_data(TensorData::new(m, [1, t_enc, t_enc]), &self.device));

            for blk in &self.blocks {
                x = self.run_conformer_block(
                    blk,
                    x,
                    &pos_emb,
                    zero_index,
                    0,
                    attn_mask.as_ref(),
                    None,
                    None,
                );
            }

            Ok(Some(self.apply_prompt_mlp(x, language)))
        })
    }

    fn encode_offline(&self, pcm: &[f32], language: Option<&str>) -> Result<(Vec<f32>, usize), SessionError> {
        self.encode_offline_mt(pcm, language, None)
    }

    /// Multitalker transcription of a bundle GGUF (transcribe.cpp
    /// `run_multitalker`, offline replay, kernel mode):
    /// 1. the embedded Sortformer streams over the clip at the ASR chunk
    ///    cadence (14 diar frames at [70,13], spkcache/fifo/period 188);
    /// 2. speakers whose activity exceeds 0.5 anywhere are active;
    /// 3. one encoder + decoder pass per active speaker, gated to the chunks
    ///    where its activity over the last two chunks exceeds 0.5, with its
    ///    activity as the layer-0 kernel mask and the other active speakers
    ///    as the background mask; times are mapped back through the kept
    ///    frames;
    /// 4. the speakers' segments merge in start order, tagged `Speaker N`.
    fn run_multitalker(&self, audio: &[f32], params: &RunParams, boost: Option<&PhraseBoost>) -> Result<Transcript, SessionError> {
        let t0 = std::time::Instant::now();
        let diar = self.diar.as_ref().expect("multitalker needs the embedded diarizer");
        let dhp = diar.hparams();
        let mut p = crate::sortformer::SortformerStreamParams::resolve(dhp, 0);
        let right = self.hp.enc_att_context_right.max(0) as usize;
        p.chunk_len = right + 1;
        p.chunk_left_context = 0;
        p.chunk_right_context = 0;
        p.spkcache_len = 188;
        p.fifo_len = 188;
        p.spkcache_update_period = 188;
        p.feat_first_chunk = self.hp.enc_stream_sampling_frames_first + self.hp.enc_subsampling_factor * right;
        p.feat_cache = self.hp.enc_stream_pre_encode_cache_size;
        p.drop_pre_encode = self.hp.enc_stream_drop_extra_pre_encoded;
        let (probs, t_diar, aborted) = diar.activity(audio, &p, params.abort.as_ref());
        if aborted {
            return Err(SessionError::Aborted(Box::new(Transcript::new(String::new()))));
        }
        let n_spk = dhp.max_speakers;
        let act = |t: usize, s: usize| probs[t * n_spk + s];
        let frame_ms = 1000.0 * dhp.frame_hop as f64 / dhp.fe_sample_rate as f64;

        let active: Vec<usize> = (0..n_spk).filter(|&s| (0..t_diar).any(|t| act(t, s) > MT_ACTIVE)).collect();

        // Decode at token resolution; the merged result is elided to the request.
        let fine = RunParams { timestamps: TimestampKind::Token, ..params.clone() };
        let chunk = p.chunk_len;
        let n_chunks = t_diar.div_ceil(chunk);
        let mut per_spk: Vec<(usize, Transcript)> = Vec::new();
        let mut n_tokens = 0usize;
        let mut was_aborted = false;
        for &s in &active {
            if params.aborted() {
                was_aborted = true;
                break;
            }
            let spk: Vec<f32> = (0..t_diar).map(|t| act(t, s)).collect();
            let bg: Vec<f32> = (0..t_diar)
                .map(|t| if active.iter().any(|&o| o != s && act(t, o) > MT_ACTIVE) { 1.0 } else { 0.0 })
                .collect();
            // Chunk gating (reference cache_gating, buffer of 2 chunks); the
            // last chunk keeps one extra frame for the encoder length that can
            // trail the diar frame count.
            let mut keep = Vec::with_capacity(t_diar + 1);
            for k in 0..n_chunks {
                let end = ((k + 1) * chunk).min(t_diar);
                let begin = k.saturating_sub(1) * chunk;
                if (begin..end).any(|t| spk[t] > MT_ACTIVE) {
                    let enc_end = if k + 1 == n_chunks { end + 1 } else { end };
                    keep.extend(k * chunk..enc_end);
                }
            }
            if keep.is_empty() {
                continue;
            }
            let pass = MtPass { spk, bg, keep };
            let (enc_out, t_enc) = self.encode_offline_mt(audio, params.language.as_deref(), Some(&pass))?;
            let toks = self.decode_encoder_out(&enc_out, t_enc, boost)?;
            n_tokens += toks.len();
            let mut tr = self.build_transcript(&toks, &fine, 0.0);
            // Gathered timeline -> clip time through the kept frames.
            let keep = &pass.keep;
            let to_ms = |t: f64| (t * 1000.0).round() as i64;
            let f_ms = frame_ms as i64;
            let remap0 = |t: f64| {
                let f = ((to_ms(t).max(0) / f_ms) as usize).min(keep.len() - 1);
                (keep[f] as i64 * f_ms) as f64 / 1000.0
            };
            let remap1 = |t: f64| {
                let f = (((to_ms(t) - 1).max(0) / f_ms) as usize).min(keep.len() - 1);
                ((keep[f] as i64 + 1) * f_ms) as f64 / 1000.0
            };
            for seg in &mut tr.segments {
                seg.start = remap0(seg.start);
                seg.end = remap1(seg.end);
                seg.speaker = Some(format!("Speaker {}", s + 1));
                for w in &mut seg.words {
                    w.start = remap0(w.start);
                    w.end = remap1(w.end);
                }
            }
            for tk in &mut tr.tokens {
                tk.start = remap0(tk.start);
                tk.end = remap1(tk.end);
            }
            per_spk.push((s, tr));
        }

        // Merge: segments in start order; tokens follow their segment.
        let mut order: Vec<(usize, usize)> = Vec::new(); // (speaker pass, segment)
        for (i, (_, tr)) in per_spk.iter().enumerate() {
            order.extend((0..tr.segments.len()).map(|j| (i, j)));
        }
        order.sort_by(|a, b| {
            let sa = per_spk[a.0].1.segments[a.1].start;
            let sb = per_spk[b.0].1.segments[b.1].start;
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut out = Transcript::new(String::new());
        let mut texts = Vec::new();
        let mut raws = Vec::new();
        for (new_idx, &(i, j)) in order.iter().enumerate() {
            let tr = &per_spk[i].1;
            let seg = tr.segments[j].clone();
            if !seg.text.is_empty() {
                texts.push(seg.text.clone());
            }
            if j == 0 {
                raws.extend(tr.raw_text.clone().filter(|r| !r.is_empty()));
            }
            out.tokens.extend(tr.tokens.iter().filter(|t| t.seg_index == Some(j)).cloned().map(|mut t| {
                t.seg_index = Some(new_idx);
                t
            }));
            out.segments.push(seg);
        }
        out.text = texts.join(" ");
        out.raw_text = Some(raws.join(" "));
        out.language = params.language.clone();
        match params.timestamps {
            TimestampKind::None => {
                out.tokens.clear();
                for s in &mut out.segments {
                    s.words.clear();
                    s.start = 0.0;
                    s.end = 0.0;
                }
            }
            TimestampKind::Segment => {
                out.tokens.clear();
                out.segments.iter_mut().for_each(|s| s.words.clear());
            }
            TimestampKind::Word => out.tokens.clear(),
            TimestampKind::Token | TimestampKind::Auto => {}
        }
        out.decode_secs = t0.elapsed().as_secs_f64();
        if out.decode_secs > 0.0 {
            out.tokens_per_second = n_tokens as f64 / out.decode_secs;
        }
        transcribe_core::session::partial(Ok(out), was_aborted)
    }

    fn encode_offline_mt(&self, pcm: &[f32], language: Option<&str>, mt: Option<&MtPass>) -> Result<(Vec<f32>, usize), SessionError> {
        Ok(match self.encode_tensor_mt(pcm, language, mt)? {
            Some(x) => {
                let t_enc = x.dims()[0];
                (crate::host_vec(&x), t_enc)
            }
            None => (Vec::new(), 0),
        })
    }

    /// Encoder linears with their GGUF weight names (LoRA training; the
    /// host decoder is frozen).
    fn linears_mut(&mut self) -> Vec<(String, &mut FastLinear<B>)> {
        let mut out = vec![("enc.pre_encode.out.weight".to_string(), &mut self.pre_encode.out_w_t)];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = |s: &str| format!("enc.blocks.{i}.{s}.weight");
            out.push((p("ff1.linear1"), &mut b.ff1_lin1_w_t));
            out.push((p("ff1.linear2"), &mut b.ff1_lin2_w_t));
            out.push((p("attn.linear_q"), &mut b.attn_q_w_t));
            out.push((p("attn.linear_k"), &mut b.attn_k_w_t));
            out.push((p("attn.linear_v"), &mut b.attn_v_w_t));
            out.push((p("attn.linear_out"), &mut b.attn_out_w_t));
            out.push((p("attn.linear_pos"), &mut b.attn_pos_w_t));
            out.push((p("conv.pointwise1"), &mut b.conv_pw1_w_t));
            out.push((p("conv.pointwise2"), &mut b.conv_pw2_w_t));
            out.push((p("ff2.linear1"), &mut b.ff2_lin1_w_t));
            out.push((p("ff2.linear2"), &mut b.ff2_lin2_w_t));
        }
        out
    }

    /// The phrase-boost automaton for a run's vocabulary, or `None` when it
    /// has none (or the head is CTC, which does not take terms yet). Terms
    /// are tokenized as the model writes them, with the word-boundary
    /// marker, so a term matches only from the start of a word; each also
    /// matches with the case of its first letter flipped, since sentence
    /// position decides that letter's case in the transcript.
    fn vocabulary_boost(&self, vocabulary: &[String]) -> Option<PhraseBoost> {
        /// Lowest bonus that kept the term-recall gains upstream while
        /// leaving transcripts of unrelated speech unchanged.
        const VOCABULARY_BOOST: f32 = 3.0;
        let terms = transcribe_core::prompting::terms(vocabulary);
        if terms.is_empty() {
            return None;
        }
        if self.decoder.head_kind == HeadKind::Ctc {
            eprintln!("parakeet: CTC heads do not take vocabulary terms; ignoring {}", terms.len());
            return None;
        }
        let encode = |t: &str| {
            let ids = self.tok.encode_sentencepiece_bpe(t, 0, -1, true);
            (!ids.is_empty() && !ids.iter().any(|&id| self.tok.is_unknown(id))).then_some(ids)
        };
        let mut phrases = Vec::new();
        for term in &terms {
            let Some(ids) = encode(term) else {
                eprintln!("parakeet: vocabulary term '{term}' has characters the model cannot write; skipped");
                continue;
            };
            phrases.push(ids);
            let mut chars = term.chars();
            let flipped = match chars.next() {
                Some(c) if c.is_ascii_lowercase() => Some(format!("{}{}", c.to_ascii_uppercase(), chars.as_str())),
                Some(c) if c.is_ascii_uppercase() => Some(format!("{}{}", c.to_ascii_lowercase(), chars.as_str())),
                _ => None,
            };
            phrases.extend(flipped.and_then(|f| encode(&f)));
        }
        let boost = PhraseBoost::new(&phrases, VOCABULARY_BOOST);
        (!boost.is_empty()).then_some(boost)
    }

    fn decode_encoder_out(&self, enc_out: &[f32], t_enc: usize, boost: Option<&PhraseBoost>) -> Result<Vec<TdtToken>, SessionError> {
        if t_enc == 0 {
            return Ok(Vec::new());
        }
        match self.decoder.head_kind {
            HeadKind::Tdt => decode_tdt_greedy(&self.decoder, enc_out, t_enc, boost),
            HeadKind::Rnnt => {
                let pred = self.decoder.predictor.as_ref().unwrap();
                let mut state = LstmState::new(pred.lstm.len(), pred.pred_hidden);
                let mut last_token = -1;
                let mut out = Vec::new();
                decode_rnnt_greedy_impl(&self.decoder, enc_out, t_enc, &mut state, &mut last_token, 0, &mut out, boost)?;
                Ok(out)
            }
            HeadKind::Ctc => decode_ctc_greedy(&self.decoder, enc_out, t_enc),
        }
    }

    /// Whether token `id` belongs in the public transcript: control and
    /// `<unk>` pieces (nemotron-3.5 emits `<unk>` on out-of-vocabulary
    /// audio) and `<ll-RR>` locale tags are dropped, as in transcribe.cpp.
    fn is_public(&self, id: i32) -> bool {
        !self.tok.is_strippable_special(id) && !is_lang_tag_piece(self.tok.token(id))
    }

    /// Decode the public tokens of `ids`, with the double/edge spaces a
    /// dropped piece leaves collapsed.
    fn public_text(&self, ids: &[i32]) -> String {
        let ids: Vec<i32> = ids.iter().copied().filter(|&id| self.is_public(id)).collect();
        self.tok.decode(&ids).split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
    }

    fn build_transcript(&self, tokens: &[TdtToken], params: &RunParams, time_offset_s: f64) -> Transcript {
        let frame_s = self.hp.frame_seconds();
        let all_ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
        let raw_text = self.tok.decode(&all_ids);
        // keep_special_tags: language tags and <unk> stay in the result.
        let keep = params.keep_special_tags;
        let tokens: Vec<&TdtToken> = tokens.iter().filter(|t| keep || self.is_public(t.id)).collect();
        let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
        let text = if keep { self.tok.decode(&ids).trim().to_string() } else { self.public_text(&ids) };

        let mut words = Vec::new();
        if !matches!(params.timestamps, TimestampKind::None) {
            let sp_space = char::from_u32(0x2581).unwrap();
            let mut cur_word = String::new();
            let mut cur_start = 0.0f64;
            let mut cur_end = 0.0f64;
            for t in &tokens {
                let piece = self.tok.token(t.id);
                let t0 = time_offset_s + t.step_at_emit as f64 * frame_s;
                let t1 = time_offset_s + (t.step_at_emit + t.duration_frames.max(1)) as f64 * frame_s;
                let starts_word = piece.starts_with(sp_space) || piece.starts_with(' ');
                let clean = piece.replace(sp_space, " ");
                if starts_word && !cur_word.is_empty() {
                    words.push(Word {
                        start: cur_start,
                        end: cur_end,
                        text: cur_word.trim().to_string(),
                    });
                    cur_word.clear();
                }
                if cur_word.is_empty() {
                    cur_start = t0;
                }
                cur_word.push_str(&clean);
                cur_end = t1;
            }
            if !cur_word.trim().is_empty() {
                words.push(Word {
                    start: cur_start,
                    end: cur_end,
                    text: cur_word.trim().to_string(),
                });
            }
        }

        let segments = if text.is_empty() {
            Vec::new()
        } else {
            let start = words.first().map(|w| w.start).unwrap_or(time_offset_s);
            let end = words.last().map(|w| w.end).unwrap_or(time_offset_s);
            vec![Segment {
                start,
                end,
                text: text.clone(),
                words,
                speaker: None,
            }]
        };

        let token_rows: Vec<transcribe_core::session::Token> =
            if matches!(params.timestamps, TimestampKind::Token | TimestampKind::Auto) {
                tokens
                    .iter()
                    .map(|t| transcribe_core::session::Token {
                        id: t.id,
                        text: self.tok.decode(&[t.id]),
                        start: time_offset_s + t.step_at_emit as f64 * frame_s,
                        end: time_offset_s + (t.step_at_emit + t.duration_frames.max(1)) as f64 * frame_s,
                        p: 1.0,
                        seg_index: Some(0),
                        word_index: None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
        Transcript {
            text,
            raw_text: Some(raw_text),
            segments,
            tokens: token_rows,
            language: params.language.clone(),
            tokens_per_second: 0.0,
            decode_secs: 0.0,
        }
    }

    fn init_stream_state(&mut self) {
        let t_cache = self.hp.enc_att_context_left.max(1) as usize;
        let d_model = self.hp.enc_d_model;
        let k_m1 = self.hp.enc_conv_kernel.saturating_sub(1);
        let n_layers = self.hp.enc_n_layers;

        let last_channel = (0..n_layers)
            .map(|_| Tensor::zeros([t_cache, d_model], &self.device))
            .collect();
        let last_time = (0..n_layers)
            .map(|_| Tensor::zeros([d_model, k_m1], &self.device))
            .collect();
        let lstm_state = self
            .decoder
            .predictor
            .as_ref()
            .map(|p| LstmState::new(p.lstm.len(), p.pred_hidden));

        self.stream = Some(StreamingState {
            last_channel,
            last_time,
            valid_cache_len: 0,
            mel_history: Vec::new(),
            started: false,
            pcm_buf: Vec::new(),
            lstm_state,
            last_token: -1,
            frame_offset: 0,
            emitted_tokens: Vec::new(),
        });
    }

    /// Mel frames of the first chunk and of every later one: NeMo's
    /// cache-aware `chunk_size` `[1 + sub*right, sub*(right+1)]`, so that every
    /// chunk after the first, with its pre-encode history, starts on the
    /// subsampling grid of the offline encoder.
    fn stream_chunk_mel_frames(&self) -> (usize, usize) {
        let right_ctx = self.stream_att_context_right.unwrap_or(self.hp.enc_att_context_right);
        let sub = self.hp.enc_subsampling_factor;
        let chunk = (right_ctx + 1).max(1) as usize * sub;
        (chunk + 1 - sub, chunk)
    }

    /// Runs `n_new` new mel frames (row-major `[n_mels * n_new]`) through the
    /// streaming encoder, after the pre-encode history of the previous chunk.
    fn process_stream_mel(&mut self, mel: Vec<f32>, n_new: usize) -> Result<String, SessionError> {
        let n_mels = self.hp.fe_num_mels;
        let hist_len = self.hp.enc_stream_pre_encode_cache_size;
        let st = self.stream.as_mut().unwrap();
        let (mel_in, total_frames, drop_extra) = if st.started && hist_len > 0 {
            let h_frames = st.mel_history.len() / n_mels;
            let total = h_frames + n_new;
            let mut combined = vec![0.0f32; n_mels * total];
            for m in 0..n_mels {
                combined[m * total..m * total + h_frames].copy_from_slice(&st.mel_history[m * h_frames..(m + 1) * h_frames]);
                combined[m * total + h_frames..(m + 1) * total].copy_from_slice(&mel[m * n_new..(m + 1) * n_new]);
            }
            (combined, total, self.hp.enc_stream_drop_extra_pre_encoded)
        } else {
            (mel.clone(), n_new, 0)
        };
        if hist_len > 0 && n_new >= hist_len {
            st.mel_history = mel_frames(&mel, n_mels, n_new, n_new - hist_len, hist_len);
        }
        st.started = true;
        self.process_streaming_chunk(&mel_in, total_frames, drop_extra)
    }

    fn process_streaming_chunk(&mut self, mel_chunk: &[f32], n_mel_frames: usize, drop_extra: usize) -> Result<String, SessionError> {
        let pre = self.run_pre_encode(mel_chunk, self.hp.fe_num_mels, n_mel_frames);
        let [t_pre, d_model] = pre.dims();
        if t_pre <= drop_extra {
            return Ok(String::new());
        }
        let mut x = if drop_extra > 0 {
            pre.slice([drop_extra..t_pre, 0..d_model])
        } else {
            pre
        };
        x = self.apply_spk_kernels(x);
        let [t_q_new, _] = x.dims();

        let mut st = self.stream.take().unwrap();
        let t_cache = st.last_channel[0].dims()[0];
        let t_kv = t_cache + t_q_new;
        let pos_len = t_q_new + t_kv - 1;
        let zero_index = (t_kv - 1) as i32;
        let q_offset = t_cache as i32;

        let pos_data = compute_sinusoidal_pos_emb(pos_len, d_model, zero_index);
        let pos_emb = Tensor::<B, 2>::from_data(TensorData::new(pos_data, [pos_len, d_model]), &self.device);
        let attn_mask = compute_dense_attn_mask(t_q_new, t_kv, &self.hp, Some(st.valid_cache_len))
            .map(|m| Tensor::<B, 3>::from_data(TensorData::new(m, [1, t_q_new, t_kv]), &self.device));

        for (i, blk) in self.blocks.iter().enumerate() {
            x = self.run_conformer_block(
                blk,
                x,
                &pos_emb,
                zero_index,
                q_offset,
                attn_mask.as_ref(),
                Some(&mut st.last_channel[i]),
                Some(&mut st.last_time[i]),
            );
        }
        st.valid_cache_len = (st.valid_cache_len + t_q_new).min(t_cache);

        x = self.apply_prompt_mlp(x, self.stream_language.as_deref());
        let enc_vec = crate::host_vec(&x);

        let prev_len = st.emitted_tokens.len();
        if self.decoder.head_kind == HeadKind::Rnnt {
            let lstm_state = st.lstm_state.as_mut().unwrap();
            decode_rnnt_greedy_impl(
                &self.decoder,
                &enc_vec,
                t_q_new,
                lstm_state,
                &mut st.last_token,
                st.frame_offset,
                &mut st.emitted_tokens,
                None,
            )?;
        } else {
            let mut chunk_toks = self.decode_encoder_out(&enc_vec, t_q_new, None)?;
            for t in &mut chunk_toks {
                t.step_at_emit += st.frame_offset;
            }
            st.emitted_tokens.extend(chunk_toks);
        }
        st.frame_offset += t_q_new;

        let new_ids: Vec<i32> = st.emitted_tokens[prev_len..].iter().map(|t| t.id).filter(|&id| self.is_public(id)).collect();
        self.stream = Some(st);
        Ok(self.tok.decode(&new_ids))
    }
}

/// Samples kept before a streaming chunk's first mel frame: enough for its
/// STFT window (`pad` = n_fft/2) and pre-emphasis to see real audio, whole hops.
fn stream_mel_margin(hop: usize, pad: usize) -> usize {
    (pad + 1).div_ceil(hop) * hop
}

/// The next streaming chunk's mel frames, equal to the offline mel's frames
/// at the same positions: `buf` starts `stream_mel_margin` samples before the
/// chunk's first frame (at 0 before the first chunk), and the last frame's
/// STFT window must end in real audio, not padding. Returns the row-major
/// mel, its frame count and how many samples of `buf` to drop.
fn next_stream_mel(
    mel: &MelFrontend,
    buf: &[f32],
    started: bool,
    (first_frames, chunk_frames): (usize, usize),
    hop: usize,
    pad: usize,
) -> Option<(Vec<f32>, usize, usize)> {
    let margin = stream_mel_margin(hop, pad);
    let (lead, n_new) = if started { (margin, chunk_frames) } else { (0, first_frames) };
    let need = lead + (n_new - 1) * hop + pad;
    if buf.len() < need {
        return None;
    }
    let r = mel.compute(&buf[..need], None);
    Some((mel_frames(&r.mel, r.n_mels, r.n_frames, lead / hop, n_new), n_new, lead + n_new * hop - margin))
}

/// Frames `from..from + n` of a row-major `[n_mels * n_frames]` mel.
fn mel_frames(mel: &[f32], n_mels: usize, n_frames: usize, from: usize, n: usize) -> Vec<f32> {
    (0..n_mels)
        .flat_map(|m| mel[m * n_frames + from..m * n_frames + from + n].iter().copied())
        .collect()
}

/// LoRA training of the encoder through the frozen host decoder: the
/// transducer (TDT / RNN-T) or CTC loss and its gradient w.r.t. the encoder
/// output are computed on the host and enter the graph as a surrogate.
pub(crate) struct ParakeetTrainer {
    m: Parakeet<crate::qlora::Ad>,
}

impl ParakeetTrainer {
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, SessionError> {
        Ok(ParakeetTrainer { m: Parakeet::load(gguf, &Default::default())? })
    }
}

impl crate::lora_train::LoraModel<crate::qlora::Ad> for ParakeetTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<crate::qlora::Ad>)> {
        self.m.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<crate::qlora::Ad, 1>, SessionError> {
        use crate::lora_train::{transducer_enc_grad, HostJointRef, Transducer};
        let m = &self.m;
        let labels = m.tok.encode_sentencepiece_bpe(text.trim(), 0, -1, true);
        if labels.is_empty() {
            return Err(SessionError::Other("parakeet: empty training transcript".into()));
        }
        let enc = m.encode_tensor(audio, language)?.ok_or_else(|| SessionError::Other("parakeet: training clip too short".into()))?;
        let [t_enc, d_enc] = enc.dims();
        let enc_host = crate::host_vec(&enc);
        if std::env::var_os("TRANSCRIBE_LORA_CHECK").is_some() {
            let ids: Vec<i32> = m.decode_encoder_out(&enc_host, t_enc, None)?.iter().map(|t| t.id).collect();
            let at = ids.iter().zip(&labels).position(|(a, b)| a != b).or((ids.len() != labels.len()).then(|| ids.len().min(labels.len())));
            match at {
                None => eprintln!("  check: greedy decode matches the {} targets", labels.len()),
                Some(i) => eprintln!("  check: greedy decode ({} ids) differs from the {} targets at #{i}: {:?} vs {:?}", ids.len(), labels.len(), &ids[i.saturating_sub(2)..(i + 3).min(ids.len())], &labels[i.saturating_sub(2)..(i + 3).min(labels.len())]),
            }
        }
        let w = &m.decoder;
        let (loss, grad) = match w.head_kind {
            HeadKind::Ctc => {
                let ctc = w.ctc_head.as_ref().ok_or_else(|| SessionError::Other("parakeet: missing ctc_head".into()))?;
                let mut logits = vec![0f32; t_enc * ctc.n_classes];
                for t in 0..t_enc {
                    matvec_add(&ctc.weight, &enc_host[t * d_enc..(t + 1) * d_enc], &ctc.bias, ctc.n_classes, d_enc, &mut logits[t * ctc.n_classes..(t + 1) * ctc.n_classes]);
                }
                let (nll, dz) = crate::lora_train::ctc_nll_grad(&logits, t_enc, ctc.n_classes, &labels, ctc.blank_id as i32)?;
                let norm = labels.len() as f32;
                let mut grad = vec![0f32; t_enc * d_enc];
                for t in 0..t_enc {
                    for k in 0..ctc.n_classes {
                        let g = dz[t * ctc.n_classes + k] / norm;
                        if g != 0.0 {
                            let row = &ctc.weight[k * d_enc..(k + 1) * d_enc];
                            grad[t * d_enc..(t + 1) * d_enc].iter_mut().zip(row).for_each(|(d, &w)| *d += g * w);
                        }
                    }
                }
                (nll / norm as f64, grad)
            }
            HeadKind::Tdt | HeadKind::Rnnt => {
                let pred = w.predictor.as_ref().ok_or_else(|| SessionError::Other("parakeet: missing predictor".into()))?;
                let joint = w.joint.as_ref().ok_or_else(|| SessionError::Other("parakeet: missing joint".into()))?;
                // Teacher forcing: the predictor after each label prefix.
                let jh = joint.joint_h;
                let mut pred_proj = vec![0f32; (labels.len() + 1) * jh];
                let mut state = LstmState::new(pred.lstm.len(), pred.pred_hidden);
                let mut next = state.clone();
                let mut last = -1i32;
                for u in 0..=labels.len() {
                    let g = predictor_step(pred, last, &state, &mut next);
                    matvec_add(&joint.pred_w, &g, &joint.pred_b, jh, joint.pred_hidden, &mut pred_proj[u * jh..(u + 1) * jh]);
                    std::mem::swap(&mut state, &mut next);
                    if u < labels.len() {
                        last = labels[u];
                    }
                }
                let durations: Vec<usize> = w.tdt_durations.iter().map(|&d| d.max(0) as usize).collect();
                let kind = if w.head_kind == HeadKind::Tdt { Transducer::Tdt(&durations) } else { Transducer::Rnnt };
                let jref = HostJointRef {
                    enc_w: &joint.enc_w,
                    enc_b: &joint.enc_b,
                    out_w: &joint.out_w,
                    out_b: &joint.out_b,
                    d_enc: joint.d_enc,
                    hidden: jh,
                    n_out: joint.joint_n,
                    activation: &joint.activation,
                };
                transducer_enc_grad(&enc_host, t_enc, &jref, &pred_proj, &labels, w.blank_id, pred.pred_vocab, kind)?
            }
        };
        Ok(crate::lora_train::host_loss_surrogate(enc, &enc_host, grad, loss, &m.device))
    }
}

impl<B: Backend> Session for Parakeet<B> {
    fn arch(&self) -> &'static str {
        "parakeet"
    }

    /// Cache-aware (chunked) variants emit tokens as audio arrives; buffered
    /// streaming also activates when configured via `ParakeetBufferedStreamExt`.
    fn native_stream(&mut self) -> Option<&mut dyn StreamSession> {
        (self.hp.enc_att_context_style == AttContextStyle::ChunkedLimited
            || self.stream_buffered_samples.is_some())
            .then_some(self as &mut dyn StreamSession)
    }

    fn configure_stream(&mut self, ext: &transcribe_core::session::StreamExt) -> Result<(), SessionError> {
        match ext {
            transcribe_core::session::StreamExt::Parakeet(pk) => {
                if self.hp.enc_att_context_style != AttContextStyle::ChunkedLimited {
                    return Err(SessionError::Unsupported(
                        "parakeet: att_context_right extension requires a cache-aware streaming model".into(),
                    ));
                }
                match pk.att_context_right {
                    None | Some(-1) => {
                        self.stream_att_context_right = None;
                        Ok(())
                    }
                    Some(v) if v < -1 => Err(SessionError::InvalidArg(format!(
                        "parakeet: invalid att_context_right {v}"
                    ))),
                    Some(v) => {
                        let ok = self.hp.enc_att_context_size_choices.iter().any(|&(_, r)| r == v)
                            || v == self.hp.enc_att_context_right;
                        if !ok {
                            return Err(SessionError::InvalidArg(format!(
                                "parakeet: att_context_right {v} not in model choices {:?}",
                                self.hp.enc_att_context_size_choices
                            )));
                        }
                        self.stream_att_context_right = Some(v);
                        Ok(())
                    }
                }
            }
            transcribe_core::session::StreamExt::ParakeetBuffered(pb) => {
                let frame_ms = (self.hp.enc_subsampling_factor * self.hp.fe_hop_length * 1000)
                    / self.hp.fe_sample_rate.max(1);
                let frame_ms = frame_ms.max(1) as i32;
                let parse = |val: Option<i32>, default_ms: i32, allow_zero: bool, name: &str| -> Result<i32, SessionError> {
                    match val {
                        None | Some(-1) => Ok(default_ms),
                        Some(v) if v < -1 => Err(SessionError::InvalidArg(format!("parakeet: invalid {name} {v}"))),
                        Some(0) if !allow_zero => Err(SessionError::InvalidArg(format!("parakeet: {name} must be >= {frame_ms} ms"))),
                        Some(v) if v % frame_ms != 0 => Err(SessionError::InvalidArg(format!("parakeet: {name} {v} ms must be a multiple of {frame_ms} ms"))),
                        Some(v) => Ok(v),
                    }
                };
                let left_ms = parse(pb.left_ms, 5600, true, "left_ms")?;
                let chunk_ms = parse(pb.chunk_ms, 1040, false, "chunk_ms")?;
                let right_ms = parse(pb.right_ms, 1040, true, "right_ms")?;
                if left_ms + chunk_ms + right_ms > 120_000 {
                    return Err(SessionError::InvalidArg(format!(
                        "parakeet: buffered window ({left_ms}+{chunk_ms}+{right_ms} ms) exceeds 120000 ms"
                    )));
                }
                let to_samples = |ms: i32| (ms as usize) * self.hp.fe_sample_rate / 1000;
                self.stream_buffered_samples = Some((to_samples(left_ms), to_samples(chunk_ms), to_samples(right_ms)));
                self.stream_buffered_pos = 0;
                Ok(())
            }
            _ => Err(SessionError::Unsupported(format!(
                "parakeet: unsupported stream extension {:?}",
                ext
            ))),
        }
    }

    fn supports(&self, feature: Feature) -> bool {
        match feature {
            Feature::Timestamps => true,
            Feature::Prompting => self.hp.has_prompt,
            Feature::Streaming => self.hp.cap_streaming,
            // Multitalker bundles: per-speaker passes driven by the
            // embedded diarizer (`--diarize`).
            Feature::Diarization => self.diar.is_some(),
            Feature::Pnc => self.hp.cap_pnc,
            Feature::Itn => self.hp.cap_itn,
            Feature::Vocabulary => self.decoder.head_kind != HeadKind::Ctc,
            Feature::Instruct | Feature::Prefix => false,
        }
    }

    fn run(&mut self, audio: &[f32], params: &RunParams) -> Result<Transcript, SessionError> {
        if audio.is_empty() {
            return Ok(Transcript::new(String::new()));
        }
        let boost = self.vocabulary_boost(&params.phrases);
        if params.diarize == Toggle::On && self.diar.is_some() {
            return self.run_multitalker(audio, params, boost.as_ref());
        }

        if self.hp.has_vad_head {
            let lf_params = longform::Params {
                sample_rate: self.hp.fe_sample_rate,
                frame_seconds: self.hp.frame_seconds(),
                speech_threshold: self.hp.vad_speech_threshold,
                min_speech_seconds: self.hp.vad_min_speech_seconds as f64,
                min_gap_seconds: self.hp.vad_min_gap_seconds as f64,
                max_segment_seconds: self.hp.seg_max_segment_seconds as f64,
                min_segment_seconds: self.hp.seg_min_segment_seconds as f64,
                min_pause_seconds: self.hp.seg_min_pause_seconds as f64,
                scan_block_seconds: self.hp.seg_scan_block_seconds as f64,
                boundary_window_secs: 0.1,
                min_tail_seconds: 0.5,
                min_feature_samples: 320,
            };
            if !longform::fits_one_segment(audio.len(), &lf_params) {
                let segs = longform::pause_segments(audio.len(), &lf_params, |start, len| {
                    let mel_res = self.mel.compute(&audio[start..start + len], None);
                    let pre = self.run_pre_encode(&mel_res.mel, mel_res.n_mels, mel_res.n_frames);
                    let probs = self.run_vad_head(&pre).unwrap_or_default();
                    longform::speech_regions(&probs, &lf_params)
                });
                let t0 = std::time::Instant::now();
                let mut total_tokens = 0usize;
                let mut all_text = Vec::new();
                let mut all_segments = Vec::new();
                let mut aborted = false;
                for sg in segs {
                    if params.aborted() {
                        aborted = true;
                        break;
                    }
                    let slice = &audio[sg.start..sg.start + sg.n_samples];
                    let (enc_out, t_enc) = self.encode_offline(slice, params.language.as_deref())?;
                    let toks = self.decode_encoder_out(&enc_out, t_enc, boost.as_ref())?;
                    total_tokens += toks.len();
                    let offset_s = sg.start as f64 / self.hp.fe_sample_rate as f64;
                    let tr = self.build_transcript(&toks, params, offset_s);
                    if !tr.text.is_empty() {
                        all_text.push(tr.text);
                    }
                    all_segments.extend(tr.segments);
                }
                let decode_secs = t0.elapsed().as_secs_f64();
                let tr = Transcript {
                    text: all_text.join(" "),
                    raw_text: None,
                    segments: all_segments,
                    tokens: Vec::new(),
                    language: params.language.clone(),
                    tokens_per_second: if decode_secs > 0.0 {
                        total_tokens as f64 / decode_secs
                    } else {
                        0.0
                    },
                    decode_secs,
                };
                return transcribe_core::session::partial(Ok(tr), aborted);
            }
        }

        let t0 = std::time::Instant::now();
        let (enc_out, t_enc) = self.encode_offline(audio, params.language.as_deref())?;
        if params.aborted() {
            return Err(SessionError::Aborted(Box::new(Transcript::new(String::new()))));
        }
        let toks = self.decode_encoder_out(&enc_out, t_enc, boost.as_ref())?;
        let mut tr = self.build_transcript(&toks, params, 0.0);
        tr.decode_secs = t0.elapsed().as_secs_f64();
        if tr.decode_secs > 0.0 {
            tr.tokens_per_second = toks.len() as f64 / tr.decode_secs;
        }
        Ok(tr)
    }
}

impl<B: Backend> StreamSession for Parakeet<B> {
    fn begin(&mut self, params: &RunParams) {
        self.stream_language = params.language.clone();
    }

    fn feed(&mut self, audio: &[f32]) -> Result<Option<String>, SessionError> {
        if self.stream.is_none() {
            self.init_stream_state();
        }
        self.stream.as_mut().unwrap().pcm_buf.extend_from_slice(audio);

        if self.hp.enc_att_context_style != AttContextStyle::ChunkedLimited {
            if let Some((left_s, chunk_s, right_s)) = self.stream_buffered_samples {
                let mut emitted = false;
                loop {
                    let buf_len = self.stream.as_ref().unwrap().pcm_buf.len();
                    let commit_start = self.stream_buffered_pos;
                    let commit_end = commit_start + chunk_s;
                    if buf_len < commit_end + right_s {
                        break;
                    }
                    let win_start = commit_start.saturating_sub(left_s);
                    let win_end = (commit_end + right_s).min(buf_len);
                    let slice = self.stream.as_ref().unwrap().pcm_buf[win_start..win_end].to_vec();
                    let (enc_out, t_enc) = self.encode_offline(&slice, None)?;
                    let toks = self.decode_encoder_out(&enc_out, t_enc, None)?;
                    let spf = self.hp.enc_subsampling_factor * self.hp.fe_hop_length;
                    let lo_f = (commit_start - win_start) / spf;
                    let hi_f = (commit_end - win_start) / spf;
                    let base_f = win_start / spf;
                    for mut tk in toks {
                        if tk.step_at_emit >= lo_f && tk.step_at_emit < hi_f {
                            tk.step_at_emit += base_f;
                            self.stream.as_mut().unwrap().emitted_tokens.push(tk);
                            emitted = true;
                        }
                    }
                    self.stream_buffered_pos = commit_end;
                }
                if !emitted {
                    return Ok(None);
                }
                let ids: Vec<i32> = self.stream.as_ref().unwrap().emitted_tokens.iter().map(|t| t.id).collect();
                return Ok(Some(self.public_text(&ids)));
            }
            return Ok(None);
        }

        let frames = self.stream_chunk_mel_frames();
        let (hop, pad) = (self.hp.fe_hop_length, self.hp.fe_n_fft / 2);
        let mut emitted = false;
        loop {
            let st = self.stream.as_ref().unwrap();
            let Some((mel, n_new, used)) = next_stream_mel(&self.mel, &st.pcm_buf, st.started, frames, hop, pad) else {
                break;
            };
            self.stream.as_mut().unwrap().pcm_buf.drain(..used);
            emitted |= !self.process_stream_mel(mel, n_new)?.is_empty();
        }
        if !emitted {
            return Ok(None);
        }
        let ids: Vec<i32> = self.stream.as_ref().unwrap().emitted_tokens.iter().map(|t| t.id).collect();
        Ok(Some(self.public_text(&ids)))
    }

    /// Emitted tokens are final.
    fn append_only(&self) -> bool {
        true
    }

    fn flush(&mut self) -> Result<Transcript, SessionError> {
        let Some(st) = self.stream.take() else {
            return Ok(Transcript::new(String::new()));
        };
        if self.hp.enc_att_context_style != AttContextStyle::ChunkedLimited {
            if let Some((left_s, _chunk_s, _right_s)) = self.stream_buffered_samples {
                let commit_start = self.stream_buffered_pos;
                let buf_len = st.pcm_buf.len();
                let mut emitted = st.emitted_tokens;
                if commit_start < buf_len {
                    let win_start = commit_start.saturating_sub(left_s);
                    let (enc_out, t_enc) = self.encode_offline(&st.pcm_buf[win_start..buf_len], None)?;
                    let toks = self.decode_encoder_out(&enc_out, t_enc, None)?;
                    let spf = self.hp.enc_subsampling_factor * self.hp.fe_hop_length;
                    let lo_f = (commit_start - win_start) / spf;
                    let base_f = win_start / spf;
                    for mut tk in toks {
                        if tk.step_at_emit >= lo_f {
                            tk.step_at_emit += base_f;
                            emitted.push(tk);
                        }
                    }
                }
                self.stream_buffered_pos = 0;
                return Ok(self.build_transcript(&emitted, &RunParams::default(), 0.0));
            }
            return self.run(&st.pcm_buf, &RunParams::default());
        }
        // The tail, with the history and frame drop of any other chunk and
        // the right-edge padding of the offline mel.
        let pad = self.hp.fe_n_fft / 2;
        let lead = if st.started { stream_mel_margin(self.hp.fe_hop_length, pad) } else { 0 };
        // The mel frontend needs more than `pad` samples.
        let rem = (st.pcm_buf.len() > lead.max(pad)).then(|| self.mel.compute(&st.pcm_buf, None));
        self.stream = Some(st);
        if let Some(mel_res) = rem {
            let (_, chunk_frames) = self.stream_chunk_mel_frames();
            let mut from = lead / self.hp.fe_hop_length;
            while from < mel_res.n_frames {
                let n = chunk_frames.min(mel_res.n_frames - from);
                let mel = mel_frames(&mel_res.mel, mel_res.n_mels, mel_res.n_frames, from, n);
                self.process_stream_mel(mel, n)?;
                from += n;
            }
        }
        let st = self.stream.take().unwrap();
        Ok(self.build_transcript(&st.emitted_tokens, &RunParams::default(), 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block against its definition written out as loops, from a file as
    /// the converter writes it; and no block without its key.
    #[test]
    fn pre_block_matches_its_definition() {
        use transcribe_core::backend::Cpu;
        let (t, d, dim, k) = (6usize, 4usize, 3usize, 3usize);
        let fill = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 + 1.0) * seed).sin()).collect() };
        let (nw, nb) = (fill(d, 0.7), fill(d, 1.3));
        let (dw, db) = (fill(dim * d, 0.31), fill(dim, 0.9));
        let (mw, mb) = (fill(dim * k, 0.53), fill(dim, 0.4));
        let (uw, ub) = (fill(d * dim, 0.23), fill(d, 0.6));
        let mut file = transcribe_core::gguf::GgufWriter::new();
        file.meta("stt.parakeet.encoder.pre_block_kernel", MetaValue::U32(k as u32))
            .meta("stt.parakeet.encoder.pre_block_dim", MetaValue::U32(dim as u32))
            .tensor_f32("enc.pre_block.norm.weight", &[d], &nw)
            .tensor_f32("enc.pre_block.norm.bias", &[d], &nb)
            .tensor_f32("enc.pre_block.down.weight", &[d, dim], &dw)
            .tensor_f32("enc.pre_block.down.bias", &[dim], &db)
            .tensor_f32("enc.pre_block.mix.weight", &[k, 1, dim], &mw)
            .tensor_f32("enc.pre_block.mix.bias", &[dim], &mb)
            .tensor_f32("enc.pre_block.up.weight", &[dim, d], &uw)
            .tensor_f32("enc.pre_block.up.bias", &[d], &ub);
        let dev = Default::default();
        let path = std::env::temp_dir().join(format!("parakeet-pre-block-{}.gguf", std::process::id()));
        let reopen = |file: &transcribe_core::gguf::GgufWriter| {
            file.write(&path).unwrap();
            GgufFile::open(&path).unwrap()
        };
        let gguf = reopen(&file);
        let block = PreBlock::<Cpu>::load(&gguf, d, &dev).unwrap().expect("the file has the block");
        let x = fill(t * d, 0.37);

        let mut down = vec![0f32; t * dim];
        for f in 0..t {
            let row = &x[f * d..][..d];
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32;
            for o in 0..dim {
                down[f * dim + o] = db[o]
                    + (0..d).map(|i| dw[o * d + i] * ((row[i] - mean) / (var + K_LN_EPS).sqrt() * nw[i] + nb[i])).sum::<f32>();
            }
        }
        let mixed: Vec<f32> = (0..t * dim)
            .map(|at| {
                let (f, c) = (at / dim, at % dim);
                let frames = (0..k).filter(|j| (1..=t).contains(&(f + j)));
                mb[c] + frames.map(|j| mw[c * k + j] * down[(f + j - 1) * dim + c]).sum::<f32>()
            })
            .collect();
        let mixed = crate::fast_ops::gelu(Tensor::<Cpu, 1>::from_data(TensorData::new(mixed, [t * dim]), &dev));
        let mixed: Vec<f32> = mixed.into_data().into_vec().unwrap();
        let input = Tensor::<Cpu, 2>::from_data(TensorData::new(x.clone(), [t, d]), &dev);
        let out: Vec<f32> = block.forward(input).into_data().into_vec().unwrap();
        for f in 0..t {
            for o in 0..d {
                let want = x[f * d + o] + ub[o] + (0..dim).map(|c| uw[o * dim + c] * mixed[f * dim + c]).sum::<f32>();
                assert!((out[f * d + o] - want).abs() < 1e-4, "frame {f} dim {o}: {} != {want}", out[f * d + o]);
            }
        }

        drop((block, gguf)); // Windows: the file is mapped
        let plain = reopen(&transcribe_core::gguf::GgufWriter::new());
        assert!(PreBlock::<Cpu>::load(&plain, d, &dev).unwrap().is_none());
        drop(plain);
        let _ = std::fs::remove_file(&path);
    }

    /// Chunked streaming mel (then the flush tail) must equal the offline
    /// mel frame for frame: per-chunk mels had edge padding, an extra frame
    /// per chunk and a first chunk off the subsampling grid.
    #[test]
    fn stream_mel_matches_offline() {
        let (hop, pad) = (160, 256);
        let mel = MelFrontend::new(MelConfig {
            sample_rate: 16000,
            num_mels: 128,
            n_fft: 512,
            win_length: 400,
            hop_length: hop,
            pre_emphasis: 0.97,
            f_min: 0.0,
            f_max: 8000.0,
            pad_mode: PadMode::Reflect,
            window_type: WindowType::HannSymmetric,
            normalize: NormalizeMode::None,
            ..MelConfig::default()
        });
        let pcm: Vec<f32> = (0..16000 * 4 + 1234).map(|i| ((i as f32 * 0.37).sin() + (i as f32 * 0.011).cos()) * 0.3).collect();
        let off = mel.compute(&pcm, None);
        let frames = (105, 112);

        let (mut buf, mut started, mut pos, mut chunks) = (Vec::new(), false, 0usize, Vec::new());
        for piece in pcm.chunks(1000) {
            buf.extend_from_slice(piece);
            while let Some((m, n, used)) = next_stream_mel(&mel, &buf, started, frames, hop, pad) {
                chunks.push((pos, m, n));
                pos += n;
                buf.drain(..used);
                started = true;
            }
        }
        assert_eq!(chunks[0].2, 105);
        let lead = stream_mel_margin(hop, pad) / hop;
        let tail = mel.compute(&buf, None);
        chunks.push((pos, mel_frames(&tail.mel, tail.n_mels, tail.n_frames, lead, tail.n_frames - lead), tail.n_frames - lead));
        assert_eq!(pos + tail.n_frames - lead, off.n_frames);

        for (at, m, n) in chunks {
            let want = mel_frames(&off.mel, off.n_mels, off.n_frames, at, n);
            let diff = m.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "frames {at}..{}: max diff {diff}", at + n);
        }
    }

    #[test]
    fn test_pre_encode_time_out() {
        assert_eq!(pre_encode_time_out(128, false), 64);
        assert_eq!(pre_encode_time_out(64, false), 32);
        assert_eq!(pre_encode_time_out(32, false), 16);
        assert_eq!(pre_encode_time_out(128, true), 65);
        assert_eq!(pre_encode_time_out(65, true), 33);
        assert_eq!(pre_encode_time_out(33, true), 17);
    }

    #[test]
    fn test_sinusoidal_pos_emb_zero_row() {
        let pe = compute_sinusoidal_pos_emb(5, 8, 2);
        let row2 = &pe[2 * 8..3 * 8];
        for k in 0..4 {
            assert!((row2[2 * k] - 0.0).abs() < 1e-6);
            assert!((row2[2 * k + 1] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_chunked_limited_with_rc_mask() {
        let m = compute_chunked_limited_with_rc_mask(6, 2, 2, 1, 5);
        assert_eq!(m[0 * 6 + 0], 0.0);
        assert_eq!(m[0 * 6 + 2], 0.0);
        assert!(m[0 * 6 + 3].is_infinite() && m[0 * 6 + 3].is_sign_negative());
        for k in 0..6 {
            assert!(m[5 * 6 + k].is_infinite() && m[5 * 6 + k].is_sign_negative());
        }
    }

    #[test]
    fn supervision_aligns_like_nemo_solve_length_mismatch() {
        // Short: pad left with the default; long: keep the last frames.
        assert_eq!(align_supervision(&[0.5, 0.7], 4, 1.0), vec![1.0, 1.0, 0.5, 0.7]);
        assert_eq!(align_supervision(&[0.1, 0.2, 0.3], 2, 0.0), vec![0.2, 0.3]);
        assert_eq!(align_supervision(&[0.4], 1, 0.0), vec![0.4]);
    }

    #[test]
    fn test_ctc_greedy_collapse() {
        let w = HostDecoderWeights {
            head_kind: HeadKind::Ctc,
            predictor: None,
            joint: None,
            ctc_head: Some(HostCtcHead {
                n_classes: 3,
                blank_id: 2,
                d_enc: 3,
                weight: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                bias: vec![0.0, 0.0, 0.0],
            }),
            tdt_durations: Vec::new(),
            tdt_max_symbols: 0,
            tdt_global_symbol_budget: false,
            blank_id: 2,
        };
        let enc = vec![
            1.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 0.0, 1.0,
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
        ];
        let toks = decode_ctc_greedy(&w, &enc, 6).unwrap();
        let ids: Vec<i32> = toks.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![0, 0, 1]);
    }

    #[test]
    fn test_longform_speech_and_pauses() {
        let p = longform::Params {
            sample_rate: 16000,
            frame_seconds: 0.1,
            speech_threshold: 0.5,
            min_speech_seconds: 0.2,
            min_gap_seconds: 0.15,
            max_segment_seconds: 30.0,
            min_segment_seconds: 1.0,
            min_pause_seconds: 0.2,
            scan_block_seconds: 120.0,
            boundary_window_secs: 0.1,
            min_tail_seconds: 0.5,
            min_feature_samples: 320,
        };
        let probs = vec![0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9];
        let speech = longform::speech_regions(&probs, &p);
        assert_eq!(speech.len(), 2);
        let pauses = longform::pauses_from_speech(speech, 0.9, &p);
        assert_eq!(pauses.len(), 1);
        assert!((pauses[0].0 - 0.3).abs() < 1e-6);
        assert!((pauses[0].1 - 0.6).abs() < 1e-6);
    }
}

/// A multilingual SentencePiece locale tag `<ll-RR>` (2-3 lowercase letters,
/// `-`, 2-4 letters), e.g. `<en-US>`: nemotron-3.5 emits one per segment.
/// Requiring the region keeps control pieces such as `<unk>` out.
fn is_lang_tag_piece(p: &str) -> bool {
    let Some(inner) = p.strip_prefix('<').and_then(|q| q.strip_suffix('>')) else { return false };
    let Some((lang, region)) = inner.split_once('-') else { return false };
    (2..=3).contains(&lang.len())
        && lang.bytes().all(|b| b.is_ascii_lowercase())
        && (2..=4).contains(&region.len())
        && region.bytes().all(|b| b.is_ascii_alphabetic())
}

#[cfg(test)]
mod lang_tag_tests {
    use super::is_lang_tag_piece;

    #[test]
    fn lang_tags_match_only_locale_pieces() {
        for p in ["<en-US>", "<es-ES>", "<yue-HK>", "<zh-Hans>"] {
            assert!(is_lang_tag_piece(p), "{p}");
        }
        for p in ["<unk>", "<en>", "<EN-us>", "<e-US>", "<en-U>", "<en-USAAA>", "en-US", "<en-U1>", "<en_US>"] {
            assert!(!is_lang_tag_piece(p), "{p}");
        }
    }
}
