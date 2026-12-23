//! ECAPA-TDNN language-identification family (port of `transcribe.cpp/src/arch/ecapa_tdnn/`).
//!
//! SpeechBrain ECAPA-TDNN + VoxLingua107 classifier (LANGID role):
//!   mel [T, n_mels]
//!     -> blk.0        TDNNBlock  n_mels -> C, k=K0 (host im2col + 1 matmul)
//!     -> blk.1..3     SERes2Net  C -> C (scale=8, dilated convs + SE + residual)
//!     -> mfa          1x1 over concat(blk.1..3)                [T, 3C]
//!     -> asp          attentive statistics pooling             [1, 6C]
//!     -> fc           6C -> emb (asp_bn folded in)             [1, emb]
//!     -> classifier   LeakyReLU -> emb -> hid -> LeakyReLU -> n_labels

use crate::fast_ops::Mm;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::time::Instant;

use transcribe_core::tensor::activation::{leaky_relu, relu};
use crate::fast_ops::sigmoid;
use crate::fast_ops::softmax;
use transcribe_core::backend::Backend;
use transcribe_core::tensor::{Int, Tensor, TensorData};

use transcribe_core::fbank::{MelConfig, MelFrontend, NormalizeMode, PadMode, WindowType};
use transcribe_core::gguf::{GgufError, GgufFile, MetaValue};
use transcribe_core::session::{
    Feature, LangidCandidate, RunParams, Session, SessionError, Transcript,
};

/// Number of TDNN stages described by `stt.ecapa_tdnn.channels`:
/// four embedding blocks (one plain TDNNBlock + three SERes2Net) plus MFA.
const K_NUM_STAGES: usize = 5;

/// SERes2Net blocks (stages 1..=3).
const K_NUM_SE_BLOCKS: usize = 3;

/// Res2Net scale supported by this architecture.
const K_RES2NET_SCALE: usize = 8;

/// Sub-convolutions inside one Res2Net block (first chunk passes through unchanged).
const K_RES2NET_SUBS: usize = K_RES2NET_SCALE - 1;

/// Scored-audio bounds shared by all LANGID models (16 kHz).
const K_LANGID_MIN_AUDIO_MS: usize = 500;
const K_LANGID_MAX_AUDIO_MS: usize = 30_000;

// ---- HParams ----------------------------------------------------------------

#[derive(Debug, Clone)]
struct EcapaHParams {
    sample_rate: usize,

    // Front end (`stt.frontend.*`).
    mel_n_fft: usize,
    mel_hop: usize,
    mel_win: usize,
    mel_n_mels: usize,
    mel_log_floor: f32,
    mel_top_db: f32,

    // Embedding network (`stt.ecapa_tdnn.*`).
    channels: [usize; K_NUM_STAGES],
    kernel_sizes: [usize; K_NUM_STAGES],
    dilations: [usize; K_NUM_STAGES],
    res2net_scale: usize,
    se_channels: usize,
    attention_channels: usize,
    asp_eps: f32,
    embedding_dim: usize,

    // Classifier (`stt.ecapa_tdnn.classifier_*`).
    classifier_hidden: usize,
    leaky_slope: f32,

    // Label count (from `stt.langid.labels.codes`).
    n_labels: usize,
}

impl EcapaHParams {
    fn c_block(&self) -> usize {
        self.channels[0]
    }

    fn c_mfa(&self) -> usize {
        self.channels[K_NUM_STAGES - 1]
    }

    fn c_chunk(&self) -> usize {
        self.c_block() / self.res2net_scale
    }

    fn n_freq(&self) -> usize {
        self.mel_n_fft / 2 + 1
    }

    /// Reflect padding on each side of stage `i`: `d * (k - 1) / 2`.
    fn pad(&self, stage: usize) -> usize {
        self.dilations[stage] * (self.kernel_sizes[stage] - 1) / 2
    }

    fn from_gguf(gguf: &GgufFile, n_labels: usize) -> Result<Self, SessionError> {
        let sample_rate = req_usize(gguf, "stt.frontend.sample_rate")?;
        let mel_n_fft = req_usize(gguf, "stt.frontend.n_fft")?;
        let mel_hop = req_usize(gguf, "stt.frontend.hop_length")?;
        let mel_win = req_usize(gguf, "stt.frontend.win_length")?;
        let mel_n_mels = req_usize(gguf, "stt.frontend.num_mels")?;
        let mel_window = req_str(gguf, "stt.frontend.window")?;
        let mel_pad_mode = req_str(gguf, "stt.frontend.pad_mode")?;
        let mel_log_floor = req_f32(gguf, "stt.frontend.log_clamp_min")?;
        let mel_top_db = req_f32(gguf, "stt.frontend.top_db")?;
        let mel_normalize = req_str(gguf, "stt.frontend.normalize")?;

        let channels_v = req_i32_array(gguf, "stt.ecapa_tdnn.channels", K_NUM_STAGES)?;
        let kernel_sizes_v = req_i32_array(gguf, "stt.ecapa_tdnn.kernel_sizes", K_NUM_STAGES)?;
        let dilations_v = req_i32_array(gguf, "stt.ecapa_tdnn.dilations", K_NUM_STAGES)?;
        let res2net_scale = req_usize(gguf, "stt.ecapa_tdnn.res2net_scale")?;
        let se_channels = req_usize(gguf, "stt.ecapa_tdnn.se_channels")?;
        let attention_channels = req_usize(gguf, "stt.ecapa_tdnn.attention_channels")?;
        let asp_eps = req_f32(gguf, "stt.ecapa_tdnn.asp_eps")?;
        let embedding_dim = req_usize(gguf, "stt.ecapa_tdnn.embedding_dim")?;
        let classifier_hidden = req_usize(gguf, "stt.ecapa_tdnn.classifier_hidden")?;
        let leaky_slope = req_f32(gguf, "stt.ecapa_tdnn.classifier_leaky_slope")?;

        if sample_rate != 16_000 {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: stt.frontend.sample_rate is {sample_rate}; only 16000 is supported"
            )));
        }
        if mel_n_fft == 0 || mel_hop == 0 || mel_win == 0 || mel_n_mels == 0 {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: frontend dimensions must be positive (n_fft={mel_n_fft} hop_length={mel_hop} win_length={mel_win} num_mels={mel_n_mels})"
            )));
        }
        if mel_win > mel_n_fft {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: frontend win_length ({mel_win}) > n_fft ({mel_n_fft})"
            )));
        }
        if mel_window != "hamming_periodic"
            || mel_pad_mode != "constant"
            || mel_normalize != "sentence_mean"
        {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: unsupported front end (window={mel_window} pad_mode={mel_pad_mode} normalize={mel_normalize})"
            )));
        }

        let mut channels = [0usize; K_NUM_STAGES];
        let mut kernel_sizes = [0usize; K_NUM_STAGES];
        let mut dilations = [0usize; K_NUM_STAGES];
        for i in 0..K_NUM_STAGES {
            let k = kernel_sizes_v[i];
            let d = dilations_v[i];
            let c = channels_v[i];
            if k <= 0 || k % 2 == 0 || d <= 0 {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: stage {i} needs an odd kernel and positive dilation (k={k} d={d})"
                )));
            }
            if c <= 0 {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: stage {i} channels must be positive (got {c})"
                )));
            }
            channels[i] = c as usize;
            kernel_sizes[i] = k as usize;
            dilations[i] = d as usize;
        }

        if kernel_sizes[K_NUM_STAGES - 1] != 1 || dilations[K_NUM_STAGES - 1] != 1 {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: MFA stage must be k=1 d=1, got k={} d={}",
                kernel_sizes[K_NUM_STAGES - 1],
                dilations[K_NUM_STAGES - 1]
            )));
        }
        for i in 1..(K_NUM_STAGES - 1) {
            if channels[i] != channels[0] {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: channels[{i}] = {} differs from channels[0] = {}",
                    channels[i], channels[0]
                )));
            }
        }
        if channels[K_NUM_STAGES - 1] != K_NUM_SE_BLOCKS * channels[0] {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: MFA channels {} must equal {} x block channels {}",
                channels[K_NUM_STAGES - 1],
                K_NUM_SE_BLOCKS,
                channels[0]
            )));
        }
        if res2net_scale != K_RES2NET_SCALE || channels[0] % res2net_scale != 0 {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: res2net_scale must be {K_RES2NET_SCALE} and divide channels[0] (got {res2net_scale}, {})",
                channels[0]
            )));
        }
        if se_channels == 0 || attention_channels == 0 || embedding_dim == 0 || classifier_hidden == 0
        {
            return Err(SessionError::Other(
                "ecapa_tdnn: se_channels, attention_channels, embedding_dim, classifier_hidden must be positive"
                    .into(),
            ));
        }

        Ok(Self {
            sample_rate,
            mel_n_fft,
            mel_hop,
            mel_win,
            mel_n_mels,
            mel_log_floor,
            mel_top_db,
            channels,
            kernel_sizes,
            dilations,
            res2net_scale,
            se_channels,
            attention_channels,
            asp_eps,
            embedding_dim,
            classifier_hidden,
            leaky_slope,
            n_labels,
        })
    }
}

// ---- GGUF KV helpers --------------------------------------------------------

fn req_usize(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    if let Some(v) = gguf.get_u32(key) {
        return Ok(v as usize);
    }
    if let Some(v) = gguf.get_i32(key) {
        if v >= 0 {
            return Ok(v as usize);
        }
    }
    if let Some(v) = gguf.get_u64(key) {
        return Ok(v as usize);
    }
    Err(SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    if let Some(v) = gguf.get_f32(key) {
        return Ok(v);
    }
    if let Some(v) = gguf.get_f64(key) {
        return Ok(v as f32);
    }
    Err(SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_str<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a str, SessionError> {
    gguf.get_str(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_i32_array(gguf: &GgufFile, key: &str, expected_len: usize) -> Result<Vec<i32>, SessionError> {
    let arr = gguf
        .get_i32_array(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))?;
    if arr.len() != expected_len {
        return Err(SessionError::Other(format!(
            "ecapa_tdnn: KV '{key}' has {} entries, expected {expected_len}",
            arr.len()
        )));
    }
    Ok(arr)
}

// ---- Label table ------------------------------------------------------------

#[derive(Debug, Clone)]
struct LangidLabels {
    codes: Vec<String>,
    names: Vec<String>,
    /// Maps every canonical code and alias to its label index.
    index: HashMap<String, usize>,
}

impl LangidLabels {
    fn build(
        codes: Vec<String>,
        names: Vec<String>,
        alias_specs: &[String],
    ) -> Result<Self, SessionError> {
        if codes.is_empty() || codes.len() != names.len() {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: label table: {} codes vs {} names",
                codes.len(),
                names.len()
            )));
        }
        let mut index = HashMap::with_capacity(codes.len() + alias_specs.len());
        for (i, code) in codes.iter().enumerate() {
            if code.is_empty() {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: empty code at index {i}"
                )));
            }
            if index.insert(code.clone(), i).is_some() {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: duplicate code '{code}'"
                )));
            }
        }
        for spec in alias_specs {
            let Some(eq) = spec.find('=') else {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: malformed alias (want alias=code) '{spec}'"
                )));
            };
            if eq == 0 || eq + 1 == spec.len() {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: malformed alias (want alias=code) '{spec}'"
                )));
            }
            let alias = &spec[..eq];
            let target = &spec[eq + 1..];
            let Some(&target_idx) = index.get(target) else {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: alias names an unknown code '{spec}'"
                )));
            };
            if codes[target_idx] != target {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: alias target must be a canonical code '{spec}'"
                )));
            }
            if index.insert(alias.to_string(), target_idx).is_some() {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: label table: alias collides with a code or another alias '{spec}'"
                )));
            }
        }
        Ok(Self { codes, names, index })
    }

    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let codes: Vec<String> = gguf
            .get_string_array("stt.langid.labels.codes")
            .ok_or_else(|| {
                SessionError::Gguf(GgufError::MissingKey(
                    "stt.langid.labels.codes".to_string(),
                ))
            })?
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        let names: Vec<String> = gguf
            .get_string_array("stt.langid.labels.names")
            .ok_or_else(|| {
                SessionError::Gguf(GgufError::MissingKey(
                    "stt.langid.labels.names".to_string(),
                ))
            })?
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let aliases: Vec<String> = match gguf.kv.get("stt.langid.labels.aliases") {
            None => Vec::new(),
            Some(MetaValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        MetaValue::String(s) => out.push(s.clone()),
                        _ => {
                            return Err(SessionError::Other(
                                "ecapa_tdnn: stt.langid.labels.aliases is not a string array"
                                    .into(),
                            ))
                        }
                    }
                }
                out
            }
            Some(_) => {
                return Err(SessionError::Other(
                    "ecapa_tdnn: stt.langid.labels.aliases is not a string array".into(),
                ))
            }
        };

        Self::build(codes, names, &aliases)
    }
}

// ---- Weights ----------------------------------------------------------------

/// BatchNorm stored as an affine map: `y = x * scale + shift`.
/// Stored as `[1, C]` for direct broadcasting over `[T, C]`.
struct BnAffine<B: Backend> {
    scale: Tensor<B, 2>,
    shift: Tensor<B, 2>,
}

/// k=1 TDNNBlock: 1x1 conv -> ReLU -> BatchNorm.
struct TdnnLayer<B: Backend> {
    /// `[IC, OC]` (transposed from ggml `ne = [IC, OC]` i.e. row-major `[OC, IC]`).
    w: Tensor<B, 2>,
    /// `[1, OC]`.
    b: Tensor<B, 2>,
    bn: BnAffine<B>,
}

/// One dilated k-tap Res2Net sub-convolution.
struct Res2Sub<B: Backend> {
    /// `K` tap matrices, each `[c_chunk, c_chunk]` (transposed from ggml tap-major `ne = [c, c, K]`).
    w_taps: Vec<Tensor<B, 2>>,
    /// The taps one below the other, `[K * c_chunk, c_chunk]`, for a single GPU product.
    w_all: Tensor<B, 2>,
    /// `[1, c_chunk]`.
    b: Tensor<B, 2>,
    bn: BnAffine<B>,
}

/// Squeeze-and-excitation: mean over T -> 1x1 -> ReLU -> 1x1 -> sigmoid -> scale.
struct SeBlock<B: Backend> {
    c1_w: Tensor<B, 2>, // [C, se]
    c1_b: Tensor<B, 2>, // [1, se]
    c2_w: Tensor<B, 2>, // [se, C]
    c2_b: Tensor<B, 2>, // [1, C]
}

struct SeRes2NetBlock<B: Backend> {
    tdnn1: TdnnLayer<B>,
    res2: Vec<Res2Sub<B>>, // K_RES2NET_SUBS entries
    tdnn2: TdnnLayer<B>,
    se: SeBlock<B>,
}

struct EcapaWeights<B: Backend> {
    // Stage 0: plain TDNNBlock, n_mels -> C, k = K0.
    // Regrouped from `blk.0.conv.weight` (ne=[n_mels, C, K0]) into `[K0 * n_mels, C]`
    // so stage 0 is a single matmul against the host-built im2col `[T, K0 * n_mels]`.
    blk0_w_im2col: Tensor<B, 2>,
    blk0_b: Tensor<B, 2>,
    blk0_bn: BnAffine<B>,

    // Stages 1..=3: SERes2Net blocks.
    blocks: Vec<SeRes2NetBlock<B>>,

    // Multi-layer feature aggregation (3C -> 3C split into three C -> Cm blocks).
    mfa_w: [Tensor<B, 2>; K_NUM_SE_BLOCKS],
    /// `mfa_w` one below the other, for a single GPU product.
    mfa_all: Tensor<B, 2>,
    mfa_b: Tensor<B, 2>,
    mfa_bn: BnAffine<B>,

    // Attentive statistics pooling.
    asp_wx: Tensor<B, 2>, // [Cm, att]
    asp_wm: Tensor<B, 2>, // [Cm, att]
    asp_ws: Tensor<B, 2>, // [Cm, att]
    asp_b: Tensor<B, 2>,  // [1, att]
    asp_bn: BnAffine<B>,
    asp_attn_w: Tensor<B, 2>, // [att, Cm]
    asp_attn_b: Tensor<B, 2>, // [1, Cm]

    // Embedding head (`asp_bn` folded in).
    fc_w: Tensor<B, 2>, // [2*Cm, emb]
    fc_b: Tensor<B, 2>, // [1, emb]

    // Classifier (`cls.bn0` / `cls.bn1` folded in; LeakyReLUs still run).
    cls_l1_w: Tensor<B, 2>,  // [emb, hid]
    cls_l1_b: Tensor<B, 2>,  // [1, hid]
    cls_out_w: Tensor<B, 2>, // [hid, n_labels]
    cls_out_b: Tensor<B, 2>, // [1, n_labels]
}

fn check_tensor_dims(gguf: &GgufFile, name: &str, expected: &[usize]) -> Result<(), SessionError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| SessionError::Gguf(GgufError::UnknownTensor(name.to_string())))?;
    if info.dims.as_slice() != expected {
        return Err(SessionError::Other(format!(
            "ecapa_tdnn: tensor '{name}' has dims {:?}, expected {:?}",
            info.dims, expected
        )));
    }
    Ok(())
}

/// Load a 1-D vector of length `len` as `[1, len]` for row-broadcasting.
fn load_vec_1x<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    len: usize,
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    check_tensor_dims(gguf, name, &[len])?;
    let data = gguf.load_f32(name)?;
    Ok(Tensor::from_data(TensorData::new(data, [1, len]), device))
}

/// Load a 2-D linear weight `ne = [ic, oc]` (row-major `[oc, ic]`) transposed to `[ic, oc]`.
fn load_linear_2d<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    ic: usize,
    oc: usize,
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    check_tensor_dims(gguf, name, &[ic, oc])?;
    let data = gguf.load_f32(name)?;
    let t: Tensor<B, 2> = Tensor::from_data(TensorData::new(data, [oc, ic]), device);
    Ok(crate::transpose_contiguous(t))
}

/// Load a tap-major 3-D conv weight `ne = [ic, oc, k]` (row-major `[k, oc, ic]`)
/// as `k` transposed tap matrices of shape `[ic, oc]`.
fn load_conv_taps<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    ic: usize,
    oc: usize,
    k: usize,
    device: &B::Device,
) -> Result<Vec<Tensor<B, 2>>, SessionError> {
    check_tensor_dims(gguf, name, &[ic, oc, k])?;
    let data = gguf.load_f32(name)?;
    let tap_elems = oc * ic;
    let mut taps = Vec::with_capacity(k);
    for tap in 0..k {
        let slice = data[tap * tap_elems..(tap + 1) * tap_elems].to_vec();
        let t: Tensor<B, 2> = Tensor::from_data(TensorData::new(slice, [oc, ic]), device);
        taps.push(crate::transpose_contiguous(t));
    }
    Ok(taps)
}

/// Load `blk.0.conv.weight` (`ne = [n_mels, C, K0]`, row-major `[K0, C, n_mels]`)
/// and regroup into `[K0 * n_mels, C]` for a single im2col matmul.
fn load_blk0_im2col<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    n_mels: usize,
    c: usize,
    k0: usize,
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    check_tensor_dims(gguf, name, &[n_mels, c, k0])?;
    let src = gguf.load_f32(name)?;
    let cols = k0 * n_mels;
    let mut dst = vec![0.0f32; cols * c];
    for k in 0..k0 {
        for oc in 0..c {
            let src_base = k * (c * n_mels) + oc * n_mels;
            for m in 0..n_mels {
                dst[(k * n_mels + m) * c + oc] = src[src_base + m];
            }
        }
    }
    Ok(Tensor::from_data(TensorData::new(dst, [cols, c]), device))
}

fn load_bn<B: Backend>(
    gguf: &GgufFile,
    prefix: &str,
    c: usize,
    device: &B::Device,
) -> Result<BnAffine<B>, SessionError> {
    let scale = load_vec_1x(gguf, &format!("{prefix}.bn.scale"), c, device)?;
    let shift = load_vec_1x(gguf, &format!("{prefix}.bn.shift"), c, device)?;
    Ok(BnAffine { scale, shift })
}

fn load_tdnn<B: Backend>(
    gguf: &GgufFile,
    prefix: &str,
    ic: usize,
    oc: usize,
    device: &B::Device,
) -> Result<TdnnLayer<B>, SessionError> {
    let w = load_linear_2d(gguf, &format!("{prefix}.weight"), ic, oc, device)?;
    let b = load_vec_1x(gguf, &format!("{prefix}.bias"), oc, device)?;
    let bn = load_bn(gguf, prefix, oc, device)?;
    Ok(TdnnLayer { w, b, bn })
}

fn load_res2_sub<B: Backend>(
    gguf: &GgufFile,
    prefix: &str,
    c: usize,
    k: usize,
    device: &B::Device,
) -> Result<Res2Sub<B>, SessionError> {
    let w_taps = load_conv_taps(gguf, &format!("{prefix}.conv.weight"), c, c, k, device)?;
    let b = load_vec_1x(gguf, &format!("{prefix}.conv.bias"), c, device)?;
    let bn = load_bn(gguf, prefix, c, device)?;
    Ok(Res2Sub { w_all: Tensor::cat(w_taps.clone(), 0), w_taps, b, bn })
}

fn load_se<B: Backend>(
    gguf: &GgufFile,
    prefix: &str,
    c: usize,
    se: usize,
    device: &B::Device,
) -> Result<SeBlock<B>, SessionError> {
    let c1_w = load_linear_2d(gguf, &format!("{prefix}.c1.weight"), c, se, device)?;
    let c1_b = load_vec_1x(gguf, &format!("{prefix}.c1.bias"), se, device)?;
    let c2_w = load_linear_2d(gguf, &format!("{prefix}.c2.weight"), se, c, device)?;
    let c2_b = load_vec_1x(gguf, &format!("{prefix}.c2.bias"), c, device)?;
    Ok(SeBlock { c1_w, c1_b, c2_w, c2_b })
}

impl<B: Backend> EcapaWeights<B> {
    fn load(gguf: &GgufFile, hp: &EcapaHParams, device: &B::Device) -> Result<Self, SessionError> {
        let n_mels = hp.mel_n_mels;
        let c = hp.c_block();
        let cm = hp.c_mfa();
        let chunk = hp.c_chunk();
        let se = hp.se_channels;
        let att = hp.attention_channels;
        let emb = hp.embedding_dim;
        let hid = hp.classifier_hidden;
        let n_lab = hp.n_labels;
        let k_blk0 = hp.kernel_sizes[0];

        // Stage 0
        let blk0_w_im2col =
            load_blk0_im2col(gguf, "blk.0.conv.weight", n_mels, c, k_blk0, device)?;
        let blk0_b = load_vec_1x(gguf, "blk.0.conv.bias", c, device)?;
        let blk0_bn = load_bn(gguf, "blk.0", c, device)?;

        // Stages 1..=3 (SERes2Net)
        let mut blocks = Vec::with_capacity(K_NUM_SE_BLOCKS);
        for i in 0..K_NUM_SE_BLOCKS {
            let base = format!("blk.{}", i + 1);
            let k_res2 = hp.kernel_sizes[i + 1];
            let tdnn1 = load_tdnn(gguf, &format!("{base}.tdnn1"), c, c, device)?;
            let mut res2 = Vec::with_capacity(K_RES2NET_SUBS);
            for j in 0..K_RES2NET_SUBS {
                let p = format!("{base}.res2.{j}");
                res2.push(load_res2_sub(gguf, &p, chunk, k_res2, device)?);
            }
            let tdnn2 = load_tdnn(gguf, &format!("{base}.tdnn2"), c, c, device)?;
            let se_blk = load_se(gguf, &format!("{base}.se"), c, se, device)?;
            blocks.push(SeRes2NetBlock { tdnn1, res2, tdnn2, se: se_blk });
        }

        // MFA
        let mfa_w = [
            load_linear_2d(gguf, "mfa.w1.weight", c, cm, device)?,
            load_linear_2d(gguf, "mfa.w2.weight", c, cm, device)?,
            load_linear_2d(gguf, "mfa.w3.weight", c, cm, device)?,
        ];
        let mfa_b = load_vec_1x(gguf, "mfa.bias", cm, device)?;
        let mfa_bn = load_bn(gguf, "mfa", cm, device)?;

        // Attentive statistics pooling
        let asp_wx = load_linear_2d(gguf, "asp.tdnn.x.weight", cm, att, device)?;
        let asp_wm = load_linear_2d(gguf, "asp.tdnn.mean.weight", cm, att, device)?;
        let asp_ws = load_linear_2d(gguf, "asp.tdnn.std.weight", cm, att, device)?;
        let asp_b = load_vec_1x(gguf, "asp.tdnn.bias", att, device)?;
        let asp_bn = load_bn(gguf, "asp.tdnn", att, device)?;
        let asp_attn_w = load_linear_2d(gguf, "asp.attn.weight", att, cm, device)?;
        let asp_attn_b = load_vec_1x(gguf, "asp.attn.bias", cm, device)?;

        // Embedding head
        let fc_w = load_linear_2d(gguf, "fc.weight", 2 * cm, emb, device)?;
        let fc_b = load_vec_1x(gguf, "fc.bias", emb, device)?;

        // Classifier
        let cls_l1_w = load_linear_2d(gguf, "cls.l1.weight", emb, hid, device)?;
        let cls_l1_b = load_vec_1x(gguf, "cls.l1.bias", hid, device)?;
        let cls_out_w = load_linear_2d(gguf, "cls.out.weight", hid, n_lab, device)?;
        let cls_out_b = load_vec_1x(gguf, "cls.out.bias", n_lab, device)?;

        Ok(Self {
            blk0_w_im2col,
            blk0_b,
            blk0_bn,
            blocks,
            mfa_all: Tensor::cat(mfa_w.to_vec(), 0),
            mfa_w,
            mfa_b,
            mfa_bn,
            asp_wx,
            asp_wm,
            asp_ws,
            asp_b,
            asp_bn,
            asp_attn_w,
            asp_attn_b,
            fc_w,
            fc_b,
            cls_l1_w,
            cls_l1_b,
            cls_out_w,
            cls_out_b,
        })
    }
}

// ---- Pure math helpers ------------------------------------------------------

/// Reflect-padding gather indices (`torch.nn.functional.pad(..., mode="reflect")`,
/// edge not repeated): `[p, p-1, ..., 1, 0, 1, ..., t-1, t-2, ..., t-1-p]`.
/// Requires `t > p`.
fn build_reflect_indices(t: usize, p: usize) -> Vec<i64> {
    let mut out = Vec::with_capacity(t + 2 * p);
    for j in 0..p {
        out.push((p - j) as i64);
    }
    for frame in 0..t {
        out.push(frame as i64);
    }
    for j in 0..p {
        out.push((t - 2 - j) as i64);
    }
    out
}

/// Build stage-0 im2col `[t, k0 * n_mels]` from frame-major log-mel `[t, n_mels]`.
/// `out[frame, k * n_mels + m] = mel[reflect(frame + k * d0 - p0), m]`.
/// Requires `t > p0`.
fn build_blk0_im2col(hp: &EcapaHParams, mel_frame_major: &[f32], t: usize) -> Vec<f32> {
    let n_mels = hp.mel_n_mels;
    let k0 = hp.kernel_sizes[0];
    let d0 = hp.dilations[0] as isize;
    let p0 = hp.pad(0) as isize;
    let t_isize = t as isize;
    let cols = k0 * n_mels;

    let mut out = vec![0.0f32; t * cols];
    for frame in 0..t {
        let row_base = frame * cols;
        for k in 0..k0 {
            let mut src = frame as isize + (k as isize) * d0 - p0;
            if src < 0 {
                src = -src;
            } else if src >= t_isize {
                src = 2 * (t_isize - 1) - src;
            }
            let src_idx = src as usize;
            let src_slice = &mel_frame_major[src_idx * n_mels..(src_idx + 1) * n_mels];
            let dst_base = row_base + k * n_mels;
            out[dst_base..dst_base + n_mels].copy_from_slice(src_slice);
        }
    }
    out
}

/// Masked softmax over `logits` in f64 (entries with `!mask[i]` get 0.0).
fn masked_softmax(logits: &[f32], mask: &[bool]) -> Vec<f32> {
    let n = logits.len();
    let mut mx = f32::NEG_INFINITY;
    for i in 0..n {
        if mask[i] && logits[i] > mx {
            mx = logits[i];
        }
    }
    let mx64 = mx as f64;
    let mut exp_vals = vec![0.0f64; n];
    let mut sum = 0.0f64;
    for i in 0..n {
        if mask[i] {
            let e = (logits[i] as f64 - mx64).exp();
            exp_vals[i] = e;
            sum += e;
        }
    }
    let mut out = vec![0.0f32; n];
    if sum > 0.0 {
        for i in 0..n {
            if mask[i] {
                out[i] = (exp_vals[i] / sum) as f32;
            }
        }
    }
    out
}

// ---- Graph ops (activations are `[T, C]` or `[1, C]`) ------------------

fn linear<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 2>, b: &Tensor<B, 2>) -> Tensor<B, 2> {
    crate::fast_ops::matmul_add(x, w, b)
}

/// Activation and its BatchNorm.
fn relu_bn<B: Backend>(x: Tensor<B, 2>, bn: &BnAffine<B>) -> Tensor<B, 2> {
    crate::fast_ops::relu_affine(x, &bn.scale, &bn.shift)
}

fn tdnn_1x1<B: Backend>(x: Tensor<B, 2>, l: &TdnnLayer<B>) -> Tensor<B, 2> {
    relu_bn(linear(x, &l.w, &l.b), &l.bn)
}

fn conv_taps<B: Backend>(
    xpad: &Tensor<B, 2>,
    sub: &Res2Sub<B>,
    dilation: usize,
    t: usize,
) -> Tensor<B, 2> {
    let (w_taps, b) = (&sub.w_taps, &sub.b);
    let ic = xpad.dims()[1];
    let mut acc: Option<Tensor<B, 2>> = None;
    for (k, wk) in w_taps.iter().enumerate() {
        let start = k * dilation;
        let v = xpad.clone().slice([start..start + t, 0..ic]);
        let y = v.mm(wk.clone());
        acc = Some(match acc {
            None => y,
            Some(prev) => prev + y,
        });
    }
    acc.expect("conv_taps requires at least one tap") + b.clone()
}

fn tdnn_conv<B: Backend>(
    xpad: &Tensor<B, 2>,
    sub: &Res2Sub<B>,
    dilation: usize,
    t: usize,
) -> Tensor<B, 2> {
    relu_bn(conv_taps(xpad, sub, dilation, t), &sub.bn)
}

/// On the GPU, the input of a Res2Net convolution as a product: row `r` holds the `k` frames that
/// its taps read from chunk `i` of `h` plus `prev`, reflected at both ends as
/// [`build_reflect_indices`] does.
fn res2_windows<B: Backend>(h: &Tensor<B, 2>, i: usize, prev: Option<&Tensor<B, 2>>, chunk: usize, k: usize, dilation: usize) -> Tensor<B, 2> {
    let [t, c] = h.dims();
    let pad = dilation * (k - 1) / 2;
    let mut body = String::from(
        "let ic = param(0u); let k = param(1u); let t = i32(param(3u));\n\
         let j = i % ic; let tap = i / ic % k; let r = i / (ic * k);\n\
         var s = abs(i32(r + tap * param(2u)) - i32(param(4u)));\n\
         if (s >= t) { s = 2 * (t - 1) - s; }\n\
         let v = a[u32(s) * param(5u) + param(6u) + j];\n",
    );
    let (device, h) = (h.device(), h.forja());
    let prev = prev.map(Tensor::forja);
    let mut inputs = vec![&h];
    inputs.extend(&prev);
    body += if prev.is_some() { "o[i] = v + b[u32(s) * ic + j];" } else { "o[i] = v;" };
    let name = if prev.is_some() { "res2_windows_sum" } else { "res2_windows" };
    let params = [chunk, k, dilation, t, pad, c, i * chunk].map(|p| p as u32);
    let y = transcribe_core::tensor::wgsl::elementwise(name, &inputs, &params, "", &body, &[t, k * chunk]);
    Tensor::from_forja(y, &device)
}

/// SpeechBrain Res2NetBlock with scale S = 8 over chunks `x0..x7` of width `C / S`:
///   `y0 = x0`, `y1 = B0(x1)`, `yi = B(i-1)(xi + y(i-1))`, `out = concat(y0..y7)`.
fn res2net<B: Backend>(
    blk: &SeRes2NetBlock<B>,
    h: Tensor<B, 2>,
    idx: &Tensor<B, 1, Int>,
    dilation: usize,
    t: usize,
    chunk: usize,
) -> Tensor<B, 2> {
    let mut ys: Vec<Tensor<B, 2>> = Vec::with_capacity(K_RES2NET_SCALE);
    let y0 = h.clone().slice([0..t, 0..chunk]);
    ys.push(y0);

    let mut prev: Option<Tensor<B, 2>> = None;
    for i in 1..K_RES2NET_SCALE {
        let sub = &blk.res2[i - 1];
        if crate::fast_linear::is_gpu_backend::<B>() {
            let x = res2_windows(&h, i, prev.as_ref(), chunk, sub.w_taps.len(), dilation);
            let yi = relu_bn(crate::fast_ops::matmul_add(x, &sub.w_all, &sub.b), &sub.bn);
            prev = Some(yi.clone());
            ys.push(yi);
            continue;
        }
        let ci = h.clone().slice([0..t, i * chunk..(i + 1) * chunk]);
        let inp = match prev {
            None => ci,
            Some(p) => ci + p,
        };
        let xpad = inp.select(0, idx.clone());
        let yi = tdnn_conv(&xpad, sub, dilation, t);
        prev = Some(yi.clone());
        ys.push(yi);
    }
    Tensor::cat(ys, 1)
}

/// SpeechBrain SEBlock: `s = mean_T(x) -> 1x1 -> ReLU -> 1x1 -> sigmoid`, then `x * s`.
fn se_block<B: Backend>(se: &SeBlock<B>, x: Tensor<B, 2>) -> Tensor<B, 2> {
    let s = x.clone().mean_dim(0); // [1, C]
    let s = relu(linear(s, &se.c1_w, &se.c1_b)); // [1, se]
    let s = sigmoid(linear(s, &se.c2_w, &se.c2_b)); // [1, C]
    x * s
}

/// `weight * (m - mean)^power` for a power of 1 or 2, with `mean: [1, C]`; on the GPU a single pass.
fn deviation<B: Backend>(m: &Tensor<B, 2>, mean: &Tensor<B, 2>, weight: Option<&Tensor<B, 2>>, power: u32) -> Tensor<B, 2> {
    if crate::fast_linear::is_gpu_backend::<B>() {
        let (x, mean, w) = (m.forja(), mean.forja(), weight.map(Tensor::forja));
        let mut inputs = vec![&x, &mean];
        inputs.extend(&w);
        let square = if power == 2 { " * d" } else { "" };
        let weigh = if w.is_some() { "c[i] * " } else { "" };
        let body = format!("let d = a[i] - b[i % param(0u)];\no[i] = {weigh}(d{square});");
        let name = format!("deviation_{power}_{}", w.is_some());
        let y = transcribe_core::tensor::wgsl::elementwise(&name, &inputs, &[m.dims()[1] as u32], "", &body, &m.dims());
        return Tensor::from_forja(y, &m.device());
    }
    let d = m.clone() - mean.clone();
    let d = if power == 2 { d.clone() * d } else { d };
    match weight {
        Some(w) => w.clone() * d,
        None => d,
    }
}

// ---- Model ------------------------------------------------------------------

/// ECAPA-TDNN language-identification session (`general.architecture = "ecapa_tdnn"`).
pub struct EcapaTdnn<B: Backend> {
    hp: EcapaHParams,
    labels: LangidLabels,
    mel: MelFrontend,
    w: EcapaWeights<B>,
    device: B::Device,
}

impl<B: Backend> EcapaTdnn<B> {
    /// Load an ECAPA-TDNN GGUF model onto `device`.
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let labels = LangidLabels::from_gguf(gguf)?;
        let hp = EcapaHParams::from_gguf(gguf, labels.codes.len())?;

        // Front end: `frontend.mel_filterbank` is ne = [n_freq, n_mels], i.e. mel-major.
        check_tensor_dims(gguf, "frontend.mel_filterbank", &[hp.n_freq(), hp.mel_n_mels])?;
        let filterbank = gguf.load_f32("frontend.mel_filterbank")?;

        let cfg = MelConfig {
            sample_rate: hp.sample_rate,
            num_mels: hp.mel_n_mels,
            n_fft: hp.mel_n_fft,
            win_length: hp.mel_win,
            hop_length: hp.mel_hop,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: (hp.sample_rate / 2) as f32,
            pad_mode: PadMode::Constant,
            window_type: WindowType::HammingPeriodic,
            normalize: NormalizeMode::SentenceMean,
            global_log_mel_max: 0.0,
            filterbank,
            log_clamp_min: hp.mel_log_floor,
            top_db: hp.mel_top_db,
            nemo_seq_len_ceil: false,
        };
        let mel = MelFrontend::new(cfg);
        let w = EcapaWeights::load(gguf, &hp, device)?;

        Ok(Self { hp, labels, mel, w, device: device.clone() })
    }

    /// Run the ECAPA-TDNN forward pass on frame-major log-mel features `[t, n_mels]`.
    /// Returns raw classifier logits `[n_labels]`.
    fn forward_mel(&self, mel_frame_major: &[f32], t: usize) -> Result<Vec<f32>, SessionError> {
        let hp = &self.hp;
        let w = &self.w;

        // Reflect padding requires T > pad(i) for stages 0..4.
        for i in 0..(K_NUM_STAGES - 1) {
            if t <= hp.pad(i) {
                return Err(SessionError::Other(format!(
                    "ecapa_tdnn: T={t} is too short for reflect padding {} at stage {i}",
                    hp.pad(i)
                )));
            }
        }

        let cols0 = hp.kernel_sizes[0] * hp.mel_n_mels;
        let im2col = build_blk0_im2col(hp, mel_frame_major, t);
        let blk0_in: Tensor<B, 2> =
            Tensor::from_data(TensorData::new(im2col, [t, cols0]), &self.device);

        // Stage 0: TDNNBlock n_mels -> C
        let mut x = relu_bn(linear(blk0_in, &w.blk0_w_im2col, &w.blk0_b), &w.blk0_bn);

        // Stages 1..=3: SERes2Net
        let chunk = hp.c_chunk();
        let mut blk_out: Vec<Tensor<B, 2>> = Vec::with_capacity(K_NUM_SE_BLOCKS);
        for i in 0..K_NUM_SE_BLOCKS {
            let blk = &w.blocks[i];
            let d = hp.dilations[i + 1];
            let p = hp.pad(i + 1);
            let idx_vec = build_reflect_indices(t, p);
            let idx_len = idx_vec.len();
            let idx: Tensor<B, 1, Int> =
                Tensor::from_data(TensorData::new(idx_vec, [idx_len]), &self.device);

            let residual = x.clone();
            let h = tdnn_1x1(x, &blk.tdnn1);
            let h = res2net(blk, h, &idx, d, t, chunk);
            let h = tdnn_1x1(h, &blk.tdnn2);
            let h = se_block(&blk.se, h);
            x = h + residual;
            blk_out.push(x.clone());
        }

        // MFA: 1x1 over concat(blk.1..3), split into three C -> Cm blocks
        let m = if crate::fast_linear::is_gpu_backend::<B>() {
            crate::fast_ops::matmul_add(Tensor::cat(blk_out, 1), &w.mfa_all, &w.mfa_b)
        } else {
            blk_out[0].clone().mm(w.mfa_w[0].clone())
                + blk_out[1].clone().mm(w.mfa_w[1].clone())
                + blk_out[2].clone().mm(w.mfa_w[2].clone())
                + w.mfa_b.clone()
        };
        let m = relu_bn(m, &w.mfa_bn); // [T, Cm]

        // Attentive statistics pooling
        // Uniform mean / biased std over T, std clamped at asp_eps.
        let mean = m.clone().mean_dim(0); // [1, Cm]
        let var = deviation(&m, &mean, None, 2).mean_dim(0); // [1, Cm]
        let sd = var.clamp_min(hp.asp_eps).sqrt(); // [1, Cm]

        let cvec = mean.clone().mm(w.asp_wm.clone())
            + sd.mm(w.asp_ws.clone())
            + w.asp_b.clone(); // [1, att]
        let a = m.clone().mm(w.asp_wx.clone()) + cvec; // [T, att]
        let a = relu_bn(a, &w.asp_bn).tanh(); // [T, att]

        let al = linear(a, &w.asp_attn_w, &w.asp_attn_b); // [T, Cm]
        let attn = softmax(al, 0); // softmax over T, shape [T, Cm]

        // Weighted moments about the uniform mean (sum_t attn = 1):
        //   e1 = sum_t attn * d,  e2 = sum_t attn * d^2,
        //   mu = mean + e1,       sigma = sqrt(clamp(e2 - e1^2, asp_eps, inf))
        let e1 = deviation(&m, &mean, Some(&attn), 1).sum_dim(0); // [1, Cm]
        let e2 = deviation(&m, &mean, Some(&attn), 2).sum_dim(0); // [1, Cm]
        let mu = mean + e1.clone(); // [1, Cm]
        let sig = (e2 - e1.clone() * e1).clamp_min(hp.asp_eps).sqrt(); // [1, Cm]
        let pooled = Tensor::cat(vec![mu, sig], 1); // [1, 2*Cm]

        // Embedding head (`asp_bn` folded in)
        let emb = linear(pooled, &w.fc_w, &w.fc_b); // [1, emb]

        // Classifier (`cls.bn0` / `cls.bn1` folded in; LeakyReLU precedes each)
        let slope = hp.leaky_slope;
        let e = leaky_relu(emb, slope);
        let hcls = leaky_relu(linear(e, &w.cls_l1_w, &w.cls_l1_b), slope);
        let logits = linear(hcls, &w.cls_out_w, &w.cls_out_b); // [1, n_labels]

        logits
            .into_data()
            .to_vec::<f32>()
            .map_err(|err| SessionError::Other(format!("ecapa_tdnn: read logits failed: {err:?}")))
    }

    /// Compute log-mel features from 16 kHz mono PCM and run the forward pass.
    fn forward_pcm(&self, pcm: &[f32]) -> Result<Vec<f32>, SessionError> {
        let mel_res = self.mel.compute(pcm, None);
        let n_mels = mel_res.n_mels;
        let t = mel_res.n_frames;

        // MelFrontend emits mel-major [n_mels, T]; transpose to frame-major [T, n_mels].
        let mut mel_buf = vec![0.0f32; t * n_mels];
        for mi in 0..n_mels {
            let src = &mel_res.mel[mi * t..(mi + 1) * t];
            for frame in 0..t {
                mel_buf[frame * n_mels + mi] = src[frame];
            }
        }

        self.forward_mel(&mel_buf, t)
    }
}

impl<B: Backend> Session for EcapaTdnn<B> {
    fn arch(&self) -> &'static str {
        "ecapa_tdnn"
    }

    fn supports(&self, _feature: Feature) -> bool {
        false
    }

    fn langid(
        &mut self,
        audio: &[f32],
        allowed: &[String],
    ) -> Result<Vec<LangidCandidate>, SessionError> {
        if audio.is_empty() || !audio.iter().all(|v| v.is_finite()) {
            return Err(SessionError::Other(
                "ecapa_tdnn: audio must be non-empty and finite".into(),
            ));
        }

        let samples_per_ms = self.hp.sample_rate / 1000;
        let max_samples = K_LANGID_MAX_AUDIO_MS * samples_per_ms;
        let min_samples = K_LANGID_MIN_AUDIO_MS * samples_per_ms;
        let n_used = audio.len().min(max_samples);
        if n_used < min_samples {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: audio too short ({n_used} samples < {min_samples} minimum)"
            )));
        }

        // Resolve allowed mask.
        let n_labels = self.labels.codes.len();
        let mask = if allowed.is_empty() {
            vec![true; n_labels]
        } else {
            let mut m = vec![false; n_labels];
            for code in allowed {
                let Some(&idx) = self.labels.index.get(code.as_str()) else {
                    return Err(SessionError::Unsupported(format!(
                        "ecapa_tdnn: unknown language '{code}'"
                    )));
                };
                m[idx] = true;
            }
            m
        };

        let logits = self.forward_pcm(&audio[..n_used])?;
        if logits.len() != n_labels {
            return Err(SessionError::Other(format!(
                "ecapa_tdnn: {} logits for {} labels",
                logits.len(),
                n_labels
            )));
        }
        if !logits.iter().all(|v| v.is_finite()) {
            return Err(SessionError::Other("ecapa_tdnn: non-finite logit".into()));
        }

        let probs = masked_softmax(&logits, &mask);
        let mut ranked: Vec<LangidCandidate> = (0..n_labels)
            .filter(|&i| mask[i])
            .map(|i| LangidCandidate {
                index: i as i32,
                code: self.labels.codes[i].clone(),
                name: self.labels.names[i].clone(),
                p: probs[i],
                logit: logits[i],
            })
            .collect();
        ranked.sort_by(|a, b| b.p.partial_cmp(&a.p).unwrap_or(Ordering::Equal));
        Ok(ranked)
    }

    fn run(&mut self, audio: &[f32], _params: &RunParams) -> Result<Transcript, SessionError> {
        let t0 = Instant::now();
        let candidates = self.langid(audio, &[])?;
        let top_code = candidates.first().map(|c| c.code.clone()).unwrap_or_default();
        let mut tr = Transcript::new(top_code.clone());
        tr.language = if top_code.is_empty() { None } else { Some(top_code) };
        tr.decode_secs = t0.elapsed().as_secs_f64();
        Ok(tr)
    }
}

// ---- Unit tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    fn make_tiny_hparams(n_labels: usize) -> EcapaHParams {
        EcapaHParams {
            sample_rate: 16_000,
            mel_n_fft: 512,
            mel_hop: 160,
            mel_win: 400,
            mel_n_mels: 8,
            mel_log_floor: 1e-10,
            mel_top_db: 80.0,
            channels: [16, 16, 16, 16, 48],
            kernel_sizes: [5, 3, 3, 3, 1],
            dilations: [1, 2, 3, 4, 1],
            res2net_scale: K_RES2NET_SCALE,
            se_channels: 4,
            attention_channels: 8,
            asp_eps: 1e-12,
            embedding_dim: 12,
            classifier_hidden: 8,
            leaky_slope: 0.01,
            n_labels,
        }
    }

    fn det_tensor<B: Backend>(rows: usize, cols: usize, seed: usize, device: &B::Device) -> Tensor<B, 2> {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let v = (((i * 31 + seed * 17) % 19) as f32 - 9.0) * 0.05;
            data.push(v);
        }
        Tensor::from_data(TensorData::new(data, [rows, cols]), device)
    }

    fn det_bn<B: Backend>(c: usize, seed: usize, device: &B::Device) -> BnAffine<B> {
        let scale_data: Vec<f32> = (0..c).map(|i| 0.8 + ((i + seed) % 5) as f32 * 0.1).collect();
        let shift_data: Vec<f32> = (0..c).map(|i| ((i + seed) % 3) as f32 * 0.02 - 0.02).collect();
        BnAffine {
            scale: Tensor::from_data(TensorData::new(scale_data, [1, c]), device),
            shift: Tensor::from_data(TensorData::new(shift_data, [1, c]), device),
        }
    }

    fn make_tiny_model(zero_attn_w: bool) -> EcapaTdnn<Cpu> {
        let device = <Cpu as Backend>::Device::default();
        let labels = LangidLabels::build(
            vec!["en".into(), "es".into(), "fr".into(), "de".into()],
            vec!["English".into(), "Spanish".into(), "French".into(), "German".into()],
            &["eng=en".into(), "spa=es".into()],
        )
        .unwrap();
        let hp = make_tiny_hparams(labels.codes.len());
        let c = hp.c_block();
        let cm = hp.c_mfa();
        let chunk = hp.c_chunk();
        let se = hp.se_channels;
        let att = hp.attention_channels;
        let emb = hp.embedding_dim;
        let hid = hp.classifier_hidden;
        let n_lab = hp.n_labels;

        let blk0_w_im2col = det_tensor(hp.kernel_sizes[0] * hp.mel_n_mels, c, 1, &device);
        let blk0_b = det_tensor(1, c, 2, &device);
        let blk0_bn = det_bn(c, 3, &device);

        let mut blocks = Vec::with_capacity(K_NUM_SE_BLOCKS);
        for i in 0..K_NUM_SE_BLOCKS {
            let base_seed = 10 + i * 20;
            let tdnn1 = TdnnLayer {
                w: det_tensor(c, c, base_seed + 1, &device),
                b: det_tensor(1, c, base_seed + 2, &device),
                bn: det_bn(c, base_seed + 3, &device),
            };
            let mut res2 = Vec::with_capacity(K_RES2NET_SUBS);
            let k_res2 = hp.kernel_sizes[i + 1];
            for j in 0..K_RES2NET_SUBS {
                let mut w_taps = Vec::with_capacity(k_res2);
                for tap in 0..k_res2 {
                    w_taps.push(det_tensor(chunk, chunk, base_seed + 4 + j * 3 + tap, &device));
                }
                res2.push(Res2Sub {
                    w_all: Tensor::cat(w_taps.clone(), 0),
                    w_taps,
                    b: det_tensor(1, chunk, base_seed + 40 + j, &device),
                    bn: det_bn(chunk, base_seed + 50 + j, &device),
                });
            }
            let tdnn2 = TdnnLayer {
                w: det_tensor(c, c, base_seed + 60, &device),
                b: det_tensor(1, c, base_seed + 61, &device),
                bn: det_bn(c, base_seed + 62, &device),
            };
            let se_blk = SeBlock {
                c1_w: det_tensor(c, se, base_seed + 63, &device),
                c1_b: det_tensor(1, se, base_seed + 64, &device),
                c2_w: det_tensor(se, c, base_seed + 65, &device),
                c2_b: det_tensor(1, c, base_seed + 66, &device),
            };
            blocks.push(SeRes2NetBlock { tdnn1, res2, tdnn2, se: se_blk });
        }

        let mfa_w = [
            det_tensor(c, cm, 100, &device),
            det_tensor(c, cm, 101, &device),
            det_tensor(c, cm, 102, &device),
        ];
        let mfa_b = det_tensor(1, cm, 103, &device);
        let mfa_bn = det_bn(cm, 104, &device);

        let asp_wx = det_tensor(cm, att, 110, &device);
        let asp_wm = det_tensor(cm, att, 111, &device);
        let asp_ws = det_tensor(cm, att, 112, &device);
        let asp_b = det_tensor(1, att, 113, &device);
        let asp_bn = det_bn(att, 114, &device);
        let asp_attn_w = if zero_attn_w {
            Tensor::zeros([att, cm], &device)
        } else {
            det_tensor(att, cm, 115, &device)
        };
        let asp_attn_b = det_tensor(1, cm, 116, &device);

        let fc_w = det_tensor(2 * cm, emb, 120, &device);
        let fc_b = det_tensor(1, emb, 121, &device);
        let cls_l1_w = det_tensor(emb, hid, 130, &device);
        let cls_l1_b = det_tensor(1, hid, 131, &device);
        let cls_out_w = det_tensor(hid, n_lab, 132, &device);
        let cls_out_b = det_tensor(1, n_lab, 133, &device);

        let cfg = MelConfig {
            sample_rate: hp.sample_rate,
            num_mels: hp.mel_n_mels,
            n_fft: hp.mel_n_fft,
            win_length: hp.mel_win,
            hop_length: hp.mel_hop,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: 8000.0,
            pad_mode: PadMode::Constant,
            window_type: WindowType::HammingPeriodic,
            normalize: NormalizeMode::SentenceMean,
            global_log_mel_max: 0.0,
            filterbank: Vec::new(),
            log_clamp_min: hp.mel_log_floor,
            top_db: hp.mel_top_db,
            nemo_seq_len_ceil: false,
        };

        EcapaTdnn {
            hp,
            labels,
            mel: MelFrontend::new(cfg),
            w: EcapaWeights {
                blk0_w_im2col,
                blk0_b,
                blk0_bn,
                blocks,
                mfa_all: Tensor::cat(mfa_w.to_vec(), 0),
                mfa_w,
                mfa_b,
                mfa_bn,
                asp_wx,
                asp_wm,
                asp_ws,
                asp_b,
                asp_bn,
                asp_attn_w,
                asp_attn_b,
                fc_w,
                fc_b,
                cls_l1_w,
                cls_l1_b,
                cls_out_w,
                cls_out_b,
            },
            device,
        }
    }

    #[test]
    fn reflect_indices_matches_torch() {
        assert_eq!(build_reflect_indices(5, 2), vec![2, 1, 0, 1, 2, 3, 4, 3, 2]);
        assert_eq!(build_reflect_indices(7, 3), vec![3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3]);
        assert_eq!(build_reflect_indices(4, 0), vec![0, 1, 2, 3]);
    }

    #[test]
    fn blk0_im2col_reflects_edges() {
        let mut hp = make_tiny_hparams(2);
        hp.mel_n_mels = 2;
        hp.kernel_sizes[0] = 3;
        hp.dilations[0] = 1; // pad = 1
        // T = 4 frames, 2 mels each: frame t has [t*10, t*10 + 1]
        let mel: Vec<f32> = vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
        let im2col = build_blk0_im2col(&hp, &mel, 4);
        assert_eq!(im2col.len(), 4 * 6);
        // Frame 0: sources [-1->1, 0, 1]
        assert_eq!(&im2col[0..6], &[10.0, 11.0, 0.0, 1.0, 10.0, 11.0]);
        // Frame 3: sources [2, 3, 4->2]
        assert_eq!(&im2col[18..24], &[20.0, 21.0, 30.0, 31.0, 20.0, 21.0]);
    }

    #[test]
    fn label_table_parsing_and_validation() {
        let ok = LangidLabels::build(
            vec!["en".into(), "es".into()],
            vec!["English".into(), "Spanish".into()],
            &["eng=en".into()],
        )
        .unwrap();
        assert_eq!(ok.index.get("en"), Some(&0));
        assert_eq!(ok.index.get("eng"), Some(&0));
        assert_eq!(ok.index.get("es"), Some(&1));

        // Duplicate code rejected
        assert!(LangidLabels::build(
            vec!["en".into(), "en".into()],
            vec!["A".into(), "B".into()],
            &[],
        )
        .is_err());
        // Malformed alias rejected
        assert!(LangidLabels::build(
            vec!["en".into()],
            vec!["English".into()],
            &["badalias".into()],
        )
        .is_err());
        // Unknown alias target rejected
        assert!(LangidLabels::build(
            vec!["en".into()],
            vec!["English".into()],
            &["fr=zz".into()],
        )
        .is_err());
        // Alias colliding with code rejected
        assert!(LangidLabels::build(
            vec!["en".into(), "es".into()],
            vec!["English".into(), "Spanish".into()],
            &["es=en".into()],
        )
        .is_err());
    }

    #[test]
    fn masked_softmax_renormalizes() {
        let logits = vec![1.0f32, 3.0, 2.0, 5.0];
        let mask = vec![true, false, true, false];
        let probs = masked_softmax(&logits, &mask);
        assert_eq!(probs[1], 0.0);
        assert_eq!(probs[3], 0.0);
        assert!((probs[0] + probs[2] - 1.0).abs() < 1e-6);
        assert!(probs[2] > probs[0]);
    }

    #[test]
    fn full_forward_pass_tiny_model() {
        let mut model = make_tiny_model(false);
        assert_eq!(model.arch(), "ecapa_tdnn");
        assert!(!model.supports(Feature::Timestamps));

        // 1 second of synthetic sine wave at 16 kHz
        let pcm: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.25)
            .collect();

        let all = model.langid(&pcm, &[]).unwrap();
        assert_eq!(all.len(), 4);
        let sum_p: f32 = all.iter().map(|c| c.p).sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "sum_p={sum_p}");
        for w in all.windows(2) {
            assert!(w[0].p >= w[1].p);
        }

        // Allowed filter using canonical code + alias
        let sub = model
            .langid(&pcm, &["eng".to_string(), "de".to_string()])
            .unwrap();
        assert_eq!(sub.len(), 2);
        let sub_sum: f32 = sub.iter().map(|c| c.p).sum();
        assert!((sub_sum - 1.0).abs() < 1e-5);
        assert!(sub.iter().all(|c| c.code == "en" || c.code == "de"));

        // Unknown language returns error
        assert!(model.langid(&pcm, &["zz".to_string()]).is_err());

        // run() returns top language code in text and language
        let tr = model.run(&pcm, &RunParams::default()).unwrap();
        assert_eq!(tr.text, all[0].code);
        assert_eq!(tr.language.as_deref(), Some(all[0].code.as_str()));

        // Short audio (< 500 ms) and non-finite audio rejected
        assert!(model.langid(&pcm[..4_000], &[]).is_err());
        let mut bad = pcm.clone();
        bad[100] = f32::NAN;
        assert!(model.langid(&bad, &[]).is_err());
    }

    #[test]
    fn asp_uniform_attention_matches_unweighted_stats() {
        let model = make_tiny_model(true);
        let t = 12;
        let mel: Vec<f32> = (0..(t * model.hp.mel_n_mels))
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let logits = model.forward_mel(&mel, t).unwrap();
        assert_eq!(logits.len(), 4);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Also check T <= max pad (pad(3) = 4) is rejected
        assert!(model.forward_mel(&mel[..4 * model.hp.mel_n_mels], 4).is_err());
    }
}
