//! Inworld SAVA family (VAD + Turn detection) — pure Rust + burn 0.18 port
//! of `transcribe.cpp/src/arch/sava/`.
//!
//! Architecture per 640-sample (40 ms @ 16 kHz) frame:
//! - Causal log-mel frontend (4 periodic Hann windows of 400 @ hop 160, fp64 FFT)
//!   + log RMS energy.
//! - Mixer: `rms(W [row_{t-1} | row_t])`.
//! - Trunk: sequence of Mamba-2 SSM blocks and sliding-window GQA attention
//!   blocks (each with pre-norm + SwiGLU FFN), followed by final RMSNorm.
//! - VAD head: down-proj, sliding-window attention, SwiGLU FFN, RMSNorm,
//!   on-time + lookahead readouts.
//! - Turn head: `[rms(trunk) | embed(sigmoid(prev_on_time_logit))]` -> down-proj,
//!   sliding-window attention, SwiGLU FFN, RMSNorm, multi-horizon readout.

use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use transcribe_core::gguf::GgufFile;
use transcribe_core::session::{
    stamp_result, Feature, RunParams, Segment, Session, SessionError, Transcript,
};

const MAX_DIM: usize = 1 << 16;

#[derive(Debug, Clone)]
struct AttnHParams {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window: usize,
    rope_theta: f32,
    xsa: bool,
    xsa_alpha: f32,
}

#[derive(Debug, Clone)]
pub struct SavaHParams {
    pub sample_rate: usize,
    pub frame_samples: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub n_mels: usize,
    pub context_samples: usize,
    pub mel_floor: f32,
    pub log_energy_floor: f32,

    pub hidden: usize,
    pub ffn: usize,
    pub rms_eps: f32,
    pub layer_is_ssm: Vec<bool>,
    pub mixer_context_frames: usize,

    pub ssm_expand: usize,
    pub ssm_head_dim: usize,
    pub ssm_state: usize,
    pub ssm_groups: usize,
    pub ssm_conv_kernel: usize,

    attn: AttnHParams,

    pub vad_hidden: usize,
    pub vad_ffn: usize,
    vad_attn: AttnHParams,
    pub turn_hidden: usize,
    pub turn_ffn: usize,
    turn_attn: AttnHParams,

    pub n_horizons: usize,
    pub vad_embed: usize,
    pub lookahead_frames: usize,
    pub no_speech_logit: f32,
    pub threshold: f64,

    pub hops_per_frame: usize,
    pub n_bins: usize,
    pub mel_width: usize,
    pub row_width: usize,
    pub ssm_inner: usize,
    pub ssm_heads: usize,
    pub ssm_conv_dim: usize,
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize, SessionError> {
    gguf.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| SessionError::Other(format!("sava: missing u32 KV '{key}'")))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, SessionError> {
    gguf.get_f32(key)
        .ok_or_else(|| SessionError::Other(format!("sava: missing f32 KV '{key}'")))
}

fn req_bool(gguf: &GgufFile, key: &str) -> Result<bool, SessionError> {
    gguf.get_bool(key)
        .ok_or_else(|| SessionError::Other(format!("sava: missing bool KV '{key}'")))
}

fn read_attn(gguf: &GgufFile, prefix: &str) -> Result<AttnHParams, SessionError> {
    let a = AttnHParams {
        n_heads: req_u32(gguf, &format!("{prefix}.num_heads"))?,
        n_kv_heads: req_u32(gguf, &format!("{prefix}.num_kv_heads"))?,
        head_dim: req_u32(gguf, &format!("{prefix}.head_dim"))?,
        window: req_u32(gguf, &format!("{prefix}.sliding_window"))?,
        rope_theta: req_f32(gguf, &format!("{prefix}.rope_theta"))?,
        xsa: req_bool(gguf, &format!("{prefix}.xsa"))?,
        xsa_alpha: req_f32(gguf, &format!("{prefix}.xsa_alpha"))?,
    };
    if a.n_heads == 0
        || a.n_kv_heads == 0
        || a.n_heads % a.n_kv_heads != 0
        || a.head_dim == 0
        || a.head_dim % 2 != 0
        || a.head_dim > MAX_DIM
        || a.n_heads > MAX_DIM
        || a.window == 0
        || a.window > MAX_DIM
        || !a.xsa_alpha.is_finite()
        || (a.n_heads + 2 * a.n_kv_heads) * a.head_dim > MAX_DIM
    {
        return Err(SessionError::Other(format!("sava: invalid attention hparams for '{prefix}'")));
    }
    Ok(a)
}

fn read_hparams(gguf: &GgufFile) -> Result<SavaHParams, SessionError> {
    let sample_rate = req_u32(gguf, "stt.frontend.sample_rate")?;
    let n_fft = req_u32(gguf, "stt.frontend.n_fft")?;
    let hop = req_u32(gguf, "stt.frontend.hop_length")?;
    let n_mels = req_u32(gguf, "stt.frontend.num_mels")?;
    let frame_samples = req_u32(gguf, "stt.sava.frame_samples")?;
    let context_samples = req_u32(gguf, "stt.sava.context_samples")?;
    let mel_floor = req_f32(gguf, "stt.sava.mel_floor")?;
    let log_energy_floor = req_f32(gguf, "stt.sava.log_energy_floor")?;

    let hidden = req_u32(gguf, "stt.sava.hidden_size")?;
    let ffn = req_u32(gguf, "stt.sava.ffn_size")?;
    let rms_eps = req_f32(gguf, "stt.sava.rms_eps")?;
    let mixer_context_frames = req_u32(gguf, "stt.sava.mixer_context_frames")?;

    let layers = gguf
        .get_string_array("stt.sava.layers")
        .ok_or_else(|| SessionError::Other("sava: missing stt.sava.layers".into()))?;
    if layers.is_empty() || layers.len() > 64 {
        return Err(SessionError::Other("sava: invalid stt.sava.layers length".into()));
    }
    let mut layer_is_ssm = Vec::with_capacity(layers.len());
    for kind in layers {
        match kind {
            "mamba" => layer_is_ssm.push(true),
            "attention" => layer_is_ssm.push(false),
            other => {
                return Err(SessionError::Other(format!("sava: unknown trunk layer kind '{other}'")));
            }
        }
    }

    let ssm_expand = req_u32(gguf, "stt.sava.mamba.expand")?;
    let ssm_head_dim = req_u32(gguf, "stt.sava.mamba.head_dim")?;
    let ssm_state = req_u32(gguf, "stt.sava.mamba.state_size")?;
    let ssm_groups = req_u32(gguf, "stt.sava.mamba.num_groups")?;
    let ssm_conv_kernel = req_u32(gguf, "stt.sava.mamba.conv_kernel")?;
    let attn = read_attn(gguf, "stt.sava.attention")?;

    let vad_hidden = req_u32(gguf, "stt.sava.vad_branch.hidden_size")?;
    let vad_ffn = req_u32(gguf, "stt.sava.vad_branch.ffn_size")?;
    let vad_attn = read_attn(gguf, "stt.sava.vad_branch.attention")?;
    let turn_hidden = req_u32(gguf, "stt.sava.turn_branch.hidden_size")?;
    let turn_ffn = req_u32(gguf, "stt.sava.turn_branch.ffn_size")?;
    let turn_attn = read_attn(gguf, "stt.sava.turn_branch.attention")?;

    let horizons = gguf
        .get_i32_array("stt.sava.turn_horizons")
        .ok_or_else(|| SessionError::Other("sava: missing stt.sava.turn_horizons".into()))?;
    if horizons.is_empty() || horizons.len() > 64 || horizons[0] != 0 {
        return Err(SessionError::Other("sava: invalid stt.sava.turn_horizons".into()));
    }
    let n_horizons = horizons.len();
    let vad_embed = req_u32(gguf, "stt.sava.vad_embed_size")?;
    let lookahead_frames = req_u32(gguf, "stt.sava.lookahead_frames")?;
    let no_speech_logit = req_f32(gguf, "stt.sava.no_speech_logit")?;
    let threshold = gguf
        .get_f64("stt.sava.threshold")
        .ok_or_else(|| SessionError::Other("sava: missing stt.sava.threshold".into()))?;

    if sample_rate != 16000 {
        return Err(SessionError::Other("sava: sample_rate must be 16000".into()));
    }
    if n_fft == 0 || n_fft > 4096 || hop == 0 || hop > n_fft || n_mels == 0 || n_mels > 1024 {
        return Err(SessionError::Other("sava: invalid frontend sizes".into()));
    }
    if frame_samples == 0 || frame_samples > 16000 || frame_samples % hop != 0 || context_samples != n_fft - hop {
        return Err(SessionError::Other("sava: invalid frame_samples/context_samples".into()));
    }
    if !(mel_floor > 0.0) || !(log_energy_floor > 0.0) || !(rms_eps > 0.0) {
        return Err(SessionError::Other("sava: floors and rms_eps must be positive".into()));
    }
    if mixer_context_frames != 2 {
        return Err(SessionError::Other("sava: mixer_context_frames must be 2".into()));
    }
    if ssm_expand == 0 || ssm_head_dim == 0 || ssm_state == 0 || ssm_groups == 0 || ssm_conv_kernel < 2 {
        return Err(SessionError::Other("sava: invalid mamba sizes".into()));
    }
    let ssm_inner = ssm_expand * hidden;
    let ssm_conv_dim = ssm_inner + 2 * ssm_groups * ssm_state;
    if ssm_inner % ssm_head_dim != 0 {
        return Err(SessionError::Other("sava: ssm_inner not divisible by ssm_head_dim".into()));
    }
    let ssm_heads = ssm_inner / ssm_head_dim;
    if ssm_heads % ssm_groups != 0 || ssm_inner % ssm_groups != 0 {
        return Err(SessionError::Other("sava: ssm_heads/inner not divisible by ssm_groups".into()));
    }
    if vad_attn.head_dim != attn.head_dim
        || turn_attn.head_dim != attn.head_dim
        || vad_attn.rope_theta != attn.rope_theta
        || turn_attn.rope_theta != attn.rope_theta
    {
        return Err(SessionError::Other("sava: attention layers must share head_dim and rope_theta".into()));
    }
    if !(0.0..=1.0).contains(&threshold) {
        return Err(SessionError::Other("sava: threshold must be in [0, 1]".into()));
    }

    let hops_per_frame = frame_samples / hop;
    let n_bins = n_fft / 2 + 1;
    let mel_width = hops_per_frame * n_mels;
    let row_width = mel_width + 1;

    Ok(SavaHParams {
        sample_rate,
        frame_samples,
        n_fft,
        hop,
        n_mels,
        context_samples,
        mel_floor,
        log_energy_floor,
        hidden,
        ffn,
        rms_eps,
        layer_is_ssm,
        mixer_context_frames,
        ssm_expand,
        ssm_head_dim,
        ssm_state,
        ssm_groups,
        ssm_conv_kernel,
        attn,
        vad_hidden,
        vad_ffn,
        vad_attn,
        turn_hidden,
        turn_ffn,
        turn_attn,
        n_horizons,
        vad_embed,
        lookahead_frames,
        no_speech_logit,
        threshold,
        hops_per_frame,
        n_bins,
        mel_width,
        row_width,
        ssm_inner,
        ssm_heads,
        ssm_conv_dim,
    })
}

fn load_t1<B: Backend>(gguf: &GgufFile, name: &str, len: usize, device: &B::Device) -> Result<Tensor<B, 1>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != len {
        return Err(SessionError::Other(format!("sava: tensor '{name}' len {} != {len}", v.len())));
    }
    Ok(Tensor::from_data(TensorData::new(v, [len]), device))
}

/// Load a linear weight stored as ggml `[in_dim, out_dim]` (row-major `[out_dim, in_dim]`)
/// and transpose to `[in_dim, out_dim]` for `x @ W_t`.
fn load_lin<B: Backend>(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<Tensor<B, 2>, SessionError> {
    let v = gguf.load_f32(name)?;
    if v.len() != in_dim * out_dim {
        return Err(SessionError::Other(format!(
            "sava: tensor '{name}' len {} != {out_dim}*{in_dim}",
            v.len()
        )));
    }
    Ok(Tensor::from_data(TensorData::new(v, [out_dim, in_dim]), device).transpose())
}

struct MlpWeights<B: Backend> {
    norm: Tensor<B, 1>,
    gate_t: Tensor<B, 2>,
    up_t: Tensor<B, 2>,
    down_t: Tensor<B, 2>,
}

struct AttnWeights<B: Backend> {
    norm: Tensor<B, 1>,
    qkv_t: Tensor<B, 2>,
    q_norm: Tensor<B, 1>,
    k_norm: Tensor<B, 1>,
    out_t: Tensor<B, 2>,
}

struct SsmWeights<B: Backend> {
    norm: Tensor<B, 1>,
    in_t: Tensor<B, 2>,
    conv_w: Vec<f32>, // [conv_dim, K]
    conv_b: Vec<f32>, // [conv_dim]
    dt_b: Vec<f32>,   // [heads]
    a: Vec<f32>,      // [heads]
    d: Vec<f32>,      // [heads]
    norm_gated: Tensor<B, 1>,
    out_t: Tensor<B, 2>,
}

enum TrunkMix<B: Backend> {
    Ssm(SsmWeights<B>),
    Attn(AttnWeights<B>),
}

struct Block<B: Backend> {
    mix: TrunkMix<B>,
    mlp: MlpWeights<B>,
}

struct Weights<B: Backend> {
    mixer_proj_t: Tensor<B, 2>,
    mixer_norm: Tensor<B, 1>,
    trunk: Vec<Block<B>>,
    trunk_norm: Tensor<B, 1>,

    vad_norm_in: Tensor<B, 1>,
    vad_down_t: Tensor<B, 2>,
    vad_attn: AttnWeights<B>,
    vad_mlp: MlpWeights<B>,
    vad_norm_out: Tensor<B, 1>,
    vad_ro_w_t: Tensor<B, 2>,
    vad_ro_b: Tensor<B, 1>,
    vad_la_w_t: Tensor<B, 2>,
    vad_la_b: Tensor<B, 1>,

    turn_norm_in: Tensor<B, 1>,
    turn_emb_w: Tensor<B, 1>,
    turn_emb_b: Tensor<B, 1>,
    turn_down_t: Tensor<B, 2>,
    turn_attn: AttnWeights<B>,
    turn_mlp: MlpWeights<B>,
    turn_norm_out: Tensor<B, 1>,
    turn_ro_w_t: Tensor<B, 2>,
    turn_ro_b: Tensor<B, 1>,
}

fn load_attn_w<B: Backend>(
    gguf: &GgufFile,
    p: &str,
    d: usize,
    a: &AttnHParams,
    device: &B::Device,
) -> Result<AttnWeights<B>, SessionError> {
    let hd = a.head_dim;
    Ok(AttnWeights {
        norm: load_t1(gguf, &format!("{p}.norm_attn.weight"), d, device)?,
        qkv_t: load_lin(gguf, &format!("{p}.attn.qkv.weight"), d, (a.n_heads + 2 * a.n_kv_heads) * hd, device)?,
        q_norm: load_t1(gguf, &format!("{p}.attn.q_norm.weight"), hd, device)?,
        k_norm: load_t1(gguf, &format!("{p}.attn.k_norm.weight"), hd, device)?,
        out_t: load_lin(gguf, &format!("{p}.attn.out.weight"), a.n_heads * hd, d, device)?,
    })
}

fn load_mlp_w<B: Backend>(
    gguf: &GgufFile,
    p: &str,
    d: usize,
    ffn: usize,
    device: &B::Device,
) -> Result<MlpWeights<B>, SessionError> {
    Ok(MlpWeights {
        norm: load_t1(gguf, &format!("{p}.norm_mlp.weight"), d, device)?,
        gate_t: load_lin(gguf, &format!("{p}.mlp.gate.weight"), d, ffn, device)?,
        up_t: load_lin(gguf, &format!("{p}.mlp.up.weight"), d, ffn, device)?,
        down_t: load_lin(gguf, &format!("{p}.mlp.down.weight"), ffn, d, device)?,
    })
}

struct SsmState {
    conv: Vec<f32>, // [(K - 1) * conv_dim], row-major [K - 1, conv_dim]
    ssm: Vec<f32>,  // [heads * head_dim * state]
}

struct AttnState {
    k_ring: Vec<f32>, // [window, kv_heads * head_dim]
    v_ring: Vec<f32>, // [window, kv_heads * head_dim]
    window: usize,
    kv_dim: usize,
}

struct StreamState {
    context: Vec<f32>,     // [context_samples]
    mixer_tail: Vec<f32>,  // [row_width]
    prev_speech: f32,
    pos: usize,
    ssm: Vec<Option<SsmState>>,
    attn: Vec<AttnState>,
}

impl StreamState {
    fn new(hp: &SavaHParams) -> Self {
        let mut ssm = Vec::with_capacity(hp.layer_is_ssm.len());
        let mut attn = Vec::new();
        for &is_ssm in &hp.layer_is_ssm {
            if is_ssm {
                ssm.push(Some(SsmState {
                    conv: vec![0.0; (hp.ssm_conv_kernel - 1) * hp.ssm_conv_dim],
                    ssm: vec![0.0; hp.ssm_heads * hp.ssm_head_dim * hp.ssm_state],
                }));
            } else {
                ssm.push(None);
                let kv_dim = hp.attn.n_kv_heads * hp.attn.head_dim;
                attn.push(AttnState {
                    k_ring: vec![0.0; hp.attn.window * kv_dim],
                    v_ring: vec![0.0; hp.attn.window * kv_dim],
                    window: hp.attn.window,
                    kv_dim,
                });
            }
        }
        for a in [&hp.vad_attn, &hp.turn_attn] {
            let kv_dim = a.n_kv_heads * a.head_dim;
            attn.push(AttnState {
                k_ring: vec![0.0; a.window * kv_dim],
                v_ring: vec![0.0; a.window * kv_dim],
                window: a.window,
                kv_dim,
            });
        }
        Self {
            context: vec![0.0; hp.context_samples],
            mixer_tail: vec![0.0; hp.row_width],
            prev_speech: 0.0,
            pos: 0,
            ssm,
            attn,
        }
    }

    fn reset(&mut self) {
        self.context.fill(0.0);
        self.mixer_tail.fill(0.0);
        self.prev_speech = 0.0;
        self.pos = 0;
        for s in self.ssm.iter_mut().flatten() {
            s.conv.fill(0.0);
            s.ssm.fill(0.0);
        }
        for a in &mut self.attn {
            a.k_ring.fill(0.0);
            a.v_ring.fill(0.0);
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rms_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    let ms = x.clone().powf_scalar(2.0).mean_dim(1);
    let inv = (ms + eps).sqrt().recip();
    x * inv * w.clone().unsqueeze_dim::<2>(0)
}

fn run_mlp<B: Backend>(x: Tensor<B, 2>, w: &MlpWeights<B>, eps: f32) -> Tensor<B, 2> {
    let h = rms_norm(x.clone(), &w.norm, eps);
    let g = silu(h.clone().matmul(w.gate_t.clone()));
    let u = h.matmul(w.up_t.clone());
    x + (g * u).matmul(w.down_t.clone())
}

fn fft_f64(
    x: &[f64],
    offset: usize,
    n: usize,
    stride: usize,
    tw_re: &[f64],
    tw_im: &[f64],
    n0: usize,
    re: &mut [f64],
    im: &mut [f64],
) {
    let step = n0 / n;
    if n % 2 != 0 {
        for k in 0..n {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for j in 0..n {
                let t = ((k * j) % n) * step;
                let v = x[offset + j * stride];
                sr += v * tw_re[t];
                si += v * tw_im[t];
            }
            re[k] = sr;
            im[k] = si;
        }
        return;
    }
    let half = n / 2;
    let mut e_re = vec![0.0f64; half];
    let mut e_im = vec![0.0f64; half];
    let mut o_re = vec![0.0f64; half];
    let mut o_im = vec![0.0f64; half];
    fft_f64(x, offset, half, 2 * stride, tw_re, tw_im, n0, &mut e_re, &mut e_im);
    fft_f64(x, offset + stride, half, 2 * stride, tw_re, tw_im, n0, &mut o_re, &mut o_im);
    for k in 0..half {
        let wr = tw_re[k * step];
        let wi = tw_im[k * step];
        let tr = wr * o_re[k] - wi * o_im[k];
        let ti = wr * o_im[k] + wi * o_re[k];
        re[k] = e_re[k] + tr;
        im[k] = e_im[k] + ti;
        re[k + half] = e_re[k] - tr;
        im[k + half] = e_im[k] - ti;
    }
}

pub struct Sava<B: Backend> {
    hp: SavaHParams,
    w: Weights<B>,
    rope_freqs: Vec<f32>,
    mel_bank: Vec<f64>,
    window: Vec<f64>,
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
    state: StreamState,
    device: B::Device,
}

impl<B: Backend> Sava<B> {
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = read_hparams(gguf)?;

        let half = hp.attn.head_dim / 2;
        let rope_freqs = gguf.load_f32("rope.freqs")?;
        if rope_freqs.len() != half {
            return Err(SessionError::Other(format!(
                "sava: rope.freqs len {} != {half}",
                rope_freqs.len()
            )));
        }

        let bank_f32 = gguf.load_f32("frontend.mel_filterbank")?;
        if bank_f32.len() != hp.n_mels * hp.n_bins {
            return Err(SessionError::Other(format!(
                "sava: frontend.mel_filterbank len {} != {}",
                bank_f32.len(),
                hp.n_mels * hp.n_bins
            )));
        }
        let mel_bank: Vec<f64> = bank_f32.into_iter().map(|v| v as f64).collect();

        let two_pi = 2.0 * std::f64::consts::PI;
        let mut window = vec![0.0f64; hp.n_fft];
        let mut twiddle_re = vec![0.0f64; hp.n_fft];
        let mut twiddle_im = vec![0.0f64; hp.n_fft];
        for i in 0..hp.n_fft {
            let a = two_pi * (i as f64) / (hp.n_fft as f64);
            window[i] = 0.5 - 0.5 * a.cos();
            twiddle_re[i] = a.cos();
            twiddle_im[i] = -a.sin();
        }

        let d = hp.hidden;
        let mixer_proj_t = load_lin(
            gguf,
            "mixer.proj.weight",
            hp.mixer_context_frames * hp.row_width,
            d,
            device,
        )?;
        let mixer_norm = load_t1(gguf, "mixer.norm_out.weight", d, device)?;

        let mut trunk = Vec::with_capacity(hp.layer_is_ssm.len());
        for (i, &is_ssm) in hp.layer_is_ssm.iter().enumerate() {
            let p = format!("trunk.{i}");
            let mix = if is_ssm {
                let conv_w = gguf.load_f32(&format!("{p}.ssm.conv1d.weight"))?;
                if conv_w.len() != hp.ssm_conv_kernel * hp.ssm_conv_dim {
                    return Err(SessionError::Other(format!("sava: bad {p}.ssm.conv1d.weight shape")));
                }
                let conv_b = gguf.load_f32(&format!("{p}.ssm.conv1d.bias"))?;
                let dt_b = gguf.load_f32(&format!("{p}.ssm.dt.bias"))?;
                let a = gguf.load_f32(&format!("{p}.ssm.a"))?;
                let d_vec = gguf.load_f32(&format!("{p}.ssm.d"))?;
                TrunkMix::Ssm(SsmWeights {
                    norm: load_t1(gguf, &format!("{p}.norm_mix.weight"), d, device)?,
                    in_t: load_lin(
                        gguf,
                        &format!("{p}.ssm.in.weight"),
                        d,
                        hp.ssm_inner + hp.ssm_conv_dim + hp.ssm_heads,
                        device,
                    )?,
                    conv_w,
                    conv_b,
                    dt_b,
                    a,
                    d: d_vec,
                    norm_gated: load_t1(gguf, &format!("{p}.ssm.norm_gated.weight"), hp.ssm_inner, device)?,
                    out_t: load_lin(gguf, &format!("{p}.ssm.out.weight"), hp.ssm_inner, d, device)?,
                })
            } else {
                TrunkMix::Attn(load_attn_w(gguf, &p, d, &hp.attn, device)?)
            };
            let mlp = load_mlp_w(gguf, &p, d, hp.ffn, device)?;
            trunk.push(Block { mix, mlp });
        }
        let trunk_norm = load_t1(gguf, "trunk.norm_out.weight", d, device)?;

        let vad_norm_in = load_t1(gguf, "head.vad.norm_in.weight", d, device)?;
        let vad_down_t = load_lin(gguf, "head.vad.down.weight", d, hp.vad_hidden, device)?;
        let vad_attn = load_attn_w(gguf, "head.vad.blk", hp.vad_hidden, &hp.vad_attn, device)?;
        let vad_mlp = load_mlp_w(gguf, "head.vad.blk", hp.vad_hidden, hp.vad_ffn, device)?;
        let vad_norm_out = load_t1(gguf, "head.vad.norm_out.weight", hp.vad_hidden, device)?;
        let vad_ro_w_t = load_lin(gguf, "head.vad.readout.weight", hp.vad_hidden, 1, device)?;
        let vad_ro_b = load_t1(gguf, "head.vad.readout.bias", 1, device)?;
        let vad_la_w_t = load_lin(gguf, "head.vad.readout_la.weight", hp.vad_hidden, 1, device)?;
        let vad_la_b = load_t1(gguf, "head.vad.readout_la.bias", 1, device)?;

        let turn_norm_in = load_t1(gguf, "head.turn.norm_in.weight", d, device)?;
        let turn_emb_w = load_t1(gguf, "head.turn.speech_embed.weight", hp.vad_embed, device)?;
        let turn_emb_b = load_t1(gguf, "head.turn.speech_embed.bias", hp.vad_embed, device)?;
        let turn_down_t = load_lin(gguf, "head.turn.down.weight", d + hp.vad_embed, hp.turn_hidden, device)?;
        let turn_attn = load_attn_w(gguf, "head.turn.blk", hp.turn_hidden, &hp.turn_attn, device)?;
        let turn_mlp = load_mlp_w(gguf, "head.turn.blk", hp.turn_hidden, hp.turn_ffn, device)?;
        let turn_norm_out = load_t1(gguf, "head.turn.norm_out.weight", hp.turn_hidden, device)?;
        let turn_ro_w_t = load_lin(gguf, "head.turn.readout.weight", hp.turn_hidden, hp.n_horizons, device)?;
        let turn_ro_b = load_t1(gguf, "head.turn.readout.bias", hp.n_horizons, device)?;

        let state = StreamState::new(&hp);
        Ok(Self {
            hp,
            w: Weights {
                mixer_proj_t,
                mixer_norm,
                trunk,
                trunk_norm,
                vad_norm_in,
                vad_down_t,
                vad_attn,
                vad_mlp,
                vad_norm_out,
                vad_ro_w_t,
                vad_ro_b,
                vad_la_w_t,
                vad_la_b,
                turn_norm_in,
                turn_emb_w,
                turn_emb_b,
                turn_down_t,
                turn_attn,
                turn_mlp,
                turn_norm_out,
                turn_ro_w_t,
                turn_ro_b,
            },
            rope_freqs,
            mel_bank,
            window,
            twiddle_re,
            twiddle_im,
            state,
            device: device.clone(),
        })
    }

    pub fn hparams(&self) -> &SavaHParams {
        &self.hp
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    fn frame_features(&mut self, src: &[f32], mel_out: &mut [f32]) -> f32 {
        let hp = &self.hp;
        let nfft = hp.n_fft;
        let hops = hp.hops_per_frame;
        let frame = hp.frame_samples;
        let ctxn = hp.context_samples;
        let bins = hp.n_bins;
        let mels = hp.n_mels;

        let mut buf = vec![0.0f32; ctxn + frame];
        buf[..ctxn].copy_from_slice(&self.state.context);
        buf[ctxn..].copy_from_slice(src);

        let mut win = vec![0.0f64; nfft];
        let mut re = vec![0.0f64; nfft];
        let mut im = vec![0.0f64; nfft];
        let mut power = vec![0.0f64; bins];

        for j in 0..hops {
            let w0 = &buf[j * hp.hop..j * hp.hop + nfft];
            for i in 0..nfft {
                win[i] = (w0[i] as f64) * self.window[i];
            }
            fft_f64(&win, 0, nfft, 1, &self.twiddle_re, &self.twiddle_im, nfft, &mut re, &mut im);
            for k in 0..bins {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            let out = &mut mel_out[j * mels..(j + 1) * mels];
            for b in 0..mels {
                let row = &self.mel_bank[b * bins..(b + 1) * bins];
                let mut acc = 0.0f64;
                for k in 0..bins {
                    acc += row[k] * power[k];
                }
                acc = acc.max(hp.mel_floor as f64);
                out[b] = ((acc.log10() + 4.0) / 4.0) as f32;
            }
        }
        self.state.context.copy_from_slice(&buf[frame..frame + ctxn]);
        let sum: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let r = (sum / (frame as f64)).sqrt() as f32;
        r.max(hp.log_energy_floor).ln()
    }

    fn run_ssm_block(&mut self, layer_idx: usize, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let hp = &self.hp;
        let w = match &self.w.trunk[layer_idx].mix {
            TrunkMix::Ssm(w) => w,
            _ => unreachable!(),
        };
        let inner = hp.ssm_inner;
        let cdim = hp.ssm_conv_dim;
        let heads = hp.ssm_heads;
        let hd = hp.ssm_head_dim;
        let n_state = hp.ssm_state;
        let groups = hp.ssm_groups;
        let k_size = hp.ssm_conv_kernel;
        let heads_per_group = heads / groups;

        let h = rms_norm(x, &w.norm, hp.rms_eps);
        let u_vec: Vec<f32> = h.matmul(w.in_t.clone()).to_data().to_vec().unwrap();
        let u_stride = inner + cdim + heads;

        let ss = self.state.ssm[layer_idx].as_mut().unwrap();
        let mut yg_vec = vec![0.0f32; n * inner];

        for t in 0..n {
            let u_row = &u_vec[t * u_stride..(t + 1) * u_stride];
            let z_row = &u_row[..inner];
            let xbc_row = &u_row[inner..inner + cdim];
            let dt_row = &u_row[inner + cdim..];

            // Causal depthwise conv1d over [conv_state (K-1) | xbc_row]
            let mut c_row = vec![0.0f32; cdim];
            for ch in 0..cdim {
                let kw = &w.conv_w[ch * k_size..(ch + 1) * k_size];
                let mut acc = w.conv_b[ch];
                for ki in 0..(k_size - 1) {
                    acc += ss.conv[ki * cdim + ch] * kw[ki];
                }
                acc += xbc_row[ch] * kw[k_size - 1];
                c_row[ch] = silu_f32(acc);
            }
            // Shift conv state left by 1 and append raw xbc_row
            if k_size > 2 {
                ss.conv.copy_within(cdim..(k_size - 1) * cdim, 0);
            }
            ss.conv[(k_size - 2) * cdim..].copy_from_slice(xbc_row);

            let xs = &c_row[..inner];
            let b_vec = &c_row[inner..inner + groups * n_state];
            let c_vec = &c_row[inner + groups * n_state..];

            // Mamba-2 SSM scan + skip connection D + SiLU gate z
            let out_row = &mut yg_vec[t * inner..(t + 1) * inner];
            for head in 0..heads {
                let g = head / heads_per_group;
                let dtb = softplus(dt_row[head] + w.dt_b[head]);
                let da = (dtb * w.a[head]).exp();
                let d_skip = w.d[head];
                let b_g = &b_vec[g * n_state..(g + 1) * n_state];
                let c_g = &c_vec[g * n_state..(g + 1) * n_state];
                for d_i in 0..hd {
                    let idx = head * hd + d_i;
                    let x_val = xs[idx];
                    let st_off = idx * n_state;
                    let st_slice = &mut ss.ssm[st_off..st_off + n_state];
                    let mut y_val = 0.0f32;
                    for s in 0..n_state {
                        let new_s = st_slice[s] * da + dtb * b_g[s] * x_val;
                        st_slice[s] = new_s;
                        y_val += new_s * c_g[s];
                    }
                    out_row[idx] = (y_val + x_val * d_skip) * silu_f32(z_row[idx]);
                }
            }

            // Group RMSNorm over G groups of size inner / G
            let grp_size = inner / groups;
            for g in 0..groups {
                let sl = &mut out_row[g * grp_size..(g + 1) * grp_size];
                let ms: f32 = sl.iter().map(|&v| v * v).sum::<f32>() / (grp_size as f32);
                let inv = (ms + hp.rms_eps).sqrt().recip();
                for v in sl.iter_mut() {
                    *v *= inv;
                }
            }
        }

        let yg = Tensor::<B, 2>::from_data(TensorData::new(yg_vec, [n, inner]), &self.device)
            * w.norm_gated.clone().unsqueeze_dim::<2>(0);
        yg.matmul(w.out_t.clone())
    }

    fn run_attn_layer(
        &mut self,
        attn_idx: usize,
        x: Tensor<B, 2>,
        w: &AttnWeights<B>,
        a: &AttnHParams,
    ) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let hd = a.head_dim;
        let h_cnt = a.n_heads;
        let kv_cnt = a.n_kv_heads;
        let g_size = h_cnt / kv_cnt;
        let half = hd / 2;
        let eps = self.hp.rms_eps;
        let scale = (hd as f32).sqrt().recip();

        let qkv_vec: Vec<f32> = rms_norm(x, &w.norm, eps)
            .matmul(w.qkv_t.clone())
            .to_data()
            .to_vec()
            .unwrap();
        let q_norm: Vec<f32> = w.q_norm.to_data().to_vec().unwrap();
        let k_norm: Vec<f32> = w.k_norm.to_data().to_vec().unwrap();
        let qkv_stride = (h_cnt + 2 * kv_cnt) * hd;

        let as_state = &mut self.state.attn[attn_idx];
        let mut out_vec = vec![0.0f32; n * h_cnt * hd];

        let mut q_buf = vec![0.0f32; h_cnt * hd];
        let mut k_buf = vec![0.0f32; kv_cnt * hd];
        let mut cs = vec![0.0f32; half];
        let mut sn = vec![0.0f32; half];

        for t in 0..n {
            let p = self.state.pos + t;
            for i in 0..half {
                let ang = (p as f64) * (self.rope_freqs[i] as f64);
                cs[i] = ang.cos() as f32;
                sn[i] = ang.sin() as f32;
            }
            let row = &qkv_vec[t * qkv_stride..(t + 1) * qkv_stride];
            let q_raw = &row[..h_cnt * hd];
            let k_raw = &row[h_cnt * hd..(h_cnt + kv_cnt) * hd];
            let v_raw = &row[(h_cnt + kv_cnt) * hd..];

            // Q RMSNorm + RoPE
            for hi in 0..h_cnt {
                let src = &q_raw[hi * hd..(hi + 1) * hd];
                let dst = &mut q_buf[hi * hd..(hi + 1) * hd];
                let ms: f32 = src.iter().map(|&v| v * v).sum::<f32>() / (hd as f32);
                let inv = (ms + eps).sqrt().recip();
                for i in 0..half {
                    let x1 = src[i] * inv * q_norm[i];
                    let x2 = src[i + half] * inv * q_norm[i + half];
                    dst[i] = x1 * cs[i] - x2 * sn[i];
                    dst[i + half] = x2 * cs[i] + x1 * sn[i];
                }
            }
            // K RMSNorm + RoPE
            for ki in 0..kv_cnt {
                let src = &k_raw[ki * hd..(ki + 1) * hd];
                let dst = &mut k_buf[ki * hd..(ki + 1) * hd];
                let ms: f32 = src.iter().map(|&v| v * v).sum::<f32>() / (hd as f32);
                let inv = (ms + eps).sqrt().recip();
                for i in 0..half {
                    let x1 = src[i] * inv * k_norm[i];
                    let x2 = src[i + half] * inv * k_norm[i + half];
                    dst[i] = x1 * cs[i] - x2 * sn[i];
                    dst[i + half] = x2 * cs[i] + x1 * sn[i];
                }
            }

            // Write K, V to ring slot p % window
            let slot = p % as_state.window;
            let ring_off = slot * as_state.kv_dim;
            as_state.k_ring[ring_off..ring_off + as_state.kv_dim].copy_from_slice(&k_buf);
            as_state.v_ring[ring_off..ring_off + as_state.kv_dim].copy_from_slice(v_raw);

            // Attend over valid window positions [p - win + 1, p]
            let valid = (p + 1).min(as_state.window);
            let mut scores = vec![0.0f32; valid];
            let out_row = &mut out_vec[t * h_cnt * hd..(t + 1) * h_cnt * hd];
            for hi in 0..h_cnt {
                let kvi = hi / g_size;
                let q_h = &q_buf[hi * hd..(hi + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for dist in 0..valid {
                    let s_slot = (p - dist) % as_state.window;
                    let k_h = &as_state.k_ring[s_slot * as_state.kv_dim + kvi * hd
                        ..s_slot * as_state.kv_dim + (kvi + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += q_h[i] * k_h[i];
                    }
                    let sc = dot * scale;
                    scores[dist] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = sum_exp.recip();
                let o_h = &mut out_row[hi * hd..(hi + 1) * hd];
                for dist in 0..valid {
                    let prob = scores[dist] * inv_sum;
                    let s_slot = (p - dist) % as_state.window;
                    let v_h = &as_state.v_ring[s_slot * as_state.kv_dim + kvi * hd
                        ..s_slot * as_state.kv_dim + (kvi + 1) * hd];
                    for i in 0..hd {
                        o_h[i] += prob * v_h[i];
                    }
                }
                if a.xsa {
                    let v_cur = &v_raw[kvi * hd..(kvi + 1) * hd];
                    let mut dot = 0.0f32;
                    let mut nrm = 0.0f32;
                    for i in 0..hd {
                        dot += o_h[i] * v_cur[i];
                        nrm += v_cur[i] * v_cur[i];
                    }
                    let coef = a.xsa_alpha * dot / nrm.max(1e-12);
                    for i in 0..hd {
                        o_h[i] -= coef * v_cur[i];
                    }
                }
            }
        }

        let o_t = Tensor::<B, 2>::from_data(TensorData::new(out_vec, [n, h_cnt * hd]), &self.device);
        o_t.matmul(w.out_t.clone())
    }

    /// Step `n_frames = pcm.len() / frame_samples` whole frames through the stream.
    /// Returns `(turn_probs, speech_probs)` each of length `n_frames`.
    pub fn step_frames(&mut self, pcm: &[f32]) -> Result<(Vec<f32>, Vec<f32>), SessionError> {
        let n_frames = pcm.len() / self.hp.frame_samples;
        if n_frames == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut turn_probs = Vec::with_capacity(n_frames);
        let mut speech_probs = Vec::with_capacity(n_frames);

        let rw = self.hp.row_width;
        let mw = self.hp.mel_width;
        let eps = self.hp.rms_eps;

        // Process in blocks of 64 frames.
        const BLOCK: usize = 64;
        for f0 in (0..n_frames).step_by(BLOCK) {
            let n = (n_frames - f0).min(BLOCK);
            let mut mixer_in = vec![0.0f32; n * 2 * rw];
            let mut cur_row = vec![0.0f32; rw];
            for f in 0..n {
                let off = (f0 + f) * self.hp.frame_samples;
                let frame = &pcm[off..off + self.hp.frame_samples];
                let log_e = self.frame_features(frame, &mut cur_row[..mw]);
                cur_row[mw] = log_e;
                let dst = &mut mixer_in[f * 2 * rw..(f + 1) * 2 * rw];
                dst[..rw].copy_from_slice(&self.state.mixer_tail);
                dst[rw..].copy_from_slice(&cur_row);
                self.state.mixer_tail.copy_from_slice(&cur_row);
            }

            let x_in = Tensor::<B, 2>::from_data(TensorData::new(mixer_in, [n, 2 * rw]), &self.device);
            let mut x = rms_norm(
                x_in.matmul(self.w.mixer_proj_t.clone()),
                &self.w.mixer_norm,
                eps,
            );

            let mut attn_idx = 0usize;
            let n_trunk = self.w.trunk.len();
            for i in 0..n_trunk {
                let is_ssm = self.hp.layer_is_ssm[i];
                let mix = if is_ssm {
                    self.run_ssm_block(i, x.clone())
                } else {
                    let li = attn_idx;
                    attn_idx += 1;
                    let w_attn = match &self.w.trunk[i].mix {
                        TrunkMix::Attn(w) => w,
                        _ => unreachable!(),
                    };
                    // Clone lightweight tensor handles to satisfy borrow checker.
                    let w_clone = AttnWeights {
                        norm: w_attn.norm.clone(),
                        qkv_t: w_attn.qkv_t.clone(),
                        q_norm: w_attn.q_norm.clone(),
                        k_norm: w_attn.k_norm.clone(),
                        out_t: w_attn.out_t.clone(),
                    };
                    let a_hp = self.hp.attn.clone();
                    self.run_attn_layer(li, x.clone(), &w_clone, &a_hp)
                };
                x = run_mlp(x + mix, &self.w.trunk[i].mlp, eps);
            }
            let hn = rms_norm(x, &self.w.trunk_norm, eps);

            // VAD head
            let v = rms_norm(hn.clone(), &self.w.vad_norm_in, eps).matmul(self.w.vad_down_t.clone());
            let vad_attn_w = AttnWeights {
                norm: self.w.vad_attn.norm.clone(),
                qkv_t: self.w.vad_attn.qkv_t.clone(),
                q_norm: self.w.vad_attn.q_norm.clone(),
                k_norm: self.w.vad_attn.k_norm.clone(),
                out_t: self.w.vad_attn.out_t.clone(),
            };
            let vad_a_hp = self.hp.vad_attn.clone();
            let vad_li = attn_idx;
            attn_idx += 1;
            let v = v.clone() + self.run_attn_layer(vad_li, v, &vad_attn_w, &vad_a_hp);
            let v = rms_norm(run_mlp(v, &self.w.vad_mlp, eps), &self.w.vad_norm_out, eps);
            let logit: Vec<f32> = (v.clone().matmul(self.w.vad_ro_w_t.clone())
                + self.w.vad_ro_b.clone().unsqueeze_dim::<2>(0))
            .to_data()
            .to_vec()
            .unwrap();
            let logit_la: Vec<f32> = (v.matmul(self.w.vad_la_w_t.clone())
                + self.w.vad_la_b.clone().unsqueeze_dim::<2>(0))
            .to_data()
            .to_vec()
            .unwrap();

            // Turn head
            let mut speech_in = vec![0.0f32; n];
            for f in 0..n {
                speech_in[f] = self.state.prev_speech;
                self.state.prev_speech = sigmoid(logit[f]);
            }
            let speech_t = Tensor::<B, 2>::from_data(TensorData::new(speech_in, [n, 1]), &self.device);
            let turn_emb = speech_t * self.w.turn_emb_w.clone().unsqueeze_dim::<2>(0)
                + self.w.turn_emb_b.clone().unsqueeze_dim::<2>(0);
            let hn_turn = rms_norm(hn, &self.w.turn_norm_in, eps);
            let turn_in = Tensor::cat(vec![hn_turn, turn_emb], 1);
            let tt = turn_in.matmul(self.w.turn_down_t.clone());
            let turn_attn_w = AttnWeights {
                norm: self.w.turn_attn.norm.clone(),
                qkv_t: self.w.turn_attn.qkv_t.clone(),
                q_norm: self.w.turn_attn.q_norm.clone(),
                k_norm: self.w.turn_attn.k_norm.clone(),
                out_t: self.w.turn_attn.out_t.clone(),
            };
            let turn_a_hp = self.hp.turn_attn.clone();
            let tt = tt.clone() + self.run_attn_layer(attn_idx, tt, &turn_attn_w, &turn_a_hp);
            let turn_hidden = rms_norm(run_mlp(tt, &self.w.turn_mlp, eps), &self.w.turn_norm_out, eps);
            let turn_logits: Vec<f32> = (turn_hidden.matmul(self.w.turn_ro_w_t.clone())
                + self.w.turn_ro_b.clone().unsqueeze_dim::<2>(0))
            .to_data()
            .to_vec()
            .unwrap();

            let h_cnt = self.hp.n_horizons;
            for f in 0..n {
                let la = if self.state.pos + f < self.hp.lookahead_frames {
                    self.hp.no_speech_logit
                } else {
                    logit_la[f]
                };
                speech_probs.push(sigmoid(la));
                turn_probs.push(sigmoid(turn_logits[f * h_cnt]));
            }
            self.state.pos += n;
        }

        Ok((turn_probs, speech_probs))
    }
}

impl<B: Backend> Session for Sava<B> {
    fn arch(&self) -> &'static str {
        "sava"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Streaming | Feature::Timestamps)
    }

    fn run(&mut self, audio: &[f32], _params: &RunParams) -> Result<Transcript, SessionError> {
        let n_frames = audio.len() / self.hp.frame_samples;
        stamp_result(
            || {
                self.reset();
                let (turn_probs, speech_probs) = self.step_frames(audio)?;
                let frame_sec = self.hp.frame_samples as f64 / self.hp.sample_rate as f64;
                let mut segments = Vec::new();
                let mut in_speech = false;
                let mut start = 0.0f64;
                for (i, &p) in speech_probs.iter().enumerate() {
                    if p >= 0.5 && !in_speech {
                        in_speech = true;
                        start = i as f64 * frame_sec;
                    } else if p < 0.5 && in_speech {
                        in_speech = false;
                        segments.push(Segment {
                            start,
                            end: i as f64 * frame_sec,
                            text: "speech".into(),
                            words: Vec::new(),
                            speaker: None,
                        });
                    }
                }
                if in_speech {
                    segments.push(Segment {
                        start,
                        end: speech_probs.len() as f64 * frame_sec,
                        text: "speech".into(),
                        words: Vec::new(),
                        speaker: None,
                    });
                }
                let last_turn = turn_probs.last().copied().unwrap_or(0.0);
                let speech_frames = speech_probs.iter().filter(|&&p| p >= 0.5).count();
                let text = format!(
                    "sava: frames={} speech_frames={} last_turn_prob={:.4} threshold={:.2}",
                    speech_probs.len(),
                    speech_frames,
                    last_turn,
                    self.hp.threshold
                );
                Ok(Transcript {
                    text,
                    segments,
                    language: None,
                    tokens_per_second: 0.0,
                    decode_secs: 0.0,
                })
            },
            n_frames,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fft_f64_dc_and_impulse() {
        let n = 400usize;
        let two_pi = 2.0 * std::f64::consts::PI;
        let tw_re: Vec<f64> = (0..n).map(|i| (two_pi * i as f64 / n as f64).cos()).collect();
        let tw_im: Vec<f64> = (0..n).map(|i| -(two_pi * i as f64 / n as f64).sin()).collect();
        let x = vec![1.0f64; n];
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        fft_f64(&x, 0, n, 1, &tw_re, &tw_im, n, &mut re, &mut im);
        assert!((re[0] - n as f64).abs() < 1e-9);
        assert!(im[0].abs() < 1e-9);
        for k in 1..n {
            assert!(re[k].abs() < 1e-9 && im[k].abs() < 1e-9);
        }
    }

    #[test]
    fn test_sigmoid_and_softplus() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((softplus(0.0) - 2.0f32.ln()).abs() < 1e-6);
        assert!((softplus(50.0) - 50.0).abs() < 1e-6);
    }
}
