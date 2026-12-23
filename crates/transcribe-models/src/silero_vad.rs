//! Silero VAD family (port of `transcribe.cpp/src/arch/silero_vad/` and
//! `transcribe.cpp/src/transcribe-vad.cpp`).
//!
//! One frame of `frame_samples` (512) samples at 16 kHz is scored as:
//!   chunk  = [context (64) | frame (512)]            context = previous frame's tail
//!   padded = reflect_pad_right(chunk, 64)            640 samples (edge not repeated)
//!   mag    = |basis . windows(padded, 256, hop 128)| [t0, n_bins] = [4, 129]
//!   enc    = 4 x (conv1d k3 p1 + ReLU), strides 1, 2, 2, 1 -> [1, 128]
//!   h, c   = LSTMCell(enc, (h, c))
//!   p      = sigmoid(head . relu(h) + head_b)
//!
//! Everything up to the LSTM input projection (`W_ih x + b_ih + b_hh`) is
//! independent of recurrent state and runs as a batched graph over blocks
//! of up to 256 frames. Each 1D convolution over the frame's short time axis is
//! unrolled into a single dense matrix multiply at load time. The recurrent
//! LSTMCell + sigmoid head runs on the host.

use crate::fast_ops::Mm;
use std::time::Instant;

use transcribe_core::tensor::activation::relu;
use transcribe_core::backend::Backend;
use transcribe_core::tensor::{Tensor, TensorData};

use transcribe_core::gguf::{GgufError, GgufFile};
use transcribe_core::session::{
    Feature, RunParams, Segment, Session, SessionError, Transcript, VadParams, VadSegment,
};

const K_NUM_ENCODER: usize = 4;
const K_KERNEL: usize = 3;
const K_MAX_DIM: usize = 4096;
const K_BLOCK_FRAMES: usize = 256;
const K_TILE: usize = 32;
const K_SAMPLE_RATE: f64 = 16000.0;

// ---- HParams ----------------------------------------------------------------

#[derive(Debug, Clone)]
struct HParams {
    sample_rate: usize,
    n_fft: usize,
    hop: usize,
    frame_samples: usize,
    context_samples: usize,
    reflect_pad: usize,
    channels: [usize; K_NUM_ENCODER + 1],
    strides: [usize; K_NUM_ENCODER],
    hidden: usize,

    // Derived
    n_bins: usize,
    chunk: usize,
    padded: usize,
    t_len: [usize; K_NUM_ENCODER + 1],
}

impl HParams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, SessionError> {
        let sample_rate = req_i32_kv(gguf, "stt.frontend.sample_rate")?;
        let n_fft = req_i32_kv(gguf, "stt.frontend.n_fft")?;
        let hop = req_i32_kv(gguf, "stt.frontend.hop_length")?;
        let frame_samples = req_i32_kv(gguf, "stt.vad.frame_samples")?;
        let context_samples = req_i32_kv(gguf, "stt.silero_vad.context_samples")?;
        let reflect_pad = req_i32_kv(gguf, "stt.silero_vad.reflect_pad")?;
        let hidden = req_i32_kv(gguf, "stt.silero_vad.lstm_hidden")?;
        let channels_vec = req_i32_array(gguf, "stt.silero_vad.encoder_channels", K_NUM_ENCODER + 1)?;
        let strides_vec = req_i32_array(gguf, "stt.silero_vad.encoder_strides", K_NUM_ENCODER)?;

        let mut channels = [0i32; K_NUM_ENCODER + 1];
        channels.copy_from_slice(&channels_vec);
        let mut strides = [0i32; K_NUM_ENCODER];
        strides.copy_from_slice(&strides_vec);

        Self::validate_and_derive(
            sample_rate,
            n_fft,
            hop,
            frame_samples,
            context_samples,
            reflect_pad,
            hidden,
            channels,
            strides,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_and_derive(
        sample_rate: i32,
        n_fft: i32,
        hop: i32,
        frame_samples: i32,
        context_samples: i32,
        reflect_pad: i32,
        hidden: i32,
        channels: [i32; K_NUM_ENCODER + 1],
        strides: [i32; K_NUM_ENCODER],
    ) -> Result<Self, SessionError> {
        let bad = |msg: &str| SessionError::Other(format!("silero_vad: invalid hparams: {msg}"));

        if sample_rate != 16000 {
            return Err(bad("stt.frontend.sample_rate must be 16000"));
        }
        if n_fft <= 0 || n_fft % 2 != 0 || n_fft > K_MAX_DIM as i32 || hop <= 0 || hop > n_fft {
            return Err(bad("n_fft must be even and positive, 0 < hop_length <= n_fft"));
        }
        if frame_samples <= 0
            || frame_samples > 16000
            || context_samples < 0
            || context_samples > frame_samples
        {
            return Err(bad(
                "0 < frame_samples <= 16000 and 0 <= context_samples <= frame_samples",
            ));
        }
        let n_bins = n_fft / 2 + 1;
        let chunk = context_samples + frame_samples;
        if reflect_pad < 0 || reflect_pad >= chunk {
            return Err(bad("reflect_pad must be in [0, context + frame)"));
        }
        let padded = chunk + reflect_pad;
        if padded < n_fft {
            return Err(bad("padded frame shorter than n_fft"));
        }
        if hidden <= 0 || hidden > K_MAX_DIM as i32 || hidden % 8 != 0 {
            return Err(bad("lstm_hidden must be a positive multiple of 8"));
        }
        if channels[0] != n_bins {
            return Err(bad("encoder_channels[0] must equal n_fft / 2 + 1"));
        }

        let mut t_len = [0usize; K_NUM_ENCODER + 1];
        t_len[0] = ((padded - n_fft) / hop + 1) as usize;
        for i in 0..K_NUM_ENCODER {
            if channels[i + 1] <= 0 || channels[i + 1] > K_MAX_DIM as i32 || strides[i] <= 0 {
                return Err(bad("encoder channels and strides must be positive"));
            }
            let t_next = (t_len[i] as i64 + 2 - K_KERNEL as i64) / strides[i] as i64 + 1;
            if t_next <= 0 {
                return Err(bad("encoder strides leave no time steps"));
            }
            t_len[i + 1] = t_next as usize;
        }
        if t_len[K_NUM_ENCODER] != 1 {
            return Err(bad("the encoder must end on a single time step"));
        }

        let mut ch_usize = [0usize; K_NUM_ENCODER + 1];
        for i in 0..=K_NUM_ENCODER {
            ch_usize[i] = channels[i] as usize;
        }
        let mut st_usize = [0usize; K_NUM_ENCODER];
        for i in 0..K_NUM_ENCODER {
            st_usize[i] = strides[i] as usize;
        }

        Ok(HParams {
            sample_rate: sample_rate as usize,
            n_fft: n_fft as usize,
            hop: hop as usize,
            frame_samples: frame_samples as usize,
            context_samples: context_samples as usize,
            reflect_pad: reflect_pad as usize,
            channels: ch_usize,
            strides: st_usize,
            hidden: hidden as usize,
            n_bins: n_bins as usize,
            chunk: chunk as usize,
            padded: padded as usize,
            t_len,
        })
    }
}

fn req_i32_kv(gguf: &GgufFile, key: &str) -> Result<i32, SessionError> {
    if let Some(v) = gguf.get_u32(key) {
        return i32::try_from(v).map_err(|_| {
            SessionError::Other(format!("silero_vad: KV '{key}' overflows i32: {v}"))
        });
    }
    if let Some(v) = gguf.get_i32(key) {
        return Ok(v);
    }
    Err(SessionError::Gguf(GgufError::MissingKey(key.to_string())))
}

fn req_i32_array(gguf: &GgufFile, key: &str, expected_len: usize) -> Result<Vec<i32>, SessionError> {
    let arr = gguf
        .get_i32_array(key)
        .ok_or_else(|| SessionError::Gguf(GgufError::MissingKey(key.to_string())))?;
    if arr.len() != expected_len {
        return Err(SessionError::Other(format!(
            "silero_vad: KV '{key}' expected length {expected_len}, found {}",
            arr.len()
        )));
    }
    Ok(arr)
}

fn load_checked_f32(
    gguf: &GgufFile,
    name: &str,
    expected_dims: &[usize],
) -> Result<Vec<f32>, SessionError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| SessionError::Gguf(GgufError::UnknownTensor(name.to_string())))?;
    if info.dims.as_slice() != expected_dims {
        return Err(SessionError::Other(format!(
            "silero_vad: tensor '{name}' expected dims {expected_dims:?}, found {:?}",
            info.dims
        )));
    }
    Ok(gguf.load_f32(name)?)
}

// ---- Derived weight helpers -------------------------------------------------

/// Transpose a row-major `[rows, cols]` matrix into `[cols, rows]`.
fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row_off = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_off + c];
        }
    }
    dst
}

/// Unroll a 1D convolution (kernel = 3, pad = 1, stride) over `t_in` time steps
/// into a dense matrix `W_t` of shape `[t_in * ic, t_out * oc]` (pre-transposed
/// for `x @ W_t + b`) and repeated bias `b` of shape `[t_out * oc]`.
///
/// `conv_w` is in ggml flat order `[oc][ic][k]` (ne = `[K, IC, OC]`).
fn build_dense_conv(
    conv_w: &[f32],
    conv_b: &[f32],
    ic: usize,
    oc: usize,
    t_in: usize,
    t_out: usize,
    stride: usize,
) -> (Vec<f32>, Vec<f32>) {
    let in_dim = t_in * ic;
    let out_dim = t_out * oc;
    let mut dense_w_t = vec![0.0f32; in_dim * out_dim];
    let mut dense_b = vec![0.0f32; out_dim];

    for to in 0..t_out {
        for o in 0..oc {
            let col = to * oc + o;
            dense_b[col] = conv_b[o];
            for k in 0..K_KERNEL {
                let ti = (to * stride) as isize + k as isize - 1;
                if ti < 0 || ti >= t_in as isize {
                    continue;
                }
                let ti = ti as usize;
                for c in 0..ic {
                    let row = ti * ic + c;
                    dense_w_t[row * out_dim + col] = conv_w[(o * ic + c) * K_KERNEL + k];
                }
            }
        }
    }

    (dense_w_t, dense_b)
}

// ---- Model & Session --------------------------------------------------------

struct HostDecoder {
    /// `W_hh` transposed to `[H][4H]` (row `j` holds weights multiplied by `h[j]`).
    w_hh_t: Vec<f32>,
    /// Head projection weights `[H]`.
    head_w: Vec<f32>,
    /// Head scalar bias.
    head_b: f32,
}

struct RecurrentState {
    h: Vec<f32>,
    c: Vec<f32>,
    context: Vec<f32>,
    chunk_buf: Vec<f32>,
    gates: Vec<f32>,
}

impl RecurrentState {
    fn new(hp: &HParams) -> Self {
        Self {
            h: vec![0.0; hp.hidden],
            c: vec![0.0; hp.hidden],
            context: vec![0.0; hp.context_samples],
            chunk_buf: vec![0.0; hp.padded],
            gates: vec![0.0; 4 * hp.hidden],
        }
    }

    fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.context.fill(0.0);
        self.chunk_buf.fill(0.0);
        self.gates.fill(0.0);
    }
}

/// Silero VAD session (tensor graph for batched STFT + Conv1d encoder + LSTM
/// input projection; host f32 for the recurrent LSTMCell + sigmoid head).
pub struct SileroVad<B: Backend> {
    hp: HParams,
    device: B::Device,
    /// `[n_fft, 2 * n_bins]` (transposed from file `[2 * n_bins, n_fft]`).
    stft_basis_t: Tensor<B, 2>,
    /// Unrolled encoder conv weights, each `[t_in * ic, t_out * oc]`.
    dense_w_t: [Tensor<B, 2>; K_NUM_ENCODER],
    /// Unrolled encoder conv biases, each `[1, t_out * oc]`.
    dense_b: [Tensor<B, 2>; K_NUM_ENCODER],
    /// `[channels[4], 4 * H]` (transposed from file `[4 * H, channels[4]]`).
    lstm_w_ih_t: Tensor<B, 2>,
    /// `[1, 4 * H]` folded `bias_ih + bias_hh`.
    lstm_b: Tensor<B, 2>,
    host: HostDecoder,
    state: RecurrentState,
}

impl<B: Backend> SileroVad<B> {
    /// Load Silero VAD weights and hyperparameters from a GGUF file.
    pub fn load(gguf: &GgufFile, device: &B::Device) -> Result<Self, SessionError> {
        let hp = HParams::from_gguf(gguf)?;
        let h = hp.hidden;

        // 1. STFT basis: ggml ne [n_fft, 2 * n_bins] -> flat [2 * n_bins, n_fft]
        let stft_basis = load_checked_f32(gguf, "frontend.stft_basis", &[hp.n_fft, 2 * hp.n_bins])?;

        // 2. Four encoder conv layers
        let mut conv_w = Vec::with_capacity(K_NUM_ENCODER);
        let mut conv_b = Vec::with_capacity(K_NUM_ENCODER);
        for i in 0..K_NUM_ENCODER {
            let w_name = format!("enc.{i}.conv.weight");
            let b_name = format!("enc.{i}.conv.bias");
            conv_w.push(load_checked_f32(
                gguf,
                &w_name,
                &[K_KERNEL, hp.channels[i], hp.channels[i + 1]],
            )?);
            conv_b.push(load_checked_f32(gguf, &b_name, &[hp.channels[i + 1]])?);
        }

        // 3. LSTM weights and biases
        let lstm_w_ih =
            load_checked_f32(gguf, "lstm.weight_ih", &[hp.channels[K_NUM_ENCODER], 4 * h])?;
        let lstm_w_hh = load_checked_f32(gguf, "lstm.weight_hh", &[h, 4 * h])?;
        let lstm_b_ih = load_checked_f32(gguf, "lstm.bias_ih", &[4 * h])?;
        let lstm_b_hh = load_checked_f32(gguf, "lstm.bias_hh", &[4 * h])?;

        // 4. Classification head
        let head_w = load_checked_f32(gguf, "head.weight", &[h])?;
        let head_b = load_checked_f32(gguf, "head.bias", &[1])?;

        Self::from_raw_weights(
            hp,
            device,
            &stft_basis,
            &conv_w,
            &conv_b,
            &lstm_w_ih,
            &lstm_w_hh,
            &lstm_b_ih,
            &lstm_b_hh,
            &head_w,
            head_b[0],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_raw_weights(
        hp: HParams,
        device: &B::Device,
        stft_basis: &[f32],
        conv_w: &[Vec<f32>],
        conv_b: &[Vec<f32>],
        lstm_w_ih: &[f32],
        lstm_w_hh: &[f32],
        lstm_b_ih: &[f32],
        lstm_b_hh: &[f32],
        head_w: &[f32],
        head_b: f32,
    ) -> Result<Self, SessionError> {
        let h = hp.hidden;

        let basis_t = transpose_2d(stft_basis, 2 * hp.n_bins, hp.n_fft);
        let stft_basis_t = Tensor::<B, 2>::from_data(
            TensorData::new(basis_t, [hp.n_fft, 2 * hp.n_bins]),
            device,
        );

        let mut dense_w_vec = Vec::with_capacity(K_NUM_ENCODER);
        let mut dense_b_vec = Vec::with_capacity(K_NUM_ENCODER);
        for i in 0..K_NUM_ENCODER {
            let ic = hp.channels[i];
            let oc = hp.channels[i + 1];
            let t_in = hp.t_len[i];
            let t_out = hp.t_len[i + 1];
            let (dw_t, db) =
                build_dense_conv(&conv_w[i], &conv_b[i], ic, oc, t_in, t_out, hp.strides[i]);
            dense_w_vec.push(Tensor::<B, 2>::from_data(
                TensorData::new(dw_t, [t_in * ic, t_out * oc]),
                device,
            ));
            dense_b_vec.push(Tensor::<B, 2>::from_data(
                TensorData::new(db, [1, t_out * oc]),
                device,
            ));
        }
        let dense_w_t: [Tensor<B, 2>; K_NUM_ENCODER] = dense_w_vec
            .try_into()
            .map_err(|_| SessionError::Other("silero_vad: encoder weight count mismatch".into()))?;
        let dense_b: [Tensor<B, 2>; K_NUM_ENCODER] = dense_b_vec
            .try_into()
            .map_err(|_| SessionError::Other("silero_vad: encoder bias count mismatch".into()))?;

        let in_ch = hp.channels[K_NUM_ENCODER];
        let w_ih_t = transpose_2d(lstm_w_ih, 4 * h, in_ch);
        let lstm_w_ih_t =
            Tensor::<B, 2>::from_data(TensorData::new(w_ih_t, [in_ch, 4 * h]), device);

        let lstm_b_data: Vec<f32> = lstm_b_ih
            .iter()
            .zip(lstm_b_hh.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let lstm_b = Tensor::<B, 2>::from_data(TensorData::new(lstm_b_data, [1, 4 * h]), device);

        // Host recurrence: W_hh [4H, H] transposed to [H, 4H].
        let w_hh_t = transpose_2d(lstm_w_hh, 4 * h, h);
        let host = HostDecoder {
            w_hh_t,
            head_w: head_w.to_vec(),
            head_b,
        };
        let state = RecurrentState::new(&hp);

        Ok(Self {
            hp,
            device: device.clone(),
            stft_basis_t,
            dense_w_t,
            dense_b,
            lstm_w_ih_t,
            lstm_b,
            host,
            state,
        })
    }

    /// Reset the stream's recurrent LSTM state and audio context to zero.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Frame size in samples at 16 kHz (512 for Silero VAD v6.2).
    pub fn frame_samples(&self) -> usize {
        self.hp.frame_samples
    }

    /// Score `n_frames` consecutive whole frames (`pcm.len() >= n_frames * frame_samples`)
    /// as a continuation of the current stream, returning one speech probability per frame.
    pub fn score_frames(&mut self, pcm: &[f32], n_frames: usize) -> Result<Vec<f32>, SessionError> {
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let needed = n_frames * self.hp.frame_samples;
        if pcm.len() < needed {
            return Err(SessionError::Other(format!(
                "silero_vad: need {needed} samples for {n_frames} frames, got {}",
                pcm.len()
            )));
        }

        let mut probs = vec![0.0f32; n_frames];
        let mut windows = Vec::new();

        let mut f0 = 0usize;
        while f0 < n_frames {
            let n = (n_frames - f0).min(K_BLOCK_FRAMES);
            let pcm_slice = &pcm[f0 * self.hp.frame_samples..(f0 + n) * self.hp.frame_samples];

            build_windows(&mut self.state, &self.hp, pcm_slice, n, &mut windows);
            let gates_in = self.encode_block(&windows, n)?;
            decode_block(&mut self.state, &self.host, self.hp.hidden, &gates_in, n, &mut probs[f0..f0 + n]);

            f0 += n;
        }

        Ok(probs)
    }

    /// Batched encoder graph over `n` frames: STFT magnitude -> 4x (DenseConv + ReLU)
    /// -> LSTM input gate projection (`W_ih x + b_ih + b_hh`).
    fn encode_block(&self, windows: &[f32], n: usize) -> Result<Vec<f32>, SessionError> {
        let t0 = self.hp.t_len[0];
        let n_win = n * t0;
        let n_bins = self.hp.n_bins;

        let win_t = Tensor::<B, 2>::from_data(
            TensorData::new(windows.to_vec(), [n_win, self.hp.n_fft]),
            &self.device,
        );

        // STFT: [n_win, n_fft] @ [n_fft, 2 * n_bins] -> [n_win, 2 * n_bins]
        let spec = win_t.mm(self.stft_basis_t.clone());
        let mag = magnitude(spec, n_bins);

        // 4 unrolled Conv1d (k=3, pad=1) + ReLU stages
        let mut x = mag.reshape([n, t0 * n_bins]);
        for i in 0..K_NUM_ENCODER {
            x = crate::fast_ops::matmul_add(x, &self.dense_w_t[i], &self.dense_b[i]);
            x = relu(x);
        }

        // LSTM input projection: [n, C4] @ [C4, 4H] + [1, 4H] -> [n, 4H]
        let gates_in = crate::fast_ops::matmul_add(x, &self.lstm_w_ih_t, &self.lstm_b);
        gates_in
            .into_data()
            .to_vec::<f32>()
            .map_err(|e| SessionError::Other(format!("silero_vad: tensor readback failed: {e:?}")))
    }
}

/// Build STFT windows `[n, t_len[0], n_fft]` for `n` consecutive frames,
/// advancing `state.context` with each frame's tail.
fn build_windows(
    state: &mut RecurrentState,
    hp: &HParams,
    pcm: &[f32],
    n: usize,
    out: &mut Vec<f32>,
) {
    let ctx_n = hp.context_samples;
    let chunk = hp.chunk;
    let t0 = hp.t_len[0];
    out.clear();
    out.reserve(n * t0 * hp.n_fft);

    for f in 0..n {
        let frame = &pcm[f * hp.frame_samples..(f + 1) * hp.frame_samples];
        // chunk = [context | frame]
        state.chunk_buf[..ctx_n].copy_from_slice(&state.context);
        state.chunk_buf[ctx_n..chunk].copy_from_slice(frame);
        // torch "reflect" pad on the right (edge sample not repeated)
        for j in 0..hp.reflect_pad {
            state.chunk_buf[chunk + j] = state.chunk_buf[chunk - 2 - j];
        }
        for t in 0..t0 {
            let start = t * hp.hop;
            out.extend_from_slice(&state.chunk_buf[start..start + hp.n_fft]);
        }
        // Next frame's context is this chunk's tail.
        state
            .context
            .copy_from_slice(&state.chunk_buf[chunk - ctx_n..chunk]);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Recurrent LSTMCell + ReLU + sigmoid head on the host over `n` frames.
///
/// Gate order (PyTorch `lstm_cell`): i, f, g, o.
fn decode_block(
    state: &mut RecurrentState,
    host: &HostDecoder,
    hidden: usize,
    gates_in: &[f32],
    n: usize,
    probs: &mut [f32],
) {
    let g_dim = 4 * hidden;
    let w_hh = &host.w_hh_t;
    let hw = &host.head_w;
    debug_assert_eq!(g_dim % K_TILE, 0);

    for f in 0..n {
        let gin = &gates_in[f * g_dim..(f + 1) * g_dim];
        // gates = gates_in + W_hh h, tiled by K_TILE across the H-long reduction.
        let mut g0 = 0;
        while g0 < g_dim {
            let mut acc = [0.0f32; K_TILE];
            acc.copy_from_slice(&gin[g0..g0 + K_TILE]);
            for j in 0..hidden {
                let hj = state.h[j];
                let row = &w_hh[j * g_dim + g0..j * g_dim + g0 + K_TILE];
                for u in 0..K_TILE {
                    acc[u] += row[u] * hj;
                }
            }
            state.gates[g0..g0 + K_TILE].copy_from_slice(&acc);
            g0 += K_TILE;
        }

        let mut logit = 0.0f32;
        for j in 0..hidden {
            let i_t = sigmoid(state.gates[j]);
            let f_t = sigmoid(state.gates[hidden + j]);
            let g_t = state.gates[2 * hidden + j].tanh();
            let o_t = sigmoid(state.gates[3 * hidden + j]);
            state.c[j] = f_t * state.c[j] + i_t * g_t;
            state.h[j] = o_t * state.c[j].tanh();
            if state.h[j] > 0.0 {
                logit += hw[j] * state.h[j];
            }
        }
        probs[f] = sigmoid(logit + host.head_b);
    }
}

// ---- VAD probability -> segment post-processing (transcribe-vad.cpp) --------

#[derive(Debug, Clone)]
struct ResolvedVadParams {
    threshold: f64,
    neg_threshold: f64,
    min_speech_ms: i64,
    min_silence_ms: i64,
    speech_pad_ms: i64,
    max_speech_ms: i64,
    min_silence_at_max_speech_ms: i64,
    use_max_possible_silence: bool,
}

fn resolve_vad_params(params: &VadParams) -> Result<ResolvedVadParams, SessionError> {
    let thr = params.threshold;
    let neg = params.neg_threshold;
    if !thr.is_finite() || !neg.is_finite() || !(0.0..=1.0).contains(&thr) || neg > thr {
        return Err(SessionError::Other(format!(
            "silero_vad: invalid thresholds (threshold={thr}, neg_threshold={neg})"
        )));
    }
    if params.min_speech_ms < 0
        || params.min_silence_ms < 0
        || params.speech_pad_ms < 0
        || params.max_speech_ms < 0
    {
        return Err(SessionError::Other(
            "silero_vad: negative duration parameter in VadParams".into(),
        ));
    }
    Ok(ResolvedVadParams {
        threshold: thr,
        neg_threshold: if neg < 0.0 {
            (thr - 0.15).max(0.01)
        } else {
            neg
        },
        min_speech_ms: params.min_speech_ms,
        min_silence_ms: params.min_silence_ms,
        speech_pad_ms: params.speech_pad_ms,
        max_speech_ms: params.max_speech_ms,
        min_silence_at_max_speech_ms: 98,
        use_max_possible_silence: true,
    })
}

/// Line-by-line port of `transcribe::vad_probs_to_segments` (adapted from
/// `silero_vad.utils_vad.get_speech_timestamps_from_probs` v6.2.3).
fn vad_probs_to_segments(
    probs: &[f32],
    n_samples: i64,
    frame_samples: i64,
    p: &ResolvedVadParams,
) -> Vec<VadSegment> {
    let mut out: Vec<VadSegment> = Vec::new();
    let window = frame_samples;

    let min_speech_samples = K_SAMPLE_RATE * (p.min_speech_ms as f64) / 1000.0;
    let speech_pad_samples = K_SAMPLE_RATE * (p.speech_pad_ms as f64) / 1000.0;
    let max_speech_samples = if p.max_speech_ms > 0 {
        K_SAMPLE_RATE * ((p.max_speech_ms as f64) / 1000.0)
            - (window as f64)
            - 2.0 * speech_pad_samples
    } else {
        f64::INFINITY
    };
    let min_silence_samples = K_SAMPLE_RATE * (p.min_silence_ms as f64) / 1000.0;
    let min_silence_samples_at_max_speech =
        K_SAMPLE_RATE * (p.min_silence_at_max_speech_ms as f64) / 1000.0;

    #[derive(Clone, Copy)]
    struct PossibleEnd {
        end: i64,
        dur: i64,
    }

    let mut triggered = false;
    let mut cur = VadSegment {
        start_sample: 0,
        end_sample: 0,
    };
    let mut cur_has = false;
    let mut temp_end: i64 = 0;
    let mut prev_end: i64 = 0;
    let mut next_start: i64 = 0;
    let mut possible_ends: Vec<PossibleEnd> = Vec::new();

    for (idx, &raw_prob) in probs.iter().enumerate() {
        let prob = raw_prob as f64;
        let cur_sample = window * (idx as i64);

        // Speech returns after a temp_end: record the silence if long enough.
        if prob >= p.threshold && temp_end != 0 {
            let sil_dur = cur_sample - temp_end;
            if (sil_dur as f64) > min_silence_samples_at_max_speech {
                possible_ends.push(PossibleEnd {
                    end: temp_end,
                    dur: sil_dur,
                });
            }
            temp_end = 0;
            if next_start < prev_end {
                next_start = cur_sample;
            }
        }

        // Start of speech.
        if prob >= p.threshold && !triggered {
            triggered = true;
            cur.start_sample = cur_sample;
            cur_has = true;
            continue;
        }

        // Max speech length reached: decide where to cut.
        if triggered && ((cur_sample - cur.start_sample) as f64) > max_speech_samples {
            if p.use_max_possible_silence && !possible_ends.is_empty() {
                let mut best = 0usize;
                for k in 1..possible_ends.len() {
                    if possible_ends[k].dur > possible_ends[best].dur {
                        best = k;
                    }
                }
                prev_end = possible_ends[best].end;
                let dur = possible_ends[best].dur;
                cur.end_sample = prev_end;
                out.push(cur.clone());
                cur = VadSegment {
                    start_sample: 0,
                    end_sample: 0,
                };
                cur_has = false;
                next_start = prev_end + dur;

                if next_start < prev_end + cur_sample {
                    cur.start_sample = next_start;
                    cur_has = true;
                } else {
                    triggered = false;
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
            } else if prev_end != 0 {
                cur.end_sample = prev_end;
                out.push(cur.clone());
                cur = VadSegment {
                    start_sample: 0,
                    end_sample: 0,
                };
                cur_has = false;
                if next_start < prev_end {
                    triggered = false;
                } else {
                    cur.start_sample = next_start;
                    cur_has = true;
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
            } else {
                cur.end_sample = cur_sample;
                out.push(cur.clone());
                cur = VadSegment {
                    start_sample: 0,
                    end_sample: 0,
                };
                cur_has = false;
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                triggered = false;
                possible_ends.clear();
                continue;
            }
        }

        // Silence while in speech.
        if prob < p.neg_threshold && triggered {
            if temp_end == 0 {
                temp_end = cur_sample;
            }
            let sil_dur_now = cur_sample - temp_end;

            if !p.use_max_possible_silence
                && (sil_dur_now as f64) > min_silence_samples_at_max_speech
            {
                prev_end = temp_end;
            }

            if (sil_dur_now as f64) < min_silence_samples {
                continue;
            }
            cur.end_sample = temp_end;
            if ((cur.end_sample - cur.start_sample) as f64) > min_speech_samples {
                out.push(cur.clone());
            }
            cur = VadSegment {
                start_sample: 0,
                end_sample: 0,
            };
            cur_has = false;
            prev_end = 0;
            next_start = 0;
            temp_end = 0;
            triggered = false;
            possible_ends.clear();
            continue;
        }
    }

    if cur_has && ((n_samples - cur.start_sample) as f64) > min_speech_samples {
        cur.end_sample = n_samples;
        out.push(cur);
    }

    // Padding (speech_pad_samples is integral: 16 * ms).
    let pad = speech_pad_samples as i64;
    let len = out.len();
    for i in 0..len {
        if i == 0 {
            out[i].start_sample = (out[i].start_sample - pad).max(0);
        }
        if i + 1 != len {
            let silence = out[i + 1].start_sample - out[i].end_sample;
            if silence < 2 * pad {
                let half = silence.div_euclid(2);
                out[i].end_sample += half;
                out[i + 1].start_sample = (out[i + 1].start_sample - half).max(0);
            } else {
                out[i].end_sample = (out[i].end_sample + pad).min(n_samples);
                out[i + 1].start_sample = (out[i + 1].start_sample - pad).max(0);
            }
        } else {
            out[i].end_sample = (out[i].end_sample + pad).min(n_samples);
        }
    }

    out
}

// ---- Session trait ----------------------------------------------------------

impl<B: Backend> Session for SileroVad<B> {
    fn arch(&self) -> &'static str {
        "silero_vad"
    }

    fn supports(&self, feature: Feature) -> bool {
        matches!(feature, Feature::Timestamps)
    }

    fn vad(&mut self, audio: &[f32], params: &VadParams) -> Result<Vec<VadSegment>, SessionError> {
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        if audio.iter().any(|x| !x.is_finite()) {
            return Err(SessionError::Other("silero_vad: non-finite PCM sample".into()));
        }
        let resolved = resolve_vad_params(params)?;

        self.reset();

        let frame = self.hp.frame_samples;
        let n_samples = audio.len();
        let n_full = n_samples / frame;
        let n_tail = n_samples - n_full * frame;

        let mut probs = self.score_frames(&audio[..n_full * frame], n_full)?;
        if n_tail > 0 {
            let mut last = vec![0.0f32; frame];
            last[..n_tail].copy_from_slice(&audio[n_full * frame..]);
            let tail_prob = self.score_frames(&last, 1)?;
            probs.extend_from_slice(&tail_prob);
        }

        self.reset();

        Ok(vad_probs_to_segments(
            &probs,
            n_samples as i64,
            frame as i64,
            &resolved,
        ))
    }

    fn run(&mut self, audio: &[f32], _params: &RunParams) -> Result<Transcript, SessionError> {
        let t0 = Instant::now();
        let vad_segments = self.vad(audio, &VadParams::default())?;
        let decode_secs = t0.elapsed().as_secs_f64();
        let sr = self.hp.sample_rate as f64;

        let mut segments = Vec::with_capacity(vad_segments.len());
        let mut lines = Vec::with_capacity(vad_segments.len());
        for seg in vad_segments {
            let start = seg.start_sample as f64 / sr;
            let end = seg.end_sample as f64 / sr;
            let text = format!("[{start:.2}s - {end:.2}s] speech");
            lines.push(text.clone());
            segments.push(Segment {
                start,
                end,
                text,
                words: Vec::new(),
                speaker: None,
            });
        }

        Ok(Transcript {
            text: lines.join("\n"),
            raw_text: None,
            segments,
            tokens: Vec::new(),
            language: None,
            tokens_per_second: 0.0,
            decode_secs,
        })
    }
}


/// `sqrt(re^2 + im^2)` of rows that hold `n_bins` real parts and then the imaginary ones.
fn magnitude<B: Backend>(spec: Tensor<B, 2>, n_bins: usize) -> Tensor<B, 2> {
    let [rows, _] = spec.dims();
    if crate::fast_linear::is_gpu_backend::<B>() {
        let y = transcribe_core::tensor::wgsl::elementwise(
            "magnitude",
            &[&spec.forja()],
            &[n_bins as u32],
            "",
            "let at = i + i / param(0u) * param(0u);\nlet re = a[at]; let im = a[at + param(0u)];\no[i] = sqrt(re * re + im * im);",
            &[rows, n_bins],
        );
        return Tensor::from_forja(y, &spec.device());
    }
    let re = spec.clone().slice([0..rows, 0..n_bins]);
    let im = spec.slice([0..rows, n_bins..2 * n_bins]);
    (re.clone() * re + im.clone() * im).sqrt()
}
// ---- Unit tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::Cpu;

    type TestBackend = Cpu;

    fn standard_silero_hparams() -> HParams {
        HParams::validate_and_derive(
            16000,
            256,
            128,
            512,
            64,
            64,
            128,
            [129, 128, 64, 64, 128],
            [1, 2, 2, 1],
        )
        .expect("standard Silero VAD v6.2 hparams must be valid")
    }

    #[test]
    fn hparams_standard_silero_v6_2() {
        let hp = standard_silero_hparams();
        assert_eq!(hp.n_bins, 129);
        assert_eq!(hp.chunk, 576);
        assert_eq!(hp.padded, 640);
        assert_eq!(hp.t_len, [4, 4, 2, 1, 1]);
    }

    #[test]
    fn hparams_rejects_invalid_configs() {
        // Wrong sample rate
        assert!(HParams::validate_and_derive(
            8000, 256, 128, 512, 64, 64, 128, [129, 128, 64, 64, 128], [1, 2, 2, 1]
        )
        .is_err());
        // Odd n_fft
        assert!(HParams::validate_and_derive(
            16000, 255, 128, 512, 64, 64, 128, [128, 128, 64, 64, 128], [1, 2, 2, 1]
        )
        .is_err());
        // reflect_pad >= chunk
        assert!(HParams::validate_and_derive(
            16000, 256, 128, 512, 64, 576, 128, [129, 128, 64, 64, 128], [1, 2, 2, 1]
        )
        .is_err());
        // hidden not a multiple of 8
        assert!(HParams::validate_and_derive(
            16000, 256, 128, 512, 64, 64, 12, [129, 128, 64, 64, 128], [1, 2, 2, 1]
        )
        .is_err());
        // Encoder does not collapse to 1 time step
        assert!(HParams::validate_and_derive(
            16000, 256, 128, 512, 64, 64, 128, [129, 128, 64, 64, 128], [1, 1, 1, 1]
        )
        .is_err());
    }

    #[test]
    fn build_windows_reflect_pad_and_context_carryover() {
        // Tiny config: n_fft=4, hop=2, frame=6, ctx=2, reflect=2 -> chunk=8, padded=10, t0=4
        let hp = HParams::validate_and_derive(
            16000,
            4,
            2,
            6,
            2,
            2,
            8,
            [3, 4, 4, 4, 8],
            [1, 2, 2, 1],
        )
        .unwrap();
        let mut state = RecurrentState::new(&hp);
        let pcm: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let mut out = Vec::new();
        build_windows(&mut state, &hp, &pcm, 2, &mut out);

        // Frame 0: ctx=[0, 0], frame=[1, 2, 3, 4, 5, 6]
        // chunk = [0, 0, 1, 2, 3, 4, 5, 6]
        // reflect_pad(2) without repeating edge: [5, 4]
        // padded = [0, 0, 1, 2, 3, 4, 5, 6, 5, 4]
        // Windows (n_fft=4, hop=2):
        //   t=0: [0, 0, 1, 2]
        //   t=1: [1, 2, 3, 4]
        //   t=2: [3, 4, 5, 6]
        //   t=3: [5, 6, 5, 4]
        let expected_f0 = [0.0, 0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0, 5.0, 4.0];
        assert_eq!(&out[..16], &expected_f0);

        // Frame 1: ctx=[5, 6], frame=[7, 8, 9, 10, 11, 12]
        // reflect_pad(2): [11, 10]
        // padded = [5, 6, 7, 8, 9, 10, 11, 12, 11, 10]
        let expected_f1 = [5.0, 6.0, 7.0, 8.0, 7.0, 8.0, 9.0, 10.0, 9.0, 10.0, 11.0, 12.0, 11.0, 12.0, 11.0, 10.0];
        assert_eq!(&out[16..32], &expected_f1);
        assert_eq!(state.context, vec![11.0, 12.0]);
    }

    #[test]
    fn dense_conv_matches_direct_conv1d() {
        let ic = 3;
        let oc = 4;
        let t_in = 5;
        for stride in [1usize, 2] {
            let t_out = (t_in + 2 - K_KERNEL) / stride + 1;
            let conv_w: Vec<f32> = (0..oc * ic * K_KERNEL)
                .map(|i| ((i as f32) * 0.13 - 1.0).sin())
                .collect();
            let conv_b: Vec<f32> = (0..oc).map(|i| 0.25 * (i as f32) - 0.3).collect();
            let x: Vec<f32> = (0..t_in * ic).map(|i| (i as f32) * 0.17 - 0.5).collect();

            let (dw_t, db) = build_dense_conv(&conv_w, &conv_b, ic, oc, t_in, t_out, stride);

            // Dense matmul: y_dense[col] = db[col] + sum_row x[row] * dw_t[row * out_dim + col]
            let out_dim = t_out * oc;
            let mut y_dense = db.clone();
            for row in 0..t_in * ic {
                for col in 0..out_dim {
                    y_dense[col] += x[row] * dw_t[row * out_dim + col];
                }
            }

            // Direct conv1d reference
            let mut y_ref = vec![0.0f32; out_dim];
            for to in 0..t_out {
                for o in 0..oc {
                    let mut acc = conv_b[o];
                    for k in 0..K_KERNEL {
                        let ti = (to * stride) as isize + k as isize - 1;
                        if ti >= 0 && ti < t_in as isize {
                            for c in 0..ic {
                                acc += x[ti as usize * ic + c]
                                    * conv_w[(o * ic + c) * K_KERNEL + k];
                            }
                        }
                    }
                    y_ref[to * oc + o] = acc;
                }
            }

            for (a, b) in y_dense.iter().zip(y_ref.iter()) {
                assert!((a - b).abs() < 1e-5, "stride={stride}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn forward_matches_reference_and_streaming_equivalence() {
        // Small valid architecture: n_fft=8, hop=4, frame=16, ctx=4, reflect=4
        // chunk=20, padded=24, t_len=[5, 5, 3, 2, 1] with strides [1, 2, 2, 2]
        let hp = HParams::validate_and_derive(
            16000,
            8,
            4,
            16,
            4,
            4,
            8,
            [5, 6, 4, 4, 8],
            [1, 2, 2, 2],
        )
        .unwrap();
        assert_eq!(hp.t_len, [5, 5, 3, 2, 1]);

        let det = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.37).sin() * 0.25).collect()
        };

        let stft_basis = det(2 * hp.n_bins * hp.n_fft, 1.0);
        let mut conv_w = Vec::new();
        let mut conv_b = Vec::new();
        for i in 0..K_NUM_ENCODER {
            conv_w.push(det(hp.channels[i + 1] * hp.channels[i] * K_KERNEL, 10.0 + i as f32));
            conv_b.push(det(hp.channels[i + 1], 20.0 + i as f32));
        }
        let lstm_w_ih = det(4 * hp.hidden * hp.channels[K_NUM_ENCODER], 30.0);
        let lstm_w_hh = det(4 * hp.hidden * hp.hidden, 40.0);
        let lstm_b_ih = det(4 * hp.hidden, 50.0);
        let lstm_b_hh = det(4 * hp.hidden, 60.0);
        let head_w = det(hp.hidden, 70.0);
        let head_b = 0.15f32;

        let device = <TestBackend as Backend>::Device::default();
        let mut model = SileroVad::<TestBackend>::from_raw_weights(
            hp.clone(),
            &device,
            &stft_basis,
            &conv_w,
            &conv_b,
            &lstm_w_ih,
            &lstm_w_hh,
            &lstm_b_ih,
            &lstm_b_hh,
            &head_w,
            head_b,
        )
        .unwrap();

        let n_frames = 5;
        let pcm: Vec<f32> = (0..n_frames * hp.frame_samples)
            .map(|i| (i as f32 * 0.11).cos() * 0.5)
            .collect();

        // Batch scoring
        let probs_batch = model.score_frames(&pcm, n_frames).unwrap();
        assert_eq!(probs_batch.len(), n_frames);
        for &p in &probs_batch {
            assert!((0.0..=1.0).contains(&p), "prob out of range: {p}");
        }

        // Streaming frame-by-frame scoring must match batch scoring
        model.reset();
        let mut probs_stream = Vec::new();
        for f in 0..n_frames {
            let p = model
                .score_frames(&pcm[f * hp.frame_samples..(f + 1) * hp.frame_samples], 1)
                .unwrap();
            probs_stream.push(p[0]);
        }
        for (a, b) in probs_batch.iter().zip(probs_stream.iter()) {
            assert!((a - b).abs() < 1e-5, "batch vs stream mismatch: {a} vs {b}");
        }

        // Direct naive CPU reference for all frames
        let mut h = vec![0.0f32; hp.hidden];
        let mut c = vec![0.0f32; hp.hidden];
        let mut ctx = vec![0.0f32; hp.context_samples];
        for f in 0..n_frames {
            let frame = &pcm[f * hp.frame_samples..(f + 1) * hp.frame_samples];
            let mut buf = vec![0.0f32; hp.padded];
            buf[..hp.context_samples].copy_from_slice(&ctx);
            buf[hp.context_samples..hp.chunk].copy_from_slice(frame);
            for j in 0..hp.reflect_pad {
                buf[hp.chunk + j] = buf[hp.chunk - 2 - j];
            }
            ctx.copy_from_slice(&buf[hp.chunk - hp.context_samples..hp.chunk]);

            // STFT magnitude
            let mut feat = vec![0.0f32; hp.t_len[0] * hp.n_bins];
            for t in 0..hp.t_len[0] {
                let win = &buf[t * hp.hop..t * hp.hop + hp.n_fft];
                for b in 0..hp.n_bins {
                    let mut re = 0.0f32;
                    let mut im = 0.0f32;
                    for k in 0..hp.n_fft {
                        re += win[k] * stft_basis[b * hp.n_fft + k];
                        im += win[k] * stft_basis[(hp.n_bins + b) * hp.n_fft + k];
                    }
                    feat[t * hp.n_bins + b] = (re * re + im * im).sqrt();
                }
            }

            // 4x Conv1d + ReLU
            for i in 0..K_NUM_ENCODER {
                let ic = hp.channels[i];
                let oc = hp.channels[i + 1];
                let t_in = hp.t_len[i];
                let t_out = hp.t_len[i + 1];
                let mut next = vec![0.0f32; t_out * oc];
                for to in 0..t_out {
                    for o in 0..oc {
                        let mut acc = conv_b[i][o];
                        for k in 0..K_KERNEL {
                            let ti = (to * hp.strides[i]) as isize + k as isize - 1;
                            if ti >= 0 && ti < t_in as isize {
                                for ch in 0..ic {
                                    acc += feat[ti as usize * ic + ch]
                                        * conv_w[i][(o * ic + ch) * K_KERNEL + k];
                                }
                            }
                        }
                        next[to * oc + o] = acc.max(0.0);
                    }
                }
                feat = next;
            }

            // LSTMCell
            let h_dim = hp.hidden;
            let mut gates = vec![0.0f32; 4 * h_dim];
            for g in 0..4 * h_dim {
                let mut acc = lstm_b_ih[g] + lstm_b_hh[g];
                for ch in 0..hp.channels[K_NUM_ENCODER] {
                    acc += lstm_w_ih[g * hp.channels[K_NUM_ENCODER] + ch] * feat[ch];
                }
                for j in 0..h_dim {
                    acc += lstm_w_hh[g * h_dim + j] * h[j];
                }
                gates[g] = acc;
            }
            let mut logit = head_b;
            for j in 0..h_dim {
                let i_t = sigmoid(gates[j]);
                let f_t = sigmoid(gates[h_dim + j]);
                let g_t = gates[2 * h_dim + j].tanh();
                let o_t = sigmoid(gates[3 * h_dim + j]);
                c[j] = f_t * c[j] + i_t * g_t;
                h[j] = o_t * c[j].tanh();
                logit += head_w[j] * h[j].max(0.0);
            }
            let p_ref = sigmoid(logit);
            assert!(
                (probs_batch[f] - p_ref).abs() < 1e-5,
                "frame {f}: model={} vs ref={}",
                probs_batch[f],
                p_ref
            );
        }

        // Also exercise Session::run formatting
        let tr = model.run(&pcm, &RunParams::default()).unwrap();
        assert_eq!(model.arch(), "silero_vad");
        assert!(model.supports(Feature::Timestamps));
        assert!(!model.supports(Feature::Streaming));
        assert!(tr.decode_secs >= 0.0);
    }

    #[test]
    fn vad_segmentation_hysteresis_and_padding() {
        // Frame = 512 samples (32 ms at 16 kHz).
        // Build 40 frames (20480 samples = 1.28 s):
        //   0..5:   silence (0.1)
        //   5..15:  speech (0.9)  -> 10 frames = 5120 samples > 4000 (250 ms)
        //   15..25: silence (0.1) -> 10 frames = 5120 samples > 1600 (100 ms)
        //   25..28: short burst (0.9) -> 3 frames = 1536 samples < 4000 (filtered out)
        //   28..40: silence (0.1)
        let mut probs = vec![0.1f32; 40];
        for p in &mut probs[5..15] {
            *p = 0.9;
        }
        for p in &mut probs[25..28] {
            *p = 0.9;
        }

        let p = resolve_vad_params(&VadParams::default()).unwrap();
        let segs = vad_probs_to_segments(&probs, 40 * 512, 512, &p);
        assert_eq!(segs.len(), 1);
        // Raw segment: [5*512, 15*512] = [2560, 7680]
        // Pad = 30 ms * 16 = 480 samples -> [2080, 8160]
        assert_eq!(segs[0].start_sample, 2560 - 480);
        assert_eq!(segs[0].end_sample, 7680 + 480);
    }

    #[test]
    fn vad_segmentation_splits_tight_gap_and_max_speech() {
        // Two speech segments separated by a 5-frame gap (2560 samples) with huge pad (100 ms = 1600 samples)
        // so silence (2560) < 2 * pad (3200) -> each side gets floor_div(2560, 2) = 1280.
        let mut probs = vec![0.1f32; 40];
        for p in &mut probs[2..12] {
            *p = 0.9;
        }
        for p in &mut probs[17..30] {
            *p = 0.9;
        }
        let params = VadParams {
            threshold: 0.5,
            neg_threshold: -1.0,
            min_speech_ms: 100,
            min_silence_ms: 100,
            speech_pad_ms: 100,
            max_speech_ms: 0,
        };
        let resolved = resolve_vad_params(&params).unwrap();
        let segs = vad_probs_to_segments(&probs, 40 * 512, 512, &resolved);
        assert_eq!(segs.len(), 2);
        // First raw: [1024, 6144], second raw: [8704, 15360], gap = 2560 -> half = 1280
        assert_eq!(segs[0].start_sample, 0); // max(0, 1024 - 1600)
        assert_eq!(segs[0].end_sample, 6144 + 1280);
        assert_eq!(segs[1].start_sample, 8704 - 1280);
        assert_eq!(segs[1].end_sample, 15360 + 1600);

        // Invalid params rejected
        let bad = VadParams {
            threshold: 0.5,
            neg_threshold: 0.8,
            ..VadParams::default()
        };
        assert!(resolve_vad_params(&bad).is_err());
    }

    #[test]
    fn vad_segmentation_max_speech_and_clip_end() {
        // 50 frames (1.6 s) of speech with an internal 4-frame dip (128 ms > 98 ms)
        // at frames 20..24, and max_speech_ms = 1000.
        let mut probs = vec![0.9f32; 50];
        for p in &mut probs[20..24] {
            *p = 0.1;
        }
        let params = VadParams {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_ms: 100,
            min_silence_ms: 500, // dip is shorter than min_silence_ms, so recorded in possible_ends
            speech_pad_ms: 0,
            max_speech_ms: 1000,
        };
        let resolved = resolve_vad_params(&params).unwrap();
        let segs = vad_probs_to_segments(&probs, 50 * 512, 512, &resolved);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].start_sample, 0);
        assert_eq!(segs[0].end_sample, 20 * 512);
        assert_eq!(segs[1].start_sample, 24 * 512);
        assert_eq!(segs[1].end_sample, 50 * 512);
    }
}
