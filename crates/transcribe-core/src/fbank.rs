//! Audio frontends: log-mel spectrograms.
//!
//! Port of transcribe.cpp's `transcribe-mel.cpp` (MelFrontend: NeMo /
//! Whisper / Voxtral / SpeechBrain configs) and `transcribe-kaldi-fbank.cpp`
//! (KaldiFbankFrontend: HTK fbank + LFR + CMVN for SenseVoice / FunASR).
//! FFTs are hand-rolled exactly like the C++: mixed-radix fp32 for
//! non-pow2 n_fft (Whisper's 400) and radix-2 fp64 for pow2 (Parakeet's
//! 512).

const K_LOG_EPS: f32 = 5.9604644775390625e-08; // 2^-24
const K_NORM_EPS: f32 = 1.0e-05;
const K_PREEMPHASIS: f32 = 0.97;
const K_MEL_LOW_FREQ: f32 = 20.0;
const K_MEL_EPSILON: f32 = 1.1920928955078125e-07; // FLT_EPSILON

/// STFT input padding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PadMode {
    /// Symmetric reflect-pad by n_fft/2 on both sides (NeMo default).
    #[default]
    Reflect,
    /// Zero-pad by n_fft/2 on both sides (Cohere).
    Constant,
    /// PyTorch center=False: no padding, left-aligned window (LASR/MedASR).
    None,
}

/// STFT window shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindowType {
    /// torch.hann_window(N, periodic=False) — NeMo, Cohere.
    #[default]
    HannSymmetric,
    /// torch.hann_window(N, periodic=True) — Whisper.
    HannPeriodic,
    /// torch.hamming_window(N, periodic=True) — SpeechBrain.
    HammingPeriodic,
}

/// Normalization applied after the log-mel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormalizeMode {
    /// NeMo: per-mel-bin zero-mean / unit-variance (unbiased).
    #[default]
    PerFeature,
    /// Whisper: log10 base, clamp to max-8, then (x+4)/4; drops trailing frame.
    PerUtterance,
    /// Voxtral Realtime: like PerUtterance but a FIXED clamp max (streaming-safe).
    Global,
    /// SpeechBrain: power-to-dB then per-bin mean over all frames (no variance).
    SentenceMean,
    /// No-op: raw log-mel (streaming Conformer variants).
    None,
}

/// Frontend configuration (mirrors the C++ `MelConfig`).
#[derive(Debug, Clone)]
pub struct MelConfig {
    pub sample_rate: usize,
    pub num_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub pre_emphasis: f32,
    pub f_min: f32,
    pub f_max: f32,
    pub pad_mode: PadMode,
    pub window_type: WindowType,
    pub normalize: NormalizeMode,
    /// Fixed log-mel max for NormalizeMode::Global.
    pub global_log_mel_max: f32,
    /// Optional checkpoint-provided Slaney filterbank [num_mels * (n_fft/2+1)].
    pub filterbank: Vec<f32>,
    /// When > 0 and normalize != SentenceMean: log(max(power, clamp_min)).
    pub log_clamp_min: f32,
    /// SentenceMean dynamic-range floor in dB.
    pub top_db: f32,
    /// Newer NeMo (Sortformer): ceil(n/hop) frames instead of floor+1.
    pub nemo_seq_len_ceil: bool,
}

impl Default for MelConfig {
    /// Real Parakeet 0.6B values (matches nemo128.onnx).
    fn default() -> Self {
        MelConfig {
            sample_rate: 16000,
            num_mels: 128,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.97,
            f_min: 0.0,
            f_max: 8000.0,
            pad_mode: PadMode::Reflect,
            window_type: WindowType::HannSymmetric,
            normalize: NormalizeMode::PerFeature,
            global_log_mel_max: 1.5,
            filterbank: Vec::new(),
            log_clamp_min: 0.0,
            top_db: 0.0,
            nemo_seq_len_ceil: false,
        }
    }
}

/// Output of MelFrontend::compute.
#[derive(Debug, Clone)]
pub struct MelResult {
    /// Row-major [num_mels * n_frames].
    pub mel: Vec<f32>,
    pub n_mels: usize,
    pub n_frames: usize,
}

// ---------- Slaney mel scale (librosa.filters.mel) ----------

const SLANEY_FSP: f64 = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;

fn slaney_hz_to_mel(hz: f64) -> f64 {
    let min_log_mel = SLANEY_MIN_LOG_HZ / SLANEY_FSP;
    let logstep = 6.4f64.ln() / 27.0;
    if hz < SLANEY_MIN_LOG_HZ {
        hz / SLANEY_FSP
    } else {
        min_log_mel + (hz / SLANEY_MIN_LOG_HZ).ln() / logstep
    }
}

fn slaney_mel_to_hz(mel: f64) -> f64 {
    let min_log_mel = SLANEY_MIN_LOG_HZ / SLANEY_FSP;
    let logstep = 6.4f64.ln() / 27.0;
    if mel < min_log_mel {
        mel * SLANEY_FSP
    } else {
        SLANEY_MIN_LOG_HZ * (logstep * (mel - min_log_mel)).exp()
    }
}

/// librosa-compatible Slaney-normalized mel filterbank.
/// Output: [num_mels * n_freq] row-major.
fn build_mel_filterbank_slaney(
    sr: usize,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Vec<f32> {
    let n_freq = n_fft / 2 + 1;
    let mut out = vec![0.0f32; n_mels * n_freq];

    let fft_freqs: Vec<f64> = (0..n_freq).map(|k| sr as f64 * k as f64 / n_fft as f64).collect();

    let mel_min = slaney_hz_to_mel(fmin);
    let mel_max = slaney_hz_to_mel(fmax);
    let hz_freqs: Vec<f64> = (0..n_mels + 2)
        .map(|m| {
            let mel = mel_min + (mel_max - mel_min) * m as f64 / (n_mels + 1) as f64;
            slaney_mel_to_hz(mel)
        })
        .collect();

    let fdiff: Vec<f64> = (0..=n_mels).map(|m| hz_freqs[m + 1] - hz_freqs[m]).collect();

    for m in 0..n_mels {
        let enorm = 2.0 / (hz_freqs[m + 2] - hz_freqs[m]);
        for k in 0..n_freq {
            let lower = (fft_freqs[k] - hz_freqs[m]) / fdiff[m];
            let upper = (hz_freqs[m + 2] - fft_freqs[k]) / fdiff[m + 1];
            let w = lower.max(0.0).min(upper).max(0.0);
            out[m * n_freq + k] = (w * enorm) as f32;
        }
    }
    out
}

/// Hann window of length win_length, zero-padded to n_fft on both sides.
fn build_hann_window(win_length: usize, n_fft: usize, periodic: bool) -> Vec<f64> {
    let mut out = vec![0.0f64; n_fft];
    let pad_each = (n_fft - win_length) / 2;
    let denom = if periodic {
        win_length as f64
    } else {
        (win_length - 1) as f64
    };
    for k in 0..win_length {
        out[pad_each + k] = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / denom).cos();
    }
    out
}

/// Periodic Hamming window (SpeechBrain), zero-padded to n_fft.
fn build_hamming_window_periodic(win_length: usize, n_fft: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n_fft];
    let pad_each = (n_fft - win_length) / 2;
    for k in 0..win_length {
        out[pad_each + k] =
            0.54 - 0.46 * (2.0 * std::f64::consts::PI * k as f64 / win_length as f64).cos();
    }
    out
}

/// Naive O(N^2) DFT leaf for the mixed-radix FFT (fp32).
fn dft_naive_f32(input: &[f32], n: usize, cos_lut: &[f32], sin_lut: &[f32], lut_size: usize, out: &mut [f32]) {
    let stride = lut_size / n;
    for k in 0..n {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for i in 0..n {
            let idx = (k * i * stride) % lut_size;
            re += input[i] * cos_lut[idx];
            im -= input[i] * sin_lut[idx];
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

/// Cooley-Tukey mixed-radix FFT (fp32), port of whisper.cpp's fft.
///
/// Buffer contract (same as C++):
///   in:  2*N floats — first N real input, second N scratch.
///   out: 8*N floats — top-level result in first 2*N.
fn mixed_radix_fft_f32(
    input: &mut [f32],
    n: usize,
    cos_lut: &[f32],
    sin_lut: &[f32],
    lut_size: usize,
    out: &mut [f32],
) {
    if n == 1 {
        out[0] = input[0];
        out[1] = 0.0;
        return;
    }
    if n & 1 == 1 {
        dft_naive_f32(input, n, cos_lut, sin_lut, lut_size, out);
        return;
    }
    let half_n = n / 2;
    let mut even: Vec<f32> = (0..half_n).map(|i| input[2 * i]).collect();
    let mut even_fft = vec![0.0f32; 2 * half_n];
    mixed_radix_fft_f32(&mut even, half_n, cos_lut, sin_lut, lut_size, &mut even_fft);
    let mut odd: Vec<f32> = (0..half_n).map(|i| input[2 * i + 1]).collect();
    let mut odd_fft = vec![0.0f32; 2 * half_n];
    mixed_radix_fft_f32(&mut odd, half_n, cos_lut, sin_lut, lut_size, &mut odd_fft);

    let step = lut_size / n;
    for k in 0..half_n {
        let idx = k * step;
        let w_re = cos_lut[idx];
        let w_im = -sin_lut[idx];
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];
        out[2 * k] = even_fft[2 * k] + w_re * re_odd - w_im * im_odd;
        out[2 * k + 1] = even_fft[2 * k + 1] + w_re * im_odd + w_im * re_odd;
        out[2 * (k + half_n)] = even_fft[2 * k] - w_re * re_odd + w_im * im_odd;
        out[2 * (k + half_n) + 1] = even_fft[2 * k + 1] - w_re * im_odd - w_im * re_odd;
    }
}

/// In-place radix-2 Cooley-Tukey FFT (fp64). n must be a power of 2.
pub fn fft_radix2(data: &mut [f64], n: usize) {
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(2 * i, 2 * j);
            data.swap(2 * i + 1, 2 * j + 1);
        }
    }
    // Butterflies.
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        for i in (0..n).step_by(len) {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..len / 2 {
                let a = 2 * (i + k);
                let b = 2 * (i + k + len / 2);
                let u_re = data[a];
                let u_im = data[a + 1];
                let v_re = data[b] * w_re - data[b + 1] * w_im;
                let v_im = data[b] * w_im + data[b + 1] * w_re;
                data[a] = u_re + v_re;
                data[a + 1] = u_im + v_im;
                data[b] = u_re - v_re;
                data[b + 1] = u_im - v_im;
                let tmp_re = w_re * wlen_re - w_im * wlen_im;
                let tmp_im = w_re * wlen_im + w_im * wlen_re;
                w_re = tmp_re;
                w_im = tmp_im;
            }
        }
        len <<= 1;
    }
}

fn is_pow2(n: usize) -> bool {
    n > 0 && (n & (n - 1)) == 0
}

fn default_n_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Log-mel frontend (port of MelFrontend).
pub struct MelFrontend {
    cfg: MelConfig,
    n_freq: usize,
    window: Vec<f64>,
    mel_fb: Vec<f32>,
    fb_lo: Vec<usize>,
    fb_hi: Vec<usize>,
    cos_lut: Vec<f32>,
    sin_lut: Vec<f32>,
}

impl MelFrontend {
    pub fn new(cfg: MelConfig) -> MelFrontend {
        let n_freq = cfg.n_fft / 2 + 1;

        let window = match cfg.window_type {
            WindowType::HammingPeriodic => build_hamming_window_periodic(cfg.win_length, cfg.n_fft),
            WindowType::HannPeriodic => build_hann_window(cfg.win_length, cfg.n_fft, true),
            WindowType::HannSymmetric => build_hann_window(cfg.win_length, cfg.n_fft, false),
        };

        let mel_fb = if !cfg.filterbank.is_empty() {
            cfg.filterbank.clone()
        } else {
            build_mel_filterbank_slaney(
                cfg.sample_rate,
                cfg.n_fft,
                cfg.num_mels,
                cfg.f_min as f64,
                cfg.f_max as f64,
            )
        };

        // Per-mel-row nonzero span (4-way-unrolled matmul bounds).
        let n_rows = mel_fb.len() / n_freq;
        let mut fb_lo = vec![n_freq; n_rows];
        let mut fb_hi = vec![0usize; n_rows];
        for m in 0..n_rows {
            let row = &mel_fb[m * n_freq..(m + 1) * n_freq];
            let mut lo = n_freq;
            let mut hi = 0;
            for (k, v) in row.iter().enumerate() {
                if *v != 0.0 {
                    lo = lo.min(k);
                    hi = k + 1;
                }
            }
            if lo < hi {
                fb_lo[m] = lo - lo % 4;
                fb_hi[m] = hi;
            }
        }

        // Sin/cos LUT for the mixed-radix FFT (non-pow2 path only).
        let (cos_lut, sin_lut) = if !is_pow2(cfg.n_fft) {
            let cos_lut: Vec<f32> = (0..cfg.n_fft)
                .map(|i| (2.0 * std::f64::consts::PI * i as f64 / cfg.n_fft as f64).cos() as f32)
                .collect();
            let sin_lut: Vec<f32> = (0..cfg.n_fft)
                .map(|i| (2.0 * std::f64::consts::PI * i as f64 / cfg.n_fft as f64).sin() as f32)
                .collect();
            (cos_lut, sin_lut)
        } else {
            (Vec::new(), Vec::new())
        };

        MelFrontend { cfg, n_freq, window, mel_fb, fb_lo, fb_hi, cos_lut, sin_lut }
    }

    pub fn num_mels(&self) -> usize {
        self.cfg.num_mels
    }

    pub fn n_frames_for(&self, n_samples: usize) -> usize {
        if self.cfg.pad_mode == PadMode::None {
            if n_samples < self.cfg.win_length {
                return 0;
            }
            (n_samples - self.cfg.win_length) / self.cfg.hop_length + 1
        } else if self.cfg.nemo_seq_len_ceil {
            (n_samples + self.cfg.hop_length - 1) / self.cfg.hop_length
        } else {
            n_samples / self.cfg.hop_length + 1
        }
    }

    /// Compute log-mel features. Returns row-major [num_mels * n_frames].
    pub fn compute(&self, pcm: &[f32], out_frames: Option<usize>) -> MelResult {
        crate::timing::mel(|| self.compute_untimed(pcm, out_frames))
    }

    fn compute_untimed(&self, pcm: &[f32], out_frames: Option<usize>) -> MelResult {
        let cfg = &self.cfg;
        let n_fft = cfg.n_fft;
        let hop = cfg.hop_length;
        let n_mels = cfg.num_mels;
        let n_freq = self.n_freq;
        let win = cfg.win_length;
        let pad = n_fft / 2;
        let no_pad = cfg.pad_mode == PadMode::None;

        let n_frames = self.n_frames_for(pcm.len());
        let use_reflect = !no_pad && cfg.pad_mode != PadMode::Constant;

        assert!(
            n_frames >= (if no_pad { 1 } else { 2 })
                && (!use_reflect || pcm.len() >= pad + 1)
                && (!no_pad || pcm.len() >= win),
            "audio too short for mel frontend ({} samples, {} frames)",
            pcm.len(),
            n_frames
        );

        // ---- 1. Pad + pre-emphasis ----
        let pow2 = is_pow2(n_fft);
        let mut padded_f32: Vec<f32> = Vec::new();
        let mut padded: Vec<f64> = Vec::new();

        if !pow2 {
            // fp32 path (Whisper n_fft=400).
            padded_f32.resize(pcm.len() + 2 * pad, 0.0);
            if cfg.pre_emphasis != 0.0 {
                padded_f32[pad] = pcm[0];
                for i in 1..pcm.len() {
                    padded_f32[pad + i] = pcm[i] - cfg.pre_emphasis * pcm[i - 1];
                }
            } else {
                padded_f32[pad..pad + pcm.len()].copy_from_slice(pcm);
            }
            if use_reflect {
                for i in 0..pad {
                    padded_f32[i] = padded_f32[2 * pad - i];
                }
                for i in 0..pad {
                    padded_f32[pad + pcm.len() + i] = padded_f32[pad + pcm.len() - 2 - i];
                }
            }
            // else: zeros already (resize zeroed).
        } else {
            // fp64 path (Parakeet/Cohere n_fft=512).
            let mut emph = vec![0.0f64; pcm.len()];
            if cfg.pre_emphasis != 0.0 {
                emph[0] = pcm[0] as f64;
                for i in 1..pcm.len() {
                    emph[i] = pcm[i] as f64 - cfg.pre_emphasis as f64 * pcm[i - 1] as f64;
                }
            } else {
                for i in 0..pcm.len() {
                    emph[i] = pcm[i] as f64;
                }
            }
            if no_pad {
                padded.resize(pcm.len() + n_fft - win, 0.0);
                padded[..pcm.len()].copy_from_slice(&emph);
            } else {
                padded.resize(pcm.len() + 2 * pad, 0.0);
                if use_reflect {
                    for i in 0..pad {
                        padded[i] = emph[pad - i];
                    }
                    padded[pad..pad + pcm.len()].copy_from_slice(&emph);
                    for i in 0..pad {
                        padded[pad + pcm.len() + i] = emph[pcm.len() - 2 - i];
                    }
                } else {
                    padded[pad..pad + pcm.len()].copy_from_slice(&emph);
                }
            }
        }

        let window_f32: Vec<f32> = self.window.iter().map(|v| *v as f32).collect();

        // ---- 3. STFT + mel matmul + log ----
        let whisper_mode =
            matches!(cfg.normalize, NormalizeMode::PerUtterance | NormalizeMode::Global);
        let db_mode = cfg.normalize == NormalizeMode::SentenceMean;
        let db_floor = if cfg.log_clamp_min > 0.0 { cfg.log_clamp_min as f64 } else { 1.0e-10f64 };

        let stft_threads = default_n_threads().min(n_frames).max(1);

        // Per-thread dense buffers (frames split contiguously), merged
        // after the join — avoids sharing &mut log_mel across threads.
        let chunk = (n_frames + stft_threads - 1) / stft_threads;
        let mut per_thread: Vec<Vec<f32>> = Vec::with_capacity(stft_threads);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(stft_threads);
        for tid in 0..stft_threads {
            let t0 = tid * chunk;
            let t1 = (t0 + chunk).min(n_frames);
            if t0 >= t1 {
                ranges.push((t0, t0));
                per_thread.push(Vec::new());
                continue;
            }
            ranges.push((t0, t1));
            per_thread.push(vec![0.0f32; n_mels * (t1 - t0)]);
        }

        let padded_ref64 = &padded;
        let window64 = &self.window;
        let padded_ref = &padded_f32;
        let window_ref = &window_f32;
        std::thread::scope(|s| {
            for (out, &(t0, t1)) in per_thread.iter_mut().zip(ranges.iter()) {
                if t0 >= t1 {
                    continue;
                }
                s.spawn(move || {
                    let padded_f32 = padded_ref;
                    let window_f32 = window_ref;
                    let mut fft_in = vec![0.0f32; 2 * n_fft];
                    let mut fft_out = vec![0.0f32; 8 * n_fft];
                    let mut power_scratch = vec![0.0f32; n_freq];
                    let mut fft64 = vec![0.0f64; 2 * n_fft];
                    for t in t0..t1 {
                        let local = t - t0;
                        let start = t * hop;
                        if pow2 {
                            // fp64 radix-2 path (Parakeet/Cohere).
                            for n in 0..n_fft {
                                fft64[2 * n] = padded_ref64[start + n] * window64[n];
                                fft64[2 * n + 1] = 0.0;
                            }
                            fft_radix2(&mut fft64, n_fft);
                            for k in 0..n_freq {
                                let re = fft64[2 * k];
                                let im = fft64[2 * k + 1];
                                power_scratch[k] = (re * re + im * im) as f32;
                            }
                        } else {
                            for n in 0..n_fft {
                                fft_in[n] = padded_f32[start + n] * window_f32[n];
                            }
                            mixed_radix_fft_f32(
                                &mut fft_in,
                                n_fft,
                                &self.cos_lut,
                                &self.sin_lut,
                                self.cos_lut.len(),
                                &mut fft_out,
                            );
                            for k in 0..n_freq {
                                let re = fft_out[2 * k];
                                let im = fft_out[2 * k + 1];
                                power_scratch[k] = re * re + im * im;
                            }
                        }
                        for m in 0..n_mels {
                            let fb_row = &self.mel_fb[m * n_freq..(m + 1) * n_freq];
                            let k_hi = self.fb_hi[m].min(n_freq);
                            let mut k = self.fb_lo[m];
                            let mut sum = 0.0f64;
                            while k + 3 < k_hi && k + 3 < n_freq {
                                sum += fb_row[k] as f64 * power_scratch[k] as f64
                                    + fb_row[k + 1] as f64 * power_scratch[k + 1] as f64
                                    + fb_row[k + 2] as f64 * power_scratch[k + 2] as f64
                                    + fb_row[k + 3] as f64 * power_scratch[k + 3] as f64;
                                k += 4;
                            }
                            while k < k_hi {
                                sum += fb_row[k] as f64 * power_scratch[k] as f64;
                                k += 1;
                            }
                            let result = if db_mode {
                                let sum = sum.max(db_floor);
                                (10.0 * sum.log10()) as f32
                            } else if whisper_mode {
                                let sum = sum.max(1.0e-10);
                                sum.log10() as f32
                            } else if cfg.log_clamp_min > 0.0 {
                                let sum = sum.max(cfg.log_clamp_min as f64);
                                sum.ln() as f32
                            } else {
                                (sum + K_LOG_EPS as f64).ln() as f32
                            };
                            out[m * (t1 - t0) + local] = result;
                        }
                    }
                });
            }
        });

        // Merge per-thread buffers into row-major [n_mels * n_frames].
        let mut log_mel = vec![0.0f32; n_mels * n_frames];
        for tid in 0..stft_threads {
            let (t0, t1) = ranges[tid];
            if t0 >= t1 {
                continue;
            }
            let buf = &per_thread[tid];
            for m in 0..n_mels {
                for t in t0..t1 {
                    log_mel[m * n_frames + t] = buf[m * (t1 - t0) + (t - t0)];
                }
            }
        }

        // ---- 5. Normalization ----
        match cfg.normalize {
            NormalizeMode::SentenceMean => {
                let mut out = log_mel;
                if cfg.top_db > 0.0 {
                    let max_all = out.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let floor_val = max_all as f64 - cfg.top_db as f64;
                    for v in out.iter_mut() {
                        if (*v as f64) < floor_val {
                            *v = floor_val as f32;
                        }
                    }
                }
                for m in 0..n_mels {
                    let row = &mut out[m * n_frames..(m + 1) * n_frames];
                    let mean: f64 = row.iter().map(|v| *v as f64).sum::<f64>() / n_frames as f64;
                    for v in row.iter_mut() {
                        *v = (*v as f64 - mean) as f32;
                    }
                }
                MelResult { mel: out, n_mels, n_frames }
            }
            NormalizeMode::None => MelResult { mel: log_mel, n_mels, n_frames },
            NormalizeMode::PerUtterance | NormalizeMode::Global => {
                let n_out = out_frames.unwrap_or(n_frames.saturating_sub(1)).max(1);
                let n_out = n_out.min(n_frames);
                let floor_val = if cfg.normalize == NormalizeMode::Global {
                    cfg.global_log_mel_max as f64 - 8.0
                } else {
                    let mut gm = f32::NEG_INFINITY;
                    for m in 0..n_mels {
                        for t in 0..n_out {
                            gm = gm.max(log_mel[m * n_frames + t]);
                        }
                    }
                    gm as f64 - 8.0
                };
                let mut out = vec![0.0f32; n_mels * n_out];
                for m in 0..n_mels {
                    for t in 0..n_out {
                        let v = (log_mel[m * n_frames + t] as f64).max(floor_val);
                        out[m * n_out + t] = ((v + 4.0) / 4.0) as f32;
                    }
                }
                MelResult { mel: out, n_mels, n_frames: n_out }
            }
            NormalizeMode::PerFeature => {
                // NeMo per-bin mean/std (unbiased). pad_mode=Constant zeroes
                // the last frame after normalize.
                let mask_last = cfg.pad_mode == PadMode::Constant;
                let n_norm = if mask_last { n_frames - 1 } else { n_frames };
                let mut out = vec![0.0f32; n_mels * n_frames];
                for m in 0..n_mels {
                    let src = &log_mel[m * n_frames..(m + 1) * n_frames];
                    let dst = &mut out[m * n_frames..(m + 1) * n_frames];
                    let mean: f64 = src[..n_norm].iter().map(|v| *v as f64).sum::<f64>() / n_norm as f64;
                    let sumsq: f64 = src[..n_norm]
                        .iter()
                        .map(|v| {
                            let d = *v as f64 - mean;
                            d * d
                        })
                        .sum();
                    let var = sumsq / (n_norm - 1) as f64;
                    let inv = 1.0 / (var.sqrt() + K_NORM_EPS as f64);
                    for t in 0..n_norm {
                        dst[t] = ((src[t] as f64 - mean) * inv) as f32;
                    }
                    if mask_last {
                        dst[n_norm] = 0.0;
                    }
                }
                MelResult { mel: out, n_mels, n_frames }
            }
        }
    }
}

// ---------- KaldiFbankFrontend (SenseVoice / FunASR) ----------

fn hz_to_mel_htk(f: f32) -> f64 {
    1127.0 * (1.0 + f as f64 / 700.0).ln()
}

fn mel_to_hz_htk(m: f64) -> f64 {
    700.0 * ((m / 1127.0).exp() - 1.0)
}

fn next_pow2(n: usize) -> usize {
    let mut p = 1;
    while p < n {
        p <<= 1;
    }
    p
}

fn build_htk_mel_filterbank(
    sample_rate: usize,
    padded_n_fft: usize,
    n_mels: usize,
    low_freq: f32,
    high_freq: f32,
) -> Vec<f32> {
    let n_freq = padded_n_fft / 2 + 1;
    let high_freq = if high_freq <= 0.0 { sample_rate as f32 * 0.5 } else { high_freq };
    let mel_low = hz_to_mel_htk(low_freq);
    let mel_high = hz_to_mel_htk(high_freq);
    let mel_step = (mel_high - mel_low) / (n_mels + 1) as f64;
    let fft_bin_width = sample_rate as f64 / padded_n_fft as f64;

    let mut fb = vec![0.0f32; n_mels * n_freq];
    for m in 0..n_mels {
        let left_mel = mel_low + m as f64 * mel_step;
        let center_mel = mel_low + (m + 1) as f64 * mel_step;
        let right_mel = mel_low + (m + 2) as f64 * mel_step;
        let left_hz = mel_to_hz_htk(left_mel);
        let center_hz = mel_to_hz_htk(center_mel);
        let right_hz = mel_to_hz_htk(right_mel);
        for b in 0..n_freq {
            let bin_hz = b as f64 * fft_bin_width;
            let mut w = 0.0;
            if bin_hz > left_hz && bin_hz < right_hz {
                w = if bin_hz <= center_hz {
                    (bin_hz - left_hz) / (center_hz - left_hz)
                } else {
                    (right_hz - bin_hz) / (right_hz - center_hz)
                };
            }
            fb[m * n_freq + b] = w.max(0.0) as f32;
        }
    }
    fb
}

fn build_hamming_window_kaldi(n: usize) -> Vec<f32> {
    // kaldi symmetric hamming: 0.54 - 0.46*cos(2*pi*i/(N-1))
    (0..n)
        .map(|i| (0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()) as f32)
        .collect()
}

/// Kaldi-style HTK fbank params (FunASR WavFrontend values).
#[derive(Debug, Clone)]
pub struct KaldiFbankParams {
    pub n_mels: usize,
    pub sample_rate: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub lfr_m: usize,
    pub lfr_n: usize,
    pub d_input: usize,
    pub upscale_samples: bool,
    pub apply_cmvn: bool,
    pub cmvn_shift: Vec<f32>,
    pub cmvn_scale: Vec<f32>,
}

impl KaldiFbankParams {
    pub fn funasr_defaults() -> KaldiFbankParams {
        KaldiFbankParams {
            n_mels: 80,
            sample_rate: 16000,
            win_length: 400,
            hop_length: 160,
            lfr_m: 7,
            lfr_n: 6,
            d_input: 560,
            upscale_samples: true,
            apply_cmvn: false,
            cmvn_shift: Vec::new(),
            cmvn_scale: Vec::new(),
        }
    }
}

/// Kaldi fbank + LFR stack + optional CMVN (port of KaldiFbankFrontend).
pub struct KaldiFbankFrontend {
    params: KaldiFbankParams,
    padded_n_fft: usize,
    mel_fb: Vec<f32>,
    window: Vec<f32>,
}

impl KaldiFbankFrontend {
    pub fn new(params: KaldiFbankParams) -> KaldiFbankFrontend {
        let padded_n_fft = next_pow2(params.win_length);
        let mel_fb = build_htk_mel_filterbank(
            params.sample_rate,
            padded_n_fft,
            params.n_mels,
            K_MEL_LOW_FREQ,
            0.0, // high → Nyquist
        );
        let window = build_hamming_window_kaldi(params.win_length);
        KaldiFbankFrontend { params, padded_n_fft, mel_fb, window }
    }

    pub fn d_input(&self) -> usize {
        self.params.d_input
    }

    /// Compute LFR (+ optional CMVN) features. Returns (features, n_lfr_frames).
    pub fn compute(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        crate::timing::mel(|| self.compute_untimed(pcm))
    }

    fn compute_untimed(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let params = &self.params;
        let win_length = params.win_length;
        let hop_length = params.hop_length;
        let n_mels = params.n_mels;
        let lfr_m = params.lfr_m;
        let lfr_n = params.lfr_n;
        let d_input = params.d_input;

        if pcm.len() < win_length {
            return (Vec::new(), 0);
        }
        let t_frames = 1 + (pcm.len() - win_length) / hop_length;
        if t_frames == 0 {
            return (Vec::new(), 0);
        }

        let n_freq = self.padded_n_fft / 2 + 1;
        let upscale = if params.upscale_samples { 32768.0f32 } else { 1.0 };

        let mut frame = vec![0.0f64; self.padded_n_fft * 2];
        let mut frame_f = vec![0.0f32; win_length];
        let mut power = vec![0.0f32; n_freq];
        let mut mel = vec![0.0f32; t_frames * n_mels];

        for t in 0..t_frames {
            let base = t * hop_length;
            for i in 0..win_length {
                frame_f[i] = pcm[base + i] * upscale;
            }
            // DC removal.
            let mean: f32 = frame_f.iter().sum::<f32>() / win_length as f32;
            for i in 0..win_length {
                frame_f[i] -= mean;
            }
            // Preemphasis (backward, kaldi-style).
            for i in (1..win_length).rev() {
                frame_f[i] -= K_PREEMPHASIS * frame_f[i - 1];
            }
            frame_f[0] *= 1.0 - K_PREEMPHASIS;
            // Hamming window.
            for i in 0..win_length {
                frame_f[i] *= self.window[i];
            }
            // Pad + FFT.
            for i in 0..self.padded_n_fft {
                frame[2 * i] = if i < win_length { frame_f[i] as f64 } else { 0.0 };
                frame[2 * i + 1] = 0.0;
            }
            fft_radix2(&mut frame, self.padded_n_fft);
            // Power spectrum.
            for b in 0..n_freq {
                let re = frame[2 * b];
                let im = frame[2 * b + 1];
                power[b] = (re * re + im * im) as f32;
            }
            // HTK mel + log.
            for m in 0..n_mels {
                let fb_row = &self.mel_fb[m * n_freq..(m + 1) * n_freq];
                let acc: f32 = fb_row.iter().zip(power.iter()).map(|(f, p)| f * p).sum();
                mel[t * n_mels + m] = acc.max(K_MEL_EPSILON).ln();
            }
        }

        // LFR stacking with centered left padding + right-edge clamping.
        let left_pad = (lfr_m - 1) / 2;
        let t_lfr = (t_frames + lfr_n - 1) / lfr_n;
        let mut out_features = vec![0.0f32; t_lfr * d_input];
        for t_lfr_i in 0..t_lfr {
            let out_row = &mut out_features[t_lfr_i * d_input..(t_lfr_i + 1) * d_input];
            for k in 0..lfr_m {
                let padded_idx = t_lfr_i * lfr_n + k;
                let src = if padded_idx < left_pad {
                    0
                } else {
                    (padded_idx - left_pad).min(t_frames - 1)
                };
                let src_row = &mel[src * n_mels..(src + 1) * n_mels];
                out_row[k * n_mels..(k + 1) * n_mels].copy_from_slice(src_row);
            }
            if params.apply_cmvn {
                for j in 0..d_input {
                    out_row[j] = (out_row[j] + params.cmvn_shift[j]) * params.cmvn_scale[j];
                }
            }
        }

        (out_features, t_lfr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_mel_roundtrip() {
        for hz in [100.0, 700.0, 1000.0, 4000.0, 7999.0] {
            let mel = slaney_hz_to_mel(hz);
            let back = slaney_mel_to_hz(mel);
            assert!((back - hz).abs() < 1e-6, "hz={hz} mel={mel} back={back}");
        }
    }

    #[test]
    fn fft_radix2_known() {
        // FFT of [1,0,0,...] is all ones.
        let mut data = vec![0.0f64; 32];
        data[0] = 1.0;
        fft_radix2(&mut data, 16);
        for k in 0..8 {
            assert!((data[2 * k] - 1.0).abs() < 1e-9);
            assert!(data[2 * k + 1].abs() < 1e-9);
        }
    }

    #[test]
    fn mel_frontend_runs() {
        let cfg = MelConfig::default();
        let fe = MelFrontend::new(cfg);
        let pcm = vec![0.01f32; 16000]; // 1 s
        let r = fe.compute(&pcm, None);
        assert_eq!(r.n_mels, 128);
        assert!(r.n_frames > 0);
        assert_eq!(r.mel.len(), 128 * r.n_frames);
    }

    #[test]
    fn kaldi_fbank_runs() {
        let params = KaldiFbankParams::funasr_defaults();
        let fe = KaldiFbankFrontend::new(params);
        let pcm = vec![0.01f32; 16000];
        let (features, n_lfr) = fe.compute(&pcm);
        assert!(n_lfr > 0);
        assert_eq!(features.len(), n_lfr * 560);
    }
}