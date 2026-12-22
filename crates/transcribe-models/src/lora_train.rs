//! LoRA fine-tuning: train low-rank branches on the linear layers of a
//! model from (audio, transcript) pairs, on the CPU autodiff backend.
//!
//! The base weights stay frozen (and in their GGUF precision); only
//! `A: [rank, in]` and `B: [out, rank]` of the targeted layers are trained,
//! with Adam. The result is a [`LoraAdapter`] that `load_model_with` merges
//! back at load time, on any backend.
//!
//! A family is trainable when it implements [`LoraModel`]: its linears as
//! [`FastLinear`]s and a differentiable loss. Whisper does it directly; the
//! families answering through the shared LLM decoder implement
//! [`PromptFamily`] (their prompt with the audio in place, and the answer
//! tokens) and train that decoder's layers, loaded once and shared with
//! the autodiff copy. Base weights stay in their GGUF storage (QLoRA, see
//! [`crate::qlora`]).

use std::path::Path;

use transcribe_core::backend::Autodiff;
use transcribe_core::backend::Backend;
use transcribe_core::tensor::{Tensor, TensorData};
use transcribe_core::backend::Cpu;
use transcribe_core::gguf::GgufFile;
use transcribe_core::lora::{LoraAdapter, LoraPair};
use transcribe_core::session::SessionError;

use crate::fast_linear::{FastLinear, LoraBranch};

type Ad = Autodiff<Cpu>;

/// A model whose linear layers can carry trainable low-rank branches.
pub(crate) trait LoraModel<A: Backend> {
    /// Every linear layer, with the name of its GGUF weight tensor.
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<A>)>;
    /// Differentiable training loss of one sample.
    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<A, 1>, SessionError>;
}

/// Mean cross-entropy of `targets` read from `logits: [rows, vocab]`,
/// target `j` at row `first + j` (teacher forcing: the row before it).
///
/// `TRANSCRIBE_LORA_CHECK=1` reports, per sample, how many targets are not
/// the model's own top choice and the least likely ones. Fed a model's own
/// greedy transcript every position must match; otherwise the targets are
/// tokenized or formatted differently from what the model emits.
pub(crate) fn target_xent<A: Backend>(logits: Tensor<A, 2>, first: usize, targets: &[i32], device: &A::Device) -> Tensor<A, 1> {
    let [_, vocab] = logits.dims();
    let n = targets.len();
    let logp = transcribe_core::tensor::activation::log_softmax(logits.slice([first..first + n, 0..vocab]), 1);
    if std::env::var_os("TRANSCRIBE_LORA_CHECK").is_some() {
        let lp = crate::host_vec(&logp);
        let mut miss = 0;
        let mut worst: Vec<(f32, usize)> = Vec::with_capacity(n);
        for (j, &t) in targets.iter().enumerate() {
            let row = &lp[j * vocab..(j + 1) * vocab];
            if crate::qwen3_asr::argmax_f32(row) != t {
                miss += 1;
            }
            worst.push((row[t as usize], j));
        }
        worst.sort_by(|a, b| a.0.total_cmp(&b.0));
        let worst: Vec<String> = worst.iter().take(3).map(|(lp, j)| format!("#{j} {lp:.2}")).collect();
        eprintln!("  check: {miss}/{n} targets are not the model's top choice; least likely: {}", worst.join(", "));
    }
    let idx = Tensor::<A, 2, transcribe_core::tensor::Int>::from_data(TensorData::new(targets.to_vec(), [n, 1]), device);
    logp.gather(1, idx).mean().neg()
}

/// Transducer lattice: which arcs leave a state.
#[derive(Clone, Copy)]
pub(crate) enum Transducer<'a> {
    /// RNN-T: blank moves one frame, a token stays on the frame.
    Rnnt,
    /// TDT (token-and-duration): every arc also picks a duration (frames
    /// to advance) from this list with its own softmax; blanks need a
    /// duration > 0, tokens may use 0. As NeMo's TDT loss.
    Tdt(&'a [usize]),
}

/// Host joint `z = out_w * act(enc_w * e + enc_b + p) + out_b`, `p` being a
/// predictor projection (`pred_w * g + pred_b`, precomputed per label
/// position). Weights row-major `[out, in]`.
pub(crate) struct HostJointRef<'a> {
    pub enc_w: &'a [f32],
    pub enc_b: &'a [f32],
    pub out_w: &'a [f32],
    pub out_b: &'a [f32],
    pub d_enc: usize,
    pub hidden: usize,
    pub n_out: usize,
    /// `relu`, `tanh` or `sigmoid`.
    pub activation: &'a str,
}

impl HostJointRef<'_> {
    fn act(&self, x: f32) -> f32 {
        match self.activation {
            "tanh" => x.tanh(),
            "sigmoid" => 1.0 / (1.0 + (-x).exp()),
            _ => x.max(0.0),
        }
    }

    /// d act / d x at pre-activation `x`.
    fn act_grad(&self, x: f32) -> f32 {
        match self.activation {
            "tanh" => 1.0 - x.tanh().powi(2),
            "sigmoid" => {
                let s = 1.0 / (1.0 + (-x).exp());
                s * (1.0 - s)
            }
            _ => (x > 0.0) as u8 as f32,
        }
    }

    /// Pre-activations and logits of one lattice cell.
    fn cell(&self, enc_proj: &[f32], pred_proj: &[f32], pre: &mut [f32], z: &mut [f32]) {
        let mut h = vec![0f32; self.hidden];
        for j in 0..self.hidden {
            pre[j] = enc_proj[j] + pred_proj[j];
            h[j] = self.act(pre[j]);
        }
        crate::fast_linear::matvec_add(self.out_w, Some(self.out_b), &h, self.n_out, self.hidden, z);
    }
}

/// Log-softmax of `z` in f64.
fn log_softmax64(z: &[f32]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = z.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
    z.iter().map(|&x| x as f64 - lse).collect()
}

/// Per-cell log-probs a transducer lattice needs (`t` major, `u` in
/// `0..=U`): blank, the next label (u < U) and the durations (TDT).
struct LatticeLogProbs {
    blank: Vec<f64>,
    label: Vec<f64>,
    dur: Vec<f64>,
}

/// Negative log-likelihood of the label sequence over the lattice and its
/// gradient w.r.t. each cell's blank / label / duration log-probs.
fn lattice_nll_grads(lp: &LatticeLogProbs, t_len: usize, u_len: usize, kind: Transducer) -> Result<(f64, LatticeLogProbs), SessionError> {
    const NEG: f64 = f64::NEG_INFINITY;
    let lse2 = |a: f64, b: f64| {
        let m = a.max(b);
        if m == NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
    };
    let cols = u_len + 1;
    let n_dur = match kind {
        Transducer::Rnnt => 0,
        Transducer::Tdt(d) => d.len(),
    };
    // Arcs leaving (t, u): (is_blank, duration index, log-prob, destination
    // or None when the arc ends the lattice). Dead arcs are skipped.
    let arcs = |t: usize, u: usize, out: &mut Vec<(bool, usize, f64, Option<(usize, usize)>)>| {
        out.clear();
        let c = t * cols + u;
        match kind {
            Transducer::Rnnt => {
                let nt = t + 1;
                if nt < t_len {
                    out.push((true, 0, lp.blank[c], Some((nt, u))));
                } else if u == u_len {
                    out.push((true, 0, lp.blank[c], None));
                }
                if u < u_len {
                    out.push((false, 0, lp.label[c], Some((t, u + 1))));
                }
            }
            Transducer::Tdt(durs) => {
                for (n, &d) in durs.iter().enumerate() {
                    let ld = lp.dur[c * n_dur + n];
                    let nt = t + d;
                    if d > 0 {
                        if nt < t_len {
                            out.push((true, n, lp.blank[c] + ld, Some((nt, u))));
                        } else if nt == t_len && u == u_len {
                            out.push((true, n, lp.blank[c] + ld, None));
                        }
                    }
                    if u < u_len && nt < t_len {
                        out.push((false, n, lp.label[c] + ld, Some((nt, u + 1))));
                    }
                }
            }
        }
    };
    let n = t_len * cols;
    let mut alpha = vec![NEG; n];
    alpha[0] = 0.0;
    let mut log_p = NEG;
    let mut buf = Vec::new();
    for t in 0..t_len {
        for u in 0..cols {
            let a = alpha[t * cols + u];
            if a == NEG {
                continue;
            }
            arcs(t, u, &mut buf);
            for &(_, _, w, dst) in &buf {
                match dst {
                    Some((t2, u2)) => alpha[t2 * cols + u2] = lse2(alpha[t2 * cols + u2], a + w),
                    None => log_p = lse2(log_p, a + w),
                }
            }
        }
    }
    if !log_p.is_finite() {
        return Err(SessionError::Other(format!("transducer: {u_len} labels unreachable in {t_len} frames")));
    }
    let mut beta = vec![NEG; n];
    for t in (0..t_len).rev() {
        for u in (0..cols).rev() {
            arcs(t, u, &mut buf);
            let mut b = NEG;
            for &(_, _, w, dst) in &buf {
                b = lse2(b, w + dst.map_or(0.0, |(t2, u2)| beta[t2 * cols + u2]));
            }
            beta[t * cols + u] = b;
        }
    }
    let mut g = LatticeLogProbs { blank: vec![0.0; n], label: vec![0.0; n], dur: vec![0.0; n * n_dur] };
    for t in 0..t_len {
        for u in 0..cols {
            let c = t * cols + u;
            let a = alpha[c];
            if a == NEG {
                continue;
            }
            arcs(t, u, &mut buf);
            for &(is_blank, nd, w, dst) in &buf {
                let post = (a + w + dst.map_or(0.0, |(t2, u2)| beta[t2 * cols + u2]) - log_p).exp();
                if post == 0.0 {
                    continue;
                }
                if is_blank {
                    g.blank[c] -= post;
                } else {
                    g.label[c] -= post;
                }
                if n_dur > 0 {
                    g.dur[c * n_dur + nd] -= post;
                }
            }
        }
    }
    Ok((-log_p, g))
}

/// Transducer NLL of `labels` (divided by their count) over host encoder
/// frames `enc: [t_len, d_enc]`, and its gradient w.r.t. `enc`, through a
/// frozen host joint. `pred_proj: [labels + 1, hidden]` holds the predictor
/// projection after each label prefix (teacher forcing). Joint outputs are
/// `n_tok` token logits (blank at `blank`) then, for TDT, the durations.
pub(crate) fn transducer_enc_grad(
    enc: &[f32],
    t_len: usize,
    joint: &HostJointRef,
    pred_proj: &[f32],
    labels: &[i32],
    blank: usize,
    n_tok: usize,
    kind: Transducer,
) -> Result<(f64, Vec<f32>), SessionError> {
    use rayon::prelude::*;
    let (hid, d_enc) = (joint.hidden, joint.d_enc);
    let u_len = labels.len();
    let cols = u_len + 1;
    let n_dur = match kind {
        Transducer::Rnnt => 0,
        Transducer::Tdt(d) => d.len(),
    };
    if joint.n_out < n_tok + n_dur || pred_proj.len() != cols * hid || enc.len() != t_len * d_enc {
        return Err(SessionError::Other("transducer: joint / predictor / encoder shapes disagree".into()));
    }
    if let Some(&bad) = labels.iter().find(|&&y| y < 0 || y as usize >= n_tok || y as usize == blank) {
        return Err(SessionError::Other(format!("transducer: label {bad} out of range or blank")));
    }
    let mut enc_proj = vec![0f32; t_len * hid];
    enc_proj.par_chunks_mut(hid).enumerate().for_each(|(t, dst)| {
        crate::fast_linear::matvec_add(joint.enc_w, Some(joint.enc_b), &enc[t * d_enc..(t + 1) * d_enc], hid, d_enc, dst);
    });
    // Forward: the log-probs each cell contributes.
    let rows: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..t_len)
        .into_par_iter()
        .map(|t| {
            let (mut pre, mut z) = (vec![0f32; hid], vec![0f32; joint.n_out]);
            let (mut bl, mut la, mut du) = (vec![0f64; cols], vec![0f64; cols], vec![0f64; cols * n_dur]);
            for u in 0..cols {
                joint.cell(&enc_proj[t * hid..(t + 1) * hid], &pred_proj[u * hid..(u + 1) * hid], &mut pre, &mut z);
                let lt = log_softmax64(&z[..n_tok]);
                bl[u] = lt[blank];
                la[u] = if u < u_len { lt[labels[u] as usize] } else { f64::NEG_INFINITY };
                if n_dur > 0 {
                    du[u * n_dur..(u + 1) * n_dur].copy_from_slice(&log_softmax64(&z[n_tok..n_tok + n_dur]));
                }
            }
            (bl, la, du)
        })
        .collect();
    let mut lp = LatticeLogProbs { blank: Vec::with_capacity(t_len * cols), label: Vec::with_capacity(t_len * cols), dur: Vec::with_capacity(t_len * cols * n_dur) };
    for (bl, la, du) in rows {
        lp.blank.extend(bl);
        lp.label.extend(la);
        lp.dur.extend(du);
    }
    let (nll, g) = lattice_nll_grads(&lp, t_len, u_len, kind)?;
    let norm = u_len.max(1) as f64;
    // Backward through the joint, per frame (cells recomputed).
    let mut d_enc_all = vec![0f32; t_len * d_enc];
    d_enc_all.par_chunks_mut(d_enc).enumerate().for_each(|(t, d_e)| {
        let (mut pre, mut z, mut dz) = (vec![0f32; hid], vec![0f32; joint.n_out], vec![0f32; joint.n_out]);
        let mut d_proj = vec![0f32; hid];
        let mut dh = vec![0f32; hid];
        for u in 0..cols {
            let c = t * cols + u;
            let (gb, gl) = (g.blank[c], g.label[c]);
            let gd = &g.dur[c * n_dur..(c + 1) * n_dur];
            if gb == 0.0 && gl == 0.0 && gd.iter().all(|&x| x == 0.0) {
                continue;
            }
            joint.cell(&enc_proj[t * hid..(t + 1) * hid], &pred_proj[u * hid..(u + 1) * hid], &mut pre, &mut z);
            // d/dz of log_softmax picks: g_k - softmax_k * sum(g).
            let lt = log_softmax64(&z[..n_tok]);
            let gsum = gb + gl;
            for k in 0..n_tok {
                dz[k] = (-lt[k].exp() * gsum) as f32;
            }
            dz[blank] += gb as f32;
            if u < u_len {
                dz[labels[u] as usize] += gl as f32;
            }
            if n_dur > 0 {
                let ld = log_softmax64(&z[n_tok..n_tok + n_dur]);
                let gsum: f64 = gd.iter().sum();
                for k in 0..n_dur {
                    dz[n_tok + k] = (gd[k] - ld[k].exp() * gsum) as f32;
                }
            }
            for x in dz[n_tok + n_dur..].iter_mut() {
                *x = 0.0;
            }
            dh.iter_mut().for_each(|x| *x = 0.0);
            for (k, &dzk) in dz.iter().enumerate() {
                if dzk != 0.0 {
                    let row = &joint.out_w[k * hid..(k + 1) * hid];
                    dh.iter_mut().zip(row).for_each(|(d, &w)| *d += dzk * w);
                }
            }
            for j in 0..hid {
                d_proj[j] += dh[j] * joint.act_grad(pre[j]);
            }
        }
        for (j, &dp) in d_proj.iter().enumerate() {
            if dp != 0.0 {
                let row = &joint.enc_w[j * d_enc..(j + 1) * d_enc];
                d_e.iter_mut().zip(row).for_each(|(d, &w)| *d += dp * w);
            }
        }
        d_e.iter_mut().for_each(|x| *x /= norm as f32);
    });
    Ok((nll / norm, d_enc_all))
}

/// The loss tensor for an encoder output whose loss and gradient were
/// computed on the host: `sum(enc * grad) + c`, valued `loss`.
pub(crate) fn host_loss_surrogate<A: Backend>(enc: Tensor<A, 2>, enc_host: &[f32], grad: Vec<f32>, loss: f64, device: &A::Device) -> Tensor<A, 1> {
    let dims = enc.dims();
    let linear: f64 = enc_host.iter().zip(&grad).map(|(&x, &g)| x as f64 * g as f64).sum();
    let g = Tensor::<A, 2>::from_data(TensorData::new(grad, dims), device);
    let c = Tensor::<A, 1>::from_data(TensorData::new(vec![(loss - linear) as f32], [1]), device);
    (enc * g).sum() + c
}

/// CTC negative log-likelihood of `targets` (no blanks) under `logits:
/// [T, vocab]` (pre-softmax), divided by the target length (PyTorch's `mean`
/// reduction for one sequence).
///
/// Computed on the host in f64 log space (alpha-beta); the graph gets an
/// exact surrogate `sum(logits * G) + c` whose value is the loss and whose
/// gradient is the analytic CTC gradient `G = (softmax - occupancy) / L`,
/// so the T-step recursion never enters the autodiff tape.
pub(crate) fn ctc_loss<A: Backend>(logits: Tensor<A, 2>, targets: &[i32], blank: i32, device: &A::Device) -> Result<Tensor<A, 1>, SessionError> {
    let [t, vocab] = logits.dims();
    let host = crate::host_vec(&logits);
    let (nll, mut grad) = ctc_nll_grad(&host, t, vocab, targets, blank)?;
    let norm = targets.len().max(1) as f64;
    grad.iter_mut().for_each(|g| *g /= norm as f32);
    let linear: f64 = host.iter().zip(&grad).map(|(&x, &g)| x as f64 * g as f64).sum();
    if std::env::var_os("TRANSCRIBE_LORA_CHECK").is_some() {
        let mut path = Vec::new();
        let mut prev = -1;
        for row in host.chunks(vocab) {
            let best = crate::qwen3_asr::argmax_f32(row);
            if best != prev && best != blank {
                path.push(best);
            }
            prev = best;
        }
        match path.iter().zip(targets).position(|(a, b)| a != b).or((path.len() != targets.len()).then(|| path.len().min(targets.len()))) {
            None => eprintln!("  check: greedy CTC path matches the {} targets", targets.len()),
            Some(i) => eprintln!(
                "  check: greedy CTC path ({} ids) differs from the {} targets at #{i}: path {:?} vs targets {:?}",
                path.len(),
                targets.len(),
                &path[i.saturating_sub(2)..(i + 3).min(path.len())],
                &targets[i.saturating_sub(2)..(i + 3).min(targets.len())]
            ),
        }
    }
    let g = Tensor::<A, 2>::from_data(TensorData::new(grad, [t, vocab]), device);
    let c = Tensor::<A, 1>::from_data(TensorData::new(vec![(nll / norm - linear) as f32], [1]), device);
    Ok((logits * g).sum() + c)
}

/// CTC `-log p(targets | logits)` and its gradient w.r.t. the logits
/// (`softmax - occupancy`), host f64 log space.
pub(crate) fn ctc_nll_grad(logits: &[f32], t: usize, vocab: usize, targets: &[i32], blank: i32) -> Result<(f64, Vec<f32>), SessionError> {
    const NEG: f64 = f64::NEG_INFINITY;
    let lse2 = |a: f64, b: f64| {
        let m = a.max(b);
        if m == NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
    };
    // Extended labels: blank, y1, blank, y2, ..., blank.
    let mut ext = vec![blank];
    for &y in targets {
        if y < 0 || y as usize >= vocab || y == blank {
            return Err(SessionError::Other(format!("ctc: target id {y} out of range or blank")));
        }
        ext.push(y);
        ext.push(blank);
    }
    let s_len = ext.len();
    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if t < targets.len() + repeats {
        return Err(SessionError::Other(format!("ctc: {} targets need at least {} frames, audio has {t}", targets.len(), targets.len() + repeats)));
    }
    // Log-softmax rows.
    let mut lp = vec![0f64; t * vocab];
    for f in 0..t {
        let row = &logits[f * vocab..(f + 1) * vocab];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z = row.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        for v in 0..vocab {
            lp[f * vocab + v] = row[v] as f64 - z;
        }
    }
    let skip = |s: usize| s >= 2 && ext[s] != blank && ext[s] != ext[s - 2];
    // alpha includes the emission at t; beta covers t+1.. only.
    let mut alpha = vec![NEG; t * s_len];
    alpha[0] = lp[ext[0] as usize];
    if s_len > 1 {
        alpha[1] = lp[ext[1] as usize];
    }
    for f in 1..t {
        for s in 0..s_len {
            let prev = &alpha[(f - 1) * s_len..f * s_len];
            let mut a = prev[s];
            if s >= 1 {
                a = lse2(a, prev[s - 1]);
            }
            if skip(s) {
                a = lse2(a, prev[s - 2]);
            }
            alpha[f * s_len + s] = if a == NEG { NEG } else { a + lp[f * vocab + ext[s] as usize] };
        }
    }
    let mut beta = vec![NEG; t * s_len];
    beta[(t - 1) * s_len + s_len - 1] = 0.0;
    if s_len > 1 {
        beta[(t - 1) * s_len + s_len - 2] = 0.0;
    }
    for f in (0..t - 1).rev() {
        for s in 0..s_len {
            let next = |s2: usize| beta[(f + 1) * s_len + s2] + lp[(f + 1) * vocab + ext[s2] as usize];
            let mut b = next(s);
            if s + 1 < s_len {
                b = lse2(b, next(s + 1));
            }
            if s + 2 < s_len && skip(s + 2) {
                b = lse2(b, next(s + 2));
            }
            beta[f * s_len + s] = b;
        }
    }
    let last = &alpha[(t - 1) * s_len..];
    let log_p = if s_len > 1 { lse2(last[s_len - 1], last[s_len - 2]) } else { last[0] };
    if !log_p.is_finite() {
        return Err(SessionError::Other("ctc: targets unreachable".into()));
    }
    let mut grad = vec![0f32; t * vocab];
    let mut occ = vec![NEG; vocab];
    for f in 0..t {
        occ.iter_mut().for_each(|o| *o = NEG);
        for s in 0..s_len {
            let v = ext[s] as usize;
            occ[v] = lse2(occ[v], alpha[f * s_len + s] + beta[f * s_len + s]);
        }
        for v in 0..vocab {
            grad[f * vocab + v] = (lp[f * vocab + v].exp() - (occ[v] - log_p).exp()) as f32;
        }
    }
    Ok((-log_p, grad))
}


/// ([`crate::qwen3_asr::Qwen3Decoder`]).
pub(crate) trait PromptFamily {
    fn decoder(&self) -> &crate::qwen3_asr::Qwen3Decoder<Cpu>;
    /// Prompt of one training clip and the answer tokens, ending with the
    /// token decoding stops at.
    fn train_example(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<(Vec<crate::qwen3_asr::PromptPiece>, Vec<i32>), SessionError>;
    /// Multiplier of token embeddings (Granite).
    fn embed_mult(&self) -> f32 {
        1.0
    }
}

/// [`LoraModel`] of a [`PromptFamily`]: the family builds prompts (encoder
/// on its inference path), the autodiff copy of its decoder scores answers.
struct PromptTrainer {
    family: Box<dyn PromptFamily>,
    dec: crate::qwen3_asr::Qwen3Decoder<Ad>,
}

impl PromptTrainer {
    fn new(family: Box<dyn PromptFamily>) -> Self {
        let dec = family.decoder().to_autodiff();
        PromptTrainer { family, dec }
    }
}

impl LoraModel<Ad> for PromptTrainer {
    fn linears(&mut self) -> Vec<(String, &mut FastLinear<Ad>)> {
        self.dec.linears_mut()
    }

    fn loss(&self, audio: &[f32], text: &str, language: Option<&str>) -> Result<Tensor<Ad, 1>, SessionError> {
        let (pieces, targets) = self.family.train_example(audio, text, language)?;
        if targets.len() < 2 {
            return Err(SessionError::Other("empty training transcript".into()));
        }
        let dev = Default::default();
        let mult = self.family.embed_mult();
        let prompt = crate::qwen3_asr::embed_prompt(&self.dec, &pieces, mult, &dev);
        Ok(self.dec.sequence_xent(prompt, &targets, mult, &dev))
    }
}

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub rank: usize,
    /// The branch is scaled by `alpha / rank`.
    pub alpha: f32,
    pub lr: f32,
    pub epochs: usize,
    /// Samples per optimizer step (gradients are accumulated).
    pub batch: usize,
    /// Regex over GGUF tensor names selecting the layers to adapt.
    pub targets: String,
    pub weight_decay: f32,
    /// Global gradient-norm clip (0 = off).
    pub clip: f32,
    pub seed: u64,
    /// Language of samples that do not carry their own.
    pub language: Option<String>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            rank: 8,
            alpha: 16.0,
            lr: 1e-3,
            epochs: 3,
            batch: 1,
            // Query and value projections of every attention block: the
            // usual LoRA choice.
            targets: DEFAULT_TARGETS.into(),
            weight_decay: 0.0,
            clip: 1.0,
            seed: 0,
            language: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainSample {
    /// 16 kHz mono.
    pub audio: Vec<f32>,
    pub text: String,
    pub language: Option<String>,
}

/// Progress of one sample.
#[derive(Debug, Clone, Copy)]
pub struct TrainStep {
    pub epoch: usize,
    /// Sample index within the run, from 0.
    pub sample: usize,
    pub total: usize,
    pub loss: f32,
}

/// One adapted layer: parameters in the layout the forward pass uses
/// (`a_t: [in, rank]`, `b_t: [rank, out]`) and their Adam moments.
struct Param {
    name: String,
    index: usize,
    in_dim: usize,
    out_dim: usize,
    a_t: Vec<f32>,
    b_t: Vec<f32>,
    grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// Architectures [`train_lora`] can fine-tune.
/// Default `--targets`: the query and value projections of every attention
/// (plus the fused qkv / kv / qk_in / vg_in projections carrying them),
/// across the
/// families' naming schemes.
pub const DEFAULT_TARGETS: &str = r"attn[._](linear_)?(q|v|qkv|kv|qk_in|vg_in)\.weight$";

pub const TRAINABLE: &[&str] = &["whisper", "qwen3_asr", "funasr_nano", "canary_qwen", "moss", "granite", "canary", "cohere_asr", "cohere_v2", "moonshine", "moonshine_streaming", "wav2vec2", "medasr", "sensevoice", "granite_speech5_ctc", "parakeet", "gigaam", "voxtral", "voxtral_realtime", "granite_speech_nar", "omniasr"];

/// Fine-tune the model at `model` on `samples`. `resume` continues from an
/// adapter (same rank and layers); `on_step` is called after every sample.
pub fn train_lora(
    model: &Path,
    samples: &[TrainSample],
    cfg: &TrainConfig,
    resume: Option<&LoraAdapter>,
    on_step: &mut dyn FnMut(&TrainStep),
) -> Result<LoraAdapter, SessionError> {
    let gguf = GgufFile::open(model)?;
    let arch = gguf.require_str("general.architecture")?.to_string();
    let device = <Ad as Backend>::Device::default();
    let adapter = match arch.as_str() {
        "whisper" => {
            let mut m = crate::whisper::WhisperTrainer::<Ad>::load(&gguf, &device)?;
            train(&mut m, samples, cfg, resume, on_step)?
        }
        "qwen3_asr" | "funasr_nano" | "canary_qwen" | "moss" | "granite" | "granite_speech" | "voxtral" | "omniasr" => {
            let dev = Default::default();
            let family: Box<dyn PromptFamily> = match arch.as_str() {
                "qwen3_asr" => Box::new(crate::qwen3_asr::Qwen3Asr::<Cpu>::load(&gguf, &dev)?),
                "funasr_nano" => Box::new(crate::funasr_nano::FunasrNano::<Cpu>::load(&gguf, &dev)?),
                "canary_qwen" => Box::new(crate::canary_qwen::CanaryQwen::<Cpu>::load(&gguf, &dev)?),
                "moss" => Box::new(crate::moss::Moss::<Cpu>::load(&gguf, &dev)?),
                "voxtral" => Box::new(crate::voxtral::VoxtralFamily::load(&gguf)?),
                "omniasr" => Box::new(crate::omniasr::OmniAsr::<Cpu>::load(&gguf, &dev)?),
                _ => Box::new(crate::granite::Granite::<Cpu>::load(&gguf, &dev)?),
            };
            train(&mut PromptTrainer::new(family), samples, cfg, resume, on_step)?
        }
        "canary" => train(&mut crate::canary::CanaryTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "cohere" | "cohere_asr" => train(&mut crate::cohere::CohereTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "cohere_v2" => train(&mut crate::cohere_v2::CohereV2Trainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "moonshine" => train(&mut crate::moonshine::MoonshineTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "medasr" => train(&mut crate::medasr::MedAsrTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "sensevoice" => train(&mut crate::sensevoice::SenseVoiceTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "granite5_ctc" | "granite_speech5_ctc" => train(&mut crate::granite5_ctc::Granite5CtcTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "gigaam" => train(&mut crate::gigaam::GigaamTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "granite_nar" | "granite_speech_nar" => train(&mut crate::granite_nar::GraniteNarTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "parakeet" => train(&mut crate::parakeet::ParakeetTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "wav2vec2" => train(&mut crate::wav2vec2::Wav2Vec2Trainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "moonshine_streaming" => train(&mut crate::moonshine_streaming::MoonshineStreamingTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        "voxtral_realtime" => train(&mut crate::voxtral_realtime::VoxtralRealtimeTrainer::load(&gguf)?, samples, cfg, resume, on_step)?,
        other => {
            return Err(SessionError::Unsupported(format!(
                "LoRA training is not implemented for {other}; trainable: {}",
                TRAINABLE.join(", ")
            )))
        }
    };
    Ok(LoraAdapter { base_arch: Some(arch), ..adapter })
}

fn train<M: LoraModel<Ad>>(
    model: &mut M,
    samples: &[TrainSample],
    cfg: &TrainConfig,
    resume: Option<&LoraAdapter>,
    on_step: &mut dyn FnMut(&TrainStep),
) -> Result<LoraAdapter, SessionError> {
    if samples.is_empty() {
        return Err(SessionError::Other("no training samples".into()));
    }
    let re = fancy_regex::Regex::new(&cfg.targets).map_err(|e| SessionError::Other(format!("--targets: {e}")))?;
    let device = <Ad as Backend>::Device::default();
    let rank = cfg.rank.max(1);
    let mut seed = cfg.seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut uniform = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32
    };

    let mut params: Vec<Param> = Vec::new();
    for (index, (name, lin)) in model.linears().into_iter().enumerate() {
        if !re.is_match(&name).unwrap_or(false) {
            continue;
        }
        let (in_dim, out_dim) = lin.dims();
        let (a_t, b_t) = match resume.and_then(|r| r.pairs.get(&name)) {
            Some(p) => {
                if (p.rank, p.in_dim, p.out_dim) != (rank, in_dim, out_dim) {
                    return Err(SessionError::Other(format!(
                        "{name}: the adapter to resume is rank {} [{} x {}], training asks for rank {rank} [{out_dim} x {in_dim}]",
                        p.rank, p.out_dim, p.in_dim
                    )));
                }
                // Fold the adapter's own scale into B so the new alpha applies.
                let fix = p.scale() / (cfg.alpha / rank as f32);
                (transpose(&p.a, rank, in_dim), transpose(&p.b, out_dim, rank).iter().map(|v| v * fix).collect())
            }
            // A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0: the branch starts as a no-op.
            None => {
                let bound = 1.0 / (in_dim as f32).sqrt();
                ((0..in_dim * rank).map(|_| (uniform() * 2.0 - 1.0) * bound).collect(), vec![0.0f32; rank * out_dim])
            }
        };
        let n = a_t.len() + b_t.len();
        params.push(Param { name, index, in_dim, out_dim, a_t, b_t, grad: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n] });
    }
    if params.is_empty() {
        return Err(SessionError::Other(format!("--targets {:?} matches no linear layer of the model", cfg.targets)));
    }

    let scale = cfg.alpha / rank as f32;
    let batch = cfg.batch.max(1);
    let total = cfg.epochs.max(1) * samples.len();
    let steps = total.div_ceil(batch);
    let warmup = (steps / 10).clamp(1, 20);
    let (beta1, beta2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let (mut seen, mut step, mut in_batch) = (0usize, 0usize, 0usize);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    for epoch in 0..cfg.epochs.max(1) {
        // Fisher-Yates with the run's generator.
        for i in (1..order.len()).rev() {
            order.swap(i, (uniform() * (i + 1) as f32) as usize % (i + 1));
        }
        for &si in &order {
            let sample = &samples[si];
            // Fresh leaves for this pass.
            let mut leaves: Vec<(Tensor<Ad, 2>, Tensor<Ad, 2>)> = Vec::with_capacity(params.len());
            {
                let mut linears = model.linears();
                for p in &params {
                    let a = Tensor::<Ad, 2>::from_data(TensorData::new(p.a_t.clone(), [p.in_dim, rank]), &device).require_grad();
                    let b = Tensor::<Ad, 2>::from_data(TensorData::new(p.b_t.clone(), [rank, p.out_dim]), &device).require_grad();
                    linears[p.index].1.set_lora(LoraBranch { a_t: a.clone(), b_t: b.clone(), scale });
                    leaves.push((a, b));
                }
            }
            let lang = sample.language.as_deref().or(cfg.language.as_deref());
            let loss = model.loss(&sample.audio, &sample.text, lang)?;
            let loss_value = crate::host_vec(&loss.clone().inner())[0];
            if !loss_value.is_finite() {
                return Err(SessionError::Other(format!("loss is {loss_value} at sample {seen}: lower --lr")));
            }
            let grads = loss.backward();
            let mut any = false;
            for (p, (a, b)) in params.iter_mut().zip(&leaves) {
                let (Some(ga), Some(gb)) = (a.grad(&grads), b.grad(&grads)) else { continue };
                any = true;
                let (ga, gb) = (crate::host_vec(&ga), crate::host_vec(&gb));
                p.grad.iter_mut().zip(ga.iter().chain(&gb)).for_each(|(g, x)| *g += x);
            }
            if !any {
                return Err(SessionError::Other("no gradient reaches the adapted layers".into()));
            }
            on_step(&TrainStep { epoch, sample: seen, total, loss: loss_value });
            seen += 1;
            in_batch += 1;
            if in_batch < batch && seen < total {
                continue;
            }

            // Adam step on the mean gradient of the batch.
            step += 1;
            let inv = 1.0 / in_batch as f32;
            in_batch = 0;
            let norm = params.iter().flat_map(|p| &p.grad).map(|g| (g * inv) as f64 * (g * inv) as f64).sum::<f64>().sqrt() as f32;
            let clip = if cfg.clip > 0.0 && norm > cfg.clip { cfg.clip / norm } else { 1.0 };
            let lr = cfg.lr * (step as f32 / warmup as f32).min(1.0);
            let (c1, c2) = (1.0 - beta1.powi(step as i32), 1.0 - beta2.powi(step as i32));
            for p in &mut params {
                let na = p.a_t.len();
                for (i, g) in p.grad.iter_mut().enumerate() {
                    let gi = *g * inv * clip;
                    *g = 0.0;
                    p.m[i] = beta1 * p.m[i] + (1.0 - beta1) * gi;
                    p.v[i] = beta2 * p.v[i] + (1.0 - beta2) * gi * gi;
                    let w = if i < na { &mut p.a_t[i] } else { &mut p.b_t[i - na] };
                    *w -= lr * ((p.m[i] / c1) / ((p.v[i] / c2).sqrt() + eps) + cfg.weight_decay * *w);
                }
            }
        }
    }

    let mut adapter = LoraAdapter::default();
    for p in params {
        let pair = LoraPair {
            rank,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            a: transpose(&p.a_t, p.in_dim, rank),
            b: transpose(&p.b_t, rank, p.out_dim),
            alpha: cfg.alpha,
        };
        adapter.pairs.insert(p.name, pair);
    }
    Ok(adapter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_targets_pick_query_value_projections_in_every_scheme() {
        let re = fancy_regex::Regex::new(DEFAULT_TARGETS).unwrap();
        for hit in [
            "dec.blocks.0.attn.q.weight",
            "dec.blocks.3.cross_attn.v.weight",
            "enc.blocks.1.attn_q.weight",
            "enc.encoders.4.attn.qkv.weight",
            "enc.blocks.2.attn.kv.weight",
            "enc.blocks.0.attn.linear_v.weight",
            "enc.stages.1.layers.0.attn.vg_in.weight",
            "dec.layer.5.self_attn.q.weight",
        ] {
            assert!(re.is_match(hit).unwrap(), "{hit}");
        }
        for miss in ["dec.blocks.0.attn.k.weight", "dec.blocks.0.attn.out.weight", "enc.blocks.0.attn_o.weight", "blk.0.attn_q.bias", "dec.blocks.0.attn.linear_pos.weight", "ffn.fc1.weight"] {
            assert!(!re.is_match(miss).unwrap(), "{miss}");
        }
    }

    /// Every path of a small lattice enumerated (sum of path probabilities)
    /// against the alpha-beta NLL, and its gradients against finite
    /// differences, for RNN-T and TDT.
    #[test]
    fn transducer_lattice_matches_enumeration_and_finite_differences() {
        let (t_len, u_len) = (4usize, 2usize);
        let cols = u_len + 1;
        let durs = [0usize, 1, 2];
        let rnd = |i: usize| ((i * 7919 + 13) % 29) as f64 * -0.13 - 0.05;
        let base = LatticeLogProbs {
            blank: (0..t_len * cols).map(rnd).collect(),
            label: (0..t_len * cols).map(|i| rnd(i + 101)).collect(),
            dur: (0..t_len * cols * durs.len()).map(|i| rnd(i + 211)).collect(),
        };
        fn walk(lp: &LatticeLogProbs, t: usize, u: usize, t_len: usize, u_len: usize, kind: Transducer, acc: f64, total: &mut f64) {
            let c = t * (u_len + 1) + u;
            match kind {
                Transducer::Rnnt => {
                    if t + 1 < t_len {
                        walk(lp, t + 1, u, t_len, u_len, kind, acc + lp.blank[c], total);
                    } else if u == u_len {
                        *total += (acc + lp.blank[c]).exp();
                    }
                    if u < u_len {
                        walk(lp, t, u + 1, t_len, u_len, kind, acc + lp.label[c], total);
                    }
                }
                Transducer::Tdt(durs) => {
                    for (n, &d) in durs.iter().enumerate() {
                        let ld = lp.dur[c * durs.len() + n];
                        if d > 0 && t + d < t_len {
                            walk(lp, t + d, u, t_len, u_len, kind, acc + lp.blank[c] + ld, total);
                        } else if d > 0 && t + d == t_len && u == u_len {
                            *total += (acc + lp.blank[c] + ld).exp();
                        }
                        if u < u_len && t + d < t_len {
                            walk(lp, t + d, u + 1, t_len, u_len, kind, acc + lp.label[c] + ld, total);
                        }
                    }
                }
            }
        }
        for kind in [Transducer::Rnnt, Transducer::Tdt(&durs)] {
            let mut total = 0.0;
            walk(&base, 0, 0, t_len, u_len, kind, 0.0, &mut total);
            let (nll, g) = lattice_nll_grads(&base, t_len, u_len, kind).unwrap();
            assert!((nll + total.ln()).abs() < 1e-10, "nll {nll} vs {}", -total.ln());
            let h = 1e-6;
            let fd = |f: &dyn Fn(&mut LatticeLogProbs)| {
                let (mut up, mut dn) = (LatticeLogProbs { blank: base.blank.clone(), label: base.label.clone(), dur: base.dur.clone() }, LatticeLogProbs { blank: base.blank.clone(), label: base.label.clone(), dur: base.dur.clone() });
                f(&mut up);
                let f_up = lattice_nll_grads(&up, t_len, u_len, kind).unwrap().0;
                let _ = &mut dn;
                (f_up - nll) / h
            };
            for c in [0, 4, 7, 11] {
                let fb = fd(&|l: &mut LatticeLogProbs| l.blank[c] += h);
                assert!((fb - g.blank[c]).abs() < 1e-4, "blank[{c}] {} vs {fb}", g.blank[c]);
                let fl = fd(&|l: &mut LatticeLogProbs| l.label[c] += h);
                assert!((fl - g.label[c]).abs() < 1e-4, "label[{c}] {} vs {fl}", g.label[c]);
            }
            if let Transducer::Tdt(d) = kind {
                for i in [1, 5, 13, 20] {
                    let fdd = fd(&|l: &mut LatticeLogProbs| l.dur[i] += h);
                    assert!((fdd - g.dur[i]).abs() < 1e-4, "dur[{i}] {} vs {fdd} ({} durs)", g.dur[i], d.len());
                }
            }
        }
    }

    /// The encoder gradient through the host joint against finite
    /// differences of the whole transducer loss.
    #[test]
    fn transducer_encoder_gradient_matches_finite_differences() {
        let (t_len, d_enc, hid, n_tok) = (5usize, 3usize, 4usize, 4usize);
        let durs = [0usize, 1, 2];
        let labels = [1i32, 2];
        let r = |i: usize, s: f32| (((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5) * s;
        let enc: Vec<f32> = (0..t_len * d_enc).map(|i| r(i, 2.0)).collect();
        let enc_w: Vec<f32> = (0..hid * d_enc).map(|i| r(i + 50, 1.5)).collect();
        let enc_b: Vec<f32> = (0..hid).map(|i| r(i + 90, 0.5)).collect();
        let pred: Vec<f32> = (0..(labels.len() + 1) * hid).map(|i| r(i + 120, 1.0)).collect();
        for (kind, n_out, act) in [(Transducer::Rnnt, n_tok, "relu"), (Transducer::Tdt(&durs), n_tok + 3, "tanh")] {
            let out_w: Vec<f32> = (0..n_out * hid).map(|i| r(i + 200, 1.5)).collect();
            let out_b: Vec<f32> = (0..n_out).map(|i| r(i + 400, 0.3)).collect();
            let joint = HostJointRef { enc_w: &enc_w, enc_b: &enc_b, out_w: &out_w, out_b: &out_b, d_enc, hidden: hid, n_out, activation: act };
            let (loss, grad) = transducer_enc_grad(&enc, t_len, &joint, &pred, &labels, 0, n_tok, kind).unwrap();
            for i in [0, 4, 8, 13] {
                let h = 1e-2f32;
                let mut up = enc.clone();
                up[i] += h;
                let mut dn = enc.clone();
                dn[i] -= h;
                let lu = transducer_enc_grad(&up, t_len, &joint, &pred, &labels, 0, n_tok, kind).unwrap().0;
                let ld = transducer_enc_grad(&dn, t_len, &joint, &pred, &labels, 0, n_tok, kind).unwrap().0;
                let fd = (lu - ld) / (2.0 * h as f64);
                assert!((fd - grad[i] as f64).abs() < 2e-3 * (1.0 + fd.abs()), "{act} enc[{i}]: {} vs fd {fd} (loss {loss})", grad[i]);
            }
        }
    }

    /// CTC against brute force: every frame labelling that collapses to the
    /// targets, summed; and the gradient against finite differences.
    #[test]
    fn ctc_matches_brute_force_and_finite_differences() {
        let (t, vocab, blank) = (5usize, 4usize, 0i32);
        let logits: Vec<f32> = (0..t * vocab).map(|i| ((i * 7919 % 23) as f32 - 11.0) * 0.21).collect();
        for targets in [vec![1, 2], vec![2, 2], vec![3], vec![1, 3, 1]] {
            let (nll, grad) = ctc_nll_grad(&logits, t, vocab, &targets, blank).unwrap();
            let lp = |f: usize, v: usize| {
                let row = &logits[f * vocab..(f + 1) * vocab];
                let z: f64 = row.iter().map(|&x| (x as f64).exp()).sum::<f64>().ln();
                row[v] as f64 - z
            };
            let mut p = 0f64;
            for code in 0..vocab.pow(t as u32) {
                let path: Vec<i32> = (0..t).map(|f| (code / vocab.pow(f as u32) % vocab) as i32).collect();
                let mut out = Vec::new();
                let mut prev = -1;
                for &x in &path {
                    if x != prev && x != blank {
                        out.push(x);
                    }
                    prev = x;
                }
                if out == targets {
                    p += (0..t).map(|f| lp(f, path[f] as usize)).sum::<f64>().exp();
                }
            }
            assert!((nll + p.ln()).abs() < 1e-9, "{targets:?}: {nll} vs {}", -p.ln());
            for i in [0, 3, 6, 9, 13, 19] {
                let h = 1e-3f32;
                let mut up = logits.clone();
                up[i] += h;
                let mut dn = logits.clone();
                dn[i] -= h;
                let fd = (ctc_nll_grad(&up, t, vocab, &targets, blank).unwrap().0 - ctc_nll_grad(&dn, t, vocab, &targets, blank).unwrap().0) / (2.0 * h as f64);
                assert!((fd - grad[i] as f64).abs() < 1e-3, "{targets:?} grad[{i}]: {} vs fd {fd}", grad[i]);
            }
        }
        assert!(ctc_nll_grad(&logits, 2, vocab, &[1, 1], blank).is_err(), "too few frames for a repeat");
    }

    /// `y = x W^T` regressed onto a target that differs from the frozen
    /// weights by a rank-1 matrix: the branch must learn it.
    struct Toy {
        lin: FastLinear<Ad>,
        target: Vec<f32>,
    }

    const IN: usize = 6;
    const OUT: usize = 4;

    impl LoraModel<Ad> for Toy {
        fn linears(&mut self) -> Vec<(String, &mut FastLinear<Ad>)> {
            vec![("toy.attn.q.weight".into(), &mut self.lin)]
        }
        fn loss(&self, audio: &[f32], _text: &str, _lang: Option<&str>) -> Result<Tensor<Ad, 1>, SessionError> {
            let dev = Default::default();
            let x = Tensor::<Ad, 2>::from_data(TensorData::new(audio.to_vec(), [audio.len() / IN, IN]), &dev);
            let want: Vec<f32> = audio.chunks(IN).flat_map(|r| (0..OUT).map(|o| (0..IN).map(|i| r[i] * self.target[o * IN + i]).sum::<f32>())).collect();
            let y = Tensor::<Ad, 2>::from_data(TensorData::new(want, [audio.len() / IN, OUT]), &dev);
            Ok((self.lin.forward(x) - y).powf_scalar(2.0).mean().reshape([1]))
        }
    }

    #[test]
    fn branch_learns_a_low_rank_change_and_exports_it() {
        let dev = Default::default();
        let w: Vec<f32> = (0..OUT * IN).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1).collect();
        let (u, v) = ([0.5f32, -1.0, 0.25, 0.75], [1.0f32, 0.5, -0.5, 0.25, -1.0, 0.75]);
        let target: Vec<f32> = (0..OUT * IN).map(|i| w[i] + u[i / IN] * v[i % IN]).collect();
        let mut toy = Toy { lin: FastLinear::<Ad>::from_row_major(&w, None, IN, OUT, &dev), target: target.clone() };
        let samples: Vec<TrainSample> = (0..8)
            .map(|s| TrainSample {
                audio: (0..4 * IN).map(|i| (((i + s * 5) * 13 % 17) as f32 - 8.0) * 0.1).collect(),
                text: String::new(),
                language: None,
            })
            .collect();
        let cfg = TrainConfig { rank: 2, alpha: 2.0, lr: 0.05, epochs: 150, clip: 0.0, ..Default::default() };
        let mut losses = Vec::new();
        let adapter = train(&mut toy, &samples, &cfg, None, &mut |s| losses.push(s.loss)).unwrap();
        let (first, last) = (losses[..8].iter().sum::<f32>() / 8.0, losses[losses.len() - 8..].iter().sum::<f32>() / 8.0);
        assert!(last < first * 1e-3, "loss {first} -> {last}");
        // The exported pair reproduces the change of weights.
        let d = adapter.pairs["toy.attn.q.weight"].delta(1.0);
        let err = d.iter().zip(w.iter().zip(&target)).map(|(d, (w, t))| (w + d - t).abs()).fold(0.0, f32::max);
        assert!(err < 0.05, "max err {err}");
        // Resuming keeps the learned branch: the loss starts where it ended.
        let mut again = Vec::new();
        let cfg2 = TrainConfig { epochs: 1, lr: 1e-6, ..cfg.clone() };
        train(&mut toy, &samples, &cfg2, Some(&adapter), &mut |s| again.push(s.loss)).unwrap();
        assert!(again[0] < first * 1e-2, "resumed at {}", again[0]);
        // A filter that matches nothing is an error, not a silent no-op.
        let none = TrainConfig { targets: "nothing".into(), ..cfg };
        assert!(train(&mut toy, &samples, &none, None, &mut |_| {}).is_err());
    }
}
