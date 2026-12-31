//! Large products of a CPU session on an AMD XDNA 2 NPU, with `TRANSCRIBE_NPU=1`.
//!
//! The device multiplies bf16 blocks of 512x512 and nothing else, so only products of several
//! nearly full blocks go to it: feed-forward layers over many frames, never a decoder step.
//! Weights keep 8 significant bits there: close to Q8_0, not to F16.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use forja::backend::offload::MatMulEngine;
use forja::backend::MatMul;
use half::bf16;
use rayon::prelude::*;

use crate::fast_linear::HostW;

type Engine = Box<dyn MatMulEngine>;

/// The NPU, if it was asked for and opens.
pub(crate) fn engine() -> Option<&'static dyn MatMulEngine> {
    static ENGINE: OnceLock<Option<Engine>> = OnceLock::new();
    let engine = ENGINE.get_or_init(|| {
        if std::env::var("TRANSCRIBE_NPU").as_deref() != Ok("1") {
            return None;
        }
        open().inspect_err(|e| eprintln!("TRANSCRIBE_NPU: {e}; using the CPU")).ok()
    });
    engine.as_deref()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn open() -> Result<Engine, String> {
    use forja::backend::{npu, xdna::Xdna};
    let npu = npu::detect().into_iter().find(npu::NpuInfo::is_xdna2).ok_or("no XDNA 2 NPU found")?;
    Ok(Box::new(Xdna::open(&npu.node).map_err(|e| e.to_string())?))
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn open() -> Result<Engine, String> {
    Err("only on x86-64 Linux".into())
}

/// `x @ W^T + bias` on `engine`, for `x: [m, k]` and `host: [n, k]`. `None` when the CPU has to
/// do it. `half` keeps the weight in bf16 from its first product on.
pub(crate) fn matmul(
    engine: &dyn MatMulEngine,
    x: &[f32],
    [m, k, n]: [usize; 3],
    host: &HostW,
    half: &OnceLock<Vec<bf16>>,
    bias: Option<&[f32]>,
) -> Option<Vec<f32>> {
    static FAILED: AtomicBool = AtomicBool::new(false);
    let d = MatMul { batch: 1, m, k, n, ta: false, tb: true };
    // The engine holds a lock while it waits for rayon: from inside a task that can deadlock.
    if !engine.accepts(&d) || FAILED.load(Ordering::Relaxed) || rayon::current_thread_index().is_some() {
        return None;
    }
    let w = half.get_or_init(|| {
        let mut w = vec![bf16::ZERO; n * k];
        w.par_chunks_mut(k).enumerate().for_each_init(Vec::new, |row, (r, to)| {
            row.clear();
            host.row_into(r, k, row);
            to.iter_mut().zip(&*row).for_each(|(o, &v)| *o = bf16::from_f32(v));
        });
        w
    });
    let mut out = vec![0.0f32; m * n];
    if let Err(e) = engine.product_bf16(x, w, d, &mut out)? {
        // Not again: a failed product never gets its buffers back.
        FAILED.store(true, Ordering::Relaxed);
        eprintln!("NPU: {e}; using the CPU from here on");
        return None;
    }
    if let Some(b) = bias {
        out.par_chunks_mut(n).for_each(|row| row.iter_mut().zip(b).for_each(|(o, &v)| *o += v));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the NPU computes, slowly; it takes products of 40 rows or more.
    struct Fake;
    impl MatMulEngine for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn accepts(&self, d: &MatMul) -> bool {
            d.m >= 40
        }
        fn product(&self, _: &[f32], _: &[f32], _: MatMul, _: &mut [f32]) -> forja::Result<()> {
            unreachable!("weights go in bf16")
        }
        fn product_bf16(&self, a: &[f32], b: &[bf16], d: MatMul, out: &mut [f32]) -> Option<forja::Result<()>> {
            assert!(d.tb && !d.ta);
            for (i, o) in out.iter_mut().enumerate() {
                let (a, b) = (&a[i / d.n * d.k..][..d.k], &b[i % d.n * d.k..][..d.k]);
                *o = a.iter().zip(b).map(|(&a, &b)| bf16::from_f32(a).to_f32() * b.to_f32()).sum();
            }
            Some(Ok(()))
        }
    }

    fn check(engine: &dyn MatMulEngine, [m, k, n]: [usize; 3]) {
        // Multiples of 1/16 up to 8: exact in bf16.
        let make = |len: usize, seed: usize| (0..len).map(|i| ((i * 7919 + seed) % 255) as f32 / 16.0 - 8.0).collect::<Vec<f32>>();
        let (x, w, b) = (make(m * k, 1), HostW::F32(make(n * k, 5)), make(n, 9));
        let want = w.matmul(&x, m, k, n, Some(&b));
        let half = OnceLock::new();
        for _ in 0..2 {
            let got = matmul(engine, &x, [m, k, n], &w, &half, Some(&b)).expect("accepted");
            // Sums of `k` products below 64, in f32 and in another order.
            let most = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(most <= 64.0 * k as f32 * f32::EPSILON * 8.0, "{m}x{k}x{n}: {most}");
        }
        assert!(matmul(engine, &x[..k], [1, k, n], &w, &OnceLock::new(), None).is_none(), "a decoder step stays on the CPU");
    }

    #[test]
    fn products_match_the_host_kernels() {
        check(&Fake, [40, 64, 24]);
    }

    /// The real device: `cargo test --release -p transcribe-models npu -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs an XDNA 2 NPU"]
    fn xdna_matches_the_host_kernels() {
        let npu = open().unwrap();
        for shape in [[1500, 512, 2048], [1500, 1280, 5120], [1750, 1024, 4096]] {
            check(&*npu, shape);
            let [m, k, n] = shape;
            let (x, w, half) = (vec![0.5f32; m * k], HostW::F16(vec![half::f16::ONE; n * k].into()), OnceLock::new());
            let best = |f: &dyn Fn()| (0..10).map(|_| { let t = std::time::Instant::now(); f(); t.elapsed() }).min().unwrap();
            let cpu = best(&|| drop(w.matmul(&x, m, k, n, None)));
            let npu = best(&|| drop(matmul(&*npu, &x, shape, &w, &half, None).unwrap()));
            eprintln!("{m}x{k}x{n}: CPU {cpu:.1?}, NPU {npu:.1?}");
        }
    }
}
