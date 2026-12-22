//! QLoRA support: a frozen linear whose weight stays in its host storage
//! (quantized blocks, f16 or f32) inside the CPU autodiff graph.
//!
//! Forward runs the inference kernels; backward only needs `dx = dy W`
//! (the base weight is frozen, so it gets no gradient), computed by
//! dequantizing the weight a block of rows at a time. Training a 4-bit
//! model therefore holds its weights in about the same memory as
//! inference, plus the adapters and activations.

use std::sync::Arc;

use forja::custom::CustomOp;
use rayon::prelude::*;
use transcribe_core::backend::{Autodiff, Cpu};
use transcribe_core::tensor::Tensor;

use crate::fast_linear::{matmul_f32_f32_cpu, HostW};

pub(crate) type Ad = Autodiff<Cpu>;

/// Rows of the weight dequantized per backward block.
const BLOCK_ROWS: usize = 256;

impl HostW {
    /// `dy[m, n] @ W[n, k]` for this `[n, k]` weight (the input gradient of
    /// `x @ W^T`).
    pub(crate) fn matmul_t(&self, dy: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut dx = vec![0.0f32; m * k];
        let mut rows = Vec::with_capacity(BLOCK_ROWS * k);
        let mut wt = vec![0.0f32; k * BLOCK_ROWS];
        let mut dyc = vec![0.0f32; m * BLOCK_ROWS];
        for r0 in (0..n).step_by(BLOCK_ROWS) {
            let r = BLOCK_ROWS.min(n - r0);
            rows.clear();
            for o in r0..r0 + r {
                self.row_into(o, k, &mut rows);
            }
            // [r, k] -> [k, r], so the block is a `x @ w^T` product.
            wt[..k * r].par_chunks_mut(r).enumerate().for_each(|(i, col)| {
                for (j, c) in col.iter_mut().enumerate() {
                    *c = rows[j * k + i];
                }
            });
            for (row, src) in dyc[..m * r].chunks_exact_mut(r).zip(dy.chunks_exact(n)) {
                row.copy_from_slice(&src[r0..r0 + r]);
            }
            let part = matmul_f32_f32_cpu(&dyc[..m * r], m, r, &wt[..k * r], k, None);
            dx.par_iter_mut().zip(&part).for_each(|(d, p)| *d += p);
        }
        dx
    }
}

/// [`frozen_linear`] as an operation of the graph.
struct FrozenLinear {
    w: Arc<HostW>,
    bias: Option<Vec<f32>>,
    out_dim: usize,
}

impl CustomOp for FrozenLinear {
    fn name(&self) -> &str {
        "frozen_linear"
    }
    fn forward(&self, x: &[forja::Tensor]) -> forja::Tensor {
        let (m, k) = (x[0].shape()[0], x[0].shape()[1]);
        let y = self.w.matmul(x[0].as_slice().expect("a host tensor"), m, k, self.out_dim, self.bias.as_deref());
        forja::Tensor::from_vec(y, &[m, self.out_dim], x[0].device())
    }
    /// `dx = dy W`.
    fn backward(&self, x: &[forja::Tensor], _: &forja::Tensor, dy: &forja::Tensor) -> Vec<Option<forja::Tensor>> {
        let (m, k) = (x[0].shape()[0], x[0].shape()[1]);
        let dx = self.w.matmul_t(dy.as_slice().expect("a host tensor"), m, self.out_dim, k);
        vec![Some(forja::Tensor::from_vec(dx, &[m, k], dy.device()))]
    }
}

/// `x @ W^T + bias` with a frozen host weight, differentiable in `x`.
pub(crate) fn frozen_linear(x: Tensor<Ad, 2>, w: &Arc<HostW>, bias: Option<&[f32]>, in_dim: usize, out_dim: usize) -> Tensor<Ad, 2> {
    debug_assert_eq!(x.dims()[1], in_dim);
    let op = FrozenLinear { w: w.clone(), bias: bias.map(<[f32]>::to_vec), out_dim };
    Tensor::from_forja(forja::Tensor::custom(Arc::new(op), &[&x.forja()]), &x.device())
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::tensor::TensorData;
    use half::f16;

    fn rnd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// The input gradient through a frozen quantized/half weight equals the
    /// one through the same (dequantized) weight as a dense autodiff matmul,
    /// across a block boundary of the backward.
    #[test]
    fn frozen_linear_gradient_matches_dense() {
        let (m, k, n) = (3usize, 64usize, BLOCK_ROWS + 37);
        let w = rnd(n * k, 1);
        // Q8_0 blocks: f16 scale + 32 codes.
        let mut q8 = Vec::new();
        for blk in w.chunks(32) {
            let amax = blk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            q8.extend_from_slice(&f16::from_f32(d).to_le_bytes());
            q8.extend(blk.iter().map(|v| (v / d).round() as i8 as u8));
        }
        let q8 = HostW::Q8(transcribe_core::gguf::q8_blocks_from_bytes(&q8));
        let half = HostW::F16(w.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>().into());
        let x = rnd(m * k, 2);
        let r = rnd(m * n, 3);
        let dev = Default::default();
        for hw in [half, q8] {
            let mut dense = Vec::new();
            for o in 0..n {
                hw.row_into(o, k, &mut dense);
            }
            let hw = Arc::new(hw);
            let grad_of = |use_frozen: bool| {
                let xt = Tensor::<Ad, 2>::from_data(TensorData::new(x.clone(), [m, k]), &dev).require_grad();
                let y = if use_frozen {
                    frozen_linear(xt.clone(), &hw, None, k, n)
                } else {
                    let wt = Tensor::<Ad, 2>::from_data(TensorData::new(dense.clone(), [n, k]), &dev);
                    xt.clone().matmul(wt.transpose())
                };
                let loss = (y * Tensor::<Ad, 2>::from_data(TensorData::new(r.clone(), [m, n]), &dev)).sum();
                let g = loss.backward();
                crate::host_vec(&xt.grad(&g).expect("x gets a gradient"))
            };
            let (a, b) = (grad_of(true), grad_of(false));
            let scale = b.iter().fold(0.0f32, |s, v| s.max(v.abs()));
            for (u, v) in a.iter().zip(&b) {
                assert!((u - v).abs() <= 1e-4 * scale.max(1.0), "{u} vs {v}");
            }
        }
    }
}
