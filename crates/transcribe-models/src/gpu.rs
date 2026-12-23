//! Hand-written WGSL kernels for matrix products and attention, dispatched
//! through forja. They run on [`transcribe_core::backend::Gpu`] tensors only.

use std::fmt::Write;

use forja::custom::Shader;
use forja::DType;
use transcribe_core::backend::Backend;
use transcribe_core::tensor::Tensor;

/// Kernel shape: each invocation computes `rows x (4 * vecs)` outputs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Cfg {
    rows: u32,
    vecs: u32,
    wg_x: u32,
    wg_y: u32,
}

/// Best of a sweep over rows {2,4,8} x vecs {1..4} x workgroup shapes on a
/// Radeon 880M (RADV), on linear-layer and encoder shapes.
const CFG: Cfg = Cfg { rows: 8, vecs: 2, wg_x: 32, wg_y: 1 };

/// For long encoders (`m >= BIG_ROWS`): a larger register tile and workgroups
/// laid along the columns. On `[1500,1280]x[1280,{1280,5120}]` it reached
/// 840 / 740 G multiply-adds per second against 650 / 550 for [`CFG`], which
/// in turn is 25-45% faster on 133-438 rows.
const CFG_BIG: Cfg = Cfg { rows: 8, vecs: 4, wg_x: 32, wg_y: 1 };
const BIG_ROWS: usize = 512;
/// Columns that a workgroup of [`CFG_BIG`] covers; with fewer, some of it would idle.
const BIG_COLS: usize = 512;

/// A single row: a decoder step.
const CFG_ROW: Cfg = Cfg { rows: 1, vecs: 2, wg_x: 32, wg_y: 1 };

impl Cfg {
    fn for_shape(m: usize, n: usize) -> Cfg {
        match m {
            1 => CFG_ROW,
            m if m >= BIG_ROWS && n >= BIG_COLS => CFG_BIG,
            _ => CFG,
        }
    }
    fn groups(self, m: usize, n: usize, batches: usize) -> [u32; 3] {
        [(n as u32).div_ceil(4 * self.vecs * self.wg_x), (m as u32).div_ceil(self.rows * self.wg_y), batches as u32]
    }
}

/// What a product does to its result before writing it.
#[derive(Clone, Copy)]
enum Then<'a> {
    Nothing,
    /// Adds this `[n]` to every row.
    Bias(&'a forja::Tensor),
    /// The same, and `max(_, 0)`.
    BiasRelu(&'a forja::Tensor),
}

/// How the right operand `[k, n]` of a product is stored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rhs {
    F32,
    /// Pairs of f16 in `u32` words, `n.div_ceil(2)` per row.
    F16,
}

/// WGSL for `o[bt, i, j] = sum_k a[bt, i, k] * b[bt, k, j]`.
///
/// One invocation owns a `rows x 4*vecs` block of the output: per `k` it
/// loads `rows` scalars of `a` and `vecs` vec4s of `b` and updates
/// `rows * vecs` vec4 accumulators. Edge blocks re-read the last valid
/// row/column instead of branching, and only write what is in range.
///
/// `tail` is [`Then`] as a number: from 1, the third input is added to every row.
///
/// Parameters: m, k, n, batch strides of `a` and `b`, words per row of `b`.
fn product(c: Cfg, rhs: Rhs, tail: u8) -> String {
    let (rows, vecs) = (c.rows, c.vecs);
    let cols = 4 * vecs;
    let mut s = String::new();
    let _ = write!(
        s,
        "@compute @workgroup_size({}, {}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
         let m = p[0]; let k = p[1]; let n = p[2]; let width = p[5];\n\
         let j0 = gid.x * {cols}u; let i0 = gid.y * {rows}u;\n\
         if (j0 >= n || i0 >= m) {{ return; }}\n\
         let ab = gid.z * p[3]; let bb = gid.z * p[4]; let ob = gid.z * m * n;\n",
        c.wg_x, c.wg_y
    );
    for r in 0..rows {
        let _ = writeln!(s, "let r{r} = ab + min(i0 + {r}u, m - 1u) * k;");
    }
    // Words of a row of `b` that the block reads.
    let words = if rhs == Rhs::F16 { cols / 2 } else { cols };
    let first = if rhs == Rhs::F16 { "j0 / 2u" } else { "j0" };
    for j in 0..words {
        let _ = writeln!(s, "let c{j} = bb + min({first} + {j}u, width - 1u);");
    }
    for r in 0..rows {
        for v in 0..vecs {
            let _ = writeln!(s, "var s{r}_{v} = vec4<f32>(0.0);");
        }
    }
    s.push_str("var at = 0u;\nfor (var l = 0u; l < k; l = l + 1u) {\n");
    for v in 0..vecs {
        let _ = match rhs {
            Rhs::F32 => {
                let j = 4 * v;
                writeln!(s, "let b{v} = vec4<f32>(b[c{} + at], b[c{} + at], b[c{} + at], b[c{} + at]);", j, j + 1, j + 2, j + 3)
            }
            Rhs::F16 => writeln!(s, "let b{v} = vec4<f32>(unpack2x16float(b[c{} + at]), unpack2x16float(b[c{} + at]));", 2 * v, 2 * v + 1),
        };
    }
    for r in 0..rows {
        let _ = writeln!(s, "let a{r} = a[r{r} + l];");
        for v in 0..vecs {
            let _ = writeln!(s, "s{r}_{v} = s{r}_{v} + a{r} * b{v};");
        }
    }
    s.push_str("at = at + width;\n}\n");
    for r in 0..rows {
        let _ = writeln!(s, "if (i0 + {r}u < m) {{\nlet base = ob + (i0 + {r}u) * n + j0;");
        for v in 0..vecs {
            for e in 0..4 {
                let j = 4 * v + e;
                let y = match tail {
                    0 => format!("s{r}_{v}[{e}]"),
                    1 => format!("s{r}_{v}[{e}] + c[j0 + {j}u]"),
                    _ => format!("max(s{r}_{v}[{e}] + c[j0 + {j}u], 0.0)"),
                };
                let _ = writeln!(s, "if (j0 + {j}u < n) {{ o[base + {j}u] = {y}; }}");
            }
        }
        s.push_str("}\n");
    }
    s.push_str("}\n");
    s
}

/// Runs [`product`] and returns `[batches * m, n]` values shaped as `shape`.
#[allow(clippy::too_many_arguments)]
fn run_product(a: &forja::Tensor, b: &forja::Tensor, then: Then, rhs: Rhs, [m, k, n]: [usize; 3], [na, nb]: [usize; 2], shape: &[usize]) -> forja::Tensor {
    let c = Cfg::for_shape(m, n);
    let (tail, bias) = match then {
        Then::Nothing => (0, None),
        Then::Bias(b) => (1, Some(b)),
        Then::BiasRelu(b) => (2, Some(b)),
    };
    let width = if rhs == Rhs::F16 { n.div_ceil(2) } else { n };
    let params = [m, k, n, if na == 1 { 0 } else { m * k }, if nb == 1 { 0 } else { k * width }, width].map(|v| v as u32);
    let name = format!("product_{rhs:?}_{}x{}_{}", c.rows, c.vecs, tail);
    let types = ["f32", if rhs == Rhs::F16 { "u32" } else { "f32" }, "f32"];
    let mut inputs = vec![a, b];
    inputs.extend(bias);
    let shader = Shader { name: &name, output: "f32", inputs: &types[..inputs.len()], source: &|| product(c, rhs, tail) };
    forja::Tensor::dispatch(&shader, &inputs, &params, c.groups(m, n, na.max(nb)), shape, DType::F32).expect("a GPU tensor")
}

/// `[.., m, k] x [.., k, n]`. Batch dims must match, or one side must hold a
/// single matrix; anything else goes to forja's product.
pub(crate) fn matmul<B: Backend, const D: usize>(a: Tensor<B, D>, b: Tensor<B, D>) -> Tensor<B, D> {
    let (ad, bd) = (a.dims(), b.dims());
    let (na, nb): (usize, usize) = (ad[..D - 2].iter().product(), bd[..D - 2].iter().product());
    let same = ad[..D - 2] == bd[..D - 2];
    let (m, k, n) = (ad[D - 2], ad[D - 1], bd[D - 1]);
    if k != bd[D - 2] || !(same || na == 1 || nb == 1) || na * nb * m * k * n == 0 {
        return a.matmul(b);
    }
    let mut shape = if same || nb == 1 { ad } else { bd };
    shape[D - 2] = m;
    shape[D - 1] = n;
    let device = a.device();
    Tensor::from_forja(run_product(&a.forja(), &b.forja(), Then::Nothing, Rhs::F32, [m, k, n], [na, nb], &shape), &device)
}

/// `a @ b + bias`, the bias added to every row in the same pass.
pub(crate) fn matmul_bias<B: Backend>(a: Tensor<B, 2>, b: &Tensor<B, 2>, bias: &Tensor<B, 1>) -> Tensor<B, 2> {
    with_bias(a, b, bias, false)
}

/// `relu(a @ b + bias)` in one pass.
pub(crate) fn matmul_bias_relu<B: Backend>(a: Tensor<B, 2>, b: &Tensor<B, 2>, bias: &Tensor<B, 1>) -> Tensor<B, 2> {
    with_bias(a, b, bias, true)
}

fn with_bias<B: Backend>(a: Tensor<B, 2>, b: &Tensor<B, 2>, bias: &Tensor<B, 1>, relu: bool) -> Tensor<B, 2> {
    let ([m, k], [bk, n]) = (a.dims(), b.dims());
    assert_eq!((k, n), (bk, bias.dims()[0]), "product of {:?}, {:?} and a bias of {:?}", a.dims(), b.dims(), bias.dims());
    let device = a.device();
    if m * n * k == 0 {
        return Tensor::zeros([m, n], &device);
    }
    let bias = bias.forja();
    let then = if relu { Then::BiasRelu(&bias) } else { Then::Bias(&bias) };
    Tensor::from_forja(run_product(&a.forja(), &b.forja(), then, Rhs::F32, [m, k, n], [1, 1], &[m, n]), &device)
}

/// Whether GPU linear layers store eligible weights as packed F16
/// (`TRANSCRIBE_GPU_F16=0` forces F32 for A/B checks).
pub(crate) fn use_f16_weights() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TRANSCRIBE_GPU_F16").as_deref() != Ok("0"))
}

/// Pack row-major `[out_dim, in_dim]` f32 weights into transposed `[in_dim, out_dim.div_ceil(2)]`
/// pairs of IEEE 754 f16 stored as `i32` bit patterns (odd trailing column padded with 0).
pub(crate) fn pack_f16_rhs(w_row_major: &[f32], out_dim: usize, in_dim: usize) -> Vec<i32> {
    use rayon::prelude::*;
    let n_u32 = out_dim.div_ceil(2);
    let mut out = vec![0i32; in_dim * n_u32];
    out.par_chunks_mut(n_u32).enumerate().for_each(|(k, row)| {
        for p in 0..n_u32 {
            let r0 = 2 * p;
            let lo = half::f16::from_f32(w_row_major[r0 * in_dim + k]).to_bits() as u32;
            let hi = if r0 + 1 < out_dim { half::f16::from_f32(w_row_major[(r0 + 1) * in_dim + k]).to_bits() as u32 } else { 0 };
            row[p] = (lo | (hi << 16)) as i32;
        }
    });
    out
}

/// `[m, k] x [k, n]` with the right operand as [`pack_f16_rhs`] stores it.
pub(crate) fn matmul_f16<B: Backend>(a: Tensor<B, 2>, packed: &forja::Tensor, n: usize, bias: Option<&Tensor<B, 1>>) -> Tensor<B, 2> {
    let [m, k] = a.dims();
    let device = a.device();
    if m * n * k == 0 {
        return Tensor::zeros([m, n], &device);
    }
    let bias = bias.map(Tensor::forja);
    let then = bias.as_ref().map_or(Then::Nothing, Then::Bias);
    Tensor::from_forja(run_product(&a.forja(), packed, then, Rhs::F16, [m, k, n], [1, 1], &[m, n]), &device)
}

/// Queries per workgroup of the attention kernel.
const ATT_WG: u32 = 32;

/// WGSL for unmasked multi-head attention over `[T, heads * 4 * hd4]` rows:
/// queries `a`, keys `b`, values `c`.
///
/// One invocation owns one (query, head): it walks the keys once, keeping a
/// running maximum and rescaling the partial sums when it grows (the online
/// softmax of flash attention), so the `[heads, Tq, Tk]` score and
/// probability tensors are never written to memory.
///
/// Parameters: tq, tk, row length in vec4s, bits of the score scale.
fn attention_wgsl(hd4: u32) -> String {
    let mut s = String::new();
    let _ = write!(
        s,
        "@compute @workgroup_size({ATT_WG}, 1, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
         let tq = p[0]; let tk = p[1]; let d4 = p[2];\n\
         let scale = bitcast<f32>(p[3]);\n\
         if (gid.x >= tq) {{ return; }}\n\
         let hb = gid.y * {hd4}u;\n\
         let qb = gid.x * d4 + hb;\n"
    );
    for d in 0..hd4 {
        let _ = writeln!(s, "let q{d} = a[qb + {d}u] * scale;\nvar y{d} = vec4<f32>(0.0);");
    }
    s.push_str("var m = -3.0e38;\nvar l = 0.0;\nvar kb = hb;\nfor (var j = 0u; j < tk; j = j + 1u) {\n");
    // Four partial sums keep the dependency chain of the dot product short.
    for i in 0..4.min(hd4) {
        let _ = writeln!(s, "var s{i} = q{i} * b[kb + {i}u];");
    }
    for d in 4..hd4 {
        let _ = writeln!(s, "s{} = s{} + q{d} * b[kb + {d}u];", d % 4, d % 4);
    }
    let parts: Vec<String> = (0..4.min(hd4)).map(|i| format!("s{i}")).collect();
    let _ = writeln!(s, "let sv = {};\nlet sc = sv.x + sv.y + sv.z + sv.w;", parts.join(" + "));
    s.push_str("if (sc > m) {\nlet f = exp(m - sc);\nl = l * f;\n");
    for d in 0..hd4 {
        let _ = writeln!(s, "y{d} = y{d} * f;");
    }
    s.push_str("m = sc;\n}\nlet w = exp(sc - m);\nl = l + w;\n");
    for d in 0..hd4 {
        let _ = writeln!(s, "y{d} = y{d} + w * c[kb + {d}u];");
    }
    s.push_str("kb = kb + d4;\n}\nlet inv = 1.0 / l;\n");
    for d in 0..hd4 {
        let _ = writeln!(s, "o[qb + {d}u] = y{d} * inv;");
    }
    s.push_str("}\n");
    s
}

/// Whether [`attention`] should handle this head size. The kernel keeps the
/// query and the output of a head in registers: at 128 dims (64 vec4s) it
/// measured 9% slower than the separate ops, at 64 dims 1.1-1.5x faster.
pub(crate) fn attention_supported(head_dim: usize) -> bool {
    head_dim % 4 == 0 && (4..=64).contains(&head_dim)
}

/// `softmax(Q_h K_h^T * scale) V_h` for every head, with `q: [Tq, d]`,
/// `k`, `v: [Tk, d]` holding the heads side by side; returns `[Tq, d]`.
pub(crate) fn attention<B: Backend>(q: Tensor<B, 2>, k: Tensor<B, 2>, v: Tensor<B, 2>, n_heads: usize, scale: f32) -> Tensor<B, 2> {
    let [tq, d] = q.dims();
    let [tk, _] = k.dims();
    debug_assert!(attention_supported(d / n_heads) && k.dims() == v.dims() && k.dims()[1] == d);
    let hd4 = (d / n_heads / 4) as u32;
    let name = format!("attention_{hd4}");
    let vec4 = "vec4<f32>";
    let shader = Shader { name: &name, output: vec4, inputs: &[vec4; 3], source: &|| attention_wgsl(hd4) };
    let params = [tq as u32, tk as u32, (d / 4) as u32, scale.to_bits()];
    let groups = [(tq as u32).div_ceil(ATT_WG), n_heads as u32, 1];
    let y = forja::Tensor::dispatch(&shader, &[&q.forja(), &k.forja(), &v.forja()], &params, groups, &[tq, d], DType::F32);
    Tensor::from_forja(y.expect("a GPU tensor"), &q.device())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_f16_rhs_roundtrips_even_and_odd_out_dim() {
        for (out_dim, in_dim) in [(6usize, 4usize), (5, 3)] {
            let w: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i as f32) - 10.0) * 0.25).collect();
            let packed = pack_f16_rhs(&w, out_dim, in_dim);
            let n_u32 = out_dim.div_ceil(2);
            assert_eq!(packed.len(), in_dim * n_u32);
            for k in 0..in_dim {
                for j in 0..out_dim {
                    let word = packed[k * n_u32 + j / 2] as u32;
                    let bits = if j % 2 == 0 { (word & 0xFFFF) as u16 } else { (word >> 16) as u16 };
                    assert_eq!(half::f16::from_bits(bits).to_f32(), w[j * in_dim + k], "k={k} j={j}");
                }
                if out_dim % 2 == 1 {
                    assert_eq!(packed[k * n_u32 + n_u32 - 1] as u32 >> 16, 0);
                }
            }
        }
    }

    /// Needs a GPU: `cargo test -- --ignored gpu_f16_product`.
    #[test]
    #[ignore]
    fn gpu_f16_product_matches_f32() {
        use transcribe_core::backend::Gpu;
        use transcribe_core::tensor::TensorData;
        let (device, _) = transcribe_core::backend::init_gpu(None).unwrap();
        for (m, k, n) in [(1usize, 20usize, 33usize), (7, 40, 64), (600, 24, 51)] {
            let val = |i: usize| ((i * 7919) % 41) as f32 * 0.125 - 2.5;
            let x: Vec<f32> = (0..m * k).map(val).collect();
            let w: Vec<f32> = (0..n * k).map(|i| val(i + 3)).collect();
            let packed = forja::Tensor::from_i32(pack_f16_rhs(&w, n, k), &[k, n.div_ceil(2)], &Gpu::open(&device));
            let got = matmul_f16(Tensor::<Gpu, 2>::from_data(TensorData::new(x.clone(), [m, k]), &device), &packed, n, None);
            let got: Vec<f32> = got.into_data().into_vec().unwrap();
            for i in 0..m {
                for j in 0..n {
                    let want: f32 = (0..k).map(|l| x[i * k + l] * w[j * k + l]).sum();
                    assert!((got[i * n + j] - want).abs() < 1e-3, "{m}x{k}x{n} ({i},{j})");
                }
            }
        }
    }
}
