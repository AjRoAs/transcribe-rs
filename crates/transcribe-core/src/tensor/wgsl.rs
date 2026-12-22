//! Our own WGSL kernels on forja's GPU backend.

use forja::custom::Shader;
use forja::{DType, Tensor};

/// Invocations per workgroup of [`elementwise`].
const GROUP: usize = 64;
const MAX_GROUPS: usize = 65535;

/// Workgroups that cover `len` invocations, and the invocations in a full row of them.
fn grid(len: usize, group: usize) -> ([u32; 3], u32) {
    let groups = len.div_ceil(group).max(1);
    let x = groups.min(MAX_GROUPS);
    ([x as u32, groups.div_ceil(x) as u32, 1], (x * group) as u32)
}

/// One pass over a new tensor of `shape`: `body` runs for every element `i` and writes `o[i]`,
/// reading the inputs `a`, `b`, `c`... and the parameters `param(k)`. `functions` holds what it
/// calls. `name` identifies the kernel, which is compiled once.
pub fn elementwise(name: &str, inputs: &[&Tensor], params: &[u32], functions: &str, body: &str, shape: &[usize]) -> Tensor {
    let len: usize = shape.iter().product();
    let (groups, row) = grid(len, GROUP);
    let mut p = vec![row, len as u32];
    p.extend(params);
    let source = || {
        format!(
            "fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{functions}\n\
             @compute @workgroup_size({GROUP})\n\
             fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
             let i = g.x + g.y * p[0];\nif (i >= p[1]) {{ return; }}\n{body}\n}}"
        )
    };
    let types = vec!["f32"; inputs.len()];
    let shader = Shader { name, output: "f32", inputs: &types, source: &source };
    Tensor::dispatch(&shader, inputs, &p, groups, shape, DType::F32).expect("a GPU tensor")
}

/// `expr` of every element `x`.
pub fn map(name: &str, x: &Tensor, functions: &str, expr: &str) -> Tensor {
    elementwise(name, &[x], &[], functions, &format!("let x = a[i];\no[i] = {expr};"), x.shape())
}

/// `erfc` for WGSL, which has none: Numerical Recipes' `erfcc`, relative error below 1.2e-7.
pub const ERFC: &str = "fn erfc(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.5 * z);
    var s = 0.17087277;
    s = s * t - 0.82215223; s = s * t + 1.48851587; s = s * t - 1.13520398;
    s = s * t + 0.27886807; s = s * t - 0.18628806; s = s * t + 0.09678418;
    s = s * t + 0.37409196; s = s * t + 1.00002368; s = s * t - 1.26551223;
    let r = t * exp(s - z * z);
    return select(2.0 - r, r, x >= 0.0);
}";

/// Normalization of the rows of a `[rows, d]` tensor: what [`norm_rows`] computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Norm {
    /// `(x - mean) / sqrt(var + eps)`.
    Layer,
    /// `x / sqrt(mean(x^2) + eps)`.
    Rms,
}

/// LayerNorm or RMSNorm over the rows of `x`, times `w`, plus `b`, in one dispatch: a workgroup
/// per row, whose invocations add up its elements together.
pub fn norm_rows(x: &Tensor, w: Option<&Tensor>, b: Option<&Tensor>, eps: f32, norm: Norm) -> Tensor {
    let [rows, d] = x.shape() else { panic!("rows of a matrix, got {:?}", x.shape()) };
    let (groups, row) = grid(*rows, 1);
    let name = format!("norm_{norm:?}_{}{}", w.is_some() as u8, b.is_some() as u8);
    let mut inputs = vec![x];
    inputs.extend(w);
    inputs.extend(b);
    let source = || {
        let total = |term: &str| {
            format!(
                "acc = 0.0;\n\
                 for (var j = t; j < d; j += {GROUP}u) {{ let x = a[at + j]; acc += {term}; }}\n\
                 part[t] = acc;\nworkgroupBarrier();\n\
                 for (var n = {GROUP}u / 2u; n > 0u; n /= 2u) {{\n\
                 if (t < n) {{ part[t] += part[t + n]; }}\nworkgroupBarrier();\n}}\n"
            )
        };
        let center = if norm == Norm::Layer {
            format!("{}let mean = part[0] / f32(d);\nworkgroupBarrier();\n", total("x"))
        } else {
            "let mean = 0.0;\n".into()
        };
        let mut y = String::from("(a[at + j] - mean) * inv");
        let mut next = ["b", "c"].into_iter();
        if w.is_some() {
            y = format!("{y} * {}[j]", next.next().unwrap());
        }
        if b.is_some() {
            y = format!("{y} + {}[j]", next.next().unwrap());
        }
        format!(
            "var<workgroup> part: array<f32, {GROUP}>;\n\
             @compute @workgroup_size({GROUP})\n\
             fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{\n\
             let r = g.x + g.y * p[0]; let d = p[2];\n\
             let at = min(r, p[1] - 1u) * d;\nvar acc = 0.0;\n\
             {center}{}\
             let inv = 1.0 / sqrt(part[0] / f32(d) + bitcast<f32>(p[3]));\n\
             if (r >= p[1]) {{ return; }}\n\
             for (var j = t; j < d; j += {GROUP}u) {{ o[at + j] = {y}; }}\n}}",
            total("(x - mean) * (x - mean)")
        )
    };
    let types = vec!["f32"; inputs.len()];
    let shader = Shader { name: &name, output: "f32", inputs: &types, source: &source };
    let params = [row, *rows as u32, *d as u32, eps.to_bits()];
    Tensor::dispatch(&shader, &inputs, &params, groups, x.shape(), DType::F32).expect("a GPU tensor")
}
