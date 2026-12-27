//! Hand-written WGSL matrix product for the wgpu backend, registered as a
//! custom operation in burn's fusion stream.
//!
//! cubecl's matmul pays per 128-row tile of the left operand: a 133-frame
//! encoder costs twice a 128-frame one. This kernel has no such step; measured
//! per op against burn's (ms): `[133,512]x[512,2048]` 0.25 vs 0.78,
//! `[264,512]x[512,2048]` 0.49 vs 0.92, `[1500,384]x[384,1536]` 1.27 vs 1.52,
//! `[750,1280]x[1280,5120]` 8.2 vs 7.7 (the one shape where it does not win).

use std::any::Any;
use std::collections::HashMap;
use std::sync::Mutex;

use burn::backend::wgpu::{KernelSource, SourceKernel, SourceTemplate, WgpuDevice, WgpuRuntime};
use burn::tensor::{DType, Int, Shape, Tensor, TensorPrimitive};
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::CubeBackend;
use burn_fusion::client::FusionClient;
use burn_fusion::stream::{Operation, OperationStreams};
use burn_fusion::{FusionBackend, FusionRuntime};
use burn_ir::{CustomOpIr, HandleContainer, OperationIr};
use cubecl::server::Bindings;
use cubecl::prelude::KernelId;
use cubecl::{CubeCount, CubeDim};
use transcribe_core::backend::Gpu;

type Inner = CubeBackend<WgpuRuntime, f32, i32, u32>;
type Rt = <Inner as FusionBackend>::FusionRuntime;
type Handle = <Rt as FusionRuntime>::FusionHandle;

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
const CFG: Cfg = Cfg { rows: 4, vecs: 2, wg_x: 8, wg_y: 8 };

/// For long encoders (`m >= BIG_ROWS`): a larger register tile and workgroups
/// laid along the columns. On `[1500,1280]x[1280,{1280,5120}]` it reached
/// 840 / 740 G multiply-adds per second against 650 / 550 for [`CFG`], which
/// in turn is 25-45% faster on 133-438 rows.
const CFG_BIG: Cfg = Cfg { rows: 8, vecs: 4, wg_x: 32, wg_y: 1 };
const BIG_ROWS: usize = 512;

/// Below this many left-hand rows burn's kernel is faster (single-row decoder
/// steps: 0.09 ms against 0.17 ms).
const MIN_ROWS: usize = 32;

/// Above this many output columns burn's kernel is faster: the inner loop
/// walks `b` down a column, `n` floats per step, and very wide right operands
/// (a 25k-entry CTC head) make every step a cache miss.
const MAX_COLS: usize = 4096;

/// WGSL for `out[bt, i, j] = sum_k a[bt, i, k] * b[bt, k, j]`.
///
/// One invocation owns a `rows x 4*vecs` block of the output: per `k` it
/// loads `rows` scalars of `a` and `vecs` vec4s of `b` and updates
/// `rows * vecs` vec4 accumulators. Edge blocks re-read the last valid
/// row/column instead of branching, and only write what is in range.
fn wgsl(c: Cfg) -> String {
    use std::fmt::Write;
    let (rows, vecs) = (c.rows, c.vecs);
    let cols = 4 * vecs;
    let mut s = String::new();
    let _ = write!(
        s,
        "@group(0) @binding(0) var<storage, read_write> a: array<f32>;\n\
         @group(0) @binding(1) var<storage, read_write> b: array<f32>;\n\
         @group(0) @binding(2) var<storage, read_write> o: array<f32>;\n\
         // m, k, n, a_batch_stride, b_batch_stride\n\
         @group(0) @binding(3) var<storage, read_write> info: array<u32>;\n\
         @compute @workgroup_size({}, {}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
         let m = info[0]; let k = info[1]; let n = info[2];\n\
         let j0 = gid.x * {cols}u; let i0 = gid.y * {rows}u;\n\
         if (j0 >= n || i0 >= m) {{ return; }}\n\
         let ab = gid.z * info[3]; let bb = gid.z * info[4]; let ob = gid.z * m * n;\n",
        c.wg_x, c.wg_y
    );
    for r in 0..rows {
        let _ = writeln!(s, "let r{r} = ab + min(i0 + {r}u, m - 1u) * k;");
    }
    for j in 0..cols {
        let _ = writeln!(s, "let c{j} = bb + min(j0 + {j}u, n - 1u);");
    }
    for r in 0..rows {
        for v in 0..vecs {
            let _ = writeln!(s, "var s{r}_{v} = vec4<f32>(0.0);");
        }
    }
    s.push_str("var p = 0u;\nfor (var kk = 0u; kk < k; kk = kk + 1u) {\n");
    for v in 0..vecs {
        let j = 4 * v;
        let _ = writeln!(
            s,
            "let b{v} = vec4<f32>(b[c{} + p], b[c{} + p], b[c{} + p], b[c{} + p]);",
            j, j + 1, j + 2, j + 3
        );
    }
    for r in 0..rows {
        let _ = writeln!(s, "let a{r} = a[r{r} + kk];");
        for v in 0..vecs {
            let _ = writeln!(s, "s{r}_{v} = s{r}_{v} + a{r} * b{v};");
        }
    }
    s.push_str("p = p + n;\n}\n");
    for r in 0..rows {
        let _ = writeln!(s, "if (i0 + {r}u < m) {{\nlet base = ob + (i0 + {r}u) * n + j0;");
        for v in 0..vecs {
            for e in 0..4 {
                let j = 4 * v + e;
                let _ = writeln!(s, "if (j0 + {j}u < n) {{ o[base + {j}u] = s{r}_{v}[{e}]; }}");
            }
        }
        s.push_str("}\n");
    }
    s.push_str("}\n");
    s
}

struct MmKernel(Cfg);

impl KernelSource for MmKernel {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(wgsl(self.0))
    }

    fn id(&self) -> KernelId {
        KernelId::new::<Self>().info(self.0)
    }
}

/// Which implementation [`matmul`] uses (`TRANSCRIBE_GPU_MM`): `custom`
/// (default) or `burn` for A/B runs.
fn use_custom() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TRANSCRIBE_GPU_MM").as_deref() != Ok("burn"))
}

/// `[.., m, k] x [.., k, n]` on the device. Batch dims must match, or one
/// side must hold a single matrix; anything else goes to burn's matmul.
pub(crate) fn matmul<const D: usize>(a: Tensor<Gpu, D>, b: Tensor<Gpu, D>) -> Tensor<Gpu, D> {
    let (ad, bd) = (a.dims(), b.dims());
    let (na, nb): (usize, usize) = (ad[..D - 2].iter().product(), bd[..D - 2].iter().product());
    let same = ad[..D - 2] == bd[..D - 2];
    if !use_custom()
        || D < 2
        || ad[D - 2] < MIN_ROWS
        || bd[D - 1] > MAX_COLS
        || ad[D - 1] != bd[D - 2]
        || !(same || na == 1 || nb == 1)
    {
        return a.matmul(b);
    }
    let lead = if same || nb == 1 { ad } else { bd };
    let mut shape = lead.to_vec();
    shape[D - 2] = ad[D - 2];
    shape[D - 1] = bd[D - 1];
    if shape.iter().product::<usize>() == 0 || ad[D - 1] == 0 {
        return a.matmul(b);
    }

    let (TensorPrimitive::Float(lhs), TensorPrimitive::Float(rhs)) = (a.into_primitive(), b.into_primitive()) else {
        unreachable!("float tensors")
    };
    let mut streams = OperationStreams::default();
    streams.tensor(&lhs);
    streams.tensor(&rhs);
    let out = lhs.client.tensor_uninitialized(shape, DType::F32);
    let desc = CustomOpIr::new("transcribe_matmul", &[lhs.into_ir(), rhs.into_ir()], &[out.to_ir_out()]);
    out.client.register(streams, OperationIr::Custom(desc.clone()), MmOp { desc });
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

#[derive(Debug)]
struct MmOp {
    desc: CustomOpIr,
}

impl Operation<Rt> for MmOp {
    fn execute(&self, handles: &mut HandleContainer<Handle>) {
        let ([lhs, rhs], [out]) = self.desc.as_fixed();
        let lhs = handles.get_float_tensor::<Inner>(lhs);
        let rhs = handles.get_float_tensor::<Inner>(rhs);
        let res = launch(lhs, rhs, &out.shape);
        handles.register_float_tensor::<Inner>(&out.id, res);
    }
}

fn launch(lhs: CubeTensor<WgpuRuntime>, rhs: CubeTensor<WgpuRuntime>, out_shape: &[usize]) -> CubeTensor<WgpuRuntime> {
    let lhs = into_contiguous(lhs);
    let rhs = into_contiguous(rhs);
    let d = out_shape.len();
    let (m, n) = (out_shape[d - 2], out_shape[d - 1]);
    let k = lhs.shape.dims[d - 1];
    let batches: usize = out_shape[..d - 2].iter().product();
    let na: usize = lhs.shape.dims[..d - 2].iter().product();
    let nb: usize = rhs.shape.dims[..d - 2].iter().product();

    let client = lhs.client.clone();
    let info: [u32; 5] = [
        m as u32,
        k as u32,
        n as u32,
        if na == 1 { 0 } else { (m * k) as u32 },
        if nb == 1 { 0 } else { (k * n) as u32 },
    ];
    let info = param_buffer(&lhs.device, info, |b| client.create(b));
    let out = client.empty(batches * m * n * core::mem::size_of::<f32>());
    let res = CubeTensor::new_contiguous(
        client.clone(),
        lhs.device.clone(),
        Shape::from(out_shape.to_vec()),
        out.clone(),
        DType::F32,
    );
    let c = if m >= BIG_ROWS { CFG_BIG } else { CFG };
    let count = CubeCount::Static(
        (n as u32).div_ceil(4 * c.vecs * c.wg_x),
        (m as u32).div_ceil(c.rows * c.wg_y),
        batches as u32,
    );
    client.execute(
        Box::new(SourceKernel::new(MmKernel(c), CubeDim::new(c.wg_x, c.wg_y, 1))),
        count,
        Bindings::new().with_buffers(vec![
            lhs.handle.binding(),
            rhs.handle.binding(),
            out.binding(),
            info.binding(),
        ]),
    );
    res
}

/// Small uniform block for a kernel. Uploading a buffer ends the current
/// compute pass, so each distinct block is created once per device and reused.
fn param_buffer(device: &WgpuDevice, info: [u32; 5], create: impl FnOnce(&[u8]) -> cubecl::server::Handle) -> cubecl::server::Handle {
    static INFO: Mutex<Option<HashMap<(WgpuDevice, [u32; 5]), cubecl::server::Handle>>> = Mutex::new(None);
    INFO.lock()
        .expect("gpu_mm info cache")
        .get_or_insert_with(HashMap::new)
        .entry((device.clone(), info))
        .or_insert_with(|| create(bytemuck::cast_slice(&info)))
        .clone()
}

// ---------------------------------------------------------------------------
// Fused multi-head attention
// ---------------------------------------------------------------------------

/// Queries per workgroup of the attention kernel.
const ATT_WG: u32 = 32;

/// WGSL for unmasked multi-head attention over `[T, heads * 4 * hd4]` rows.
///
/// One invocation owns one (query, head): it walks the keys once, keeping a
/// running maximum and rescaling the partial sums when it grows (the online
/// softmax of flash attention), so the `[heads, Tq, Tk]` score and
/// probability tensors are never written to memory.
fn attention_wgsl(hd4: u32) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = write!(
        s,
        "@group(0) @binding(0) var<storage, read_write> q: array<vec4<f32>>;\n\
         @group(0) @binding(1) var<storage, read_write> k: array<vec4<f32>>;\n\
         @group(0) @binding(2) var<storage, read_write> v: array<vec4<f32>>;\n\
         @group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;\n\
         // tq, tk, row length in vec4s, bits of the score scale\n\
         @group(0) @binding(4) var<storage, read_write> info: array<u32>;\n\
         @compute @workgroup_size({ATT_WG}, 1, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
         let tq = info[0]; let tk = info[1]; let d4 = info[2];\n\
         let scale = bitcast<f32>(info[3]);\n\
         if (gid.x >= tq) {{ return; }}\n\
         let hb = gid.y * {hd4}u;\n\
         let qb = gid.x * d4 + hb;\n"
    );
    for d in 0..hd4 {
        let _ = writeln!(s, "let q{d} = q[qb + {d}u] * scale;\nvar a{d} = vec4<f32>(0.0);");
    }
    s.push_str("var m = -3.0e38;\nvar l = 0.0;\nvar kb = hb;\nfor (var j = 0u; j < tk; j = j + 1u) {\n");
    // Four partial sums keep the dependency chain of the dot product short.
    for c in 0..4.min(hd4) {
        let _ = writeln!(s, "var s{c} = q{c} * k[kb + {c}u];");
    }
    for d in 4..hd4 {
        let _ = writeln!(s, "s{} = s{} + q{d} * k[kb + {d}u];", d % 4, d % 4);
    }
    let parts: Vec<String> = (0..4.min(hd4)).map(|c| format!("s{c}")).collect();
    let _ = writeln!(s, "let sv = {};\nlet sc = sv.x + sv.y + sv.z + sv.w;", parts.join(" + "));
    s.push_str("if (sc > m) {\nlet c = exp(m - sc);\nl = l * c;\n");
    for d in 0..hd4 {
        let _ = writeln!(s, "a{d} = a{d} * c;");
    }
    s.push_str("m = sc;\n}\nlet p = exp(sc - m);\nl = l + p;\n");
    for d in 0..hd4 {
        let _ = writeln!(s, "a{d} = a{d} + p * v[kb + {d}u];");
    }
    s.push_str("kb = kb + d4;\n}\nlet inv = 1.0 / l;\n");
    for d in 0..hd4 {
        let _ = writeln!(s, "o[qb + {d}u] = a{d} * inv;");
    }
    s.push_str("}\n");
    s
}

struct AttKernel(u32);

impl KernelSource for AttKernel {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(attention_wgsl(self.0))
    }

    fn id(&self) -> KernelId {
        KernelId::new::<Self>().info(self.0)
    }
}

/// Whether [`attention`] should handle this head size. The kernel keeps the
/// query and the output of a head in registers: at 128 dims (64 vec4s) it
/// measured 9% slower than the separate ops, at 64 dims 1.1-1.5x faster.
pub(crate) fn attention_supported(head_dim: usize) -> bool {
    use_custom() && head_dim % 4 == 0 && (4..=64).contains(&head_dim)
}

/// `softmax(Q_h K_h^T * scale) V_h` for every head, with `q: [Tq, d]`,
/// `k`, `v: [Tk, d]` holding the heads side by side; returns `[Tq, d]`.
pub(crate) fn attention(
    q: Tensor<Gpu, 2>,
    k: Tensor<Gpu, 2>,
    v: Tensor<Gpu, 2>,
    n_heads: usize,
    scale: f32,
) -> Tensor<Gpu, 2> {
    let [tq, d] = q.dims();
    debug_assert!(attention_supported(d / n_heads) && k.dims() == v.dims() && k.dims()[1] == d);
    let prim = |t: Tensor<Gpu, 2>| match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        _ => unreachable!("float tensor"),
    };
    let (q, k, v) = (prim(q), prim(k), prim(v));
    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    let out = q.client.tensor_uninitialized(vec![tq, d], DType::F32);
    let desc = CustomOpIr::new(
        "transcribe_attention",
        &[q.into_ir(), k.into_ir(), v.into_ir()],
        &[out.to_ir_out()],
    );
    out.client.register(streams, OperationIr::Custom(desc.clone()), AttOp { desc, n_heads, scale });
    Tensor::from_primitive(TensorPrimitive::Float(out))
}

#[derive(Debug)]
struct AttOp {
    desc: CustomOpIr,
    n_heads: usize,
    scale: f32,
}

impl Operation<Rt> for AttOp {
    fn execute(&self, handles: &mut HandleContainer<Handle>) {
        let ([q, k, v], [out]) = self.desc.as_fixed();
        let q = into_contiguous(handles.get_float_tensor::<Inner>(q));
        let k = into_contiguous(handles.get_float_tensor::<Inner>(k));
        let v = into_contiguous(handles.get_float_tensor::<Inner>(v));
        let (tq, d) = (out.shape[0], out.shape[1]);
        let tk = k.shape.dims[0];
        let hd4 = (d / self.n_heads / 4) as u32;
        let client = q.client.clone();
        let info = param_buffer(&q.device, [tq as u32, tk as u32, (d / 4) as u32, self.scale.to_bits(), 0], |b| client.create(b));
        let buf = client.empty(tq * d * core::mem::size_of::<f32>());
        let res = CubeTensor::new_contiguous(
            client.clone(),
            q.device.clone(),
            Shape::from(vec![tq, d]),
            buf.clone(),
            DType::F32,
        );
        client.execute(
            Box::new(SourceKernel::new(AttKernel(hd4), CubeDim::new(ATT_WG, 1, 1))),
            CubeCount::Static((tq as u32).div_ceil(ATT_WG), self.n_heads as u32, 1),
            Bindings::new().with_buffers(vec![
                q.handle.binding(),
                k.handle.binding(),
                v.handle.binding(),
                buf.binding(),
                info.binding(),
            ]),
        );
        handles.register_float_tensor::<Inner>(&out.id, res);
    }
}

/// Move a tensor of a backend known to be [`Gpu`] only at run time.
pub(crate) fn cast<const D: usize, A: burn::tensor::backend::Backend, B: burn::tensor::backend::Backend>(
    t: Tensor<A, D>,
) -> Tensor<B, D> {
    let t: Box<dyn Any> = Box::new(t);
    *t.downcast::<Tensor<B, D>>().expect("gpu_mm::cast: same backend")
}

/// [`matmul`] for a tensor whose backend is known to be [`Gpu`] only at run time.
pub(crate) fn matmul_dyn<const D: usize, B: burn::tensor::backend::Backend>(
    a: Tensor<B, D>,
    b: Tensor<B, D>,
) -> Tensor<B, D> {
    let a: Box<dyn Any> = Box::new(a);
    let b: Box<dyn Any> = Box::new(b);
    let a = *a.downcast::<Tensor<Gpu, D>>().expect("matmul_dyn: Gpu backend");
    let b = *b.downcast::<Tensor<Gpu, D>>().expect("matmul_dyn: Gpu backend");
    let r: Box<dyn Any> = Box::new(matmul(a, b));
    *r.downcast::<Tensor<B, D>>().expect("matmul_dyn: Gpu backend")
}

// ---------------------------------------------------------------------------
// Packed-F16 right-hand-side matmul (half VRAM, standard WGSL unpack2x16float)
// ---------------------------------------------------------------------------

const CFG_SMALL: Cfg = Cfg { rows: 1, vecs: 2, wg_x: 32, wg_y: 1 };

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
            let hi = if r0 + 1 < out_dim {
                half::f16::from_f32(w_row_major[(r0 + 1) * in_dim + k]).to_bits() as u32
            } else {
                0
            };
            row[p] = (lo | (hi << 16)) as i32;
        }
    });
    out
}

fn wgsl_f16(c: Cfg) -> String {
    use std::fmt::Write;
    let (rows, vecs) = (c.rows, c.vecs);
    let cols = 4 * vecs;
    let mut s = String::new();
    let _ = write!(
        s,
        "@group(0) @binding(0) var<storage, read_write> a: array<f32>;\n\
         @group(0) @binding(1) var<storage, read_write> b: array<u32>;\n\
         @group(0) @binding(2) var<storage, read_write> o: array<f32>;\n\
         // m, k, n, n_u32, 0\n\
         @group(0) @binding(3) var<storage, read_write> info: array<u32>;\n\
         @compute @workgroup_size({}, {}, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
         let m = info[0]; let k = info[1]; let n = info[2]; let n_u32 = info[3];\n\
         let j0 = gid.x * {cols}u; let i0 = gid.y * {rows}u;\n\
         if (j0 >= n || i0 >= m) {{ return; }}\n\
         let p0 = j0 / 2u;\n",
        c.wg_x, c.wg_y
    );
    for r in 0..rows {
        let _ = writeln!(s, "let r{r} = min(i0 + {r}u, m - 1u) * k;");
    }
    for p in 0..(2 * vecs) {
        let _ = writeln!(s, "let c{p} = min(p0 + {p}u, n_u32 - 1u);");
    }
    for r in 0..rows {
        for v in 0..vecs {
            let _ = writeln!(s, "var s{r}_{v} = vec4<f32>(0.0);");
        }
    }
    s.push_str("var p = 0u;\nfor (var kk = 0u; kk < k; kk = kk + 1u) {\n");
    for v in 0..vecs {
        let _ = writeln!(
            s,
            "let b{v} = vec4<f32>(unpack2x16float(b[c{} + p]), unpack2x16float(b[c{} + p]));",
            2 * v,
            2 * v + 1
        );
    }
    for r in 0..rows {
        let _ = writeln!(s, "let a{r} = a[r{r} + kk];");
        for v in 0..vecs {
            let _ = writeln!(s, "s{r}_{v} = s{r}_{v} + a{r} * b{v};");
        }
    }
    s.push_str("p = p + n_u32;\n}\n");
    for r in 0..rows {
        let _ = writeln!(s, "if (i0 + {r}u < m) {{\nlet base = (i0 + {r}u) * n + j0;");
        for v in 0..vecs {
            for e in 0..4 {
                let j = 4 * v + e;
                let _ = writeln!(s, "if (j0 + {j}u < n) {{ o[base + {j}u] = s{r}_{v}[{e}]; }}");
            }
        }
        s.push_str("}\n");
    }
    s.push_str("}\n");
    s
}

struct MmF16Kernel(Cfg);

impl KernelSource for MmF16Kernel {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(wgsl_f16(self.0))
    }

    fn id(&self) -> KernelId {
        KernelId::new::<Self>().info(self.0)
    }
}

#[derive(Debug)]
struct MmF16Op {
    desc: CustomOpIr,
    n: usize,
}

impl Operation<Rt> for MmF16Op {
    fn execute(&self, handles: &mut HandleContainer<Handle>) {
        let ([lhs, rhs], [out]) = self.desc.as_fixed();
        let lhs = into_contiguous(handles.get_float_tensor::<Inner>(lhs));
        let rhs = into_contiguous(handles.get_int_tensor::<Inner>(rhs));
        let (m, k) = (lhs.shape.dims[0], lhs.shape.dims[1]);
        let n = self.n;
        let n_u32 = rhs.shape.dims[1];
        let client = lhs.client.clone();
        let buf = client.empty(m * n * core::mem::size_of::<f32>());
        let res = CubeTensor::new_contiguous(
            client.clone(),
            lhs.device.clone(),
            Shape::from(vec![m, n]),
            buf.clone(),
            DType::F32,
        );
        if m == 0 || n == 0 || k == 0 {
            handles.register_float_tensor::<Inner>(&out.id, res);
            return;
        }
        let info = param_buffer(&lhs.device, [m as u32, k as u32, n as u32, n_u32 as u32, 0], |b| client.create(b));
        let c = if m == 1 {
            CFG_SMALL
        } else if m >= BIG_ROWS {
            CFG_BIG
        } else {
            CFG
        };
        let count = CubeCount::Static(
            (n as u32).div_ceil(4 * c.vecs * c.wg_x),
            (m as u32).div_ceil(c.rows * c.wg_y),
            1,
        );
        client.execute(
            Box::new(SourceKernel::new(MmF16Kernel(c), CubeDim::new(c.wg_x, c.wg_y, 1))),
            count,
            Bindings::new().with_buffers(vec![
                lhs.handle.binding(),
                rhs.handle.binding(),
                buf.binding(),
                info.binding(),
            ]),
        );
        handles.register_float_tensor::<Inner>(&out.id, res);
    }
}

/// `[m, k] f32 x [k, n_u32] packed-f16 -> [m, n] f32` on the GPU backend.
pub(crate) fn matmul_f16_rhs_dyn<B: burn::tensor::backend::Backend>(
    a: Tensor<B, 2>,
    b_packed: Tensor<B, 2, Int>,
    out_dim: usize,
) -> Tensor<B, 2> {
    let a: Box<dyn Any> = Box::new(a);
    let b: Box<dyn Any> = Box::new(b_packed);
    let a = *a.downcast::<Tensor<Gpu, 2>>().expect("matmul_f16_rhs_dyn: Gpu backend");
    let b = *b.downcast::<Tensor<Gpu, 2, Int>>().expect("matmul_f16_rhs_dyn: Gpu backend");
    let [m, _k] = a.dims();
    let TensorPrimitive::Float(lhs) = a.into_primitive() else {
        unreachable!("float tensor")
    };
    let rhs = b.into_primitive();
    let mut streams = OperationStreams::default();
    streams.tensor(&lhs);
    streams.tensor(&rhs);
    let out = lhs.client.tensor_uninitialized(vec![m, out_dim], DType::F32);
    let desc = CustomOpIr::new("transcribe_matmul_f16", &[lhs.into_ir(), rhs.into_ir()], &[out.to_ir_out()]);
    out.client.register(streams, OperationIr::Custom(desc.clone()), MmF16Op { desc, n: out_dim });
    let r: Box<dyn Any> = Box::new(Tensor::<Gpu, 2>::from_primitive(TensorPrimitive::Float(out)));
    *r.downcast::<Tensor<B, 2>>().expect("matmul_f16_rhs_dyn: Gpu backend")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_f16_rhs_roundtrips_even_and_odd_out_dim() {
        for (out_dim, in_dim) in [(6usize, 4usize), (5, 3)] {
            let w: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| ((i as f32) - 10.0) * 0.25)
                .collect();
            let packed = pack_f16_rhs(&w, out_dim, in_dim);
            let n_u32 = out_dim.div_ceil(2);
            assert_eq!(packed.len(), in_dim * n_u32);
            for k in 0..in_dim {
                for j in 0..out_dim {
                    let word = packed[k * n_u32 + j / 2] as u32;
                    let bits = if j % 2 == 0 { (word & 0xFFFF) as u16 } else { (word >> 16) as u16 };
                    let got = half::f16::from_bits(bits).to_f32();
                    assert_eq!(got, w[j * in_dim + k], "k={k} j={j}");
                }
                if out_dim % 2 == 1 {
                    let word = packed[k * n_u32 + n_u32 - 1] as u32;
                    assert_eq!(word >> 16, 0);
                }
            }
        }
    }

    #[test]
    fn wgsl_f16_generates_unpack2x16float() {
        for cfg in [CFG_SMALL, CFG, CFG_BIG] {
            let src = wgsl_f16(cfg);
            assert!(src.contains("unpack2x16float"));
            assert!(src.contains("array<u32>"));
        }
    }
}
