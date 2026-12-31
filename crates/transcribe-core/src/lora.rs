//! LoRA adapters: read (GGUF, PEFT safetensors), write (GGUF), build from a
//! weight delta, and merge into a model at load time.
//!
//! An adapter holds, per base tensor, `A: [rank, in]` and `B: [out, rank]`;
//! the tensor becomes `W + strength * (alpha / rank) * B A`, where `W` is read
//! as `[out, in]` with `out` the tensor's last GGUF dimension (the slowest
//! varying one) and `in` the product of the others. That is the layout
//! linear weights have in these GGUFs and what llama.cpp adapters use:
//! `<tensor>.lora_a` with GGUF dims `[in, rank]`, `<tensor>.lora_b` with
//! `[rank, out]`, `general.type = "adapter"`, `adapter.type = "lora"`,
//! `adapter.lora.alpha`.

use std::collections::BTreeMap;
use std::path::Path;

use rayon::prelude::*;

use crate::gguf::{GgmlType, GgufError, GgufFile, GgufWriter, MetaValue};

/// The low-rank update of one tensor.
#[derive(Debug, Clone)]
pub struct LoraPair {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    /// `[rank, in_dim]`, row-major.
    pub a: Vec<f32>,
    /// `[out_dim, rank]`, row-major.
    pub b: Vec<f32>,
    pub alpha: f32,
}

impl LoraPair {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// `scale * B A` as `[out_dim, in_dim]`.
    pub fn delta(&self, strength: f32) -> Vec<f32> {
        let (r, n) = (self.rank, self.in_dim);
        let s = self.scale() * strength;
        let mut out = vec![0.0f32; self.out_dim * n];
        out.par_chunks_mut(n).zip(self.b.par_chunks(r)).for_each(|(row, b)| {
            for (k, &bk) in b.iter().enumerate() {
                let c = bk * s;
                if c != 0.0 {
                    for (o, &a) in row.iter_mut().zip(&self.a[k * n..(k + 1) * n]) {
                        *o += c * a;
                    }
                }
            }
        });
        out
    }

    /// Best rank-`rank` approximation of `delta: [out_dim, in_dim]`
    /// (randomized SVD with two power iterations), with `alpha = rank` so
    /// the pair applies at scale 1. Also returns the fraction of
    /// `|delta|_F^2` the pair reproduces.
    pub fn from_delta(delta: &[f32], out_dim: usize, in_dim: usize, rank: usize) -> (LoraPair, f64) {
        assert_eq!(delta.len(), out_dim * in_dim);
        let rank = rank.min(out_dim).min(in_dim).max(1);
        let l = (rank + 8).min(out_dim).min(in_dim);
        let total: f64 = delta.par_iter().map(|&v| v as f64 * v as f64).sum();
        // y = delta * z  ([out, l]) and z = delta^T * y ([in, l]), column-major
        // in `l` (one Vec per column keeps the Gram-Schmidt simple).
        let mul = |cols: &[Vec<f64>]| -> Vec<Vec<f64>> {
            cols.iter()
                .map(|c| (0..out_dim).into_par_iter().map(|o| delta[o * in_dim..(o + 1) * in_dim].iter().zip(c).map(|(&d, &x)| d as f64 * x).sum()).collect())
                .collect()
        };
        let mul_t = |cols: &[Vec<f64>]| -> Vec<Vec<f64>> {
            cols.par_iter()
                .map(|c| {
                    let mut z = vec![0.0f64; in_dim];
                    for (o, &y) in c.iter().enumerate() {
                        if y != 0.0 {
                            for (zi, &d) in z.iter_mut().zip(&delta[o * in_dim..(o + 1) * in_dim]) {
                                *zi += d as f64 * y;
                            }
                        }
                    }
                    z
                })
                .collect()
        };
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut uniform = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 + 1.0) / (1u64 << 53) as f64
        };
        let omega: Vec<Vec<f64>> = (0..l)
            .map(|_| (0..in_dim).map(|_| (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()).collect())
            .collect();
        let mut q = mul(&omega);
        orthonormalize(&mut q);
        for _ in 0..2 {
            let mut z = mul_t(&q);
            orthonormalize(&mut z);
            q = mul(&z);
            orthonormalize(&mut q);
        }
        // bm = Q^T delta: [l, in]; its Gram matrix gives the singular pairs.
        let bm = mul_t(&q);
        let mut g = vec![0.0f64; l * l];
        for i in 0..l {
            for j in i..l {
                let v: f64 = bm[i].iter().zip(&bm[j]).map(|(x, y)| x * y).sum();
                g[i * l + j] = v;
                g[j * l + i] = v;
            }
        }
        let (eig, vecs) = jacobi_eigen(&mut g, l);
        let mut order: Vec<usize> = (0..l).collect();
        order.sort_by(|&x, &y| eig[y].total_cmp(&eig[x]));
        let mut a = vec![0.0f32; rank * in_dim];
        let mut b = vec![0.0f32; out_dim * rank];
        let mut kept = 0.0f64;
        for (k, &e) in order.iter().take(rank).enumerate() {
            let lambda = eig[e].max(0.0);
            kept += lambda;
            let sigma = lambda.sqrt();
            if sigma <= 0.0 {
                continue;
            }
            // Left vector Q u, right row u^T bm = sigma v^T; split sqrt(sigma)
            // to each side so both factors have comparable magnitude.
            let root = sigma.sqrt();
            for (j, (qj, bj)) in q.iter().zip(&bm).enumerate() {
                let u = vecs[j * l + e];
                for o in 0..out_dim {
                    b[o * rank + k] += (qj[o] * u * root) as f32;
                }
                for (dst, &x) in a[k * in_dim..(k + 1) * in_dim].iter_mut().zip(bj) {
                    *dst += (x * u / root) as f32;
                }
            }
        }
        let pair = LoraPair { rank, in_dim, out_dim, a, b, alpha: rank as f32 };
        (pair, if total > 0.0 { (kept / total).min(1.0) } else { 1.0 })
    }
}

/// Modified Gram-Schmidt, twice (columns that vanish are left at zero).
fn orthonormalize(cols: &mut [Vec<f64>]) {
    for _ in 0..2 {
        for i in 0..cols.len() {
            let (done, rest) = cols.split_at_mut(i);
            let c = &mut rest[0];
            for d in done.iter() {
                let dot: f64 = d.iter().zip(c.iter()).map(|(x, y)| x * y).sum();
                c.iter_mut().zip(d).for_each(|(x, y)| *x -= dot * y);
            }
            let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-300 {
                c.iter_mut().for_each(|x| *x /= norm);
            } else {
                c.iter_mut().for_each(|x| *x = 0.0);
            }
        }
    }
}

/// Eigen-decomposition of a symmetric `n x n` matrix (cyclic Jacobi).
/// Returns the eigenvalues and the eigenvectors as columns of a row-major
/// `n x n` matrix.
fn jacobi_eigen(m: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).map(|(i, j)| m[i * n + j] * m[i * n + j]).sum();
        let diag: f64 = (0..n).map(|i| m[i * n + i] * m[i * n + i]).sum();
        if off <= 1e-24 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * akp - s * akq;
                    m[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * apk - s * aqk;
                    m[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| m[i * n + i]).collect(), v)
}

/// A set of low-rank updates keyed by base tensor name.
#[derive(Debug, Clone, Default)]
pub struct LoraAdapter {
    pub pairs: BTreeMap<String, LoraPair>,
    /// `general.architecture` of the model the adapter was made for, if known.
    pub base_arch: Option<String>,
    pub name: Option<String>,
}

/// What [`GgufFile::apply_lora`] did.
#[derive(Debug, Clone, Default)]
pub struct LoraReport {
    pub applied: usize,
    /// Adapter tensors with no base tensor of that name.
    pub missing: Vec<String>,
}

/// Rewrites a PEFT module path into a GGUF tensor name.
pub type NameRule = (fancy_regex::Regex, String);

/// Built-in PEFT -> GGUF name rules for an architecture (applied in order,
/// to the module path with `base_model.model.` stripped; the result gets
/// `.weight` appended). Empty when there is no table for it: pass rules.
pub fn peft_name_rules(arch: &str) -> Vec<NameRule> {
    let table: &[(&str, &str)] = match arch {
        // transformers' WhisperForConditionalGeneration.
        "whisper" => &[
            (r"^(?:model\.)?encoder\.layers\.(\d+)\.self_attn\.(q|k|v|out)_proj$", "enc.blocks.$1.attn.$2"),
            (r"^(?:model\.)?encoder\.layers\.(\d+)\.(fc1|fc2)$", "enc.blocks.$1.ffn.$2"),
            (r"^(?:model\.)?decoder\.layers\.(\d+)\.self_attn\.(q|k|v|out)_proj$", "dec.blocks.$1.self_attn.$2"),
            (r"^(?:model\.)?decoder\.layers\.(\d+)\.encoder_attn\.(q|k|v|out)_proj$", "dec.blocks.$1.cross_attn.$2"),
            (r"^(?:model\.)?decoder\.layers\.(\d+)\.(fc1|fc2)$", "dec.blocks.$1.ffn.$2"),
        ],
        // Under `thinker.` (qwen-asr), or as transformers names it (`language_model`).
        "qwen3_asr" => &[
            (r"^(?:thinker\.)?model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.(q|k|v|o)_proj$", "dec.blocks.$1.attn.$2"),
            (r"^(?:thinker\.)?model\.(?:language_model\.)?layers\.(\d+)\.mlp\.(gate|up|down)_proj$", "dec.blocks.$1.ffn.$2"),
            (r"^(?:thinker\.)?audio_tower\.layers\.(\d+)\.self_attn\.(q|k|v|out)_proj$", "enc.blocks.$1.attn.$2"),
            (r"^(?:thinker\.)?audio_tower\.layers\.(\d+)\.(fc1|fc2)$", "enc.blocks.$1.ffn.$2"),
            (r"^(?:thinker\.)?audio_tower\.(conv_out|proj1|proj2)$", "enc.$1"),
            (r"^model\.multi_modal_projector\.linear_(1|2)$", "enc.proj$1"),
        ],
        _ => &[],
    };
    table.iter().map(|(p, r)| (fancy_regex::Regex::new(p).expect("built-in rule"), r.to_string())).collect()
}

fn other(msg: String) -> GgufError {
    GgufError::Other(msg)
}

impl LoraAdapter {
    /// Load a GGUF adapter, or a PEFT `adapter_model.safetensors` (with its
    /// `adapter_config.json` next to it) using the built-in name rules of
    /// `arch`.
    pub fn load(path: &Path, arch: Option<&str>) -> Result<Self, GgufError> {
        let mut magic = [0u8; 4];
        {
            use std::io::Read;
            std::fs::File::open(path)?.read_exact(&mut magic)?;
        }
        if &magic == b"GGUF" {
            Self::from_gguf(&GgufFile::open(path)?)
        } else {
            let rules = peft_name_rules(arch.unwrap_or(""));
            if rules.is_empty() {
                return Err(other(format!(
                    "{}: PEFT adapters need name rules and there is no built-in table for architecture {:?}; convert it with `transcribe-lora convert --map`",
                    path.display(),
                    arch.unwrap_or("?")
                )));
            }
            Self::from_safetensors(path, &rules)
        }
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self, GgufError> {
        if g.get_str("general.type") != Some("adapter") || g.get_str("adapter.type").is_some_and(|t| t != "lora") {
            return Err(other("not a LoRA adapter GGUF (general.type != adapter)".into()));
        }
        let alpha = g.get_f32("adapter.lora.alpha");
        let mut pairs = BTreeMap::new();
        for t in &g.tensors {
            let Some(base) = t.name.strip_suffix(".lora_a") else { continue };
            let b_name = format!("{base}.lora_b");
            let tb = g.tensor(&b_name).ok_or_else(|| other(format!("{}: missing {b_name}", t.name)))?;
            let (&[in_dim, rank], &[rank_b, out_dim]) = (t.dims.as_slice(), tb.dims.as_slice()) else {
                return Err(other(format!("{base}: lora_a {:?} / lora_b {:?} are not 2-D", t.dims, tb.dims)));
            };
            if rank != rank_b || rank == 0 {
                return Err(other(format!("{base}: rank mismatch (lora_a {:?}, lora_b {:?})", t.dims, tb.dims)));
            }
            let pair = LoraPair {
                rank,
                in_dim,
                out_dim,
                a: g.load_f32(&t.name)?,
                b: g.load_f32(&b_name)?,
                alpha: alpha.unwrap_or(rank as f32),
            };
            pairs.insert(base.to_string(), pair);
        }
        if pairs.is_empty() {
            return Err(other("adapter has no .lora_a/.lora_b tensors".into()));
        }
        Ok(LoraAdapter {
            pairs,
            base_arch: g.get_str("general.architecture").map(str::to_string),
            name: g.get_str("general.name").map(str::to_string),
        })
    }

    /// Read a PEFT adapter (`*.lora_A.weight` / `*.lora_B.weight`, F32/F16/BF16
    /// /F64). `lora_alpha`, `r` and `use_rslora` come from
    /// `adapter_config.json` in the same directory (alpha = rank without it).
    pub fn from_safetensors(path: &Path, rules: &[NameRule]) -> Result<Self, GgufError> {
        let bytes = std::fs::read(path)?;
        let bad = || other(format!("{}: not a safetensors file", path.display()));
        let n = u64::from_le_bytes(bytes.get(..8).ok_or_else(bad)?.try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(bytes.get(8..n.saturating_add(8)).ok_or_else(bad)?).map_err(|_| bad())?;
        let data = &bytes[8 + n..];
        let cfg: Option<serde_json::Value> = std::fs::read(path.with_file_name("adapter_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
        let cfg_f = |k: &str| cfg.as_ref().and_then(|c| c.get(k)).and_then(|v| v.as_f64());
        let rslora = cfg.as_ref().and_then(|c| c.get("use_rslora")).and_then(|v| v.as_bool()).unwrap_or(false);

        let read = |key: &str| -> Result<(Vec<f32>, Vec<usize>), GgufError> {
            let e = &header[key];
            let shape: Vec<usize> = e["shape"].as_array().ok_or_else(bad)?.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect();
            let (s, t) = (e["data_offsets"][0].as_u64().ok_or_else(bad)? as usize, e["data_offsets"][1].as_u64().ok_or_else(bad)? as usize);
            let raw = data.get(s..t).ok_or_else(bad)?;
            let v: Vec<f32> = match e["dtype"].as_str() {
                Some("F32") => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                Some("F16") => raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
                Some("BF16") => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
                Some("F64") => raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
                t => return Err(other(format!("{key}: unsupported dtype {t:?}"))),
            };
            Ok((v, shape))
        };

        if cfg.as_ref().and_then(|c| c["use_dora"].as_bool()).unwrap_or(false) {
            return Err(other(format!("{}: DoRA adapters are not supported", path.display())));
        }
        let mut pairs = BTreeMap::new();
        let mut unmapped = Vec::new();
        for key in header.as_object().ok_or_else(bad)?.keys() {
            let Some(module) = key.strip_suffix(".lora_A.weight").or_else(|| key.strip_suffix(".lora_A.default.weight")) else { continue };
            let b_key = key.replace(".lora_A.", ".lora_B.");
            if header.get(&b_key).is_none() {
                return Err(other(format!("{key}: missing {b_key}")));
            }
            let module = module.strip_prefix("base_model.model.").unwrap_or(module);
            let mapped = rules.iter().find_map(|(re, to)| match re.is_match(module) {
                Ok(true) => Some(re.replace(module, to.as_str()).into_owned()),
                _ => None,
            });
            let Some(mapped) = mapped else {
                unmapped.push(module.to_string());
                continue;
            };
            let ((a, sa), (b, sb)) = (read(key)?, read(&b_key)?);
            // Conv adapters carry kernel dims: A [r, in, k..], B [out, r, 1..].
            let (Some(&rank @ 1..), Some(&out_dim)) = (sa.first(), sb.first()) else {
                return Err(other(format!("{key}: unexpected shapes {sa:?} / {sb:?}")));
            };
            let in_dim = a.len() / rank;
            if b.len() != out_dim * rank {
                return Err(other(format!("{key}: unexpected shapes {sa:?} / {sb:?}")));
            }
            let alpha = cfg_f("lora_alpha").unwrap_or(rank as f64) as f32;
            // rsLoRA scales by alpha / sqrt(r): fold that into alpha.
            let alpha = if rslora { alpha * (rank as f32).sqrt() } else { alpha };
            pairs.insert(format!("{mapped}.weight"), LoraPair { rank, in_dim, out_dim, a, b, alpha });
        }
        if !unmapped.is_empty() {
            return Err(other(format!(
                "{} adapter module(s) match no name rule, e.g. {:?}",
                unmapped.len(),
                &unmapped[..unmapped.len().min(3)]
            )));
        }
        if pairs.is_empty() {
            return Err(other(format!("{}: no lora_A/lora_B tensors", path.display())));
        }
        Ok(LoraAdapter { pairs, base_arch: None, name: None })
    }

    /// Write as a GGUF adapter. The format has one alpha for the file: pairs
    /// whose `alpha / rank` differs from it get the ratio folded into `B`.
    pub fn save(&self, path: &Path) -> Result<(), GgufError> {
        let alpha = self.pairs.values().next().map_or(1.0, |p| p.alpha);
        let mut w = GgufWriter::new();
        w.meta("general.type", MetaValue::String("adapter".into()));
        w.meta("adapter.type", MetaValue::String("lora".into()));
        if let Some(a) = &self.base_arch {
            w.meta("general.architecture", MetaValue::String(a.clone()));
        }
        if let Some(n) = &self.name {
            w.meta("general.name", MetaValue::String(n.clone()));
        }
        w.meta("adapter.lora.alpha", MetaValue::F32(alpha));
        for (name, p) in &self.pairs {
            w.tensor_f32(&format!("{name}.lora_a"), &[p.in_dim, p.rank], &p.a);
            if p.alpha == alpha {
                w.tensor_f32(&format!("{name}.lora_b"), &[p.rank, p.out_dim], &p.b);
            } else {
                let b: Vec<f32> = p.b.iter().map(|v| v * (p.alpha / alpha)).collect();
                w.tensor_f32(&format!("{name}.lora_b"), &[p.rank, p.out_dim], &b);
            }
        }
        w.write(path)
    }

    pub fn n_params(&self) -> usize {
        self.pairs.values().map(|p| p.a.len() + p.b.len()).sum()
    }
}

impl GgufFile {
    /// Merge `adapter` into this model in memory: every targeted tensor is
    /// replaced by `W + strength * scale * B A` (as f32, so quantized targets
    /// are widened). Fails on a shape mismatch; adapter tensors without a base
    /// tensor are reported, not applied.
    pub fn apply_lora(&mut self, adapter: &LoraAdapter, strength: f32) -> Result<LoraReport, GgufError> {
        let mut report = LoraReport::default();
        for (name, pair) in &adapter.pairs {
            let Some(t) = self.tensor(name) else {
                report.missing.push(name.clone());
                continue;
            };
            let out_dim = *t.dims.last().unwrap_or(&1);
            let in_dim = t.n_elements() / out_dim.max(1);
            let mut w = self.load_f32(name)?;
            if (pair.out_dim, pair.in_dim) == (out_dim, in_dim) {
                let d = pair.delta(strength);
                w.par_iter_mut().zip(&d).for_each(|(w, d)| *w += d);
            } else if t.dims.len() == 2 && (pair.out_dim, pair.in_dim) == (in_dim, out_dim) {
                // The model stores this weight transposed.
                let d = pair.delta(strength);
                w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                    for (i, w) in row.iter_mut().enumerate() {
                        *w += d[i * out_dim + o];
                    }
                });
            } else {
                return Err(other(format!(
                    "{name}: adapter is [{} x {}], the tensor is [{out_dim} x {in_dim}] (dims {:?})",
                    pair.out_dim, pair.in_dim, t.dims
                )));
            }
            self.override_tensor_f32(name, &w)?;
            // `load_f32` above already added any pairs waiting on it.
            self.lora_pending_clear(name);
            report.applied += 1;
        }
        Ok(report)
    }

    /// As [`Self::apply_lora`], but targets stored quantized or in half
    /// precision keep their storage: the pairs wait on the tensor. Loaders
    /// that keep the native storage (the integer kernels) run them as a
    /// low-rank side branch; every other read (`load_f32`) merges them, so
    /// the result is the same model either way. F32 targets and weights
    /// stored transposed merge right away.
    pub fn apply_lora_unmerged(&mut self, adapter: &LoraAdapter, strength: f32) -> Result<LoraReport, GgufError> {
        let mut eager = LoraAdapter { base_arch: adapter.base_arch.clone(), name: adapter.name.clone(), ..Default::default() };
        let mut report = LoraReport::default();
        for (name, pair) in &adapter.pairs {
            let Some(t) = self.tensor(name) else {
                report.missing.push(name.clone());
                continue;
            };
            let out_dim = *t.dims.last().unwrap_or(&1);
            let in_dim = t.n_elements() / out_dim.max(1);
            if t.dtype != GgmlType::F32 && t.dims.len() == 2 && (pair.out_dim, pair.in_dim) == (out_dim, in_dim) {
                self.lora_pending_push(name, pair.clone(), strength);
                report.applied += 1;
            } else {
                eager.pairs.insert(name.clone(), pair.clone());
            }
        }
        let r = self.apply_lora(&eager, strength)?;
        report.applied += r.applied;
        report.missing.extend(r.missing);
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(out_dim: usize, in_dim: usize, rank: usize) -> LoraPair {
        LoraPair {
            rank,
            in_dim,
            out_dim,
            a: (0..rank * in_dim).map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.03).collect(),
            b: (0..out_dim * rank).map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.05).collect(),
            alpha: 2.0 * rank as f32,
        }
    }

    #[test]
    fn delta_is_scaled_b_times_a() {
        let p = pair(5, 7, 3);
        let d = p.delta(0.5);
        for o in 0..5 {
            for i in 0..7 {
                let want: f32 = (0..3).map(|k| p.b[o * 3 + k] * p.a[k * 7 + i]).sum::<f32>() * 2.0 * 0.5;
                assert!((d[o * 7 + i] - want).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn from_delta_recovers_a_low_rank_matrix() {
        let p = pair(40, 64, 4);
        let d = p.delta(1.0);
        let (q, kept) = LoraPair::from_delta(&d, 40, 64, 4);
        assert!(kept > 0.9999, "kept {kept}");
        let err = q.delta(1.0).iter().zip(&d).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        assert!(err < 1e-3, "max err {err}");
        // A rank-2 fit of a rank-4 matrix keeps less, and says so.
        let (_, kept2) = LoraPair::from_delta(&d, 40, 64, 2);
        assert!(kept2 < kept && kept2 > 0.3, "kept2 {kept2}");
    }

    #[test]
    fn a_malformed_peft_file_is_an_error() {
        let dir = std::env::temp_dir().join(format!("lora-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("adapter_model.safetensors");
        let load = |len: u64, header: &str| {
            std::fs::write(&path, [&len.to_le_bytes()[..], header.as_bytes()].concat()).unwrap();
            LoraAdapter::load(&path, Some("whisper"))
        };
        assert!(load(u64::MAX, "{}").is_err());
        let tensor = |ab: &str| format!(r#""model.encoder.layers.0.fc1.lora_{ab}.weight":{{"dtype":"F32","shape":[],"data_offsets":[0,0]}}"#);
        let header = format!("{{{},{}}}", tensor("A"), tensor("B"));
        assert!(load(header.len() as u64, &header).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gguf_round_trip_and_merge() {
        let dir = std::env::temp_dir().join(format!("lora-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Base model: W [out=5, in=7] and a transposed copy.
        let w: Vec<f32> = (0..35).map(|i| i as f32 * 0.1).collect();
        let wt: Vec<f32> = (0..35).map(|i| w[(i % 5) * 7 + i / 5]).collect();
        let mut g = GgufWriter::new();
        g.meta("general.architecture", MetaValue::String("test".into()));
        g.tensor_f32("lin.weight", &[7, 5], &w);
        g.tensor_f32("lin_t.weight", &[5, 7], &wt);
        g.write(&dir.join("base.gguf")).unwrap();

        let mut ad = LoraAdapter { base_arch: Some("test".into()), ..Default::default() };
        ad.pairs.insert("lin.weight".into(), pair(5, 7, 3));
        ad.pairs.insert("lin_t.weight".into(), pair(5, 7, 3));
        let mut odd = pair(5, 7, 3);
        odd.alpha = 1.5;
        ad.pairs.insert("nowhere.weight".into(), odd.clone());
        ad.save(&dir.join("ad.gguf")).unwrap();
        let back = LoraAdapter::load(&dir.join("ad.gguf"), None).unwrap();
        assert_eq!(back.pairs.len(), 3);
        assert_eq!(back.base_arch.as_deref(), Some("test"));
        // The odd alpha was folded into B: same delta.
        let (d0, d1) = (odd.delta(1.0), back.pairs["nowhere.weight"].delta(1.0));
        assert!(d0.iter().zip(&d1).all(|(x, y)| (x - y).abs() < 1e-5));

        let mut base = GgufFile::open(&dir.join("base.gguf")).unwrap();
        let rep = base.apply_lora(&back, 1.0).unwrap();
        assert_eq!((rep.applied, rep.missing), (2, vec!["nowhere.weight".to_string()]));
        let d = pair(5, 7, 3).delta(1.0);
        let got = base.load_f32("lin.weight").unwrap();
        assert!(got.iter().zip(w.iter().zip(&d)).all(|(g, (w, d))| (g - (w + d)).abs() < 1e-5));
        let got_t = base.load_f32("lin_t.weight").unwrap();
        for o in 0..5 {
            for i in 0..7 {
                assert!((got_t[i * 5 + o] - (w[o * 7 + i] + d[o * 7 + i])).abs() < 1e-5);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn peft_safetensors_with_whisper_names() {
        let dir = std::env::temp_dir().join(format!("lora-peft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = pair(4, 6, 2);
        let (ka, kb) = (
            "base_model.model.model.encoder.layers.3.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.encoder.layers.3.self_attn.q_proj.lora_B.weight",
        );
        let header = format!(
            r#"{{"__metadata__":{{"format":"pt"}},"{ka}":{{"dtype":"F32","shape":[2,6],"data_offsets":[0,48]}},"{kb}":{{"dtype":"F32","shape":[4,2],"data_offsets":[48,80]}}}}"#
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        for v in p.a.iter().chain(&p.b) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dir.join("adapter_model.safetensors"), bytes).unwrap();
        std::fs::write(dir.join("adapter_config.json"), r#"{"r": 2, "lora_alpha": 8, "use_rslora": false}"#).unwrap();
        let ad = LoraAdapter::load(&dir.join("adapter_model.safetensors"), Some("whisper")).unwrap();
        let got = &ad.pairs["enc.blocks.3.attn.q.weight"];
        assert_eq!((got.rank, got.in_dim, got.out_dim, got.alpha), (2, 6, 4, 8.0));
        assert_eq!(got.a, p.a);
        assert!(LoraAdapter::load(&dir.join("adapter_model.safetensors"), Some("parakeet")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn qwen3_asr_module_names() {
        let rules = peft_name_rules("qwen3_asr");
        for (module, tensor) in [
            ("thinker.model.layers.7.self_attn.o_proj", "dec.blocks.7.attn.o"),
            ("model.layers.7.mlp.gate_proj", "dec.blocks.7.ffn.gate"),
            ("model.language_model.layers.27.mlp.down_proj", "dec.blocks.27.ffn.down"),
            ("audio_tower.layers.3.self_attn.out_proj", "enc.blocks.3.attn.out"),
            ("audio_tower.layers.3.fc2", "enc.blocks.3.ffn.fc2"),
            ("audio_tower.conv_out", "enc.conv_out"),
            ("model.multi_modal_projector.linear_2", "enc.proj2"),
        ] {
            let (re, to) = rules.iter().find(|(re, _)| re.is_match(module).unwrap()).expect(module);
            assert_eq!(re.replace(module, to.as_str()), tensor);
        }
    }
}
