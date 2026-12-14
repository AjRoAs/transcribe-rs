//! transcribe-quantize — quantize GGUF weights (port of tools/transcribe-quantize).
//!
//! Reads a GGUF and writes it under a preset: each tensor's role (linear,
//! embedding, conv, norm...) decides its type, as in the reference tool's
//! policy, so the result loads in transcribe.cpp too. Quantization mirrors
//! ggml-quants.c (quantize_row_*_ref + make_qkx2_quants / make_qx_quants).

use std::path::PathBuf;

use clap::Parser;
use transcribe_core::gguf::{GgmlType, GgufFile, GgufWriter, MetaValue};

mod quant_enc;
use quant_enc::*;

#[derive(Parser)]
#[command(name = "transcribe-quantize", about = "Quantize a transcribe GGUF", version)]
struct Cli {
    /// Input GGUF.
    input: PathBuf,
    /// Preset: f16, q4_0, q4_1, q5_0, q5_1, q8_0, q6_k, q5_k_m, q4_k_m
    /// (q4_k and q5_k are accepted for the _m recipes).
    #[arg(short, long, default_value = "q4_k_m")]
    r#type: String,
    /// Output GGUF (default: <input>-<type>.gguf).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

// ---- policy (port of tools/transcribe-quantize/policy.cpp) ------------------

/// Tensor role; each preset maps each bucket to one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bucket {
    /// Matmul operands.
    Linear,
    /// Decoder token embedding (tied to the LM head).
    Embed,
    /// Conformer 1x1 pointwise convs stored `[1, in, out]`.
    ConvPw,
    /// Other conv kernels.
    Conv,
    /// Biases, norms, positional tables, frontend buffers.
    Norm,
}

/// Map a tensor name to its bucket. `ne0` (the first GGUF dim) tells apart
/// the two layouts of conformer pointwise weights.
fn classify_tensor(name: &str, ne0: usize) -> Bucket {
    let ends = |s: &str| name.ends_with(s);
    let has = |s: &str| name.contains(s);
    if name == "dec.embed.token.weight" || name == "dec.token_embd.weight" {
        return Bucket::Embed;
    }
    // cohere_v2 word-timestamp heads stay F32, conv kernels included.
    if name.starts_with("ts.ctc.") || name.starts_with("ts.boundary.") {
        return Bucket::Norm;
    }
    if ends(".bias")
        || has(".bn.")
        || has("conv_bn.")
        || ends(".running_mean")
        || ends(".running_var")
        || (has("norm_") && ends(".weight"))
        || ends("_norm.weight")
        || (has("_norms.") && ends(".weight"))
        || ends(".final_norm.weight")
        || ends(".embed.norm.weight")
        || ends(".q_norm.weight")
        || ends(".k_norm.weight")
        || ends(".output_norm.weight")
        || ends(".ln_post.weight")
        || ends(".ln_pre.weight")
        || ends(".norm1.weight")
        || ends(".norm2.weight")
        || ends(".norm3.weight")
        || name == "dec.norm.weight"
        || ends(".pos_bias_u")
        || ends(".pos_bias_v")
        || ends(".pos_enc")
        || matches!(
            name,
            "prj.query"
                | "prj.window_positions"
                | "enc.pos_emb.weight"
                | "dec.pos_emb.weight"
                | "frontend.mel_filterbank"
                | "frontend.window"
                | "diar.sil_emb"
                | "frontend.cmvn.shift"
                | "frontend.cmvn.scale"
                | "frontend.dft_basis"
                | "rope.freqs"
                | "head.cls.1.weight"
                | "head.pool.2.weight"
                | "head.cls.6.weight"
                | "enc.embed.weight"
                | "lang.embed.weight"
                | "enc.embedder.comp.log_k"
                | "dec.time_embed.inv_freq"
        )
        || ends(".ssm.a")
        || ends(".ssm.d")
        || ends(".ssm.conv1d.weight")
        || ends(".speech_embed.weight")
        || ends(".after_norm.weight")
        || ends(".tp_norm.weight")
    {
        return Bucket::Norm;
    }
    if (ends(".conv.pointwise1.weight") || ends(".conv.pointwise2.weight") || ends(".conv_pointwise1.weight") || ends(".conv_pointwise2.weight"))
        && has("enc.blocks.")
    {
        return if ne0 == 1 { Bucket::ConvPw } else { Bucket::Linear };
    }
    if (name.starts_with("vad.") && ends(".weight")) || (has(".conv.") && ends(".weight")) || ends(".conv_depthwise.weight") || ends(".attn.fsmn.weight") {
        return Bucket::Conv;
    }
    Bucket::Linear
}

/// One preset: the target type of each bucket.
struct Preset {
    name: &'static str,
    linear_main: GgmlType,
    /// When the row length does not divide `linear_main`'s block.
    linear_fallback: GgmlType,
    /// Attention output projections (bumped in the _M recipes).
    linear_attn_out: GgmlType,
    linear_embed: Option<GgmlType>,
    /// cohere_v2 FFN down projections.
    linear_ffn_down: Option<GgmlType>,
    /// `general.file_type` (llama.cpp's numbering).
    file_type: u32,
}

const PRESETS: &[Preset] = {
    use GgmlType as G;
    const fn uniform(name: &'static str, t: G, file_type: u32) -> Preset {
        Preset { name, linear_main: t, linear_fallback: G::F16, linear_attn_out: t, linear_embed: None, linear_ffn_down: None, file_type }
    }
    &[
        uniform("f16", G::F16, 1),
        uniform("q4_0", G::Q4_0, 2),
        uniform("q4_1", G::Q4_1, 3),
        uniform("q5_0", G::Q5_0, 8),
        uniform("q5_1", G::Q5_1, 9),
        uniform("q8_0", G::Q8_0, 7),
        // K-quants fall back to Q8_0: the fallback fires often on ASR models
        // (d_model 384, 640, 896) and F16 there would defeat the preset.
        Preset { name: "q6_k", linear_main: G::Q6K, linear_fallback: G::Q8_0, linear_attn_out: G::Q6K, linear_embed: None, linear_ffn_down: None, file_type: 18 },
        Preset { name: "q5_k_m", linear_main: G::Q5K, linear_fallback: G::Q8_0, linear_attn_out: G::Q8_0, linear_embed: Some(G::Q6K), linear_ffn_down: Some(G::Q6K), file_type: 17 },
        Preset { name: "q4_k_m", linear_main: G::Q4K, linear_fallback: G::Q8_0, linear_attn_out: G::Q8_0, linear_embed: Some(G::Q6K), linear_ffn_down: Some(G::Q5K), file_type: 15 },
    ]
};

fn find_preset(name: &str) -> Option<&'static Preset> {
    let n = name.to_lowercase();
    let n = match n.as_str() {
        "q4_k" | "q4k" => "q4_k_m",
        "q5_k" | "q5k" => "q5_k_m",
        "q6k" => "q6_k",
        other => other,
    };
    PRESETS.iter().find(|p| p.name == n)
}

fn block_size(t: GgmlType) -> usize {
    t.block_weights().unwrap_or(1)
}

/// Target type of one tensor under a preset.
fn resolve_target_type(preset: &Preset, name: &str, dims: &[usize], arch: &str) -> GgmlType {
    let ne0 = dims.first().copied().unwrap_or(1);
    // Vectors (norm scales, biases) and convolution kernels of families the
    // reference tool does not know stay F32.
    if dims.len() == 1 || name.starts_with("fe.conv.") || name.starts_with("pos_conv.") {
        return GgmlType::F32;
    }
    let fit = |mut target: GgmlType| {
        if ne0 % block_size(target) != 0 {
            target = preset.linear_fallback;
        }
        // F16 is the floor when the fallback's block does not divide either.
        if ne0 % block_size(target) != 0 {
            target = GgmlType::F16;
        }
        target
    };
    match classify_tensor(name, ne0) {
        Bucket::Norm | Bucket::Conv => GgmlType::F32,
        Bucket::ConvPw => GgmlType::F16,
        Bucket::Embed => fit(preset.linear_embed.unwrap_or(preset.linear_main)),
        Bucket::Linear => {
            let attn_out = name.ends_with("attn.linear_out.weight") || name.ends_with("attn.out.weight") || name.ends_with("attn.o.weight");
            // gigaam stage projections cancel in the residual; Q4_K leaks.
            let stage_proj =
                name.starts_with("enc.stages.") && !name.contains(".layers.") && (name.ends_with(".proj.weight") || name.ends_with(".proj_out.weight"));
            let ffn_down = arch == "cohere_v2"
                && if name.starts_with("enc.blocks.") {
                    name.ends_with(".ff1.down_proj.weight") || name.ends_with(".ff2.down_proj.weight")
                } else {
                    name.starts_with("dec.blocks.") && name.ends_with(".ffn.down_proj.weight")
                };
            let mut target = if attn_out || stage_proj { preset.linear_attn_out } else { preset.linear_main };
            if let (true, Some(t)) = (ffn_down, preset.linear_ffn_down) {
                target = t;
            }
            fit(target)
        }
    }
}


fn main() {
    let cli = Cli::parse();
    let Some(preset) = find_preset(&cli.r#type) else {
        let names: Vec<&str> = PRESETS.iter().map(|p| p.name).collect();
        eprintln!("tipo desconocido: {} (usa {})", cli.r#type, names.join("/"));
        std::process::exit(2);
    };

    let gguf = GgufFile::open(&cli.input).expect("abrir gguf");
    let arch = gguf.get_str("general.architecture").unwrap_or("").to_string();
    let out_path = cli.output.unwrap_or_else(|| {
        let mut p = cli.input.clone();
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        p.set_file_name(format!("{stem}-{}.gguf", preset.name));
        p
    });

    let mut w = GgufWriter::new();
    let mut keys: Vec<&String> = gguf.kv.keys().filter(|k| k.as_str() != "general.file_type").collect();
    keys.sort();
    for k in keys {
        w.meta(k, gguf.kv[k].clone());
    }
    w.meta("general.file_type", MetaValue::U32(preset.file_type));

    let mut counts: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for info in &gguf.tensors {
        let ttype = resolve_target_type(preset, &info.name, &info.dims, &arch);
        // Same type as the source: copy the bytes, never re-encode.
        let bytes = if ttype.id() == info.dtype.id() {
            gguf.tensor_bytes(&info.name).expect("tensor").to_vec()
        } else {
            encode(ttype, &gguf.load_f32(&info.name).expect("tensor"))
        };
        let c = counts.entry(format!("{ttype:?}")).or_default();
        c.0 += 1;
        c.1 += bytes.len();
        w.tensor(&info.name, &info.dims, ttype, bytes);
    }
    let out = w.to_bytes();
    std::fs::write(&out_path, &out).expect("escribir gguf");
    for (t, (n, bytes)) in &counts {
        eprintln!("  {t:<5} {n:>5} tensores {:>9.1} MB", *bytes as f64 / 1e6);
    }
    eprintln!("escrito {} ({:.1} MB) [{}]", out_path.display(), out.len() as f64 / 1e6, preset.name);
}

#[cfg(test)]
mod tests {
    #[test]
    fn policy_matches_the_reference_tool() {
        use GgmlType as G;
        let id = |g: G| g.id();
        let (q4, q6, q80) = (find_preset("Q4_K_M").unwrap(), find_preset("q6_k").unwrap(), find_preset("q8_0").unwrap());
        assert_eq!(find_preset("q4_k").unwrap().name, "q4_k_m");
        assert!(find_preset("q3_k").is_none());
        let t = |p: &Preset, name: &str, ne0: usize| id(resolve_target_type(p, name, &[ne0, 8], "whisper"));
        // Linears: K-quant when the row fits a 256 block, Q8_0 otherwise,
        // F16 when not even a 32 block fits.
        assert_eq!(t(q4, "enc.blocks.0.ffn.fc1.weight", 512), id(G::Q4K));
        assert_eq!(t(q4, "enc.blocks.0.ffn.fc1.weight", 384), id(G::Q8_0));
        assert_eq!(t(q4, "enc.embedder.linear.weight", 80), id(G::F16));
        // _M recipes bump attention outputs and the tied embedding.
        assert_eq!(t(q4, "dec.blocks.1.cross_attn.out.weight", 512), id(G::Q8_0));
        assert_eq!(t(q4, "dec.token_embd.weight", 512), id(G::Q6K));
        assert_eq!(t(q4, "dec.token_embd.weight", 384), id(G::Q8_0));
        assert_eq!(t(q6, "dec.blocks.1.cross_attn.out.weight", 512), id(G::Q6K));
        // Never quantized: biases, norms, positional tables, conv kernels.
        for name in ["enc.blocks.0.attn.q.bias", "enc.blocks.0.norm_attn.weight", "enc.pos_emb.weight", "dec.final_norm.weight", "enc.conv.0.weight", "frontend.mel_filterbank"] {
            assert_eq!(t(q4, name, 512), id(G::F32), "{name}");
            assert_eq!(t(q80, name, 512), id(G::F32), "{name}");
        }
        // Conformer pointwise: F16 as [1, in, out], a linear as [in, out].
        assert_eq!(t(q4, "enc.blocks.3.conv.pointwise1.weight", 1), id(G::F16));
        assert_eq!(t(q4, "enc.blocks.3.conv.pointwise1.weight", 512), id(G::Q4K));
        // cohere_v2 only: FFN down projections one step up.
        let name = "dec.blocks.0.ffn.down_proj.weight";
        assert_eq!(id(resolve_target_type(q4, name, &[512, 8], "cohere_v2")), id(G::Q5K));
        assert_eq!(id(resolve_target_type(q4, name, &[512, 8], "cohere")), id(G::Q4K));
        // wav2vec2: vectors and conv kernels stay F32, matrices quantize.
        let w = |name: &str, dims: &[usize]| id(resolve_target_type(q4, name, dims, "wav2vec2"));
        assert_eq!(w("enc.norm.weight", &[768]), id(G::F32));
        assert_eq!(w("pos_conv.weight", &[128, 48, 768]), id(G::F32));
        assert_eq!(w("fe.conv.3.weight", &[3, 512, 512]), id(G::F32));
        assert_eq!(w("enc.blocks.0.ffn.fc1.weight", &[768, 3072]), id(G::Q4K));
        assert_eq!(w("enc.blocks.0.attn.out.weight", &[768, 768]), id(G::Q8_0));
        // gigaam stage projections take the attention-output bump.
        assert_eq!(t(q4, "enc.stages.1.proj_out.weight", 512), id(G::Q8_0));
        assert_eq!(t(q4, "enc.stages.1.layers.0.proj.weight", 512), id(G::Q4K));
    }

    use super::*;

    fn make_gguf_single_tensor(name: &str, dims: &[usize], dtype: GgmlType, raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        out.extend_from_slice(&0u64.to_le_bytes()); // n_kv
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&dtype.id().to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(raw);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out
    }

    fn roundtrip_check(label: &str, dtype: GgmlType, bytes: &[u8], orig: &[f32], max_rmse: f32) {
        let gguf_bytes = make_gguf_single_tensor("w", &[orig.len()], dtype, bytes);
        let tmp = std::env::temp_dir().join(format!("transcribe_quant_test_{label}.gguf"));
        std::fs::write(&tmp, &gguf_bytes).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let dec = gf.load_f32("w").unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(dec.len(), orig.len(), "{label}: len mismatch");
        let mse: f32 = orig
            .iter()
            .zip(dec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / orig.len() as f32;
        let rmse = mse.sqrt();
        assert!(rmse < max_rmse, "{label}: rmse {rmse} >= {max_rmse}");
    }

    #[test]
    fn quantize_dequantize_all_types_roundtrip() {
        let x: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.17).sin() * 1.5) + ((i as f32 * 0.03).cos() * 0.5))
            .collect();
        roundtrip_check("q4_0", GgmlType::Q4_0, &quantize_q4_0(&x), &x, 0.25);
        roundtrip_check("q4_1", GgmlType::Q4_1, &quantize_q4_1(&x), &x, 0.20);
        roundtrip_check("q5_0", GgmlType::Q5_0, &quantize_q5_0(&x), &x, 0.12);
        roundtrip_check("q5_1", GgmlType::Q5_1, &quantize_q5_1(&x), &x, 0.10);
        roundtrip_check("q8_0", GgmlType::Q8_0, &quantize_q8_0(&x), &x, 0.02);
        roundtrip_check("q4_k", GgmlType::Q4K, &quantize_q4_k(&x), &x, 0.20);
        roundtrip_check("q5_k", GgmlType::Q5K, &quantize_q5_k(&x), &x, 0.12);
        roundtrip_check("q6_k", GgmlType::Q6K, &quantize_q6_k(&x), &x, 0.06);
    }
}

