//! transcribe-lora: create, inspect, convert, merge and train LoRA adapters.
//!
//!   transcribe-lora info ADAPTER
//!   transcribe-lora train   -m MODEL.gguf --data train.tsv -o adapter.gguf
//!   transcribe-lora extract --base BASE.gguf --tuned TUNED.gguf --rank 16 -o adapter.gguf
//!   transcribe-lora convert adapter_model.safetensors --arch whisper -o adapter.gguf
//!   transcribe-lora merge   -m MODEL.gguf --lora adapter.gguf -o merged.gguf
//!   transcribe-lora new     -m MODEL.gguf --rank 8 -o adapter.gguf
//!
//! Adapters are GGUF files in the llama.cpp layout (`<tensor>.lora_a`,
//! `<tensor>.lora_b`, `adapter.lora.alpha`); `transcribe --lora` loads them.

mod quant_enc;

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use transcribe_core::audio::Audio;
use transcribe_core::gguf::{GgmlType, GgufFile, GgufWriter};
use transcribe_core::lora::{peft_name_rules, LoraAdapter, LoraPair, NameRule};
use transcribe_models::lora_train::{train_lora, TrainConfig, TrainSample};

#[derive(Parser)]
#[command(name = "transcribe-lora", about = "LoRA adapters for transcribe GGUF models", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show what an adapter (GGUF or PEFT safetensors) contains.
    Info {
        adapter: PathBuf,
        /// Architecture, to map PEFT names (whisper).
        #[arg(long)]
        arch: Option<String>,
    },
    /// Fine-tune a model on (audio, transcript) pairs and write the adapter.
    Train {
        #[arg(short, long)]
        model: PathBuf,
        /// TSV (`audio<TAB>text[<TAB>language]`) or JSONL
        /// (`{"audio": "...", "text": "...", "language": "..."}`); audio
        /// paths are relative to the manifest.
        #[arg(long)]
        data: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 8)]
        rank: usize,
        /// Branch scale is alpha / rank (default: 2 * rank).
        #[arg(long)]
        alpha: Option<f32>,
        #[arg(long, default_value_t = 1e-3)]
        lr: f32,
        #[arg(long, default_value_t = 3)]
        epochs: usize,
        /// Samples per optimizer step.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Regex over tensor names choosing the layers to adapt.
        #[arg(long, default_value = r"attn[._](linear_)?(q|v|qkv|kv|qk_in|vg_in)\.weight$")]
        targets: String,
        #[arg(long, default_value_t = 0.0)]
        weight_decay: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Language of the samples that do not name one.
        #[arg(short, long)]
        language: Option<String>,
        /// Continue training this adapter.
        #[arg(long)]
        resume: Option<PathBuf>,
    },
    /// Low-rank adapter from the difference between two models (a base and
    /// a fully fine-tuned copy with the same tensors).
    Extract {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        tuned: PathBuf,
        #[arg(long, default_value_t = 16)]
        rank: usize,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Convert a PEFT `adapter_model.safetensors` to a GGUF adapter.
    Convert {
        adapter: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Use the built-in name rules of this architecture (whisper).
        #[arg(long)]
        arch: Option<String>,
        /// Extra rule `REGEX=>REPLACEMENT` from PEFT module path to GGUF
        /// tensor name without `.weight` (repeatable, tried first).
        #[arg(long)]
        map: Vec<String>,
    },
    /// Write a model with adapters merged into its weights.
    Merge {
        #[arg(short, long)]
        model: PathBuf,
        /// PATH or PATH:STRENGTH (repeatable).
        #[arg(long, required = true)]
        lora: Vec<String>,
        #[arg(short, long)]
        output: PathBuf,
        /// Type of the merged tensors: `keep` (each tensor's original type,
        /// re-quantized), `f32`, `f16`, or a block type (q8_0, q6_k, q5_k,
        /// q4_k, q5_0, q5_1, q4_0, q4_1) for every merged tensor whose rows fit it.
        #[arg(long, default_value = "keep")]
        quantize: String,
    },
    /// A fresh adapter (random A, zero B: a no-op until trained).
    New {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long, default_value_t = 8)]
        rank: usize,
        #[arg(long)]
        alpha: Option<f32>,
        #[arg(long, default_value = r"attn[._](linear_)?(q|v|qkv|kv|qk_in|vg_in)\.weight$")]
        targets: String,
        #[arg(short, long)]
        output: PathBuf,
    },
}

type Res<T> = Result<T, String>;

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn lora_spec(spec: &str) -> (PathBuf, f32) {
    match spec.rsplit_once(':').and_then(|(p, s)| s.parse::<f32>().ok().map(|s| (p, s))) {
        Some((p, s)) => (PathBuf::from(p), s),
        None => (PathBuf::from(spec), 1.0),
    }
}

fn info(path: &Path, arch: Option<&str>) -> Res<()> {
    let ad = LoraAdapter::load(path, arch).map_err(err)?;
    println!("adapter: {}", path.display());
    println!("  base architecture: {}", ad.base_arch.as_deref().unwrap_or("?"));
    if let Some(n) = &ad.name {
        println!("  name: {n}");
    }
    println!("  tensors: {}  parameters: {}", ad.pairs.len(), ad.n_params());
    for (name, p) in &ad.pairs {
        let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        println!(
            "  {name}: rank {} [{} x {}] alpha {} (scale {:.3})  |A| {:.3} |B| {:.3}",
            p.rank,
            p.out_dim,
            p.in_dim,
            p.alpha,
            p.scale(),
            norm(&p.a),
            norm(&p.b)
        );
    }
    Ok(())
}

fn read_manifest(path: &Path, default_lang: Option<&str>) -> Res<Vec<TrainSample>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (audio, text, lang) = if line.trim_start().starts_with('{') {
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
            let get = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
            (
                get("audio").or_else(|| get("audio_filepath")).ok_or_else(|| format!("{}:{}: no \"audio\"", path.display(), n + 1))?,
                get("text").ok_or_else(|| format!("{}:{}: no \"text\"", path.display(), n + 1))?,
                get("language"),
            )
        } else {
            let mut cols = line.split('\t');
            let audio = cols.next().unwrap_or("").to_string();
            let text = cols.next().ok_or_else(|| format!("{}:{}: expected audio<TAB>text", path.display(), n + 1))?.to_string();
            (audio, text, cols.next().map(str::to_string))
        };
        let p = if Path::new(&audio).is_absolute() { PathBuf::from(&audio) } else { dir.join(&audio) };
        let samples = Audio::load_16k_mono(&p).map_err(|e| format!("{}: {e}", p.display()))?.samples;
        out.push(TrainSample { audio: samples, text, language: lang.or_else(|| default_lang.map(str::to_string)) });
    }
    if out.is_empty() {
        return Err(format!("{}: no samples", path.display()));
    }
    Ok(out)
}

/// 2-D-or-more tensors as `[out, in]` like the adapters see them.
fn out_in(dims: &[usize]) -> (usize, usize) {
    let out = *dims.last().unwrap_or(&1);
    (out, dims.iter().product::<usize>() / out.max(1))
}

fn extract(base: &Path, tuned: &Path, rank: usize, output: &Path) -> Res<()> {
    let (b, t) = (GgufFile::open(base).map_err(err)?, GgufFile::open(tuned).map_err(err)?);
    let mut ad = LoraAdapter { base_arch: b.get_str("general.architecture").map(str::to_string), ..Default::default() };
    let (mut same, mut worst) = (0usize, 1.0f64);
    for info in &b.tensors {
        let Some(ti) = t.tensor(&info.name) else { continue };
        if info.dims.len() < 2 || ti.dims != info.dims {
            continue;
        }
        let (wb, wt) = (b.load_f32(&info.name).map_err(err)?, t.load_f32(&info.name).map_err(err)?);
        let delta: Vec<f32> = wt.iter().zip(&wb).map(|(t, b)| t - b).collect();
        if delta.iter().all(|d| *d == 0.0) {
            same += 1;
            continue;
        }
        let (out_dim, in_dim) = out_in(&info.dims);
        let (pair, kept) = LoraPair::from_delta(&delta, out_dim, in_dim, rank);
        println!("  {}: rank {} keeps {:.2}% of the change", info.name, pair.rank, kept * 100.0);
        worst = worst.min(kept);
        ad.pairs.insert(info.name.clone(), pair);
    }
    if ad.pairs.is_empty() {
        return Err("the two models have no differing matrix in common".into());
    }
    ad.save(output).map_err(err)?;
    println!(
        "wrote {} ({} tensors, {} unchanged; worst fit keeps {:.2}%)",
        output.display(),
        ad.pairs.len(),
        same,
        worst * 100.0
    );
    Ok(())
}

fn convert(adapter: &Path, output: &Path, arch: Option<&str>, map: &[String]) -> Res<()> {
    let mut rules: Vec<NameRule> = Vec::new();
    for m in map {
        let (re, to) = m.split_once("=>").ok_or_else(|| format!("--map {m:?}: expected REGEX=>REPLACEMENT"))?;
        rules.push((fancy_regex::Regex::new(re).map_err(|e| format!("--map {m:?}: {e}"))?, to.to_string()));
    }
    rules.extend(peft_name_rules(arch.unwrap_or("")));
    if rules.is_empty() {
        return Err("give --arch (whisper) or --map rules to name the tensors".into());
    }
    let mut ad = LoraAdapter::from_safetensors(adapter, &rules).map_err(err)?;
    ad.base_arch = arch.map(str::to_string);
    ad.save(output).map_err(err)?;
    println!("wrote {} ({} tensors, {} parameters)", output.display(), ad.pairs.len(), ad.n_params());
    Ok(())
}

fn merge(model: &Path, loras: &[String], output: &Path, quantize: &str) -> Res<()> {
    let forced = match quantize.to_ascii_lowercase().as_str() {
        "keep" => None,
        "f32" => Some(GgmlType::F32),
        "f16" => Some(GgmlType::F16),
        "q8_0" => Some(GgmlType::Q8_0),
        "q6_k" => Some(GgmlType::Q6K),
        "q5_k" => Some(GgmlType::Q5K),
        "q4_k" => Some(GgmlType::Q4K),
        "q5_0" => Some(GgmlType::Q5_0),
        "q5_1" => Some(GgmlType::Q5_1),
        "q4_0" => Some(GgmlType::Q4_0),
        "q4_1" => Some(GgmlType::Q4_1),
        other => return Err(format!("--quantize {other}: keep, f32, f16, q8_0, q6_k, q5_k, q4_k, q5_0, q5_1, q4_0 or q4_1")),
    };
    let mut g = GgufFile::open(model).map_err(err)?;
    let arch = g.get_str("general.architecture").map(str::to_string);
    let before: Vec<GgmlType> = g.tensors.iter().map(|t| t.dtype).collect();
    let mut changed = std::collections::BTreeSet::new();
    for spec in loras {
        let (path, strength) = lora_spec(spec);
        let ad = LoraAdapter::load(&path, arch.as_deref()).map_err(err)?;
        let rep = g.apply_lora(&ad, strength).map_err(err)?;
        if !rep.missing.is_empty() {
            return Err(format!("{}: {} tensor(s) are not in the model, e.g. {}", path.display(), rep.missing.len(), rep.missing[0]));
        }
        changed.extend(ad.pairs.keys().cloned());
    }
    let mut w = GgufWriter::new();
    let mut keys: Vec<&String> = g.kv.keys().collect();
    keys.sort();
    for k in keys {
        w.meta(k, g.kv[k].clone());
    }
    let mut types = std::collections::BTreeMap::<&'static str, usize>::new();
    for (info, dtype) in g.tensors.iter().zip(&before) {
        if !changed.contains(&info.name) {
            w.tensor(&info.name, &info.dims, info.dtype, g.tensor_bytes(&info.name).map_err(err)?.to_vec());
            continue;
        }
        let data = g.load_f32(&info.name).map_err(err)?;
        // Block types need whole blocks along each row; otherwise keep the
        // closest float type of the original.
        let row = info.dims.first().copied().unwrap_or(0);
        let fits = |t: GgmlType| t.block_bytes().is_none() || row % if matches!(t, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) { 256 } else { 32 } == 0;
        let target = forced.unwrap_or(*dtype);
        let target = if fits(target) && quant_enc::encodable(target) { target } else if *dtype == GgmlType::F32 { GgmlType::F32 } else { GgmlType::F16 };
        *types.entry(target.name()).or_default() += 1;
        w.tensor(&info.name, &info.dims, target, quant_enc::encode(target, &data));
    }
    w.write(output).map_err(err)?;
    let types: Vec<String> = types.iter().map(|(t, n)| format!("{n} {t}")).collect();
    println!("wrote {} ({} tensors merged: {})", output.display(), changed.len(), types.join(", "));
    Ok(())
}

fn new_adapter(model: &Path, rank: usize, alpha: Option<f32>, targets: &str, output: &Path) -> Res<()> {
    let g = GgufFile::open(model).map_err(err)?;
    let re = fancy_regex::Regex::new(targets).map_err(|e| format!("--targets: {e}"))?;
    let mut ad = LoraAdapter { base_arch: g.get_str("general.architecture").map(str::to_string), ..Default::default() };
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for info in &g.tensors {
        if info.dims.len() != 2 || !re.is_match(&info.name).unwrap_or(false) {
            continue;
        }
        let (out_dim, in_dim) = out_in(&info.dims);
        let rank = rank.min(out_dim).min(in_dim).max(1);
        let bound = 1.0 / (in_dim as f32).sqrt();
        let a = (0..rank * in_dim)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0) * bound
            })
            .collect();
        let pair = LoraPair { rank, in_dim, out_dim, a, b: vec![0.0; out_dim * rank], alpha: alpha.unwrap_or(2.0 * rank as f32) };
        ad.pairs.insert(info.name.clone(), pair);
    }
    if ad.pairs.is_empty() {
        return Err(format!("--targets {targets:?} matches no 2-D tensor"));
    }
    ad.save(output).map_err(err)?;
    println!("wrote {} ({} tensors, {} parameters)", output.display(), ad.pairs.len(), ad.n_params());
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Command::Info { adapter, arch } => info(&adapter, arch.as_deref()),
        Command::Extract { base, tuned, rank, output } => extract(&base, &tuned, rank, &output),
        Command::Convert { adapter, output, arch, map } => convert(&adapter, &output, arch.as_deref(), &map),
        Command::Merge { model, lora, output, quantize } => merge(&model, &lora, &output, &quantize),
        Command::New { model, rank, alpha, targets, output } => new_adapter(&model, rank, alpha, &targets, &output),
        Command::Train { model, data, output, rank, alpha, lr, epochs, batch, targets, weight_decay, seed, language, resume } => (|| {
            let samples = read_manifest(&data, language.as_deref())?;
            let secs: f64 = samples.iter().map(|s| s.audio.len() as f64 / 16000.0).sum();
            let cfg = TrainConfig {
                rank,
                alpha: alpha.unwrap_or(2.0 * rank as f32),
                lr,
                epochs,
                batch,
                targets,
                weight_decay,
                seed,
                language,
                ..Default::default()
            };
            let resume = match &resume {
                Some(p) => Some(LoraAdapter::load(p, None).map_err(err)?),
                None => None,
            };
            eprintln!("training on {} samples ({secs:.1} s of audio), rank {} alpha {} lr {}", samples.len(), cfg.rank, cfg.alpha, cfg.lr);
            let t0 = Instant::now();
            let n = samples.len();
            let (mut sum, mut count) = (0.0f64, 0usize);
            let mut on_step = |s: &transcribe_models::lora_train::TrainStep| {
                sum += s.loss as f64;
                count += 1;
                if count == n {
                    eprintln!("  epoch {:>3}  loss {:.4}  ({:.1} s)", s.epoch + 1, sum / n as f64, t0.elapsed().as_secs_f64());
                    (sum, count) = (0.0, 0);
                }
            };
            let mut ad = train_lora(&model, &samples, &cfg, resume.as_ref(), &mut on_step).map_err(err)?;
            ad.name = output.file_stem().map(|s| s.to_string_lossy().into_owned());
            ad.save(&output).map_err(err)?;
            println!("wrote {} ({} tensors, {} parameters)", output.display(), ad.pairs.len(), ad.n_params());
            Ok(())
        })(),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
