//! transcribe CLI — port of examples/cli (asr / vad / diarize / langid / turn).
//!
//! Usage:
//!   transcribe -m MODEL.gguf [--gpu|--cpu] AUDIO.wav [more.wav ...]
//!   transcribe devices
//!   transcribe vad -m SILERO.gguf AUDIO.wav
//!   transcribe langid -m MODEL.gguf AUDIO.wav

use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use transcribe_core::audio::Audio;
use transcribe_core::backend::{self, BackendKind};
use transcribe_core::session::{RunParams, TimestampKind, VadParams};
use transcribe_models::load_model;

#[derive(Parser)]
#[command(name = "transcribe", about = "GGUF speech-to-text (pure Rust)", version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Path to the GGUF model.
    #[arg(short, long, global = true)]
    model: Option<PathBuf>,

    /// Run on GPU (wgpu: Vulkan/Metal/DX12). Default: GPU if present.
    #[arg(long, global = true)]
    gpu: bool,

    /// Force CPU.
    #[arg(long, global = true, conflicts_with = "gpu")]
    cpu: bool,

    /// Language hint (whisper-style, e.g. "es").
    #[arg(short, long, global = true)]
    language: Option<String>,

    /// Initial decoder prompt.
    #[arg(long, global = true)]
    prompt: Option<String>,

    /// Word-level timestamps.
    #[arg(long, global = true)]
    words: bool,

    /// No timestamps.
    #[arg(long, global = true)]
    no_timestamps: bool,

    /// Max tokens to decode.
    #[arg(long, global = true)]
    max_tokens: Option<usize>,

    /// Sampling temperature (0.0 = greedy).
    #[arg(long, global = true, default_value_t = 0.0)]
    temperature: f32,

    /// Beam width (1 = greedy).
    #[arg(long, global = true, default_value_t = 1)]
    beam_width: usize,

    /// Repetition penalty (1.0 = disabled).
    #[arg(long, global = true, default_value_t = 1.0)]
    repetition_penalty: f32,

    /// Repeat inference N times for steady-state timing.
    #[arg(long, global = true, default_value_t = 1)]
    repeat: usize,

    /// Write output text/segments to file.
    #[arg(short, long, global = true)]
    output: Option<PathBuf>,

    /// Threshold override for `vad` or `turn` subcommands.
    #[arg(long, global = true)]
    threshold: Option<f64>,

    /// Allowed language codes for `langid` (comma-separated or repeated).
    #[arg(long = "allow", global = true, value_delimiter = ',')]
    langid_allow: Vec<String>,

    /// Number of top candidates to print for `langid` (0 = all).
    #[arg(long, global = true, default_value_t = 5)]
    top: usize,

    /// Audio files (or a batch file with one path per line).
    #[arg(global = true)]
    audio: Vec<PathBuf>,
}

#[derive(Subcommand, Clone, Copy, PartialEq, Eq)]
enum Command {
    /// Transcribe audio (default).
    Asr,
    /// Voice activity detection (Silero VAD model).
    Vad,
    /// Speaker diarization.
    Diarize,
    /// Language identification.
    Langid,
    /// Turn detection (smart turn).
    Turn,
    /// List compute devices.
    Devices,
}

/// Run `f` `repeat` times; return the last result and its wall time in ms
/// (earlier runs warm up caches and, on GPU, compile shaders).
fn timed_last<T>(repeat: usize, mut f: impl FnMut() -> T) -> (T, f64) {
    let mut last = None;
    for _ in 0..repeat.max(1) {
        let t0 = Instant::now();
        let r = f();
        last = Some((r, t0.elapsed().as_secs_f64() * 1000.0));
    }
    last.expect("repeat >= 1")
}

fn main() {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Command::Asr);

    if cmd == Command::Devices {
        for d in backend::list_devices() {
            println!("{:?}\t{}", d.kind, d.name);
        }
        return;
    }

    let model_path = cli.model.unwrap_or_else(|| {
        eprintln!("error: -m MODEL.gguf requerido");
        std::process::exit(2);
    });
    if cli.audio.is_empty() {
        eprintln!("error: al menos un archivo de audio requerido");
        std::process::exit(2);
    }

    let prefer_gpu = cli.gpu || (!cli.cpu && backend::pick_backend(true) == BackendKind::Gpu);
    let backend_kind = if cli.cpu {
        BackendKind::Cpu
    } else if prefer_gpu {
        BackendKind::Gpu
    } else {
        BackendKind::Cpu
    };

    // Expand batch files (one path per line) like the C++ CLI.
    let mut wav_paths: Vec<PathBuf> = Vec::new();
    for a in &cli.audio {
        if a.is_file() {
            let ext = a.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext == "txt" || ext == "list" {
                if let Ok(content) = std::fs::read_to_string(a) {
                    for line in content.lines() {
                        let line = line.trim();
                        if !line.is_empty() {
                            wav_paths.push(PathBuf::from(line));
                        }
                    }
                }
            } else {
                wav_paths.push(a.clone());
            }
        } else {
            eprintln!("error: no existe {}: {:?}", a.display(), a);
            std::process::exit(2);
        }
    }

    let mut session = match load_model(&model_path, backend_kind) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error cargando modelo: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "modelo: {} | arch: {} | backend: {}",
        model_path.display(),
        session.arch(),
        if backend_kind == BackendKind::Gpu { "gpu" } else { "cpu" }
    );

    let mut params = RunParams {
        language: cli.language,
        prompt: cli.prompt,
        timestamps: if cli.no_timestamps {
            TimestampKind::None
        } else if cli.words {
            TimestampKind::Word
        } else {
            TimestampKind::Auto
        },
        max_tokens: cli.max_tokens,
        temperature: cli.temperature,
        beam_width: cli.beam_width,
        repetition_penalty: cli.repetition_penalty,
        ..Default::default()
    };
    let repeat = cli.repeat.max(1);
    let mut out_lines = String::new();

    let mut n_fail = 0;
    for path in &wav_paths {
        let audio = match Audio::load_16k_mono(path) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("  {} : decode: {e}", path.display());
                n_fail += 1;
                continue;
            }
        };
        let duration_s = audio.samples.len() as f64 / 16000.0;
        match cmd {
            Command::Asr => {
                // Report the wall time of the last run: earlier repeats warm up
                // caches and (on GPU) compile shaders.
                let mut last_res = None;
                let mut run_secs = 0.0;
                for _ in 0..repeat {
                    let t_run = Instant::now();
                    last_res = Some(session.run(&audio.samples, &params));
                    run_secs = t_run.elapsed().as_secs_f64();
                }
                match last_res.unwrap() {
                    Ok(tr) => {
                        println!("{}", tr.text);
                        out_lines.push_str(&tr.text);
                        out_lines.push('\n');
                        if !tr.segments.is_empty() {
                            for seg in &tr.segments {
                                eprintln!(
                                    "  [{:07.2} → {:07.2}] {}",
                                    seg.start, seg.end, seg.text
                                );
                            }
                        }
                        eprintln!(
                            "  {:.3}s decode, {:.1} tok/s",
                            run_secs, tr.tokens_per_second
                        );
                    }
                    Err(e) => {
                        eprintln!("  {} : {e}", path.display());
                        n_fail += 1;
                    }
                }
            }
            Command::Vad => {
                let mut vp = VadParams::default();
                if let Some(th) = cli.threshold {
                    vp.threshold = th;
                }
                let (res, elapsed_ms) = timed_last(repeat, || session.vad(&audio.samples, &vp));
                match res {
                    Ok(segs) => {
                        println!("speech segments: {}", segs.len());
                        let mut speech_s = 0.0;
                        for (i, seg) in segs.iter().enumerate() {
                            let s0 = seg.start_sample as f64 / 16000.0;
                            let s1 = seg.end_sample as f64 / 16000.0;
                            speech_s += s1 - s0;
                            println!(
                                "  segment: {} start={} end={} t0={:.3} t1={:.3}",
                                i, seg.start_sample, seg.end_sample, s0, s1
                            );
                        }
                        eprintln!(
                            "  speech: {:.2} s of {:.2} s (threshold {:.2}, {:.1} ms)",
                            speech_s, duration_s, vp.threshold, elapsed_ms
                        );
                    }
                    Err(e) => {
                        eprintln!("  {} : {e}", path.display());
                        n_fail += 1;
                    }
                }
            }
            Command::Diarize => match timed_last(repeat, || session.diarize(&audio.samples)) {
                (Ok(segs), elapsed_ms) => {
                    println!("speaker segments: {}", segs.len());
                    for seg in &segs {
                        let spk = seg.speaker.as_deref().unwrap_or("S?");
                        println!("  [{:7.2} -> {:7.2}] {}", seg.start, seg.end, spk);
                    }
                    eprintln!("  {:.1} ms for {:.2} s", elapsed_ms, duration_s);
                }
                (Err(e), _) => {
                    eprintln!("  {} : {e}", path.display());
                    n_fail += 1;
                }
            },
            Command::Langid => match timed_last(repeat, || session.langid(&audio.samples, &cli.langid_allow)) {
                (Ok(cands), elapsed_ms) => {
                    let n_print = if cli.top > 0 {
                        cli.top.min(cands.len())
                    } else {
                        cands.len()
                    };
                    for (i, c) in cands.iter().take(n_print).enumerate() {
                        if i == 0 {
                            println!("language: {} index={} p={:.6}", c.code, c.index, c.p);
                            println!("  name: {}", c.name);
                        }
                        println!(
                            "  candidate: {} {} index={} p={:.6} logit={:.4}",
                            i + 1, c.code, c.index, c.p, c.logit
                        );
                    }
                    eprintln!("  {:.1} ms for {:.2} s", elapsed_ms, duration_s);
                }
                (Err(e), _) => {
                    eprintln!("  {} : {e}", path.display());
                    n_fail += 1;
                }
            },
            Command::Turn => {
                let th = cli.threshold.unwrap_or(-1.0);
                let (res, elapsed_ms) = timed_last(repeat, || session.turn(&audio.samples, th));
                match res {
                    Ok(p) => {
                        let eff_th = if th >= 0.0 { th } else { 0.5 };
                        let ended = if p >= eff_th { 1 } else { 0 };
                        println!("turn: p={:.6} ended={} threshold={:.2}", p, ended, eff_th);
                        eprintln!("  {:.1} ms for {:.2} s", elapsed_ms, duration_s);
                    }
                    Err(e) => {
                        eprintln!("  {} : {e}", path.display());
                        n_fail += 1;
                    }
                }
            }
            Command::Devices => unreachable!(),
        }
        let _ = &mut params;
    }
    if let Some(ref out_path) = cli.output {
        if let Err(e) = std::fs::write(out_path, &out_lines) {
            eprintln!("error escribiendo {}: {e}", out_path.display());
            std::process::exit(1);
        }
    }
    if n_fail > 0 {
        std::process::exit(1);
    }
}