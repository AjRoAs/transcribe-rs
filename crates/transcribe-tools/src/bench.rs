//! transcribe-bench — performance bench across backends (port of
//! tools/transcribe-bench). Loads a model on CPU and/or GPU, runs it over
//! sample audio N times, reports tokens/s and RTF per backend.

use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use transcribe_core::audio::Audio;
use transcribe_core::backend::BackendKind;
use transcribe_core::session::RunParams;
use transcribe_models::load_model;

#[derive(Parser)]
#[command(name = "transcribe-bench", about = "Benchmark transcribe models", version)]
struct Cli {
    /// GGUF model to bench.
    #[arg(short, long)]
    model: PathBuf,
    /// Audio file (defaults to a generated 3 s tone if absent).
    #[arg(long)]
    audio: Option<PathBuf>,
    /// Runs per backend.
    #[arg(short, long, default_value_t = 3)]
    runs: usize,
    /// Warmup runs (excluded from timing).
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Bench only this backend.
    #[arg(long, value_enum)]
    only: Option<BackendArg>,
}

#[derive(clap::ValueEnum, Clone, Copy)]
enum BackendArg {
    Cpu,
    Gpu,
}

fn main() {
    let cli = Cli::parse();

    let audio = match &cli.audio {
        Some(p) => Audio::load_16k_mono(p).expect("decode audio"),
        None => {
            // 3 s of 440 Hz tone at 16 kHz — enough to exercise the model.
            let n = 48000;
            let samples: Vec<f32> = (0..n)
                .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.1)
                .collect();
            Audio { samples, sample_rate: 16000 }
        }
    };
    eprintln!("audio: {:.2} s", audio.samples.len() as f64 / 16000.0);

    let backends: Vec<(BackendKind, &str)> = match cli.only {
        Some(BackendArg::Cpu) => vec![(BackendKind::Cpu, "cpu")],
        Some(BackendArg::Gpu) => vec![(BackendKind::Gpu, "gpu")],
        None => vec![(BackendKind::Cpu, "cpu"), (BackendKind::Gpu, "gpu")],
    };

    let params = RunParams::default();

    for (kind, name) in backends {
        let mut session = match load_model(&cli.model, kind) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{name}: load failed: {e}");
                continue;
            }
        };
        for _ in 0..cli.warmup {
            let _ = session.run(&audio.samples, &params);
        }
        let mut best_tps = 0.0f64;
        let mut best_rtf = f64::MAX;
        for _ in 0..cli.runs {
            let t0 = Instant::now();
            match session.run(&audio.samples, &params) {
                Ok(tr) => {
                    let secs = t0.elapsed().as_secs_f64();
                    let rtf = secs / (audio.samples.len() as f64 / 16000.0);
                    if tr.tokens_per_second > best_tps {
                        best_tps = tr.tokens_per_second;
                    }
                    if rtf < best_rtf {
                        best_rtf = rtf;
                    }
                }
                Err(e) => {
                    eprintln!("{name}: run failed: {e}");
                    break;
                }
            }
        }
        println!(
            "{name}: {:.1} tok/s | RTF {:.3} | arch {}",
            best_tps,
            best_rtf,
            session.arch()
        );
    }
}