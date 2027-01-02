//! transcribe CLI — port of examples/cli (asr / vad / diarize / langid / turn).
//!
//! Usage:
//!   transcribe -m MODEL.gguf [--gpu|--cpu] AUDIO.wav [more.wav ...]
//!   transcribe devices
//!   transcribe vad -m SILERO.gguf AUDIO.wav
//!   transcribe langid -m MODEL.gguf AUDIO.wav
//!   transcribe stream -m MODEL.gguf AUDIO.wav        (interim + final text)
//!   arecord -q -f S16_LE -r 16000 -c 1 -t raw | transcribe stream -m MODEL.gguf -
//!   transcribe -m MODEL.gguf --lora ADAPTER.gguf AUDIO.wav
//!   transcribe serve [--device ID]                   (jobs for another program, in lines of JSON)
//!   transcribe list [DIR ...]                        (the models in DIR, in JSON)

mod serve;

use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use transcribe_core::audio::Audio;
use transcribe_core::backend::{self, BackendKind};
use transcribe_core::session::{Feature, RunParams, Session, Task, TimestampKind, Toggle, TranscriptStyle, VadParams};
use transcribe_core::stream::{StreamConfig, Streamer};
use transcribe_models::{load_model_with, LoadOptions};

#[derive(Parser)]
#[command(name = "transcribe", about = "GGUF speech-to-text (pure Rust)", version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Path to the GGUF model.
    #[arg(short, long, global = true)]
    model: Option<PathBuf>,

    /// Run on GPU (Vulkan, Metal). Default: GPU if present.
    #[arg(long, global = true)]
    gpu: bool,

    /// Force CPU.
    #[arg(long, global = true, conflicts_with = "gpu")]
    cpu: bool,

    /// Device to run on, by its index in `transcribe devices` (0 = CPU) or
    /// its forja id (`cpu`, `gpu:0`); `best` is the one used by default.
    /// TRANSCRIBE_GPU_DEVICE sets the default GPU the same way.
    #[arg(long, global = true, value_name = "N", value_parser = device_index, conflicts_with = "cpu")]
    device: Option<usize>,

    /// Language hint (whisper-style, e.g. "es").
    #[arg(short, long, global = true)]
    language: Option<String>,

    /// Initial decoder prompt.
    #[arg(long, global = true)]
    prompt: Option<String>,

    /// Word-level timestamps.
    #[arg(long, global = true)]
    words: bool,

    /// Token-level timestamps / rows.
    #[arg(long, global = true)]
    tokens: bool,

    /// No timestamps.
    #[arg(long, global = true)]
    no_timestamps: bool,

    /// Max tokens to decode.
    #[arg(long, global = true)]
    max_tokens: Option<usize>,

    /// Sampling temperature (0.0 = greedy; every autoregressive decoder, seeded).
    #[arg(long, global = true, default_value_t = 0.0)]
    temperature: f32,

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

    /// Custom vocabulary: terms in priority order, comma separated
    /// (repeatable). How they are used depends on the model.
    #[arg(long, global = true, value_delimiter = ',')]
    vocabulary: Vec<String>,

    /// Custom vocabulary from a file, one term per line.
    #[arg(long, global = true)]
    vocabulary_file: Option<PathBuf>,

    /// Transcript text the model continues from.
    #[arg(long, global = true)]
    prefix: Option<String>,

    /// transcribe, translate or instruct (`--prompt` is then the instruction).
    #[arg(long, global = true, default_value = "transcribe")]
    task: String,

    /// Output language of `--task translate` (canary, granite, voxtral).
    #[arg(long, global = true)]
    target_language: Option<String>,

    /// (canary) punctuation and capitalization (the default).
    #[arg(long, global = true, overrides_with = "no_pnc")]
    pnc: bool,
    /// (canary) lowercase, unpunctuated text.
    #[arg(long, global = true, overrides_with = "pnc")]
    no_pnc: bool,

    /// (sensevoice, funasr-nano) inverse text normalization (default: on,
    /// except fun-asr-nano).
    #[arg(long, global = true, overrides_with = "no_itn")]
    itn: bool,
    /// (sensevoice, funasr-nano) spoken-form text.
    #[arg(long, global = true, overrides_with = "itn")]
    no_itn: bool,

    /// (moss, granite-plus, multitalker parakeet bundles) speaker attribution: segments carry speaker ids.
    #[arg(long, global = true, overrides_with = "no_diarize")]
    diarize: bool,
    /// No speaker attribution (the default).
    #[arg(long, global = true, overrides_with = "diarize")]
    no_diarize: bool,

    /// (cohere_v2) transcript style: verbatim keeps fillers and repetitions,
    /// clean removes them.
    #[arg(long, global = true, value_parser = ["verbatim", "clean"])]
    style: Option<String>,

    /// Keep control tokens (language tags, <unk>, <|...|>) in the text.
    #[arg(long, global = true)]
    raw_tokens: bool,

    /// Long-form whisper: condition each window on the previous text.
    #[arg(long, global = true)]
    condition_on_prev: bool,

    /// Decoder KV cache precision: auto (f16 for quantized weights), f32, f16.
    #[arg(long, global = true, default_value = "auto")]
    kv_type: String,

    /// asr: transcribe the files N at a time with `run_batch` (lockstep
    /// decoding on families that support it). 1 = one by one.
    #[arg(long, global = true, default_value_t = 1)]
    batch: usize,

    /// Speculative decoding: draft tokens verified per decoder pass
    /// (0 = off; default: the family's, e.g. 1 for voxtral_realtime).
    #[arg(long, global = true)]
    spec_drafts: Option<usize>,

    /// LoRA adapter to merge at load: PATH or PATH:STRENGTH (repeatable).
    /// GGUF adapters, or PEFT `adapter_model.safetensors` for whisper.
    #[arg(long, global = true)]
    lora: Vec<String>,

    /// stream: seconds of new audio between interim decodes.
    #[arg(long, global = true, default_value_t = 1.0)]
    step: f32,

    /// stream: longest window re-decoded at once, in seconds.
    #[arg(long, global = true, default_value_t = 20.0)]
    window: f32,

    /// stream: trailing silence that closes a segment, in seconds.
    #[arg(long, global = true, default_value_t = 0.6)]
    silence: f32,

    /// stream: audio fed per call, in milliseconds.
    #[arg(long, global = true, default_value_t = 100)]
    chunk_ms: usize,

    /// stream: pace a file at real time instead of as fast as possible.
    #[arg(long, global = true)]
    realtime: bool,

    /// stream: one JSON object per update on stdout.
    #[arg(long, global = true)]
    json: bool,

    /// stream: ignore the model's own streaming mode (re-decode a window).
    #[arg(long, global = true)]
    windowed: bool,

    /// Audio files (or a batch file with one path per line). `stream` also
    /// takes `-`: raw 16 kHz mono s16le PCM on stdin.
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
    /// Transcribe incrementally: interim text while audio arrives, final
    /// text as it settles.
    Stream,
    /// List compute devices.
    Devices,
    /// Do the jobs that arrive on stdin, one JSON object per line, keeping the
    /// model loaded between them. stdout carries only JSON.
    Serve,
    /// Write as JSON the models in the given folders and what each one takes.
    List,
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Where `stream` reads audio from.
enum PcmSource {
    Memory(Vec<f32>, usize),
    Stdin(std::io::Stdin),
}

impl PcmSource {
    /// Up to `n` samples; empty at the end.
    fn next(&mut self, n: usize) -> Vec<f32> {
        match self {
            PcmSource::Memory(samples, pos) => {
                let end = (*pos + n).min(samples.len());
                let out = samples[*pos..end].to_vec();
                *pos = end;
                out
            }
            PcmSource::Stdin(stdin) => {
                use std::io::Read;
                let mut bytes = vec![0u8; n * 2];
                let mut got = 0;
                while got < bytes.len() {
                    match stdin.read(&mut bytes[got..]) {
                        Ok(0) | Err(_) => break,
                        Ok(k) => got += k,
                    }
                }
                bytes[..got - got % 2].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
            }
        }
    }
}

/// `stream` subcommand for one source. Committed text goes to stdout as it
/// settles; interim text to stderr (rewritten in place on a terminal).
fn run_stream(session: &mut dyn Session, mut src: PcmSource, cli: &Cli, params: &RunParams) -> Result<(), String> {
    use std::io::{IsTerminal, Write};
    let cfg = StreamConfig { step_secs: cli.step, max_window_secs: cli.window, silence_secs: cli.silence, native: !cli.windowed, ext: None };
    let mut st = Streamer::new(cfg, params.clone());
    let chunk = (cli.chunk_ms.max(10) * 16).max(160);
    let tty = std::io::stderr().is_terminal();
    let (mut busy, mut n_updates, mut first_text, mut worst_feed) = (0.0f64, 0usize, None, 0.0f64);
    let t_start = Instant::now();
    let mut fed = 0usize;
    let show = |u: &transcribe_core::stream::StreamUpdate, last: bool| {
        if cli.json {
            println!(
                "{{\"t\":{:.2},\"committed\":{},\"tentative\":{},\"segment_end\":{},\"final\":{}}}",
                u.audio_secs,
                json_str(&u.committed),
                json_str(&u.tentative),
                u.segment_end,
                last
            );
            return;
        }
        if tty {
            eprint!("\r\x1b[K");
        }
        if !u.committed.is_empty() {
            print!("{}", u.committed);
            std::io::stdout().flush().ok();
        }
        if tty {
            if !u.tentative.is_empty() {
                eprint!("\x1b[2m {}\x1b[0m", u.tentative);
            }
        } else if !u.tentative.is_empty() {
            eprintln!("~ {}", u.tentative);
        }
        if last {
            if tty {
                eprint!("\r\x1b[K");
            }
            println!();
        }
    };
    loop {
        let pcm = src.next(chunk);
        if pcm.is_empty() {
            break;
        }
        fed += pcm.len();
        if cli.realtime {
            let due = fed as f64 / 16000.0 - t_start.elapsed().as_secs_f64();
            if due > 0.0 {
                std::thread::sleep(std::time::Duration::from_secs_f64(due));
            }
        }
        let t = Instant::now();
        let up = st.feed(session, &pcm).map_err(|e| e.to_string())?;
        let dt = t.elapsed().as_secs_f64();
        busy += dt;
        worst_feed = worst_feed.max(dt);
        if let Some(u) = up {
            n_updates += 1;
            if first_text.is_none() && !(u.committed.is_empty() && u.tentative.is_empty()) {
                first_text = Some(u.audio_secs);
            }
            show(&u, false);
        }
    }
    let t = Instant::now();
    let u = st.finish(session).map_err(|e| e.to_string())?;
    busy += t.elapsed().as_secs_f64();
    show(&u, true);
    let secs = fed as f64 / 16000.0;
    eprintln!(
        "  stream: {:.2} s audio, {} updates, first text at {} s, compute {:.2} s (RTF {:.3}), slowest feed {:.0} ms",
        secs,
        n_updates + 1,
        first_text.map_or("-".to_string(), |t| format!("{t:.2}")),
        busy,
        if secs > 0.0 { busy / secs } else { 0.0 },
        worst_feed * 1000.0
    );
    Ok(())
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
        for (i, d) in backend::list_devices().iter().enumerate() {
            let memory = d.memory.map_or(String::new(), |m| format!("\t{} of {} MiB free", m.free >> 20, m.total >> 20));
            println!("{i}\t{:?}\t{}{memory}", d.kind, d.name);
        }
        return;
    }

    if cmd == Command::List {
        return serve::list(&cli.audio);
    }
    if cmd == Command::Serve {
        if let Some(odd) = cli.audio.first() {
            eprintln!("error: serve: sobra {}", odd.display());
            std::process::exit(2);
        }
        let device = if cli.cpu { Ok(0) } else { cli.device.map_or_else(best_device, Ok) };
        if let Err(e) = device.and_then(serve::serve) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let model_path = cli.model.clone().unwrap_or_else(|| {
        eprintln!("error: -m MODEL.gguf requerido");
        std::process::exit(2);
    });
    if cli.audio.is_empty() {
        eprintln!("error: al menos un archivo de audio requerido");
        std::process::exit(2);
    }

    if cli.gpu && cli.device == Some(0) {
        eprintln!("error: --device 0 es la CPU, incompatible con --gpu");
        std::process::exit(2);
    }
    let backend_kind = match cli.device {
        Some(0) => BackendKind::Cpu,
        Some(_) => BackendKind::Gpu,
        None if cli.gpu => BackendKind::Gpu,
        None => backend::pick_backend(!cli.cpu),
    };

    // Expand batch files (one path per line) like the C++ CLI.
    let mut wav_paths: Vec<PathBuf> = Vec::new();
    for a in &cli.audio {
        if cmd == Command::Stream && a.as_os_str() == "-" {
            wav_paths.push(a.clone());
        } else if a.is_file() {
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

    let mut opts = LoadOptions { gpu_device: cli.device.filter(|&i| i > 0), ..Default::default() };
    opts.kv_type = match cli.kv_type.as_str() {
        "auto" => transcribe_models::KvType::Auto,
        "f32" => transcribe_models::KvType::F32,
        "f16" => transcribe_models::KvType::F16,
        other => {
            eprintln!("error: --kv-type {other}: auto, f32 o f16");
            std::process::exit(2);
        }
    };
    for spec in &cli.lora {
        // PATH or PATH:STRENGTH (a trailing ":number").
        let (path, strength) = match spec.rsplit_once(':').and_then(|(p, s)| s.parse::<f32>().ok().map(|s| (p, s))) {
            Some((p, s)) => (p, s),
            None => (spec.as_str(), 1.0),
        };
        opts.loras.push((PathBuf::from(path), strength));
    }
    let mut session = match load_model_with(&model_path, backend_kind, &opts) {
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

    let task = match cli.task.to_lowercase().as_str() {
        "transcribe" => Task::Transcribe,
        "translate" => Task::Translate,
        "instruct" => Task::Instruct,
        other => {
            eprintln!("error: --task {other}: usa transcribe, translate o instruct");
            std::process::exit(2);
        }
    };
    let mut vocabulary: Vec<String> = cli.vocabulary.iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect();
    if let Some(path) = &cli.vocabulary_file {
        match std::fs::read_to_string(path) {
            Ok(text) => vocabulary.extend(text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty() && !l.starts_with('#'))),
            Err(e) => {
                eprintln!("error: {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    }
    // What the model cannot honor: an error where the request would change
    // the meaning of the run, a warning where it is only a hint.
    let has_prompt = cli.prompt.as_deref().is_some_and(|p| !p.is_empty());
    if task == Task::Instruct && !session.supports(Feature::Instruct) {
        eprintln!("error: {} no admite --task instruct", session.arch());
        std::process::exit(2);
    }
    if task == Task::Instruct && !has_prompt {
        eprintln!("error: --task instruct necesita --prompt con la instrucción");
        std::process::exit(2);
    }
    if cli.prefix.as_deref().is_some_and(|p| !p.trim().is_empty()) && !session.supports(Feature::Prefix) {
        eprintln!("error: {} no admite --prefix", session.arch());
        std::process::exit(2);
    }
    if !vocabulary.is_empty() && !session.supports(Feature::Vocabulary) {
        eprintln!("aviso: {} no admite vocabulario; se ignoran {} término(s)", session.arch(), vocabulary.len());
        vocabulary.clear();
    }
    if has_prompt && task != Task::Instruct && !session.supports(Feature::Prompting) && !session.supports(Feature::Instruct) {
        eprintln!("aviso: {} no admite --prompt; se ignora", session.arch());
    }
    let mut params = RunParams {
        language: cli.language.clone(),
        prompt: cli.prompt.clone(),
        prefix: cli.prefix.clone(),
        condition_on_prev: cli.condition_on_prev,
        spec_drafts: cli.spec_drafts,
        phrases: vocabulary,
        task,
        timestamps: if cli.no_timestamps {
            TimestampKind::None
        } else if cli.tokens {
            TimestampKind::Token
        } else if cli.words {
            TimestampKind::Word
        } else {
            TimestampKind::Auto
        },
        max_tokens: cli.max_tokens,
        temperature: cli.temperature,
        target_language: cli.target_language.clone(),
        pnc: toggle(cli.pnc, cli.no_pnc),
        itn: toggle(cli.itn, cli.no_itn),
        diarize: toggle(cli.diarize, cli.no_diarize),
        transcript_style: match cli.style.as_deref() {
            Some("verbatim") => TranscriptStyle::Verbatim,
            Some("clean") => TranscriptStyle::Clean,
            _ => TranscriptStyle::Default,
        },
        keep_special_tags: cli.raw_tokens,
        ..Default::default()
    };
    let repeat = cli.repeat.max(1);
    let mut out_lines = String::new();

    let mut n_fail = 0;
    if cmd == Command::Asr && cli.batch > 1 {
        for chunk in wav_paths.chunks(cli.batch) {
            let audios: Vec<Option<Audio>> = chunk
                .iter()
                .map(|p| {
                    Audio::load_16k_mono(p)
                        .map_err(|e| eprintln!("  {} : decode: {e}", p.display()))
                        .ok()
                })
                .collect();
            let (paths, clips): (Vec<_>, Vec<&[f32]>) =
                chunk.iter().zip(&audios).filter_map(|(p, a)| a.as_ref().map(|a| (p, &a.samples[..]))).unzip();
            n_fail += chunk.len() - clips.len();
            let mut results = Vec::new();
            let mut run_secs = 0.0;
            for _ in 0..repeat {
                let t_run = Instant::now();
                results = session.run_batch(&clips, &params);
                run_secs = t_run.elapsed().as_secs_f64();
            }
            for (path, res) in paths.iter().zip(results) {
                match res {
                    Ok(tr) => {
                        println!("{}", tr.text);
                        out_lines.push_str(&tr.text);
                        out_lines.push('\n');
                    }
                    Err(e) => {
                        eprintln!("  {} : {e}", path.display());
                        n_fail += 1;
                    }
                }
            }
            eprintln!("  batch of {}: {:.3}s", clips.len(), run_secs);
        }
        if let Some(out) = &cli.output {
            let _ = std::fs::write(out, &out_lines);
        }
        std::process::exit(if n_fail > 0 { 1 } else { 0 });
    }
    for path in &wav_paths {
        if cmd == Command::Stream && path.as_os_str() == "-" {
            if let Err(e) = run_stream(session.as_mut(), PcmSource::Stdin(std::io::stdin()), &cli, &params) {
                eprintln!("  stdin : {e}");
                n_fail += 1;
            }
            continue;
        }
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
                                let who = seg.speaker.as_deref().map(|s| format!("{s}: ")).unwrap_or_default();
                                eprintln!(
                                    "  [{:07.2} → {:07.2}] {who}{}",
                                    seg.start, seg.end, seg.text
                                );
                            }
                        }
                        if cli.tokens {
                            for tok in &tr.tokens {
                                eprintln!("  [{:07.2} → {:07.2}] id={} p={:.3} {:?}", tok.start, tok.end, tok.id, tok.p, tok.text);
                            }
                            if tr.tokens.is_empty() {
                                eprintln!("  aviso: {} no devolvió tokens con tiempos", session.arch());
                            }
                        }
                        if cli.words {
                            let mut n_words = 0;
                            for w in tr.segments.iter().flat_map(|seg| &seg.words) {
                                eprintln!("  [{:07.2} → {:07.2}] {}", w.start, w.end, w.text);
                                n_words += 1;
                            }
                            if n_words == 0 {
                                eprintln!("  aviso: {} no devolvió palabras con tiempos", session.arch());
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
            Command::Stream => {
                if let Err(e) = run_stream(session.as_mut(), PcmSource::Memory(audio.samples, 0), &cli, &params) {
                    eprintln!("  {} : {e}", path.display());
                    n_fail += 1;
                }
            }
            Command::Devices | Command::Serve | Command::List => unreachable!(),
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

/// A `--x` / `--no-x` pair (the later one wins) as a run toggle.
/// `--device`: a position in `transcribe devices`, or the forja id of one of them.
fn device_index(s: &str) -> Result<usize, String> {
    match s {
        "cpu" => Ok(0), // without waking the GPUs up
        "best" => best_device(),
        _ => s.parse().ok().or_else(|| backend::list_devices().iter().position(|d| d.id == s)).ok_or_else(|| {
            "no es un dispositivo de `transcribe devices`".into()
        }),
    }
}

/// The device of a run that names none.
fn best_device() -> Result<usize, String> {
    match backend::pick_backend(true) {
        BackendKind::Cpu => Ok(0),
        BackendKind::Gpu => Ok(backend::gpu_device_from_env()?.unwrap_or(1)),
    }
}

fn toggle(on: bool, off: bool) -> Toggle {
    match (on, off) {
        (true, _) => Toggle::On,
        (_, true) => Toggle::Off,
        _ => Toggle::Default,
    }
}
