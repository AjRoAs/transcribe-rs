//! Abort callback across families (needs the GGUFs in `models/`, so
//! `#[ignore]`): `cargo test --release -p transcribe-models --test abort -- --ignored`.
//!
//! A hook firing after N polls must end the run with `Aborted` carrying a
//! partial transcript that is a prefix of the full one; a hook that never
//! fires must leave the output unchanged.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use transcribe_core::audio::Audio;
use transcribe_core::backend::BackendKind;
use transcribe_core::session::{AbortHook, RunParams, SessionError};

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

/// A hook that fires from the `after`-th poll on; also counts polls.
fn hook(after: usize) -> (AbortHook, Arc<AtomicUsize>) {
    let n = Arc::new(AtomicUsize::new(0));
    let c = n.clone();
    (AbortHook(Arc::new(move || c.fetch_add(1, Ordering::SeqCst) >= after)), n)
}

fn check(model: &str, wav: &str) {
    let path = root().join("models").join(model);
    if !path.exists() {
        eprintln!("skip {model}: not found");
        return;
    }
    let audio = Audio::load_16k_mono(Path::new(wav)).unwrap().samples;
    let mut s = transcribe_models::load_model(&path, BackendKind::Cpu).unwrap();

    let (never, polls) = hook(usize::MAX);
    let full = s.run(&audio, &RunParams { abort: Some(never), ..Default::default() }).unwrap();
    let n_polls = polls.load(Ordering::SeqCst);
    let plain = s.run(&audio, &RunParams::default()).unwrap();
    assert_eq!(full.text, plain.text, "{model}: an idle hook changed the output");
    assert!(n_polls > 0, "{model}: the abort hook is never polled");

    // Fire at the first poll, and half-way through when there are several.
    for after in [0, n_polls / 2] {
        let (h, _) = hook(after);
        match s.run(&audio, &RunParams { abort: Some(h), ..Default::default() }) {
            Err(SessionError::Aborted(part)) => {
                let (p, f) = (part.text.trim(), full.text.trim());
                // Tokenizers may render the last partial word differently;
                // compare up to the last complete word.
                let head = p.rsplit_once(' ').map_or("", |(h, _)| h);
                assert!(f.starts_with(head), "{model}: partial {p:?} is not a prefix of {f:?}");
                eprintln!("{model}: {n_polls} polls; abort at {after} -> {:?}", p);
            }
            other => panic!("{model}: abort at poll {after} of {n_polls} gave {other:?}"),
        }
    }
}

const JFK: &str = "/tmp/transcribe.cpp/samples/jfk.wav";

#[test]
#[ignore]
fn abort_ends_runs_with_partial_results() {
    for m in [
        "whisper-tiny-F16.gguf",
        "Qwen3-ASR-0.6B-F16.gguf",
        "moonshine-tiny-F16.gguf",
        "moonshine-streaming-tiny-F16.gguf",
        "canary-180m-flash-F16.gguf",
        "cohere-transcribe-2.0-nano-F16.gguf",
        "parakeet-tdt_ctc-110m-F16.gguf",
        "gigaam-F16.gguf",
        "wav2vec2-base-960h-F16.gguf",
        "medasr-F32.gguf",
        "SenseVoiceSmall-F32.gguf",
        "granite-speech-5.0-470m-turboctc-F16.gguf",
        "sortformer-f16.gguf",
    ] {
        check(m, JFK);
    }
}
