//! `transcribe serve` and `transcribe list`: for another program, in lines of JSON.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value as Json};
use transcribe_core::audio::Audio;
use transcribe_core::backend::{self, BackendKind};
use transcribe_core::session::{RunParams, Segment, Session, SessionError, Toggle, VadParams};
use transcribe_models::{describe_model, load_model_with, LoadOptions, ModelInfo};

const FIELDS: [&str; 5] = ["id", "model", "task", "audio", "language"];

/// The model of the last job.
struct Loaded {
    path: String,
    info: ModelInfo,
    session: Box<dyn Session>,
}

/// A line of JSON for whoever started the program. If nobody reads any more, there is nothing to do.
fn say(what: Json) {
    let mut out = std::io::stdout().lock();
    if writeln!(out, "{what}").and_then(|()| out.flush()).is_err() {
        std::process::exit(1);
    }
}

/// Does the jobs of stdin, one per line, until it ends. `device` is a
/// [`backend::list_devices`] index.
pub fn serve(device: usize) -> Result<(), String> {
    let on = backend::open_device(device)?;
    let mut loaded = None;
    say(json!({"event": "ready", "device": on.id()}));
    for line in std::io::stdin().lock().split(b'\n') {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim_ascii().is_empty() {
            continue;
        }
        let start = Instant::now();
        let job = serde_json::from_slice::<Json>(&line);
        let id = job.as_ref().map_or(Json::Null, |j| j["id"].clone());
        let ended = job.map_err(|e| format!("no es JSON: {e}")).and_then(|job| {
            work(&job, &mut loaded, |path| {
                let _ = on.release_memory();
                let part = path.file_stem().unwrap_or_default().to_string_lossy();
                say(json!({"id": id, "event": "loading", "part": part}));
                let kind = if device == 0 { BackendKind::Cpu } else { BackendKind::Gpu };
                load_model_with(path, kind, &LoadOptions { gpu_device: Some(device), ..Default::default() })
            })
        });
        say(match ended {
            Ok(result) => json!({"id": id, "event": "done", "result": result, "seconds": start.elapsed().as_secs_f64()}),
            Err(e) => json!({"id": id, "event": "error", "message": e}),
        });
        let (own, all) = (on.memory_usage(), on.free_memory());
        say(json!({"event": "memory", "devices": [{
            "id": on.id(), "name": on.name(),
            "used": own.map(|m| m.used), "peak": own.map(|m| m.peak), "idle": own.map(|m| m.idle),
            "free": all.map(|m| m.free), "total": all.map(|m| m.total),
        }]}));
    }
    Ok(())
}

/// The result of a job. `load` is called only when its model is not the last one.
fn work(
    job: &Json,
    loaded: &mut Option<Loaded>,
    load: impl FnOnce(&Path) -> Result<Box<dyn Session>, SessionError>,
) -> Result<Json, String> {
    let job = job.as_object().ok_or("un trabajo es un objeto de JSON")?;
    if let Some(odd) = job.keys().find(|k| !FIELDS.contains(&k.as_str())) {
        return Err(format!("no conozco el campo {odd}"));
    }
    let text = |name: &str| match job.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(s)) => Ok(Some(s.as_str())),
        Some(odd) => Err(format!("{name} {odd}: debe ser un texto")),
    };
    let model = text("model")?.ok_or("falta model")?;
    let audio = text("audio")?.ok_or("falta audio")?;
    let task = text("task")?.unwrap_or("asr");
    let language = text("language")?;

    let wrong = |e: SessionError| format!("{model}: {e}");
    let info = match loaded {
        Some(last) if last.path == model => last.info.clone(),
        _ => describe_model(Path::new(model)).map_err(wrong)?,
    };
    if !info.tasks.contains(&task) {
        return Err(format!("task {task}: {model} hace {}", info.tasks.join(", ")));
    }
    if let Some(l) = language {
        if task != "asr" {
            return Err(format!("language: no vale con task {task}"));
        }
        if !info.languages.is_empty() && !info.languages.iter().any(|known| known == l) {
            return Err(format!("language {l}: {model} conoce {}", info.languages.join(", ")));
        }
    }
    let audio = Audio::load_16k_mono(Path::new(audio)).map_err(|e| format!("{audio}: {e}"))?.samples;
    if loaded.as_ref().is_none_or(|last| last.path != model) {
        // The last one goes before the new one comes.
        *loaded = None;
        *loaded = Some(Loaded { path: model.into(), info, session: load(Path::new(model)).map_err(wrong)? });
    }
    let last = loaded.as_mut().expect("it was just loaded");
    run(last, task, language, &audio).map_err(wrong)
}

fn run(model: &mut Loaded, task: &str, language: Option<&str>, audio: &[f32]) -> Result<Json, SessionError> {
    let session = &mut model.session;
    let mut params = RunParams { language: language.map(String::from), ..Default::default() };
    Ok(match task {
        "vad" => {
            let seconds = |sample: i64| sample as f64 / 16000.0;
            let found = session.vad(audio, &VadParams::default())?;
            let found = found.iter().map(|s| json!({"start": seconds(s.start_sample), "end": seconds(s.end_sample)}));
            json!({"segments": found.collect::<Vec<_>>()})
        }
        "langid" => json!({"language": session.langid(audio, &[])?.first().map(|c| &c.code)}),
        // A model that only tells speakers apart.
        "diarize" if model.info.tasks == ["diarize"] => json!({"segments": segments(&session.diarize(audio)?)}),
        "turn" => return Err(SessionError::Unsupported("serve no hace turn".into())),
        _ => {
            if task == "diarize" {
                params.diarize = Toggle::On;
            }
            let said = session.run(audio, &params)?;
            json!({"text": said.text, "language": said.language, "segments": segments(&said.segments)})
        }
    })
}

fn segments(all: &[Segment]) -> Vec<Json> {
    let one = |s: &Segment| {
        let mut json = json!({"start": s.start, "end": s.end});
        if !s.text.is_empty() {
            json["text"] = s.text.as_str().into();
        }
        if let Some(who) = &s.speaker {
            json["speaker"] = who.as_str().into();
        }
        json
    };
    all.iter().map(one).collect()
}

/// Writes the models in `dirs`, and what each one takes.
pub fn list(dirs: &[PathBuf]) {
    let mut models = Vec::new();
    if dirs.is_empty() {
        let home = std::env::var_os("HOME").unwrap_or_default();
        find(&Path::new(&home).join("llms/models/transcribe-rs"), 4, &mut models);
    }
    dirs.iter().for_each(|d| find(d, 4, &mut models));
    say(json!({"models": models}));
}

/// Adds the models in `dir`, up to `depth` directories below.
fn find(dir: &Path, depth: usize, models: &mut Vec<Json>) {
    let files = match std::fs::read_dir(dir) {
        Ok(files) => files,
        Err(e) => return eprintln!("{}: {e}", dir.display()),
    };
    let mut files: Vec<PathBuf> = files.flatten().map(|f| f.path()).collect();
    files.sort();
    for path in files {
        if path.is_dir() && depth > 0 {
            find(&path, depth - 1, models);
        } else if path.is_file() && path.extension().is_some_and(|e| e == "gguf") {
            match describe_model(&path) {
                Ok(info) => models.extend(describe(&path, &info)),
                Err(e) => eprintln!("{}: {e}", path.display()),
            }
        }
    }
}

/// A model, once for each of its tasks. Turn detection is not one that `serve` does.
fn describe(path: &Path, info: &ModelInfo) -> Vec<Json> {
    let bytes = path.metadata().map_or(0, |m| m.len());
    let path = std::path::absolute(path).unwrap_or_else(|_| path.into());
    let one = |task: &&str| {
        let mut fields = vec![json!({"name": "audio", "type": "file", "accept": ["audio/*"], "required": true})];
        if *task == "asr" {
            fields.push(match info.languages.as_slice() {
                [] => json!({"name": "language", "type": "text"}),
                known => json!({"name": "language", "type": "choice", "options": known}),
            });
        }
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        json!({"path": path, "name": name, "task": task, "bytes": bytes, "fields": fields})
    };
    info.tasks.iter().filter(|t| **t != "turn").map(one).collect()
}
