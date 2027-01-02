//! `transcribe serve` and `list` as another program uses them. With a model and a recording:
//!
//!     TRANSCRIBE_TEST_MODEL=whisper-tiny-F16.gguf TRANSCRIBE_TEST_AUDIO=AUDIO.wav \
//!         cargo test --release -p transcribe-cli --test serve -- --ignored

use serde_json::{json, Value as Json};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Served {
    child: Child,
    jobs: ChildStdin,
    events: BufReader<ChildStdout>,
}

impl Served {
    fn start() -> Served {
        let mut command = Command::new(env!("CARGO_BIN_EXE_transcribe"));
        let command = command.args(["serve", "--device", "cpu"]);
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let (jobs, events) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        let mut served = Served { child, jobs, events };
        assert_eq!(served.next(), json!({"event": "ready", "device": "cpu"}));
        served
    }

    fn next(&mut self) -> Json {
        let mut line = String::new();
        self.events.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("{line:?}: {e}"))
    }

    /// The events of a job, up to the one of the memory.
    fn job(&mut self, line: &str) -> Vec<Json> {
        writeln!(self.jobs, "{line}").unwrap();
        let mut all = Vec::new();
        loop {
            let event = self.next();
            if event["event"] == "memory" {
                assert_eq!(event["devices"][0]["id"], "cpu");
                return all;
            }
            all.push(event);
        }
    }

    fn fails(&mut self, line: &str, id: Json, why: &str) {
        let events = self.job(line);
        let last = events.last().unwrap();
        assert_eq!((&last["event"], &last["id"]), (&json!("error"), &id), "{last}");
        assert!(last["message"].as_str().unwrap().contains(why), "{last}");
    }

    fn end(mut self) {
        drop(self.jobs);
        assert_eq!(self.events.read_line(&mut String::new()).unwrap(), 0);
        assert!(self.child.wait().unwrap().success());
    }
}

#[test]
fn errors_do_not_stop_it() {
    let mut served = Served::start();
    served.fails("hola", Json::Null, "JSON");
    served.fails(r#"{"id": 1, "model": "/no", "audio": "a.wav", "idioma": "es"}"#, json!(1), "idioma");
    served.fails(r#"{"id": 2, "model": "/no"}"#, json!(2), "falta audio");
    served.fails(r#"{"id": 3, "model": "/no", "audio": 7}"#, json!(3), "audio 7");
    served.fails(r#"{"id": 4, "model": "/no", "audio": "a.wav"}"#, json!(4), "/no");
    served.end();
}

#[test]
#[ignore = "needs a model and a recording"]
fn transcribes_twice_with_the_same_weights() {
    let given = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let (model, audio) = (given("TRANSCRIBE_TEST_MODEL"), given("TRANSCRIBE_TEST_AUDIO"));
    let mut list = Command::new(env!("CARGO_BIN_EXE_transcribe"));
    let list = list.arg("list").arg(Path::new(&model).parent().unwrap()).output().unwrap();
    let list: Json = serde_json::from_slice(&list.stdout).unwrap();
    let listed = list["models"].as_array().unwrap().iter().find(|m| m["path"] == model && m["task"] == "asr");
    assert_eq!(listed.expect("it is not in the list")["fields"][0]["name"], "audio");

    let job = |id: u32, audio: &str| json!({"id": id, "model": model, "audio": audio}).to_string();
    let mut served = Served::start();
    let first = served.job(&job(1, &audio));
    assert_eq!(first.len(), 2, "{first:?}");
    assert_eq!((&first[0]["event"], &first[1]["event"]), (&json!("loading"), &json!("done")));
    assert!(!first[1]["result"]["text"].as_str().unwrap().is_empty());
    served.fails(&job(2, "/no.wav"), json!(2), "/no.wav");
    served.fails(&json!({"id": 3, "model": model, "audio": audio, "task": "vad"}).to_string(), json!(3), "vad");
    let again = served.job(&job(4, &audio));
    assert_eq!(again.len(), 1, "the weights were read again: {again:?}");
    assert_eq!((&again[0]["id"], &again[0]["result"]), (&json!(4), &first[1]["result"]));
    served.end();
}
