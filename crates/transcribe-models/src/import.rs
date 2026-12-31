//! Imports Whisper checkpoints as Hugging Face `transformers` saves them. forja opens the weights
//! (safetensors in one file or several, PyTorch, bitsandbytes) and quantizes them; what is here is
//! what it cannot know: the names of the tensors and the configuration that goes in the GGUF.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use forja::DType;
use forja::io::gguf::{self, Value};
use forja::io::{Recipe, Remap, Weights};
use serde_json::Value as Json;
use transcribe_core::session::SessionError;

/// Patterns of transformers' tensor names and what they become, applied in order.
const NAMES: &[(&str, &str)] = &[
    (r"^(model\.)?encoder\.", "enc."),
    (r"^(model\.)?decoder\.", "dec."),
    (r"\.layers\.", ".blocks."),
    (r"\.encoder_attn_layer_norm\.", ".norm_cross."),
    (r"^enc(.*)\.self_attn_layer_norm\.", "enc${1}.norm_attn."),
    (r"\.self_attn_layer_norm\.", ".norm_self."),
    (r"\.final_layer_norm\.", ".norm_ffn."),
    (r"\.layer_norm\.", ".final_norm."),
    (r"^enc(.*)\.self_attn\.", "enc${1}.attn."),
    (r"\.encoder_attn\.", ".cross_attn."),
    (r"\.(q|k|v|out)_proj\.", ".${1}."),
    (r"\.(fc1|fc2)\.", ".ffn.${1}."),
    (r"\.conv1\.", ".conv.0."),
    (r"\.conv2\.", ".conv.1."),
    (r"\.embed_positions\.", ".pos_emb."),
    (r"\.embed_tokens\.", ".token_embd."),
];

/// The matrices that are quantized; the rest is stored as F32, as in the published models.
const MATRICES: &str = r"(\.(q|k|v|out|fc1|fc2)|token_embd)\.weight$";

fn bad(why: impl std::fmt::Display) -> SessionError {
    SessionError::Other(why.to_string())
}

fn json(path: &Path) -> Result<Json, SessionError> {
    let text = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&text).map_err(|e| bad(format!("{}: {e}", path.display())))
}

/// A folder with a Whisper model as Hugging Face serves it. Opening it reads no weights.
pub struct WhisperFolder {
    dir: PathBuf,
    config: Json,
    weights: Weights,
}

impl WhisperFolder {
    /// Whether `dir` looks like one: a cheap look at its `config.json`.
    pub fn is_one(dir: &Path) -> bool {
        !dir.join("adapter_config.json").exists()
            && json(&dir.join("config.json")).is_ok_and(|c| {
                let archs = c["architectures"].as_array();
                archs.is_some_and(|a| a.iter().any(|n| n == "WhisperForConditionalGeneration"))
            })
    }

    /// `quantized` stores the matrices as Q8_0; otherwise they are F16, to be quantized later.
    pub fn open(dir: &Path, quantized: bool) -> Result<Self, SessionError> {
        let config = json(&dir.join("config.json"))?;
        if config["tie_word_embeddings"] == false || config["scale_embedding"] == true {
            return Err(bad("untied or scaled embeddings are not supported"));
        }
        let open = || -> forja::Result<Weights> {
            let mut names = Remap::new().exclude(r"^proj_out\.")?;
            for (from, to) in NAMES {
                names = names.rename(from, to)?;
            }
            let matrices = if quantized { DType::Q8_0 } else { DType::F16 };
            let recipe = Recipe::new().float(DType::F32)?.rule(MATRICES, matrices)?;
            Weights::open(dir)?.remap(names).map(|w| w.recipe(recipe))
        };
        let weights = open().map_err(bad)?;
        let folder = WhisperFolder { dir: dir.to_path_buf(), config, weights };
        folder.check_names()?;
        Ok(folder)
    }

    /// The bytes its weights take once converted.
    pub fn size(&self) -> u64 {
        self.weights.names().filter_map(|n| self.weights.bytes(n)).map(|b| b as u64).sum()
    }

    /// The languages it transcribes.
    pub fn languages(&self) -> Result<Vec<String>, SessionError> {
        Ok(Vocabulary::read(&self.dir, self.number("vocab_size")?)?.languages)
    }

    fn number(&self, key: &str) -> Result<u32, SessionError> {
        let n = self.config[key].as_u64().and_then(|n| u32::try_from(n).ok());
        n.ok_or_else(|| bad(format!("config.json has no {key}")))
    }

    /// Every tensor of the model is there and no other.
    fn check_names(&self) -> Result<(), SessionError> {
        let mut wanted = BTreeSet::new();
        let mut layer = |name: String, bias: bool| {
            if bias {
                wanted.insert(format!("{name}.bias"));
            }
            wanted.insert(format!("{name}.weight"));
        };
        let sides: [(&str, &str, &[&str], &[&str]); 2] = [
            ("enc", "encoder_layers", &["attn"], &["norm_attn", "norm_ffn"]),
            ("dec", "decoder_layers", &["self_attn", "cross_attn"], &["norm_self", "norm_cross", "norm_ffn"]),
        ];
        for (side, layers, attentions, norms) in sides {
            layer(format!("{side}.pos_emb"), false);
            layer(format!("{side}.final_norm"), true);
            for i in 0..self.number(layers)? {
                for a in attentions {
                    for part in ["q", "k", "v", "out"] {
                        layer(format!("{side}.blocks.{i}.{a}.{part}"), part != "k");
                    }
                }
                for part in norms.iter().chain(&["ffn.fc1", "ffn.fc2"]) {
                    layer(format!("{side}.blocks.{i}.{part}"), true);
                }
            }
        }
        layer("enc.conv.0".into(), true);
        layer("enc.conv.1".into(), true);
        layer("dec.token_embd".into(), false);
        let found: BTreeSet<String> = self.weights.names().map(String::from).collect();
        match wanted.symmetric_difference(&found).next() {
            Some(name) if wanted.contains(name) => Err(bad(format!("the weights have no {name}"))),
            Some(name) => Err(bad(format!("{name}: not a tensor of Whisper"))),
            None => Ok(()),
        }
    }

    /// Writes the model to `out`, which stays as it was if anything fails. `go_on` is told the bytes
    /// read, out of [`Self::size`], and stops the conversion with `false`: then the result is `false` too.
    // shortcut: every converted tensor is in memory until the end (1.6 GB for large-v3); write them one by one when
    // forja's `Weights::save` takes metadata.
    pub fn convert(&self, out: &Path, name: &str, go_on: &mut dyn FnMut(u64) -> bool) -> Result<bool, SessionError> {
        let metadata = self.metadata(name)?;
        let (mut tensors, mut read) = (BTreeMap::new(), 0);
        for name in self.weights.names() {
            if !go_on(read) {
                return Ok(false);
            }
            read += self.weights.bytes(name).unwrap_or(0) as u64;
            tensors.insert(name.to_string(), self.weights.tensor(name).map_err(bad)?);
        }
        gguf::save(out, &metadata, &tensors).map_err(bad)?;
        Ok(true)
    }

    fn metadata(&self, name: &str) -> Result<BTreeMap<String, Value>, SessionError> {
        // Older checkpoints have no generation_config.json and keep these lists in config.json.
        let path = self.dir.join("generation_config.json");
        let generation = if path.exists() { json(&path)? } else { Json::Null };
        let vocabulary = Vocabulary::read(&self.dir, self.number("vocab_size")?)?;
        let multilingual = vocabulary.languages.len() > 1;
        let text = |s: &str| Value::String(s.into());
        let list = |v: &[String]| Value::Array(v.iter().map(|s| text(s)).collect());

        let mut m: BTreeMap<String, Value> = BTreeMap::new();
        let mut set = |key: &str, value: Value| {
            m.insert(key.into(), value);
        };
        set("general.architecture", text("whisper"));
        set("general.name", text(name));
        set("general.basename", text("whisper"));
        set("general.languages", list(&vocabulary.languages));
        // As llama.cpp numbers them.
        let quantized = self.weights.info("dec.token_embd.weight").and_then(|i| i.loads) == Some(DType::Q8_0.into());
        set("general.file_type", Value::U32(if quantized { 7 } else { 1 }));
        set("stt.variant", text(&name.to_lowercase().replace(' ', "-")));
        set("stt.capability.lang_detect", Value::Bool(multilingual));
        set("stt.capability.translate", Value::Bool(multilingual));
        set("stt.capability.timestamps", Value::Bool(true));

        for (side, positions) in [("encoder", "source"), ("decoder", "target")] {
            let mut number = |key: &str, from: &str| -> Result<(), SessionError> {
                set(&format!("stt.whisper.{side}.{key}"), Value::U32(self.number(from)?));
                Ok(())
            };
            number("n_layers", &format!("{side}_layers"))?;
            number("d_model", "d_model")?;
            number("n_heads", &format!("{side}_attention_heads"))?;
            number("ffn_dim", &format!("{side}_ffn_dim"))?;
            let positions = format!("max_{positions}_positions");
            number(&positions, &positions)?;
            let activation = self.config["activation_function"].as_str().unwrap_or("gelu");
            set(&format!("stt.whisper.{side}.activation"), text(activation));
        }
        let mels = self.number("num_mel_bins")?;
        set("stt.whisper.encoder.num_mel_bins", Value::U32(mels));
        set("stt.whisper.decoder.vocab_size", Value::U32(self.number("vocab_size")?));
        set("stt.whisper.decoder.tie_word_embeddings", Value::Bool(true));
        set("stt.whisper.decoder.scale_embedding", Value::Bool(false));
        for (key, token) in [
            ("stt.whisper.decoder_start_token_id", "<|startoftranscript|>"),
            ("stt.whisper.sot_token_id", "<|startoftranscript|>"),
            ("stt.whisper.no_timestamps_token_id", NO_TIMESTAMPS),
            ("stt.whisper.transcribe_token_id", "<|transcribe|>"),
            ("stt.whisper.translate_token_id", "<|translate|>"),
            ("stt.whisper.prev_sot_token_id", "<|startofprev|>"),
            ("tokenizer.ggml.bos_token_id", "<|endoftext|>"),
            ("tokenizer.ggml.eos_token_id", "<|endoftext|>"),
            ("tokenizer.ggml.padding_token_id", "<|endoftext|>"),
        ] {
            set(key, Value::U32(vocabulary.id(token)?));
        }
        for key in ["suppress_tokens", "begin_suppress_tokens"] {
            let ids = [&generation, &self.config].into_iter().find_map(|c| c[key].as_array());
            // Lists may hold -1, which means none.
            let ids: Vec<Value> = ids.into_iter().flatten().filter_map(Json::as_u64).map(|i| Value::I32(i as i32)).collect();
            if !ids.is_empty() {
                set(&format!("stt.whisper.{key}"), Value::Array(ids));
            }
        }

        // Whisper's feature extractor, the same for every size but for the mel count.
        for (key, value) in [
            ("num_mels", mels), ("sample_rate", 16000), ("n_fft", 400), ("win_length", 400),
            ("hop_length", 160), ("chunk_length", 30), ("n_samples", 480_000), ("nb_max_frames", 3000),
        ] {
            set(&format!("stt.frontend.{key}"), Value::U32(value));
        }
        for (key, value) in [
            ("type", "mel"), ("window", "hann_periodic"), ("normalize", "whisper_logmel"),
            ("pad_mode", "reflect"), ("mel_norm", "slaney"),
        ] {
            set(&format!("stt.frontend.{key}"), text(value));
        }
        set("stt.frontend.center", Value::Bool(true));
        set("stt.frontend.f_min", Value::F32(0.0));
        set("stt.frontend.f_max", Value::F32(8000.0));

        set("tokenizer.ggml.model", text("gpt2"));
        set("tokenizer.ggml.pre", text("gpt2"));
        set("tokenizer.ggml.add_bos_token", Value::Bool(false));
        set("tokenizer.ggml.token_type", Value::Array(vec![Value::I32(1); vocabulary.tokens.len()]));
        set("tokenizer.ggml.tokens", list(&vocabulary.tokens));
        set("tokenizer.ggml.merges", list(&vocabulary.merges));
        Ok(m)
    }
}

const NO_TIMESTAMPS: &str = "<|notimestamps|>";

struct Vocabulary {
    tokens: Vec<String>,
    merges: Vec<String>,
    languages: Vec<String>,
}

impl Vocabulary {
    /// From `tokenizer.json`, or from the files of the older tokenizers.
    fn read(dir: &Path, size: u32) -> Result<Self, SessionError> {
        let mut ids: HashMap<String, usize> = HashMap::new();
        let mut add = |vocab: &Json| {
            let entries = vocab.as_object().into_iter().flatten();
            ids.extend(entries.filter_map(|(t, i)| Some((t.clone(), i.as_u64()? as usize))));
        };
        let merges: Vec<String>;
        if dir.join("tokenizer.json").exists() {
            let t = json(&dir.join("tokenizer.json"))?;
            add(&t["model"]["vocab"]);
            let pair = |m: &Json| match m {
                Json::Array(two) => Some(format!("{} {}", two.first()?.as_str()?, two.get(1)?.as_str()?)),
                m => m.as_str().map(String::from),
            };
            merges = t["model"]["merges"].as_array().into_iter().flatten().filter_map(pair).collect();
            for token in t["added_tokens"].as_array().into_iter().flatten() {
                if let (Some(text), Some(id)) = (token["content"].as_str(), token["id"].as_u64()) {
                    ids.insert(text.into(), id as usize);
                }
            }
        } else {
            add(&json(&dir.join("vocab.json"))?);
            if dir.join("added_tokens.json").exists() {
                add(&json(&dir.join("added_tokens.json"))?);
            }
            let text = std::fs::read_to_string(dir.join("merges.txt")).map_err(|e| bad(format!("merges.txt: {e}")))?;
            merges = text.lines().filter(|l| !l.starts_with("#version") && !l.is_empty()).map(String::from).collect();
        }
        if merges.is_empty() {
            return Err(bad("the tokenizer has no merges"));
        }
        let mut tokens: Vec<Option<String>> = vec![None; size as usize]; // Whisper has a token that is ""
        for (text, id) in ids {
            if let Some(slot) = tokens.get_mut(id) {
                *slot = Some(text);
            }
        }
        // Not every tokenizer lists the timestamps, which come last.
        if let Some(start) = tokens.iter().position(|t| t.as_deref() == Some(NO_TIMESTAMPS)) {
            for (i, slot) in tokens[start + 1..].iter_mut().enumerate() {
                slot.get_or_insert_with(|| format!("<|{:.2}|>", i as f32 * 0.02));
            }
        }
        if let Some(i) = tokens.iter().position(Option::is_none) {
            return Err(bad(format!("the tokenizer has no token {i}")));
        }
        let mut v = Vocabulary { tokens: tokens.into_iter().flatten().collect(), merges, languages: vec!["en".into()] };
        // The English models have one token less, and languages they do not know.
        if size >= 51865 {
            let (from, to) = (v.id("<|startoftranscript|>")? as usize + 1, v.id("<|translate|>")? as usize);
            let known = v.tokens.get(from..to).unwrap_or_default().iter();
            v.languages = known.filter_map(|t| Some(t.strip_prefix("<|")?.strip_suffix("|>")?.to_string())).collect();
            v.languages.sort();
        }
        Ok(v)
    }

    fn id(&self, token: &str) -> Result<u32, SessionError> {
        let at = self.tokens.iter().position(|t| t == token);
        at.map(|i| i as u32).ok_or_else(|| bad(format!("the tokenizer has no {token}")))
    }
}

/// Writes a tiny English Whisper as Hugging Face would, its weights (zeros) in two files. For tests.
#[doc(hidden)]
pub fn write_example(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    for (side, positions, attentions) in [("encoder", 1500, &["self_attn"][..]), ("decoder", 8, &["self_attn", "encoder_attn"])] {
        let mut add = |name: &str, shape: &[usize]| shapes.push((format!("model.{side}.{name}"), shape.to_vec()));
        add("embed_positions.weight", &[positions, 64]);
        let mut norms = vec!["layer_norm".to_string(), "layers.0.final_layer_norm".into()];
        for a in attentions {
            norms.push(format!("layers.0.{a}_layer_norm"));
            for part in ["q", "k", "v", "out"] {
                add(&format!("layers.0.{a}.{part}_proj.weight"), &[64, 64]);
                if part != "k" {
                    add(&format!("layers.0.{a}.{part}_proj.bias"), &[64]);
                }
            }
        }
        for name in norms.iter().map(String::as_str).chain(["layers.0.fc1", "layers.0.fc2"]) {
            if name.contains("fc") {
                add(&format!("{name}.weight"), &[64, 64]);
            } else {
                add(&format!("{name}.weight"), &[64]);
            }
            add(&format!("{name}.bias"), &[64]);
        }
    }
    for (i, inputs) in [(1, 80), (2, 64)] {
        shapes.push((format!("model.encoder.conv{i}.weight"), vec![64, inputs, 3]));
        shapes.push((format!("model.encoder.conv{i}.bias"), vec![64]));
    }
    shapes.push(("model.decoder.embed_tokens.weight".into(), vec![8, 64]));
    let mut index = serde_json::Map::new();
    for (part, shapes) in shapes.chunks(shapes.len().div_ceil(2)).enumerate() {
        let file = format!("model-{}-of-2.safetensors", part + 1);
        let (mut header, mut at) = (serde_json::Map::new(), 0);
        for (name, shape) in shapes {
            let end = at + 4 * shape.iter().product::<usize>();
            header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, end]}));
            index.insert(name.clone(), file.clone().into());
            at = end;
        }
        let header = Json::Object(header).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.resize(bytes.len() + at, 0);
        std::fs::write(dir.join(file), bytes)?;
    }
    let write = |name: &str, value: Json| std::fs::write(dir.join(name), value.to_string());
    write("model.safetensors.index.json", serde_json::json!({"weight_map": index}))?;
    write("config.json", serde_json::json!({
        "architectures": ["WhisperForConditionalGeneration"], "activation_function": "gelu", "d_model": 64, "vocab_size": 8,
        "num_mel_bins": 80, "max_source_positions": 1500, "max_target_positions": 8, "suppress_tokens": [-1],
        "encoder_layers": 1, "encoder_attention_heads": 2, "encoder_ffn_dim": 64,
        "decoder_layers": 1, "decoder_attention_heads": 2, "decoder_ffn_dim": 64,
    }))?;
    // The older tokenizer files, without the timestamp at the end.
    write("vocab.json", serde_json::json!({"a": 0}))?;
    write("added_tokens.json", serde_json::json!({
        "<|endoftext|>": 1, "<|startoftranscript|>": 2, "<|translate|>": 3, "<|transcribe|>": 4, "<|startofprev|>": 5, "<|notimestamps|>": 6,
    }))?;
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\na b\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_core::backend::BackendKind;
    use transcribe_core::gguf::{GgmlType, GgufFile};

    #[test]
    fn a_folder_of_hugging_face_becomes_a_model_that_loads() {
        let dir = std::env::temp_dir().join(format!("transcribe-import-{}", std::process::id()));
        write_example(&dir).unwrap();
        assert!(WhisperFolder::is_one(&dir));
        let folder = WhisperFolder::open(&dir, true).unwrap();
        let out = dir.join("out.gguf");
        assert!(!folder.convert(&out, "Example", &mut |_| false).unwrap() && !out.exists());
        let mut last = 0;
        assert!(folder.convert(&out, "Example", &mut |read| { last = read; true }).unwrap());
        assert!(last > 0 && last < folder.size());

        let gguf = GgufFile::open(&out).unwrap();
        let dtype = |name: &str| gguf.tensor(name).unwrap().dtype;
        assert_eq!(dtype("dec.blocks.0.cross_attn.out.weight"), GgmlType::Q8_0);
        assert_eq!(dtype("dec.token_embd.weight"), GgmlType::Q8_0);
        assert_eq!(dtype("enc.blocks.0.norm_attn.weight"), GgmlType::F32);
        assert_eq!(dtype("enc.conv.1.weight"), GgmlType::F32);
        assert_eq!(gguf.get_string_array("general.languages").unwrap(), ["en"]);
        assert_eq!(gguf.get_string_array("tokenizer.ggml.tokens").unwrap()[7], "<|0.00|>");
        assert_eq!(gguf.get_u32("stt.whisper.transcribe_token_id"), Some(4));
        crate::load_model(&out, BackendKind::Cpu).unwrap();

        drop(gguf);
        std::fs::remove_file(dir.join("model-2-of-2.safetensors")).unwrap();
        assert!(WhisperFolder::open(&dir, true).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
