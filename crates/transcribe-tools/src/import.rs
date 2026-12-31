//! transcribe-import: a Whisper folder from Hugging Face to a GGUF.
//!
//! Usage: transcribe-import MODEL_DIR OUT.gguf [--name NAME] [--f16]

use clap::Parser;
use std::path::PathBuf;
use transcribe_models::import::WhisperFolder;

#[derive(Parser)]
#[command(about = "Converts a Whisper model in the format of Hugging Face to GGUF")]
struct Cli {
    /// Folder with the weights, `config.json` and the tokenizer.
    model: PathBuf,
    output: PathBuf,
    /// Name to show (default: the folder's).
    #[arg(long)]
    name: Option<String>,
    /// F16 matrices instead of Q8_0, to quantize them with `transcribe-quantize`.
    #[arg(long)]
    f16: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let dir = cli.model.canonicalize()?;
    let name = cli.name.or_else(|| Some(dir.file_name()?.to_string_lossy().into_owned())).unwrap_or_default();
    WhisperFolder::open(&dir, !cli.f16)?.convert(&cli.output, &name, &mut |_| true)?;
    println!("{}: {:.1} MB", cli.output.display(), cli.output.metadata()?.len() as f64 / 1e6);
    Ok(())
}
