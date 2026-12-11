//! Audio loading: any format symphonia understands (wav/mp3/ogg/flac/aac/
//! m4a/...) decoded to mono f32 at the target sample rate, plus resampling.
//! transcribe.cpp's CLI reads WAV via its own wav.h and shells out to
//! ffmpeg for the rest; here symphonia covers both in pure Rust.

use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("decode: {0}")]
    Decode(#[from] SymphoniaError),
    #[error("unsupported format: {0}")]
    Unsupported(String),
}

/// Decoded audio: mono f32 samples at `sample_rate`.
#[derive(Debug, Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    /// Load + decode + resample to 16 kHz mono (the STT standard rate).
    pub fn load_16k_mono(path: &Path) -> Result<Audio, AudioError> {
        let audio = Audio::load(path)?;
        Ok(Audio {
            samples: resample(&audio.samples, audio.sample_rate, 16000),
            sample_rate: 16000,
        })
    }

    /// Decode to mono f32 at the file's native rate.
    pub fn load(path: &Path) -> Result<Audio, AudioError> {
        let file = std::fs::File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_string();
        let mut hint = Hint::new();
        if !ext.is_empty() {
            hint.with_extension(&ext);
        }

        let probe = symphonia::default::get_probe()
            .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())?;
        let mut format = probe.format;

        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| AudioError::Unsupported("no decodable track".into()))?;
        let track_id = track.id;
        let codec_params = track.codec_params.clone();
        let sample_rate = codec_params.sample_rate.unwrap_or(16000);
        let n_channels = codec_params.channels.map(|c| c.count()).unwrap_or(1);

        let mut decoder = symphonia::default::get_codecs()
            .make(&codec_params, &DecoderOptions::default())?;

        let mut samples: Vec<f32> = Vec::new();
        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::ResetRequired) => {
                    decoder = symphonia::default::get_codecs()
                        .make(&codec_params, &DecoderOptions::default())?;
                    continue;
                }
                Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            };
            if packet.track_id() != track_id {
                continue;
            }
            match decoder.decode(&packet) {
                Ok(decoded) => {
                    let mut buf =
                        SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
                    buf.copy_interleaved_ref(decoded);
                    let frames = buf.samples();
                    // Downmix to mono by averaging channels.
                    if n_channels <= 1 {
                        samples.extend_from_slice(frames);
                    } else {
                        for chunk in frames.chunks(n_channels) {
                            samples.push(chunk.iter().sum::<f32>() / n_channels as f32);
                        }
                    }
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => return Err(e.into()),
            }
        }

        Ok(Audio { samples, sample_rate })
    }
}

/// Resample with linear interpolation (adequate for 16 kHz STT frontends).
pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let n_out = ((samples.len() as f64) / ratio).ceil() as usize;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let pos = i as f64 * ratio;
        let idx = pos as usize;
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx.min(samples.len() - 1)];
        let b = samples[(idx + 1).min(samples.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_identity() {
        let s = vec![1.0f32, 2.0, 3.0];
        assert_eq!(resample(&s, 16000, 16000), s);
    }

    #[test]
    fn resample_upsample_length() {
        let s = vec![0.0f32; 160];
        let r = resample(&s, 16000, 32000);
        assert!(r.len() >= 320);
    }
}