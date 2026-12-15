//! Incremental transcription with interim results, for any model.
//!
//! [`Streamer`] takes audio as it arrives and reports text in two parts:
//! *committed* (final, append-only) and *tentative* (the interim tail, which
//! may still change). Two modes:
//!
//! - **Native**: the model streams by itself ([`Session::native_stream`]):
//!   audio goes straight to it and its hypotheses are committed as they
//!   stabilize.
//! - **Windowed**: any offline model. The audio since the last cut is
//!   re-decoded every `step_secs`; words that two consecutive hypotheses
//!   agree on are committed (LocalAgreement-2). A pause (`silence_secs` of
//!   trailing silence) commits the whole hypothesis but keeps the audio as
//!   context for what follows: short isolated phrases decode badly. The
//!   window is cut after a long silence, or at its quietest point once it
//!   reaches `max_window_secs`.

use crate::session::{RunParams, Session, SessionError, StreamExt};

const SAMPLE_RATE: usize = 16_000;
/// Energy frame: 20 ms.
const FRAME: usize = 320;

#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Windowed mode: seconds of new audio between decodes.
    pub step_secs: f32,
    /// Windowed mode: longest window decoded at once.
    pub max_window_secs: f32,
    /// Windowed mode: trailing silence that commits the pending text.
    pub silence_secs: f32,
    /// Use the model's own streaming mode when it has one.
    pub native: bool,
    /// Optional family-specific streaming extension knobs.
    pub ext: Option<StreamExt>,
}

impl Default for StreamConfig {
    fn default() -> Self {
        StreamConfig { step_secs: 1.0, max_window_secs: 20.0, silence_secs: 0.6, native: true, ext: None }
    }
}

/// What changed after a call to [`Streamer::feed`] or [`Streamer::finish`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamUpdate {
    /// Text committed by this call (append it to what was committed before).
    pub committed: String,
    /// Current interim text after everything committed.
    pub tentative: String,
    /// Seconds of audio fed so far.
    pub audio_secs: f64,
    /// The speaker paused or the stream ended: nothing is left tentative.
    pub segment_end: bool,
}

pub struct Streamer {
    cfg: StreamConfig,
    params: RunParams,
    /// Audio since the last cut (windowed mode).
    buf: Vec<f32>,
    /// `buf.len()` at the last decode.
    decoded_len: usize,
    /// Units of the previous hypothesis of this segment.
    prev: Vec<String>,
    /// Units of this segment already committed.
    seg_committed: usize,
    /// Length of the speech in `buf` when a pause last committed it.
    flushed_speech: usize,
    committed: String,
    tentative: String,
    total_samples: usize,
    native_started: bool,
}

/// Split a hypothesis into agreement units: words, or characters for
/// scripts written without spaces.
fn units(text: &str) -> Vec<String> {
    let spaceless = text.chars().any(|c| matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x9FFF | 0x0E00..=0x0E7F));
    if spaceless {
        text.chars().filter(|c| !c.is_whitespace()).map(|c| c.to_string()).collect()
    } else {
        text.split_whitespace().map(str::to_string).collect()
    }
}

fn join(units: &[String]) -> String {
    if units.iter().all(|u| u.chars().count() == 1 && !u.is_ascii()) {
        units.concat()
    } else {
        units.join(" ")
    }
}

/// Units compare without case or punctuation: "Hello," agrees with "hello".
fn same(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>();
    norm(a) == norm(b)
}

fn frame_rms(x: &[f32]) -> Vec<f32> {
    x.chunks(FRAME).map(|f| (f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32).sqrt()).collect()
}

/// Silence threshold for a window: relative to its loudest frames, with an
/// absolute floor (about -52 dBFS).
fn silence_threshold(rms: &[f32]) -> f32 {
    let peak = rms.iter().copied().fold(0.0, f32::max);
    (peak * 0.08).max(0.0025)
}

/// How much of a new hypothesis [`Streamer::absorb`] commits.
#[derive(Clone, Copy)]
enum Commit {
    /// The prefix it shares with the previous hypothesis.
    Agreed,
    /// All but its last word.
    AllButLast,
    /// All of it.
    All,
}

impl Streamer {
    pub fn new(cfg: StreamConfig, params: RunParams) -> Self {
        Streamer {
            cfg,
            params,
            buf: Vec::new(),
            decoded_len: 0,
            prev: Vec::new(),
            seg_committed: 0,
            flushed_speech: 0,
            committed: String::new(),
            tentative: String::new(),
            total_samples: 0,
            native_started: false,
        }
    }

    /// Everything committed so far.
    pub fn committed_text(&self) -> &str {
        &self.committed
    }

    fn update(&self, committed: String, segment_end: bool) -> StreamUpdate {
        StreamUpdate {
            committed,
            tentative: self.tentative.clone(),
            audio_secs: self.total_samples as f64 / SAMPLE_RATE as f64,
            segment_end,
        }
    }

    /// Append `units` to the committed text; returns the appended text.
    fn commit(&mut self, new_units: &[String]) -> String {
        if new_units.is_empty() {
            return String::new();
        }
        let text = join(new_units);
        let glue = !self.committed.is_empty() && !(text.chars().count() == new_units.len() && !text.is_ascii());
        let delta = if glue { format!(" {text}") } else { text };
        self.committed.push_str(&delta);
        delta
    }

    /// Take a new hypothesis for the current segment and commit the part
    /// `commit` says.
    fn absorb(&mut self, hyp: &str, commit: Commit) -> String {
        let cur = units(hyp);
        let agreed = match commit {
            Commit::All => cur.len(),
            // An append-only stream can still extend its last word
            // ("a ca" -> "a cabo"): it stays tentative until the next one starts.
            Commit::AllButLast => cur.len().saturating_sub(1),
            Commit::Agreed => cur.iter().zip(&self.prev).take_while(|(a, b)| same(a, b)).count(),
        };
        let delta = if agreed > self.seg_committed {
            let d = self.commit(&cur[self.seg_committed..agreed]);
            self.seg_committed = agreed;
            d
        } else {
            String::new()
        };
        self.tentative = join(&cur[self.seg_committed.min(cur.len())..]);
        self.prev = cur;
        delta
    }

    fn end_segment(&mut self) {
        self.prev.clear();
        self.seg_committed = 0;
        self.tentative.clear();
        self.decoded_len = 0;
        self.flushed_speech = 0;
    }

    /// Feed 16 kHz mono audio. Returns an update when the text changed.
    pub fn feed(&mut self, session: &mut dyn Session, pcm: &[f32]) -> Result<Option<StreamUpdate>, SessionError> {
        self.total_samples += pcm.len();
        if self.cfg.native {
            if !self.native_started {
                if let Some(ext) = &self.cfg.ext {
                    session.configure_stream(ext)?;
                }
            }
            if let Some(ns) = session.native_stream() {
                if !self.native_started {
                    ns.begin(&self.params);
                }
                self.native_started = true;
                let append_only = ns.append_only();
                let Some(hyp) = ns.feed(pcm)? else { return Ok(None) };
                let before = self.tentative.clone();
                let delta = self.absorb(&hyp, if append_only { Commit::AllButLast } else { Commit::Agreed });
                return Ok((!delta.is_empty() || before != self.tentative).then(|| self.update(delta, false)));
            }
        }
        self.buf.extend_from_slice(pcm);
        let step = (self.cfg.step_secs * SAMPLE_RATE as f32) as usize;
        if self.buf.len() < self.decoded_len + step.max(FRAME) {
            return Ok(None);
        }
        let rms = frame_rms(&self.buf);
        let thr = silence_threshold(&rms);
        let quiet_tail = rms.iter().rev().take_while(|&&r| r < thr).count();
        if quiet_tail == rms.len() {
            // Nothing but silence: keep a short lead-in and wait.
            let keep = (SAMPLE_RATE * 3 / 10).min(self.buf.len());
            self.buf.drain(..self.buf.len() - keep);
            self.end_segment();
            return Ok(None);
        }
        let max_len = (self.cfg.max_window_secs * SAMPLE_RATE as f32) as usize;
        let pause = (self.cfg.silence_secs * SAMPLE_RATE as f32) as usize;
        let speech_len = self.buf.len() - quiet_tail * FRAME;
        self.decoded_len = self.buf.len();
        if quiet_tail * FRAME >= pause {
            // Paused: commit the whole hypothesis once, and drop the window
            // when the silence is long enough that context no longer helps.
            let delta = if speech_len != self.flushed_speech {
                let text = session.run(&self.buf, &self.params)?.text;
                self.flushed_speech = speech_len;
                Some(self.absorb(&text, Commit::All))
            } else {
                None
            };
            if quiet_tail * FRAME >= (3 * pause).max(2 * SAMPLE_RATE) || self.buf.len() >= max_len {
                let keep = (SAMPLE_RATE * 3 / 10).min(self.buf.len());
                self.buf.drain(..self.buf.len() - keep);
                self.end_segment();
            }
            return Ok(delta.map(|d| self.update(d, true)));
        }
        if self.buf.len() >= max_len {
            // Cut at the quietest frame of the second half of the window and
            // commit the first part, decoded on its own.
            let (lo, hi) = (rms.len() / 2, rms.len() * 19 / 20);
            let q = (lo..hi.max(lo + 1)).min_by(|&a, &b| rms[a].total_cmp(&rms[b])).unwrap_or(lo);
            let cut = (q * FRAME + FRAME / 2).min(self.buf.len());
            let text = session.run(&self.buf[..cut], &self.params)?.text;
            let first_units = units(&text).len();
            let delta = self.absorb(&text, Commit::All);
            // Units committed beyond the cut belong to the audio that stays.
            let carried = self.seg_committed.saturating_sub(first_units);
            self.buf.drain(..cut);
            self.end_segment();
            self.seg_committed = carried;
            return Ok(Some(self.update(delta, false)));
        }
        let text = session.run(&self.buf, &self.params)?.text;
        let before = self.tentative.clone();
        let delta = self.absorb(&text, Commit::Agreed);
        Ok((!delta.is_empty() || before != self.tentative).then(|| self.update(delta, false)))
    }

    /// End of audio: decode what is left and commit it.
    pub fn finish(&mut self, session: &mut dyn Session) -> Result<StreamUpdate, SessionError> {
        let text = if self.native_started {
            match session.native_stream() {
                Some(ns) => ns.flush()?.text,
                None => String::new(),
            }
        } else if self.buf.len() >= FRAME && {
            let rms = frame_rms(&self.buf);
            rms.iter().any(|&r| r >= silence_threshold(&rms))
        } {
            session.run(&self.buf, &self.params)?.text
        } else {
            // Trailing silence: what was tentative stands.
            join(&self.prev)
        };
        let delta = self.absorb(&text, Commit::All);
        self.buf.clear();
        self.end_segment();
        self.native_started = false;
        Ok(self.update(delta, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{StreamSession, Transcript};

    /// Offline "model": one word per 0.5 s of audio (0.45 s voiced, then a
    /// short gap); a word cut by the end of the window comes out garbled.
    struct Fake {
        words: Vec<&'static str>,
        runs: usize,
    }

    impl Session for Fake {
        fn arch(&self) -> &'static str {
            "fake"
        }
        fn run(&mut self, audio: &[f32], _p: &RunParams) -> Result<Transcript, SessionError> {
            self.runs += 1;
            // Each sample carries its word index in its amplitude.
            let tag = audio.iter().find(|a| a.abs() > 0.25).copied().unwrap_or(0.5);
            let first = ((tag.abs() - 0.5) * 1000.0).round() as usize;
            let voiced = audio.iter().filter(|a| a.abs() > 0.25).count();
            let n = voiced / 7200;
            let mut out: Vec<String> = (first..first + n).filter_map(|i| self.words.get(i)).map(|w| w.to_string()).collect();
            // A partial word at the end of the window is garbled.
            if voiced % 7200 >= 3600 {
                out.push(format!("x{}", audio.len()));
            }
            Ok(Transcript::new(out.join(" ")))
        }
    }

    fn tagged(word: usize, n: usize) -> Vec<f32> {
        (0..n).map(|i| if i % 8000 < 7200 { (0.5 + word as f32 / 1000.0) * if i % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 }).collect()
    }

    #[test]
    fn windowed_commits_agreed_prefix_and_keeps_tail_tentative() {
        let mut s = Fake { words: vec!["", "uno", "dos", "tres", "cuatro", "cinco"], runs: 0 };
        let mut st = Streamer::new(StreamConfig { step_secs: 0.5, ..Default::default() }, RunParams::default());
        let mut committed = String::new();
        let mut tentative_seen = false;
        // Words 1..=5, 0.5 s each, fed in 0.25 s chunks.
        for w in 1..=5 {
            for half in tagged(w, 8000).chunks(4000) {
                if let Some(u) = st.feed(&mut s, half).unwrap() {
                    committed.push_str(&u.committed);
                    tentative_seen |= !u.tentative.is_empty();
                    assert!(!u.segment_end);
                }
            }
        }
        // Committed text is a prefix of the truth and never includes garble.
        assert!("uno dos tres cuatro cinco".starts_with(&committed), "{committed:?}");
        assert!(committed.starts_with("uno dos"), "{committed:?}");
        assert!(tentative_seen);
        let u = st.finish(&mut s).unwrap();
        committed.push_str(&u.committed);
        assert!(u.segment_end && u.tentative.is_empty());
        assert_eq!(committed, "uno dos tres cuatro cinco");
        assert_eq!(st.committed_text(), committed);
    }

    #[test]
    fn pause_ends_the_segment_and_silence_is_not_decoded() {
        let mut s = Fake { words: vec!["", "uno", "dos", "tres"], runs: 0 };
        let mut st = Streamer::new(StreamConfig { step_secs: 0.5, silence_secs: 0.5, ..Default::default() }, RunParams::default());
        let mut out = Vec::new();
        for chunk in [tagged(1, 8000), tagged(2, 8000), vec![0.0; 8000], vec![0.0; 16000]] {
            if let Some(u) = st.feed(&mut s, &chunk).unwrap() {
                out.push(u);
            }
        }
        let text: String = out.iter().map(|u| u.committed.as_str()).collect();
        assert_eq!(text, "uno dos");
        assert!(out.last().unwrap().segment_end);
        let runs = s.runs;
        // More silence: no decodes, no updates, and the window is dropped.
        assert!(st.feed(&mut s, &vec![0.0; 32000]).unwrap().is_none());
        assert_eq!(s.runs, runs);
        assert!(st.buf.len() <= SAMPLE_RATE / 2);
        // A new segment glues with a space.
        st.feed(&mut s, &tagged(3, 8000)).unwrap();
        let u = st.finish(&mut s).unwrap();
        assert_eq!(u.committed, " tres");
    }

    #[test]
    fn short_pause_keeps_context_and_long_windows_are_cut() {
        let words: Vec<&'static str> = (0..64).map(|i| ["a", "b", "c", "d"][i % 4]).collect();
        let mut s = Fake { words: words.clone(), runs: 0 };
        let mut st = Streamer::new(StreamConfig { step_secs: 0.5, max_window_secs: 3.0, ..Default::default() }, RunParams::default());
        // A 0.7 s pause commits but does not drop the audio.
        st.feed(&mut s, &tagged(1, 8000)).unwrap();
        st.feed(&mut s, &tagged(2, 8000)).unwrap();
        let u = st.feed(&mut s, &vec![0.0; 11200]).unwrap().unwrap();
        assert!(u.segment_end && u.tentative.is_empty());
        assert_eq!(st.committed_text(), "b c");
        assert!(st.buf.len() > SAMPLE_RATE);
        // Continuous speech: the window never grows past its limit and the
        // committed text stays the true word sequence.
        for w in 3..=20 {
            st.feed(&mut s, &tagged(w, 8000)).unwrap();
            assert!(st.buf.len() <= 3 * SAMPLE_RATE + 8000);
        }
        st.finish(&mut s).unwrap();
        let want: Vec<&str> = words[1..=20].to_vec();
        assert_eq!(st.committed_text(), want.join(" "));
    }

    struct Native {
        hyps: Vec<&'static str>,
        i: usize,
        append_only: bool,
    }

    impl StreamSession for Native {
        fn feed(&mut self, _a: &[f32]) -> Result<Option<String>, SessionError> {
            self.i += 1;
            Ok(self.hyps.get(self.i - 1).map(|s| s.to_string()))
        }
        fn flush(&mut self) -> Result<Transcript, SessionError> {
            Ok(Transcript::new(self.hyps.last().unwrap().to_string()))
        }
        fn append_only(&self) -> bool {
            self.append_only
        }
    }

    impl Session for Native {
        fn arch(&self) -> &'static str {
            "native"
        }
        fn run(&mut self, _a: &[f32], _p: &RunParams) -> Result<Transcript, SessionError> {
            panic!("native streams must not be re-decoded")
        }
        fn native_stream(&mut self) -> Option<&mut dyn StreamSession> {
            Some(self)
        }
    }

    #[test]
    fn append_only_stream_keeps_a_word_split_across_chunks() {
        let hyps = vec!["se llevaron a ca", "se llevaron a cabo montajes", "se llevaron a cabo montajes parecidos"];
        let mut s = Native { hyps, i: 0, append_only: true };
        let mut st = Streamer::new(StreamConfig::default(), RunParams::default());
        for _ in 0..3 {
            st.feed(&mut s, &[0.0; 160]).unwrap();
        }
        st.finish(&mut s).unwrap();
        assert_eq!(st.committed_text(), "se llevaron a cabo montajes parecidos");
    }

    #[test]
    fn native_hypotheses_commit_by_agreement_or_at_once() {
        let hyps = vec!["hola", "hola mundo", "Hola, mundo cruel"];
        for append_only in [false, true] {
            let mut s = Native { hyps: hyps.clone(), i: 0, append_only };
            let mut st = Streamer::new(StreamConfig::default(), RunParams::default());
            let ups: Vec<StreamUpdate> = (0..3).filter_map(|_| st.feed(&mut s, &[0.0; 160]).unwrap()).collect();
            assert_eq!((ups[0].committed.as_str(), ups[0].tentative.as_str()), ("", "hola"));
            assert_eq!((ups[1].committed.as_str(), ups[1].tentative.as_str()), ("hola", "mundo"));
            assert_eq!((ups[2].committed.as_str(), ups[2].tentative.as_str()), (" mundo", "cruel"));
            let u = st.finish(&mut s).unwrap();
            assert!(st.committed_text().ends_with("cruel") && u.tentative.is_empty());
        }
    }

    #[test]
    fn spaceless_scripts_agree_per_character() {
        assert_eq!(units("こんにちは 世界").len(), 7);
        assert_eq!(join(&units("こんにちは")), "こんにちは");
        assert!(same("Hello,", "hello"));
    }
}
