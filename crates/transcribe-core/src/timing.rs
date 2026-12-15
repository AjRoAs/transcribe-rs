//! Per-run stage timings (`transcribe_timings`): time spent in the audio
//! front end and in the encoder, accumulated on the thread that runs the
//! model. Whatever else a run takes is decoding.
//!
//! The front ends record themselves ([`mel`] inside `MelFrontend` and the
//! Kaldi fbank), each family wraps its encoder call in [`encode`]. An
//! encoder wrapper that also computes the mel does not count it twice: the
//! front-end time measured inside it is subtracted. On a GPU backend the
//! encoder's work may still be queued when [`encode`] returns, so part of it
//! lands in decoding.

use std::cell::Cell;
use std::time::Instant;

thread_local! {
    static MEL: Cell<f64> = const { Cell::new(0.0) };
    static ENCODE: Cell<f64> = const { Cell::new(0.0) };
}

/// Zero the accumulators (start of a run).
pub fn reset() {
    MEL.with(|c| c.set(0.0));
    ENCODE.with(|c| c.set(0.0));
}

/// Seconds spent in the front end and in the encoder since [`reset`].
pub fn stages() -> (f64, f64) {
    (MEL.with(Cell::get), ENCODE.with(Cell::get))
}

/// Run `f` as front-end work.
pub fn mel<T>(f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    let dt = t.elapsed().as_secs_f64();
    MEL.with(|c| c.set(c.get() + dt));
    out
}

/// Run `f` as encoder work (front-end time inside it excluded).
pub fn encode<T>(f: impl FnOnce() -> T) -> T {
    let mel0 = MEL.with(Cell::get);
    let t = Instant::now();
    let out = f();
    let dt = t.elapsed().as_secs_f64() - (MEL.with(Cell::get) - mel0);
    ENCODE.with(|c| c.set(c.get() + dt.max(0.0)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_front_end_is_not_counted_twice() {
        reset();
        let sleep = |ms| std::thread::sleep(std::time::Duration::from_millis(ms));
        encode(|| {
            mel(|| sleep(30));
            sleep(20);
        });
        let (m, e) = stages();
        assert!((0.03..0.06).contains(&m), "mel {m}");
        assert!((0.02..0.045).contains(&e), "encode {e}");
        reset();
        assert_eq!(stages(), (0.0, 0.0));
    }
}
