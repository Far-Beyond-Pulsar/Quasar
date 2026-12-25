//! Sound that is made as it is heard.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use quasar_audio::{BLOCK, Live, Mixer, Placed, Sound, Start, Voice, VoiceControl};

/// Counts up, so that what is heard says when it was made.
struct Counter {
    at: usize,
    filled: Arc<AtomicUsize>,
    passed: Arc<AtomicUsize>,
}

impl Live for Counter {
    fn fill(&mut self, out: &mut [f32]) {
        for out in &mut *out {
            *out = self.at as f32 / 1.0e6;
            self.at += 1;
        }
        self.filled.fetch_add(out.len(), Ordering::Relaxed);
    }

    fn pass(&mut self, frames: usize) {
        self.at += frames;
        self.passed.fetch_add(frames, Ordering::Relaxed);
    }
}

/// The left ear of the next `blocks`.
fn listen(mixer: &mut Mixer, blocks: usize) -> Vec<f32> {
    (0..blocks)
        .flat_map(|_| mixer.block()[0].to_vec())
        .collect()
}

#[test]
fn a_live_sound_is_asked_for_each_sample_once_at_its_own_speed() {
    let (mut mixer, handle) = Mixer::new(8);
    let [filled, passed] = [0; 2].map(|_| Arc::new(AtomicUsize::new(0)));
    let source = Counter {
        at: 0,
        filled: Arc::clone(&filled),
        passed: Arc::clone(&passed),
    };
    // Its pitch is not its own to change.
    let control = VoiceControl::new(Placed::centred(1.0), 2.0, 1.0);
    let sound = Sound::live(source);
    assert!(handle.play(Voice::new(Arc::clone(&control), sound, Start::default())));
    let heard = listen(&mut mixer, 20);
    assert_eq!(filled.load(Ordering::Relaxed), 20 * BLOCK);
    let steps = heard[4 * BLOCK..].windows(2).map(|pair| pair[1] - pair[0]);
    let gain = heard[10 * BLOCK] / (10 * BLOCK) as f32;
    assert!(gain > 0.0);
    for step in steps {
        assert!((step - gain).abs() < 0.2 * gain, "{step} not {gain}");
    }

    // Too quiet to be heard, it goes on all the same.
    control.place(Placed::centred(0.0));
    listen(&mut mixer, 40);
    let (filled, passed) = (
        filled.load(Ordering::Relaxed),
        passed.load(Ordering::Relaxed),
    );
    assert_eq!(filled + passed, 60 * BLOCK);
    assert!(passed > 30 * BLOCK, "{passed}");
    assert!(!control.is_finished());
    control.stop(0.0);
    listen(&mut mixer, 8);
    assert!(control.is_finished());
}
