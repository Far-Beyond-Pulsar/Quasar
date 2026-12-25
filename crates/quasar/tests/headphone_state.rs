//! What the headphone filters keep from block to block does not outlast what
//! went in, and a sound that is widened while it plays does not click.

use std::f32::consts::TAU;
use std::io::Cursor;
use std::sync::Arc;

use quasar_audio::{
    BLOCK, Live, Mixer, Placed, RATE, Sound, SoundReader, Stage, Start, StreamStep, Voice,
    VoiceControl, stream,
};

/// A tone that has one broken sample, in its first block.
struct Tone {
    at: u32,
    broken: bool,
}

impl Live for Tone {
    fn pass(&mut self, frames: usize) {
        self.at += frames as u32;
    }

    fn fill(&mut self, out: &mut [f32]) {
        for out in out.iter_mut() {
            *out = (self.at as f32 * 4_000.0 * TAU / RATE as f32).sin() * 0.2;
            self.at += 1;
        }
        if std::mem::take(&mut self.broken) {
            out[10] = f32::NAN;
        }
    }
}

fn play(broken: bool) -> (Mixer, Arc<VoiceControl>) {
    let (mut mixer, handle) = Mixer::new(4);
    handle.set_stage(Stage::Headphones);
    for _ in 0..8 {
        mixer.block();
    }
    let to = [1.0, 0.0, 0.0];
    let control = VoiceControl::new(Placed { level: 1.0, to }, 1.0, 1.0);
    let sound = Sound::live(Tone { at: 0, broken });
    let voice = Voice::new(Arc::clone(&control), sound, Start::default());
    assert!(handle.play(voice));
    (mixer, control)
}

#[test]
fn a_broken_sample_does_not_silence_the_sound_for_good() {
    let (mut mixer, _control) = play(true);
    for _ in 0..16 {
        mixer.block();
    }
    let [left, right] = mixer.block();
    let peak = left.iter().chain(right).fold(0.0f32, |p, s| p.max(s.abs()));
    assert!(peak > 0.02, "{peak}");
}

/// A float WAV file of a first order field: a tone all around, with one broken
/// sample near the start. A [`Clip`](quasar_audio::Clip) keeps whole numbers, so
/// only a stream can bring one.
fn broken_field() -> Vec<u8> {
    let frames = 64 * BLOCK as u32;
    let bytes = frames * 16;
    let mut file = Vec::new();
    file.extend(b"RIFF");
    file.extend((36 + bytes).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    file.extend(3u16.to_le_bytes());
    file.extend(4u16.to_le_bytes());
    file.extend(RATE.to_le_bytes());
    file.extend((RATE * 16).to_le_bytes());
    file.extend(16u16.to_le_bytes());
    file.extend(32u16.to_le_bytes());
    file.extend(b"data");
    file.extend(bytes.to_le_bytes());
    for frame in 0..frames {
        let tone = (frame as f32 * 4_000.0 * TAU / RATE as f32).sin() * 0.2;
        let all = if frame == 10 { f32::NAN } else { tone };
        for sample in [all, 0.0, 0.0, 0.0] {
            file.extend(sample.to_le_bytes());
        }
    }
    file
}

#[test]
fn a_broken_sample_does_not_silence_a_sound_field_for_good() {
    let (mut mixer, handle) = Mixer::new(4);
    handle.set_stage(Stage::Headphones);
    for _ in 0..8 {
        mixer.block();
    }
    let file = broken_field();
    let (reader, mut feeder) = stream(false, move || {
        SoundReader::open(Cursor::new(file.clone()), Some("wav"))
    });
    feeder.feed().expect("it is in memory");
    let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
    let voice = Voice::ambisonic(control, Sound::Stream(reader), Start::default());
    assert!(handle.play(voice.expect("first order")));
    for _ in 0..16 {
        while feeder.feed().expect("it is in memory") == StreamStep::Fed {}
        mixer.block();
    }
    let [left, right] = mixer.block();
    let peak = left.iter().chain(right).fold(0.0f32, |p, s| p.max(s.abs()));
    assert!(peak > 0.02, "{peak}");
}

#[test]
fn widening_while_it_plays_does_not_click() {
    let (mut mixer, control) = play(false);
    let mut run = |spread: &dyn Fn(usize) -> f32| -> f32 {
        let (mut last, mut most) = ([None::<f32>; 2], 0.0f32);
        for block in 0..64 {
            control.set_spread(spread(block));
            for (ear, samples) in mixer.block().into_iter().enumerate() {
                for &sample in samples {
                    if block >= 8
                        && let Some(before) = last[ear]
                    {
                        most = most.max((sample - before).abs());
                    }
                    last[ear] = Some(sample);
                }
            }
        }
        most
    };
    let held = run(&|_| 0.0).max(run(&|_| 1.0));
    let changed = run(&|block| if block % 3 == 0 { 1.0 } else { 0.0 });
    assert!(changed < held * 1.25, "{changed} against {held}");
}
