//! Sounds that start later, to the sample: in some time, or after another.

use std::io::Cursor;
use std::sync::Arc;

use quasar_audio::{
    BLOCK, Clip, Feed, Mixer, MixerHandle, Placed, RATE, Sound, SoundReader, Start, StreamStep,
    Voice, VoiceControl, stream,
};

fn tone(frames: std::ops::Range<usize>) -> Vec<f32> {
    let turn = 300.0 / RATE as f32 * std::f32::consts::TAU;
    frames.map(|i| (i as f32 * turn).sin() * 0.5).collect()
}

fn clip(samples: &[f32]) -> Arc<Clip> {
    Arc::new(Clip::new(&[samples]))
}

fn control(pitch: f32) -> Arc<VoiceControl> {
    VoiceControl::new(Placed::centred(1.0), pitch, 1.0)
}

fn voice(control: &Arc<VoiceControl>, clip: &Arc<Clip>, from: f64) -> Voice {
    let start = Start {
        from,
        ..Start::default()
    };
    Voice::new(Arc::clone(control), Sound::Clip(Arc::clone(clip)), start)
}

/// The left ear of what `play` starts.
fn heard(blocks: usize, play: impl FnOnce(&MixerHandle)) -> Vec<f32> {
    let (mut mixer, handle) = Mixer::new(8);
    play(&handle);
    let blocks = (0..blocks).flat_map(|_| mixer.block()[0].to_vec());
    blocks.collect()
}

#[track_caller]
fn same(a: &[f32], b: &[f32], within: f32) {
    let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    let (at, off) = off
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or_default();
    assert!(off <= within, "{off} off at {at}");
}

fn seconds(frames: usize) -> f64 {
    frames as f64 / f64::from(RATE)
}

const LATE: usize = 1000;

#[test]
fn a_sound_starts_as_much_later_as_it_was_asked_to() {
    let wave = clip(&tone(0..9000));
    for pitch in [1.0, 1.5] {
        let now = heard(40, |handle| {
            handle.play(voice(&control(pitch), &wave, 0.0));
        });
        let late = heard(40, |handle| {
            let from = -seconds(LATE) * f64::from(pitch);
            handle.play(voice(&control(pitch), &wave, from));
        });
        assert!(late[..LATE].iter().all(|s| s.abs() < 1e-3));
        same(&late[LATE..], &now, 1e-3);
    }
}

#[test]
fn a_sound_after_another_goes_on_without_a_gap() {
    const CUT: usize = 3333;
    for pitch in [1.0, 0.8] {
        let whole = heard(50, |handle| {
            handle.play(voice(&control(pitch), &clip(&tone(0..12_000)), 0.0));
        });
        // The second is asked for with the first, or while that plays.
        let halves = heard(50, |handle| {
            let (first, second) = (control(pitch), control(pitch));
            let rest = voice(&second, &clip(&tone(CUT..12_000)), 0.0);
            handle.play(rest.after(Arc::clone(&first), seconds(CUT)));
            handle.play(voice(&first, &clip(&tone(0..CUT)), 0.0));
        });
        // At another pitch the curve between samples bends to the silence
        // around each half, for a sample.
        let within = if pitch == 1.0 { 1e-3 } else { 0.1 };
        same(&halves[..11_000], &whole[..11_000], within);
    }
}

#[test]
fn one_that_ended_already_is_followed_at_once_and_with_the_pause_asked_for() {
    let (first, second) = (control(1.0), control(1.0));
    first.finish();
    let late = heard(40, |handle| {
        let rest = voice(&second, &clip(&[0.5; 4000]), -seconds(LATE));
        handle.play(rest.after(first, 9.0));
    });
    assert!(late[..LATE].iter().all(|s| s.abs() < 1e-3));
    assert!(late[LATE + 200] > 0.3);
}

#[test]
fn what_waits_can_be_told_and_stopped() {
    let (mut mixer, handle) = Mixer::new(8);
    let (first, second) = (control(1.0), control(1.0));
    let wave = clip(&[0.5; RATE as usize]);
    handle.play(voice(&second, &wave, 0.0).after(Arc::clone(&first), 0.5));
    for _ in 0..10 {
        mixer.block();
    }
    assert!(!second.has_begun() && !second.is_mixed() && !second.is_finished());
    assert_eq!(second.seconds(), 0.0);
    second.stop(1.0);
    mixer.block();
    assert!(second.is_finished());
}

/// Neither takes the place of one that is heard.
#[test]
fn what_waits_is_not_among_those_heard_at_once() {
    let (mut mixer, handle) = Mixer::new(8);
    handle.set_most_heard(1);
    let wave = clip(&[0.5; RATE as usize]);
    let quiet = VoiceControl::new(Placed::centred(0.1), 1.0, 1.0);
    let late = control(1.0);
    handle.play(voice(&quiet, &wave, 0.0));
    handle.play(voice(&late, &wave, -0.1));
    mixer.block();
    assert!(quiet.is_mixed() && !late.is_mixed());
    // And the other's fade.
    for _ in 0..RATE as usize / 10 / BLOCK + 5 {
        mixer.block();
    }
    assert!(!quiet.is_mixed() && late.is_mixed());
}

#[test]
fn a_loop_is_not_heard_before_it_begins() {
    let wave = clip(&[0.5; 700]);
    let start = Start {
        looping: true,
        from: -seconds(LATE),
        ..Start::default()
    };
    let late = heard(20, |handle| {
        handle.play(Voice::new(control(1.0), Sound::Clip(wave), start));
    });
    assert!(late[..LATE].iter().all(|s| s.abs() < 1e-3));
    assert!(late[LATE + 200..].iter().all(|s| *s > 0.3));
}

/// A 16-bit mono WAV.
fn wav(samples: &[f32]) -> Vec<u8> {
    let bytes = samples.len() as u32 * 2;
    let mut file = b"RIFF".to_vec();
    file.extend((36 + bytes).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    file.extend([1, 0, 1, 0]);
    file.extend(RATE.to_le_bytes());
    file.extend((RATE * 2).to_le_bytes());
    file.extend([2, 0, 16, 0]);
    file.extend(b"data");
    file.extend(bytes.to_le_bytes());
    let samples = samples.iter().map(|s| (s * 32768.0) as i16);
    file.extend(samples.flat_map(i16::to_le_bytes));
    file
}

/// Music: the parts of a track that is streamed start on the same sample,
/// where the part before them ends.
#[test]
fn feeds_and_streams_follow_too() {
    let samples = tone(0..30_000);
    let wav = wav(&samples[5000..]);
    let whole = heard(100, |handle| {
        handle.play(voice(&control(1.0), &clip(&samples), 0.0));
    });
    let parts = heard(100, |handle| {
        let first = control(1.0);
        handle.play(voice(&first, &clip(&samples[..5000]), 0.0));
        let (reader, mut feeder) = stream(false, move || {
            SoundReader::open(Cursor::new(wav.clone()), Some("wav"))
        });
        while feeder.feed().unwrap() == StreamStep::Fed {}
        let rest = (control(1.0), Start::default());
        let feed = Feed::new(Sound::Stream(reader), 1, vec![rest]);
        handle.play_feed(feed.after(first, seconds(5000)));
    });
    // What was decoded ahead.
    same(&parts[..20_000], &whole[..20_000], 1e-3);
}

/// The layers of one sound, while the mixer goes on.
#[test]
fn a_batch_starts_as_a_whole() {
    let (mut mixer, handle) = Mixer::new(8);
    let wave = clip(&[0.5; 4 * BLOCK]);
    let layers = [0; 3].map(|_| control(1.0));
    let mut batch = handle.batch();
    for layer in &layers {
        assert!(batch.play(voice(layer, &wave, 0.0)));
        mixer.block();
        assert!(layers.iter().all(|layer| !layer.has_begun()));
    }
    drop(batch);
    mixer.block();
    assert!(layers.iter().all(|layer| layer.is_mixed()));
}
