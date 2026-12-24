//! One sound of several channels, heard by several voices.

use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use quasar_audio::{
    BLOCK, Bus, BusControl, Change, Clip, Desk, Feed, Mix, MixControl, Mixer, Placed, RATE, Range,
    Sound, SoundReader, Start, StreamFeeder, StreamStep, VoiceControl, stream,
};

const CHANNELS: usize = 8;

/// Eight channels, each at a level of its own.
fn levels(frames: usize) -> Arc<Clip> {
    let waves: Vec<Vec<f32>> = (0..CHANNELS).map(|n| vec![level(n); frames]).collect();
    let waves: Vec<&[f32]> = waves.iter().map(Vec::as_slice).collect();
    Arc::new(Clip::new(&waves))
}

fn level(channel: usize) -> f32 {
    0.05 * (channel + 1) as f32
}

/// A sound that is `left` and `right` loud on speakers.
fn ears(left: f32, right: f32) -> Placed {
    let pan = right.atan2(left) * std::f32::consts::FRAC_2_PI * 2.0 - 1.0;
    Placed {
        level: ((left * left + right * right) / 2.0).sqrt(),
        to: [pan, 0.0, 0.0],
    }
}

/// A voice of channel `channel`, from 1 on, in one ear or both.
fn voice(channel: u32, left: f32, right: f32) -> Arc<VoiceControl> {
    let control = VoiceControl::new(ears(left, right), 1.0, 1.0);
    control.set_channel(channel);
    control
}

fn feed(sound: Sound, looping: bool, voices: &[&Arc<VoiceControl>]) -> Feed {
    let start = Start {
        looping,
        mono: true,
        ..Start::default()
    };
    let voices = voices.iter().map(|c| (Arc::clone(c), start)).collect();
    Feed::new(sound, CHANNELS, voices)
}

/// The next `blocks`: each frame's left and right.
fn listen(mixer: &mut Mixer, blocks: usize) -> Vec<[f32; 2]> {
    let mut heard = Vec::new();
    for _ in 0..blocks {
        let [left, right] = mixer.block();
        heard.extend(left.iter().zip(right).map(|(l, r)| [*l, *r]));
    }
    heard
}

fn last(mixer: &mut Mixer, blocks: usize) -> [f32; 2] {
    listen(mixer, blocks).pop().unwrap()
}

fn near(heard: [f32; 2], want: [f32; 2]) {
    let off = (heard[0] - want[0]).abs().max((heard[1] - want[1]).abs());
    assert!(off < 1e-3, "{heard:?}, want {want:?}");
}

/// Three buses beside the first, and a mix that pauses the last of them.
fn desk() -> (Desk, Vec<Arc<BusControl>>, Arc<MixControl>) {
    let controls: Vec<_> = (0..4).map(BusControl::new).collect();
    let buses = controls
        .iter()
        .map(|c| Bus::new(Arc::clone(c), 0))
        .collect();
    let paused = Arc::new(MixControl::default());
    let mix = Mix {
        control: Arc::clone(&paused),
        changes: vec![Change {
            bus: 3,
            volume: 0.0,
            range: Range::default(),
            pauses: true,
        }],
        fade_in: 0.0,
        fade_out: 0.0,
    };
    (Desk::new(buses, vec![mix], Vec::new()), controls, paused)
}

/// The drawing this was asked for with: three speakers in the world, each with
/// a channel of one file of eight, each into a bus of its own.
#[test]
fn three_speakers_play_a_channel_each_into_three_buses() {
    let (mut mixer, handle) = Mixer::new(8);
    let (desk, buses, _) = desk();
    handle.set_desk(desk);
    let speakers = [voice(1, 1.0, 0.0), voice(2, 0.0, 1.0), voice(3, 0.5, 0.5)];
    for (speaker, bus) in speakers.iter().zip(1..) {
        speaker.set_bus(bus);
    }
    let all: Vec<_> = speakers.iter().collect();
    assert!(handle.play_feed(feed(Sound::Clip(levels(RATE as usize)), true, &all)));
    let both = [level(0) + 0.5 * level(2), level(1) + 0.5 * level(2)];
    // From its first sample on: an attack is not softened.
    let first = listen(&mut mixer, 4).into_iter().find(|f| f[0] != 0.0);
    near(first.unwrap(), both);
    near(last(&mut mixer, 10), both);
    assert!(speakers.iter().all(|s| s.is_mixed() && s.company() == 3));
    // Each is in its own bus.
    for (at, want) in [(1, level(0)), (2, level(1)), (3, 0.5 * level(2))] {
        let peak = buses[at].peak();
        assert!((peak[0].max(peak[1]) - want).abs() < 1e-3, "{at}: {peak:?}");
    }
}

/// What the speakers put out together shows any frame between them: they play
/// the same wave, one of them upside down.
#[test]
fn speakers_of_one_feed_stay_together_at_any_speed() {
    let wave: Vec<f32> = (0..RATE as usize)
        .map(|i| (i as f32 * 0.05).sin() * 0.4)
        .collect();
    let down: Vec<f32> = wave.iter().map(|s| -s).collect();
    let clip = Arc::new(Clip::new(&[
        &wave, &down, &wave, &down, &wave, &down, &wave, &down,
    ]));
    let (mut mixer, handle) = Mixer::new(8);
    let pair = [voice(1, 1.0, 1.0), voice(4, 1.0, 1.0)];
    handle.play_feed(feed(Sound::Clip(clip), true, &[&pair[0], &pair[1]]));
    for pitch in [1.0, 1.31, 0.4, 1.0] {
        pair.iter().for_each(|voice| voice.set_pitch(pitch));
        for frame in listen(&mut mixer, 60) {
            assert!(frame[0].abs() < 1e-4, "{pitch}: {frame:?}");
        }
    }
    assert_eq!(pair[0].seconds(), pair[1].seconds());
    pair[1].place(Placed::default());
    listen(&mut mixer, 10);
    assert!(listen(&mut mixer, 10).iter().any(|f| f[0] > 0.3));
}

#[test]
fn a_speaker_fades_from_one_channel_to_another() {
    let (mut mixer, handle) = Mixer::new(8);
    let (one, other) = (voice(8, 1.0, 0.0), voice(1, 0.0, 1.0));
    handle.play_feed(feed(
        Sound::Clip(levels(RATE as usize)),
        true,
        &[&one, &other],
    ));
    near(last(&mut mixer, 10), [level(7), level(0)]);
    for (channel, want) in [(2, level(1)), (9, 0.0), (5, level(4))] {
        one.set_channel(channel);
        let heard = listen(&mut mixer, 10);
        for pair in heard.windows(2) {
            assert!((pair[1][0] - pair[0][0]).abs() < 2e-3, "it clicks");
        }
        near(heard[heard.len() - 1], [want, level(0)]);
    }
    // All of it is the front pair and as much of the others as 7.1 has.
    one.set_channel(0);
    let whole = last(&mut mixer, 10)[0];
    assert!(whole > level(1), "{whole}");
}

#[test]
fn all_of_a_file_with_many_channels_is_heard_in_both_ears() {
    let mut waves = [[0.0f32; RATE as usize / 10]; CHANNELS];
    waves[0].fill(0.3);
    let waves: Vec<&[f32]> = waves.iter().map(|w| &w[..]).collect();
    let clip = Arc::new(Clip::new(&waves));
    let (mut mixer, handle) = Mixer::new(8);
    let control = voice(0, 1.0, 1.0);
    let start = Start {
        looping: true,
        ..Start::default()
    };
    handle.play_feed(Feed::new(
        Sound::Clip(clip),
        CHANNELS,
        vec![(control, start)],
    ));
    near(last(&mut mixer, 10), [0.3, 0.0]);
}

#[test]
fn a_paused_bus_holds_its_speaker_and_not_the_others() {
    let (mut mixer, handle) = Mixer::new(8);
    let (desk, _, paused) = desk();
    handle.set_desk(desk);
    let (one, other) = (voice(1, 1.0, 0.0), voice(2, 0.0, 1.0));
    one.set_bus(3);
    other.set_bus(1);
    handle.play_feed(feed(
        Sound::Clip(levels(RATE as usize)),
        true,
        &[&one, &other],
    ));
    listen(&mut mixer, 10);
    paused.set_on(true);
    listen(&mut mixer, 10);
    near(last(&mut mixer, 100), [0.0, level(1)]);
    paused.set_on(false);
    near(last(&mut mixer, 20), [level(0), level(1)]);
    assert_eq!(one.seconds(), other.seconds(), "it is where the others are");
    // With both paused the sound waits.
    other.set_bus(3);
    listen(&mut mixer, 20);
    paused.set_on(true);
    listen(&mut mixer, 20);
    let at = other.seconds();
    listen(&mut mixer, 50);
    paused.set_on(false);
    listen(&mut mixer, 1);
    assert!(other.seconds() - at < 3.0 * BLOCK as f64 / f64::from(RATE));
}

#[test]
fn a_feed_goes_on_until_its_last_speaker_ends_and_is_then_freed() {
    let clip = levels(RATE as usize / 2);
    let (mut mixer, handle) = Mixer::new(8);
    let (one, other) = (voice(1, 1.0, 0.0), voice(2, 0.0, 1.0));
    handle.play_feed(feed(Sound::Clip(Arc::clone(&clip)), false, &[&one, &other]));
    listen(&mut mixer, 10);
    one.stop(0.0);
    near(last(&mut mixer, 10), [0.0, level(1)]);
    assert!(one.is_finished() && !other.is_finished());
    assert_eq!(handle.stats().playing, 1);
    listen(&mut mixer, 90);
    assert!(other.is_finished());
    listen(&mut mixer, 1);
    handle.sweep();
    assert_eq!(Arc::strong_count(&clip), 1);
    // There is room for all of a feed, or none of it plays.
    let many: Vec<_> = (0..9).map(|_| voice(1, 0.1, 0.1)).collect();
    let all: Vec<_> = many.iter().collect();
    assert!(!handle.play_feed(feed(Sound::Clip(Arc::clone(&clip)), true, &all)));
    assert!(many.iter().all(|voice| voice.is_finished()));
    assert!(handle.play_feed(feed(Sound::Clip(clip), true, &all[..8])));
}

/// A 16-bit file of eight channels at their levels.
fn file(frames: usize) -> Vec<u8> {
    let bytes = (frames * CHANNELS * 2) as u32;
    let mut file = b"RIFF".to_vec();
    file.extend((36 + bytes).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    file.extend([1, 0, CHANNELS as u8, 0]);
    file.extend(RATE.to_le_bytes());
    file.extend((RATE * CHANNELS as u32 * 2).to_le_bytes());
    file.extend([CHANNELS as u8 * 2, 0, 16, 0]);
    file.extend(b"data");
    file.extend(bytes.to_le_bytes());
    for _ in 0..frames {
        file.extend((0..CHANNELS).flat_map(|n| ((level(n) * 32768.0) as i16).to_le_bytes()));
    }
    file
}

fn fill(feeder: &mut StreamFeeder) {
    while feeder.feed() == Ok(StreamStep::Fed) {}
}

#[test]
fn a_long_file_is_opened_once_and_its_speakers_wait_for_it_together() {
    let bytes = file(3 * RATE as usize);
    let opened = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&opened);
    let (reader, mut feeder) = stream(true, move || {
        count.fetch_add(1, Ordering::Relaxed);
        SoundReader::open(Cursor::new(bytes.clone()), Some("wav"))
    });
    let (mut mixer, handle) = Mixer::new(8);
    let speakers = [voice(1, 1.0, 0.0), voice(2, 0.0, 1.0), voice(8, 0.0, 0.0)];
    let all: Vec<_> = speakers.iter().collect();
    handle.play_feed(feed(Sound::Stream(reader), true, &all));
    listen(&mut mixer, 10);
    assert!(speakers.iter().all(|s| s.seconds() == 0.0), "they wait");
    for _ in 0..50 {
        fill(&mut feeder);
        listen(&mut mixer, 20);
    }
    near(last(&mut mixer, 1), [level(0), level(1)]);
    // Nothing is decoded for longer than what lies ahead: all of them wait.
    let heard = last(&mut mixer, 200);
    near(heard, [0.0, 0.0]);
    let stuck = speakers[0].seconds();
    assert!(speakers.iter().all(|s| s.seconds() == stuck));
    // The one nobody heard comes in where the others are.
    speakers[2].place(Placed::centred(1.0));
    fill(&mut feeder);
    near(
        last(&mut mixer, 10),
        [level(0) + level(7), level(1) + level(7)],
    );
    assert_eq!(opened.load(Ordering::Relaxed), 1);
}
