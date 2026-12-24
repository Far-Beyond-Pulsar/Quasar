//! Sounds through the mixer, as a device hears them.

use std::io::Cursor;
use std::sync::Arc;

use quasar_audio::{
    BLOCK, Clip, Feed, Mixer, MixerHandle, Output, Placed, RATE, Sound, SoundReader, Start,
    StreamFeeder, StreamStep, Voice, VoiceControl, stream,
};

/// Seconds of a constant level: what is heard is the gain.
fn level(seconds: f32) -> Arc<Clip> {
    Arc::new(Clip::new(&[&vec![0.5; (seconds * RATE as f32) as usize]]))
}

fn control(volume: f32) -> Arc<VoiceControl> {
    VoiceControl::new(Placed::centred(volume), 1.0, 1.0)
}

fn looping() -> Start {
    Start {
        looping: true,
        ..Start::default()
    }
}

fn play(handle: &MixerHandle, control: &Arc<VoiceControl>, clip: &Arc<Clip>, start: Start) -> bool {
    handle.play(Voice::new(
        Arc::clone(control),
        Sound::Clip(Arc::clone(clip)),
        start,
    ))
}

/// The left ear of the next `blocks`.
fn listen(mixer: &mut Mixer, blocks: usize) -> Vec<f32> {
    (0..blocks)
        .flat_map(|_| mixer.block()[0].to_vec())
        .collect()
}

fn largest_step(heard: &[f32]) -> f32 {
    heard
        .windows(2)
        .fold(0.0, |most, w| most.max((w[1] - w[0]).abs()))
}

#[test]
fn a_one_shot_is_heard_at_its_gains_and_ends() {
    let (mut mixer, handle) = Mixer::new(8);
    // From the left, and a little more so than halfway.
    let pan = 0.5f32.atan2(1.0) * std::f32::consts::FRAC_2_PI * 2.0 - 1.0;
    let placed = Placed {
        level: 0.625f32.sqrt(),
        to: [pan, 0.0, 0.0],
    };
    let sound = VoiceControl::new(placed, 1.0, 1.0);
    assert!(play(&handle, &sound, &level(0.05), Start::default()));
    let [left, right] = mixer.block();
    assert!((left[200] - 0.5).abs() < 1e-3 && (right[200] - 0.25).abs() < 1e-3);
    assert!(sound.is_mixed() && !sound.is_finished());
    listen(&mut mixer, 20);
    assert!(sound.is_finished());
    assert_eq!(handle.stats().playing, 0);
}

#[test]
fn pitch_changes_how_fast_a_sound_goes_by() {
    for pitch in [0.5, 2.0] {
        let (mut mixer, handle) = Mixer::new(8);
        let sound = VoiceControl::new(Placed::centred(1.0), pitch, 1.0);
        play(&handle, &sound, &level(1.0), Start::default());
        let mut blocks = 0;
        while !sound.is_finished() {
            listen(&mut mixer, 1);
            blocks += 1;
        }
        let seconds = blocks as f32 * BLOCK as f32 / RATE as f32;
        assert!((seconds - 1.0 / pitch).abs() < 0.01, "{pitch}: {seconds}");
    }
}

#[test]
fn a_pitched_sound_is_the_same_wave_played_faster() {
    let tone = |hertz: f32| {
        let turn = hertz / RATE as f32 * std::f32::consts::TAU;
        move |frame: usize| (frame as f32 * turn).sin() * 0.5
    };
    let wave: Vec<f32> = (0..RATE as usize).map(tone(200.0)).collect();
    let clip = Arc::new(Clip::new(&[&wave]));
    let (mut mixer, handle) = Mixer::new(8);
    let sound = VoiceControl::new(Placed::centred(1.0), 1.37, 1.0);
    play(&handle, &sound, &clip, Start::default());
    let heard = listen(&mut mixer, 100);
    let want: Vec<f32> = (0..heard.len()).map(tone(274.0)).collect();
    // The limiter looks 1 ms ahead, so all it puts out is that much late.
    let late = (0..100)
        .min_by_key(|late| {
            let off = (1000..2000).map(|i| (heard[i + late] - want[i]).abs());
            (off.sum::<f32>() * 1e6) as u64
        })
        .unwrap();
    for i in 0..20_000 {
        assert!((heard[i + late] - want[i]).abs() < 0.002, "{i}");
    }
}

/// The bug this mixer replaces: with every voice taken by loops, one more
/// loop was refused and never heard, even once there was room.
#[test]
fn a_loop_that_starts_when_every_voice_is_taken_is_heard_once_there_is_room() {
    let (mut mixer, handle) = Mixer::new(64);
    handle.set_most_heard(4);
    let clip = level(1.0);
    let loud: Vec<_> = (0..4).map(|_| control(0.2)).collect();
    for sound in &loud {
        play(&handle, sound, &clip, looping());
    }
    let late = control(0.1);
    assert!(play(&handle, &late, &clip, looping()));
    listen(&mut mixer, 10);
    assert!(!late.is_mixed() && !late.is_finished());
    assert!(loud.iter().all(|sound| sound.is_mixed()));
    let waited = late.seconds();
    assert!(waited > 0.04, "it keeps its place: {waited}");
    loud[0].stop(0.0);
    listen(&mut mixer, 10);
    assert!(late.is_mixed());
}

#[test]
fn the_loudest_sounds_are_mixed_and_priority_counts_as_loudness() {
    let (mut mixer, handle) = Mixer::new(1024);
    handle.set_most_heard(16);
    let clip = level(1.0);
    let sounds: Vec<_> = (0..500).map(|i| control(i as f32 / 5000.0)).collect();
    for sound in &sounds {
        play(&handle, sound, &clip, looping());
    }
    listen(&mut mixer, 4);
    let mixed: Vec<usize> = (0..500).filter(|i| sounds[*i].is_mixed()).collect();
    assert_eq!(mixed, (484..500).collect::<Vec<_>>());
    sounds[50].set_priority(20.0);
    listen(&mut mixer, 10);
    assert!(sounds[50].is_mixed());
    assert_eq!(handle.stats().mixed, 16);
}

#[test]
fn a_sound_too_far_to_hear_costs_no_mixing_and_is_not_cut_in_or_out() {
    let (mut mixer, handle) = Mixer::new(8);
    let sound = control(1.0);
    play(&handle, &sound, &level(1.0), looping());
    listen(&mut mixer, 2);
    sound.place(Placed::default());
    let leaving = listen(&mut mixer, 10);
    assert!(!sound.is_mixed());
    assert_eq!(leaving.last(), Some(&0.0));
    sound.place(Placed::centred(1.0));
    let returning = listen(&mut mixer, 10);
    assert!(sound.is_mixed());
    assert!((returning.last().unwrap() - 0.5).abs() < 1e-3);
    // 0.5 over the 12 ms of the shortest fade is 0.0009 a frame.
    assert!(largest_step(&leaving) < 0.003, "{}", largest_step(&leaving));
    assert!(largest_step(&returning) < 0.003);
}

#[test]
fn holding_is_silent_at_once_and_every_sound_keeps_its_place() {
    let (mut mixer, handle) = Mixer::new(8);
    let sound = control(1.0);
    play(&handle, &sound, &level(10.0), Start::default());
    listen(&mut mixer, 5);
    handle.hold(true);
    let edge = listen(&mut mixer, 2);
    assert!(largest_step(&edge) < 0.003);
    let place = sound.seconds();
    assert!(listen(&mut mixer, 100)[BLOCK..].iter().all(|s| *s == 0.0));
    assert_eq!(sound.seconds(), place);
    handle.hold(false);
    assert!((listen(&mut mixer, 2).last().unwrap() - 0.5).abs() < 1e-3);
}

#[test]
fn a_stop_fades_as_long_as_asked_and_a_fade_in_starts_silent() {
    let (mut mixer, handle) = Mixer::new(8);
    let sound = control(1.0);
    let start = Start {
        fade_in: 0.5,
        ..looping()
    };
    play(&handle, &sound, &level(1.0), start);
    assert!(listen(&mut mixer, 1)[0].abs() < 0.01);
    let blocks = |seconds: f32| (seconds * RATE as f32 / BLOCK as f32) as usize;
    // Halfway it has half the power, as one that fades out then does.
    let half = listen(&mut mixer, blocks(0.25));
    assert!((half.last().unwrap() - 0.5 * 0.5f32.sqrt()).abs() < 0.02);
    // Its level follows a change at once, whatever the fade.
    sound.place(Placed::centred(0.0));
    assert_eq!(listen(&mut mixer, blocks(0.03)).last(), Some(&0.0));
    sound.place(Placed::centred(1.0));
    listen(&mut mixer, blocks(0.5));
    sound.stop(0.5);
    listen(&mut mixer, blocks(0.4));
    assert!(!sound.is_finished());
    listen(&mut mixer, blocks(0.2));
    assert!(sound.is_finished());
}

#[test]
fn the_mix_never_passes_full_scale() {
    let (mut mixer, handle) = Mixer::new(64);
    let clip = level(1.0);
    for _ in 0..40 {
        play(&handle, &control(1.0), &clip, looping());
    }
    let heard = listen(&mut mixer, 50);
    let peak = heard.iter().fold(0.0f32, |p, s| p.max(s.abs()));
    assert!(peak <= 1.0 && peak > 0.8, "{peak}");
}

#[test]
fn a_full_mixer_ends_what_it_cannot_take() {
    let (mut mixer, handle) = Mixer::new(4);
    let clip = level(1.0);
    let sounds: Vec<_> = (0..5).map(|_| control(1.0)).collect();
    let taken: Vec<bool> = sounds
        .iter()
        .map(|sound| play(&handle, sound, &clip, looping()))
        .collect();
    assert_eq!(taken, [true, true, true, true, false]);
    assert!(sounds[4].is_finished());
    listen(&mut mixer, 1);
    assert_eq!(handle.stats().playing, 4);
}

#[test]
fn time_passes_without_a_device() {
    let (mut mixer, handle) = Mixer::new(4);
    let sound = control(1.0);
    handle.play(Voice::new(
        Arc::clone(&sound),
        Sound::Silence(u64::from(RATE)),
        Start::default(),
    ));
    let mut blocks = 0;
    while !sound.is_finished() {
        mixer.pass();
        blocks += 1;
    }
    assert_eq!(blocks, (RATE as usize).div_ceil(BLOCK));
}

/// A 16-bit mono WAV of a constant level.
fn wav(frames: u32) -> Vec<u8> {
    let bytes = frames * 2;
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
    file.extend((0..frames).flat_map(|_| 16_384i16.to_le_bytes()));
    file
}

fn long_sound(seconds: u32, looping: bool) -> (Sound, StreamFeeder) {
    let file = wav(seconds * RATE);
    let (reader, feeder) = stream(looping, move || {
        SoundReader::open(Cursor::new(file.clone()), Some("wav"))
    });
    (Sound::Stream(reader), feeder)
}

fn fill(feeder: &mut StreamFeeder) {
    while feeder.feed() == Ok(StreamStep::Fed) {}
}

#[test]
fn a_streamed_sound_waits_for_its_first_piece_and_plays_to_its_end() {
    let (mut mixer, handle) = Mixer::new(4);
    let (sound, mut feeder) = long_sound(2, false);
    let playing = control(1.0);
    handle.play(Voice::new(Arc::clone(&playing), sound, Start::default()));
    listen(&mut mixer, 10);
    assert_eq!(playing.seconds(), 0.0, "its start is not skipped");
    let mut heard = Vec::new();
    while !playing.is_finished() {
        fill(&mut feeder);
        heard.extend(listen(&mut mixer, 4));
    }
    let loud = heard.iter().filter(|s| **s > 0.49).count();
    assert!(loud.abs_diff(2 * RATE as usize) < 4 * BLOCK, "{loud}");
}

#[test]
fn a_sound_starts_from_any_place_in_it() {
    let start = Start {
        from: 1.5,
        ..Start::default()
    };
    let (mut mixer, handle) = Mixer::new(4);
    let (sound, mut feeder) = long_sound(2, false);
    let (streamed, whole) = (control(1.0), control(1.0));
    handle.play(Voice::new(Arc::clone(&streamed), sound, start));
    play(&handle, &whole, &level(2.0), start);
    let mut ended = [None::<usize>; 2];
    for block in 0..200 {
        listen(&mut mixer, 1);
        fill(&mut feeder);
        for (ended, sound) in ended.iter_mut().zip([&streamed, &whole]) {
            if sound.is_finished() && ended.is_none() {
                *ended = Some(block);
            }
        }
    }
    let half = RATE as usize / 2 / BLOCK;
    for ended in ended {
        assert!(ended.unwrap().abs_diff(half) <= 3, "{ended:?}");
    }
}

#[test]
fn a_stream_that_runs_dry_goes_on_from_where_it_was() {
    let (mut mixer, handle) = Mixer::new(4);
    let (sound, mut feeder) = long_sound(4, true);
    let playing = control(1.0);
    handle.play(Voice::new(Arc::clone(&playing), sound, looping()));
    fill(&mut feeder);
    // Longer than what is decoded ahead.
    listen(&mut mixer, 200);
    let stuck = playing.seconds();
    listen(&mut mixer, 50);
    assert_eq!(playing.seconds(), stuck);
    fill(&mut feeder);
    listen(&mut mixer, 10);
    assert!(playing.is_mixed() && playing.seconds() > stuck);
}

#[test]
fn a_stream_that_runs_dry_fades_out_and_in_again() {
    for pitch in [1.0, 0.7, 1.9] {
        for shared in [false, true] {
            let (mut mixer, handle) = Mixer::new(4);
            let (sound, mut feeder) = long_sound(4, true);
            let playing = VoiceControl::new(Placed::centred(1.0), pitch, 1.0);
            if shared {
                let voices = vec![(Arc::clone(&playing), looping())];
                handle.play_feed(Feed::new(sound, 1, voices));
            } else {
                handle.play(Voice::new(Arc::clone(&playing), sound, looping()));
            }
            fill(&mut feeder);
            let mut heard = listen(&mut mixer, 200);
            assert_eq!(heard.last(), Some(&0.0), "it ran dry");
            fill(&mut feeder);
            heard.extend(listen(&mut mixer, 10));
            assert!(heard.last() > Some(&0.45), "and goes on");
            // The sound is a level of 0.5, faded over a block at the fastest;
            // it starts at once.
            let step = largest_step(&heard[BLOCK..]);
            assert!(step < 1.1 * 0.5 / BLOCK as f32, "{pitch} {shared}: {step}");
        }
    }
}

#[test]
fn a_streamed_sound_heard_again_is_where_it_would_have_been() {
    let (mut mixer, handle) = Mixer::new(4);
    let (sound, mut feeder) = long_sound(3, true);
    let playing = control(1.0);
    handle.play(Voice::new(Arc::clone(&playing), sound, looping()));
    fill(&mut feeder);
    listen(&mut mixer, 10);
    playing.place(Placed::default());
    for _ in 0..1000 {
        listen(&mut mixer, 1);
        fill(&mut feeder);
    }
    playing.place(Placed::centred(1.0));
    listen(&mut mixer, 1);
    fill(&mut feeder);
    listen(&mut mixer, 10);
    assert!(playing.is_mixed());
    let want = 1021.0 * BLOCK as f64 / f64::from(RATE);
    assert!(
        (playing.seconds() - want).abs() < 0.02,
        "{}",
        playing.seconds()
    );
}

#[test]
fn every_device_gets_the_same_sound_at_its_own_rate_and_channels() {
    for (rate, channels) in [(48_000, 2), (44_100, 2), (96_000, 6), (48_000, 1)] {
        let (mut mixer, handle) = Mixer::new(4);
        play(&handle, &control(1.0), &level(1.0), looping());
        let mut output = Output::new(rate, channels);
        let mut heard = Vec::new();
        for frames in [441, 1000, 37] {
            let mut piece = vec![9.0; frames * channels];
            output.fill(&mut mixer, &mut piece);
            heard.extend(piece);
        }
        for frame in heard.chunks(channels).skip(600) {
            assert!(
                frame.iter().take(2).all(|s| (s - 0.5).abs() < 0.01),
                "{rate} Hz: {frame:?}"
            );
            assert!(frame.iter().skip(2).all(|s| *s == 0.0));
        }
    }
}
