//! Buses, saved mixes and ducking, as they are heard.

use std::sync::Arc;

use quasar_audio::desk::{amplitude, decibels};
use quasar_audio::{
    BLOCK, Bus, BusControl, Change, Clip, Compressor, Desk, Duck, Mix, MixControl, Mixer,
    MixerHandle, Placed, RATE, Range, Sound, SpscConsumer, Start, Voice, VoiceControl,
};

/// A bus that changes nothing, and its control.
fn bus(id: u32, parent: usize) -> Bus {
    Bus::new(BusControl::new(id), parent)
}

fn desk(buses: &[&Bus]) -> Desk {
    Desk::new(
        buses.iter().map(|b| (*b).clone()).collect(),
        Vec::new(),
        Vec::new(),
    )
}

fn tone(hertz: f32, level: f32) -> Arc<Clip> {
    let turn = hertz / RATE as f32 * std::f32::consts::TAU;
    let wave: Vec<f32> = (0..RATE).map(|i| (i as f32 * turn).sin() * level).collect();
    Arc::new(Clip::new(&[&wave]))
}

/// A loop of `clip` on the bus `id`.
fn play(handle: &MixerHandle, clip: &Arc<Clip>, id: u32) -> Arc<VoiceControl> {
    let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
    control.set_bus(id);
    let start = Start {
        looping: true,
        ..Start::default()
    };
    let sound = Sound::Clip(Arc::clone(clip));
    assert!(handle.play(Voice::new(Arc::clone(&control), sound, start)));
    control
}

fn blocks(seconds: f32) -> usize {
    (seconds * RATE as f32 / BLOCK as f32) as usize
}

fn listen(mixer: &mut Mixer, seconds: f32) -> Vec<f32> {
    (0..blocks(seconds))
        .flat_map(|_| mixer.block()[0].to_vec())
        .collect()
}

fn loudest(heard: &[f32]) -> f32 {
    heard
        .iter()
        .fold(0.0, |most, sample| most.max(sample.abs()))
}

/// How loud the next moment is once what changed has settled.
fn level(mixer: &mut Mixer) -> f32 {
    listen(mixer, 0.3);
    loudest(&listen(mixer, 0.1))
}

fn near(heard: f32, want: f32) {
    let off = decibels(heard) - decibels(want);
    assert!(off.abs() < 0.2, "heard {heard}, want {want}: {off} dB");
}

#[test]
fn a_sound_is_heard_through_its_bus_and_every_bus_above() {
    let (mut mixer, handle) = Mixer::new(8);
    let (out, mut effects, mut steps) = (bus(0, 0), bus(1, 0), bus(2, 1));
    effects.volume = -6.0;
    steps.volume = -6.0;
    handle.set_desk(desk(&[&out, &effects, &steps]));
    let sound = play(&handle, &tone(1000.0, 0.5), 2);
    near(level(&mut mixer), 0.5 * amplitude(-12.0));
    near(steps.control.heard_at(), amplitude(-12.0));
    near(steps.control.peak()[0], 0.5 * amplitude(-6.0));

    sound.set_bus(1);
    near(level(&mut mixer), 0.5 * amplitude(-6.0));
    sound.set_bus(77);
    near(level(&mut mixer), 0.5);

    sound.set_bus(2);
    effects.control.set_volume(0.5);
    near(level(&mut mixer), 0.25 * amplitude(-12.0));
    effects.control.set_volume(0.0);
    assert_eq!(level(&mut mixer), 0.0);
    assert!(!sound.is_mixed(), "what no bus lets through is not mixed");
    assert_eq!(handle.stats().playing, 1, "and plays on");
}

/// A new desk is a fader that moves, never a cut.
#[test]
fn what_changes_glides() {
    let (mut mixer, handle) = Mixer::new(8);
    let clip = Arc::new(Clip::new(&[&vec![0.5; RATE as usize]]));
    let (out, mut music) = (bus(0, 0), bus(1, 0));
    handle.set_desk(desk(&[&out, &music]));
    let sound = play(&handle, &clip, 1);
    let mut heard = listen(&mut mixer, 0.1);
    music.volume = -20.0;
    handle.set_desk(desk(&[&out, &music]));
    heard.extend(listen(&mut mixer, 0.1));
    music.muted = true;
    handle.set_desk(desk(&[&out, &music]));
    heard.extend(listen(&mut mixer, 0.1));
    assert_eq!(heard.last(), Some(&0.0));
    music.muted = false;
    handle.set_desk(desk(&[&out, &music]));
    heard.extend(listen(&mut mixer, 0.1));
    sound.set_bus(0);
    heard.extend(listen(&mut mixer, 0.1));
    assert!((heard.last().unwrap() - 0.5).abs() < 1e-3);
    let step = heard[BLOCK..].windows(2).map(|w| (w[1] - w[0]).abs());
    assert!(step.fold(0.0, f32::max) < 0.002);
}

#[test]
fn a_bus_lets_only_its_range_through() {
    let (out, mut far) = (bus(0, 0), bus(1, 0));
    far.range = Range {
        high_pass: 300.0,
        low_pass: 2_000.0,
    };
    for (hertz, at_least, at_most) in [
        (60.0, 0.0, 0.03),
        (800.0, 0.45, 0.55),
        (12_000.0, 0.0, 0.03),
    ] {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_desk(desk(&[&out, &far]));
        play(&handle, &tone(hertz, 0.5), 1);
        let heard = level(&mut mixer);
        assert!((at_least..=at_most).contains(&heard), "{hertz} Hz: {heard}");
    }
}

#[test]
fn an_equaliser_changes_its_band_and_leaves_the_others() {
    let (out, mut music) = (bus(0, 0), bus(1, 0));
    music.tone.low = -12.0;
    music.tone.middle = 6.0;
    music.tone.middle_hz = 1_000.0;
    music.tone.high = -9.0;
    for (hertz, change) in [(30.0, -12.0), (1_000.0, 6.0), (15_000.0, -9.0)] {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_desk(desk(&[&out, &music]));
        play(&handle, &tone(hertz, 0.2), 1);
        let off = decibels(level(&mut mixer)) - decibels(0.2) - change;
        assert!(off.abs() < 0.8, "{hertz} Hz is {off} dB off");
    }
}

#[test]
fn a_compressor_brings_loud_sounds_closer_to_quiet_ones() {
    let (out, mut speech) = (bus(0, 0), bus(1, 0));
    speech.compressor = Some(Compressor {
        above: -20.0,
        ratio: 4.0,
        attack: 0.005,
        release: 0.2,
        makeup: 0.0,
    });
    for (level_in, level_out) in [(-40.0, -40.0), (-8.0, -17.0)] {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_desk(desk(&[&out, &speech]));
        play(&handle, &tone(1000.0, amplitude(level_in)), 1);
        let heard = decibels(level(&mut mixer));
        assert!((heard - level_out).abs() < 0.5, "{level_in}: {heard}");
        assert!((speech.control.squeezed_db() - (level_out - level_in)).abs() < 0.5);
    }
}

fn mix(control: &Arc<MixControl>, bus: usize, volume: f32) -> Mix {
    Mix {
        control: Arc::clone(control),
        changes: vec![Change {
            bus,
            volume,
            range: Range::default(),
            pauses: false,
        }],
        fade_in: 0.5,
        fade_out: 0.2,
    }
}

#[test]
fn saved_mixes_fade_in_add_up_and_fade_out() {
    let (mut mixer, handle) = Mixer::new(8);
    let buses = || vec![bus(0, 0), bus(1, 0)];
    let (low, lower) = (
        Arc::new(MixControl::default()),
        Arc::new(MixControl::default()),
    );
    let mixes = vec![mix(&low, 1, -6.0), mix(&lower, 1, -12.0)];
    handle.set_desk(Desk::new(buses(), mixes, Vec::new()));
    play(&handle, &tone(1000.0, 0.5), 1);
    near(level(&mut mixer), 0.5);
    low.set_on(true);
    listen(&mut mixer, 0.25);
    assert!(
        (low.weight() - 0.5).abs() < 0.05,
        "half way in half the time"
    );
    near(level(&mut mixer), 0.5 * amplitude(-6.0));
    lower.set_on(true);
    listen(&mut mixer, 0.3);
    near(level(&mut mixer), 0.5 * amplitude(-18.0));
    low.set_on(false);
    lower.set_on(false);
    near(level(&mut mixer), 0.5);
    assert_eq!((low.weight(), lower.weight()), (0.0, 0.0));
}

/// The world behind a pause menu, whose music plays on.
#[test]
fn a_mix_can_pause_a_bus_and_all_that_plays_into_it() {
    let (mut mixer, handle) = Mixer::new(8);
    let menu = Arc::new(MixControl::default());
    let mut paused = mix(&menu, 1, 0.0);
    paused.changes[0].pauses = true;
    let buses = vec![bus(0, 0), bus(1, 0), bus(2, 1), bus(3, 0)];
    handle.set_desk(Desk::new(buses, vec![paused], Vec::new()));
    let clip = tone(1000.0, 0.1);
    let steps = play(&handle, &clip, 2);
    let music = play(&handle, &clip, 3);
    near(level(&mut mixer), 0.2);

    menu.set_on(true);
    listen(&mut mixer, 0.4);
    let at = steps.seconds();
    listen(&mut mixer, 0.2);
    assert!(steps.seconds() > at, "it stops once the mix has faded in");
    let (at, other) = (steps.seconds(), music.seconds());
    near(level(&mut mixer), 0.1);
    assert_eq!(steps.seconds(), at);
    assert!(music.seconds() > other);

    handle.hold(true);
    assert_eq!(level(&mut mixer), 0.0);
    handle.hold(false);
    menu.set_on(false);
    listen(&mut mixer, 0.1);
    assert!(steps.seconds() > at, "it goes on from there");
}

#[test]
fn speech_lowers_the_music_and_it_comes_back() {
    let (mut mixer, handle) = Mixer::new(8);
    let (out, music, speech) = (bus(0, 0), bus(1, 0), bus(2, 0));
    let duck = Duck {
        listens: 2,
        lowers: 1,
        by: 12.0,
        above: -30.0,
        attack: 0.05,
        hold: 0.3,
        release: 0.5,
    };
    let desk = Desk::new(
        vec![out, music.clone(), speech],
        Vec::new(),
        // One that would hear itself is left out.
        vec![duck, Duck { lowers: 0, ..duck }],
    );
    handle.set_desk(desk);
    play(&handle, &tone(500.0, 0.25), 1);
    near(level(&mut mixer), 0.25);
    let line = play(&handle, &tone(1000.0, 0.25), 2);
    level(&mut mixer);
    assert!((music.control.lowered_db() + 12.0).abs() < 0.1);
    line.stop(0.0);
    listen(&mut mixer, 0.2);
    assert!((music.control.lowered_db() + 12.0).abs() < 0.1, "it holds");
    listen(&mut mixer, 0.7);
    near(level(&mut mixer), 0.25);
}

/// A sound whose file holds something that is no number.
#[test]
fn a_broken_sound_does_not_silence_the_bus() {
    let (mut mixer, handle) = Mixer::new(8);
    let (out, mut far) = (bus(0, 0), bus(1, 0));
    far.range.low_pass = 2_000.0;
    handle.set_desk(desk(&[&out, &far]));
    let broken = Arc::new(Clip::new(&[&vec![f32::NAN; 512]]));
    let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
    control.set_bus(1);
    handle.play(Voice::new(control, Sound::Clip(broken), Start::default()));
    listen(&mut mixer, 0.1);
    play(&handle, &tone(200.0, 0.5), 1);
    near(level(&mut mixer), 0.5);
}

/// The louder of two sounds is heard when there is room for one, and a bus
/// that is turned down makes its sounds the quieter ones.
#[test]
fn a_bus_counts_in_which_sounds_are_heard() {
    let (mut mixer, handle) = Mixer::new(8);
    handle.set_most_heard(1);
    let (out, mut far) = (bus(0, 0), bus(1, 0));
    far.volume = -20.0;
    handle.set_desk(desk(&[&out, &far]));
    let loud = play(&handle, &tone(1000.0, 0.5), 1);
    let quiet = play(&handle, &tone(1000.0, 0.5), 0);
    quiet.place(Placed::centred(0.5));
    listen(&mut mixer, 0.1);
    assert!(quiet.is_mixed() && !loud.is_mixed());
}

#[test]
fn a_tap_hears_what_is_put_out() {
    let (mut mixer, handle) = Mixer::new(8);
    let mut tap = handle.tap(BLOCK * 4).unwrap();
    play(&handle, &tone(1000.0, 0.5), 0);
    let heard = listen(&mut mixer, 4.5 * BLOCK as f32 / RATE as f32);
    let tapped: Vec<f32> = std::iter::from_fn(|| tap.pop())
        .map(|[left, _]| left)
        .collect();
    assert_eq!(tapped, heard);
}

#[test]
fn taps_hear_the_same_side_by_side() {
    let (mut mixer, handle) = Mixer::new(8);
    play(&handle, &tone(1000.0, 0.5), 0);
    let mut block = |handle: &MixerHandle| {
        let tap = handle.tap(BLOCK);
        mixer.block();
        tap.unwrap()
    };
    let mut first = block(&handle);
    // As many as there is room for: those nobody holds make some.
    (0..9).for_each(|_| drop(block(&handle)));
    let mut second = block(&handle);
    while first.pop().is_some() {}
    let _third = block(&handle);
    let all = |tap: &mut SpscConsumer<[f32; 2]>| std::iter::from_fn(|| tap.pop()).count();
    assert_eq!([all(&mut first), all(&mut second)], [BLOCK; 2]);
}
