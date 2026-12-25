//! Sounds on speakers around the room: which of them play one, how loud, and
//! what a device gets of it.

use std::sync::Arc;

use quasar_audio::{
    Air, BLOCK, Bus, BusControl, Clip, CustomLayout, Desk, LayoutError, MOST_SPEAKERS, Mixer,
    MixerHandle, Output, Placed, RATE, Sound, Stage, Start, Surround, Voice, VoiceControl,
};
use quasar_dsp::{ChannelRemap, DeviceChannelOrder};

const LEFT: usize = 0;
const RIGHT: usize = 1;
const CENTRE: usize = 2;
const BASS: usize = 3;

fn mixer(surround: Surround) -> (Mixer, MixerHandle) {
    on_stage(Stage::Surround(surround))
}

fn on_stage(stage: Stage) -> (Mixer, MixerHandle) {
    let (mut mixer, handle) = Mixer::new(64);
    handle.set_stage(stage);
    hear(&mut mixer, 8);
    (mixer, handle)
}

fn play(handle: &MixerHandle, wave: &[f32], placed: Placed) -> Arc<VoiceControl> {
    let control = VoiceControl::new(placed, 1.0, 1.0);
    let start = Start {
        looping: true,
        mono: true,
        ..Start::default()
    };
    let sound = Sound::Clip(Arc::new(Clip::new(&[wave])));
    assert!(handle.play(Voice::new(Arc::clone(&control), sound, start)));
    control
}

/// From `degrees` around by the right, and as many up.
fn at(around: f32, up: f32) -> Placed {
    let (around, up) = (around.to_radians(), up.to_radians());
    Placed {
        level: 1.0,
        to: [around.sin() * up.cos(), up.sin(), -around.cos() * up.cos()],
    }
}

fn tone(level: f32) -> Vec<f32> {
    let step = 480.0 * std::f32::consts::TAU / RATE as f32;
    (0..RATE).map(|i| (i as f32 * step).sin() * level).collect()
}

/// What each speaker plays in the next `blocks`.
fn hear(mixer: &mut Mixer, blocks: usize) -> Vec<Vec<f32>> {
    let mut heard = vec![Vec::new(); MOST_SPEAKERS];
    for _ in 0..blocks {
        mixer.block();
        for (at, heard) in heard.iter_mut().enumerate() {
            heard.extend(mixer.speaker(at).unwrap_or_default());
        }
    }
    heard.retain(|speaker| !speaker.is_empty());
    heard
}

/// How loud each speaker is: amplitude.
fn levels(mixer: &mut Mixer) -> Vec<f32> {
    let level = |samples: &Vec<f32>| {
        let power: f32 = samples.iter().map(|s| s * s).sum();
        (power / samples.len() as f32 * 2.0).sqrt()
    };
    hear(mixer, 60).iter().map(level).collect()
}

fn power(levels: &[f32]) -> f32 {
    levels.iter().map(|level| level * level).sum()
}

#[test]
fn a_sound_comes_from_the_speaker_it_is_at() {
    use Surround::{Eight, Four, Six, Sixteen, Twenty};
    // How far around, how far up, and the speaker.
    let front = [(-30.0, 0.0, 0), (30.0, 0.0, 1), (0.0, 0.0, 2)];
    let back = [
        (-150.0, 0.0, 4),
        (150.0, 0.0, 5),
        (-90.0, 0.0, 6),
        (90.0, 0.0, 7),
    ];
    let above = [
        (-100.0, 0.0, 6),
        (100.0, 0.0, 7),
        (-30.0, 60.0, 8),
        (30.0, 60.0, 9),
        (-150.0, 60.0, 10),
        (150.0, 60.0, 11),
        (-60.0, 0.0, 12),
        (60.0, 0.0, 13),
        (-90.0, 73.9, 14),
        (90.0, 73.9, 15),
    ];
    let below = [
        (-30.0, -60.0, 16),
        (30.0, -60.0, 17),
        (-150.0, -60.0, 18),
        (150.0, -60.0, 19),
    ];
    let four = [
        (-45.0, 0.0, 0),
        (45.0, 0.0, 1),
        (-135.0, 0.0, 2),
        (135.0, 0.0, 3),
    ];
    let speakers = [
        (Four, four.to_vec()),
        (
            Six,
            [&front[..], &[(-110.0, 0.0, 4), (110.0, 0.0, 5)]].concat(),
        ),
        (Eight, [&front[..], &back].concat()),
        (Sixteen, [&front[..], &back[..2], &above].concat()),
        (Twenty, [&front[..], &back[..2], &above, &below].concat()),
    ];
    for (surround, speakers) in speakers {
        let (mut mixer, handle) = mixer(surround);
        let sound = play(&handle, &tone(0.1), at(0.0, 0.0));
        for (degrees, up, speaker) in speakers {
            sound.place(at(degrees, up));
            hear(&mut mixer, 4);
            let levels = levels(&mut mixer);
            for (other, level) in levels.iter().enumerate() {
                let wanted = if other == speaker { 0.1414 } else { 0.0 };
                assert!(
                    (level - wanted).abs() < 0.005,
                    "{surround:?} at {degrees}, {up}: {levels:?}"
                );
            }
        }
    }
}

#[test]
fn a_sound_is_as_loud_from_everywhere_as_one_with_no_place() {
    for surround in [Surround::Eight, Surround::Sixteen, Surround::Twenty] {
        let (mut mixer, handle) = mixer(surround);
        let sound = play(&handle, &tone(0.1), Placed::centred(1.0));
        hear(&mut mixer, 4);
        let plain = levels(&mut mixer);
        assert!((plain[LEFT] - 0.1).abs() < 0.001 && plain[LEFT] == plain[RIGHT]);
        assert!(plain[CENTRE..].iter().all(|level| *level == 0.0));
        for (around, up) in [
            (0.0, 0.0),
            (15.0, 0.0),
            (60.0, 0.0),
            (75.0, 30.0),
            (120.0, 20.0),
            (180.0, 0.0),
            (250.0, -40.0),
            (10.0, 80.0),
            (0.0, 90.0),
            (0.0, -90.0),
        ] {
            sound.place(at(around, up));
            hear(&mut mixer, 4);
            let levels = levels(&mut mixer);
            let apart = 10.0 * (power(&levels) / power(&plain)).log10();
            assert!(
                apart.abs() < 0.1,
                "{surround:?}, {around}, {up}: {apart} dB"
            );
            assert_eq!(levels[BASS], 0.0);
        }
    }
}

/// Where no speaker is right above or below, it comes from all that are
/// nearest to there.
#[test]
fn a_sound_overhead_comes_from_all_around() {
    let around = [0, 1, 2, 4, 5, 6, 7, 12, 13];
    let above = [8, 9, 10, 11, 14, 15];
    for (surround, up, wanted) in [
        (Surround::Eight, 90.0, &around[..7]),
        (Surround::Sixteen, 90.0, &above),
        (Surround::Sixteen, -90.0, &around),
        (Surround::Twenty, -90.0, &[16, 17, 18, 19]),
    ] {
        let (mut mixer, handle) = mixer(surround);
        play(&handle, &tone(0.1), at(0.0, up));
        hear(&mut mixer, 4);
        let share = 0.1414 / (wanted.len() as f32).sqrt();
        for (speaker, level) in levels(&mut mixer).into_iter().enumerate() {
            let wanted = if wanted.contains(&speaker) {
                share
            } else {
                0.0
            };
            assert!(
                (level - wanted).abs() < 0.002,
                "{surround:?}, {up}, {speaker}: {level}"
            );
        }
    }
}

#[test]
fn a_sound_that_goes_around_does_not_click() {
    // The steepest that tone gets on one speaker.
    let still = 0.3 * 1.4143 * (480.0 * std::f32::consts::TAU / RATE as f32);
    for (surround, rises) in [(Surround::Six, 0.0), (Surround::Twenty, 0.9)] {
        let (mut mixer, handle) = mixer(surround);
        let sound = play(&handle, &tone(0.3), at(0.0, rises * -90.0));
        hear(&mut mixer, 4);
        for turn in 0..200 {
            // Around, and from below to above.
            sound.place(at(turn as f32 * 1.92, (turn - 100) as f32 * rises));
            for speaker in hear(&mut mixer, 1) {
                let steps = speaker.windows(2).map(|w| (w[1] - w[0]).abs());
                let steepest = steps.fold(0.0, f32::max);
                assert!(steepest < still * 1.3, "{turn}: {steepest}, {still} still");
            }
        }
    }
}

#[test]
fn a_bus_turns_every_speaker_down_and_shows_the_side() {
    let master = Bus::new(BusControl::new(0), 0);
    let mut bus = Bus::new(BusControl::new(1), 0);
    bus.volume = -6.0;
    let control = Arc::clone(&bus.control);
    let (mut mixer, handle) = mixer(Surround::Eight);
    handle.set_desk(Desk::new(vec![master, bus], Vec::new(), Vec::new()));
    play(&handle, &tone(0.1), at(150.0, 0.0)).set_bus(1);
    // Until its meter has fallen from what was louder while the bus came.
    hear(&mut mixer, 300);
    let levels = levels(&mut mixer);
    assert!((levels[5] - 0.1414 * 0.501).abs() < 0.002, "{levels:?}");
    let [left, right] = control.peak();
    assert!(
        (right - levels[5]).abs() < 0.002 && left < 0.001,
        "{left} {right}"
    );
}

#[test]
fn a_place_echoes_from_all_around_as_loud_as_from_two_speakers() {
    let echo = |stage| {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_stage(stage);
        handle.set_room([1.5; 3]);
        hear(&mut mixer, 8);
        play(&handle, &tone(0.1), Placed::centred(0.0)).set_air(Air {
            room: 0.5,
            ..Air::CLEAR
        });
        hear(&mut mixer, 300);
        levels(&mut mixer)
    };
    let two = echo(Stage::Speakers);
    for (surround, echoing) in [
        (Surround::Eight, &[0, 1, 4, 5, 6, 7][..]),
        (Surround::Sixteen, &[0, 1, 4, 5, 6, 7, 14, 15]),
    ] {
        let around = echo(Stage::Surround(surround));
        let apart = 10.0 * (power(&around) / power(&two)).log10();
        assert!(apart.abs() < 4.0, "{surround:?}: {apart} dB");
        for (speaker, level) in around.iter().enumerate() {
            assert_eq!(*level > 0.0, echoing.contains(&speaker), "{speaker}");
        }
    }
}

/// The device's own rate and more channels than there are speakers for.
#[test]
fn a_device_gets_each_speaker_on_its_channel() {
    for (rate, channels) in [(RATE, 8), (44_100, 8), (RATE, 10), (RATE, 6), (RATE, 20)] {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_stage(Stage::Surround(Surround::Eight));
        play(&handle, &tone(0.1), at(150.0, 0.0));
        let mut output = Output::new(rate, channels);
        // An odd size, as devices ask for.
        let mut out = vec![0.0; 441 * channels];
        for _ in 0..40 {
            output.fill(&mut mixer, &mut out);
        }
        let peak = |channel: usize| {
            let samples = out.iter().skip(channel).step_by(channels);
            samples.fold(0.0f32, |most, s| most.max(s.abs()))
        };
        for channel in 0..channels {
            let wanted = if channel == 5 { 0.1414 } else { 0.0 };
            assert!((peak(channel) - wanted).abs() < 0.005, "{rate} {channel}");
        }
    }
}

#[test]
fn what_is_tapped_is_as_two_speakers_play_it() {
    let (mut mixer, handle) = mixer(Surround::Eight);
    let mut tap = handle.tap(BLOCK * 8).unwrap();
    let sound = play(&handle, &tone(0.1), at(90.0, 0.0));
    let mut tapped = |mixer: &mut Mixer| {
        hear(mixer, 4);
        while tap.pop().is_some() {}
        hear(mixer, 4);
        let mut peak = [0.0f32; 2];
        while let Some(frame) = tap.pop() {
            peak = [0, 1].map(|side| peak[side].max(frame[side].abs()));
        }
        peak
    };
    let [left, right] = tapped(&mut mixer);
    assert!(left == 0.0 && (right - 0.1414).abs() < 0.002);
    sound.place(at(0.0, 0.0));
    let [left, right] = tapped(&mut mixer);
    assert!(left == right && (right - 0.1).abs() < 0.002);
}

#[test]
fn a_device_with_other_channels_has_two_speakers() {
    for channels in [0, 1, 2, 3, 5, 7, 12, 32] {
        assert_eq!(Stage::of_channels(channels), Stage::Speakers);
    }
    assert_eq!(Stage::of_channels(6), Stage::Surround(Surround::Six));
}

#[test]
fn a_spread_sound_comes_from_all_around_and_is_as_loud() {
    let (mut mixer, handle) = mixer(Surround::Eight);
    let control = play(&handle, &tone(0.2), at(30.0, 0.0));
    hear(&mut mixer, 8);
    let point = levels(&mut mixer);
    let playing = |levels: &[f32]| levels.iter().filter(|level| **level > 0.03).count();
    assert_eq!(playing(&point), 1, "{point:?}");

    control.set_spread(1.0);
    hear(&mut mixer, 8);
    let wide = levels(&mut mixer);
    assert_eq!(playing(&wide), 7, "all but the bass: {wide:?}");
    assert!(wide[BASS] < 1e-4, "{wide:?}");
    let ratio = power(&wide) / power(&point);
    assert!((ratio - 1.0).abs() < 0.02, "{ratio}: {wide:?}");
}

#[test]
fn a_device_with_another_order_gets_each_speaker_on_its_channel() {
    let (mut mixer, handle) = mixer(Surround::Six);
    play(&handle, &tone(0.5), at(0.0, 0.0));
    let mut output = Output::new(RATE, 6);
    assert!(!output.set_order(ChannelRemap::new(DeviceChannelOrder::Alsa, 8).unwrap()));
    assert!(output.set_order(ChannelRemap::new(DeviceChannelOrder::Alsa, 6).unwrap()));
    let mut heard = vec![0.0; 6 * 4 * BLOCK];
    output.fill(&mut mixer, &mut heard);
    let peak = |channel: usize| {
        let samples = heard.iter().skip(channel).step_by(6);
        samples.fold(0.0f32, |most, s| most.max(s.abs()))
    };
    // ALSA has the centre fifth.
    assert!(peak(4) > 0.1);
    assert!([0, 1, 2, 3, 5].iter().all(|&channel| peak(channel) < 0.01));
}

#[test]
fn the_latency_told_is_when_a_started_sound_is_heard() {
    for rate in [RATE, 44_100, 96_000] {
        let (mut mixer, handle) = Mixer::new(8);
        let mut output = Output::new(rate, 2);
        // Leave the output part way through a block.
        output.fill(&mut mixer, &mut vec![0.0; 2 * 100]);
        let told = output.latency(&mixer).as_secs_f64() * f64::from(rate);
        play(&handle, &vec![0.25; RATE as usize], at(90.0, 0.0));
        let mut heard = vec![0.0f32; 2 * 4000];
        output.fill(&mut mixer, &mut heard);
        let right: Vec<f32> = heard.iter().skip(1).step_by(2).copied().collect();
        let level = right[3000].abs();
        assert!(level > 0.05, "{rate}: {level}");
        let onset = right.iter().position(|s| s.abs() > 0.5 * level).unwrap();
        assert!(
            (onset as f64 - told).abs() <= 2.0,
            "{rate}: onset {onset}, told {told}"
        );
    }
}

/// Where the 64 speakers of [`dome`] are, as far around and up.
fn dome_angles() -> Vec<(f32, f32)> {
    // Front left and right, the centre and the bass, and the rest of that ring.
    let mut angles = vec![(-30.0, 0.0), (30.0, 0.0), (0.0, 0.0), (0.0, -90.0)];
    let around = |count: usize, from: f32, up: f32| {
        (0..count).map(move |at| (from + at as f32 * 360.0 / count as f32, up))
    };
    let rest = around(24, 0.0, 0.0).filter(|(to, _)| ![0.0, 30.0, 330.0].contains(to));
    angles.extend(rest);
    angles.extend(around(20, 0.0, 35.0));
    angles.extend(around(12, 15.0, 65.0));
    angles.extend(around(7, 0.0, -35.0));
    angles
}

fn dome() -> CustomLayout {
    let places: Vec<_> = dome_angles().iter().map(|&(a, u)| at(a, u).to).collect();
    CustomLayout::new(&places, &[BASS]).unwrap()
}

#[test]
fn a_custom_layout_has_sixty_four_speakers_and_each_plays_alone() {
    assert_eq!(dome().places().len(), MOST_SPEAKERS);
    let (mut mixer, handle) = on_stage(Stage::Custom(dome()));
    let sound = play(&handle, &tone(0.1), at(0.0, 0.0));
    for (speaker, (around, up)) in dome_angles().into_iter().enumerate() {
        if speaker == BASS {
            continue;
        }
        sound.place(at(around, up));
        hear(&mut mixer, 4);
        let levels = levels(&mut mixer);
        assert_eq!(levels.len(), MOST_SPEAKERS);
        for (other, level) in levels.iter().enumerate() {
            let wanted = if other == speaker { 0.1414 } else { 0.0 };
            assert!(
                (level - wanted).abs() < 0.005,
                "speaker {speaker}, on {other}: {level}"
            );
        }
    }
}

#[test]
fn a_custom_layout_is_as_loud_from_everywhere_and_spreads_over_all_of_it() {
    let (mut mixer, handle) = on_stage(Stage::Custom(dome()));
    let sound = play(&handle, &tone(0.1), Placed::centred(1.0));
    hear(&mut mixer, 4);
    let plain = levels(&mut mixer);
    assert!(plain[CENTRE..].iter().all(|level| *level == 0.0));
    for (around, up) in [
        (7.0, 3.0),
        (100.0, 20.0),
        (181.0, 50.0),
        (250.0, -20.0),
        (0.0, 90.0),
        (0.0, -90.0),
    ] {
        sound.place(at(around, up));
        hear(&mut mixer, 4);
        let levels = levels(&mut mixer);
        let apart = 10.0 * (power(&levels) / power(&plain)).log10();
        assert!(apart.abs() < 0.1, "{around}, {up}: {apart} dB");
        assert_eq!(levels[BASS], 0.0);
    }
    sound.set_spread(1.0);
    hear(&mut mixer, 8);
    let wide = levels(&mut mixer);
    let playing = wide.iter().filter(|level| **level > 0.001).count();
    assert!(playing > 55, "{playing}: {wide:?}");
    assert_eq!(wide[BASS], 0.0);
    let apart = 10.0 * (power(&wide) / power(&plain)).log10();
    assert!(apart.abs() < 0.1, "{apart} dB");
}

#[test]
fn a_custom_layout_echoes_from_around_and_above() {
    let (mut mixer, handle) = on_stage(Stage::Custom(dome()));
    handle.set_room([1.5; 3]);
    play(&handle, &tone(0.1), Placed::centred(0.0)).set_air(Air {
        room: 0.5,
        ..Air::CLEAR
    });
    hear(&mut mixer, 300);
    let angles = dome_angles();
    let levels = levels(&mut mixer);
    let echoing: Vec<usize> = (0..levels.len()).filter(|&at| levels[at] > 0.0).collect();
    assert_eq!(echoing.len(), 8, "{echoing:?}");
    assert!(!echoing.contains(&BASS));
    assert!(echoing.iter().any(|&at| angles[at].1 > 30.0), "{echoing:?}");
}

#[test]
fn a_device_gets_all_sixty_four_speakers_at_any_rate() {
    for rate in [RATE, 44_100] {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_stage(Stage::Custom(dome()));
        let (around, up) = dome_angles()[63];
        play(&handle, &tone(0.1), at(around, up));
        let mut output = Output::new(rate, 64);
        let mut out = vec![0.0; 441 * 64];
        for _ in 0..40 {
            output.fill(&mut mixer, &mut out);
        }
        for channel in 0..64 {
            let samples = out.iter().skip(channel).step_by(64);
            let peak = samples.fold(0.0f32, |most, s| most.max(s.abs()));
            let wanted = if channel == 63 { 0.1414 } else { 0.0 };
            assert!((peak - wanted).abs() < 0.005, "{rate} {channel}: {peak}");
        }
    }
}

#[test]
fn a_stage_changes_between_many_speakers_and_the_head_while_sounds_play() {
    let (mut mixer, handle) = Mixer::new(8);
    handle.set_room([1.5; 3]);
    play(&handle, &tone(0.1), at(100.0, 40.0)).set_air(Air {
        room: 0.5,
        ..Air::CLEAR
    });
    for stage in [
        Stage::Custom(dome()),
        Stage::Headphones,
        Stage::Custom(dome()),
        Stage::Speakers,
    ] {
        handle.set_stage(stage);
        hear(&mut mixer, 40);
        let heard = levels(&mut mixer);
        let channels = if matches!(stage, Stage::Custom(_)) {
            64
        } else {
            2
        };
        assert_eq!(heard.len(), channels);
        assert!(heard.iter().all(|level| level.is_finite()));
        assert!(power(&heard) > 1e-4, "{stage:?}");
    }
}

#[test]
fn speakers_that_are_no_layout_are_refused() {
    let [left, right] = [at(-30.0, 0.0).to, at(30.0, 0.0).to];
    let new = |places: &[[f32; 3]], bass: &[usize]| CustomLayout::new(places, bass).map(|_| ());
    assert_eq!(new(&[left, right], &[]), Ok(()));
    assert_eq!(new(&[left], &[]), Err(LayoutError::Count(1)));
    assert_eq!(new(&[left; 65], &[]), Err(LayoutError::Count(65)));
    assert_eq!(
        new(&[left, right], &[2]),
        Err(LayoutError::NoSuchSpeaker(2))
    );
    assert_eq!(new(&[left, right], &[1]), Err(LayoutError::BassInFront(1)));
    assert_eq!(
        new(&[left, [0.0; 3]], &[]),
        Err(LayoutError::NoDirection(1))
    );
    assert_eq!(
        new(&[left, [f32::NAN; 3]], &[]),
        Err(LayoutError::NoDirection(1))
    );
    assert_eq!(
        new(&[left, right, left], &[]),
        Err(LayoutError::SamePlace(0, 2))
    );
    // What plays the bass is nowhere, and places are directions.
    assert_eq!(new(&[left, right, [0.0; 3]], &[2]), Ok(()));
    let far = left.map(|side| side * 3.0);
    assert_eq!(
        CustomLayout::new(&[left, right], &[]),
        CustomLayout::new(&[far, right], &[])
    );
}
