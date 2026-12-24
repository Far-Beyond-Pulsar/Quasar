//! Sounds around the head: when, how loud and how coloured each ear gets
//! them, and what the buses and the room make of that.

use std::sync::Arc;

use quasar_audio::{
    Air, BLOCK, Bus, BusControl, Clip, Compressor, Desk, Mixer, MixerHandle, Placed, RATE, Range,
    Sound, Stage, Start, Voice, VoiceControl,
};

const RIGHT: [f32; 3] = [1.0, 0.0, 0.0];
const AHEAD: [f32; 3] = [0.0, 0.0, -1.0];

/// A mixer for headphones, with nothing on its way.
fn headphones() -> (Mixer, MixerHandle) {
    let (mut mixer, handle) = Mixer::new(64);
    handle.set_stage(Stage::Headphones);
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

fn at(to: [f32; 3]) -> Placed {
    Placed { level: 1.0, to }
}

/// Hiss from always the same dice.
fn hiss(level: f32) -> Vec<f32> {
    let mut dice = 1u32;
    let mut roll = || {
        dice ^= dice << 13;
        dice ^= dice >> 17;
        dice ^= dice << 5;
        (dice as f32 / u32::MAX as f32 * 2.0 - 1.0) * level
    };
    (0..RATE as usize).map(|_| roll()).collect()
}

/// The left and the right ear over the next `blocks`.
fn hear(mixer: &mut Mixer, blocks: usize) -> [Vec<f32>; 2] {
    let mut heard = [Vec::new(), Vec::new()];
    for _ in 0..blocks {
        for (heard, ear) in heard.iter_mut().zip(mixer.block()) {
            heard.extend(ear);
        }
    }
    heard
}

fn loudness(samples: &[f32]) -> f32 {
    let power: f32 = samples.iter().map(|s| s * s).sum();
    10.0 * (power / samples.len() as f32).log10()
}

/// How loud the pitches from `low` to `high` hertz are, by a transform of
/// some of them.
fn band(samples: &[f32], low: f32, high: f32) -> f32 {
    let samples = &samples[..8192];
    let steps = 60;
    let power: f32 = (0..steps)
        .map(|step| {
            let hertz = low * (high / low).powf(step as f32 / steps as f32);
            let turn = std::f32::consts::TAU * hertz / RATE as f32;
            let (mut a, mut b) = (0.0, 0.0);
            for (i, sample) in samples.iter().enumerate() {
                let window = (std::f32::consts::PI * i as f32 / 8192.0).sin();
                a += sample * window * (turn * i as f32).cos();
                b += sample * window * (turn * i as f32).sin();
            }
            a * a + b * b
        })
        .sum();
    10.0 * power.log10()
}

/// Samples the left ear is behind the right, by where the two are most alike.
fn behind([left, right]: &[Vec<f32>; 2]) -> i32 {
    let alike = |late: i32| -> f32 {
        let from = 100..left.len() - 100;
        from.map(|i| left[(i as i32 + late) as usize] * right[i])
            .sum()
    };
    (-60..=60)
        .max_by(|a, b| alike(*a).total_cmp(&alike(*b)))
        .unwrap()
}

#[test]
fn a_sound_at_the_right_is_sooner_and_louder_in_the_right_ear() {
    let (mut mixer, handle) = headphones();
    let sound = play(&handle, &hiss(0.1), at(RIGHT));
    hear(&mut mixer, 4);
    let heard = hear(&mut mixer, 60);
    // A head is about 18 cm wide, and sound goes around it: 0.6 to 0.8 ms.
    assert!((29..=38).contains(&behind(&heard)), "{}", behind(&heard));
    let shadow = |low, high| band(&heard[1], low, high) - band(&heard[0], low, high);
    let (bass, treble) = (shadow(100.0, 300.0), shadow(4_000.0, 8_000.0));
    assert!(bass < 6.0 && treble > 15.0, "{bass} and {treble} dB");

    // The other way around for one at the left, to the sample.
    sound.place(at([-1.0, 0.0, 0.0]));
    hear(&mut mixer, 4);
    let heard = hear(&mut mixer, 60);
    assert!((-38..=-29).contains(&behind(&heard)), "{}", behind(&heard));
}

#[test]
fn front_back_above_and_below_sound_different() {
    let around = [AHEAD, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]];
    let heard = around.map(|to| {
        let (mut mixer, handle) = headphones();
        play(&handle, &hiss(0.1), at(to));
        hear(&mut mixer, 4);
        let heard = hear(&mut mixer, 60);
        assert_eq!(behind(&heard), 0, "{to:?}");
        assert!((loudness(&heard[0]) - loudness(&heard[1])).abs() < 0.2);
        heard[0].clone()
    });
    let colour = |samples: &[f32]| {
        [(2_000.0, 4_000.0), (4_000.0, 8_000.0), (8_000.0, 14_000.0)]
            .map(|(low, high)| band(samples, low, high) - band(samples, 200.0, 800.0))
    };
    let plain = loudness(&hiss(0.1));
    for (a, one) in heard.iter().enumerate() {
        // Hiss is mostly treble, of which the measured ears get 6 dB less from
        // behind than from ahead, and a little less still from below.
        let quieter = plain - loudness(one);
        assert!((-3.0..7.0).contains(&quieter), "{quieter} dB");
        for other in &heard[a + 1..] {
            let (one, other) = (colour(one), colour(other));
            let apart = one.iter().zip(other).map(|(a, b)| (a - b).abs());
            assert!(apart.fold(0.0, f32::max) > 3.0, "{one:?} and {other:?}");
        }
    }
}

#[test]
fn a_sound_with_no_place_is_as_it_was_made() {
    let wave = hiss(0.1);
    let (mut mixer, handle) = headphones();
    play(&handle, &wave, Placed::centred(1.0));
    let headphones = hear(&mut mixer, 40);
    let (mut mixer, handle) = Mixer::new(8);
    play(&handle, &wave, Placed::centred(1.0));
    assert_eq!(headphones, hear(&mut mixer, 40));
}

#[test]
fn a_head_that_turns_and_a_sound_that_jumps_do_not_click() {
    let (mut mixer, handle) = headphones();
    let tone = |i: usize| (i as f32 * 300.0 * std::f32::consts::TAU / RATE as f32).sin() * 0.3;
    let wave: Vec<f32> = (0..RATE as usize).map(tone).collect();
    let sound = play(&handle, &wave, at(AHEAD));
    hear(&mut mixer, 4);
    // The steepest a tone of that loudness gets, and what a crossfade adds.
    let jump = |heard: &[Vec<f32>; 2]| {
        let steps = heard.iter().flat_map(|ear| ear.windows(2));
        steps.fold(0.0f32, |most, w| most.max((w[1] - w[0]).abs()))
    };
    let still = jump(&hear(&mut mixer, 40));
    for turn in 0..200 {
        // A full turn in a second.
        let angle = turn as f32 * BLOCK as f32 / RATE as f32 * std::f32::consts::TAU;
        sound.place(at([angle.sin(), 0.0, -angle.cos()]));
        let turning = jump(&hear(&mut mixer, 1));
        assert!(turning < still * 2.5, "{turn}: {turning}, {still} still");
    }
    for to in [RIGHT, [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3], AHEAD] {
        sound.place(at(to));
        let jumping = jump(&hear(&mut mixer, 3));
        assert!(jumping < still * 2.5, "{to:?}: {jumping}, {still} still");
    }
}

#[test]
fn a_bus_does_to_every_direction_what_it_does_to_the_plain_sound() {
    let master = Bus::new(BusControl::new(0), 0);
    let mut bus = Bus::new(BusControl::new(1), 0);
    bus.volume = -6.0;
    bus.range = Range {
        low_pass: 1_000.0,
        ..Range::default()
    };
    let control = Arc::clone(&bus.control);
    let heard = |bus: Bus, to: [f32; 3]| {
        let (mut mixer, handle) = headphones();
        handle.set_desk(Desk::new(vec![master.clone(), bus], Vec::new(), Vec::new()));
        play(&handle, &hiss(0.1), at(to)).set_bus(1);
        hear(&mut mixer, 30);
        hear(&mut mixer, 60)[1].clone()
    };
    for to in [RIGHT, AHEAD, [0.0, 1.0, 0.0]] {
        let (before, after) = (
            heard(Bus::new(BusControl::new(1), 0), to),
            heard(bus.clone(), to),
        );
        let less = |low, high| band(&after, low, high) - band(&before, low, high);
        let (bass, treble) = (less(100.0, 300.0), less(8_000.0, 10_000.0));
        assert!((bass + 6.0).abs() < 0.3, "{to:?}: {bass} dB");
        assert!(treble < -35.0, "{to:?}: {treble} dB");
    }
    // Its meter shows the side a sound is at.
    let (mut mixer, handle) = headphones();
    handle.set_desk(Desk::new(vec![master, bus], Vec::new(), Vec::new()));
    play(&handle, &hiss(0.1), at(RIGHT)).set_bus(1);
    hear(&mut mixer, 60);
    let [left, right] = control.peak();
    assert!(right > 1.4 * left && left > 0.0, "{left} and {right}");
}

#[test]
fn a_compressor_holds_a_loud_sound_down_wherever_it_is() {
    for to in [RIGHT, AHEAD] {
        let (mut mixer, handle) = headphones();
        let control = BusControl::new(0);
        let mut bus = Bus::new(Arc::clone(&control), 0);
        bus.compressor = Some(Compressor {
            above: -30.0,
            ratio: 4.0,
            attack: 0.005,
            release: 0.1,
            makeup: 0.0,
        });
        handle.set_desk(Desk::new(vec![bus], Vec::new(), Vec::new()));
        play(&handle, &hiss(0.3), at(to));
        hear(&mut mixer, 60);
        // 20 dB over, of which a quarter is left; the ear next to a sound gets
        // it up to 6 dB louder.
        let taken = control.squeezed_db();
        assert!((-20.0..-11.0).contains(&taken), "{to:?}: {taken} dB");
    }
}

#[test]
fn a_room_is_heard_from_all_around() {
    let ears = |stage| {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_stage(stage);
        handle.set_room([1.5; 3]);
        hear(&mut mixer, 8);
        play(&handle, &hiss(0.1), Placed::centred(0.0)).set_air(Air {
            room: 0.5,
            ..Air::CLEAR
        });
        hear(&mut mixer, 200);
        hear(&mut mixer, 100)
    };
    let [left, right] = ears(Stage::Headphones);
    let speakers = ears(Stage::Speakers);
    let apart = loudness(&left) - loudness(&speakers[0]);
    assert!(apart.abs() < 2.0, "{apart} dB from speakers");
    let both: f32 = left.iter().zip(&right).map(|(l, r)| l * r).sum();
    let each = |ear: &[f32]| ear.iter().map(|s| s * s).sum::<f32>().sqrt();
    let alike = both / (each(&left) * each(&right));
    assert!(alike < 0.5, "the ears hear {alike} the same");
}

#[test]
fn what_plays_goes_on_when_the_player_takes_off_the_headphones() {
    let (mut mixer, handle) = headphones();
    let sound = play(&handle, &hiss(0.1), at(RIGHT));
    let before = loudness(&hear(&mut mixer, 40)[1]);
    handle.set_stage(Stage::Speakers);
    // Out and in again.
    hear(&mut mixer, 10);
    let [left, right] = hear(&mut mixer, 40);
    assert!(loudness(&right) > before - 6.0);
    assert!(left.iter().all(|sample| sample.abs() < 1e-6));
    assert_eq!(sound.seconds(), (90 * BLOCK) as f64 / f64::from(RATE));
}
