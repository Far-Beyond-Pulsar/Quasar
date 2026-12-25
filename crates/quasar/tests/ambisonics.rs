//! Ambisonic sounds ([`Voice::ambisonic`]) on speakers and headphones.

use std::sync::Arc;

use quasar_audio::{
    Clip, CustomLayout, Mixer, MixerHandle, Placed, RATE, Sound, Stage, Start, Surround, Voice,
    VoiceControl,
};
use quasar_dsp::ambisonics::{channels, encode_direction};

const AHEAD: [f32; 3] = [0.0, 0.0, -1.0];
const LEFT: [f32; 3] = [-1.0, 0.0, 0.0];
/// Half a turn about the up axis.
const ABOUT: [[f32; 3]; 3] = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];

fn mixer(stage: Stage) -> (Mixer, MixerHandle) {
    let (mut mixer, handle) = Mixer::new(8);
    handle.set_stage(stage);
    for _ in 0..8 {
        mixer.block();
    }
    (mixer, handle)
}

/// A looping tone from the direction `from`, as AmbiX of `order`.
fn play(handle: &MixerHandle, order: usize, from: [f32; 3]) -> Arc<VoiceControl> {
    let mut gains = vec![0.0; channels(order)];
    encode_direction(order, from, &mut gains);
    // Noise: the head tells the ears apart mostly in high pitches.
    let mut seed = 1u32;
    let noise: Vec<f32> = (0..RATE)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect();
    let signals: Vec<Vec<f32>> = gains
        .iter()
        .map(|gain| noise.iter().map(|s| s * gain * 0.25).collect())
        .collect();
    let signals: Vec<&[f32]> = signals.iter().map(Vec::as_slice).collect();
    let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
    let start = Start {
        looping: true,
        ..Start::default()
    };
    let sound = Sound::Clip(Arc::new(Clip::new(&signals)));
    let voice = Voice::ambisonic(Arc::clone(&control), sound, start).expect("a whole order");
    assert!(handle.play(voice));
    control
}

/// The power on the left and right of what comes next, once it has settled: of
/// the two ears, or of all the speakers to each side.
fn powers(mixer: &mut Mixer, stage: Stage) -> [f32; 2] {
    // The side of each output, and which output it is.
    let places = match stage {
        Stage::Surround(surround) => surround.places(),
        Stage::Custom(layout) => layout.places().to_vec(),
        _ => vec![LEFT, [1.0, 0.0, 0.0]],
    };
    let sides: Vec<(usize, usize)> = (places.iter().enumerate())
        .filter(|(_, place)| place[0].abs() > 0.1)
        .map(|(at, place)| (usize::from(place[0] > 0.0), at))
        .collect();
    for _ in 0..8 {
        mixer.block();
    }
    let mut powers = [0.0; 2];
    for _ in 0..16 {
        mixer.block();
        for &(side, at) in &sides {
            let samples = mixer.speaker(at).expect("the stage has it");
            powers[side] += samples.iter().map(|s| s * s).sum::<f32>();
        }
    }
    powers
}

/// 64 speakers: a ring at the height of the ears and one above.
fn rings() -> CustomLayout {
    let places: Vec<[f32; 3]> = (0..64)
        .map(|at| {
            let around = ((at / 2) as f32 + 0.5) * std::f32::consts::TAU / 32.0;
            let (sin, cos) = around.sin_cos();
            [sin, (at % 2) as f32 * 0.7, -cos]
        })
        .collect();
    CustomLayout::new(&places, &[]).expect("all apart")
}

#[test]
fn a_direction_is_heard_from_its_side_and_turns_with_the_field() {
    let stages = [
        Stage::Speakers,
        Stage::Surround(Surround::Four),
        Stage::Surround(Surround::Eight),
        Stage::Headphones,
        Stage::Custom(rings()),
    ];
    for stage in stages {
        for order in [1, 3] {
            let (mut mixer, handle) = mixer(stage);
            let control = play(&handle, order, LEFT);
            let [left, right] = powers(&mut mixer, stage);
            assert!(left > 1.3 * right, "{stage:?} {order}: {left} {right}");
            control.set_rotation(ABOUT);
            let [left, right] = powers(&mut mixer, stage);
            assert!(right > 1.3 * left, "{stage:?} {order}: {left} {right}");
        }
    }
}

#[test]
fn what_is_ahead_is_the_same_in_both_ears() {
    for stage in [Stage::Speakers, Stage::Headphones] {
        let (mut mixer, handle) = mixer(stage);
        play(&handle, 2, AHEAD);
        let [left, right] = powers(&mut mixer, stage);
        assert!(left > 0.1, "{stage:?}: {left}");
        assert!(
            (left / right - 1.0).abs() < 0.2,
            "{stage:?}: {left} {right}"
        );
    }
}

#[test]
fn only_whole_orders_are_taken() {
    for count in [1, 2, 3, 5, 8, 25, 26] {
        let signals = vec![&[0.0f32; 16][..]; count];
        let sound = Sound::Clip(Arc::new(Clip::new(&signals)));
        let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
        let voice = Voice::ambisonic(control, sound, Start::default());
        assert_eq!(voice.is_some(), count == 25, "{count}");
    }
}
