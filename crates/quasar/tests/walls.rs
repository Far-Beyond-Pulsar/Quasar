//! What walls throw back of a sound: when, how loud and from where it is
//! heard, and that nothing of it clicks as things move.

use std::sync::Arc;

use quasar_audio::{
    Air, BLOCK, Bus, BusControl, Clip, Desk, LATEST, MOST_THROWN, MOST_WITH_WALLS, Mixer, Placed,
    RATE, Sound, Stage, Start, Thrown, Voice, VoiceControl,
};

const LEFT: [f32; 3] = [-1.0, 0.0, 0.0];
const RIGHT: [f32; 3] = [1.0, 0.0, 0.0];

fn voice(wave: &[f32], placed: Placed, looping: bool) -> (Voice, Arc<VoiceControl>) {
    let control = VoiceControl::new(placed, 1.0, 1.0);
    let start = Start {
        looping,
        mono: true,
        ..Start::default()
    };
    let sound = Sound::Clip(Arc::new(Clip::new(&[wave])));
    (Voice::new(Arc::clone(&control), sound, start), control)
}

fn wall(level: f32, to: [f32; 3], samples: usize) -> Thrown {
    Thrown {
        placed: Placed { level, to },
        late: samples as f32 / RATE as f32,
        air: Air::CLEAR,
    }
}

fn hear(mixer: &mut Mixer, blocks: usize) -> [Vec<f32>; 2] {
    let mut heard = [Vec::new(), Vec::new()];
    for _ in 0..blocks {
        for (heard, ear) in heard.iter_mut().zip(mixer.block()) {
            heard.extend(ear);
        }
    }
    heard
}

/// Where the samples that are heard are, and how loud.
fn clicks(samples: &[f32]) -> Vec<(usize, f32)> {
    let all = samples.iter().copied().enumerate();
    all.filter(|(_, sample)| sample.abs() > 1e-3).collect()
}

fn loudest(samples: &[f32]) -> f32 {
    samples
        .iter()
        .fold(0.0, |most, sample| most.max(sample.abs()))
}

fn tone(hertz: f32) -> Vec<f32> {
    let turn = std::f32::consts::TAU * hertz / RATE as f32;
    (0..RATE as usize)
        .map(|i| (i as f32 * turn).sin())
        .collect()
}

/// A click comes back from each wall when it should, as loud as it should be,
/// on its side, also after the sound itself has ended.
#[test]
fn each_wall_throws_a_click_back_once() {
    let (mut mixer, handle) = Mixer::new(4);
    let mut click = vec![0.0; 40];
    click[7] = 0.5;
    let to = |level, to| Placed { level, to };
    let (voice, control) = voice(&click, to(0.8, LEFT), false);
    control.set_thrown(0, wall(0.4, RIGHT, 1_000));
    control.set_thrown(3, wall(0.2, LEFT, 5_001));
    assert!(handle.play(voice));
    let [left, right] = hear(&mut mixer, 40).map(|ear| clicks(&ear));
    // The limiter looks ahead: all of it is that much later.
    let first = left[0].0;
    // On one side a sound is as loud as on both together.
    let side = std::f32::consts::SQRT_2 * 0.5;
    let near = |heard: &[(usize, f32)], wanted: &[(usize, f32)]| {
        assert_eq!(heard.len(), wanted.len(), "{heard:?}");
        for (heard, wanted) in heard.iter().zip(wanted) {
            assert_eq!(heard.0, first + wanted.0, "{heard:?}");
            assert!(
                (heard.1 - wanted.1 * side).abs() < 1e-3,
                "{heard:?} {wanted:?}"
            );
        }
    };
    near(&left, &[(0, 0.8), (5_001, 0.2)]);
    near(&right, &[(1_000, 0.4)]);
}

/// A dull wall takes the treble of what it throws back, and nothing of the
/// sound itself.
#[test]
fn a_wall_is_as_dull_as_it_is() {
    let through = |hertz: f32| {
        let (mut mixer, handle) = Mixer::new(4);
        let (voice, control) = voice(
            &tone(hertz),
            Placed {
                level: 0.2,
                to: LEFT,
            },
            true,
        );
        let dull = Air {
            middle: 0.5,
            high: 0.3,
            room: 0.0,
        };
        control.set_thrown(
            0,
            Thrown {
                air: dull,
                ..wall(0.2, RIGHT, 700)
            },
        );
        assert!(handle.play(voice));
        hear(&mut mixer, 40);
        let [left, right] = hear(&mut mixer, 40);
        loudest(&right) / loudest(&left)
    };
    assert!(through(100.0) > 0.9);
    let treble = through(8_000.0);
    assert!((0.1..0.3).contains(&treble), "{treble}");
}

/// The largest bend of a tone: what a click is, however quiet.
fn bend(samples: &[f32]) -> f32 {
    let bends = samples.windows(3).map(|w| (w[0] - 2.0 * w[1] + w[2]).abs());
    bends.fold(0.0, f32::max)
}

/// Walls come closer, change and go, and sounds start and end by them: all
/// that is heard is the tone.
#[test]
fn nothing_clicks_as_the_walls_move() {
    for stage in [Stage::Speakers, Stage::Headphones] {
        let (mut mixer, handle) = Mixer::new(4);
        handle.set_stage(stage);
        let (voice, control) = voice(
            &tone(440.0),
            Placed {
                level: 0.0,
                to: LEFT,
            },
            true,
        );
        control.place(Placed {
            level: 2e-4,
            to: LEFT,
        });
        control.set_thrown(0, wall(0.5, RIGHT, 1_000));
        assert!(handle.play(voice));
        hear(&mut mixer, 40);
        let calm = bend(&hear(&mut mixer, 40)[1]);
        let mut worst = 0.0f32;
        let mut run = |thrown: Thrown, blocks| {
            control.set_thrown(0, thrown);
            worst = worst.max(bend(&hear(&mut mixer, blocks)[1]));
        };
        for step in 0..60 {
            run(wall(0.5, RIGHT, 1_000 + step * 9), 3);
        }
        run(wall(0.5, RIGHT, 4_000), 40);
        run(wall(0.5, [0.7, 0.0, -0.7], 4_000), 40);
        run(Thrown::NOTHING, 40);
        run(wall(0.5, RIGHT, 2_000), 40);
        // Any sound's fade bends it about as much again where it starts.
        assert!(worst < 2.0 * calm, "{stage:?}: {worst} against {calm}");
    }
}

/// The other ear hears a wall on its side later, and less.
#[test]
fn walls_are_around_the_head() {
    let (mut mixer, handle) = Mixer::new(4);
    handle.set_stage(Stage::Headphones);
    hear(&mut mixer, 8);
    let mut click = vec![0.0; 40];
    click[7] = 0.5;
    let (voice, control) = voice(
        &click,
        Placed {
            level: 0.5,
            to: LEFT,
        },
        false,
    );
    control.set_thrown(0, wall(0.5, RIGHT, 2_000));
    assert!(handle.play(voice));
    let ears = hear(&mut mixer, 20);
    let first = clicks(&ears[0])[0].0;
    let [left, right] = ears.map(|ear| loudest(&ear[first + 1_500..]));
    assert!(right > 1.5 * left && left > 0.0, "{left} {right}");
}

/// As many sounds as there is room for have walls. One more gets them when
/// another ends.
#[test]
fn walls_are_lent() {
    let (mut mixer, handle) = Mixer::new(64);
    let mut controls = Vec::new();
    for _ in 0..=MOST_WITH_WALLS {
        let (voice, control) = voice(
            &tone(440.0),
            Placed {
                level: 2e-4,
                to: LEFT,
            },
            true,
        );
        for at in 0..MOST_THROWN {
            control.set_thrown(at, wall(0.002, RIGHT, 400));
        }
        assert!(handle.play(voice));
        controls.push(control);
    }
    let one = 0.002 * MOST_THROWN as f32 * std::f32::consts::SQRT_2;
    let mut count = |blocks| {
        hear(&mut mixer, blocks);
        (loudest(&hear(&mut mixer, 10)[1]) / one).round() as usize
    };
    assert_eq!(count(60), MOST_WITH_WALLS);
    controls[0].stop(0.0);
    assert_eq!(count(60), MOST_WITH_WALLS);
    controls[1..].iter().for_each(|control| control.stop(0.0));
    assert_eq!(count(60), 0);
}

/// What is thrown back is the sound's: it is as loud as its bus is, and waits
/// with it.
#[test]
fn walls_are_in_the_bus_of_their_sound() {
    let (mut mixer, handle) = Mixer::new(4);
    let bus = BusControl::new(1);
    let buses = vec![
        Bus::new(BusControl::new(0), 0),
        Bus::new(Arc::clone(&bus), 0),
    ];
    handle.set_desk(Desk::new(buses, Vec::new(), Vec::new()));
    let (voice, control) = voice(
        &tone(440.0),
        Placed {
            level: 0.01,
            to: LEFT,
        },
        true,
    );
    control.set_bus(1);
    control.set_thrown(0, wall(0.2, RIGHT, (LATEST * RATE as f32) as usize));
    assert!(handle.play(voice));
    hear(&mut mixer, 60);
    let open = loudest(&hear(&mut mixer, BLOCK / 8)[1]);
    assert!(open > 0.2, "{open}");
    bus.set_volume(0.0);
    hear(&mut mixer, 60);
    assert!(loudest(&hear(&mut mixer, 10)[1]) < 1e-4);
}
