//! Sounds that are made: a thing sounds like what it is made of.

use quasar_audio::made::{Body, Matter, Step, Strike};
use quasar_audio::{Clip, RATE};

const SEEDS: u64 = 12;

/// A crate with walls of `wall` metres.
fn crate_of(matter: Matter, side: f32, wall: f32) -> Body {
    Body {
        matter,
        size: [side; 3],
        kilograms: matter.density * 6.0 * side * side * wall,
        held: false,
    }
}

fn dropped(body: Body, speed: f32, seed: u64) -> Clip {
    let bodies = [body, Body::ground(Matter::CONCRETE)];
    Strike {
        bodies,
        speed,
        seed,
    }
    .sound()
}

fn stepped(ground: Matter, force: f32, seed: u64) -> Clip {
    Step {
        ground,
        force,
        seed,
    }
    .sound()
}

/// The usual of what `measure` says of the same thing made from many seeds.
fn usual(make: impl Fn(u64) -> Clip, measure: impl Fn(&[f32]) -> f32) -> f32 {
    let mut all: Vec<f32> = (0..SEEDS)
        .map(|seed| measure(&make(seed).channel(0)))
        .collect();
    all.sort_unstable_by(f32::total_cmp);
    all[all.len() / 2]
}

fn peak(wave: &[f32]) -> f32 {
    wave.iter().fold(0.0, |most, s| most.max(s.abs()))
}

fn energy(wave: &[f32]) -> f32 {
    wave.iter().map(|s| s * s).sum()
}

/// Seconds until all but a thousandth of it has been heard.
fn length(wave: &[f32]) -> f32 {
    let all = energy(wave);
    let mut left = all;
    let end = wave.iter().position(|s| {
        left -= s * s;
        left < all * 1.0e-3
    });
    end.unwrap_or(wave.len()) as f32 / RATE as f32
}

/// The middle of its pitches in hertz: how fast it changes against how loud
/// it is.
fn pitch(wave: &[f32]) -> f32 {
    let change: f32 = wave.windows(2).map(|s| (s[1] - s[0]).powi(2)).sum();
    (change / energy(wave)).sqrt() * RATE as f32 / std::f32::consts::TAU
}

#[test]
fn metal_rings_longer_than_glass_glass_than_wood_and_rubber_hardly() {
    let matters = [Matter::METAL, Matter::GLASS, Matter::WOOD, Matter::RUBBER];
    let lengths = matters.map(|matter| {
        // One knock, without the ones after it.
        let struck = |seed| {
            let mut body = crate_of(matter, 0.4, 0.008);
            body.held = false;
            dropped(body, 0.5, seed)
        };
        usual(struck, length)
    });
    assert!(lengths[0] > 1.3 * lengths[1], "{lengths:?}");
    assert!(lengths[1] > 1.3 * lengths[2], "{lengths:?}");
    assert!(lengths[2] > lengths[3], "{lengths:?}");
}

#[test]
fn harder_is_louder_and_brighter() {
    let body = crate_of(Matter::WOOD, 0.5, 0.015);
    let of =
        |speed: f32, measure: fn(&[f32]) -> f32| usual(|seed| dropped(body, speed, seed), measure);
    let loud = [0.3, 1.5, 8.0].map(|speed| of(speed, peak));
    assert!(
        loud[1] > 1.4 * loud[0] && loud[2] > 1.4 * loud[1],
        "{loud:?}"
    );
    let bright = [0.3, 8.0].map(|speed| of(speed, pitch));
    assert!(bright[1] > 1.1 * bright[0], "{bright:?}");
}

#[test]
fn a_small_thing_is_higher_than_a_large_one_and_softer() {
    let of = |side: f32, measure: fn(&[f32]) -> f32| {
        let body = crate_of(Matter::METAL, side, 0.02 * side);
        usual(|seed| dropped(body, 2.0, seed), measure)
    };
    let pitches = [0.1, 0.3, 1.0].map(|side| of(side, pitch));
    assert!(pitches[0] > 1.5 * pitches[1], "{pitches:?}");
    assert!(pitches[1] > 1.3 * pitches[2], "{pitches:?}");
    assert!(of(1.0, peak) > 1.3 * of(0.1, peak));
}

/// Loose ground is heard all through a step, and hard ground mostly as
/// two knocks.
#[test]
fn loose_ground_crunches_and_hard_ground_clicks() {
    // How much of it comes while the foot rolls from the heel to the toe.
    let between = |wave: &[f32]| {
        let [from, to] = [0.03, 0.12].map(|at| (at * RATE as f32) as usize);
        energy(&wave[from..to]) / energy(wave)
    };
    let of = |ground| usual(|seed| stepped(ground, 0.5, seed), between);
    let hard = of(Matter::METAL)
        .max(of(Matter::CONCRETE))
        .max(of(Matter::STONE));
    for loose in [Matter::GRAVEL, Matter::SAND, Matter::SNOW, Matter::GRASS] {
        let loose = of(loose);
        assert!(loose > 1.25 * hard, "{loose} {hard}");
    }
    // And each its own way.
    let pitch = |ground| usual(|seed| stepped(ground, 0.5, seed), pitch);
    let [mud, snow, sand] = [Matter::MUD, Matter::SNOW, Matter::SAND].map(pitch);
    assert!(1.5 * mud < snow && 1.5 * snow < sand, "{mud} {snow} {sand}");
}

#[test]
fn a_running_foot_is_louder_than_a_sneaking_one() {
    for ground in [Matter::WOOD, Matter::GRAVEL, Matter::METAL, Matter::EARTH] {
        let [sneak, run] = [0.0, 1.0].map(|force| usual(|seed| stepped(ground, force, seed), peak));
        assert!(run > 1.5 * sneak, "{sneak} {run}");
    }
}

#[test]
fn the_same_numbers_make_the_same_sound_and_another_seed_another() {
    let body = crate_of(Matter::WOOD, 0.5, 0.015);
    let of = |seed| dropped(body, 2.0, seed).channel(0);
    assert_eq!(of(3), of(3));
    assert_ne!(of(3), of(4));
    let of = |seed| stepped(Matter::SNOW, 0.5, seed).channel(0);
    assert_eq!(of(3), of(3));
    assert_ne!(of(3), of(4));
}

/// What a game may ask for by mistake is a sound too, within what a sound is.
#[test]
fn no_size_weight_or_speed_breaks_it() {
    for matter in [Matter::METAL, Matter::RUBBER, Matter::SNOW] {
        for side in [0.0, 0.001, 0.3, 500.0] {
            for kilograms in [0.0, 0.01, 50.0, 1.0e9] {
                for speed in [0.0, 1.0, 1.0e5] {
                    let size = [side, 0.2, side];
                    let body = Body {
                        matter,
                        size,
                        kilograms,
                        held: false,
                    };
                    let wave = dropped(body, speed, 7).channel(0);
                    let case = format!("{side} m, {kilograms} kg, {speed} m/s");
                    assert!(!wave.is_empty(), "{case}");
                    assert!(wave.iter().all(|s| s.abs() <= 1.0), "{case}");
                    assert!(wave.len() <= 5 * RATE as usize, "{case}");
                }
            }
        }
    }
}
