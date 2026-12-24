//! The ways sound takes, against the exact shortest ones.

mod level;

use std::sync::Arc;

use level::{Random, block, exact, map, rooms};
use quasar_space::{Arrival, COLUMN, COLUMNS, Map, Search, Shut, Tile};

/// Metres from the listener to the end of an arrival.
fn length(arrival: &Arrival, listener: [f64; 3]) -> f64 {
    let leg: f64 = (0..3)
        .map(|i| (arrival.from[i] - listener[i]).powi(2))
        .sum();
    leg.sqrt() + arrival.before
}

#[test]
fn sound_comes_the_shortest_way_through_rooms() {
    let (mut off, mut turned, mut missed, mut all) = (Vec::new(), Vec::new(), 0, 0);
    for seed in 1..=12 {
        let walls = rooms(6, seed);
        let map = map(&walls, 4.0, 3);
        let mut random = Random(seed * 31 + 5);
        let clear = |p: &[f64; 2]| {
            let near = |b: &level::Block| {
                (0..2).all(|i| b.min[i * 2] - 0.15 < p[i] && p[i] < b.max[i * 2] + 0.15)
            };
            !walls.iter().any(near)
        };
        let mut place = || loop {
            let p = [random.next(0.5, 47.5), random.next(0.5, 47.5)];
            if clear(&p) {
                return p;
            }
        };
        let here = place();
        let sounds: Vec<_> = (0..200).map(|_| place()).collect();
        let listener = [here[0], 1.6, here[1]];
        let search = Search::new(&map, Shut::default(), listener, 200.0);
        for (sound, (want, first)) in sounds.iter().zip(exact(&walls, here, &sounds)) {
            let heard = search.arrival(&map, [sound[0], 1.6, sound[1]]);
            if !want.is_finite() {
                assert!(heard.is_none(), "seed {seed}: no way leads to {sound:?}");
                continue;
            }
            all += 1;
            let Some(heard) = heard else {
                missed += 1;
                continue;
            };
            off.push((length(&heard, listener) - want).abs());
            let angle = |p: [f64; 2]| (p[1] - here[1]).atan2(p[0] - here[0]);
            let turn = (angle([heard.from[0], heard.from[2]]) - angle(first)).to_degrees();
            turned.push(((turn + 540.0).rem_euclid(360.0) - 180.0).abs());
        }
    }
    off.sort_by(f64::total_cmp);
    turned.sort_by(f64::total_cmp);
    let at = |v: &[f64], share: f64| v[(v.len() as f64 * share) as usize];
    let said = format!(
        "{missed} of {all} missed; metres off: median {:.3}, 95% {:.3}, 99% {:.3}; degrees: median {:.2}, 95% {:.2}, 99% {:.2}",
        at(&off, 0.5),
        at(&off, 0.95),
        at(&off, 0.99),
        at(&turned, 0.5),
        at(&turned, 0.95),
        at(&turned, 0.99)
    );
    println!("{said}");
    assert!(
        missed == 0 && at(&off, 0.99) < 0.3 && at(&turned, 0.95) < 3.0,
        "{said}"
    );
}

#[test]
fn nothing_in_between_is_a_straight_line() {
    let map = map(&[], f64::INFINITY, 4);
    let listener = [10.0, 1.6, 12.0];
    let search = Search::new(&map, Shut::default(), listener, 80.0);
    for sound in [[11.0, 1.6, 12.0], [50.0, 9.0, 60.0], [10.0, 0.2, 40.0]] {
        let heard = search.arrival(&map, sound).expect("it is heard");
        assert_eq!(
            (heard.from, heard.before, heard.loss),
            (sound, 0.0, [0.0; 3])
        );
    }
    assert_eq!(
        search.arrival(&map, [63.0, 100.0, 63.0]),
        None,
        "out of reach"
    );
}

#[test]
fn sound_goes_over_a_wall_or_around_it_whichever_is_shorter() {
    // Outdoors, 3 m high and 20 m long.
    let wall = block([20.0, 0.0, 10.0], [20.5, 3.0, 30.0]);
    let map = map(&[wall], f64::INFINITY, 3);
    let over = {
        let search = Search::new(&map, Shut::default(), [15.0, 1.6, 20.0], 80.0);
        search.arrival(&map, [25.0, 1.6, 20.0]).unwrap()
    };
    assert!((over.from[1] - 3.0).abs() < 0.05, "over the top: {over:?}");
    assert!((over.from[0] - 20.0).abs() < 0.2, "{over:?}");
    assert_eq!(over.bends, 2);
    let around = {
        let search = Search::new(&map, Shut::default(), [19.0, 1.6, 10.5], 80.0);
        search.arrival(&map, [21.5, 1.6, 10.5]).unwrap()
    };
    assert!(
        (around.from[2] - 10.0).abs() < 0.2,
        "around the end: {around:?}"
    );
    assert!((around.from[1] - 1.6).abs() < 0.1, "{around:?}");
}

/// A plank that leans, half a metre thick and with nothing under it. The rooms
/// under it reach a little into the one it stands in.
#[test]
fn a_search_does_not_go_in_circles_around_a_ramp() {
    let slope = 20f64.to_radians();
    let strips = (0..80).map(|i| {
        let x = 11.25 + f64::from(i) * COLUMN;
        let middle = 2.5 + (x + COLUMN / 2.0 - 16.0) * slope.tan();
        let half = 0.25 / slope.cos();
        let (min, max) = ([x, middle - half, 21.5], [x + COLUMN, middle + half, 26.5]);
        block(min, max)
    });
    let map = map(&strips.collect::<Vec<_>>(), f64::INFINITY, 4);
    for listener in [[16.0, 15.0, 52.0], [16.0, 1.7, 52.0], [3.0, 1.7, 3.0]] {
        let search = Search::new(&map, Shut::default(), listener, 80.0);
        let (_, beams) = search.size();
        assert!(beams < 10_000, "{beams} beams from {listener:?}");
        let under = search.arrival(&map, [19.0, 1.0, 24.0]).unwrap();
        assert!(under.bends < 3, "{under:?}");
    }
}

#[test]
fn sound_comes_down_the_stairwell() {
    // Two storeys joined by a hole in the floor between them.
    let floor = [
        block([0.0, 3.0, 0.0], [10.0, 3.3, 16.0]),
        block([12.0, 3.0, 0.0], [16.0, 3.3, 16.0]),
        block([10.0, 3.0, 2.0], [12.0, 3.3, 16.0]),
    ];
    let map = map(&floor, 6.3, 1);
    let search = Search::new(&map, Shut::default(), [4.0, 1.6, 8.0], 60.0);
    let heard = search
        .arrival(&map, [4.0, 4.9, 8.0])
        .expect("the hole lets it through");
    assert!(
        (heard.from[1] - 3.0).abs() < 0.1,
        "it bends at the edge of the hole: {heard:?}"
    );
    assert!(
        (9.8..12.1).contains(&heard.from[0]) && heard.from[2] < 2.2,
        "{heard:?}"
    );
    let direct = search.arrival(&map, [8.0, 0.5, 3.0]).unwrap();
    assert!(direct.is_direct());
}

#[test]
fn a_wall_muffles_and_a_doorway_says_where() {
    // A wall with a doorway 6 m to the side of both.
    let wall = [
        block([10.0, 0.0, 0.0], [10.25, 3.0, 8.0]),
        block([10.0, 0.0, 9.0], [10.25, 3.0, 16.0]),
    ];
    let open = map(&wall, 3.0, 1);
    let (listener, sound) = ([8.0, 1.6, 3.0], [12.0, 1.6, 3.0]);
    let heard = Search::new(&open, Shut::default(), listener, 60.0).hear(&open, sound);
    assert!(heard.from[2] > 7.8, "through the doorway: {heard:?}");
    assert!((5.0..7.0).contains(&heard.before), "{heard:?}");
    assert!(heard.loss[0] > 6.0 && heard.loss.is_sorted(), "{heard:?}");

    let shut = map(&[block([10.0, 0.0, 0.0], [10.25, 3.0, 16.0])], 3.0, 1);
    let through = Search::new(&shut, Shut::default(), listener, 60.0).hear(&shut, sound);
    assert_eq!((through.from, through.before), (sound, 0.0));
    assert!(through.loss[1] > heard.loss[1] + 10.0, "{through:?}");
}

#[test]
fn what_is_far_away_comes_in_by_the_door_too() {
    // A house with its door to the south, and thunder in the north.
    let house = [
        block([20.0, 0.0, 20.0], [28.0, 3.0, 20.25]),
        block([20.0, 0.0, 20.0], [20.25, 3.0, 28.0]),
        block([27.75, 0.0, 20.0], [28.0, 3.0, 28.0]),
        block([20.0, 0.0, 27.75], [23.0, 3.0, 28.0]),
        block([24.0, 0.0, 27.75], [28.0, 3.0, 28.0]),
        block([20.0, 3.0, 20.0], [28.0, 3.2, 28.0]),
    ];
    let map = map(&house, f64::INFINITY, 4);
    let inside = Search::new(&map, Shut::default(), [27.0, 1.6, 26.0], 30.0);
    let thunder = inside.hear(&map, [30.0, 40.0, 2_000.0]);
    assert!((23.5..24.5).contains(&thunder.from[0]), "{thunder:?}");
    assert!(thunder.before > 1_900.0, "{thunder:?}");
    let outside = Search::new(&map, Shut::default(), [24.0, 1.6, 34.0], 30.0);
    let place = [30.0, 40.0, 2_000.0];
    assert_eq!(outside.hear(&map, place), quasar_space::Heard::clear(place));
}

/// A level that ends, or whose next part still loads: open air with no floor.
#[test]
fn sound_crosses_where_there_is_not_even_a_floor() {
    let wall = block([20.0, 0.0, 0.0], [20.5, 4.0, 12.0]);
    let sky = f64::INFINITY;
    let tiles = (0..4).map(|x| {
        let tile = match x {
            0 => Tile::open(f64::NEG_INFINITY),
            // Its floor ends in the middle.
            2 => Tile::new(|column| {
                for at in 0..COLUMNS * COLUMNS {
                    let floor = if at % COLUMNS < 64 {
                        0.0
                    } else {
                        f64::NEG_INFINITY
                    };
                    column(&[[floor, sky]]);
                }
            }),
            _ => level::tile(&[wall], sky, [x, 0]),
        };
        ([x, 0], Arc::new(tile))
    });
    let map = Map::new(tiles);
    // From over nothing, and from the last of the floor.
    for listener in [[4.0, 1.6, 8.0], [38.0, 1.6, 8.0]] {
        let search = Search::new(&map, Shut::default(), listener, 80.0);
        for sound in [[6.0, 1.6, 3.0], [42.0, 1.6, 8.0], [60.0, 1.6, 8.0]] {
            let heard = search.hear(&map, sound);
            let is_behind = (listener[0] < 20.0) != (sound[0] < 20.0);
            assert_eq!(
                heard.loss[1] > 1.0,
                is_behind,
                "{listener:?} {sound:?}: {heard:?}"
            );
            assert!(heard.loss.iter().all(|loss| loss.is_finite()), "{heard:?}");
        }
    }
}
