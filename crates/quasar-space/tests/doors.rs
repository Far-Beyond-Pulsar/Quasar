//! What a door that moves does to a sound behind it.

mod level;

use level::{Block, block, map};
use quasar_space::{Heard, Map, Mover, Search, Shut, Stuff};

/// Two rooms 3 m high beside a wall at x = 16, 20 cm thick, with a doorway 1 m
/// wide and 2.1 m high at each of `doorways` along z.
fn rooms(doorways: &[f64]) -> Map {
    let mut walls: Vec<Block> = Vec::new();
    let mut from = 0.0;
    for at in doorways {
        walls.push(block([16.0, 0.0, from], [16.25, 3.0, at - 0.5]));
        walls.push(block([16.0, 2.1, at - 0.5], [16.25, 3.0, at + 0.5]));
        from = at + 0.5;
    }
    walls.push(block([16.0, 0.0, from], [16.25, 3.0, 32.0]));
    map(&walls, 3.0, 2)
}

/// A leaf 4 cm thick on a hinge at the right of the doorway at `z`, `open`
/// degrees into the room at larger x.
fn door(z: f64, open: f64) -> Mover {
    let (sin, cos) = open.to_radians().sin_cos();
    let half = 0.48;
    Mover {
        stuff: Stuff::WOOD,
        centre: [16.125 + half * sin, 1.03, z - 0.49 + half * cos],
        half: [
            [(half * sin) as f32, 0.0, (half * cos) as f32],
            [0.0, 1.02, 0.0],
            [(0.02 * cos) as f32, 0.0, (-0.02 * sin) as f32],
        ],
    }
}

fn hear(map: &Map, movers: &[Mover], sound: [f64; 3]) -> Heard {
    let shut = map.shut(movers.iter().copied());
    Search::new(map, shut, [12.0, 1.6, 10.0], 64.0).hear(map, sound)
}

#[test]
fn a_door_is_heard_to_open_bit_by_bit() {
    let map = rooms(&[10.0]);
    // In line with the doorway, and around its corner.
    for sound in [[20.0, 1.5, 10.0], [18.0, 1.5, 15.0]] {
        let none = hear(&map, &[], sound);
        let mut last = f32::INFINITY;
        for open in [0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0] {
            let heard = hear(&map, &[door(10.0, open)], sound);
            let more = heard.loss[1] - none.loss[1];
            assert!(
                more <= last + 0.1,
                "{open} degrees: {more} dB, after {last}"
            );
            match open {
                0.0 => assert!((18.0..32.0).contains(&more), "shut: {more} dB"),
                90.0 => assert!(more < 1.0, "open: {more} dB"),
                _ => {}
            }
            last = more;
        }
    }
}

#[test]
fn a_shut_door_is_a_way_around_not_a_wall_away() {
    let sound = [18.0, 1.5, 11.0];
    let near = |heard: Heard, z: f64| {
        let [x, _, at] = heard.from;
        (15.9..16.4).contains(&x) && (at - z).abs() < 0.7
    };
    let map = rooms(&[10.0, 20.0]);
    let open = hear(&map, &[], sound);
    let shut = hear(&map, &[door(10.0, 0.0)], sound);
    assert!(near(open, 10.0) || open.loss == [0.0; 3], "{open:?}");
    assert!(near(shut, 20.0), "by the other door: {shut:?}");
    assert!(shut.loss[1] > open.loss[1] + 5.0, "{shut:?}");
    // With both shut it comes through the nearer leaf.
    let both = hear(&map, &[door(10.0, 0.0), door(20.0, 0.0)], sound);
    assert!(
        both.from[2] < 13.0 && both.loss[1] > shut.loss[1],
        "{both:?}"
    );
}

#[test]
fn two_leaves_shut_one_doorway_and_things_do_not() {
    let map = rooms(&[10.0]);
    let sound = [20.0, 1.5, 10.0];
    let leaf = |z: f64| Mover {
        stuff: Stuff::WOOD,
        centre: [16.05, 1.03, z],
        half: [[0.0, 0.0, 0.25], [0.0, 1.02, 0.0], [0.02, 0.0, 0.0]],
    };
    let one = hear(&map, &[leaf(9.75)], sound).loss[1];
    let two = hear(&map, &[leaf(9.75), leaf(10.25)], sound).loss[1];
    assert!(
        (1.0..6.0).contains(&one) && two > 18.0,
        "{one} dB, {two} dB"
    );
    // A crate in the doorway, and a door that stands in the room.
    let half = [[0.35, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.35]];
    let thing = Mover {
        stuff: Stuff::WOOD,
        centre: [16.1, 0.35, 10.0],
        half,
    };
    let away = Mover {
        stuff: Stuff::WOOD,
        centre: [14.0, 1.03, 10.0],
        ..door(10.0, 0.0)
    };
    assert!(map.shut([thing, away]).is_empty());
}

#[test]
fn a_room_rings_longer_with_its_door_shut() {
    let walls = [
        block([3.0, 0.0, 0.0], [3.25, 3.0, 1.0]),
        block([3.0, 2.1, 1.0], [3.25, 3.0, 2.0]),
        block([3.0, 0.0, 2.0], [3.25, 3.0, 16.0]),
        block([0.0, 0.0, 3.0], [3.25, 3.0, 16.0]),
    ];
    let map = map(&walls, 3.0, 1);
    let leaf = Mover {
        stuff: Stuff::WOOD,
        centre: [3.125, 1.03, 1.5],
        half: [[0.0, 0.0, 0.48], [0.0, 1.02, 0.0], [0.02, 0.0, 0.0]],
    };
    let decay = |shut: Shut| map.place(&shut, [1.0, 1.5, 1.5]).unwrap().decay()[1];
    let (open, shut) = (decay(Shut::default()), decay(map.shut([leaf])));
    assert!(shut > open * 1.15, "{open} s, {shut} s");
}

/// A corridor along x, from z = 10 to 11.5 and 2.5 m high, with a room of 8 m
/// at its far end. It has no frame anywhere.
fn corridor() -> Map {
    let walls = [
        block([0.0, 0.0, 0.0], [32.0, 2.5, 10.0]),
        block([0.0, 0.0, 11.5], [20.0, 2.5, 32.0]),
        block([20.0, 0.0, 19.5], [32.0, 2.5, 32.0]),
    ];
    map(&walls, 2.5, 2)
}

/// A leaf that fills the corridor at `x`, but for `open` degrees that it has
/// turned around its middle.
fn across(x: f64, open: f64, width: f64) -> Mover {
    let (sin, cos) = open.to_radians().sin_cos();
    let half = 0.5 * width;
    Mover {
        stuff: Stuff::WOOD,
        centre: [x, 1.2, 10.75],
        half: [
            [(half * sin) as f32, 0.0, (half * cos) as f32],
            [0.0, 1.2, 0.0],
            [(0.02 * cos) as f32, 0.0, (-0.02 * sin) as f32],
        ],
    }
}

#[test]
fn a_door_across_a_corridor_needs_no_frame() {
    let map = corridor();
    let listener = [4.0, 1.6, 10.75];
    let hear = |movers: &[Mover], sound: [f64; 3]| {
        let shut = map.shut(movers.iter().copied());
        Search::new(&map, shut, listener, 64.0).hear(&map, sound)
    };
    // Behind it in the corridor, and around the corner in the room.
    for sound in [[14.0, 1.5, 10.75], [22.0, 1.5, 17.0]] {
        let clear = hear(&[], sound);
        // Wherever it is, also where one box meets the next.
        for x in [6.0, 9.3, 12.0, 13.7] {
            let more = hear(&[across(x, 0.0, 1.44)], sound).loss[1] - clear.loss[1];
            assert!((18.0..32.0).contains(&more), "{more} dB at {x}");
        }
        let mut last = f32::INFINITY;
        for open in [0.0, 15.0, 30.0, 45.0, 60.0, 90.0] {
            let more = hear(&[across(9.3, open, 1.44)], sound).loss[1] - clear.loss[1];
            assert!(more <= last + 0.1, "{open} degrees: {more} dB");
            last = more;
        }
        // Once it is off its walls it does not jump on the way.
        let at = |open: f64| hear(&[across(9.3, open, 1.44)], sound).loss[1];
        for open in 35..89 {
            let step = at(f64::from(open)) - at(f64::from(open + 1));
            assert!(step.abs() < 1.0, "{open} degrees: {step} dB");
        }
        assert!(last < 0.5, "it is open: {last} dB");
        // Two leaves are one door, and half a door is half open.
        let leaf = |z: f64| Mover {
            centre: [9.3, 1.2, z],
            ..across(9.3, 0.0, 0.72)
        };
        let two = hear(&[leaf(10.38), leaf(11.12)], sound).loss[1] - clear.loss[1];
        let one = hear(&[leaf(10.38)], sound).loss[1] - clear.loss[1];
        assert!(two > 18.0 && one < 4.0, "{two} dB, {one} dB");
    }
    // It is in front of nothing that is on this side of it.
    assert_eq!(
        hear(&[across(9.3, 0.0, 1.44)], [8.0, 1.5, 10.5]).loss,
        [0.0; 3]
    );
    // Its side of the search is anew when it moves on.
    let at = |x: f64| map.shut([across(x, 0.0, 1.44)]);
    assert!(at(9.3).is_like(&at(9.31)) && !at(9.3).is_like(&at(10.3)));
    assert!(!at(9.3).is_like(&Shut::default()));
}

#[test]
fn a_door_that_stands_alone_beside_a_pillar_shuts_nothing() {
    // The pillar cuts the hall into boxes, some as narrow as it is.
    let pillar = block([15.5, 0.0, 14.0], [16.5, 4.0, 15.0]);
    let map = map(&[pillar], 4.0, 2);
    for [x, z] in [[16.0, 9.0], [16.0, 20.0], [11.0, 14.5], [21.0, 14.5]] {
        for (turned, to) in [(0.0, [3.0, 0.0]), (90.0, [0.0, 3.0])] {
            let alone = Mover {
                centre: [x, 1.2, z],
                ..across(x, turned, 1.0)
            };
            let search = Search::new(&map, map.shut([alone]), [x - to[0], 1.6, z - to[1]], 64.0);
            let loss = search.hear(&map, [x + to[0], 1.5, z + to[1]]).loss[1];
            assert!(loss < 0.5, "at {x}, {z}, turned {turned}: {loss} dB");
        }
    }
}
