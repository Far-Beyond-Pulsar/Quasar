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
