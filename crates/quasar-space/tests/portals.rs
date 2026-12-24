//! Sound through an opening that leads to another place.

mod level;

use level::{Random, block, map};
use quasar_space::{Beyond, Heard, Map, Opening, Passage, Search, Shut};

const CEILING: f64 = 3.0;
const REACH: f32 = 64.0;

/// A wall across x, 25 cm thick from `x`, with a doorway around z = 8 that is
/// `wide` and 2.2 m high.
fn wall(x: f64, wide: f64) -> Vec<level::Block> {
    let (from, to) = (8.0 - wide / 2.0, 8.0 + wide / 2.0);
    vec![
        block([x, 0.0, 0.0], [x + 0.25, CEILING, from]),
        block([x, 0.0, to], [x + 0.25, CEILING, 48.0]),
        block([x, 2.2, from], [x + 0.25, CEILING, to]),
    ]
}

/// An opening of 2 m by 2.2 m around z = 8, facing along x.
fn opening(x: f64, out: f64) -> Opening {
    Opening {
        centre: [x, 1.1, 8.0],
        axes: [[0.0, 0.0, -out], [0.0, 1.0, 0.0], [out, 0.0, 0.0]],
        half: [1.0, 1.1],
    }
}

struct Level {
    map: Map,
    search: Search,
    listener: [f64; 3],
    beyond: Option<(Beyond, Heard)>,
}

impl Level {
    fn new(map: Map, listener: [f64; 3], passage: Option<Passage>) -> Self {
        let search = Search::new(&map, Shut::default(), listener, REACH);
        let beyond = passage.map(|passage| {
            let way = search.hear(&map, passage.entry.front());
            (Beyond::new(&map, Shut::default(), passage, REACH), way)
        });
        Self {
            map,
            search,
            listener,
            beyond,
        }
    }

    fn hear(&self, place: [f64; 3]) -> Heard {
        let straight = self.search.hear(&self.map, place);
        let Some((beyond, way)) = &self.beyond else {
            return straight;
        };
        let through = beyond.hear(&self.map, self.listener, way, place);
        straight.and(&through, self.listener)
    }
}

/// From the listener: which way, and how far in all.
fn way(heard: &Heard, listener: [f64; 3]) -> ([f64; 3], f64) {
    let to = [0, 1, 2].map(|i| heard.from[i] - listener[i]);
    let long = to.iter().map(|v| v * v).sum::<f64>().sqrt();
    (to.map(|v| v / long), long + heard.before)
}

/// Two rooms with a doorway between them, and the same two far apart with a
/// portal in place of it, sound alike.
#[test]
fn a_portal_sounds_as_a_doorway_does() {
    let mut random = Random(11);
    let door = map(&wall(16.0, 2.0), CEILING, 3);
    // The second room is moved by 24 m, and all in between is solid.
    let shift = 24.0;
    let solid = block([16.0, 0.0, 0.0], [16.0 + shift, CEILING, 48.0]);
    let apart = map(&[solid], CEILING, 5);
    let passage = Passage {
        entry: opening(16.0, -1.0),
        exit: opening(16.0 + shift, 1.0),
    };
    let (mut off, mut count) = (Vec::new(), 0);
    for _ in 0..12 {
        let listener = [random.next(2.0, 15.0), 1.6, random.next(1.0, 15.0)];
        let one = Level::new(door.clone(), listener, None);
        let two = Level::new(apart.clone(), listener, Some(passage));
        for _ in 0..25 {
            let place = [random.next(17.0, 30.0), 1.5, random.next(1.0, 15.0)];
            let moved = [place[0] + shift, place[1], place[2]];
            let (one, two) = (one.hear(place), two.hear(moved));
            let ((a, near), (b, far)) = (way(&one, listener), way(&two, listener));
            let turned: f64 = (0..3).map(|i| a[i] * b[i]).sum::<f64>().clamp(-1.0, 1.0);
            let loss = (one.loss[1] - two.loss[1]).abs();
            off.push((turned.acos().to_degrees(), (near - far).abs(), loss));
            count += 1;
        }
    }
    let worst = |pick: fn(&(f64, f64, f32)) -> f64| {
        let mut all: Vec<f64> = off.iter().map(pick).collect();
        all.sort_by(f64::total_cmp);
        [all[count / 2], all[count * 95 / 100], all[count - 1]]
    };
    let (turned, length, loss) = (
        worst(|off| off.0),
        worst(|off| off.1),
        worst(|off| f64::from(off.2)),
    );
    println!("degrees {turned:.2?}, metres {length:.2?}, decibels {loss:.2?}");
    assert!(turned[1] < 5.0 && turned[2] < 15.0, "{turned:?}");
    assert!(length[1] < 0.3 && length[2] < 1.0, "{length:?}");
    // Around the side it is one edge, where the wall of the doorway has two.
    assert!(loss[0] < 1.0 && loss[2] < 6.0, "{loss:?}");
}

#[test]
fn what_is_seen_through_a_portal_is_heard_where_it_is_seen() {
    let solid = block([16.0, 0.0, 0.0], [40.0, CEILING, 48.0]);
    let listener = [12.0, 1.5, 8.0];
    let passage = Passage {
        entry: opening(16.0, -1.0),
        exit: opening(40.0, 1.0),
    };
    let level = map(&[solid], CEILING, 5);
    let with = Level::new(level.clone(), listener, Some(passage)).hear([44.0, 1.5, 8.5]);
    let from = [20.0, 1.5, 8.5];
    assert!(
        (0..3).all(|i| (with.from[i] - from[i]).abs() < 0.05),
        "{with:?}"
    );
    assert!(with.before < 0.05 && with.loss[2] < 0.1, "{with:?}");
    // Without it there are 24 m of wall.
    let without = Level::new(level, listener, None).hear([44.0, 1.5, 8.5]);
    assert!(without.loss[0] > 40.0, "{without:?}");
}

/// What is far behind a portal makes little echo here. As one walks through,
/// it grows into that of the place where the sound is.
#[test]
fn a_place_echoes_little_of_what_is_behind_a_portal() {
    let solid = block([16.0, 0.0, 0.0], [40.0, CEILING, 48.0]);
    let level = map(&[solid], CEILING, 5);
    let passage = Passage {
        entry: opening(16.0, -1.0),
        exit: opening(40.0, 1.0),
    };
    let echo = |x: f64| {
        let listener = [x, 1.5, 8.0];
        let level = Level::new(level.clone(), listener, Some(passage));
        level.hear([44.0, 1.5, 8.5]).echo
    };
    let nearer = [11.0, 14.0, 15.0, 15.8].map(echo);
    assert!(nearer.is_sorted(), "{nearer:?}");
    // 4.4 square metres, 5 m away on this side and 4 m on the other: 1.4% and
    // 2.1% of all around, with the opening's own size counted in.
    let far = f64::from(nearer[0]);
    assert!((far - 0.18f64).abs() < 0.02, "{nearer:?}");
    assert!((0.65..0.8).contains(&nearer[3]), "{nearer:?}");
    // One in the same place echoes whole.
    assert_eq!(echo(42.0), 1.0);
}

#[test]
fn who_goes_through_a_portal_hears_on_as_before() {
    // From one that is looked at along x into one along -z: a quarter turn.
    let passage = Passage {
        entry: opening(16.0, -1.0),
        exit: Opening {
            centre: [40.0, 1.1, 20.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            half: [1.0, 1.1],
        },
    };
    // 10 cm before it and 10 cm to the side, then as far behind it.
    let (from, to) = ([15.9, 1.5, 8.1], [39.9, 1.5, 20.1]);
    assert!(passage.is_way(from, to));
    assert!(!passage.is_way(from, [16.4, 1.5, 8.1]));
    assert!(!passage.is_way(from, [80.0, 1.5, 8.1]));
    // What was 4 m ahead of the opening is so now, and what turned with it.
    let heard = Heard {
        echo: 0.5,
        ..Heard::clear([20.0, 1.5, 8.0])
    };
    let carried = passage.carried(&heard);
    let near = |a: [f64; 3], b: [f64; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-6);
    assert!(near(carried.from, [40.0, 1.5, 24.0]), "{carried:?}");
    assert_eq!(carried.echo, 0.5);
    let turned = passage.turned([1.0, 0.0, 0.0]).map(f64::from);
    assert!(near(turned, [0.0, 0.0, 1.0]), "{turned:?}");
}
