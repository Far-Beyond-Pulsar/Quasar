//! What walls throw back, compared with the exact mirror images of a sound.

mod level;

use level::{EARS, HIGH, Random, map_of, panel};
use quasar_space::{Bounce, COLUMN, Map, Panel, Search, Shut, Stuff};

/// The room: walls of whole columns around it.
const LOW: [f64; 2] = [20.0, 21.0];
const TOP: [f64; 2] = [28.0, 27.0];

fn is_in_room(x: f64, z: f64) -> bool {
    (LOW[0]..TOP[0]).contains(&x) && (LOW[1]..TOP[1]).contains(&z)
}

fn room(panels: impl IntoIterator<Item = Panel>) -> Map {
    let wall = |x, z| (!is_in_room(x, z)).then_some(Stuff::WOOD);
    map_of(Stuff::CONCRETE, wall, panels)
}

fn bounces(map: &Map, ear: [f64; 3], sound: [f64; 3]) -> Vec<Bounce> {
    Search::new(map, Shut::default(), ear, 64.0).bounces(map, sound)
}

fn far(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

fn has(found: &[Bounce], image: [f64; 3]) -> Option<&Bounce> {
    found.iter().find(|bounce| far(bounce.from, image) < 0.01)
}

/// The six images of `sound` in the room's walls.
fn images([x, y, z]: [f64; 3]) -> [([f64; 3], Stuff); 6] {
    [
        ([2.0 * LOW[0] - x, y, z], Stuff::WOOD),
        ([2.0 * TOP[0] - x, y, z], Stuff::WOOD),
        ([x, y, 2.0 * LOW[1] - z], Stuff::WOOD),
        ([x, y, 2.0 * TOP[1] - z], Stuff::WOOD),
        ([x, -y, z], Stuff::CONCRETE),
        ([x, 2.0 * HIGH - y, z], Stuff::CONCRETE),
    ]
}

fn anywhere(random: &mut Random) -> [f64; 3] {
    [
        random.next(LOW[0] + 0.3, TOP[0] - 0.3),
        random.next(0.3, HIGH - 0.3),
        random.next(LOW[1] + 0.3, TOP[1] - 0.3),
    ]
}

#[test]
fn a_room_throws_back_the_exact_images() {
    let map = room([]);
    let mut random = Random(3);
    for _ in 0..200 {
        let (ear, sound) = (anywhere(&mut random), anywhere(&mut random));
        let found = bounces(&map, ear, sound);
        assert_eq!(found.len(), 6, "{ear:?} {sound:?}: {found:?}");
        assert!(found.is_sorted_by_key(|bounce| far(bounce.from, ear)));
        for (image, stuff) in images(sound) {
            let bounce = has(&found, image).unwrap_or_else(|| panic!("{image:?}: {found:?}"));
            for (loss, share) in bounce.loss.into_iter().zip(stuff.mirrored()) {
                assert!((loss + 10.0 * share.log10()).abs() < 0.01);
            }
        }
    }
}

/// A rough wall mirrors that much less as it scatters, and takes no more: the
/// echo of the place has what it scatters.
#[test]
fn a_rough_wall_splits_what_it_throws_back() {
    let smooth = Stuff {
        scattered: [0.0; 3],
        ..Stuff::WOOD
    };
    let rough = Stuff {
        scattered: [0.2, 0.5, 0.8],
        ..smooth
    };
    let of = |stuff| map_of(stuff, |x, z| (!is_in_room(x, z)).then_some(stuff), []);
    let (smooth, rough_map) = (of(smooth), of(rough));
    let (ear, sound) = ([22.0, EARS, 23.0], [26.0, 1.2, 25.0]);
    let (before, after) = (
        bounces(&smooth, ear, sound),
        bounces(&rough_map, ear, sound),
    );
    assert_eq!((before.len(), after.len()), (6, 6));
    for (before, after) in before.iter().zip(&after) {
        for band in 0..3 {
            let left = 10f32.powf((before.loss[band] - after.loss[band]) / 10.0);
            let scattered = rough.scattered[band];
            assert!((left - (1.0 - scattered)).abs() < 1e-4, "{band}: {left}");
        }
    }
    let place = |map: &Map| map.place(&Shut::default(), ear).unwrap();
    assert_eq!(place(&smooth).decay(), place(&rough_map).decay());
    assert_eq!(place(&smooth).fill(), place(&rough_map).fill());
}

/// As one walks, a bounce stays where it is until its wall ends.
#[test]
fn a_bounce_stays_while_the_listener_walks() {
    let map = room([]);
    let sound = [22.3, 1.2, 25.1];
    let first = bounces(&map, [21.0, EARS, 22.0], sound);
    for step in 0..60 {
        let ear = [21.0 + f64::from(step) * 0.1, EARS, 22.0];
        let found = bounces(&map, ear, sound);
        assert_eq!(found.len(), first.len());
        assert!(
            first
                .iter()
                .all(|bounce| has(&found, bounce.from).is_some())
        );
    }
}

#[test]
fn a_hole_in_the_wall_throws_nothing_back() {
    // Two metres of the wall at the largest x are missing.
    let hole = |z: f64| (23.0..25.0).contains(&z);
    let wall =
        |x: f64, z: f64| (!is_in_room(x, z) && !(x > TOP[0] && hole(z))).then_some(Stuff::WOOD);
    let map = map_of(Stuff::CONCRETE, wall, []);
    let image = |[x, y, z]: [f64; 3]| [2.0 * TOP[0] - x, y, z];
    let (before, beside) = ([25.0, 1.5, 24.0], [25.0, 1.5, 22.0]);
    let through = bounces(&map, [25.0, EARS, 24.2], before);
    assert!(has(&through, image(before)).is_none(), "{through:?}");
    let on = bounces(&map, [25.0, EARS, 22.2], beside);
    assert!(has(&on, image(beside)).is_some(), "{on:?}");
}

/// A pillar before the wall is in the way of that bounce, not of the floor's.
#[test]
fn what_stands_before_a_wall_hides_it() {
    let pillar = |x: f64, z: f64| {
        let is_pillar = (26.0..27.0).contains(&x) && (22.5..24.5).contains(&z);
        (is_pillar || !is_in_room(x, z)).then_some(Stuff::WOOD)
    };
    let map = map_of(Stuff::CONCRETE, pillar, []);
    let (ear, sound) = ([25.0, EARS, 22.0], [25.0, 1.5, 25.0]);
    let found = bounces(&map, ear, sound);
    assert!(has(&found, images(sound)[1].0).is_none(), "{found:?}");
    assert!(has(&found, images(sound)[4].0).is_some(), "{found:?}");
    let open = bounces(&room([]), ear, sound);
    assert!(has(&open, images(sound)[1].0).is_some(), "{open:?}");
}

/// Nothing of the next room comes through its wall.
#[test]
fn another_room_is_not_heard_in_this_ones_walls() {
    let wall = |x: f64, z: f64| {
        let is_between = (24.0..24.0 + 2.0 * COLUMN).contains(&x);
        (is_between || !is_in_room(x, z)).then_some(Stuff::CONCRETE)
    };
    let map = map_of(Stuff::CONCRETE, wall, []);
    let found = bounces(&map, [22.0, EARS, 24.0], [26.5, EARS, 24.0]);
    assert_eq!(found, []);
}

/// A thin wall at any angle is a mirror too, from both sides, as far as it
/// goes.
#[test]
fn a_slanted_screen_is_a_mirror() {
    let mut random = Random(8);
    for _ in 0..12 {
        let turn = random.next(0.0, std::f64::consts::PI);
        let (along, across) = ([turn.cos(), turn.sin()], [-turn.sin(), turn.cos()]);
        let middle = [random.next(23.0, 25.0), random.next(23.0, 25.0)];
        let at = |u: f64, v: f64| [0, 1].map(|i| middle[i] + along[i] * u + across[i] * v);
        let screen = panel(at(-3.0, 0.0), at(3.0, 0.0), HIGH, 0.02, Stuff::GLASS);
        let map = map_of(Stuff::CONCRETE, |_, _| None, [screen]);
        let place = |[x, z]: [f64; 2]| [x, EARS, z];
        for side in [-1.0, 1.0] {
            let sound = place(at(1.0, 2.0 * side));
            let image = place(at(1.0, -2.0 * side));
            let found = bounces(&map, place(at(-1.0, 1.5 * side)), sound);
            let bounce = has(&found, image).unwrap_or_else(|| panic!("{turn}: {found:?}"));
            let glass = -10.0 * Stuff::GLASS.mirrored()[1].log10();
            assert!((bounce.loss[1] - glass).abs() < 0.01);
            // Past its end.
            let sound = place(at(9.0, 2.0 * side));
            let image = place(at(9.0, -2.0 * side));
            let found = bounces(&map, place(at(7.0, 1.5 * side)), sound);
            assert!(has(&found, image).is_none(), "{turn}: {found:?}");
        }
    }
}

/// A wall made of two triangles is one wall, also where they meet.
#[test]
fn triangles_make_one_wall() {
    let whole = panel([20.0, 26.0], [28.0, 26.0], HIGH, 0.02, Stuff::WOOD);
    let [a, b, c, d] = whole.corners;
    let half = |corners| Panel { corners, ..whole };
    let map = map_of(
        Stuff::CONCRETE,
        |_, _| None,
        [half([a, b, c, c]), half([a, c, d, d])],
    );
    let wood = -10.0 * Stuff::WOOD.mirrored()[1].log10();
    for step in 0..40 {
        let x = 22.0 + f64::from(step) * 0.1;
        let found = bounces(&map, [x - 1.0, EARS, 24.0], [x + 1.0, EARS, 24.0]);
        let bounce = has(&found, [x + 1.0, EARS, 28.0]).unwrap_or_else(|| panic!("{x}: {found:?}"));
        assert!((bounce.loss[1] - wood).abs() < 0.5, "{x}: {bounce:?}");
    }
}

/// A thick wall that is slanted is a row of steps in the map. They are no
/// mirrors.
#[test]
fn the_steps_of_a_slanted_wall_are_no_mirrors() {
    let wall = |x: f64, z: f64| (z > 24.0 + (x - 24.0) * 0.8).then_some(Stuff::WOOD);
    let map = map_of(Stuff::CONCRETE, wall, []);
    let found = bounces(&map, [25.0, EARS, 22.0], [27.0, EARS, 23.5]);
    assert_eq!(found.len(), 2, "the floor and the ceiling: {found:?}");
}

/// Walking past the end of a wall, what it throws back goes out by and by.
#[test]
fn a_wall_ends_softly() {
    let wall = |x: f64, z: f64| (x < 24.0 && z > 26.0).then_some(Stuff::WOOD);
    let map = map_of(Stuff::CONCRETE, wall, []);
    let losses: Vec<f32> = (0..60)
        .map_while(|step| {
            let x = 22.0 + f64::from(step) * 0.05;
            let found = bounces(&map, [x - 1.0, EARS, 24.0], [x + 1.0, EARS, 24.0]);
            Some(has(&found, [x + 1.0, EARS, 28.0])?.loss[1])
        })
        .collect();
    assert!((40..50).contains(&losses.len()), "{}", losses.len());
    assert!(losses.is_sorted());
    assert!(losses[losses.len() - 1] > losses[0] + 6.0, "{losses:?}");
}
