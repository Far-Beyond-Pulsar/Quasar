//! What walls of different stuff, thick and thin, do to a sound.

mod level;

use level::{EARS, HIGH, Random, map_of, panel};
use quasar_space::{Heard, Map, Panel, Search, Shut, Stuff};

fn hear(map: &Map, listener: [f64; 2], sound: [f64; 2]) -> Heard {
    let at = |[x, z]: [f64; 2]| [x, EARS, z];
    Search::new(map, Shut::default(), at(listener), 64.0).hear(map, at(sound))
}

/// Where a thin wall stands between two columns must not matter.
#[test]
fn a_window_takes_the_same_wherever_it_stands() {
    let mut random = Random(5);
    for _ in 0..12 {
        let x = random.next(20.0, 28.0);
        let pane = panel([x, -1.0], [x, 49.0], HIGH, 0.006, Stuff::GLASS);
        let map = map_of(Stuff::UNKNOWN, |_, _| None, [pane]);
        let heard = hear(&map, [x - 4.0, 24.0], [x + 4.0, 24.0]);
        for (loss, glass) in heard.loss.into_iter().zip(Stuff::GLASS.loss) {
            assert!((loss - glass).abs() < 0.2, "{x}: {heard:?}");
        }
    }
}

/// Some of the columns meet a wall that is half as thick as they are wide. It
/// is one wall all the same.
#[test]
fn a_wall_that_the_columns_met_too_counts_once() {
    let mut random = Random(9);
    let thick = 0.06;
    for _ in 0..12 {
        let (x, lean) = (random.next(20.0, 28.0), random.next(-0.7, 0.7));
        let on = |z: f64| x + (z - 24.0) * lean;
        let wall = panel([on(10.0), 10.0], [on(38.0), 38.0], HIGH, thick, Stuff::WOOD);
        let meets = |x: f64, z: f64| {
            let off = (x - on(z)).abs() / lean.hypot(1.0);
            (off <= f64::from(thick) / 2.0 && (10.0..38.0).contains(&z)).then_some(Stuff::WOOD)
        };
        let ends = [[x - 3.0, 24.0], [x + 3.0, 24.0]];
        let met = hear(&map_of(Stuff::UNKNOWN, meets, [wall]), ends[0], ends[1]);
        let alone = hear(
            &map_of(Stuff::UNKNOWN, |_, _| None, [wall]),
            ends[0],
            ends[1],
        );
        for (met, alone) in met.loss.into_iter().zip(alone.loss) {
            assert!((met - alone).abs() < 0.2, "{x}, {lean}: {met} and {alone}");
        }
    }
}

/// One at any angle has no gap that sound slips through.
#[test]
fn a_slanted_fence_is_shut_all_along() {
    let mut random = Random(9);
    for _ in 0..12 {
        let turn = random.next(0.0, std::f64::consts::PI);
        let (along, across) = ([turn.cos(), turn.sin()], [-turn.sin(), turn.cos()]);
        let middle = [random.next(23.0, 25.0), random.next(23.0, 25.0)];
        let at = |u: f64, v: f64| [0, 1].map(|i| middle[i] + along[i] * u + across[i] * v);
        let fence = panel(at(-40.0, 0.0), at(40.0, 0.0), HIGH, 0.02, Stuff::WOOD);
        let map = map_of(Stuff::UNKNOWN, |_, _| None, [fence]);
        let search = {
            let [x, z] = at(0.0, -3.0);
            Search::new(&map, Shut::default(), [x, EARS, z], 64.0)
        };
        for step in 0..60 {
            let [x, z] = at(f64::from(step) * 0.1 - 3.0, 3.0);
            assert!(
                search.arrival(&map, [x, EARS, z]).is_none(),
                "{turn} {step}"
            );
            let slant = 6.0f64.hypot(f64::from(step) * 0.1 - 3.0) / 6.0;
            let wood = Stuff::WOOD.through(0.02 * slant as f32);
            let heard = search.hear(&map, [x, EARS, z]);
            assert!(
                (heard.loss[1] - wood[1]).abs() < 0.1,
                "{turn} {step}: {heard:?}"
            );
        }
    }
}

/// A doorway between two thin walls is as wide as it is, and over a low
/// fence sound goes its way.
#[test]
fn what_a_thin_wall_leaves_open_is_open() {
    let part =
        |from: f64, to: f64, high| panel([24.03, from], [24.03, to], high, 0.05, Stuff::CONCRETE);
    let doorway = [part(-1.0, 24.0, HIGH), part(25.0, 49.0, HIGH)];
    let map = map_of(Stuff::UNKNOWN, |_, _| None, doorway);
    let through = hear(&map, [20.0, 24.5], [28.0, 24.5]);
    assert_eq!(through.loss, [0.0; 3]);
    let beside = hear(&map, [20.0, 14.0], [28.0, 14.0]);
    assert!(beside.before > 5.0, "{beside:?}");
    assert!((beside.from[2] - 24.0).abs() < 0.3, "{beside:?}");

    let low = map_of(Stuff::UNKNOWN, |_, _| None, [part(-1.0, 49.0, 2.4)]);
    let over = hear(&low, [20.0, 14.0], [28.0, 14.0]);
    assert!((1.0..20.0).contains(&over.loss[1]), "{over:?}");
}

/// A mesh gives a wall as triangles, and one wall in two halves.
#[test]
fn triangles_make_the_wall_they_are_cut_from() {
    let whole = panel([24.03, -1.0], [24.03, 49.0], HIGH, 0.006, Stuff::GLASS);
    let [a, b, c, d] = whole.corners;
    let half = |corners| Panel { corners, ..whole };
    let cut = [half([a, b, c, c]), half([a, c, d, d])];
    let of = |panels: Vec<Panel>| {
        let map = map_of(Stuff::UNKNOWN, |_, _| None, panels);
        hear(&map, [20.0, 14.3], [28.0, 15.1])
    };
    assert_eq!(of(vec![whole]), of(cut.to_vec()));
}

#[test]
fn thick_walls_take_what_they_are_made_of() {
    let behind = |stuff: Stuff| {
        let wall = move |x: f64, _| (24.0..24.25).contains(&x).then_some(stuff);
        let heard = hear(
            &map_of(Stuff::UNKNOWN, wall, []),
            [20.0, 24.0],
            [28.0, 24.0],
        );
        let whole = stuff.through(0.25);
        assert!(
            (heard.loss[0] - whole[0]).abs() < 0.2,
            "{heard:?} {whole:?}"
        );
        heard.loss[1]
    };
    assert!(behind(Stuff::CLOTH) < 35.0);
    assert!(behind(Stuff::CLOTH) + 10.0 < behind(Stuff::WOOD));
    assert!(behind(Stuff::WOOD) < behind(Stuff::CONCRETE));
}

/// A room 6 m by 6 m.
fn decay(stuff: Stuff, walls: Stuff, panels: Vec<Panel>) -> [f32; 3] {
    let inside = |v: f64| (20.0..26.0).contains(&v);
    let wall = move |x: f64, z: f64| (!(inside(x) && inside(z))).then_some(walls);
    let map = map_of(stuff, wall, panels);
    let place = map.place(&Shut::default(), [23.0, EARS, 23.0]).unwrap();
    assert_eq!(place.open, 0.0);
    place.decay()
}

#[test]
fn tiles_ring_and_curtains_do_not() {
    let tiled = decay(Stuff::STONE, Stuff::ICE, vec![]);
    let plain = decay(Stuff::UNKNOWN, Stuff::UNKNOWN, vec![]);
    let draped = decay(Stuff::UNKNOWN, Stuff::CLOTH, vec![]);
    assert!(tiled[1] > 3.0 * plain[1], "{tiled:?} {plain:?}");
    assert!(draped[1] < 0.6 * plain[1], "{draped:?} {plain:?}");
    // Curtains before the same walls.
    let at = |a: [f64; 2], b: [f64; 2]| panel(a, b, HIGH, 0.01, Stuff::CLOTH);
    let hung = vec![
        at([20.05, 20.0], [20.05, 26.0]),
        at([25.95, 20.0], [25.95, 26.0]),
        at([20.0, 20.05], [26.0, 20.05]),
        at([20.0, 25.95], [26.0, 25.95]),
    ];
    let hung = decay(Stuff::UNKNOWN, Stuff::UNKNOWN, hung);
    assert!(
        (hung[1] / draped[1] - 1.0).abs() < 0.15,
        "{hung:?} {draped:?}"
    );
}
