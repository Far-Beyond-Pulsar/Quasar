//! What places of known size sound like.

mod level;

use std::sync::Arc;

use level::{Block, block, map};
use quasar_space::{Map, Place, Shut, Tile};

/// Walls half a metre thick around a room at (4, 4), with a door 1 m wide and
/// 2 m high to a room beside it.
fn room(width: f64, length: f64, height: f64) -> Vec<Block> {
    let (x, z) = (4.0 + width, 4.0 + length);
    vec![
        block([0.0, 0.0, 0.0], [4.0, height, 64.0]),
        block([0.0, 0.0, 0.0], [64.0, height, 4.0]),
        block([4.0, 0.0, z], [x, height, 64.0]),
        block([x, 0.0, 4.0], [x + 0.5, height, 5.0]),
        block([x, 0.0, 6.0], [x + 0.5, height, 64.0]),
        block([x, 2.0, 5.0], [x + 0.5, height, 6.0]),
    ]
}

fn place(width: f64, length: f64, height: f64) -> Place {
    let map = map(&room(width, length, height), height, 4);
    map.place(&Shut::default(), [5.0, 1.0, 5.0]).unwrap()
}

#[test]
fn a_room_is_as_large_as_it_is() {
    let found = place(6.0, 5.0, 3.0);
    let near =
        |found: f32, want: f32| assert!((found / want - 1.0).abs() < 0.1, "{found}, want {want}");
    near(found.volume, 90.0);
    near(found.walls, 2.0 * 30.0 + 2.0 * 11.0 * 3.0);
    assert!((1.5..4.5).contains(&found.open), "the door: {found:?}");
    assert_eq!(found.sky, 0.0);
}

#[test]
fn a_hall_rings_longer_than_a_bathroom_and_a_bathroom_is_louder() {
    let (bathroom, hall) = (place(2.5, 2.0, 2.5), place(30.0, 40.0, 12.0));
    let (short, long) = (bathroom.decay(), hall.decay());
    assert!((0.15..0.6).contains(&short[1]), "{short:?}");
    assert!((2.0..5.0).contains(&long[1]), "{long:?}");
    assert!(long[2] < 0.75 * long[0], "the treble goes first: {long:?}");
    assert!(bathroom.fill() > 4.0 * hall.fill());
}

#[test]
fn under_the_sky_nothing_comes_back() {
    let map = map(&[], f64::INFINITY, 2);
    let field = map.place(&Shut::default(), [5.0, 1.0, 5.0]).unwrap();
    assert_eq!((field.sky, field.fill()), (1.0, 0.0));
}

/// Past the end of a level, and in one that still loads, nothing is solid.
#[test]
fn where_there_is_not_even_a_floor_nothing_comes_back() {
    let nothing = Arc::new(Tile::open(f64::NEG_INFINITY));
    let map = Map::new([([0, 0], Arc::clone(&nothing)), ([1, 0], nothing)]);
    let place = map.place(&Shut::default(), [5.0, -20.0, 5.0]).unwrap();
    assert!(place.volume.is_finite() && place.decay().iter().all(|v| v.is_finite()));
    assert_eq!((place.sky, place.fill()), (1.0, 0.0));
}

#[test]
fn a_doorway_belongs_to_the_rooms_on_both_sides() {
    let map = map(&room(6.0, 5.0, 3.0), 3.0, 4);
    let inside = map.place(&Shut::default(), [5.0, 1.0, 5.0]).unwrap();
    let between = map.place(&Shut::default(), [10.25, 1.0, 5.5]).unwrap();
    assert!(
        between.volume > 2.0 * inside.volume,
        "{between:?}, {inside:?}"
    );
}
