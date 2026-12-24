//! What a corner takes from a sound.

/// The middles of the three bands levels are kept in, in hertz.
pub const BANDS: [f32; 3] = [250.0, 1_000.0, 4_000.0];

/// Metres a second.
const SPEED: f32 = 343.0;

/// What the walls around an edge throw past it, in decibels below what came:
/// with a ceiling over it, and under the sky. Without it a doorway would let
/// through a tenth of what a real one does.
const INDOORS: [f32; 3] = [4.0, 6.0, 9.0];
const OUTDOORS: [f32; 3] = [12.0, 15.0, 19.0];

/// Decibels each band loses going around an edge by `angle` radians, `before`
/// metres after the last edge and `after` metres from the next.
pub(crate) fn around(angle: f32, before: f32, after: f32, indoors: bool) -> [f32; 3] {
    let (before, after) = (before.max(0.1), after.max(0.1));
    let thrown = if indoors { INDOORS } else { OUTDOORS };
    [0, 1, 2].map(|band| {
        let wave = SPEED / BANDS[band];
        let v = angle * (2.0 * before * after / (wave * (before + after))).sqrt();
        // The edge is on the straight line at v = 0. There it takes 6 dB;
        // that a sound swings to at once as its source passes a corner would
        // be a jump, so the first of the bend is eased in.
        let edge = 6.9 + 20.0 * (((v - 0.1).powi(2) + 1.0).sqrt() + v - 0.1).log10();
        let edge = edge * (v / 0.3).min(1.0);
        let power = |loss: f32| 10f32.powf(-loss / 10.0);
        // Both, up to all there was.
        (-10.0 * (power(edge) + power(thrown[band])).log10()).max(0.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_bend_and_more_pitch_take_more() {
        assert_eq!(around(0.0, 5.0, 5.0, true), [0.0; 3]);
        let slight = around(0.2, 5.0, 5.0, false);
        let sharp = around(1.5, 5.0, 5.0, false);
        let inside = around(1.5, 5.0, 5.0, true);
        assert!(slight.is_sorted() && sharp.is_sorted());
        assert!(slight.iter().zip(sharp).all(|(a, b)| *a < b));
        assert!((13.0..15.1).contains(&sharp[1]), "{sharp:?}");
        assert!(inside.iter().zip(sharp).all(|(a, b)| *a < b), "{inside:?}");
    }
}
