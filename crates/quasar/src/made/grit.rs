//! Loose ground: many grains that knock against each other.

use std::f32::consts::TAU;

use super::Random;
use super::matter::Grit;
use crate::RATE;

/// More are not told apart.
const MOST: f32 = 3000.0;

/// Add the grains that `presses` move: from when, for how many seconds, and
/// how hard, where 1 is a running foot.
pub(super) fn scatter(
    grit: &Grit,
    presses: &[(f32, f32, f32)],
    random: &mut Random,
    out: &mut Vec<f32>,
) {
    let rate = RATE as f32;
    let [low, high] = grit.hertz;
    for &(from, seconds, force) in presses {
        let grains = (grit.grains * (0.4 + 1.2 * force)).min(MOST);
        if grains < 1.0 || force <= 0.0 {
            continue;
        }
        // As loud together, however many they are.
        let level = grit.level * force.powf(0.7) * (12.0 / grains).sqrt() * 2.0;
        for _ in 0..grains as usize {
            // Most of them while the weight comes down.
            let when = from + seconds * random.next() * random.next().sqrt();
            let left = 1.0 - (when - from) / seconds;
            // Few are large.
            let large = (random.next() + 0.05).powi(3) * 2.5;
            let hertz = random.octaves(low, high) / (0.7 + 0.5 * large);
            let seconds = grit.seconds * random.within(0.5, 1.6);
            let loud = level * large * left.sqrt();
            let start = (when * rate) as usize;
            let frames = (6.0 * seconds * rate) as usize;
            if out.len() < start + frames {
                out.resize(start + frames, 0.0);
            }
            let angle = TAU * hertz / rate;
            let decay = (-1.0 / (seconds * rate)).exp();
            let turn = [decay * angle.cos(), decay * angle.sin()];
            let phase = TAU * random.next();
            let mut state = [loud * phase.cos(), loud * phase.sin()];
            // It does not begin at once.
            let rise = (0.25 * seconds * rate).max(1.0);
            for (n, out) in out[start..start + frames].iter_mut().enumerate() {
                *out += state[1] * (n as f32 / rise).min(1.0);
                state = [
                    state[0] * turn[0] - state[1] * turn[1],
                    state[0] * turn[1] + state[1] * turn[0],
                ];
            }
        }
    }
}
