//! Making speech a little shorter or longer without changing its pitch, by a
//! whole period of the voice at a time (WSOLA).

use crate::FRAME;

/// Samples that go over into each other where a piece is taken out or put in:
/// 5 ms.
const SEAM: usize = FRAME / 4;
/// The least and the most to take out or put in: 2.5 and 15 ms, the periods of
/// voices from 400 down to 67 Hz.
const LEAST: usize = FRAME / 8;
const MOST: usize = FRAME * 3 / 4;
/// The first look is at every fourth sample.
const COARSE: usize = 4;
const _: () = assert!(SEAM + MOST <= FRAME);

/// The most samples a frame has once stretched.
pub(crate) const LONGEST: usize = FRAME + MOST;

/// How much alike two pieces have to be to go over into each other unheard.
const ALIKE: f32 = 0.85;
/// The mean square of what is too quiet to be heard whatever is done to it:
/// -50 dB.
const QUIET: f32 = 1.0e-5;

/// Take a period out of `frame`. The samples left, at the start of it: all of
/// them if no piece of it repeats, unless it `must`.
pub(crate) fn shorten(frame: &mut [f32; FRAME], must: bool) -> usize {
    let Some(period) = period(frame, must) else {
        return FRAME;
    };
    for at in 0..SEAM {
        let part = (at as f32 + 0.5) / SEAM as f32;
        frame[at] += (frame[at + period] - frame[at]) * part;
    }
    frame.copy_within(SEAM + period.., SEAM);
    FRAME - period
}

/// Put a period more into `frame`, in `out`. The samples there are then: no
/// more than before if no piece of it repeats.
pub(crate) fn lengthen(frame: &[f32; FRAME], out: &mut [f32; LONGEST]) -> usize {
    let period = period(frame, false).unwrap_or(0);
    out[..FRAME].copy_from_slice(frame);
    if period > 0 {
        out[period..period + FRAME].copy_from_slice(frame);
        for at in 0..SEAM {
            let part = (at as f32 + 0.5) / SEAM as f32;
            let before = frame[period + at];
            out[period + at] = before + (frame[at] - before) * part;
        }
    }
    FRAME + period
}

/// How far on `frame` is most like its start.
fn period(frame: &[f32; FRAME], must: bool) -> Option<usize> {
    if square(&frame[..SEAM + MOST]) < QUIET * (SEAM + MOST) as f32 {
        return Some(MOST);
    }
    let mut coarse = [0.0; FRAME / COARSE];
    for (out, near) in coarse.iter_mut().zip(frame.as_chunks::<COARSE>().0) {
        *out = near.iter().sum();
    }
    let (rough, _) = most_alike(&coarse, SEAM / COARSE, LEAST / COARSE..=MOST / COARSE);
    let near = rough * COARSE;
    let near = near.saturating_sub(COARSE).max(LEAST)..=(near + COARSE).min(MOST);
    let (period, alike) = most_alike(frame, SEAM, near);
    (must || alike > ALIKE).then_some(period)
}

/// Which of `apart` the `seam` samples that far on are most like the first
/// ones at, and how much: 1 for the same.
fn most_alike(
    samples: &[f32],
    seam: usize,
    apart: std::ops::RangeInclusive<usize>,
) -> (usize, f32) {
    let start = &samples[..seam];
    let own = square(start);
    let mut best = (*apart.start(), f32::MIN);
    for apart in apart {
        let other = &samples[apart..apart + seam];
        let alike = dot(start, other) / (own * square(other)).sqrt().max(f32::MIN_POSITIVE);
        if alike > best.1 {
            best = (apart, alike);
        }
    }
    best
}

fn square(samples: &[f32]) -> f32 {
    dot(samples, samples)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut sums = [0.0f32; LANES];
    let (a, b) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (a, b) in a.0.iter().zip(b.0) {
        for lane in 0..LANES {
            sums[lane] += a[lane] * b[lane];
        }
    }
    let rest: f32 = a.1.iter().zip(b.1).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    /// A voice of `pitch`: a tone and what is above it.
    fn voice(pitch: f32, at: usize) -> f32 {
        let turn = at as f32 * pitch / 48_000.0 * TAU;
        0.2 * turn.sin() + 0.1 * (2.0 * turn + 1.0).sin() + 0.05 * (5.0 * turn).sin()
    }

    /// The largest step from one sample to the next.
    fn steepest(samples: &[f32]) -> f32 {
        let steps = samples.windows(2).map(|pair| (pair[1] - pair[0]).abs());
        steps.fold(0.0, f32::max)
    }

    #[test]
    fn a_voice_loses_or_gains_whole_periods_and_goes_on_evenly() {
        for pitch in [80.0f32, 118.0, 210.0, 350.0] {
            let frame: [f32; FRAME] = std::array::from_fn(|at| voice(pitch, at));
            let is_whole = |samples: usize| {
                let periods = samples as f32 * pitch / 48_000.0;
                samples > 0 && (periods - periods.round()).abs() < 0.03
            };
            let mut shorter = frame;
            let left = shorten(&mut shorter, false);
            assert!(is_whole(FRAME - left), "{pitch} Hz: {left}");
            // It begins and ends where it did, and has no jump inside.
            assert!((shorter[0] - frame[0]).abs() < 0.01);
            assert_eq!(shorter[left - 1], frame[FRAME - 1]);
            assert!(steepest(&shorter[..left]) < 1.1 * steepest(&frame));

            let mut longer = [0.0; LONGEST];
            let there = lengthen(&frame, &mut longer);
            assert!(is_whole(there - FRAME), "{pitch} Hz: {there}");
            assert_eq!(longer[0], frame[0]);
            assert_eq!(longer[there - 1], frame[FRAME - 1]);
            assert!(steepest(&longer[..there]) < 1.1 * steepest(&frame));
        }
    }

    #[test]
    fn noise_is_left_alone_unless_it_must_and_silence_never_minds() {
        let mut seed = 1u32;
        let noise: [f32; FRAME] = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed as f32 / u32::MAX as f32 - 0.5
        });
        assert_eq!(shorten(&mut noise.clone(), false), FRAME);
        assert_eq!(lengthen(&noise, &mut [0.0; LONGEST]), FRAME);
        assert!(shorten(&mut noise.clone(), true) < FRAME);
        assert_eq!(shorten(&mut [0.0; FRAME], false), FRAME - MOST);
        assert_eq!(lengthen(&[0.0; FRAME], &mut [0.0; LONGEST]), LONGEST);
    }
}
