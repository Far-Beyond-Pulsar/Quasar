//! How loud a sound is over time, besides where it is: it fades in as it
//! starts, out as it stops, and from one level to another when the game says,
//! at once or at an exact place in the sound.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

use crate::voice::{RAMP, load, store};
use crate::{BLOCK, RATE};

/// Another level for a sound ([`VoiceControl::fade`](crate::VoiceControl::fade)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fade {
    /// Times what the sound is where it is placed; 1 is how it is.
    pub to: f32,
    /// How long it takes; no less than it takes not to click.
    pub seconds: f32,
    /// Seconds into the sound at which it begins, to the sample. `None` is at
    /// once.
    pub at: Option<f64>,
    /// The sound ends once it is there.
    pub ends: bool,
}

/// The last [`Fade`] the game asked for. The mixer never waits for it: what is
/// just being written is taken a block later.
#[derive(Debug, Default)]
pub(crate) struct FadeControl {
    /// Grows before and after each is written: odd in between.
    written: AtomicU32,
    to: AtomicU32,
    seconds: AtomicU32,
    /// As `f64` bits; not a number for at once.
    at: AtomicU64,
    ends: AtomicBool,
}

impl FadeControl {
    pub fn set(&self, fade: Fade) {
        self.written.fetch_add(1, Ordering::Relaxed);
        fence(Ordering::Release);
        store(&self.to, fade.to);
        store(&self.seconds, fade.seconds);
        let at = fade.at.unwrap_or(f64::NAN);
        self.at.store(at.to_bits(), Ordering::Relaxed);
        self.ends.store(fade.ends, Ordering::Relaxed);
        self.written.fetch_add(1, Ordering::Release);
    }

    /// The one that was asked for after `seen` was.
    fn after(&self, seen: &mut u32) -> Option<Fade> {
        let written = self.written.load(Ordering::Acquire);
        if written == *seen || !written.is_multiple_of(2) {
            return None;
        }
        let at = f64::from_bits(self.at.load(Ordering::Relaxed));
        let fade = Fade {
            to: load(&self.to),
            seconds: load(&self.seconds),
            at: at.is_finite().then_some(at),
            ends: self.ends.load(Ordering::Relaxed),
        };
        fence(Ordering::Acquire);
        if self.written.load(Ordering::Relaxed) != written {
            return None;
        }
        *seen = written;
        Some(fade)
    }
}

/// A fade that goes on.
#[derive(Clone, Copy)]
struct Course {
    from: f32,
    to: f32,
    /// Frames of the mix.
    gone: f32,
    long: f32,
    ends: bool,
}

impl Course {
    fn new(from: f32, to: f32, seconds: f32, ends: bool) -> Self {
        let seconds = if seconds.is_finite() { seconds } else { 0.0 };
        Self {
            from,
            to: if to.is_finite() { to.max(0.0) } else { 0.0 },
            gone: 0.0,
            long: seconds.max(RAMP) * RATE as f32,
            ends,
        }
    }

    /// The level after `gone` frames. Two sounds that fade into each other
    /// over the same time are together as loud as one.
    fn level(&self, gone: f32) -> f32 {
        let share = (gone / self.long).min(1.0);
        if share >= 1.0 {
            return self.to;
        }
        let share = (share * std::f32::consts::FRAC_PI_2).sin().powi(2);
        let (from, to) = (self.from * self.from, self.to * self.to);
        (from + (to - from) * share).max(0.0).sqrt()
    }
}

/// The level of a voice from block to block.
pub(crate) struct Level {
    now: f32,
    begun: bool,
    course: Option<Course>,
    /// The one that is to come.
    next: Option<Fade>,
    /// [`FadeControl::written`] of the last one taken.
    seen: u32,
    /// Seconds in which it is to stop.
    stops: Option<f32>,
    ended: bool,
}

/// The level through a block: evenly from one to the next, with a corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Slope {
    from: f32,
    corner: usize,
    middle: f32,
    to: f32,
}

/// Seconds before it can be heard that a silent sound is looked for on the
/// disk again.
const WAKE: f64 = 0.5;

impl Level {
    /// Of a sound that starts at `level`, after a fade in.
    pub fn new(level: f32, fade_in: f32) -> Self {
        let course = Course::new(0.0, level, fade_in, false);
        // A plain start begins at its level: its attack is the sound's.
        let fades = fade_in > RAMP;
        Self {
            now: if fades { 0.0 } else { course.to },
            begun: false,
            course: fades.then_some(course),
            next: None,
            seen: 0,
            stops: None,
            ended: false,
        }
    }

    pub fn look(&mut self, control: &FadeControl) {
        if let Some(fade) = control.after(&mut self.seen) {
            self.next = Some(fade);
        }
    }

    /// Whether it is silent, and for a while, `position` frames into the sound.
    pub fn is_silent(&self, position: f64) -> bool {
        self.now <= 0.0
            && self.course.is_none()
            && self.next.is_none_or(|next| {
                let left = next.at.map_or(0.0, |at| at * f64::from(RATE) - position);
                left > WAKE * f64::from(RATE)
            })
    }

    /// Whether it faded out for good.
    pub fn has_ended(&self) -> bool {
        self.ended
    }

    /// End it, fading out over `seconds`.
    pub fn stop(&mut self, seconds: f32) {
        self.next = None;
        if self.stops != Some(seconds) {
            self.stops = Some(seconds);
            self.course = Some(Course::new(self.now, 0.0, seconds, true));
        }
    }

    /// Go on for a block that begins `position` frames into the sound, which
    /// goes at `pitch`; `first` is where that begins to be heard.
    pub fn play(&mut self, position: f64, first: f64, pitch: f32) -> Slope {
        let until = |at: f64| (at - position) / f64::from(pitch);
        // One that fades in does so from its first sample on.
        let mut corner = until(first).round().clamp(0.0, BLOCK as f64) as usize;
        if corner == BLOCK {
            return Slope::even(self.now);
        }
        // What it was told for before its first sample is how it starts.
        if !std::mem::replace(&mut self.begun, true)
            && let Some(next) = self
                .next
                .take_if(|next| next.at.is_none_or(|at| at * f64::from(RATE) <= first))
        {
            let to = Course::new(0.0, next.to, 0.0, false).to;
            match &mut self.course {
                Some(course) => course.to = to,
                None => self.now = to,
            }
            self.ended |= next.ends;
        }
        let from = self.now;
        let mut middle = from;
        if let Some(next) = self.next {
            let left = next.at.map_or(0.0, |at| until(at * f64::from(RATE)));
            if left.round() < BLOCK as f64 {
                let at = (left.round().max(0.0) as usize).max(corner);
                if let Some(course) = &self.course {
                    middle = course.level(course.gone + (at - corner) as f32);
                }
                corner = at;
                self.course = Some(Course::new(middle, next.to, next.seconds, next.ends));
                self.next = None;
            }
        }
        if let Some(course) = &mut self.course {
            course.gone += (BLOCK - corner) as f32;
            self.now = course.level(course.gone);
            if course.gone >= course.long {
                self.ended |= course.ends;
                self.course = None;
            }
        }
        Slope {
            from,
            corner,
            middle,
            to: self.now,
        }
    }
}

impl Slope {
    fn even(level: f32) -> Self {
        Self {
            from: level,
            corner: 0,
            middle: level,
            to: level,
        }
    }

    pub fn is_whole(&self) -> bool {
        *self == Self::even(1.0)
    }

    pub fn shape(&self, block: &mut [f32; BLOCK]) {
        let (before, after) = block.split_at_mut(self.corner);
        for (part, from, to) in [
            (before, self.from, self.middle),
            (after, self.middle, self.to),
        ] {
            let step = (to - from) / part.len().max(1) as f32;
            for (at, sample) in part.iter_mut().enumerate() {
                *sample *= from + step * at as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn through(level: &mut Level, blocks: std::ops::Range<usize>) -> Vec<f32> {
        let mut all = Vec::new();
        for at in blocks {
            let mut block = [1.0; BLOCK];
            level.play((at * BLOCK) as f64, 0.0, 1.0).shape(&mut block);
            all.extend(block);
        }
        all
    }

    fn fade(to: f32, seconds: f32, at: Option<f64>) -> Fade {
        Fade {
            to,
            seconds,
            at,
            ends: false,
        }
    }

    #[test]
    fn a_fade_begins_at_its_sample_and_takes_its_time() {
        const AT: usize = 3 * BLOCK + 77;
        let control = FadeControl::default();
        let mut level = Level::new(1.0, 0.0);
        control.set(fade(0.0, 0.1, Some(AT as f64 / f64::from(RATE))));
        level.look(&control);
        let all = through(&mut level, 0..40);
        assert!(all[..=AT].iter().all(|gain| *gain == 1.0));
        assert!(all[AT + 40] < 1.0 && all[AT + 4700] > 0.0);
        assert!(all[AT + 4800 + BLOCK..].iter().all(|gain| *gain == 0.0));
        let half = all[AT + 2400];
        assert!((half - 0.5f32.sqrt()).abs() < 0.01, "{half}");
    }

    #[test]
    fn the_last_one_asked_for_counts_and_goes_on_from_where_it_is() {
        let control = FadeControl::default();
        let mut level = Level::new(0.0, 0.0);
        control.set(fade(1.0, 0.0, Some(9.0)));
        control.set(fade(1.0, 0.2, None));
        level.look(&control);
        assert!(!level.is_silent(0.0));
        let up = through(&mut level, 0..20);
        control.set(fade(0.25, 0.2, None));
        level.look(&control);
        let down = through(&mut level, 20..70);
        let all = [up, down].concat();
        let steps = all.windows(2).map(|pair| (pair[1] - pair[0]).abs());
        assert!(steps.fold(0.0, f32::max) < 0.001);
        assert_eq!(all.last(), Some(&0.25));
        level.look(&control);
        assert_eq!(level.next, None);
    }

    #[test]
    fn what_it_was_told_before_it_begins_is_how_it_starts() {
        let control = FadeControl::default();
        let mut level = Level::new(0.0, 0.0);
        control.set(fade(0.5, 1.0, None));
        level.look(&control);
        // It begins in the second block.
        let start = (2 * BLOCK - 10) as f64;
        for at in 0..3 {
            let mut block = [1.0; BLOCK];
            let position = (at * BLOCK) as f64 - start;
            level.play(position, 0.0, 1.0).shape(&mut block);
            assert_eq!(block[BLOCK - 1], if at == 0 { 0.0 } else { 0.5 });
        }
    }

    #[test]
    fn a_silent_one_wakes_before_it_is_to_be_heard() {
        let control = FadeControl::default();
        let mut level = Level::new(0.0, 0.0);
        assert!(level.is_silent(0.0));
        control.set(fade(1.0, 0.0, Some(2.0)));
        level.look(&control);
        assert!(level.is_silent(1.4 * f64::from(RATE)));
        assert!(!level.is_silent(1.6 * f64::from(RATE)));
    }
}
