//! Going through a sound: where it is in it, and the frames of each block from
//! there at the speed it is played.

use std::sync::Arc;

use crate::live::{Live, Playing};
use crate::stream::StreamReader;
use crate::{BLOCK, Clip, RATE, VoiceControl};

/// What is played.
pub enum Sound {
    Clip(Arc<Clip>),
    Stream(StreamReader),
    /// Made as it is heard ([`Sound::live`]).
    Live(Box<Playing>),
    /// Nothing, for as long as a sound of this many frames takes: a session
    /// with no device keeps time without decoding anything.
    Silence(u64),
}

impl Sound {
    /// What `source` makes.
    pub fn live(source: impl Live + 'static) -> Self {
        Self::Live(Box::new(Playing::new(Box::new(source))))
    }

    /// How many channels it has. `None` for a stream whose
    /// [`StreamFeeder`](crate::StreamFeeder) has yet to
    /// [`feed`](crate::StreamFeeder::feed) it: the file is not open.
    pub fn channels(&self) -> Option<usize> {
        match self {
            Self::Clip(clip) => Some(clip.channels()),
            Self::Stream(stream) => Some(stream.channels()).filter(|&count| count > 0),
            Self::Live(_) | Self::Silence(_) => Some(1),
        }
    }
}

impl std::fmt::Debug for Sound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::Clip(_) => "Clip",
            Self::Stream(_) => "Stream",
            Self::Live(_) => "Live",
            Self::Silence(_) => "Silence",
        };
        let channels = self.channels();
        f.debug_struct(kind)
            .field("channels", &channels)
            .finish_non_exhaustive()
    }
}

/// The most frames of a sound one block reads: the fastest pitch, and one
/// frame before and two after for the interpolation.
pub(crate) const READ: usize = BLOCK * 4 + 4;

/// A sound and where it is. A [`Voice`](crate::Voice) has one of its own, or
/// hears that of a [`Feed`](crate::Feed) with others.
pub(crate) struct Reel {
    sound: Sound,
    looping: bool,
    /// Frames of the sound played; a loop counts on. Below 0 it has yet to
    /// begin, and at minus infinity nobody knows when it will.
    position: f64,
    /// Where it begins to be heard.
    first: f64,
    leader: Option<Box<Leader>>,
    /// The pitch of the next block.
    pace: f32,
    /// Frames of the sound to a frame of the mix, at the last block's end.
    step: f64,
    begun: bool,
    /// A stream that has nothing to give next where it is heard: it waits
    /// there.
    dry: bool,
}

/// What a sound that starts after another one waits for, or goes along with.
struct Leader {
    /// Kept as long as the reel: the mixer's thread frees nothing.
    control: Arc<VoiceControl>,
    /// Frames into the leader's sound.
    at: f64,
    /// Where the reel is then.
    from: f64,
    /// It stays where the leader is, and does not only start there.
    stays: bool,
}

/// The frames of a block, to be copied channel by channel.
pub(crate) struct Turn {
    first: i64,
    count: usize,
    /// `None` at the sound's own speed: nothing is resampled.
    path: Option<Path>,
}

impl Reel {
    /// `from` seconds into `sound`.
    pub(crate) fn new(mut sound: Sound, looping: bool, from: f64) -> Self {
        if from > 0.0
            && let Sound::Stream(stream) = &mut sound
        {
            // It is decoded from there, not from its start.
            stream.suspend();
            stream.reach((from * f64::from(RATE)).round() as i64, 1);
        }
        let position = (from * f64::from(RATE)).round();
        Self {
            sound,
            looping,
            position,
            first: position.max(0.0),
            leader: None,
            pace: 1.0,
            step: 1.0,
            begun: false,
            dry: false,
        }
    }

    pub(crate) fn position(&self) -> f64 {
        self.position
    }

    /// [`position`](Self::position) as the game is told it: below 0 while it
    /// has yet to begin, wherever that is.
    pub(crate) fn place(&self) -> f64 {
        if self.position < self.first {
            self.position - self.first
        } else {
            self.position
        }
    }

    pub(crate) fn first(&self) -> f64 {
        self.first
    }

    pub(crate) fn pace(&self) -> f32 {
        self.pace
    }

    /// Count from where `leader` is `at` seconds into its sound, and go where
    /// that goes if this `stays` with it.
    pub(crate) fn follow(&mut self, leader: Arc<VoiceControl>, at: f64, stays: bool) {
        self.leader = Some(Box::new(Leader {
            control: leader,
            at: (at * f64::from(RATE)).round(),
            from: self.position,
            stays,
        }));
        self.position = f64::NEG_INFINITY;
    }

    /// Whether some of the sound is in the next block, which is played at
    /// `pitch` if it goes by itself. Asked before any voice has played its part
    /// of that.
    pub(crate) fn is_due(&mut self, pitch: f32) -> bool {
        self.pace = match self.sound {
            Sound::Live(_) => 1.0,
            _ => pitch,
        };
        if let Some(leader) = self.leader.as_deref() {
            let Leader {
                control, at, from, ..
            } = leader;
            let is_over = control.is_finished();
            if leader.stays && !is_over {
                self.pace = control.pace();
                self.position = from + (control.position() - at);
            } else if self.position == f64::NEG_INFINITY {
                let left = if is_over {
                    0.0
                } else {
                    (at - control.position()) / f64::from(control.pace())
                };
                if left < BLOCK as f64 {
                    self.position = from - left.max(0.0).round() * f64::from(pitch);
                }
            }
        }
        self.position + BLOCK as f64 * f64::from(self.pace) > self.first
    }

    /// Let a block pass in which it does not begin.
    pub(crate) fn wait(&mut self) {
        self.position += BLOCK as f64 * f64::from(self.pace);
    }

    /// 0 while a stream's file has yet to be opened.
    pub(crate) fn channels(&self) -> usize {
        self.sound.channels().unwrap_or(0)
    }

    /// Frames of the sound, when known.
    fn length(&self) -> Option<u64> {
        match &self.sound {
            Sound::Clip(clip) => Some(clip.frames() as u64),
            Sound::Stream(stream) => stream.length(),
            Sound::Live(_) => None,
            Sound::Silence(frames) => Some(*frames),
        }
    }

    pub(crate) fn at_end(&self) -> bool {
        match self.length() {
            Some(0) => true,
            Some(length) => !self.looping && self.position >= length as f64,
            None => false,
        }
    }

    /// Where a block ends, and what each of its frames adds to the
    /// step: the speed goes evenly from the last block's to the new one.
    fn ahead(&mut self) -> (f64, f64) {
        let pitch = self.pace;
        if !self.begun {
            // The first block has nothing to come from.
            self.step = f64::from(pitch);
        }
        let bend = (f64::from(pitch) - self.step) / BLOCK as f64;
        let frames = BLOCK as f64;
        let travel = frames * self.step + 0.5 * frames * (frames - 1.0) * bend;
        (self.position + travel, bend)
    }

    /// Go on for a block that nobody hears.
    pub(crate) fn pass(&mut self) {
        let (end, _) = self.ahead();
        match &mut self.sound {
            Sound::Stream(stream) => stream.suspend(),
            Sound::Live(live) => live.pass(),
            Sound::Clip(_) | Sound::Silence(_) => {}
        }
        self.dry = false;
        self.begun = true;
        self.step = f64::from(self.pace);
        self.position = end;
    }

    /// Go on for a block that is heard: its frames, or `None` when they are
    /// not decoded yet. A sound that has not begun then waits for its first
    /// frame, and one that ran dry while it `was_heard` waits where it is; one
    /// heard again goes on until it catches up.
    pub(crate) fn play(&mut self, was_heard: bool) -> Option<Turn> {
        if matches!(self.sound, Sound::Silence(_)) {
            self.pass();
            return None;
        }
        if let Sound::Live(live) = &mut self.sound {
            live.fill();
            self.begun = true;
            self.position += BLOCK as f64;
            return Some(Turn {
                first: self.position as i64,
                count: BLOCK,
                path: None,
            });
        }
        let (end, bend) = self.ahead();
        let whole = self.position.floor();
        let turn = if bend == 0.0 && self.step == 1.0 && self.position == whole {
            Turn {
                first: whole as i64,
                count: BLOCK,
                path: None,
            }
        } else {
            let first = whole as i64 - 1;
            let count = ((end.ceil() as i64 + 2 - first) as usize).min(READ);
            let offset = self.position - first as f64;
            Turn {
                first,
                count,
                path: Some(Path::new(offset, self.step, bend, count)),
            }
        };
        let from = turn.first.max(self.first as i64);
        if let Sound::Stream(stream) = &mut self.sound
            && !stream.reach(
                from,
                (turn.first + turn.count as i64 - from).max(1) as usize,
            )
        {
            self.dry |= was_heard;
            if self.begun {
                self.step = f64::from(self.pace);
                if !self.dry {
                    self.position = end;
                }
            }
            return None;
        }
        self.begun = true;
        self.step = f64::from(self.pace);
        self.position = end;
        self.dry = !self.at_end() && !self.has_next();
        Some(turn)
    }

    /// Whether another block like the last can be played now.
    fn has_next(&self) -> bool {
        match &self.sound {
            // Two frames more than it plays, for the interpolation.
            Sound::Stream(stream) => {
                let to = self.position + BLOCK as f64 * self.step + 2.0;
                stream.holds(to.ceil() as u64)
            }
            Sound::Clip(_) | Sound::Live(_) | Sound::Silence(_) => true,
        }
    }

    /// Whether the block [`play`](Self::play) gave last is the last one there
    /// is for now: it is to fade out, or the sound stops with a click.
    pub(crate) fn runs_dry(&self) -> bool {
        self.dry
    }

    /// One channel of the block `turn`, which [`play`](Self::play) gave last.
    pub(crate) fn copy(
        &self,
        turn: &Turn,
        channel: usize,
        out: &mut [f32; BLOCK],
        scratch: &mut [f32; READ],
    ) {
        if let Sound::Live(live) = &self.sound {
            *out = live.block;
            return;
        }
        let read = |out: &mut [f32]| {
            // A loop comes round to its end, but not before its start.
            let first = turn.first.max(self.first as i64);
            let before = (first - turn.first) as usize;
            let (silent, out) = out.split_at_mut(before.min(out.len()));
            silent.fill(0.0);
            match &self.sound {
                Sound::Clip(clip) => clip.read(channel, first, self.looping, out),
                Sound::Stream(stream) => stream.copy(channel, first, out),
                Sound::Live(_) | Sound::Silence(_) => out.fill(0.0),
            }
        };
        match &turn.path {
            None => read(out),
            Some(path) => {
                let samples = &mut scratch[..turn.count];
                read(samples);
                path.along(samples, out);
            }
        }
    }
}

/// Where in a sound's samples each frame of a block falls when it is not
/// played at its own speed.
struct Path {
    /// The sample before each frame, and how far the frame is past it.
    whole: [u32; BLOCK],
    part: [f32; BLOCK],
}

impl Path {
    /// From `offset` on, at `step` samples a frame that grows by `bend` each
    /// frame, within `count` samples.
    fn new(offset: f64, step: f64, bend: f64, count: usize) -> Self {
        // In 32.32 fixed point, which a processor steps through faster than
        // it turns numbers into indices, and exact to a ten-millionth here.
        const ONE: f64 = (1u64 << 32) as f64;
        let (mut at, mut step) = ((offset * ONE) as i64, (step * ONE) as i64);
        let bend = (bend * ONE) as i64;
        let last = count.saturating_sub(3) as u32;
        let mut path = Self {
            whole: [0; BLOCK],
            part: [0.0; BLOCK],
        };
        for (whole, part) in path.whole.iter_mut().zip(&mut path.part) {
            *whole = ((at >> 32) as u32).clamp(1, last);
            *part = (at as u32 >> 1) as i32 as f32 * (1.0 / (1u32 << 31) as f32);
            at += step;
            step += bend;
        }
        path
    }

    /// `samples` at each frame, on the cubic (Catmull-Rom) curve through the
    /// four around it.
    fn along(&self, samples: &[f32], out: &mut [f32; BLOCK]) {
        const LANES: usize = 16;
        let (whole, part) = (
            self.whole.as_chunks::<LANES>().0,
            self.part.as_chunks::<LANES>().0,
        );
        let frames = whole.iter().zip(part);
        for (out, (whole, part)) in out.as_chunks_mut::<LANES>().0.iter_mut().zip(frames) {
            // Gathered first, so that the arithmetic runs on many at a time.
            let mut near = [[0.0f32; LANES]; 4];
            for (lane, whole) in whole.iter().enumerate() {
                let whole = *whole as usize;
                if let Some([a, b, c, d]) = samples.get(whole - 1..whole + 3) {
                    near[0][lane] = *a;
                    near[1][lane] = *b;
                    near[2][lane] = *c;
                    near[3][lane] = *d;
                }
            }
            let [a, b, c, d] = &near;
            for (lane, (out, t)) in out.iter_mut().zip(part).enumerate() {
                let (a, b, c, d) = (a[lane], b[lane], c[lane], d[lane]);
                let one = 0.5 * (c - a);
                let two = a - 2.5 * b + 2.0 * c - 0.5 * d;
                let three = 0.5 * (d - a) + 1.5 * (b - c);
                *out = ((three * t + two) * t + one) * t + b;
            }
        }
    }
}
const _: () = assert!(BLOCK.is_multiple_of(16));
