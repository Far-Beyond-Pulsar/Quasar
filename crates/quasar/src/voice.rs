//! One playing sound: what plays, where it is in it, and the handle the game
//! changes it through.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::fade::{Fade, FadeControl, Level};
use crate::feed::{Feed, Tap, Tapped};
use crate::field::{AHEAD, Field};
use crate::reel::{READ, Reel, Sound};
use crate::room::{Air, AirControl, Muffle, Room};
use crate::stage::{Aim, Placed, Spot, Stand, Trail};
use crate::thrown::{Thrown, ThrownControl, Walls};
use crate::wave::Wave;

use crate::{BLOCK, RATE};

/// The slowest and fastest a sound plays.
pub const PITCH: std::ops::RangeInclusive<f32> = 0.05..=4.0;

pub(crate) fn load(bits: &AtomicU32) -> f32 {
    f32::from_bits(bits.load(Ordering::Relaxed))
}

pub(crate) fn store(bits: &AtomicU32, value: f32) {
    bits.store(value.to_bits(), Ordering::Relaxed);
}

/// What the game changes about a playing sound, and what it reads back.
/// Lock-free: the mixer reads it once per block.
#[derive(Debug)]
pub struct VoiceControl {
    level: AtomicU32,
    to: [AtomicU32; 3],
    spread: AtomicU32,
    /// The rotation of an ambisonic sound field, row by row.
    rotation: [AtomicU32; 9],
    air: AirControl,
    thrown: ThrownControl,
    pitch: AtomicU32,
    /// The pitch the next block is played at: those that follow the sound
    /// have to take the same as it does.
    pace: AtomicU32,
    priority: AtomicU32,
    /// The bus it plays into, by its id.
    bus: AtomicU32,
    /// The one channel of the sound it plays, from 1 on; 0 for all of it.
    channel: AtomicU32,
    /// Voices that hear the same reading of the sound; 0 when it has its own.
    company: AtomicU32,
    fade: FadeControl,
    /// Seconds the end fades over.
    stop_fade: AtomicU32,
    stopping: AtomicBool,
    finished: AtomicBool,
    mixed: AtomicBool,
    /// Frames played, as `f64` bits; below 0 while it has yet to begin.
    position: AtomicU64,
}

impl VoiceControl {
    pub fn new(placed: Placed, pitch: f32, priority: f32) -> Arc<Self> {
        Arc::new(Self {
            level: AtomicU32::new(placed.level.to_bits()),
            to: placed.to.map(|side| AtomicU32::new(side.to_bits())),
            spread: AtomicU32::new(0),
            rotation: std::array::from_fn(|at| AtomicU32::new(AHEAD[at / 3][at % 3].to_bits())),
            air: AirControl::default(),
            thrown: ThrownControl::default(),
            pitch: AtomicU32::new(pitch.to_bits()),
            pace: AtomicU32::new(pitch.to_bits()),
            priority: AtomicU32::new(priority.to_bits()),
            bus: AtomicU32::new(0),
            channel: AtomicU32::new(0),
            company: AtomicU32::new(0),
            fade: FadeControl::default(),
            stop_fade: AtomicU32::new(0),
            stopping: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            mixed: AtomicBool::new(false),
            position: AtomicU64::new(f64::NEG_INFINITY.to_bits()),
        })
    }

    pub fn place(&self, placed: Placed) {
        store(&self.level, placed.level);
        for (to, side) in self.to.iter().zip(placed.to) {
            store(to, side);
        }
    }

    pub fn placed(&self) -> Placed {
        Placed {
            level: load(&self.level),
            to: [0, 1, 2].map(|side| load(&self.to[side])),
        }
    }

    /// How wide the sound is: 0, as it starts, is a point where it is placed,
    /// 1 is all around. Its loudness stays the same.
    pub fn set_spread(&self, spread: f32) {
        store(&self.spread, spread);
    }

    /// Within 0 to 1.
    pub fn spread(&self) -> f32 {
        let spread = load(&self.spread);
        if spread > 0.0 { spread.min(1.0) } else { 0.0 }
    }

    /// Turn an ambisonic sound ([`Voice::ambisonic`]) by `matrix`, a rotation
    /// of `[right, up, back]` by rows. For a sound field that stays in the
    /// world as the listener turns, this is the inverse (transpose) of the
    /// listener's orientation. It goes there within a block.
    pub fn set_rotation(&self, matrix: [[f32; 3]; 3]) {
        for (bits, value) in self.rotation.iter().zip(matrix.as_flattened()) {
            store(bits, *value);
        }
    }

    pub fn rotation(&self) -> [[f32; 3]; 3] {
        std::array::from_fn(|row| std::array::from_fn(|at| load(&self.rotation[3 * row + at])))
    }

    /// What is between the sound and the listener. Only a sound mixed to one
    /// channel ([`Start::mono`]) or that has one is heard through it.
    pub fn set_air(&self, air: Air) {
        self.air.set(air);
    }

    pub fn air(&self) -> Air {
        self.air.get()
    }

    /// What the wall `at` ([`MOST_THROWN`](crate::MOST_THROWN) at most) throws
    /// back of it. One that goes on being the same wall keeps its number: its
    /// way gets longer or shorter as something moves, where another's fades
    /// in. Heard of the same sounds as [`set_air`](Self::set_air).
    pub fn set_thrown(&self, at: usize, thrown: Thrown) {
        self.thrown.set(at, thrown);
    }

    pub fn thrown(&self, at: usize) -> Thrown {
        self.thrown.get(at)
    }

    pub fn set_pitch(&self, pitch: f32) {
        store(&self.pitch, pitch);
    }

    /// The pitch as it is played: within [`PITCH`].
    pub fn pitch(&self) -> f32 {
        let pitch = load(&self.pitch);
        if pitch.is_finite() {
            pitch.clamp(*PITCH.start(), *PITCH.end())
        } else {
            1.0
        }
    }

    pub(crate) fn pace(&self) -> f32 {
        load(&self.pace)
    }

    /// Play the next block at the pitch that is wanted now.
    pub(crate) fn keep_pace(&self) {
        store(&self.pace, self.pitch());
    }

    /// How many times as loud as it is the sound counts when more sounds are
    /// audible than are mixed.
    pub fn set_priority(&self, priority: f32) {
        store(&self.priority, priority);
    }

    pub fn priority(&self) -> f32 {
        load(&self.priority)
    }

    /// Play into the bus `id` ([`BusControl::new`](crate::BusControl::new)),
    /// or into the desk's first while there is no such bus.
    pub fn set_bus(&self, id: u32) {
        self.bus.store(id, Ordering::Relaxed);
    }

    pub fn bus(&self) -> u32 {
        self.bus.load(Ordering::Relaxed)
    }

    /// Play only this channel of the sound, from 1 on, or all of it at 0. A
    /// voice that plays in a [`Feed`] fades from the one to the other; one with
    /// a reading of its own plays all of the sound, whatever is asked here.
    pub fn set_channel(&self, channel: u32) {
        self.channel.store(channel, Ordering::Relaxed);
    }

    pub fn channel(&self) -> u32 {
        self.channel.load(Ordering::Relaxed)
    }

    pub(crate) fn set_company(&self, voices: usize) {
        self.company.store(voices as u32, Ordering::Release);
    }

    /// How many voices started together in one [`Feed`], this one included; 0
    /// for one with a reading of its own.
    pub fn company(&self) -> usize {
        self.company.load(Ordering::Acquire) as usize
    }

    /// What the sound is ranked by when more are audible than are mixed: how
    /// loud it is before its bus, times its priority.
    pub fn score(&self) -> f32 {
        let loud = load(&self.level).max(self.air().room);
        let score = loud * load(&self.priority);
        if score.is_finite() { score } else { 0.0 }
    }

    /// Get louder or quieter than where it is placed makes it, at once or once
    /// the sound is at an exact place. It goes there from what it is then.
    ///
    /// The last one that was asked for counts: one that has yet to begin does
    /// not happen. One for before the sound's first sample is how it starts.
    /// Ask from one thread at a time. Nothing comes after a
    /// [`stop`](Self::stop).
    pub fn fade(&self, fade: Fade) {
        self.fade.set(fade);
    }

    /// End, fading out over `seconds` (or as long as it takes not to click).
    pub fn stop(&self, seconds: f32) {
        store(&self.stop_fade, seconds);
        self.stopping.store(true, Ordering::Release);
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    /// Whether the sound has ended (or could never start).
    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    pub fn finish(&self) {
        self.mixed.store(false, Ordering::Relaxed);
        self.finished.store(true, Ordering::Release);
    }

    /// Whether the sound was mixed in the last block. One that was not plays
    /// on unheard and keeps its place.
    pub fn is_mixed(&self) -> bool {
        self.mixed.load(Ordering::Relaxed)
    }

    /// Seconds played so far, at the sound's own speed. A loop counts on.
    pub fn seconds(&self) -> f64 {
        self.position().max(0.0) / f64::from(RATE)
    }

    /// Whether anything of it was played. One that is to start later
    /// ([`Start::from`], [`Voice::after`]) has yet to begin.
    pub fn has_begun(&self) -> bool {
        self.position() >= 0.0
    }

    pub(crate) fn position(&self) -> f64 {
        f64::from_bits(self.position.load(Ordering::Relaxed))
    }

    fn set_position(&self, frames: f64) {
        self.position.store(frames.to_bits(), Ordering::Relaxed);
    }
}

/// How a sound starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    pub looping: bool,
    /// Both channels of a stereo sound mixed to one, for a sound that has a
    /// place: its own left and right are not the listener's.
    pub mono: bool,
    /// How loud it starts, times where it is placed, until it is told to
    /// [`fade`](VoiceControl::fade).
    pub level: f32,
    /// Seconds to fade in.
    pub fade_in: f32,
    /// Seconds into the sound to start at. Below 0 it starts so much later,
    /// to the sample: at -2, in two seconds.
    pub from: f64,
}

impl Default for Start {
    fn default() -> Self {
        Self {
            looping: false,
            mono: false,
            level: 1.0,
            fade_in: 0.0,
            from: 0.0,
        }
    }
}

/// Seconds a change of level takes when no fade is asked for: long enough
/// not to click, short enough to follow a turning head.
pub(crate) const RAMP: f32 = 0.012;

/// The largest change of level per block for a full swing over `seconds`.
pub(crate) fn per_block(seconds: f32) -> f32 {
    let seconds = if seconds.is_finite() { seconds } else { 0.0 };
    BLOCK as f32 / (seconds.max(RAMP) * RATE as f32)
}

pub(crate) fn approach(current: f32, target: f32, step: f32) -> f32 {
    if (target - current).abs() <= step {
        target
    } else {
        current + step.copysign(target - current)
    }
}

/// Room the mixer lends each voice and feed in turn.
pub(crate) struct Scratch {
    pub samples: [f32; READ],
    /// A block for the left and the right ear.
    ears: [[f32; BLOCK]; 2],
    delayed: [[f32; BLOCK]; 2],
    tapped: Tapped,
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            samples: [0.0; READ],
            ears: [[0.0; BLOCK]; 2],
            delayed: [[0.0; BLOCK]; 2],
            tapped: Tapped::default(),
        }
    }
}

/// Where a voice has its sound from.
enum Source {
    Own(Reel),
    /// A reading it shares.
    Feed(Box<Tap>),
}

/// A playing sound, owned by the mixer.
pub struct Voice {
    pub(crate) control: Arc<VoiceControl>,
    source: Source,
    start: Start,
    level: Level,
    now: Moment,
    muffle: Muffle,
    trail: Trail,
    /// For an ambisonic sound.
    field: Option<Box<Field>>,
    /// The bus it is in: one it is to change is left silent first.
    pub(crate) bus: u32,
    /// Chosen to be heard.
    pub(crate) heard: bool,
    /// It has yet to begin, and not in the next block.
    pub(crate) waits: bool,
    begun: bool,
}

/// How a voice sounds at the edge of a block; within one it goes evenly from
/// one to the next.
#[derive(Clone, Copy)]
struct Moment {
    level: f32,
    /// Where it comes from, and what that comes to.
    to: [f32; 3],
    spread: f32,
    spot: Spot,
    air: Air,
    /// Fades as the voice is heard or no more.
    heard: f32,
}

impl Moment {
    fn aim(&self) -> Aim<'_> {
        Aim {
            spot: &self.spot,
            level: self.level * self.heard,
        }
    }
}

/// Where a voice plays besides its bus.
pub(crate) struct Around<'a> {
    pub room: &'a mut Room,
    /// How loud its bus is, which what fills the room does not go through.
    pub bus: f32,
    pub walls: &'a mut Walls,
}

/// What became of a voice in a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    /// It was added to the mix.
    Mixed,
    /// It plays on unheard.
    Unheard,
    Ended,
}

impl Voice {
    /// A voice of a sound with one or two channels, all of which it plays. A
    /// [`Feed`] is for one with more, or for one of them.
    pub fn new(control: Arc<VoiceControl>, sound: Sound, start: Start) -> Self {
        let reel = Reel::new(sound, start.looping, start.from);
        Self::with(control, Source::Own(reel), start)
    }

    /// A voice of an ambisonic sound: AmbiX (ACN channel order, SN3D) of an
    /// order from 1 to 7, so 4, 9, 16 and so on up to 64 channels. It is
    /// decoded to the speakers of the [`Stage`](crate::Stage), on headphones
    /// to speakers around the head. It comes from all around, so where it is
    /// [placed](VoiceControl::place) only sets its level; turn it with
    /// [`VoiceControl::set_rotation`]. What is between a sound and the
    /// listener, its walls and the room are not heard of it.
    ///
    /// # Errors
    ///
    /// Gives `sound` back, untouched, if it has another number of channels, or
    /// if that is not [known](Sound::channels) yet: what the voice needs is
    /// made here, for so many channels, as the mixer allocates nothing. A
    /// stream has to be [fed](crate::StreamFeeder::feed) once before.
    pub fn ambisonic(
        control: Arc<VoiceControl>,
        sound: Sound,
        start: Start,
    ) -> Result<Self, Box<Sound>> {
        let Some(field) = sound.channels().and_then(Field::new) else {
            return Err(Box::new(sound));
        };
        let reel = Reel::new(sound, start.looping, start.from);
        Ok(Self {
            field: Some(Box::new(field)),
            ..Self::with(control, Source::Own(reel), start)
        })
    }

    /// A voice that hears a feed with others.
    pub(crate) fn tapping(control: Arc<VoiceControl>, tap: Tap, start: Start) -> Self {
        Self::with(control, Source::Feed(Box::new(tap)), start)
    }

    fn with(control: Arc<VoiceControl>, source: Source, start: Start) -> Self {
        Self {
            level: Level::new(start.level, start.fade_in),
            now: Moment {
                level: 0.0,
                to: [0.0; 3],
                spread: 0.0,
                spot: Spot::default(),
                air: Air::CLEAR,
                heard: 0.0,
            },
            muffle: Muffle::default(),
            trail: Trail::default(),
            field: None,
            bus: control.bus(),
            control,
            source,
            start,
            heard: false,
            waits: false,
            begun: false,
        }
    }

    /// Start when `leader` is `at` seconds into its own sound (a loop counts
    /// on), or once it has ended: what follows its last sample does so without
    /// a gap. [`Start::from`] counts from there.
    pub fn after(mut self, leader: Arc<VoiceControl>, at: f64) -> Self {
        if let Source::Own(reel) = &mut self.source {
            reel.follow(leader, at, false);
        }
        self
    }

    /// Start when `leader` is `at` seconds into its own sound, and stay in
    /// time with it to the sample: this goes at its pitch, and where a file is
    /// not read in time some of this is missed, not late. Several sounds that
    /// go along with one leader are in time with each other so. After the
    /// leader's end it goes on by itself.
    ///
    /// The leader may be [`Sound::Silence`] of any length: a clock.
    pub fn along(mut self, leader: Arc<VoiceControl>, at: f64) -> Self {
        if let Source::Own(reel) = &mut self.source {
            reel.follow(leader, at, true);
        }
        self
    }

    /// Look whether it begins, or goes on, in the next block, `feed` being the
    /// one it hears. Whether anything of it is to be heard then: it may have
    /// faded out, too.
    pub(crate) fn look_ahead(&mut self, feed: Option<&Feed>) -> bool {
        self.level.look(&self.control.fade);
        let position = match &mut self.source {
            Source::Own(reel) => {
                self.waits = !reel.is_due(self.control.pace());
                reel.position()
            }
            Source::Feed(_) => {
                self.waits = feed.is_some_and(|feed| feed.waits);
                feed.map_or(0.0, Feed::position)
            }
        };
        !self.waits && !self.level.is_silent(position)
    }

    /// The feed it hears, if it has no sound of its own.
    pub(crate) fn tap(&mut self) -> Option<&mut Tap> {
        match &mut self.source {
            Source::Own(_) => None,
            Source::Feed(tap) => Some(tap),
        }
    }

    /// Whether anything of it was heard in the last block.
    pub(crate) fn was_heard(&self) -> bool {
        self.now.heard > 0.0
    }

    /// Go where the game wants the sound. Whether it is there.
    pub(crate) fn follow_bus(&mut self) -> bool {
        let wanted = self.control.bus();
        if !self.begun || self.now.heard <= 0.0 {
            self.bus = wanted;
        }
        self.bus == wanted
    }

    /// Where it is on `stand`, which took another's place.
    pub(crate) fn stand_on(&mut self, stand: &Stand) {
        self.now.spot = stand.spot(self.now.to, self.now.spread);
    }

    /// Play one block, added to `mix` when the voice is heard, and to what is
    /// `around` as far as it is heard there. One that hears a `feed` takes its
    /// share of the block that one has just played.
    pub(crate) fn play(
        &mut self,
        mix: &mut Wave,
        around: Around<'_>,
        stand: &Stand,
        feed: Option<&Feed>,
        scratch: &mut Scratch,
    ) -> Step {
        let step = self.advance(mix, around, stand, feed, scratch);
        self.control
            .mixed
            .store(step == Step::Mixed, Ordering::Relaxed);
        let position = match &self.source {
            Source::Own(reel) => reel.place(),
            Source::Feed(_) => feed.map_or(0.0, Feed::place),
        };
        self.control.set_position(position);
        self.control.keep_pace();
        if step == Step::Ended {
            self.control.finish();
        }
        step
    }

    fn advance(
        &mut self,
        mix: &mut Wave,
        around: Around<'_>,
        stand: &Stand,
        feed: Option<&Feed>,
        scratch: &mut Scratch,
    ) -> Step {
        let stopping = self.control.is_stopping();
        if self.waits && !stopping {
            if let Source::Own(reel) = &mut self.source {
                reel.wait();
            }
            return Step::Unheard;
        }
        let placed = self.control.placed();
        let spread = self.control.spread();
        if !self.begun {
            // The first block has nothing to come from.
            self.now.level = placed.level;
            self.now.to = placed.to;
            self.now.spread = spread;
            self.now.spot = stand.spot(placed.to, spread);
            self.now.air = self.control.air();
            self.now.heard = if self.heard { 1.0 } else { 0.0 };
        }
        let from = self.now;
        let air = self.control.air();
        let glide = |now: f32, to: f32| approach(now, to, per_block(0.0));
        let mut to = Moment {
            air: Air {
                middle: glide(from.air.middle, air.middle),
                high: glide(from.air.high, air.high),
                room: glide(from.air.room, air.room),
            },
            level: glide(from.level, placed.level),
            to: from.to,
            spread: from.spread,
            spot: from.spot,
            heard: approach(
                from.heard,
                if self.heard { 1.0 } else { 0.0 },
                per_block(0.0),
            ),
        };
        let unheard = !self.heard && from.heard <= 0.0;
        let over = match &self.source {
            Source::Own(reel) => reel.at_end(),
            Source::Feed(_) => feed.is_none_or(Feed::is_over),
        };
        if over || self.level.has_ended() || (stopping && (unheard || !self.begun)) {
            return Step::Ended;
        }
        if stopping {
            self.level.stop(load(&self.control.stop_fade));
        }
        // A feed is at the block's end already.
        let block = match &self.source {
            Source::Own(reel) => Some((reel.position(), reel.first(), reel.pace())),
            Source::Feed(_) => feed.map(|feed| (feed.began(), feed.first(), feed.pace())),
        };
        let (position, first, pace) = block.unwrap_or((0.0, 0.0, 1.0));
        if unheard {
            self.level.play(position, first, pace);
            let ends = match &mut self.source {
                Source::Own(reel) => {
                    reel.pass();
                    reel.at_end()
                }
                Source::Feed(_) => feed.is_none_or(Feed::ends),
            };
            self.begun = true;
            self.now = Moment { heard: 0.0, ..to };
            return if ends || self.level.has_ended() {
                Step::Ended
            } else {
                Step::Unheard
            };
        }

        // Only now: it is not looked for while nobody hears the sound.
        if placed.to != from.to || spread != from.spread {
            to.to = placed.to;
            to.spread = spread;
            to.spot = stand.spot(placed.to, spread);
        }

        // The block as it is played, or nothing decoded here yet.
        let [left, right] = &mut scratch.ears;
        let played = match &mut self.source {
            Source::Own(reel) => reel.play(from.heard > 0.0).map(|turn| {
                if let Some(field) = &mut self.field {
                    for (channel, out) in field.channels.iter_mut().enumerate() {
                        reel.copy(&turn, channel, out, &mut scratch.samples);
                    }
                    return (false, reel.at_end(), reel.runs_dry());
                }
                reel.copy(&turn, 0, left, &mut scratch.samples);
                let is_stereo = reel.channels() == 2;
                if is_stereo {
                    reel.copy(&turn, 1, right, &mut scratch.samples);
                }
                if is_stereo && self.start.mono {
                    for (l, r) in left.iter_mut().zip(&*right) {
                        *l = 0.5 * (*l + r);
                    }
                }
                (
                    !is_stereo || self.start.mono,
                    reel.at_end(),
                    reel.runs_dry(),
                )
            }),
            Source::Feed(tap) => feed.filter(|feed| feed.has_played()).map(|feed| {
                tap.hear(feed, [&mut *left, &mut *right], &mut scratch.tapped);
                (tap.is_mono(), feed.ends(), feed.runs_dry())
            }),
        };
        let Some((is_mono, ends, runs_dry)) = played else {
            if self.begun {
                self.level.play(position, first, pace);
                self.now = Moment { heard: 0.0, ..to };
            }
            return Step::Unheard;
        };
        if runs_dry {
            to.heard = 0.0;
        }
        let slope = self.level.play(position, first, pace);
        if let Some(field) = &mut self.field {
            if !slope.is_whole() {
                field
                    .channels
                    .iter_mut()
                    .for_each(|signal| slope.shape(signal));
            }
            field.turn(self.control.rotation());
            let levels = [from.level * from.heard, to.level * to.heard];
            stand.play_field(mix, field, levels, &mut scratch.delayed[0]);
            self.begun = true;
            self.now = to;
            return if self.level.has_ended() || ends {
                Step::Ended
            } else {
                Step::Mixed
            };
        }
        if !slope.is_whole() {
            slope.shape(left);
            if !is_mono {
                slope.shape(right);
            }
        }
        let ramp = |start: f32, end: f32| {
            let slope = (end - start) / BLOCK as f32;
            move |frame: usize| start + slope * frame as f32
        };
        if is_mono {
            // Walls throw back what the sound is, whatever is on its own way.
            let of = (Arc::as_ptr(&self.control) as usize, self.bus);
            let loudness = (from.heard, to.heard);
            let thrown = &self.control.thrown;
            around.walls.hear(of, thrown, left, loudness, !self.begun);
            self.muffle.play(left, from.air, to.air);
            let sent = [&from, &to].map(|m| m.air.room * m.heard * around.bus);
            if sent != [0.0; 2] {
                let gain = ramp(sent[0], sent[1]);
                for (i, (out, sample)) in around.room.sent.iter_mut().zip(&*left).enumerate() {
                    *out += sample * gain(i);
                }
                around.room.fed = true;
            }
        }
        let aims = [from.aim(), to.aim()];
        if is_mono {
            let spare = &mut scratch.delayed;
            self.trail.play(mix, stand, left, aims, spare);
        } else {
            for (ear, samples) in [&*left, &*right].into_iter().enumerate() {
                mix.add_ear(ear, samples, aims.map(|aim| aim.ear(ear)));
            }
        }
        self.begun = true;
        self.now = to;
        if self.level.has_ended() || ends {
            Step::Ended
        } else {
            Step::Mixed
        }
    }
}
