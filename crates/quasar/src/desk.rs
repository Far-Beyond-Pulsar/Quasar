//! The mixing desk: buses that sounds play into, saved mixes that change
//! them, and rules that lower one bus while another is loud.
//!
//! A [`Desk`] is made off the device's thread and handed to the mixer whole
//! ([`MixerHandle::set_desk`](crate::MixerHandle::set_desk)), which goes on
//! from what the last one was doing: a fader that moved glides to its new
//! place, and a filter keeps ringing. What a game changes while it plays (a
//! bus's volume, whether a mix is on) goes through [`BusControl`] and
//! [`MixControl`] and needs no new desk.
//!
//! A bus nothing plays into costs next to nothing. One that is heard costs
//! about what a voice does, and more for each filter it uses. On headphones a
//! bus holds what goes to every speaker around the head
//! ([`stage`](crate::stage)), so what it does it does to every direction.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use quasar_dsp::biquad::BiquadFilter;
use quasar_dsp::vbap::ramp_add;

use crate::voice::{approach, load, per_block, store};
use crate::wave::{AROUND, Wave, bits};
use crate::{BLOCK, RATE};

/// Decibels from which on down a level is silence.
pub const SILENCE_DB: f32 = -80.0;
/// A low pass up here, and a high pass down there, let everything through.
pub const OPEN_LOW_PASS: f32 = 20_000.0;
pub const OPEN_HIGH_PASS: f32 = 20.0;

/// The amplitude of a level in decibels, 0 from [`SILENCE_DB`] down.
pub fn amplitude(db: f32) -> f32 {
    if db > SILENCE_DB {
        10.0f32.powf(db / 20.0)
    } else {
        0.0
    }
}

/// The level of an amplitude in decibels, never under [`SILENCE_DB`].
pub fn decibels(amplitude: f32) -> f32 {
    if amplitude > 1.0e-4 {
        20.0 * amplitude.log10()
    } else {
        SILENCE_DB
    }
}

/// What the game changes about a bus while it plays, and what its meter
/// shows. It outlives the desks it is on.
#[derive(Debug)]
pub struct BusControl {
    id: u32,
    volume: AtomicU32,
    /// What its own sounds are heard at: every fader on their way out.
    heard_at: AtomicU32,
    peak: [AtomicU32; 2],
    lowered: AtomicU32,
    squeezed: AtomicU32,
    paused: AtomicBool,
}

impl BusControl {
    /// `id` is what voices name the bus by
    /// ([`VoiceControl::set_bus`](crate::VoiceControl::set_bus)).
    pub fn new(id: u32) -> Arc<Self> {
        Arc::new(Self {
            id,
            volume: AtomicU32::new(1.0f32.to_bits()),
            heard_at: AtomicU32::new(1.0f32.to_bits()),
            peak: Default::default(),
            lowered: AtomicU32::default(),
            squeezed: AtomicU32::default(),
            paused: AtomicBool::default(),
        })
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    /// The game's own volume for the bus, times its fader: a player's
    /// setting. 1 leaves the fader as it is.
    pub fn set_volume(&self, volume: f32) {
        store(
            &self.volume,
            if volume.is_finite() {
                volume.max(0.0)
            } else {
                1.0
            },
        );
    }

    pub fn volume(&self) -> f32 {
        load(&self.volume)
    }

    /// The amplitude sounds on the bus are heard at, with every fader, mix
    /// and rule between it and the output.
    pub fn heard_at(&self) -> f32 {
        load(&self.heard_at)
    }

    /// Whether a saved mix holds its sounds ([`Change::pauses`]).
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// The loudest sample lately, left and right: it falls 20 dB in 1.5 s.
    pub fn peak(&self) -> [f32; 2] {
        [load(&self.peak[0]), load(&self.peak[1])]
    }

    /// Decibels a [`Duck`] takes from the bus now, as a negative number.
    pub fn lowered_db(&self) -> f32 {
        load(&self.lowered)
    }

    /// Decibels the bus's compressor takes from it now, as a negative number.
    pub fn squeezed_db(&self) -> f32 {
        load(&self.squeezed)
    }
}

/// Whether a saved mix is on, and how far it has faded in.
#[derive(Debug, Default)]
pub struct MixControl {
    on: AtomicBool,
    weight: AtomicU32,
}

impl MixControl {
    pub fn set_on(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
    }

    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// 0 while it changes nothing, 1 once it is all there.
    pub fn weight(&self) -> f32 {
        load(&self.weight)
    }
}

/// The range a bus lets through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub high_pass: f32,
    pub low_pass: f32,
}

impl Default for Range {
    fn default() -> Self {
        Self {
            high_pass: OPEN_HIGH_PASS,
            low_pass: OPEN_LOW_PASS,
        }
    }
}

/// Bass, middle and treble, in decibels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tone {
    /// Below 120 Hz.
    pub low: f32,
    /// Around `middle_hz`.
    pub middle: f32,
    pub middle_hz: f32,
    /// Above 6 kHz.
    pub high: f32,
}

/// Evens out loudness: what is over a level is brought closer to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compressor {
    /// Decibels from which on it works.
    pub above: f32,
    /// Decibels over it that come to one decibel.
    pub ratio: f32,
    /// Seconds to take hold, and to let go.
    pub attack: f32,
    pub release: f32,
    /// Decibels added after it.
    pub makeup: f32,
}

/// One bus.
#[derive(Clone, Debug)]
pub struct Bus {
    pub control: Arc<BusControl>,
    /// The bus it plays into, by its place in [`Desk::new`]'s list, before
    /// its own. The first bus is what is heard, and has none.
    pub parent: usize,
    /// The fader, in decibels.
    pub volume: f32,
    pub muted: bool,
    pub range: Range,
    pub tone: Tone,
    pub compressor: Option<Compressor>,
}

impl Bus {
    /// A bus that changes nothing.
    pub fn new(control: Arc<BusControl>, parent: usize) -> Self {
        Self {
            control,
            parent,
            volume: 0.0,
            muted: false,
            range: Range::default(),
            tone: Tone::default(),
            compressor: None,
        }
    }
}

/// Lowers one bus while another is loud, as music under speech.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Duck {
    /// The bus that is listened to, and the one that is lowered.
    pub listens: usize,
    pub lowers: usize,
    /// Decibels it is lowered by, as a positive number.
    pub by: f32,
    /// Decibels from which on the first counts as loud.
    pub above: f32,
    /// Seconds to go down, to stay there after the last loud moment, and to
    /// come back.
    pub attack: f32,
    pub hold: f32,
    pub release: f32,
}

/// What a saved mix does to one bus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub bus: usize,
    /// Decibels added to its fader; [`SILENCE_DB`] or less silences it.
    pub volume: f32,
    /// The narrower of this and the bus's own holds.
    pub range: Range,
    /// Once the mix is all there, the bus's sounds and those of the buses
    /// that play into it stand still until it is switched off: the world
    /// behind a pause menu.
    pub pauses: bool,
}

/// A saved mix: changes to buses that are switched on together. Any number
/// are on at once and add up.
#[derive(Clone, Debug)]
pub struct Mix {
    pub control: Arc<MixControl>,
    pub changes: Vec<Change>,
    /// Seconds.
    pub fade_in: f32,
    pub fade_out: f32,
}

/// The desk as the mixer runs it. See the module.
pub struct Desk {
    strips: Vec<Strip>,
    /// The strip of each bus id; the first for one that is not on the desk.
    by_id: Vec<u32>,
    mixes: Vec<(Mix, f32)>,
    ducks: Vec<Ducking>,
    /// It goes on from the last desk's state.
    fresh: bool,
}

struct Ducking {
    rule: Duck,
    /// 0 to 1 of the way down.
    amount: f32,
    /// Seconds left before it may come back.
    hold: f32,
}

impl Desk {
    /// A desk of `buses`, parents before their children. The first is what
    /// is heard. What names a bus that is not there does nothing, and a rule
    /// that would lower the bus it listens to is left out: it would hear
    /// itself and pump.
    pub fn new(mut buses: Vec<Bus>, mixes: Vec<Mix>, ducks: Vec<Duck>) -> Self {
        if buses.is_empty() {
            buses.push(Bus::new(BusControl::new(0), 0));
        }
        for (at, bus) in buses.iter_mut().enumerate() {
            if bus.parent >= at {
                bus.parent = 0;
            }
        }
        let plays_into = |mut bus: usize, wanted: usize| {
            while bus != wanted && bus != 0 {
                bus = buses[bus].parent;
            }
            bus == wanted
        };
        let count = buses.len();
        let ducks = ducks
            .into_iter()
            .filter(|duck| duck.listens < count && duck.lowers < count)
            .filter(|duck| !plays_into(duck.listens, duck.lowers))
            .map(|rule| Ducking {
                rule,
                amount: 0.0,
                hold: 0.0,
            })
            .collect();
        let mixes = mixes
            .into_iter()
            .map(|mut mix| {
                mix.changes.retain(|change| change.bus < count);
                (mix, 0.0)
            })
            .collect();
        let ids = buses.iter().map(|bus| bus.control.id as usize + 1);
        let mut by_id = vec![0; ids.max().unwrap_or(0)];
        // The first of two with the same number.
        for (at, bus) in buses.iter().enumerate().rev() {
            by_id[bus.control.id as usize] = at as u32;
        }
        Self {
            strips: buses.into_iter().map(Strip::new).collect(),
            by_id,
            mixes,
            ducks,
            fresh: true,
        }
    }

    /// The place of the bus `id` on the desk.
    pub(crate) fn place(&self, id: u32) -> usize {
        self.by_id.get(id as usize).map_or(0, |at| *at as usize)
    }

    /// Go on from where `last` was.
    pub(crate) fn follow(&mut self, last: &mut Desk) {
        if last.fresh {
            return;
        }
        for strip in &mut self.strips {
            let id = strip.bus.control.id;
            let before = last.strips.iter_mut().find(|s| s.bus.control.id == id);
            if let Some(before) = before {
                std::mem::swap(&mut strip.state, &mut before.state);
            }
        }
        for (mix, weight) in &mut self.mixes {
            let before = |(before, _): &&(Mix, f32)| Arc::ptr_eq(&before.control, &mix.control);
            if let Some((_, before)) = last.mixes.iter().find(before) {
                *weight = *before;
            }
        }
        for ducking in &mut self.ducks {
            let ends = |desk: &[Strip], rule: &Duck| {
                [rule.listens, rule.lowers].map(|at| desk[at].bus.control.id)
            };
            let own = ends(&self.strips, &ducking.rule);
            let before = |before: &&Ducking| ends(&last.strips, &before.rule) == own;
            if let Some(before) = last.ducks.iter().find(before) {
                (ducking.amount, ducking.hold) = (before.amount, before.hold);
            }
        }
        self.fresh = false;
    }

    /// Settle where every fader and filter goes in the next block.
    pub(crate) fn begin(&mut self, held: bool) {
        for strip in &mut self.strips {
            strip.to_volume = strip.bus.volume;
            strip.to_range = strip.bus.range;
            strip.lowered = 0.0;
            strip.to_open = 1.0;
        }
        for (mix, weight) in &mut self.mixes {
            let on = mix.control.is_on();
            let (to, seconds) = if on {
                (1.0, mix.fade_in)
            } else {
                (0.0, mix.fade_out)
            };
            *weight = if self.fresh {
                to
            } else {
                approach(*weight, to, per_block(seconds))
            };
            store(&mix.control.weight, *weight);
            if *weight <= 0.0 {
                continue;
            }
            for change in &mix.changes {
                let strip = &mut self.strips[change.bus];
                strip.to_volume += change.volume.max(SILENCE_DB) * *weight;
                if change.pauses && on && *weight >= 1.0 {
                    strip.to_open = 0.0;
                }
                // Evenly to the ear: by octaves.
                let toward = |open: f32, cut: f32| open * (cut / open).powf(*weight);
                strip.to_range.low_pass = strip
                    .to_range
                    .low_pass
                    .min(toward(OPEN_LOW_PASS, change.range.low_pass));
                strip.to_range.high_pass = strip
                    .to_range
                    .high_pass
                    .max(toward(OPEN_HIGH_PASS, change.range.high_pass));
            }
        }
        for Ducking { rule, amount, .. } in &self.ducks {
            // Two rules for one bus do not add up: the stronger holds.
            let strip = &mut self.strips[rule.lowers];
            strip.lowered = strip.lowered.min(-rule.by.max(0.0) * amount);
        }
        for at in 0..self.strips.len() {
            let (above, open) = match at {
                0 => (1.0, if held { 0.0 } else { 1.0 }),
                _ => {
                    let parent = &self.strips[self.strips[at].bus.parent];
                    (parent.heard_at, parent.to_open)
                }
            };
            let strip = &mut self.strips[at];
            strip.to_open = strip.to_open.min(open);
            strip.to_gain = if strip.bus.muted {
                0.0
            } else {
                amplitude(strip.to_volume + strip.lowered) * strip.bus.control.volume()
            };
            if !strip.state.begun {
                strip.state.begun = true;
                strip.state.open = strip.to_open;
                strip.state.gain = strip.to_gain;
                strip.state.range = strip.to_range;
            }
            // A fader on its way down still lets something through.
            strip.heard_at = above * strip.to_gain.max(strip.state.gain);
            store(&strip.bus.control.heard_at, above * strip.to_gain);
            store(&strip.bus.control.lowered, strip.lowered);
            let paused = strip.to_open <= 0.0 && !held;
            strip.bus.control.paused.store(paused, Ordering::Relaxed);
        }
        self.fresh = false;
    }

    /// Whether sounds of the bus at `place` go on in this block.
    pub(crate) fn goes(&self, place: usize) -> bool {
        let strip = &self.strips[place];
        strip.to_open > 0.0 || strip.state.open > 0.0
    }

    /// The amplitude sounds of the bus at `place` reach the output at.
    pub(crate) fn heard_at(&self, place: usize) -> f32 {
        self.strips[place].heard_at
    }

    /// The amplitude sounds of the bus at `place` reach the first bus at.
    pub(crate) fn level_at(&self, place: usize) -> f32 {
        let first = self.strips[0].heard_at;
        if place == 0 || first <= 0.0 {
            1.0
        } else {
            self.strips[place].heard_at / first
        }
    }

    /// Where a sound of the bus at `place` adds itself. `add` says whether it
    /// did.
    pub(crate) fn feed<R>(&mut self, place: usize, add: impl FnOnce(&mut Wave) -> (R, bool)) -> R {
        let strip = &mut self.strips[place];
        let (result, fed) = add(&mut strip.wave);
        strip.fed |= fed;
        result
    }

    /// Every bus into the one it plays into, and the first into `out`.
    /// `loudness` is how loud each speaker around is on the left and right.
    pub(crate) fn mix(&mut self, out: &mut Wave, loudness: Option<&[[f32; 2]; AROUND]>) {
        for strip in &mut self.strips {
            strip.open();
        }
        for at in (0..self.strips.len()).rev() {
            let (before, rest) = self.strips.split_at_mut(at);
            let strip = &mut rest[0];
            let (into, fed) = match before.get_mut(strip.bus.parent) {
                Some(parent) => (&mut parent.wave, Some(&mut parent.fed)),
                None => (&mut *out, None),
            };
            if strip.play(into, loudness)
                && let Some(fed) = fed
            {
                *fed = true;
            }
        }
        for Ducking { rule, amount, hold } in &mut self.ducks {
            // From nothing to all of it over 6 dB, so that a level right at
            // the edge does not flutter.
            let over = decibels(self.strips[rule.listens].state.level) - rule.above;
            let wanted = (over / 6.0 + 0.5).clamp(0.0, 1.0);
            if wanted >= *amount {
                *amount = approach(*amount, wanted, per_block(rule.attack));
                *hold = rule.hold;
            } else if *hold > 0.0 {
                *hold -= BLOCK as f32 / RATE as f32;
            } else {
                *amount = approach(*amount, wanted, per_block(rule.release));
            }
        }
    }
}

/// Blocks a bus goes on after its last sound: its filters ring for less.
const TAIL: u8 = 10;

/// A bus at work.
struct Strip {
    bus: Bus,
    wave: Wave,
    /// Something was added to `wave`.
    fed: bool,
    to_volume: f32,
    to_range: Range,
    to_open: f32,
    to_gain: f32,
    lowered: f32,
    heard_at: f32,
    /// What the next desk's strip goes on from.
    state: State,
}

#[derive(Clone)]
struct State {
    /// It was settled once: from then on it glides.
    begun: bool,
    /// 1 while the bus's own sounds go, 0 while they are held.
    open: f32,
    gain: f32,
    range: Range,
    filters: Box<Filters>,
    squeeze: Squeeze,
    /// Blocks left to play with nothing fed, and for each speaker around the
    /// head.
    tail: u8,
    around: [u8; AROUND],
    /// How loud the last block was, after the fader.
    level: f32,
    peak: [f32; 2],
}

impl Strip {
    fn new(bus: Bus) -> Self {
        Self {
            wave: Wave::new(),
            fed: false,
            to_volume: 0.0,
            to_range: Range::default(),
            to_open: 1.0,
            to_gain: 1.0,
            lowered: 0.0,
            heard_at: 1.0,
            state: State {
                begun: false,
                open: 1.0,
                gain: 1.0,
                range: bus.range,
                filters: Default::default(),
                squeeze: Squeeze::default(),
                tail: 0,
                around: [0; AROUND],
                level: 0.0,
                peak: [0.0; 2],
            },
            bus,
        }
    }

    /// Hold the bus's own sounds, or let them go on. Before other buses are
    /// added: those are held or not by themselves.
    fn open(&mut self) {
        let from = std::mem::replace(&mut self.state.open, self.to_open);
        if self.fed && (from < 1.0 || self.to_open < 1.0) {
            self.wave.ramp(from, self.to_open);
        }
    }

    /// Filter what the bus holds, add it to `into`, and empty the bus.
    /// Whether anything was added.
    fn play(&mut self, into: &mut Wave, loudness: Option<&[[f32; 2]; AROUND]>) -> bool {
        let state = &mut self.state;
        if std::mem::take(&mut self.fed) {
            state.tail = TAIL;
        } else if state.tail > 0 {
            state.tail -= 1;
        } else {
            state.gain = self.to_gain;
            state.range = self.to_range;
            state.level = 0.0;
            state.squeeze = Squeeze::default();
            self.meter([0.0; 2]);
            return false;
        }
        let rate = RATE as f32;
        let glide = |from: f32, to: f32| {
            // A quarter of an octave a block at most: a jump would click.
            const MOST: f32 = 1.19;
            to.clamp(from / MOST, from * MOST)
        };
        state.range = Range {
            high_pass: glide(state.range.high_pass, self.to_range.high_pass)
                .clamp(OPEN_HIGH_PASS, OPEN_LOW_PASS),
            low_pass: glide(state.range.low_pass, self.to_range.low_pass)
                .clamp(OPEN_HIGH_PASS, OPEN_LOW_PASS),
        };
        const Q: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let (range, tone) = (state.range, self.bus.tone);
        let wave = &mut self.wave;
        let mut around = 0;
        for (at, tail) in state.around.iter_mut().enumerate() {
            let is_fed = wave.around_fed() >> at & 1 == 1;
            *tail = if is_fed { TAIL } else { tail.saturating_sub(1) };
            around |= u64::from(*tail > 0) << at;
        }
        let filter = |on: bool, set: &dyn Fn(&mut BiquadFilter)| {
            on.then(|| {
                let mut filter = BiquadFilter::default();
                set(&mut filter);
                filter.coefficients()
            })
        };
        let how = [
            filter(range.high_pass > OPEN_HIGH_PASS * 1.01, &|f| {
                f.set_highpass_q(range.high_pass, Q, rate);
            }),
            filter(range.low_pass < OPEN_LOW_PASS * 0.99, &|f| {
                f.set_lowpass_q_f64(range.low_pass, Q, rate);
            }),
            filter(tone.low != 0.0, &|f| {
                f.set_low_shelf(120.0, tone.low, rate);
            }),
            filter(tone.middle != 0.0, &|f| {
                f.set_peaking(tone.middle_hz.clamp(20.0, 20_000.0), 1.0, tone.middle, rate);
            }),
            filter(tone.high != 0.0, &|f| {
                f.set_high_shelf(6_000.0, tone.high, rate);
            }),
        ];
        state.filters.play(wave, around, &how);
        // What is heard of it, near enough to say how loud that is: what the
        // speakers around the head play, by how loud each is.
        let mut heard = wave.ears;
        if let Some(loudness) = loudness {
            for at in bits(around) {
                for (heard, gain) in heard.iter_mut().zip(loudness[at]) {
                    if gain > 0.0 {
                        ramp_add(heard, wave.around(at), gain, gain);
                    }
                }
            }
        }
        let mut gains = [1.0; BLOCK];
        match &self.bus.compressor {
            Some(compressor) => state.squeeze.play(compressor, &heard, &mut gains),
            None => state.squeeze = Squeeze::default(),
        }
        let from = state.gain;
        // 12 ms from one volume to another, as a voice takes.
        let step = per_block(0.0) * from.max(self.to_gain).max(1.0);
        state.gain = approach(from, self.to_gain, step);
        let slope = (state.gain - from) / BLOCK as f32;
        for (i, gain) in gains.iter_mut().enumerate() {
            *gain *= from + slope * i as f32;
        }
        let (mut peak, mut power) = ([0.0f32; 2], 0.0f32);
        for (heard, peak) in heard.iter().zip(&mut peak) {
            for (sample, gain) in heard.iter().zip(&gains) {
                let out = sample * gain;
                *peak = peak.max(out.abs());
                power += out * out;
            }
        }
        for (wave, into) in wave.ears.iter().zip(&mut into.ears) {
            for ((sample, gain), into) in wave.iter().zip(&gains).zip(into) {
                *into += sample * gain;
            }
        }
        for at in bits(around) {
            into.add_through(at, wave.around(at), &gains);
        }
        wave.clear();
        if power.is_finite() {
            state.level = (power / (2 * BLOCK) as f32).sqrt();
        } else {
            // A sound that was no number would ring in the filters for ever.
            *state.filters = Filters::default();
            state.squeeze = Squeeze::default();
            state.level = 0.0;
        }
        self.meter(peak);
        true
    }

    fn meter(&mut self, peak: [f32; 2]) {
        // 20 dB in 1.5 s.
        const FALL: f32 = 0.9919;
        for ((now, held), shown) in peak
            .into_iter()
            .zip(&mut self.state.peak)
            .zip(&self.bus.control.peak)
        {
            *held = now.max(*held * FALL);
            store(shown, *held);
        }
        store(&self.bus.control.squeezed, self.state.squeeze.reduction);
    }
}

/// The filters of a bus, one after the other.
const CHAIN: usize = 5;
/// What each of them does: Quasar's numbers, or nothing while it is off.
type How = [Option<[f32; 5]>; CHAIN];

/// The filters at work on all of a [`Wave`].
#[derive(Clone, Default)]
struct Filters {
    ears: [Memory<2>; CHAIN],
    around: [[Memory<4>; CHAIN]; AROUND / 4],
}
const _: () = assert!(AROUND.is_multiple_of(4));

/// What a filter remembers of `N` signals: the last two samples that went in
/// and that came out.
#[derive(Clone, Copy)]
struct Memory<const N: usize> {
    ins: [[f32; N]; 2],
    outs: [[f32; N]; 2],
}

impl<const N: usize> Default for Memory<N> {
    fn default() -> Self {
        Self {
            ins: [[0.0; N]; 2],
            outs: [[0.0; N]; 2],
        }
    }
}

impl<const N: usize> Memory<N> {
    fn filter(&mut self, [b0, b1, b2, a1, a2]: [f32; 5], signals: &mut [[f32; N]; BLOCK]) {
        let ([mut x1, mut x2], [mut y1, mut y2]) = (self.ins, self.outs);
        for x in signals {
            let mut y = [0.0; N];
            for n in 0..N {
                // What the last sample made comes in last: the next one waits
                // for no more than that.
                let before = b0 * x[n] + b1 * x1[n] + b2 * x2[n] - a2 * y2[n];
                y[n] = before - a1 * y1[n];
            }
            (x2, x1, y2, y1) = (x1, *x, y1, y);
            *x = y;
        }
        (self.ins, self.outs) = ([x1, x2], [y1, y2]);
    }
}

impl Filters {
    /// Filter the ears of `wave`, and those of its speakers around the head
    /// that `around` has a bit for.
    fn play(&mut self, wave: &mut Wave, around: u64, how: &How) {
        chain(&mut self.ears, how, &mut wave.ears);
        for (group, memory) in self.around.iter_mut().enumerate() {
            if around >> (4 * group) & 0b1111 != 0 {
                chain(memory, how, wave.around_four(group));
            }
        }
    }
}

/// Bring `waves` through the filters that are on. One that is off still sees
/// the end of each block, so that it starts from what was heard and not from
/// silence.
///
/// All signals go side by side, which a processor does as quickly as one.
fn chain<const N: usize>(
    memory: &mut [Memory<N>; CHAIN],
    how: &How,
    waves: &mut [[f32; BLOCK]; N],
) {
    let mut count = 0;
    let mut on = [([0.0; 5], Memory::<N>::default()); CHAIN];
    for (how, memory) in how.iter().zip(&*memory) {
        if let Some(how) = how {
            on[count] = (*how, *memory);
            count += 1;
        }
    }
    let on = &mut on[..count];
    let last = |waves: &[[f32; BLOCK]; N]| [1, 2].map(|back| lanes(|n| waves[n][BLOCK - back]));
    let mut seen = last(waves);
    if !on.is_empty() {
        // Side by side in memory too.
        let mut signals = [[0.0; N]; BLOCK];
        for (n, wave) in waves.iter().enumerate() {
            for (signals, sample) in signals.iter_mut().zip(wave) {
                signals[n] = *sample;
            }
        }
        for (how, memory) in &mut *on {
            memory.filter(*how, &mut signals);
        }
        for (n, wave) in waves.iter_mut().enumerate() {
            for (signals, sample) in signals.iter().zip(wave) {
                *sample = signals[n];
            }
        }
    }
    let mut on = on.iter();
    for (how, memory) in how.iter().zip(memory) {
        *memory = match how.and_then(|_| on.next()) {
            Some((_, memory)) => *memory,
            None => Memory {
                ins: seen,
                outs: seen,
            },
        };
        seen = memory.outs;
    }
}

fn lanes<const N: usize>(of: impl Fn(usize) -> f32) -> [f32; N] {
    std::array::from_fn(of)
}

/// A compressor at work.
#[derive(Clone, Default)]
struct Squeeze {
    /// Decibels taken off now: 0 or less.
    reduction: f32,
}

impl Squeeze {
    /// Samples between two looks at the level: two thirds of a millisecond.
    const LOOK: usize = 32;
    /// Decibels around the threshold over which it takes hold.
    const KNEE: f32 = 6.0;

    /// What to play `heard` at, sample by sample, into `gains`.
    fn play(&mut self, how: &Compressor, heard: &[[f32; BLOCK]; 2], gains: &mut [f32; BLOCK]) {
        let share = |seconds: f32| {
            let looks = seconds.max(1.0e-4) * RATE as f32 / Self::LOOK as f32;
            1.0 - (-1.0 / looks).exp()
        };
        let (attack, release) = (share(how.attack), share(how.release));
        let kept = 1.0 - 1.0 / how.ratio.max(1.0);
        let makeup = amplitude(how.makeup);
        let [left, right] = heard;
        let (left, right) = (
            left.as_chunks::<{ Self::LOOK }>().0,
            right.as_chunks::<{ Self::LOOK }>().0,
        );
        let gains = gains.as_chunks_mut::<{ Self::LOOK }>().0;
        let looks = left.iter().zip(right).zip(gains);
        let mut from = amplitude(self.reduction) * makeup;
        for ((left, right), gains) in looks {
            // Both ears by the louder one, or the middle would wander.
            let loudest = left
                .iter()
                .chain(right)
                .fold(0.0f32, |most, sample| most.max(sample.abs()));
            let over = decibels(loudest) - how.above;
            let over = if over <= -Self::KNEE / 2.0 {
                0.0
            } else if over < Self::KNEE / 2.0 {
                (over + Self::KNEE / 2.0).powi(2) / (2.0 * Self::KNEE)
            } else {
                over
            };
            let wanted = -over * kept;
            let share = if wanted < self.reduction {
                attack
            } else {
                release
            };
            self.reduction += (wanted - self.reduction) * share;
            let to = amplitude(self.reduction) * makeup;
            let slope = (to - from) / Self::LOOK as f32;
            for (i, gain) in gains.iter_mut().enumerate() {
                *gain = from + slope * i as f32;
            }
            from = to;
        }
    }
}
const _: () = assert!(BLOCK.is_multiple_of(Squeeze::LOOK));
