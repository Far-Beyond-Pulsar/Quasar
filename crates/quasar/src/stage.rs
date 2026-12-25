//! Where a sound with a direction goes on its way to the listener, for each
//! way of listening: how loud it is on each speaker of the room, or which of
//! the speakers around the head get it, and when.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4, SQRT_2, TAU};
use std::fmt;

use quasar_dsp::AudioBuffer;
use quasar_dsp::ambisonics::{AmbisonicDecoder, MAX_CHANNELS, MAX_ORDER, channels};
use quasar_dsp::layout::{SpeakerLayout, layout_lfe, layout_panner, layout_positions};
use quasar_dsp::object::spread_gains;
use quasar_dsp::vbap::{VbapPanner, ramp_add};

use crate::field::Field;
use crate::head::{self, Head, SPEAKERS};
use crate::wave::{AROUND, Wave, bits};
use crate::{BLOCK, RATE};

/// What the game is listened to with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
// A layout holds its places: it is kept and copied as the other stages are.
#[allow(clippy::large_enum_variant)]
pub enum Stage {
    /// Two speakers: sounds are placed between them.
    #[default]
    Speakers,
    /// Speakers around the room: sounds come from the ones next to where they
    /// are.
    Surround(Surround),
    /// Sounds are placed around the head.
    Headphones,
    /// Speakers where the game says they are.
    Custom(CustomLayout),
}

/// Speakers around the room, in the order Windows knows them: the front left
/// and right, the centre and the bass (from six on), the back, the sides.
/// Then, for systems that are told where a sound is and not which speaker
/// plays it: above in front and in the back, the wides, which are between the
/// front and the sides, above at the sides, and below in front and in the
/// back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surround {
    Four,
    /// 5.1.
    Six,
    /// 7.1.
    Eight,
    /// 9.1.6: every speaker that home cinema systems commonly have.
    Sixteen,
    /// 9.1.6 and four below.
    Twenty,
}

impl Stage {
    /// What a device with so many channels has around it.
    pub fn of_channels(channels: usize) -> Self {
        match channels {
            4 => Self::Surround(Surround::Four),
            6 => Self::Surround(Surround::Six),
            8 => Self::Surround(Surround::Eight),
            _ => Self::Speakers,
        }
    }
}

impl Surround {
    fn layout(self) -> SpeakerLayout {
        match self {
            Self::Four => SpeakerLayout::Quad,
            Self::Six => SpeakerLayout::Surround51,
            Self::Eight => SpeakerLayout::Surround71,
            Self::Sixteen => SpeakerLayout::Surround916,
            Self::Twenty => SpeakerLayout::Surround9164,
        }
    }

    /// Where each of them is: one unit to the right, up and back of the
    /// listener. The bass speaker's place means nothing.
    pub fn places(self) -> Vec<[f32; 3]> {
        layout_positions(&self.layout())
    }

    /// Those the echo of a place comes from: from all around, and from above
    /// where there are any.
    fn echo(self) -> &'static [usize] {
        match self {
            Self::Four => &[0, 1, 2, 3],
            Self::Six => &[0, 1, 4, 5],
            Self::Eight => &[0, 1, 4, 5, 6, 7],
            Self::Sixteen | Self::Twenty => &[0, 1, 4, 5, 6, 7, 14, 15],
        }
    }
}

/// Speakers anywhere around the listener: up to [`MOST_SPEAKERS`], in the
/// order of the device's channels.
///
/// The first two are the front left and right: what has no place in the world
/// plays on them.
#[derive(Clone, Copy, PartialEq)]
pub struct CustomLayout {
    /// The direction of each, one long; straight ahead for those of the bass
    /// and past the last.
    places: [[f32; 3]; MOST_SPEAKERS],
    count: u8,
    /// A bit for each that plays the bass.
    bass: u64,
}

/// No place is anything but finite.
impl Eq for CustomLayout {}

impl fmt::Debug for CustomLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomLayout")
            .field("places", &self.places())
            .field("bass", &self.bass().collect::<Vec<_>>())
            .finish()
    }
}

/// Why speakers are no [`CustomLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// Fewer than two speakers, or more than [`MOST_SPEAKERS`].
    Count(usize),
    /// The bass was given to a speaker there is none of.
    NoSuchSpeaker(usize),
    /// One of the front two was given the bass.
    BassInFront(usize),
    /// This speaker's place says no direction: it is not finite, or where the
    /// listener is.
    NoDirection(usize),
    /// These two are in the same direction.
    SamePlace(usize, usize),
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Count(count) => {
                write!(f, "{count} speakers: from 2 to {MOST_SPEAKERS} can be had")
            }
            Self::NoSuchSpeaker(at) => write!(f, "the bass is on speaker {at}, which is not there"),
            Self::BassInFront(at) => {
                write!(f, "speaker {at} is one of the front two, not the bass")
            }
            Self::NoDirection(at) => write!(f, "speaker {at} is in no direction"),
            Self::SamePlace(a, b) => write!(f, "speakers {a} and {b} are in the same direction"),
        }
    }
}

impl std::error::Error for LayoutError {}

impl CustomLayout {
    /// Speakers at `places`, each to the right, up and back of the listener,
    /// of which those in `bass` play only the bass: nothing is panned to them,
    /// and their places mean nothing. Only the direction of a place counts:
    /// delays and levels for how far each is are the device's to set.
    pub fn new(places: &[[f32; 3]], bass: &[usize]) -> Result<Self, LayoutError> {
        let count = places.len();
        if !(2..=MOST_SPEAKERS).contains(&count) {
            return Err(LayoutError::Count(count));
        }
        let mut layout = Self {
            places: [[0.0, 0.0, -1.0]; MOST_SPEAKERS],
            count: count as u8,
            bass: 0,
        };
        for &at in bass {
            if at >= count {
                return Err(LayoutError::NoSuchSpeaker(at));
            }
            if at < 2 {
                return Err(LayoutError::BassInFront(at));
            }
            layout.bass |= 1 << at;
        }
        for (at, place) in places.iter().enumerate() {
            if layout.bass >> at & 1 == 1 {
                continue;
            }
            let far = place.iter().map(|side| side * side).sum::<f32>().sqrt();
            if !far.is_finite() || far < 1e-4 {
                return Err(LayoutError::NoDirection(at));
            }
            let to = place.map(|side| side / far);
            // Less than a degree apart.
            let same = |other: &usize| {
                let other_to = layout.places[*other];
                let near: f32 = to.iter().zip(other_to).map(|(a, b)| a * b).sum();
                layout.bass >> *other & 1 == 0 && near > 0.9999
            };
            if let Some(other) = (0..at).find(same) {
                return Err(LayoutError::SamePlace(other, at));
            }
            layout.places[at] = to;
        }
        Ok(layout)
    }

    /// The direction of each speaker, one long.
    pub fn places(&self) -> &[[f32; 3]] {
        &self.places[..usize::from(self.count)]
    }

    /// The speakers that play the bass.
    pub fn bass(&self) -> impl Iterator<Item = usize> {
        bits(self.bass)
    }

    /// Those the echo of a place comes from: as far from each other as there
    /// are any.
    fn echo(&self) -> Vec<usize> {
        let mut left: Vec<usize> = (0..self.places().len())
            .filter(|at| self.bass >> at & 1 == 0)
            .collect();
        let mut chosen = vec![left.remove(0)];
        while chosen.len() < ECHO.len() && !left.is_empty() {
            // How close the closest of those chosen is.
            let near = |at: usize| {
                let to = self.places[at];
                let dots = chosen.iter().map(|&other| {
                    let other = self.places[other];
                    to.iter().zip(other).map(|(a, b)| a * b).sum::<f32>()
                });
                dots.fold(-1.0f32, f32::max)
            };
            let all = left.iter().map(|&at| near(at)).enumerate();
            let next = all
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |next| next.0);
            chosen.push(left.remove(next));
        }
        chosen
    }
}

/// The most speakers a [`Stage`] has.
pub const MOST_SPEAKERS: usize = 64;
const _: () = assert!(SPEAKERS <= MOST_SPEAKERS);

/// How loud a sound is, and where it comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Placed {
    /// Linear amplitude.
    pub level: f32,
    /// The direction it comes from: to the right, up and back of the
    /// listener. The shorter it is, the more the sound is all around, down to
    /// nothing for one with no place in the world.
    pub to: [f32; 3],
}

impl Placed {
    /// A sound with no place in the world.
    pub fn centred(level: f32) -> Self {
        Self {
            level,
            to: [0.0; 3],
        }
    }
}

/// Fractions of a sample a delay is told apart by.
const FINE: usize = 32;
/// Samples each sample of a delayed sound is made of.
const NEAR: usize = 8;
/// Samples of what a sound was before a block that its delays reach back to.
pub(crate) const PAST: usize = 64;

// The head's filters are lined up in time: speakers that play the same add up
// to their average rather than to their power, and their delays, which differ,
// cancel high pitches out. What follows makes up for both.

/// Hertz above which a wide sound is turned up on headphones.
const WIDE_FROM: f32 = 1_500.0;
/// What a sound all around gains above that: its speakers' filters average out
/// to about 2.5 dB less than the sounds at each of them have.
const WIDE_LIFT: f32 = 0.33;
/// Hertz above which the speakers of a sound field all reach an ear at one
/// time; below, each at its own, which is what tells the ears apart there.
const TOGETHER_FROM: f32 = 700.0;
/// Hertz above which a sound field is turned up, the more the lower its order:
/// its speakers then say less of the same, and more of it cancels.
const FIELD_FROM: f32 = 3_000.0;
/// What it gains there, over its order plus one.
const FIELD_LIFT: f32 = 0.4;

/// The share of a new sample that a one-pole low-pass at `hertz` takes.
fn pole(hertz: f32) -> f32 {
    1.0 - (-TAU * hertz / RATE as f32).exp()
}

/// What a filter keeps: nothing, once a sample that was no number got into it.
fn finite(state: f32) -> f32 {
    if state.is_finite() { state } else { 0.0 }
}

/// The shares of a sound at one direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spot {
    /// How loud it is on the left and right as it is.
    pub ears: [f32; 2],
    /// How loud it is on each speaker around.
    around: [f32; MOST_SPEAKERS],
    /// A bit for each of them that gets it.
    fed: u64,
    /// When each ear gets it, in [`FINE`] parts of a sample.
    delays: [u16; 2],
    /// How much is added to what the speakers around the head get of it above
    /// [`WIDE_FROM`], as a share of it.
    lift: f32,
}

impl Default for Spot {
    fn default() -> Self {
        Self {
            ears: [0.0; 2],
            around: [0.0; MOST_SPEAKERS],
            fed: 0,
            delays: [0; 2],
            lift: 0.0,
        }
    }
}

/// A sound's shares and level at the edge of a block.
#[derive(Clone, Copy)]
pub(crate) struct Aim<'a> {
    pub spot: &'a Spot,
    pub level: f32,
}

impl Aim<'_> {
    /// How loud it is in an ear as it is.
    pub fn ear(&self, ear: usize) -> f32 {
        self.spot.ears[ear] * self.level
    }

    /// How loud it is on one of the speakers around.
    fn on(&self, speaker: usize) -> f32 {
        self.spot.around[speaker] * self.level
    }
}

/// The end of a sound's last block, for the ear that gets it later.
pub(crate) struct Trail {
    past: Box<[f32; PAST]>,
    /// The low-pass at [`WIDE_FROM`].
    low: f32,
}

impl Default for Trail {
    fn default() -> Self {
        Self {
            past: Box::new([0.0; PAST]),
            low: 0.0,
        }
    }
}

impl Trail {
    /// Go on from the end of `block`.
    pub fn follow(&mut self, block: &[f32; BLOCK]) {
        self.past.copy_from_slice(&block[BLOCK - PAST..]);
    }

    /// Add a block of a sound that comes from somewhere to `mix`, going from
    /// one aim to another.
    pub fn play(
        &mut self,
        mix: &mut Wave,
        stand: &Stand,
        block: &[f32; BLOCK],
        [from, to]: [Aim<'_>; 2],
        spare: &mut [[f32; BLOCK]; 2],
    ) {
        for ear in 0..2 {
            mix.add_ear(ear, block, [from.ear(ear), to.ear(ear)]);
        }
        if !stand.is_around() {
            return;
        }
        let mut samples = [0.0; PAST + BLOCK];
        samples[..PAST].copy_from_slice(&*self.past);
        samples[PAST..].copy_from_slice(block);
        if let Around::Head(_) = stand.around {
            // The low-pass runs for every sound, so that it has nothing to
            // catch up with when one gets wider.
            let share = pole(WIDE_FROM);
            let step = (to.spot.lift - from.spot.lift) / BLOCK as f32;
            for (i, sample) in samples[PAST..].iter_mut().enumerate() {
                self.low += share * (*sample - self.low);
                *sample += (from.spot.lift + step * (i + 1) as f32) * (*sample - self.low);
            }
            // A broken sample would stay in the filter for good.
            self.low = finite(self.low);
        }
        self.past.copy_from_slice(&samples[BLOCK..]);
        // The speakers it goes to, and those it comes from.
        let mut on = [(0, (0.0, 0.0)); MOST_SPEAKERS];
        let mut count = 0;
        for speaker in bits(from.spot.fed | to.spot.fed) {
            let gains = (from.on(speaker), to.on(speaker));
            if gains != (0.0, 0.0) {
                on[count] = (speaker, gains);
                count += 1;
            }
        }
        if count > 0 {
            stand.add(mix, &samples, (from.spot, to.spot), &on[..count], spare);
        }
    }
}

/// Turns directions into shares, and what the speakers get into what the
/// device plays.
pub(crate) struct Stand {
    around: Around,
    /// What decodes a sound field of each order to the speakers around, from
    /// the first order on, and what its shares are times. Empty without any.
    fields: Vec<(AmbisonicDecoder, f32)>,
    /// The last block, for each channel of the device.
    pub out: AudioBuffer,
}

/// What is around the listener.
enum Around {
    /// Only a left and a right.
    Nothing,
    Room(Box<Ring>),
    Head(Box<Listener>),
}

/// The speakers of a room.
struct Ring {
    panner: VbapPanner,
    echo: Vec<usize>,
    /// Where each of them is, and which play the bass.
    positions: Vec<[f32; 3]>,
    bass: Vec<usize>,
    /// How loud each of them is on the left and the right.
    loudness: [[f32; 2]; AROUND],
}

/// A head, and speakers around it that only it hears.
struct Listener {
    head: Head,
    panner: VbapPanner,
    /// For each fraction of a sample.
    between: Box<[[f32; NEAR]; FINE]>,
    /// When each ear gets what the speakers of [`ECHO`] play.
    echo: [[u16; 2]; ECHO.len()],
    /// When each ear gets what each of the speakers plays.
    speaker_delays: [[u16; 2]; SPEAKERS],
    /// The mean of those.
    middle: u16,
    loudness: [[f32; 2]; AROUND],
}

/// Speakers around the head the echo of a place comes from: around, and two
/// of them higher up.
const ECHO: [u8; 8] = [1, 3, 5, 7, 9, 11, 12, 15];

impl Ring {
    fn surround(surround: Surround) -> Self {
        let layout = surround.layout();
        Self::new(
            layout_panner(&layout),
            layout_positions(&layout),
            layout_lfe(&layout).to_vec(),
            surround.echo().to_vec(),
        )
    }

    fn custom(layout: &CustomLayout) -> Self {
        let positions = layout.places().to_vec();
        let bass: Vec<usize> = layout.bass().collect();
        let panner = VbapPanner::new(&positions, &bass);
        Self::new(panner, positions, bass, layout.echo())
    }

    fn new(
        panner: VbapPanner,
        positions: Vec<[f32; 3]>,
        bass: Vec<usize>,
        echo: Vec<usize>,
    ) -> Self {
        let mut loudness = [[0.0; 2]; AROUND];
        for (at, position) in positions.iter().enumerate() {
            loudness[at] = match position[0] {
                _ if bass.contains(&at) => [0.0; 2],
                side if side < -0.1 => [1.0, 0.0],
                side if side > 0.1 => [0.0, 1.0],
                _ => [FRAC_1_SQRT_2; 2],
            };
        }
        Self {
            panner,
            echo,
            positions,
            bass,
            loudness,
        }
    }
}

impl Listener {
    fn new() -> Self {
        let (head, speakers) = (Head::new(), head::speakers());
        let mut loudness = [[0.0; 2]; AROUND];
        for (at, loudness) in loudness.iter_mut().take(2 * SPEAKERS).enumerate() {
            loudness[at / SPEAKERS] = head.loudness(at);
        }
        let speaker_delays = speakers.map(|speaker| fine(head.delays(speaker)));
        let all = speaker_delays.as_flattened().iter();
        let middle = all.map(|&delay| u32::from(delay)).sum::<u32>() / (2 * SPEAKERS) as u32;
        Self {
            panner: VbapPanner::new(&speakers, &[]),
            between: Box::new(std::array::from_fn(between)),
            echo: ECHO.map(|speaker| fine(head.delays(speakers[usize::from(speaker)]))),
            speaker_delays,
            middle: middle as u16,
            loudness,
            head,
        }
    }
}

impl Stand {
    /// The most [`Self::echoes`] says.
    pub const MOST_ECHOES: usize = ECHO.len();

    pub fn new(stage: Stage) -> Self {
        let (around, channels) = match stage {
            Stage::Speakers => (Around::Nothing, 2),
            Stage::Surround(surround) => Self::room(Ring::surround(surround)),
            Stage::Custom(layout) => Self::room(Ring::custom(&layout)),
            Stage::Headphones => (Around::Head(Box::new(Listener::new())), 2),
        };
        Self {
            fields: field_decoders(&around),
            around,
            out: AudioBuffer::new(channels as u16, BLOCK as u16),
        }
    }

    fn room(ring: Ring) -> (Around, usize) {
        let channels = ring.panner.num_outputs();
        (Around::Room(Box::new(ring)), channels)
    }

    fn is_around(&self) -> bool {
        !matches!(self.around, Around::Nothing)
    }

    /// Where a sound that comes from `to` goes, widened by `spread`: 0 is a
    /// point, 1 all around.
    pub fn spot(&self, to: [f32; 3], spread: f32) -> Spot {
        let spread = if spread > 0.0 { spread.min(1.0) } else { 0.0 };
        let far = to.iter().map(|side| side * side).sum::<f32>().sqrt();
        if !far.is_finite() || far < 1e-4 {
            return Spot {
                ears: [1.0; 2],
                ..Spot::default()
            };
        }
        let panner = match &self.around {
            Around::Nothing => {
                let pan = to[0].clamp(-1.0, 1.0);
                let angle = (pan + 1.0) * FRAC_PI_4;
                // Scaled so that one in the middle is as loud as one with no
                // place.
                let mut ears = [angle.cos() * SQRT_2, angle.sin() * SQRT_2];
                if spread > 0.0 {
                    // Towards the same in both, at the same power.
                    ears = ears.map(|ear| ((1.0 - spread) * ear * ear + spread).sqrt());
                }
                return Spot {
                    ears,
                    ..Spot::default()
                };
            }
            Around::Room(ring) => &ring.panner,
            Around::Head(listener) => &listener.panner,
        };
        let to = to.map(|side| side / far);
        let there = far.min(1.0);
        let mut gains = [0.0; MOST_SPEAKERS];
        let gains = &mut gains[..panner.num_outputs()];
        spread_gains(panner, to, spread, gains);
        let mut spot = Spot {
            ears: [1.0 - there; 2],
            ..Spot::default()
        };
        let scale = match &self.around {
            Around::Head(listener) => {
                let delays = listener.head.delays(to);
                // All around there is no side that hears it first.
                let middle = 0.5 * (delays[0] + delays[1]);
                spot.delays = fine(delays.map(|delay| delay + (middle - delay) * spread));
                spot.lift = WIDE_LIFT * spread;
                // Its speakers say nearly the same, so they add up as
                // amplitudes do.
                there / gains.iter().sum::<f32>().max(1e-6)
            }
            // As loud as the two speakers that play one with no place.
            _ => there * SQRT_2,
        };
        for (speaker, gain) in gains.iter().enumerate() {
            if *gain > 0.0 {
                spot.around[speaker] = gain * scale;
                spot.fed |= 1 << speaker;
            }
        }
        spot
    }

    /// Add a block to the speakers `on`, each from one gain to another, as it
    /// goes from where `from` says to where `to` does. `samples` has the
    /// [`PAST`] ones before the block too.
    fn add(
        &self,
        wave: &mut Wave,
        samples: &[f32; PAST + BLOCK],
        (from, to): (&Spot, &Spot),
        on: &[(usize, (f32, f32))],
        [delayed, spare]: &mut [[f32; BLOCK]; 2],
    ) {
        match &self.around {
            Around::Nothing => {}
            Around::Room(_) => {
                for (speaker, gains) in on {
                    wave.add_around(*speaker, block_of(samples), *gains);
                }
            }
            Around::Head(listener) => {
                for ear in 0..2 {
                    listener.delayed(samples, (from, to), ear, delayed, spare);
                    for (speaker, gains) in on {
                        wave.add_around(ear * SPEAKERS + speaker, delayed, *gains);
                    }
                }
            }
        }
    }

    /// Add the block of an ambisonic sound `field` to `wave`, going from one
    /// level to another. `spare` is room to work in.
    pub(crate) fn play_field(
        &self,
        wave: &mut Wave,
        field: &mut Field,
        [from, to]: [f32; 2],
        spare: &mut [f32; BLOCK],
    ) {
        if let Around::Nothing = self.around {
            // Two subcardioids to the sides: ahead is as loud in both as a
            // sound with no place. The first channel is all around, the
            // second is to the left.
            let (all, left) = (&field.channels[0], &field.channels[1]);
            for (ear, side) in [SQRT_2 - 1.0, 1.0 - SQRT_2].into_iter().enumerate() {
                for ((out, all), left) in spare.iter_mut().zip(all).zip(left) {
                    *out = all + side * left;
                }
                wave.add_ear(ear, spare, [from, to]);
            }
            return;
        }
        let Some((decoder, scale)) = self.fields.get(field.order - 1) else {
            return;
        };
        let count = decoder.num_outputs();
        let mut signals = field.channels.iter();
        let input: [&[f32]; MAX_CHANNELS] =
            std::array::from_fn(|_| signals.next().map_or(&[][..], |signal| &signal[..]));
        let mut speakers = field.speakers.iter_mut();
        let mut out: [&mut [f32]; MOST_SPEAKERS] = std::array::from_fn(|_| {
            speakers
                .next()
                .map_or_else(Default::default, |speaker| &mut speaker[..])
        });
        decoder.decode(&input[..field.channels.len()], &mut out[..count]);
        let gains = (from * scale, to * scale);
        match &self.around {
            Around::Nothing => {}
            Around::Room(_) => {
                for (at, block) in field.speakers.iter().take(count).enumerate() {
                    wave.add_around(at, block, gains);
                }
            }
            Around::Head(listener) => {
                let (share, top_share) = (pole(TOGETHER_FROM), pole(FIELD_FROM));
                let lift = FIELD_LIFT / (field.order + 1) as f32;
                let speakers = field.speakers.iter().zip(field.ears.iter_mut());
                for (at, (block, kept)) in speakers.take(count).enumerate() {
                    // The block in two: below TOGETHER_FROM and the rest.
                    let mut low = [0.0; PAST + BLOCK];
                    let mut high = [0.0; PAST + BLOCK];
                    low[..PAST].copy_from_slice(&kept.low);
                    high[..PAST].copy_from_slice(&kept.high);
                    let [first, second] = &mut kept.poles;
                    let split = low[PAST..].iter_mut().zip(&mut high[PAST..]);
                    for ((low, high), sample) in split.zip(block) {
                        *first += share * (sample - *first);
                        *second += share * (*first - *second);
                        *low = *second;
                        let rest = sample - *second;
                        kept.top += top_share * (rest - kept.top);
                        *high = rest + lift * (rest - kept.top);
                    }
                    kept.poles = kept.poles.map(finite);
                    kept.top = finite(kept.top);
                    kept.low.copy_from_slice(&low[BLOCK..]);
                    kept.high.copy_from_slice(&high[BLOCK..]);
                    listener.delay(&high, listener.middle, spare);
                    for ear in 0..2 {
                        wave.add_around(ear * SPEAKERS + at, spare, gains);
                    }
                    for (ear, delay) in listener.speaker_delays[at].into_iter().enumerate() {
                        listener.delay(&low, delay, spare);
                        wave.add_around(ear * SPEAKERS + at, spare, gains);
                    }
                }
            }
        }
    }

    /// How many signals that have nothing to do with each other the echo of a
    /// place is heard as.
    pub fn echoes(&self) -> usize {
        match &self.around {
            Around::Nothing => 2,
            Around::Room(ring) => ring.echo.len(),
            Around::Head(_) => ECHO.len(),
        }
    }

    /// Add the echo's `at`th signal to `wave`. `samples` has the [`PAST`]
    /// ones before the block too.
    pub fn add_echo(&self, at: usize, samples: &[f32; PAST + BLOCK], wave: &mut Wave) {
        match &self.around {
            Around::Nothing => ramp_add(&mut wave.ears[at], block_of(samples), 1.0, 1.0),
            Around::Room(ring) => {
                // All of them together as loud as the two.
                let gain = (2.0 / ring.echo.len() as f32).sqrt();
                wave.add_around(ring.echo[at], block_of(samples), (gain, gain));
            }
            Around::Head(listener) => {
                let gain = (ECHO.len() as f32).sqrt().recip();
                let mut out = [0.0; BLOCK];
                for (ear, delay) in listener.echo[at].into_iter().enumerate() {
                    listener.delay(samples, delay, &mut out);
                    let speaker = usize::from(ECHO[at]);
                    wave.add_around(ear * SPEAKERS + speaker, &out, (gain, gain));
                }
            }
        }
    }

    /// How loud what each speaker around plays is on the left and the right.
    pub fn loudness(&self) -> Option<&[[f32; 2]; AROUND]> {
        match &self.around {
            Around::Nothing => None,
            Around::Room(ring) => Some(&ring.loudness),
            Around::Head(listener) => Some(&listener.loudness),
        }
    }

    /// What the device plays of `wave`, into `out`.
    pub fn play(&mut self, wave: &mut Wave) {
        match &mut self.around {
            Around::Nothing => {}
            Around::Room(_) => {
                for channel in 0..self.out.channels() {
                    let samples = wave.around(usize::from(channel));
                    self.out.channel_mut(channel).copy_from_slice(samples);
                }
                for (channel, samples) in wave.ears.iter().enumerate() {
                    let out = self.out.channel_mut(channel as u16);
                    ramp_add(out, samples, 1.0, 1.0);
                }
                return;
            }
            Around::Head(listener) => listener.head.play(wave),
        }
        for (channel, samples) in wave.ears.iter().enumerate() {
            let out = self.out.channel_mut(channel as u16);
            out.copy_from_slice(samples);
        }
    }

    /// `out` as two speakers would play it.
    pub fn folded(&self) -> [[f32; BLOCK]; 2] {
        let mut folded = [[0.0; BLOCK]; 2];
        for (side, folded) in folded.iter_mut().enumerate() {
            for channel in 0..self.out.channels() {
                let gain = match &self.around {
                    Around::Room(ring) => ring.loudness[usize::from(channel)][side],
                    _ => f32::from(u8::from(side == usize::from(channel))),
                };
                ramp_add(folded, self.out.channel(channel), gain, gain);
            }
        }
        folded
    }
}

/// A decoder of each order for the speakers `around`, and what brings what it
/// gives to the loudness of a sound at one place ([`Stand::spot`]). Allocates.
fn field_decoders(around: &Around) -> Vec<(AmbisonicDecoder, f32)> {
    let (positions, bass) = match around {
        Around::Nothing => return Vec::new(),
        Around::Room(ring) => (ring.positions.clone(), ring.bass.clone()),
        Around::Head(_) => (head::speakers().to_vec(), Vec::new()),
    };
    (1..=MAX_ORDER)
        .map(|order| {
            let decoder = AmbisonicDecoder::new(order, &positions, &bass);
            let scale = match around {
                Around::Head(_) => {
                    // Its speakers add up as amplitudes do, those of a sound
                    // at one place as well as the channel that is all around,
                    // of which they get 1 in all. That holds at every pitch
                    // because high ones reach an ear from all of them at once
                    // (TOGETHER_FROM).
                    let mut all = vec![0.0; channels(order)];
                    all[0] = 1.0;
                    let mut gains = vec![0.0; positions.len()];
                    decoder.gains(&all, &mut gains);
                    gains.iter().sum::<f32>().abs().max(1e-6).recip()
                }
                _ => SQRT_2,
            };
            (decoder, scale)
        })
        .collect()
}

/// The block at the end of `samples`.
fn block_of(samples: &[f32; PAST + BLOCK]) -> &[f32; BLOCK] {
    samples.last_chunk().expect("it is shorter")
}

impl Listener {
    /// `samples` (after the [`PAST`] ones before them) as they reach `ear`,
    /// going from where `from` says to where `to` does.
    fn delayed(
        &self,
        samples: &[f32; PAST + BLOCK],
        (from, to): (&Spot, &Spot),
        ear: usize,
        out: &mut [f32; BLOCK],
        spare: &mut [f32; BLOCK],
    ) {
        self.delay(samples, to.delays[ear], out);
        if from.delays[ear] != to.delays[ear] {
            // From the one to the other, and not through all in between: a
            // sound that jumps does not whistle.
            self.delay(samples, from.delays[ear], spare);
            for (i, (out, before)) in out.iter_mut().zip(spare).enumerate() {
                let share = (i + 1) as f32 / BLOCK as f32;
                *out = *before + (*out - *before) * share;
            }
        }
    }

    fn delay(&self, samples: &[f32; PAST + BLOCK], delay: u16, out: &mut [f32; BLOCK]) {
        let delay = usize::from(delay).min((PAST - NEAR) * FINE);
        let shares = &self.between[delay % FINE];
        // The newest sample that has a share, for the block's first one.
        let from = PAST - delay / FINE - (NEAR - 1);
        let near: [&[f32]; NEAR] = std::array::from_fn(|i| &samples[from + i..][..BLOCK]);
        for (i, out) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (near, share) in near.iter().zip(shares) {
                sum += near[i] * share;
            }
            *out = sum;
        }
    }
}

/// Delays in samples as they are kept.
fn fine(delays: [f32; 2]) -> [u16; 2] {
    delays.map(|delay| (delay * FINE as f32).round() as u16)
}

/// The shares of [`NEAR`] samples in one that lies between two of them:
/// `fraction` parts of [`FINE`] before the fifth. That makes every delay three
/// samples longer than asked, which nobody can tell.
fn between(fraction: usize) -> [f32; NEAR] {
    let fraction = fraction as f32 / FINE as f32;
    let middle = (NEAR / 2) as f32 - fraction;
    let shares: [f32; NEAR] = std::array::from_fn(|i| {
        let away = i as f32 - middle;
        let wave = if away == 0.0 {
            1.0
        } else {
            (away * std::f32::consts::PI).sin() / (away * std::f32::consts::PI)
        };
        let half = NEAR as f32 / 2.0;
        let window = if away.abs() < half {
            // Blackman's, a little wider than it reaches.
            let x = away / (half + 0.5) * 0.5 + 0.5;
            0.42 - 0.5 * (TAU * x).cos() + 0.08 * (2.0 * TAU * x).cos()
        } else {
            0.0
        };
        wave * window
    });
    let all: f32 = shares.iter().sum();
    shares.map(|share| share / all)
}
