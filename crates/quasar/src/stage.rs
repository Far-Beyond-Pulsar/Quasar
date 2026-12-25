//! Where a sound with a direction goes on its way to the listener, for each
//! way of listening: how loud it is on each speaker of the room, or which of
//! the speakers around the head get it, and when.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4, SQRT_2, TAU};

use quasar_dsp::AudioBuffer;
use quasar_dsp::ambisonics::{AmbisonicDecoder, MAX_CHANNELS, MAX_ORDER, channels};
use quasar_dsp::layout::{SpeakerLayout, layout_lfe, layout_panner, layout_positions};
use quasar_dsp::object::spread_gains;
use quasar_dsp::vbap::{VbapPanner, ramp_add};

use crate::BLOCK;
use crate::field::Field;
use crate::head::{self, Head, SPEAKERS};
use crate::wave::{AROUND, Wave};

/// What the game is listened to with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    /// Two speakers: sounds are placed between them.
    #[default]
    Speakers,
    /// Speakers around the room: sounds come from the ones next to where they
    /// are.
    Surround(Surround),
    /// Sounds are placed around the head.
    Headphones,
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

/// The most speakers a [`Stage`] has.
pub const MOST_SPEAKERS: usize = 20;
/// The most of them that share a sound: a spread one is on all of them.
const SHARES: usize = SPEAKERS;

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

/// The shares of a sound at one direction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Spot {
    /// How loud it is on the left and right as it is.
    pub ears: [f32; 2],
    /// The speakers around that get it, and how loud.
    pub around: [(u8, f32); SHARES],
    /// When each ear gets it, in [`FINE`] parts of a sample.
    delays: [u16; 2],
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
    fn on(&self, speaker: u8) -> f32 {
        let shares = self.spot.around.iter();
        let share: f32 = shares.filter(|on| on.0 == speaker).map(|on| on.1).sum();
        share * self.level
    }
}

/// The end of a sound's last block, for the ear that gets it later.
pub(crate) struct Trail(Box<[f32; PAST]>);

impl Default for Trail {
    fn default() -> Self {
        Self(Box::new([0.0; PAST]))
    }
}

impl Trail {
    /// Go on from the end of `block`.
    pub fn follow(&mut self, block: &[f32; BLOCK]) {
        self.0.copy_from_slice(&block[BLOCK - PAST..]);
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
        samples[..PAST].copy_from_slice(&*self.0);
        samples[PAST..].copy_from_slice(block);
        self.follow(block);
        // The speakers it goes to, and those it comes from that are not among
        // them.
        let shares = |aim: &Aim<'_>| aim.spot.around.map(|(speaker, gain)| (gain > 0.0, speaker));
        let (before, after) = (shares(&from), shares(&to));
        let left = before.into_iter().filter(|on| !after.contains(on));
        let speakers = after.into_iter().chain(left);
        let mut on = [(0, (0.0, 0.0)); 2 * SHARES];
        let mut count = 0;
        for (_, speaker) in speakers.filter(|on| on.0) {
            let gains = (from.on(speaker), to.on(speaker));
            if gains != (0.0, 0.0) {
                on[count] = (usize::from(speaker), gains);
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
    echo: &'static [usize],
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
    loudness: [[f32; 2]; AROUND],
}

/// Speakers around the head the echo of a place comes from: around, and two
/// of them higher up.
const ECHO: [u8; 8] = [1, 3, 5, 7, 9, 11, 12, 15];

impl Ring {
    fn new(surround: Surround) -> Self {
        let layout = surround.layout();
        let (positions, bass) = (layout_positions(&layout), layout_lfe(&layout));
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
            panner: layout_panner(&layout),
            echo: surround.echo(),
            positions,
            bass: bass.to_vec(),
            loudness,
        }
    }
}

impl Listener {
    fn new() -> Self {
        let (head, speakers) = (Head::new(), head::speakers());
        let mut loudness = [[0.0; 2]; AROUND];
        for (at, loudness) in loudness.iter_mut().enumerate() {
            loudness[at / SPEAKERS] = head.loudness(at);
        }
        Self {
            panner: VbapPanner::new(&speakers, &[]),
            between: Box::new(std::array::from_fn(between)),
            echo: ECHO.map(|speaker| fine(head.delays(speakers[usize::from(speaker)]))),
            speaker_delays: speakers.map(|speaker| fine(head.delays(speaker))),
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
            Stage::Surround(surround) => {
                let ring = Ring::new(surround);
                let channels = ring.panner.num_outputs();
                (Around::Room(Box::new(ring)), channels)
            }
            Stage::Headphones => (Around::Head(Box::new(Listener::new())), 2),
        };
        Self {
            fields: field_decoders(&around),
            around,
            out: AudioBuffer::new(channels as u16, BLOCK as u16),
        }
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
        let mut gains = [0.0; SPEAKERS];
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
                // Its speakers say nearly the same, so they add up as
                // amplitudes do.
                there / gains.iter().sum::<f32>().max(1e-6)
            }
            // As loud as the two speakers that play one with no place.
            _ => there * SQRT_2,
        };
        let used = gains.iter().enumerate().filter(|(_, gain)| **gain > 0.0);
        for (share, (speaker, gain)) in spot.around.iter_mut().zip(used) {
            *share = (speaker as u8, gain * scale);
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
        let mut out: [&mut [f32]; SPEAKERS] = std::array::from_fn(|_| {
            speakers
                .next()
                .map_or_else(Default::default, |speaker| &mut speaker[..])
        });
        decoder.decode(&input[..field.channels.len()], &mut out[..count]);
        let gains = (from * scale, to * scale);
        for (at, (block, past)) in field.speakers.iter().zip(field.past.iter_mut()).enumerate() {
            if at >= count {
                break;
            }
            match &self.around {
                Around::Nothing => {}
                Around::Room(_) => wave.add_around(at, block, gains),
                Around::Head(listener) => {
                    let mut samples = [0.0; PAST + BLOCK];
                    samples[..PAST].copy_from_slice(past);
                    samples[PAST..].copy_from_slice(block);
                    past.copy_from_slice(&block[BLOCK - PAST..]);
                    for (ear, delay) in listener.speaker_delays[at].into_iter().enumerate() {
                        listener.delay(&samples, delay, spare);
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
                    // Its speakers add up as amplitudes do: what they get of
                    // the channel that is all around is 1 in all.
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
