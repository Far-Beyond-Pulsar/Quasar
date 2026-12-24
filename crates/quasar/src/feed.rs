//! One reading of a sound, heard by several voices.
//!
//! The voices of a [`Feed`] start together, and each plays one channel of the
//! sound or all of it, at its own place in the world, into its own bus. The
//! sound is gone through once, whatever hears it, so they stay in time to the
//! sample. Quasar's patch bay takes each voice's share: it adds up channels at
//! their gains, and fades from one choice to another.

use std::sync::Arc;

use quasar_dsp::AudioBuffer;
use quasar_dsp::audio_buffer::MAX_AUDIO_CHANNELS;
use quasar_dsp::patch_bay::{PatchBayNode, PatchEntry};

use crate::decode::mixdown;
use crate::reel::{READ, Reel, Sound};
use crate::voice::{Start, Voice, VoiceControl};
use crate::{BLOCK, RATE};

/// See the module.
pub struct Feed {
    reel: Reel,
    /// How loud each channel is in the left and the right ear when all of the
    /// sound is heard.
    whole: Vec<[f32; 2]>,
    /// The block it is at: only the channels somebody hears.
    block: Box<AudioBuffer>,
    /// The voices that hear it, until the mixer takes them.
    pub(crate) voices: Vec<Voice>,
    /// How many of them have yet to end.
    pub(crate) left: usize,
    /// What the voices want of the next block.
    pub(crate) wanted: Wanted,
    /// The pitch it goes on at.
    pitch: f32,
    /// Where the last block began.
    began: f64,
    /// It has yet to begin, and not in the next block.
    pub(crate) waits: bool,
    played: bool,
    over: bool,
}

/// What a feed's voices want of a block.
#[derive(Clone, Copy, Default)]
pub(crate) struct Wanted {
    /// One of them goes on: its bus is not paused.
    pub goes: bool,
    /// The channels that are heard, a bit each.
    pub channels: u32,
    /// One of them was heard in the last block.
    pub was_heard: bool,
    pub pitch: f32,
}

impl Feed {
    /// Play `sound`, which has `channels` of them, as `start` says for each of
    /// `voices`. They loop and begin where the first does, and go on at one
    /// pitch: give them the same.
    pub fn new(sound: Sound, channels: usize, voices: Vec<(Arc<VoiceControl>, Start)>) -> Self {
        let channels = channels.clamp(1, MAX_AUDIO_CHANNELS);
        let first = voices.first().map_or(Start::default(), |(_, start)| *start);
        let voices: Vec<Voice> = voices
            .into_iter()
            .map(|(control, start)| {
                Voice::tapping(control, Tap::new(start.mono || channels == 1), start)
            })
            .collect();
        let pitch = voices.first().map_or(1.0, |voice| voice.control.pitch());
        for voice in &voices {
            voice.control.set_company(voices.len());
        }
        Self {
            reel: Reel::new(sound, first.looping, first.from),
            whole: mixdown(channels),
            block: Box::new(AudioBuffer::new(channels as u16, BLOCK as u16)),
            left: voices.len(),
            voices,
            wanted: Wanted::default(),
            pitch,
            began: 0.0,
            waits: false,
            played: false,
            over: false,
        }
    }

    /// Start when `leader` is `at` seconds into its own sound, all voices
    /// together ([`Voice::after`]).
    pub fn after(mut self, leader: Arc<VoiceControl>, at: f64) -> Self {
        self.reel.follow(leader, at, false);
        self
    }

    /// Start when `leader` is `at` seconds into its own sound and stay in time
    /// with it, all voices together ([`Voice::along`]).
    pub fn along(mut self, leader: Arc<VoiceControl>, at: f64) -> Self {
        self.reel.follow(leader, at, true);
        self
    }

    /// Look whether it begins, or goes on, in the next block.
    pub(crate) fn look_ahead(&mut self) {
        self.waits = !self.reel.is_due(self.pitch);
    }

    pub(crate) fn position(&self) -> f64 {
        self.reel.position()
    }

    /// [`Reel::place`].
    pub(crate) fn place(&self) -> f64 {
        self.reel.place()
    }

    /// [`Reel::first`].
    pub(crate) fn first(&self) -> f64 {
        self.reel.first()
    }

    /// Where the last block began.
    pub(crate) fn began(&self) -> f64 {
        self.began
    }

    pub(crate) fn pace(&self) -> f32 {
        self.reel.pace()
    }

    /// Whether the last block was one of the sound's.
    pub(crate) fn has_played(&self) -> bool {
        self.played
    }

    /// Whether the sound ended before the last block.
    pub(crate) fn is_over(&self) -> bool {
        self.over && !self.played
    }

    /// Whether the sound ends with the last block.
    pub(crate) fn ends(&self) -> bool {
        self.over
    }

    /// Whether the last block is the last there is for now
    /// ([`Reel::runs_dry`]).
    pub(crate) fn runs_dry(&self) -> bool {
        self.reel.runs_dry()
    }

    /// Go on for a block, as far as it is wanted.
    pub(crate) fn play(&mut self, scratch: &mut [f32; READ]) {
        let wanted = std::mem::take(&mut self.wanted);
        self.played = false;
        if !wanted.goes || self.over {
            return;
        }
        self.pitch = wanted.pitch;
        self.began = self.reel.position();
        if self.waits {
            self.reel.wait();
            return;
        }
        if wanted.channels == 0 {
            self.reel.pass();
        } else if let Some(turn) = self.reel.play(wanted.was_heard) {
            for channel in 0..self.whole.len() {
                if wanted.channels & (1 << channel) != 0
                    && let Some(out) = self.block.channel_mut(channel as u16).first_chunk_mut()
                {
                    self.reel.copy(&turn, channel, out, scratch);
                }
            }
            self.played = true;
        }
        self.over = self.reel.at_end();
    }
}

/// Room for what a tap takes, for the left and the right ear.
pub(crate) struct Tapped([AudioBuffer; 2]);

impl Default for Tapped {
    fn default() -> Self {
        Self([0, 1].map(|_| AudioBuffer::new(1, BLOCK as u16)))
    }
}

/// A voice's share of a feed.
pub(crate) struct Tap {
    /// The feed's place in the mixer.
    pub feed: usize,
    /// An output for the voice, or one for each ear.
    bay: PatchBayNode,
    ears: usize,
    /// The channel that is asked for ([`VoiceControl::channel`]).
    channel: Option<u32>,
    /// What it takes of the feed's channels, a bit each, and what it still
    /// did when it chose others.
    takes: u32,
    took: u32,
}

impl Tap {
    fn new(is_mono: bool) -> Self {
        let ears = if is_mono { 1 } else { 2 };
        let mut bay = PatchBayNode::new(ears);
        bay.set_ramp_ms(quasar_dsp::patch_bay::DEFAULT_PULL_RAMP_MS, RATE as f32);
        Self {
            feed: 0,
            bay,
            ears,
            channel: None,
            takes: 0,
            took: 0,
        }
    }

    pub(crate) fn is_mono(&self) -> bool {
        self.ears == 1
    }

    /// Take `channel` of `feed` (all of it at 0) from now on. The channels it
    /// then needs, a bit each: those it fades out too.
    pub(crate) fn choose(&mut self, feed: &Feed, channel: u32) -> u32 {
        if self.channel != Some(channel) {
            self.channel = Some(channel);
            self.takes = 0;
            for (at, whole) in feed.whole.iter().enumerate() {
                let gains = match (channel, self.is_mono()) {
                    (0, true) => [0.5 * (whole[0] + whole[1]); 2],
                    (0, false) => *whole,
                    _ if at + 1 == channel as usize => [1.0; 2],
                    _ => [0.0; 2],
                };
                for (ear, gain) in gains.into_iter().enumerate().take(self.ears) {
                    if gain == 0.0 {
                        self.bay.remove_pull(ear, 0, at);
                        continue;
                    }
                    self.takes |= 1 << at;
                    let entry = PatchEntry {
                        source_idx: 0,
                        channel: at,
                        gain_linear: gain,
                    };
                    // There is room for every channel, those that fade
                    // included.
                    self.bay.set_pull(ear, entry);
                }
            }
            self.took |= self.takes;
        }
        if (0..self.ears).all(|ear| self.bay.fading_pulls(ear) == 0) {
            self.took = self.takes;
        }
        self.took
    }

    /// The voice's share of the block `feed` has played.
    pub(crate) fn hear(
        &mut self,
        feed: &Feed,
        out: [&mut [f32; BLOCK]; 2],
        Tapped(tapped): &mut Tapped,
    ) {
        self.bay
            .process_into(&[&*feed.block], tapped.iter_mut().take(self.ears));
        for (out, tapped) in out.into_iter().zip(tapped).take(self.ears) {
            out.copy_from_slice(tapped.channel(0));
        }
    }
}

const _: () = assert!(BLOCK == quasar_dsp::audio_buffer::DEFAULT_BLOCK_SIZE);
const _: () = assert!(MAX_AUDIO_CHANNELS <= quasar_dsp::patch_bay::MAX_PULLS_PER_OUTPUT);
const _: () = assert!(MAX_AUDIO_CHANNELS <= u32::BITS as usize);
