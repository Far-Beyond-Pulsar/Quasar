//! The mix as a device takes it: at its rate, for its channels, in pieces of
//! any size.

use std::time::Duration;

use crate::resampler::PolyphaseResampler;
use quasar_dsp::{ChannelRemap, set_flush_to_zero};

use crate::stage::MOST_SPEAKERS;
use crate::{BLOCK, Mixer, RATE};

/// A block for each channel that can be played on.
type Frames = [[f32; BLOCK]; MOST_SPEAKERS];

/// One opened device's end of the mixer. It is made anew for each device;
/// the mixer, with every playing sound, stays.
pub struct Output {
    channels: usize,
    /// Channels that are taken from the mixer: two for a device with one.
    played: usize,
    resampler: Option<PolyphaseResampler>,
    /// Mixed frames not yet given out, from `used` on.
    block: Box<Frames>,
    /// Those on their way to the device, one for each channel `played`: too
    /// many for the stack of a device's thread.
    given: Vec<[f32; BLOCK]>,
    used: usize,
    begun: bool,
    /// Which speaker each of the device's channels is, where that is not the
    /// mixer's own order.
    order: Option<ChannelRemap>,
}

impl Output {
    pub fn new(rate: u32, channels: usize) -> Self {
        let played = channels.clamp(2, MOST_SPEAKERS);
        Self {
            channels: channels.max(1),
            played,
            resampler: (rate != RATE)
                .then(|| PolyphaseResampler::new(played, f64::from(RATE), f64::from(rate))),
            block: Box::new([[0.0; BLOCK]; MOST_SPEAKERS]),
            given: vec![[0.0; BLOCK]; played],
            used: BLOCK,
            begun: false,
            order: None,
        }
    }

    /// Give the device's channels the speakers `order` says. `false`, and
    /// nothing changes, when it is for another number of channels.
    pub fn set_order(&mut self, order: ChannelRemap) -> bool {
        let fits = order.channels() == self.channels;
        if fits {
            self.order = (!order.is_identity()).then_some(order);
        }
        fits
    }

    /// How long after the first frame the next [`fill`](Self::fill) writes a
    /// sound that is started now begins: what is mixed and not yet given out,
    /// and what the mixer's limiter holds back. The device's own buffer comes
    /// on top; its owner knows that (the stream's timestamps say it).
    pub fn latency(&self, mixer: &Mixer) -> Duration {
        let resampling = self
            .resampler
            .as_ref()
            .map_or(0.0, PolyphaseResampler::buffered_frames);
        let frames = (BLOCK - self.used) as f64 + resampling + mixer.latency_frames() as f64;
        Duration::from_secs_f64(frames / f64::from(RATE))
    }

    /// Fill `out` (the device's interleaved channels) with the next frames.
    /// Each channel gets its speaker's, a single one the left and the right;
    /// those the mixer's stage has no speaker for are silent.
    pub fn fill(&mut self, mixer: &mut Mixer, out: &mut [f32]) {
        if !self.begun {
            // This is the device's thread: numbers too small to hear are
            // zero, or a fading sound would cost many times as much.
            set_flush_to_zero();
            self.begun = true;
        }
        let channels = self.channels;
        for piece in out.chunks_mut(BLOCK * channels) {
            let count = piece.len() / channels;
            // Taken and put back, which allocates nothing.
            let mut frames = std::mem::take(&mut self.given);
            self.next(mixer, &mut frames, count);
            if let (1, [left, right, ..]) = (channels, frames.as_slice()) {
                for (out, (l, r)) in piece.iter_mut().zip(left.iter().zip(right)) {
                    *out = 0.5 * (l + r);
                }
                self.given = frames;
                continue;
            }
            for (i, frame) in piece.chunks_mut(channels).enumerate() {
                frame.fill(0.0);
                for (at, out) in frame.iter_mut().enumerate() {
                    let speaker = self
                        .order
                        .as_ref()
                        .map_or(at, |order| order.engine_channel(at));
                    let samples = frames.get(speaker);
                    *out = samples.and_then(|s| s.get(i)).copied().unwrap_or(0.0);
                }
            }
            self.given = frames;
        }
    }

    /// The next `count` frames into `out`.
    fn next(&mut self, mixer: &mut Mixer, out: &mut [[f32; BLOCK]], count: usize) {
        let mut done = 0;
        while done < count {
            if self.used == BLOCK {
                mixer.block();
                for (at, block) in self.block.iter_mut().enumerate().take(self.played) {
                    match mixer.speaker(at) {
                        Some(samples) => block.copy_from_slice(samples),
                        None => block.fill(0.0),
                    }
                }
                self.used = 0;
            }
            let from = self.block.each_ref().map(|block| &block[self.used..]);
            match &mut self.resampler {
                Some(resampler) => {
                    let mut channels = out.iter_mut();
                    let mut out: [&mut [f32]; MOST_SPEAKERS] = std::array::from_fn(|_| {
                        channels
                            .next()
                            .map_or_else(Default::default, |out| &mut out[done..count])
                    });
                    let step = resampler.process(&from[..self.played], &mut out[..self.played]);
                    self.used += step.consumed;
                    done += step.produced;
                }
                None => {
                    let run = from[0].len().min(count - done);
                    for (out, from) in out.iter_mut().zip(from).take(self.played) {
                        out[done..done + run].copy_from_slice(&from[..run]);
                    }
                    self.used += run;
                    done += run;
                }
            }
        }
    }
}
