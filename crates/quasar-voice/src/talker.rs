//! The microphone's end: what a player says, cleaned and packed.

use std::num::NonZeroU32;

use opus1::{Application, Bitrate, Channels, InbandFec, OpusEncoder, SampleRate};
use quasar_audio::RATE;
use quasar_audio::resampler::PolyphaseResampler;
use sonora::config::{
    AdaptiveDigital, EchoCanceller, GainController2, HighPassFilter, NoiseSuppression,
    NoiseSuppressionLevel,
};
use sonora::{AudioProcessing, Config, StreamConfig};
use sonora_agc2::vad_wrapper::VoiceActivityDetectorWrapper;

use crate::FRAME;
use crate::packet::{HELD, LAST, MOST_BYTES, size, write};

/// What is cleaned at a time: 10 ms.
const HALF: usize = FRAME / 2;

/// Bits a second. Opus carries all of a voice's range with this many, and the
/// copies of the packets before.
const BITS: u32 = 24_000;
/// Opus's own measure of how much work to do, 0 to 10.
const EFFORT: u8 = 9;
/// The loss that Opus makes its copies for, in percent.
const LOSS: u8 = 10;

/// How sure it has to be that somebody speaks to begin and to go on sending.
const SPEECH: f32 = 0.6;
const STILL_SPEECH: f32 = 0.3;
/// Below this loudness (-48 dB) nobody speaks into this microphone. What is
/// left of a noise is made no louder than -50 dB.
const FAINT: f32 = 4.0e-3;
/// 10 ms pieces of speech in a row that open the way, and how many without
/// any shut it: a click is not speech, and a pause between two words does not
/// end it.
const ONSET: u32 = 2;
const PAUSE: u32 = 40;
/// Packets from before speech was noticed that are sent with it: 60 ms. A
/// word's first consonant is not noticed by itself.
const BEFORE: usize = 3;

/// When what the microphone hears is sent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Opens {
    /// While somebody speaks.
    #[default]
    WithSpeech,
    /// As long as this is set: a key held down.
    Always,
    Never,
}

/// What is done to the microphone's sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clean {
    /// Take out what the game itself plays ([`Talker::hear`]). Headphones
    /// need none of it.
    pub echo: bool,
    /// Take out the noise of fans, streets and keys.
    pub noise: bool,
    /// Bring a voice to the same loudness, near the microphone or far.
    pub loudness: bool,
}

impl Default for Clean {
    fn default() -> Self {
        Self {
            echo: true,
            noise: true,
            loudness: true,
        }
    }
}

/// See the module. It may allocate now and then: it belongs on the thread the
/// microphone's samples come on, or the game's, not on the mixer's.
pub struct Talker {
    resampler: PolyphaseResampler,
    processing: AudioProcessing,
    detector: VoiceActivityDetectorWrapper,
    encoder: OpusEncoder,
    clean: Clean,
    opens: Opens,
    /// The game's sound and the microphone's, until there is enough.
    far: Vec<f32>,
    near: Vec<f32>,
    /// The 20 ms being gathered, cleaned, and those before.
    frame: Vec<f32>,
    before: [[f32; FRAME]; BEFORE],
    /// How many of the last were not sent and may still be.
    unsent: usize,
    /// Which 20 ms that is.
    number: u32,
    /// Pieces in a row with speech, or without.
    speech: u32,
    pause: u32,
    is_open: bool,
    level: f32,
}

impl Talker {
    /// For a microphone that gives `rate` samples a second.
    pub fn new(rate: u32) -> Self {
        let clean = Clean::default();
        let stream = StreamConfig::new(RATE, 1);
        let processing = AudioProcessing::builder()
            .config(config(clean))
            .capture_config(stream)
            .render_config(stream)
            .build();
        let encoder = OpusEncoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip);
        // It is the rate and the channels that could be wrong.
        let mut encoder = encoder.expect("Opus encodes one channel at 48 kHz");
        encoder.set_bitrate(NonZeroU32::new(BITS).map_or(Bitrate::Auto, Bitrate::BitsPerSecond));
        encoder.set_inband_fec(InbandFec::On);
        let set = encoder
            .set_complexity(EFFORT)
            .and_then(|()| encoder.set_packet_loss_perc(LOSS));
        debug_assert!(set.is_ok(), "{set:?}");
        Self {
            resampler: PolyphaseResampler::new(1, f64::from(rate.max(1)), f64::from(RATE)),
            processing,
            detector: VoiceActivityDetectorWrapper::new(sonora_simd::detect_backend(), RATE as i32),
            encoder,
            clean,
            opens: Opens::default(),
            far: Vec::with_capacity(4 * FRAME),
            near: Vec::with_capacity(4 * FRAME),
            frame: Vec::with_capacity(FRAME),
            before: [[0.0; FRAME]; BEFORE],
            unsent: 0,
            // Those before the first are counted too.
            number: BEFORE as u32,
            speech: 0,
            pause: 0,
            is_open: false,
            level: 0.0,
        }
    }

    /// The number of its next packet: there is one for each 20 ms, sent or
    /// not.
    pub fn number(&self) -> u32 {
        self.number
    }

    /// Go on for another talker, because another microphone is used: the next
    /// 20 ms are those with `number`, by the same clock as the other's. Who
    /// hears them takes smaller numbers than before for packets that are late.
    pub fn go_on_at(&mut self, number: u32) {
        self.number = number.max(BEFORE as u32);
        self.unsent = 0;
    }

    pub fn set_clean(&mut self, clean: Clean) {
        if self.clean != clean {
            self.clean = clean;
            self.processing.apply_config(config(clean));
        }
    }

    pub fn set_opens(&mut self, opens: Opens) {
        self.opens = opens;
    }

    /// Whether the player's speech is sent now.
    pub fn is_talking(&self) -> bool {
        self.is_open
    }

    /// What the game plays in the room the microphone is in, at
    /// [`RATE`]: as much of it as [`say`](Self::say) is given next, and
    /// before that.
    pub fn hear(&mut self, sound: &[f32]) {
        if !self.clean.echo {
            return;
        }
        self.far.extend_from_slice(sound);
        let mut played = [0.0; HALF];
        for piece in self.far.as_chunks::<HALF>().0 {
            let done = self
                .processing
                .process_render_f32(&[piece], &mut [&mut played]);
            debug_assert!(done.is_ok(), "{done:?}");
        }
        self.far.drain(..self.far.len() / HALF * HALF);
    }

    /// Take the next samples of the microphone, and `send` the packets they
    /// fill.
    pub fn say(&mut self, sound: &[f32], mut send: impl FnMut(&[u8])) {
        let mut rest = sound;
        // The resampler takes more at once than it gives: go on until it has
        // no more to give.
        let mut is_full = false;
        while !rest.is_empty() || is_full {
            let start = self.near.len();
            self.near.resize(start + FRAME, 0.0);
            let done = self
                .resampler
                .process(&[rest], &mut [&mut self.near[start..]]);
            self.near.truncate(start + done.produced);
            is_full = done.produced == FRAME;
            rest = &rest[done.consumed..];
            let mut pieces = std::mem::take(&mut self.near);
            for piece in pieces.as_chunks::<HALF>().0 {
                self.take(piece, &mut send);
            }
            pieces.drain(..pieces.len() / HALF * HALF);
            self.near = pieces;
        }
    }

    /// Clean 10 ms, and send them if they are the second half of a packet.
    fn take(&mut self, sound: &[f32; HALF], send: &mut impl FnMut(&[u8])) {
        let mut clean = [0.0; HALF];
        let done = self
            .processing
            .process_capture_f32(&[sound], &mut [&mut clean]);
        debug_assert!(done.is_ok(), "{done:?}");
        let square: f32 = clean.iter().map(|sample| sample * sample).sum();
        self.level = (square / HALF as f32).sqrt();
        // It is used to 16 bit samples.
        let loud = clean.map(|sample| sample * 32_768.0);
        let sure = self.detector.analyze(&loud);
        if sure > SPEECH && self.level > FAINT {
            self.speech += 1;
        } else {
            self.speech = 0;
        }
        self.pause = if sure > STILL_SPEECH {
            0
        } else {
            self.pause + 1
        };
        self.frame.extend_from_slice(&clean);
        if self.frame.len() >= FRAME {
            self.finish(send);
        }
    }

    /// Send the 20 ms gathered, or do not.
    fn finish(&mut self, send: &mut impl FnMut(&[u8])) {
        let was_open = self.is_open;
        self.is_open = match self.opens {
            Opens::Always => true,
            Opens::Never => false,
            Opens::WithSpeech => self.speech >= ONSET || was_open && self.pause < PAUSE,
        };
        let mut frame = [0.0; FRAME];
        frame.copy_from_slice(&self.frame[..FRAME]);
        self.frame.drain(..FRAME);
        if self.is_open && !was_open {
            let count = self.unsent.min(BEFORE);
            let mut before = self.before;
            for (at, sample) in before[BEFORE - count..]
                .iter_mut()
                .flatten()
                .enumerate()
                .take(FRAME)
            {
                *sample *= at as f32 / FRAME as f32;
            }
            for (at, frame) in before.iter().enumerate().skip(BEFORE - count) {
                self.pack(frame, self.number - (BEFORE - at) as u32, HELD, send);
            }
        }
        if was_open && !self.is_open {
            let mut last = frame;
            for (at, sample) in last.iter_mut().enumerate() {
                *sample *= 1.0 - at as f32 / FRAME as f32;
            }
            self.pack(&last, self.number, LAST, send);
        } else if self.is_open {
            self.pack(&frame, self.number, 0, send);
        }
        // What a player says before they hold the key is not for others.
        let may_be_sent = self.opens == Opens::WithSpeech && !was_open && !self.is_open;
        self.unsent = if may_be_sent { self.unsent + 1 } else { 0 };
        self.before.rotate_left(1);
        self.before[BEFORE - 1] = frame;
        self.number += 1;
    }

    fn pack(&mut self, frame: &[f32; FRAME], number: u32, is: u32, send: &mut impl FnMut(&[u8])) {
        let mut packet = [0; MOST_BYTES];
        let opus = write(number, is, &mut packet);
        // What does not fit is sent with less of its sound.
        if let Ok(bytes) = self.encoder.encode(frame, FRAME, opus) {
            send(&packet[..size(bytes)]);
        }
    }

    /// How loud the microphone is once cleaned, sent or not: 0 to 1.
    pub fn level(&self) -> f32 {
        self.level
    }
}

/// What the processing is to do.
fn config(clean: Clean) -> Config {
    Config {
        high_pass_filter: Some(HighPassFilter::default()),
        echo_canceller: clean.echo.then(EchoCanceller::default),
        // One step more takes a little more of a loud fan, and much of a voice
        // that is soft or breathy.
        noise_suppression: clean.noise.then(|| NoiseSuppression {
            level: NoiseSuppressionLevel::Moderate,
            ..NoiseSuppression::default()
        }),
        gain_controller2: clean.loudness.then(|| GainController2 {
            adaptive_digital: Some(AdaptiveDigital::default()),
            ..GainController2::default()
        }),
        ..Config::default()
    }
}
