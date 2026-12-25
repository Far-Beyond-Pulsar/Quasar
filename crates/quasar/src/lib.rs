//! Quasar's playback engine: what turns sound files and a game's wishes into
//! samples. It knows no game engine, opens no device and starts no thread:
//! its owner gives it all three.
//!
//! - [`decode`]: sound files, read whole ([`Clip`]) or piece by piece
//!   ([`SoundReader`]), always at the mixer's own rate ([`RATE`]).
//! - [`mod@stream`]: a long sound's pieces on their way from the thread that
//!   decodes them to the mixer.
//! - [`live`]: sound that is made as it is heard.
//! - [`reel`]: going through a sound at the speed it is played.
//! - [`voice`]: one playing sound, and the handle ([`VoiceControl`]) the game
//!   changes it through. It may be an ambisonic one ([`Voice::ambisonic`]).
//! - [`fade`]: how loud a sound is over time, besides where it is.
//! - [`feed`]: one reading of a sound for several voices, each with a channel
//!   of it.
//! - [`desk`]: the buses voices play into, saved mixes and ducking.
//! - [`loudness`]: how loud it sounds, by the broadcast standard.
//! - [`stage`]: where a sound with a direction goes, on speakers and on
//!   headphones.
//! - [`head`]: the measured head that headphones are heard through.
//! - [`mixer`]: every voice, heard or not, into what the listener hears.
//! - [`room`]: what is between a sound and the listener, and the room both
//!   are in.
//! - [`thrown`]: what the walls next to them throw back of the sounds that
//!   matter most.
//! - [`output`]: that signal at the device's rate, channels and buffer size.
//! - [`resampler`]: from one rate to another.
//!
//! The signal processing is `quasar-dsp`'s, and how sound travels through a
//! level is `quasar-space`'s.
//!
//! ```
//! use std::sync::Arc;
//! use quasar_audio::{Clip, Mixer, Output, Placed, RATE, Sound, Start, Voice, VoiceControl};
//!
//! // The mixer goes to the device's thread, the handle stays with the game.
//! let (mut mixer, handle) = Mixer::new(512);
//!
//! // A second of a tone, half as loud as it can be, from the right.
//! let tone: Vec<f32> = (0..RATE).map(|n| (n as f32 * 0.03).sin()).collect();
//! let sound = VoiceControl::new(Placed { level: 0.5, to: [1.0, 0.0, 0.0] }, 1.0, 1.0);
//! handle.play(Voice::new(
//!     Arc::clone(&sound),
//!     Sound::Clip(Arc::new(Clip::new(&[&tone]))),
//!     Start::default(),
//! ));
//!
//! // What the device's thread does each time it is asked: 44.1 kHz, two channels.
//! let mut output = Output::new(44_100, 2);
//! let mut heard = [0.0; 2 * 441];
//! output.fill(&mut mixer, &mut heard);
//! assert!(heard.iter().any(|sample| *sample != 0.0));
//!
//! // The game moves it while it plays.
//! sound.place(Placed { level: 0.5, to: [-1.0, 0.0, 0.0] });
//! ```

pub mod clip;
pub mod decode;
pub mod desk;
pub mod fade;
pub mod feed;
mod field;
pub mod head;
pub mod live;
pub mod loudness;
pub mod mixer;
pub mod output;
pub mod reel;
pub mod resampler;
pub mod room;
pub mod stage;
pub mod stream;
pub mod thrown;
pub mod voice;
mod wave;
mod wide;

pub use clip::Clip;
pub use decode::{Overview, SoundInfo, SoundReader};
pub use desk::{Bus, BusControl, Change, Compressor, Desk, Duck, Mix, MixControl, Range, Tone};
pub use fade::Fade;
pub use feed::Feed;
pub use live::Live;
pub use loudness::{Loudness, Reading};
pub use mixer::{Batch, Mixer, MixerHandle, MixerStats};
pub use output::Output;
pub use quasar_core::spsc::SpscConsumer;
pub use reel::Sound;
pub use room::Air;
pub use stage::{CustomLayout, LayoutError, MOST_SPEAKERS, Placed, Stage, Surround};
pub use stream::{StreamFeeder, StreamStep, stream};
pub use thrown::{LATEST, MOST_THROWN, MOST_WITH_WALLS, Thrown};
pub use voice::{Start, Voice, VoiceControl};

/// The rate everything is mixed at, in frames per second. Files are brought
/// to it when they are decoded and the device's rate is served from it, so a
/// change of device leaves decoded sounds and playing voices as they are.
pub const RATE: u32 = 48_000;

/// Frames mixed at a time: 5.3 ms.
pub const BLOCK: usize = 256;
