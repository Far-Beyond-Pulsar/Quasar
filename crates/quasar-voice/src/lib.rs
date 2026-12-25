//! Voice chat: what a player says into a microphone, on its way to the ears
//! of others.
//!
//! - [`mod@talker`]: the microphone's end. It takes the game's own sound and the
//!   room's noise out, evens the loudness, sends only while somebody speaks,
//!   and packs that with Opus, twenty thousandths of a second to a packet.
//! - [`mod@hearing`]: the listener's end. It plays those packets whatever the
//!   network did to them: late, twice, in another order or not at all.
//!
//! It opens no device, starts no thread and knows no network: its owner
//! carries samples to the one end, packets between the two, and gives the
//! other to the mixer as a [`Sound::live`](quasar_audio::Sound::live).
//!
//! ```
//! use quasar_audio::{Mixer, Placed, Sound, Start, Voice, VoiceControl};
//! use quasar_voice::{Opens, Talker, hearing};
//!
//! let mut talker = Talker::new(48_000);
//! talker.set_opens(Opens::Always);
//! let (mut incoming, hearing) = hearing();
//!
//! let (mixer, handle) = Mixer::new(512);
//! let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
//! handle.play(Voice::new(control, Sound::live(hearing), Start::default()));
//!
//! // A tenth of a second from the microphone, over the network and in.
//! talker.say(&[0.0; 4_800], |packet| {
//!     assert!(incoming.push(packet));
//! });
//! # drop(mixer);
//! ```

mod delays;
pub mod hearing;
mod packet;
mod stretch;
pub mod talker;

pub use hearing::{Hearing, Incoming, hearing};
pub use packet::MOST_BYTES;
pub use talker::{Clean, Opens, Talker};

/// Frames of a packet: 20 ms.
pub const FRAME: usize = quasar_audio::RATE as usize / 50;
