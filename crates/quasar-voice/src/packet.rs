//! What goes over the network: 20 ms of speech, and which.
//!
//! Four bytes say when the speech is from, in packets since the talker began,
//! silence counted. Their lowest bit is set on the last one before a silence,
//! the next on one that is sent later than it was spoken. What follows is
//! Opus.

/// The most bytes of a packet. Speech takes about 70.
pub const MOST_BYTES: usize = 256;

const HEAD: usize = 4;
pub(crate) const LAST: u32 = 1;
pub(crate) const HELD: u32 = 2;

#[derive(Clone, Copy)]
pub(crate) struct Packet {
    /// Which 20 ms.
    pub number: u32,
    /// Nothing is said after it.
    pub last: bool,
    /// It was held back before it was sent: its delay is not the network's.
    pub held: bool,
    len: u16,
    opus: [u8; MOST_BYTES - HEAD],
}

impl Packet {
    /// `None` for what no [`Talker`](crate::Talker) sends. A packet from the
    /// network can hold anything; decoding one that passes takes no longer
    /// than any other.
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let (head, opus) = bytes.split_first_chunk::<HEAD>()?;
        if !is_one_frame(*opus.first()?) {
            return None;
        }
        let head = u32::from_le_bytes(*head);
        let mut packet = Self {
            number: head >> 2,
            last: head & LAST != 0,
            held: head & HELD != 0,
            len: opus.len() as u16,
            opus: [0; MOST_BYTES - HEAD],
        };
        packet.opus.get_mut(..opus.len())?.copy_from_slice(opus);
        Some(packet)
    }

    pub fn opus(&self) -> &[u8] {
        &self.opus[..usize::from(self.len)]
    }
}

/// Write a packet's head, with what of [`LAST`] and [`HELD`] it is, into `out`
/// and give back where the Opus goes.
pub(crate) fn write(number: u32, is: u32, out: &mut [u8; MOST_BYTES]) -> &mut [u8] {
    let (head, opus) = out.split_at_mut(HEAD);
    head.copy_from_slice(&(number << 2 | is).to_le_bytes());
    opus
}

/// The bytes of a packet with `opus` bytes of Opus.
pub(crate) const fn size(opus: usize) -> usize {
    HEAD + opus
}

/// Whether Opus that starts with `first` is one frame of 20 ms with one
/// channel (RFC 6716, 3.1).
fn is_one_frame(first: u8) -> bool {
    let config = first >> 3;
    let is_20_ms = match config {
        0..12 => config % 4 == 1,
        12..16 => config % 2 == 1,
        _ => config % 4 == 3,
    };
    let (is_stereo, count) = (first & 4 != 0, first & 3);
    is_20_ms && !is_stereo && count == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packet_comes_back_as_it_was_and_others_are_refused() {
        let mut bytes = [0; MOST_BYTES];
        let opus = write(70_000, LAST, &mut bytes);
        // Hybrid, 20 ms, one channel, one frame.
        opus[0] = 13 << 3;
        opus[1] = 7;
        let packet = Packet::read(&bytes[..size(2)]).unwrap();
        let head = (packet.number, packet.last, packet.held);
        assert_eq!(head, (70_000, true, false));
        assert_eq!(packet.opus(), [13 << 3, 7]);

        assert!(Packet::read(&[]).is_none());
        assert!(Packet::read(&bytes[..HEAD]).is_none(), "no sound in it");
        assert!(Packet::read(&[13 << 3; MOST_BYTES + 1]).is_none());
        for first in [
            11 << 3,          // 60 ms
            12 << 3,          // 10 ms
            13 << 3 | 1 << 2, // two channels
            13 << 3 | 3,      // up to 48 frames
        ] {
            assert!(Packet::read(&[0, 0, 0, 0, first, 0]).is_none(), "{first}");
        }
    }
}
