//! WAV files of more channels than symphonia's reader takes: it knows places
//! for 26 speakers, and refuses a file with more. Whole numbers of 8 to 32
//! bits and floating point are read, plain or in the extensible form.

use std::io::SeekFrom;

use quasar_dsp::audio_buffer::MAX_AUDIO_CHANNELS;

use crate::decode::SoundFile;

/// The most channels symphonia's WAV reader takes.
const MOST_PLACED: usize = 26;
/// Frames read at once.
const PIECE: u64 = 4096;

#[derive(Clone, Copy)]
enum Format {
    U8,
    I16,
    I24,
    I32,
    F32,
    F64,
}

impl Format {
    fn new(tag: u16, bits: u16) -> Option<Self> {
        match (tag, bits) {
            (1, 8) => Some(Self::U8),
            (1, 16) => Some(Self::I16),
            (1, 24) => Some(Self::I24),
            (1, 32) => Some(Self::I32),
            (3, 32) => Some(Self::F32),
            (3, 64) => Some(Self::F64),
            _ => None,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I16 => 2,
            Self::I24 => 3,
            Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// The sample in `bytes`, which are [`bytes`](Self::bytes) long.
    fn sample(self, bytes: &[u8]) -> f32 {
        let mut all = [0; 8];
        all[..bytes.len()].copy_from_slice(bytes);
        let [a, b, c, d, ..] = all;
        match self {
            Self::U8 => (f32::from(a) - 128.0) / 128.0,
            Self::I16 => f32::from(i16::from_le_bytes([a, b])) / 32_768.0,
            // In the upper bytes, so that the sign is where it belongs.
            Self::I24 => i32::from_le_bytes([0, a, b, c]) as f32 / 2_147_483_648.0,
            Self::I32 => i32::from_le_bytes([a, b, c, d]) as f32 / 2_147_483_648.0,
            Self::F32 => f32::from_le_bytes([a, b, c, d]),
            Self::F64 => f64::from_le_bytes(all) as f32,
        }
    }
}

/// An open WAV file of many channels.
pub(crate) struct Wide {
    file: Box<dyn SoundFile>,
    pub channels: usize,
    pub rate: u32,
    pub frames: u64,
    format: Format,
    /// Where the first frame is in the file.
    start: u64,
    /// The next frame.
    at: u64,
    bytes: Vec<u8>,
}

/// What [`Wide::open`] found.
pub(crate) enum Opened {
    Wide(Wide),
    /// A file for symphonia, at its start again.
    Other(Box<dyn SoundFile>),
}

/// What a file's header says of a WAV file of many channels.
struct Header {
    channels: usize,
    rate: u32,
    block: usize,
    format: Option<Format>,
}

impl Wide {
    /// Take `file`, which is at its start, if it is a WAV file of more than
    /// [`MOST_PLACED`] channels.
    pub fn open(mut file: Box<dyn SoundFile>) -> Result<Opened, String> {
        let found = header(file.as_mut())?;
        let Some((header, start, size)) = found else {
            file.seek(SeekFrom::Start(0))
                .map_err(|error| error.to_string())?;
            return Ok(Opened::Other(file));
        };
        let channels = header.channels;
        if channels > MAX_AUDIO_CHANNELS {
            return Err(format!(
                "the file has {channels} channels, more than {MAX_AUDIO_CHANNELS}"
            ));
        }
        let format = header.format.ok_or("the file's samples are not read")?;
        if header.block != channels * format.bytes() || header.rate == 0 {
            return Err("the file's format makes no sense".to_owned());
        }
        // A file cut short holds less than it says.
        let end = file
            .seek(SeekFrom::End(0))
            .map_err(|error| error.to_string())?;
        let frames = size.min(end.saturating_sub(start)) / header.block as u64;
        Ok(Opened::Wide(Self {
            file,
            channels,
            rate: header.rate,
            frames,
            format,
            start,
            at: 0,
            bytes: Vec::new(),
        }))
    }

    /// Append the next frames to `out`, one list per channel. `false` at the
    /// end of the file.
    pub fn read(&mut self, out: &mut [Vec<f32>]) -> bool {
        let count = self.frames.saturating_sub(self.at).min(PIECE);
        if count == 0 {
            return false;
        }
        let block = self.channels * self.format.bytes();
        self.bytes.resize(count as usize * block, 0);
        let from = self.start + self.at * block as u64;
        if self.file.seek(SeekFrom::Start(from)).is_err()
            || self.file.read_exact(&mut self.bytes).is_err()
        {
            return false;
        }
        self.at += count;
        for (channel, out) in out.iter_mut().enumerate() {
            let offset = channel.min(self.channels - 1) * self.format.bytes();
            out.extend(
                self.bytes
                    .chunks_exact(block)
                    .map(|frame| self.format.sample(&frame[offset..][..self.format.bytes()])),
            );
        }
        true
    }

    /// Continue from frame `frame`.
    pub fn seek(&mut self, frame: u64) {
        self.at = frame.min(self.frames);
    }
}

/// The header of a WAV file of many channels, where its samples begin and how
/// many bytes of them it says it has. `None` for any other file.
fn header(file: &mut dyn SoundFile) -> Result<Option<(Header, u64, u64)>, String> {
    let mut riff = [0; 12];
    if file.read_exact(&mut riff).is_err() || &riff[..4] != b"RIFF" || &riff[8..] != b"WAVE" {
        return Ok(None);
    }
    let mut found: Option<Header> = None;
    let mut at = riff.len() as u64;
    loop {
        let mut chunk = [0; 8];
        if file.read_exact(&mut chunk).is_err() {
            break;
        }
        let [a, b, c, d, e, f, g, h] = chunk;
        let size = u64::from(u32::from_le_bytes([e, f, g, h]));
        at += chunk.len() as u64;
        match &[a, b, c, d] {
            b"fmt " if size >= 16 => {
                // As far as the extensible form's own format tag.
                let mut fmt = [0; 26];
                let held = fmt.len().min(size as usize);
                if file.read_exact(&mut fmt[..held]).is_err() {
                    break;
                }
                let word = |at: usize| u16::from_le_bytes([fmt[at], fmt[at + 1]]);
                let channels = usize::from(word(2));
                if channels <= MOST_PLACED {
                    return Ok(None);
                }
                let tag = match word(0) {
                    0xfffe if held == fmt.len() => word(24),
                    tag => tag,
                };
                found = Some(Header {
                    channels,
                    rate: u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]),
                    block: usize::from(word(12)),
                    format: Format::new(tag, word(14)),
                });
            }
            b"data" => return Ok(found.map(|header| (header, at, size))),
            _ => {}
        }
        // A chunk of an odd length is padded.
        at += size + (size & 1);
        if file.seek(SeekFrom::Start(at)).is_err() {
            break;
        }
    }
    match found {
        Some(_) => Err("the file holds no samples".to_owned()),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::decode::SoundReader;
    use crate::decode::tests::wav;
    use crate::reel::Sound;
    use crate::stage::Placed;
    use crate::{Feed, Mixer, Start, VoiceControl};

    fn open(file: Vec<u8>) -> Result<SoundReader, String> {
        SoundReader::open(Cursor::new(file), Some("wav"))
    }

    fn level(channel: usize) -> f32 {
        0.01 * (channel + 1) as f32
    }

    /// `frames` frames, each channel at its own level.
    fn levels(channels: usize, frames: usize) -> Vec<u8> {
        let frame: Vec<f32> = (0..channels).map(level).collect();
        wav(48_000, channels as u16, &frame.repeat(frames))
    }

    #[test]
    fn every_channel_of_a_file_of_many_is_kept() {
        for channels in [27, 33, 64] {
            let reader = open(levels(channels, 10_000)).unwrap();
            assert_eq!(reader.info().channels, channels);
            assert_eq!(reader.info().frames, Some(10_000));
            let clip = reader.read_all().unwrap();
            assert_eq!((clip.channels(), clip.frames()), (channels, 10_000));
            for channel in 0..channels {
                let mut out = [0.0; 4];
                clip.read(channel, 9_996, false, &mut out);
                assert!(out.iter().all(|s| (s - level(channel)).abs() < 1e-3));
            }
        }
    }

    #[test]
    fn a_file_of_too_many_channels_or_cut_short_is_told_apart() {
        assert!(open(levels(65, 100)).is_err());
        let mut file = levels(32, 100);
        file.truncate(file.len() - 10 * 64);
        assert_eq!(open(file).unwrap().read_all().unwrap().frames(), 90);
    }

    #[test]
    fn a_voice_plays_the_last_of_sixty_four_channels() {
        let clip = open(levels(64, 48_000)).unwrap().read_all().unwrap();
        let (mut mixer, handle) = Mixer::new(8);
        let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
        control.set_channel(64);
        handle.play_feed(Feed::new(
            Sound::Clip(std::sync::Arc::new(clip)),
            64,
            vec![(control, Start::default())],
        ));
        let mut loudest = 0.0f32;
        for _ in 0..20 {
            let [left, _] = mixer.block();
            loudest = left.iter().fold(loudest, |most, s| most.max(s.abs()));
        }
        assert!(loudest > 0.1, "{loudest}");
    }
}
