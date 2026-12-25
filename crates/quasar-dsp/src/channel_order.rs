//! Device channel-order remap tables (#149).
//!
//! The engine renders every layout in ONE standard order (the WASAPI / SMPTE order):
//!
//! | channels | engine order |
//! |---|---|
//! | 2 | `L R` |
//! | 4 | `FL FR BL BR` |
//! | 6 | `FL FR C LFE BL BR` |
//! | 8 | `FL FR C LFE BL BR SL SR` |
//!
//! Audio APIs do not all use that order for the same channel count. [`DeviceChannelOrder`] names
//! the order of an API and [`ChannelRemap`] turns an engine-order frame into a device-order frame
//! (a pure permutation, allocation-free, bit exact). Channel counts for which no table exists
//! return an error instead of silently passing the channels through in a guessed order.
//!
//! # Sources, and what is an assumption
//!
//! * **WASAPI** ([`DeviceChannelOrder::Wasapi`]): channels follow the `WAVEFORMATEXTENSIBLE`
//!   channel-mask bit order (FL, FR, FC, LFE, BL, BR, ..., SL, SR). For 4, 6 and 8 channels with
//!   the usual masks (`SPEAKER_QUAD`, `SPEAKER_5POINT1`, `SPEAKER_7POINT1_SURROUND`) this IS the
//!   engine order, so the table is the identity. A device exposing a different mask keeps the
//!   same slot order.
//! * **ALSA** ([`DeviceChannelOrder::Alsa`]): the classic ALSA / OSS multichannel order
//!   `FL FR RL RR C LFE (SL SR)` used by the `surround40` / `surround51` / `surround71` plug
//!   devices. Stereo is `L R`. ASSUMPTION: the actual device may report another `snd_pcm_chmap`;
//!   cpal does not expose it, so the table is the default one.
//! * **CoreAudio** ([`DeviceChannelOrder::CoreAudio`]): stereo `L R`; quad `L R Ls Rs`; 5.1
//!   `L R C LFE Ls Rs` (`MPEG_5_1_A`, the same as the engine); 7.1 `L R C LFE Ls Rs Rls Rrs`
//!   (`MPEG_7_1_C`: the SIDE pair comes before the REAR pair). ASSUMPTION: macOS devices can
//!   publish any layout tag; this is the common one and is not queried from the device.
//!
//! The tables are the fallback. Where the host can ask the device which speaker each of its
//! channels is (WASAPI `dwChannelMask`, ALSA `snd_pcm_chmap`, CoreAudio's channel layout), it
//! builds the remap from that with [`ChannelRemap::from_speakers`]; a person can override both.
//! [`ChannelRemap::resolve`] picks among the three and says what did not fit. [`SpeakerId`] plays
//! one channel after another, to hear on a real rig whether each is where it belongs. This module
//! opens no device and asks none: that is the host's.
//!
//! Nothing here was verified against hardware.

use crate::audio_buffer::MAX_AUDIO_CHANNELS;

/// Channel order used by an audio API for multichannel output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChannelOrder {
    /// The engine's own order (no remap).
    Engine,
    Wasapi,
    Alsa,
    CoreAudio,
}

impl DeviceChannelOrder {
    /// The order of the platform's default audio API this crate is compiled for (Windows:
    /// WASAPI, macOS / iOS: CoreAudio, other: ALSA).
    pub fn for_current_platform() -> Self {
        if cfg!(target_os = "windows") {
            DeviceChannelOrder::Wasapi
        } else if cfg!(any(target_os = "macos", target_os = "ios")) {
            DeviceChannelOrder::CoreAudio
        } else {
            DeviceChannelOrder::Alsa
        }
    }

    /// `table[device_slot] = engine_channel` for `channels` channels, or `None` when no table is
    /// defined for that count.
    pub fn table(&self, channels: usize) -> Option<&'static [usize]> {
        use DeviceChannelOrder::*;
        const ID2: [usize; 2] = [0, 1];
        const ID4: [usize; 4] = [0, 1, 2, 3];
        const ID6: [usize; 6] = [0, 1, 2, 3, 4, 5];
        const ID8: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        // ALSA: FL FR RL RR C LFE (SL SR).
        const ALSA6: [usize; 6] = [0, 1, 4, 5, 2, 3];
        const ALSA8: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
        // CoreAudio 7.1 (MPEG_7_1_C): L R C LFE Ls Rs Rls Rrs = FL FR C LFE SL SR BL BR.
        const CA8: [usize; 8] = [0, 1, 2, 3, 6, 7, 4, 5];
        match (self, channels) {
            (_, 2) => Some(&ID2),
            (_, 4) => Some(&ID4),
            (Engine | Wasapi | CoreAudio, 6) => Some(&ID6),
            (Engine | Wasapi, 8) => Some(&ID8),
            (Alsa, 6) => Some(&ALSA6),
            (Alsa, 8) => Some(&ALSA8),
            (CoreAudio, 8) => Some(&CA8),
            _ => None,
        }
    }
}

/// Which speaker a channel is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speaker {
    FrontLeft,
    FrontRight,
    FrontCentre,
    Lfe,
    BackLeft,
    BackRight,
    SideLeft,
    SideRight,
    TopFrontLeft,
    TopFrontRight,
    TopBackLeft,
    TopBackRight,
    WideLeft,
    WideRight,
    TopSideLeft,
    TopSideRight,
    BottomFrontLeft,
    BottomFrontRight,
    BottomBackLeft,
    BottomBackRight,
    // Devices have these; no layout of the engine does.
    FrontLeftOfCentre,
    FrontRightOfCentre,
    BackCentre,
    TopCentre,
    TopFrontCentre,
    TopBackCentre,
}

/// The speakers of the engine's layouts of 6 and more channels, in its order.
static ENGINE_SPEAKERS: [Speaker; 20] = {
    use Speaker::*;
    [
        FrontLeft, FrontRight, FrontCentre, Lfe, BackLeft, BackRight, SideLeft, SideRight,
        TopFrontLeft, TopFrontRight, TopBackLeft, TopBackRight, WideLeft, WideRight, TopSideLeft,
        TopSideRight, BottomFrontLeft, BottomFrontRight, BottomBackLeft, BottomBackRight,
    ]
};

impl Speaker {
    /// The engine's speakers for `channels` channels, or `None` when it has no layout of that size.
    pub fn engine_layout(channels: usize) -> Option<&'static [Speaker]> {
        use Speaker::*;
        match channels {
            2 => Some(&ENGINE_SPEAKERS[..2]),
            4 => Some(&[FrontLeft, FrontRight, BackLeft, BackRight]),
            6 | 8 | 16 | 20 => Some(&ENGINE_SPEAKERS[..channels]),
            _ => None,
        }
    }

    /// The speakers of a `WAVEFORMATEXTENSIBLE` channel mask, in the order of the device's
    /// channels (that of the bits).
    pub fn from_windows_mask(mask: u32) -> Vec<Speaker> {
        use Speaker::*;
        const BITS: [Speaker; 18] = [
            FrontLeft, FrontRight, FrontCentre, Lfe, BackLeft, BackRight, FrontLeftOfCentre,
            FrontRightOfCentre, BackCentre, SideLeft, SideRight, TopCentre, TopFrontLeft,
            TopFrontCentre, TopFrontRight, TopBackLeft, TopBackCentre, TopBackRight,
        ];
        BITS.iter()
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .map(|(_, &speaker)| speaker)
            .collect()
    }
}

/// Why a remap could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelOrderError {
    /// No table exists for this order / channel count (e.g. a custom speaker array).
    UnsupportedChannelCount { order: DeviceChannelOrder, channels: usize },
    /// The device reports `reported` speakers, or an override names as many, for `channels`
    /// channels, or the engine has no layout of that size.
    UnsupportedLayout { channels: usize, reported: usize },
    /// The engine plays this speaker and the device has none such (or has another one twice).
    MissingSpeaker(Speaker),
    /// The override does not name every engine channel exactly once.
    NotAPermutation,
}

impl std::fmt::Display for ChannelOrderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChannelOrderError::UnsupportedChannelCount { order, channels } => {
                write!(f, "no {order:?} channel-order table for {channels} channels")
            }
            ChannelOrderError::UnsupportedLayout { channels, reported } => {
                write!(f, "no layout for {channels} channels with {reported} speakers given")
            }
            ChannelOrderError::MissingSpeaker(speaker) => {
                write!(f, "the device has no {speaker:?} speaker")
            }
            ChannelOrderError::NotAPermutation => {
                write!(f, "the channel order does not name every channel exactly once")
            }
        }
    }
}

impl std::error::Error for ChannelOrderError {}

/// Engine order -> device order permutation of one frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelRemap {
    n: usize,
    /// `map[device_slot] = engine_channel`.
    map: [u8; MAX_AUDIO_CHANNELS],
}

impl ChannelRemap {
    /// Remap for `channels` channels into the `order` of the device.
    pub fn new(order: DeviceChannelOrder, channels: usize) -> Result<Self, ChannelOrderError> {
        let table = order.table(channels).ok_or(ChannelOrderError::UnsupportedChannelCount { order, channels })?;
        let mut map = [0u8; MAX_AUDIO_CHANNELS];
        for (m, &e) in map.iter_mut().zip(table) {
            *m = e as u8;
        }
        Ok(Self { n: channels, map })
    }

    /// Remap from a table given by hand: `table[device_slot] = engine_channel`.
    pub fn from_table(table: &[usize]) -> Result<Self, ChannelOrderError> {
        let n = table.len();
        if n == 0 || n > MAX_AUDIO_CHANNELS {
            return Err(ChannelOrderError::NotAPermutation);
        }
        let mut map = [0u8; MAX_AUDIO_CHANNELS];
        for (d, &e) in table.iter().enumerate() {
            if e >= n || table[..d].contains(&e) {
                return Err(ChannelOrderError::NotAPermutation);
            }
            map[d] = e as u8;
        }
        Ok(Self { n, map })
    }

    /// Remap from what the device says its channels are, one speaker for each in its order.
    ///
    /// A device that calls its surround pair "side" where the engine's layout calls it "back"
    /// (5.1 and quad are reported either way) is taken to mean the same speakers.
    pub fn from_speakers(device: &[Speaker]) -> Result<Self, ChannelOrderError> {
        let channels = device.len();
        let engine = Speaker::engine_layout(channels)
            .ok_or(ChannelOrderError::UnsupportedLayout { channels, reported: channels })?;
        let same = |speaker: Speaker| {
            let other = match speaker {
                Speaker::SideLeft => Speaker::BackLeft,
                Speaker::SideRight => Speaker::BackRight,
                _ => return speaker,
            };
            if !engine.contains(&speaker) && !device.contains(&other) {
                other
            } else {
                speaker
            }
        };
        let mut table = [0usize; MAX_AUDIO_CHANNELS];
        for (e, &wanted) in engine.iter().enumerate() {
            let d = device
                .iter()
                .position(|&speaker| same(speaker) == wanted)
                .ok_or(ChannelOrderError::MissingSpeaker(wanted))?;
            table[d] = e;
        }
        Self::from_table(&table[..channels])
    }

    /// The remap for a device of `channels` channels: the override `manual` (as
    /// [`from_table`](Self::from_table) takes it), else what the device `reported`, else the table
    /// of `fallback`. What was given and could not be used is in the result, to be told.
    pub fn resolve(
        channels: usize,
        manual: Option<&[usize]>,
        reported: Option<&[Speaker]>,
        fallback: DeviceChannelOrder,
    ) -> Result<ResolvedOrder, ChannelOrderError> {
        let mut mismatch = None;
        let fits = |len: usize| {
            (len == channels)
                .then_some(())
                .ok_or(ChannelOrderError::UnsupportedLayout { channels, reported: len })
        };
        let given = [
            (ChannelOrderSource::Manual, manual.map(|t| fits(t.len()).and_then(|()| Self::from_table(t)))),
            (ChannelOrderSource::Reported, reported.map(|s| fits(s.len()).and_then(|()| Self::from_speakers(s)))),
        ];
        for (source, result) in given {
            match result {
                Some(Ok(remap)) => return Ok(ResolvedOrder { remap, source, mismatch }),
                Some(Err(error)) => mismatch = mismatch.or(Some(error)),
                None => {}
            }
        }
        let remap = Self::new(fallback, channels)?;
        Ok(ResolvedOrder { remap, source: ChannelOrderSource::Table, mismatch })
    }

    /// Number of channels.
    pub fn channels(&self) -> usize {
        self.n
    }

    /// True when the device order equals the engine order (the caller can skip the remap).
    pub fn is_identity(&self) -> bool {
        (0..self.n).all(|d| self.map[d] as usize == d)
    }

    /// Engine channel that feeds device slot `device_slot`.
    pub fn engine_channel(&self, device_slot: usize) -> usize {
        if device_slot < self.n {
            self.map[device_slot] as usize
        } else {
            device_slot
        }
    }

    /// Device slot that carries engine channel `engine_channel`.
    pub fn device_slot(&self, engine_channel: usize) -> usize {
        (0..self.n).find(|&d| self.map[d] as usize == engine_channel).unwrap_or(engine_channel)
    }

    /// Write the device-order frame `dst` from the engine-order frame `src` (`n` samples each).
    /// Never allocates.
    #[inline]
    pub fn apply_frame(&self, src: &[f32], dst: &mut [f32]) {
        for d in 0..self.n.min(dst.len()) {
            dst[d] = src.get(self.map[d] as usize).copied().unwrap_or(0.0);
        }
    }
}

/// Where the order of a [`ResolvedOrder`] is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelOrderSource {
    /// The override given by hand.
    Manual,
    /// What the device said.
    Reported,
    /// The table of its audio API: an assumption.
    Table,
}

/// See [`ChannelRemap::resolve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedOrder {
    pub remap: ChannelRemap,
    pub source: ChannelOrderSource,
    /// Why the override or the device's report was passed over.
    pub mismatch: Option<ChannelOrderError>,
}

/// A test signal that names the speakers by playing them one at a time, in the engine's order:
/// 0.6 s of tone and 0.4 s of silence each, over and over. The bass speaker (channel 3 from six
/// channels on) gets 60 Hz, the others 500 Hz.
#[derive(Clone, Debug)]
pub struct SpeakerId {
    rate: u32,
    channels: usize,
    /// Frames played of the current round through all channels.
    frame: usize,
}

impl SpeakerId {
    /// Amplitude of the tone.
    pub const LEVEL: f32 = 0.25;

    pub fn new(rate: u32, channels: usize) -> Self {
        Self { rate: rate.max(1000), channels: channels.clamp(1, MAX_AUDIO_CHANNELS), frame: 0 }
    }

    /// The engine channel that has its turn at the next frame.
    pub fn channel(&self) -> usize {
        self.frame / self.rate as usize
    }

    /// Fill `out`, interleaved frames of the engine's order (remap them for the device).
    /// Never allocates.
    pub fn fill(&mut self, out: &mut [f32]) {
        let second = self.rate as usize;
        let sounds = second * 6 / 10;
        let fade = second / 100;
        for frame in out.chunks_exact_mut(self.channels) {
            frame.fill(0.0);
            let channel = self.frame / second;
            let at = self.frame % second;
            if at < sounds {
                let gain = (at.min(sounds - 1 - at) as f32 / fade as f32).min(1.0);
                let pitch = if self.channels >= 6 && channel == 3 { 60.0 } else { 500.0 };
                let turns = pitch * at as f32 / self.rate as f32;
                frame[channel] = Self::LEVEL * gain * (turns * std::f32::consts::TAU).sin();
            }
            self.frame = (self.frame + 1) % (second * self.channels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_table_is_a_permutation() {
        for order in [DeviceChannelOrder::Engine, DeviceChannelOrder::Wasapi, DeviceChannelOrder::Alsa, DeviceChannelOrder::CoreAudio] {
            for n in [2usize, 4, 6, 8] {
                let t = order.table(n).unwrap();
                let mut s = t.to_vec();
                s.sort_unstable();
                assert_eq!(s, (0..n).collect::<Vec<_>>(), "{order:?} {n}");
            }
        }
    }

    #[test]
    fn alsa_51_puts_rear_before_centre() {
        let r = ChannelRemap::new(DeviceChannelOrder::Alsa, 6).unwrap();
        let eng = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]; // FL FR C LFE BL BR
        let mut dev = [0.0; 6];
        r.apply_frame(&eng, &mut dev);
        assert_eq!(dev, [10.0, 11.0, 14.0, 15.0, 12.0, 13.0]); // FL FR RL RR C LFE
        assert!(!r.is_identity());
        for d in 0..6 {
            assert_eq!(r.device_slot(r.engine_channel(d)), d);
        }
    }

    #[test]
    fn wasapi_is_identity_and_unsupported_counts_error() {
        for n in [2usize, 4, 6, 8] {
            assert!(ChannelRemap::new(DeviceChannelOrder::Wasapi, n).unwrap().is_identity());
        }
        assert!(ChannelRemap::new(DeviceChannelOrder::Alsa, 5).is_err());
        assert!(ChannelRemap::new(DeviceChannelOrder::CoreAudio, 12).is_err());
    }

    #[test]
    fn a_reported_map_decides_the_order() {
        use Speaker::*;
        // ALSA's usual 5.1.
        let alsa = [FrontLeft, FrontRight, BackLeft, BackRight, FrontCentre, Lfe];
        let r = ChannelRemap::from_speakers(&alsa).unwrap();
        assert_eq!(r, ChannelRemap::new(DeviceChannelOrder::Alsa, 6).unwrap());
        // Windows 5.1 with the surrounds at the sides, and 7.1.
        for mask in [0x3F, 0x60F, 0x63F] {
            let speakers = Speaker::from_windows_mask(mask);
            assert!(ChannelRemap::from_speakers(&speakers).unwrap().is_identity(), "{mask:#x}");
        }
        // Front wides of centre instead of the sides: no 7.1.
        let odd = Speaker::from_windows_mask(0xFF);
        assert_eq!(ChannelRemap::from_speakers(&odd), Err(ChannelOrderError::MissingSpeaker(SideLeft)));
        let twice = [FrontLeft, FrontLeft];
        assert_eq!(ChannelRemap::from_speakers(&twice), Err(ChannelOrderError::MissingSpeaker(FrontRight)));
    }

    #[test]
    fn override_then_report_then_table() {
        use ChannelOrderSource::*;
        use Speaker::*;
        let fallback = DeviceChannelOrder::Alsa;
        let swapped = [FrontRight, FrontLeft];
        let r = ChannelRemap::resolve(2, Some(&[0, 1]), Some(&swapped), fallback).unwrap();
        assert_eq!((r.source, r.mismatch, r.remap.engine_channel(0)), (Manual, None, 0));
        let r = ChannelRemap::resolve(2, None, Some(&swapped), fallback).unwrap();
        assert_eq!((r.source, r.mismatch, r.remap.engine_channel(0)), (Reported, None, 1));
        let r = ChannelRemap::resolve(2, Some(&[1, 1]), Some(&[Lfe, Lfe]), fallback).unwrap();
        assert_eq!((r.source, r.mismatch), (Table, Some(ChannelOrderError::NotAPermutation)));
        let r = ChannelRemap::resolve(6, None, Some(&swapped), fallback).unwrap();
        assert_eq!(r.source, Table);
        assert_eq!(r.mismatch, Some(ChannelOrderError::UnsupportedLayout { channels: 6, reported: 2 }));
    }

    #[test]
    fn speaker_id_plays_one_channel_at_a_time_in_order() {
        let mut id = SpeakerId::new(48_000, 6);
        for channel in 0..7 {
            assert_eq!(id.channel(), channel % 6);
            let mut second = vec![1.0; 48_000 * 6];
            id.fill(&mut second);
            for other in 0..6 {
                let peak = second.iter().skip(other).step_by(6).fold(0.0f32, |m, s| m.max(s.abs()));
                let expect = if other == channel % 6 { SpeakerId::LEVEL } else { 0.0 };
                assert!((peak - expect).abs() < 1e-3, "turn {channel}, channel {other}: {peak}");
            }
        }
    }

    #[test]
    fn coreaudio_71_swaps_side_and_rear() {
        let r = ChannelRemap::new(DeviceChannelOrder::CoreAudio, 8).unwrap();
        let eng: Vec<f32> = (0..8).map(|i| i as f32).collect(); // FL FR C LFE BL BR SL SR
        let mut dev = [0.0; 8];
        r.apply_frame(&eng, &mut dev);
        assert_eq!(dev, [0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 4.0, 5.0]);
    }
}
