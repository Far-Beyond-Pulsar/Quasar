use std::fmt;

/// Maximum number of audio channels supported.
pub const MAX_AUDIO_CHANNELS: usize = 64;
/// Default max samples per channel (256 samples @ 48kHz ≈ 5.3ms).
pub const DEFAULT_BLOCK_SIZE: usize = 256;

/// Deinterleaved audio buffer of a fixed number of channels.
///
/// Its memory is allocated once, when it is made (and by `clone`), for the channels it has:
/// [`DEFAULT_BLOCK_SIZE`] samples each. Nothing else here allocates, so make buffers
/// off the realtime thread and drop them there.
/// Channels are stored one after the other.
#[derive(Clone)]
pub struct AudioBuffer {
    data: Box<[f32]>,
    num_channels: u16,
    num_samples: u16,
}

impl AudioBuffer {
    /// Create a new zeroed buffer. Both counts are clamped to what is supported
    /// ([`MAX_AUDIO_CHANNELS`], [`DEFAULT_BLOCK_SIZE`]). Allocates.
    pub fn new(num_channels: u16, num_samples: u16) -> Self {
        let num_channels = num_channels.min(MAX_AUDIO_CHANNELS as u16);
        let num_samples = num_samples.min(DEFAULT_BLOCK_SIZE as u16);
        Self {
            data: vec![0.0; usize::from(num_channels) * DEFAULT_BLOCK_SIZE].into_boxed_slice(),
            num_channels,
            num_samples,
        }
    }

    /// Create a buffer from a slice of channel data (for testing).
    ///
    /// # Panics
    ///
    /// Panics if there are more than `MAX_AUDIO_CHANNELS` channels. The first channel sets the
    /// length; a shorter one is silent after its end. Samples past `DEFAULT_BLOCK_SIZE` are
    /// left out.
    pub fn from_channels(channels: &[&[f32]]) -> Self {
        let num_channels = channels.len() as u16;
        let num_samples = channels.first().map_or(0, |c| c.len()) as u16;
        let mut buf = Self::new(num_channels, num_samples);
        for (ch_idx, ch_data) in channels.iter().enumerate() {
            let len = ch_data.len().min(DEFAULT_BLOCK_SIZE);
            let dst = &mut buf.whole_mut(ch_idx)[..len];
            dst.copy_from_slice(&ch_data[..len]);
        }
        buf
    }

    /// Number of channels.
    pub fn channels(&self) -> u16 {
        self.num_channels
    }

    /// Number of samples per channel.
    pub fn samples(&self) -> u16 {
        self.num_samples
    }

    /// Change the number of valid samples per channel (clamped to [`DEFAULT_BLOCK_SIZE`]), keeping
    /// the storage. Used by the renderer to size its internal scratch buffers to the block it is
    /// asked to render, so a short block is processed as a short block (not zero-padded to 256).
    /// Never allocates.
    pub fn set_samples(&mut self, num_samples: u16) {
        self.num_samples = num_samples.min(DEFAULT_BLOCK_SIZE as u16);
    }

    /// Get a reference to a channel's sample data. Panics for a channel the buffer does not have.
    pub fn channel(&self, channel: u16) -> &[f32] {
        let start = usize::from(channel) * DEFAULT_BLOCK_SIZE;
        &self.data[start..start + DEFAULT_BLOCK_SIZE][..usize::from(self.num_samples)]
    }

    /// Get a mutable reference to a channel's sample data. Panics for a channel the buffer does
    /// not have.
    pub fn channel_mut(&mut self, channel: u16) -> &mut [f32] {
        let n = usize::from(self.num_samples);
        &mut self.whole_mut(usize::from(channel))[..n]
    }

    /// All the storage of a channel, past the valid samples too.
    fn whole_mut(&mut self, channel: usize) -> &mut [f32] {
        let start = channel * DEFAULT_BLOCK_SIZE;
        &mut self.data[start..start + DEFAULT_BLOCK_SIZE]
    }

    /// Mutable access to channels 0 and 1 at once (stereo output buses).
    ///
    /// A channel the buffer does not have comes back as an empty slice.
    pub fn stereo_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        let n = usize::from(self.num_samples);
        let (a, b) = self
            .data
            .split_at_mut(DEFAULT_BLOCK_SIZE.min(self.data.len()));
        let l = if a.is_empty() { a } else { &mut a[..n] };
        let r = if b.is_empty() { b } else { &mut b[..n] };
        (l, r)
    }

    /// Get sample at (channel, sample).
    pub fn get(&self, channel: u16, sample: u16) -> f32 {
        debug_assert!(usize::from(sample) < DEFAULT_BLOCK_SIZE);
        self.data[usize::from(channel) * DEFAULT_BLOCK_SIZE + usize::from(sample)]
    }

    /// Set sample at (channel, sample).
    pub fn set(&mut self, channel: u16, sample: u16, value: f32) {
        debug_assert!(usize::from(sample) < DEFAULT_BLOCK_SIZE);
        self.data[usize::from(channel) * DEFAULT_BLOCK_SIZE + usize::from(sample)] = value;
    }

    /// Copy all samples from another buffer (must match dimensions).
    pub fn copy_from(&mut self, other: &AudioBuffer) {
        debug_assert_eq!(self.num_channels, other.num_channels);
        debug_assert_eq!(self.num_samples, other.num_samples);
        for ch in 0..self.num_channels.min(other.num_channels) {
            let n = self.num_samples.min(other.num_samples) as usize;
            self.channel_mut(ch)[..n].copy_from_slice(&other.channel(ch)[..n]);
        }
    }

    /// Zero all samples.
    pub fn clear(&mut self) {
        for ch in 0..self.num_channels {
            self.channel_mut(ch).fill(0.0);
        }
    }

    /// Add samples from another buffer (in-place mixing).
    pub fn add_from(&mut self, other: &AudioBuffer) {
        debug_assert_eq!(self.num_channels, other.num_channels);
        debug_assert_eq!(self.num_samples, other.num_samples);
        for ch in 0..self.num_channels.min(other.num_channels) {
            for (out, sample) in self.channel_mut(ch).iter_mut().zip(other.channel(ch)) {
                *out += sample;
            }
        }
    }

    /// Multiply every sample by a scalar gain.
    pub fn apply_gain(&mut self, gain: f32) {
        for ch in 0..self.num_channels {
            for sample in self.channel_mut(ch) {
                *sample *= gain;
            }
        }
    }

    /// Return the RMS level across all channels (for metering).
    pub fn rms(&self) -> f32 {
        let mut sum_sq = 0.0_f64;
        let mut count = 0_u64;
        for ch in 0..self.num_channels {
            for &sample in self.channel(ch) {
                let v = sample as f64;
                sum_sq += v * v;
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        (sum_sq / count as f64).sqrt() as f32
    }

    /// Return the peak level across all channels (for metering/limiting).
    pub fn peak(&self) -> f32 {
        let mut peak_val = 0.0_f32;
        for ch in 0..self.num_channels {
            for sample in self.channel(ch) {
                let v = sample.abs();
                if v > peak_val {
                    peak_val = v;
                }
            }
        }
        peak_val
    }
}

impl fmt::Debug for AudioBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioBuffer")
            .field("num_channels", &self.num_channels)
            .field("num_samples", &self.num_samples)
            .field("rms", &self.rms())
            .field("peak", &self.peak())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_buffer_holds_no_more_than_its_channels() {
        for channels in [1, 2, 64] {
            let buffer = AudioBuffer::new(channels, 32);
            assert_eq!(
                buffer.data.len(),
                usize::from(channels) * DEFAULT_BLOCK_SIZE
            );
        }
        let most = AudioBuffer::new(u16::MAX, u16::MAX);
        assert_eq!(usize::from(most.channels()), MAX_AUDIO_CHANNELS);
        assert_eq!(usize::from(most.samples()), DEFAULT_BLOCK_SIZE);
    }

    #[test]
    fn every_one_of_sixty_four_channels_is_its_own() {
        let mut buffer = AudioBuffer::new(64, DEFAULT_BLOCK_SIZE as u16);
        for channel in 0..64 {
            buffer.channel_mut(channel).fill(f32::from(channel));
        }
        for channel in 0..64 {
            assert!(
                buffer
                    .channel(channel)
                    .iter()
                    .all(|&s| s == f32::from(channel))
            );
        }
    }

    #[test]
    fn a_mono_buffer_has_no_right_channel() {
        let mut mono = AudioBuffer::new(1, 16);
        let (left, right) = mono.stereo_mut();
        assert_eq!((left.len(), right.len()), (16, 0));
        let mut none = AudioBuffer::new(0, 16);
        let (left, right) = none.stereo_mut();
        assert_eq!((left.len(), right.len()), (0, 0));
    }
}
