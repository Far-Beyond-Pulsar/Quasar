//! A short sound, decoded and kept in memory.

/// A decoded sound at [`RATE`](crate::RATE) with all its channels, shared by
/// everything that plays it, looping or not.
///
/// Samples are 16-bit, scaled by the sound's own peak: half the memory of
/// `f32`, and a quiet recording keeps the full 16 bits.
pub struct Clip {
    /// Frame by frame: the sound, and then its [`Seam`].
    samples: Vec<i16>,
    channels: usize,
    frames: usize,
    seam: Seam,
    /// What a sample is multiplied by to be linear amplitude.
    scale: f32,
}

/// What a loop has in place of the sound's first and last frames, where these
/// were resampled with silence around them. Kept after the sound: the end,
/// then the start, as they are heard one after the other.
#[derive(Clone, Copy, Default)]
pub(crate) struct Seam {
    pub end: usize,
    pub start: usize,
}

impl Clip {
    /// One slice per channel, of equal length.
    pub fn new(channels: &[&[f32]]) -> Self {
        Self::with_seam(channels, Seam::default())
    }

    /// `channels` have the frames of `seam` after those of the sound.
    pub(crate) fn with_seam(channels: &[&[f32]], seam: Seam) -> Self {
        let held = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let peak = channels
            .iter()
            .flat_map(|c| c.iter())
            .filter(|s| s.is_finite())
            .fold(0.0f32, |peak, s| peak.max(s.abs()));
        let scale = if peak > 0.0 {
            peak / f32::from(i16::MAX)
        } else {
            1.0
        };
        let samples = (0..held)
            .flat_map(|frame| channels.iter().map(move |c| c[frame]))
            // `as` maps NaN to zero.
            .map(|sample| (sample / scale).round() as i16)
            .collect();
        Self {
            samples,
            channels: channels.len().max(1),
            frames: held - (seam.end + seam.start).min(held),
            seam,
            scale,
        }
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn bytes(&self) -> usize {
        self.samples.len() * size_of::<i16>()
    }

    /// All of one channel.
    pub fn channel(&self, channel: usize) -> Vec<f32> {
        let mut samples = vec![0.0; self.frames];
        self.read(channel, 0, false, &mut samples);
        samples
    }

    /// Where frame `at` of the sound is kept, and how many follow it there.
    fn place(&self, at: usize, looping: bool) -> (usize, usize) {
        let Seam { end, start } = self.seam;
        let last = self.frames - end;
        if !looping {
            (at, self.frames - at)
        } else if at < start {
            (self.frames + end + at, start - at)
        } else if at < last {
            (at, last - at)
        } else {
            (self.frames + at - last, self.frames - at)
        }
    }

    /// Copy one channel's frames from `start` into `out`. A looping read runs
    /// round the sound; otherwise frames outside it are silence.
    pub(crate) fn read(&self, channel: usize, start: i64, looping: bool, out: &mut [f32]) {
        let frames = self.frames as i64;
        if frames == 0 || channel >= self.channels {
            return out.fill(0.0);
        }
        let mut done = 0;
        while done < out.len() {
            let mut at = start + done as i64;
            if looping {
                at = at.rem_euclid(frames);
            }
            let rest = &mut out[done..];
            done += if at < 0 {
                let run = rest.len().min(at.unsigned_abs() as usize);
                rest[..run].fill(0.0);
                run
            } else if at >= frames {
                rest.fill(0.0);
                rest.len()
            } else {
                let (from, run) = self.place(at as usize, looping);
                let run = run.min(rest.len());
                let source = &self.samples[from * self.channels..(from + run) * self.channels];
                let out = &mut rest[..run];
                if self.channels == 1 {
                    for (out, sample) in out.iter_mut().zip(source) {
                        *out = f32::from(*sample) * self.scale;
                    }
                } else {
                    for (out, frame) in out.iter_mut().zip(source.chunks_exact(self.channels)) {
                        *out = f32::from(frame[channel]) * self.scale;
                    }
                }
                run
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(clip: &Clip, start: i64, looping: bool, count: usize) -> Vec<f32> {
        let mut out = vec![9.0; count];
        clip.read(0, start, looping, &mut out);
        out.iter().map(|s| (s * 100.0).round() / 100.0).collect()
    }

    #[test]
    fn a_read_is_silent_outside_the_clip_and_wraps_when_looping() {
        let clip = Clip::new(&[&[0.1, 0.2, 0.3]]);
        assert_eq!(read(&clip, -1, false, 5), [0.0, 0.1, 0.2, 0.3, 0.0]);
        assert_eq!(read(&clip, -1, true, 5), [0.3, 0.1, 0.2, 0.3, 0.1]);
        assert_eq!(read(&clip, 7, true, 2), [0.2, 0.3]);
        assert_eq!(read(&clip, 7, false, 2), [0.0, 0.0]);
    }

    #[test]
    fn a_quiet_sound_keeps_its_detail_and_a_loud_one_its_peak() {
        for peak in [1.0e-4f32, 1.7] {
            let wave: Vec<f32> = (0..100).map(|i| (i as f32 * 0.3).sin() * peak).collect();
            let clip = Clip::new(&[&wave]);
            let mut heard = vec![0.0; 100];
            clip.read(0, 0, false, &mut heard);
            let error = wave
                .iter()
                .zip(&heard)
                .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
            assert!(error < peak * 2.0e-5, "{peak}: {error}");
        }
    }

    #[test]
    fn every_channel_is_read_by_itself_and_one_there_is_not_is_silent() {
        let clip = Clip::new(&[&[0.1, 0.2], &[0.3, 0.4], &[0.5, 0.6]]);
        let mut out = [9.0; 3];
        for (channel, want) in [(1, [0.3, 0.4, 0.3]), (2, [0.5, 0.6, 0.5]), (3, [0.0; 3])] {
            clip.read(channel, 0, true, &mut out);
            assert!(out.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4));
        }
    }

    #[test]
    fn a_loop_goes_through_its_seam_and_a_one_shot_does_not() {
        // Five frames, and what a loop has for the last two and the first.
        let seam = Seam { end: 2, start: 1 };
        let clip = Clip::with_seam(&[&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]], seam);
        assert_eq!(clip.frames(), 5);
        assert_eq!(read(&clip, 0, false, 6), [0.1, 0.2, 0.3, 0.4, 0.5, 0.0]);
        let round = [0.8, 0.2, 0.3, 0.6, 0.7];
        let twice = [round, round].concat();
        assert_eq!(read(&clip, 0, true, 10), twice);
        assert_eq!(read(&clip, -6, true, 4), [0.7, 0.8, 0.2, 0.3]);
    }
}
