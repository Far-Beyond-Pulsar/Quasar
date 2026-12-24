//! How loud something sounds to people, by the broadcast standard (ITU-R
//! BS.1770, EBU R 128): the figure platforms ask games for, about -24 LUFS on
//! a television and -18 on a phone.

use ebur128::{Channel, EbuR128, Mode};

use crate::desk::SILENCE_DB;

/// A loudness, in LUFS: 0 is as loud as can be, and 10 less is half as loud.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// Over the last 0.4 seconds.
    pub momentary: f32,
    /// Over the last 3 seconds.
    pub short_term: f32,
    /// Over everything, pauses left out.
    pub whole: f32,
    /// The highest the wave gets between its samples too, in decibels: from
    /// -1 on it may crackle once it was compressed.
    pub true_peak: f32,
}

/// Measures the loudness of what it is given.
pub struct Loudness {
    meter: EbuR128,
    given: Vec<f32>,
}

impl Loudness {
    /// Of sound with 1 or 2 channels. One counts as heard in both ears.
    pub fn new(rate: u32, channels: usize) -> Result<Self, String> {
        let mode = Mode::M | Mode::S | Mode::I | Mode::TRUE_PEAK | Mode::HISTOGRAM;
        let mut meter = EbuR128::new(channels.clamp(1, 2) as u32, rate, mode)
            .map_err(|error| error.to_string())?;
        if channels == 1 {
            meter
                .set_channel(0, Channel::DualMono)
                .map_err(|error| error.to_string())?;
        }
        Ok(Self {
            meter,
            given: Vec::new(),
        })
    }

    /// Take the next frames, each with all its channels.
    pub fn add(&mut self, frames: impl IntoIterator<Item = f32>) {
        self.given.clear();
        self.given.extend(frames);
        let whole =
            self.given.len() / self.meter.channels() as usize * self.meter.channels() as usize;
        // It fails only for half a frame.
        let _ = self.meter.add_frames_f32(&self.given[..whole]);
    }

    pub fn read(&self) -> Reading {
        let level = |level: Result<f64, ebur128::Error>| {
            level.map_or(SILENCE_DB, |level| (level as f32).max(SILENCE_DB))
        };
        let peaks = (0..self.meter.channels()).filter_map(|n| self.meter.true_peak(n).ok());
        Reading {
            momentary: level(self.meter.loudness_momentary()),
            short_term: level(self.meter.loudness_shortterm()),
            whole: level(self.meter.loudness_global()),
            true_peak: crate::desk::decibels(peaks.fold(0.0, f64::max) as f32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RATE;

    /// The standard's own reference: 997 Hz at full scale in one of two
    /// channels is -3.01 LUFS.
    #[test]
    fn it_reads_what_the_standard_says() {
        let sine = |i: u32| (i as f32 * 997.0 / RATE as f32 * std::f32::consts::TAU).sin();
        let mut one_ear = Loudness::new(RATE, 2).unwrap();
        one_ear.add((0..5 * RATE).flat_map(|i| [sine(i), 0.0]));
        let read = one_ear.read();
        for level in [read.momentary, read.short_term, read.whole] {
            assert!((level + 3.01).abs() < 0.05, "{read:?}");
        }
        assert!(read.true_peak.abs() < 0.1, "{read:?}");

        // In both it is twice the power, from a file with one channel too.
        let mut mono = Loudness::new(RATE, 1).unwrap();
        mono.add((0..5 * RATE).map(|i| sine(i) * 0.1));
        assert!((mono.read().whole + 20.0).abs() < 0.05);
    }

    #[test]
    fn silence_is_as_quiet_as_a_level_gets() {
        let mut meter = Loudness::new(RATE, 2).unwrap();
        assert_eq!(meter.read().whole, SILENCE_DB);
        meter.add(vec![0.0; 2 * RATE as usize]);
        let read = meter.read();
        assert_eq!(
            (read.momentary, read.whole, read.true_peak),
            (SILENCE_DB, SILENCE_DB, SILENCE_DB)
        );
    }
}
