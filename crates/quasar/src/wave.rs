//! A block of sound on its way through the mixer.

use quasar_dsp::vbap::ramp_add;

use crate::BLOCK;
use crate::head::SPEAKERS;
use crate::stage::MOST_SPEAKERS;

/// Signals for speakers around: each ear's own of those around the head, or
/// those of a room. As many as the larger needs.
pub(crate) const AROUND: usize = if 2 * SPEAKERS > MOST_SPEAKERS {
    2 * SPEAKERS
} else {
    MOST_SPEAKERS
};
// A bit for each.
const _: () = assert!(AROUND <= u64::BITS as usize);

/// What plays in a block: a left and a right signal as they are heard, and
/// one for each speaker around the listener: of the room, or around the head,
/// which that has yet to colour.
pub(crate) struct Wave {
    pub ears: [[f32; BLOCK]; 2],
    /// The left ear's speakers, then the right ear's; or those of the room.
    around: Box<[[f32; BLOCK]; AROUND]>,
    /// The ones of `around` something was added to, a bit for each. The
    /// others are silent.
    fed: u64,
}

impl Wave {
    pub fn new() -> Self {
        Self {
            ears: [[0.0; BLOCK]; 2],
            around: vec![[0.0; BLOCK]; AROUND]
                .into_boxed_slice()
                .try_into()
                .expect("as many as were made"),
            fed: 0,
        }
    }

    pub fn clear(&mut self) {
        self.ears = [[0.0; BLOCK]; 2];
        for at in bits(self.fed) {
            self.around[at] = [0.0; BLOCK];
        }
        self.fed = 0;
    }

    pub fn around_fed(&self) -> u64 {
        self.fed
    }

    pub fn around(&self, at: usize) -> &[f32; BLOCK] {
        &self.around[at]
    }

    /// The signals of `group` to change in place, four at a time.
    pub fn around_four(&mut self, group: usize) -> &mut [[f32; BLOCK]; 4] {
        let (groups, _) = self.around.as_chunks_mut::<4>();
        self.fed |= 0b1111 << (4 * group);
        &mut groups[group]
    }

    /// Add `samples` to an ear's own signal, from one gain to another.
    pub fn add_ear(&mut self, ear: usize, samples: &[f32; BLOCK], [from, to]: [f32; 2]) {
        if [from, to] != [0.0; 2] {
            ramp_add(&mut self.ears[ear], samples, from, to);
        }
    }

    /// Add `samples` to the signal `at`, from one gain to another.
    pub fn add_around(&mut self, at: usize, samples: &[f32; BLOCK], (from, to): (f32, f32)) {
        self.fed |= 1 << at;
        ramp_add(&mut self.around[at], samples, from, to);
    }

    /// Add `samples` to the signal `at`, each at its own gain.
    pub fn add_through(&mut self, at: usize, samples: &[f32; BLOCK], gains: &[f32; BLOCK]) {
        self.fed |= 1 << at;
        let all = self.around[at].iter_mut().zip(samples).zip(gains);
        for ((out, sample), gain) in all {
            *out += sample * gain;
        }
    }

    /// Go from one level to another.
    pub fn ramp(&mut self, from: f32, to: f32) {
        for ear in &mut self.ears {
            ramp(ear, from, to);
        }
        for at in bits(self.fed) {
            ramp(&mut self.around[at], from, to);
        }
    }
}

/// Take a block from one level to another.
pub(crate) fn ramp(block: &mut [f32], from: f32, to: f32) {
    let slope = (to - from) / BLOCK as f32;
    for (i, sample) in block.iter_mut().enumerate() {
        *sample *= from + slope * i as f32;
    }
}

/// The places of the bits that are set.
pub(crate) fn bits(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let at = (set != 0).then(|| set.trailing_zeros() as usize)?;
        set &= set - 1;
        Some(at)
    })
}
