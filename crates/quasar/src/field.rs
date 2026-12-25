//! A voice's ambisonic sound field ([`Voice::ambisonic`](crate::Voice)): its
//! block on the way from the file to the speakers. The signals are AmbiX, as
//! [`quasar_dsp::ambisonics`] has them; [`crate::stage`] decodes them.

use quasar_dsp::ambisonics::{AmbisonicRotator, MAX_CHANNELS, MAX_ORDER, channels};

use crate::BLOCK;
use crate::head::SPEAKERS;
use crate::stage::{MOST_SPEAKERS, PAST};

/// A matrix that turns nothing.
pub(crate) const AHEAD: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// All its memory is made with it: the mixer allocates nothing.
pub(crate) struct Field {
    pub order: usize,
    rotator: AmbisonicRotator,
    /// The rotation the rotator was last given.
    rotation: [[f32; 3]; 3],
    begun: bool,
    /// The block, one signal for each ambisonic channel.
    pub channels: Vec<[f32; BLOCK]>,
    /// What the block is for each speaker it is decoded to.
    pub speakers: Box<[[f32; BLOCK]; MOST_SPEAKERS]>,
    /// What each speaker around the head keeps from block to block.
    pub ears: Box<[Kept; SPEAKERS]>,
}

/// What a speaker around the head keeps of its last block, for the ears that
/// get it later.
#[derive(Clone, Copy)]
pub(crate) struct Kept {
    /// The end of what was below and above the split.
    pub low: [f32; PAST],
    pub high: [f32; PAST],
    /// The two poles of the split's low-pass.
    pub poles: [f32; 2],
    /// The low-pass of what is turned up at the top.
    pub top: f32,
}

impl Field {
    /// For a sound of `count` channels. `None` unless those are all the
    /// channels of an order from 1 to [`MAX_ORDER`]: 4, 9, 16 and so on.
    pub fn new(count: usize) -> Option<Self> {
        let order = (1..=MAX_ORDER).find(|order| channels(*order) == count)?;
        Some(Self {
            order,
            rotator: AmbisonicRotator::new(order),
            rotation: AHEAD,
            begun: false,
            channels: vec![[0.0; BLOCK]; count],
            speakers: Box::new([[0.0; BLOCK]; MOST_SPEAKERS]),
            ears: Box::new(
                [Kept {
                    low: [0.0; PAST],
                    high: [0.0; PAST],
                    poles: [0.0; 2],
                    top: 0.0,
                }; SPEAKERS],
            ),
        })
    }

    /// Turn the block by `rotation`, going there from that of the last block.
    pub fn turn(&mut self, rotation: [[f32; 3]; 3]) {
        if rotation != self.rotation && rotation.iter().flatten().all(|v| v.is_finite()) {
            self.rotation = rotation;
            self.rotator.set_rotation(rotation);
        }
        if !self.begun {
            // The first block has nothing to come from: a block of nothing
            // takes the rotator there.
            self.rotator.process(&mut []);
            self.begun = true;
        }
        let count = self.channels.len();
        let mut signals = self.channels.iter_mut();
        let mut field: [&mut [f32]; MAX_CHANNELS] = std::array::from_fn(|_| {
            signals
                .next()
                .map_or_else(Default::default, |signal| &mut signal[..])
        });
        self.rotator.process(&mut field[..count]);
    }
}
