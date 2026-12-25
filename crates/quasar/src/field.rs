//! A voice's ambisonic sound field ([`Voice::ambisonic`](crate::Voice)): its
//! block on the way from the file to the speakers. The signals are AmbiX, as
//! [`quasar_dsp::ambisonics`] has them; [`crate::stage`] decodes them.

use quasar_dsp::ambisonics::{AmbisonicRotator, MAX_CHANNELS, MAX_ORDER, channels};

use crate::BLOCK;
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
    /// The end of each speaker's last block, for the ear that gets it later.
    pub past: Box<[[f32; PAST]; MOST_SPEAKERS]>,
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
            past: Box::new([[0.0; PAST]; MOST_SPEAKERS]),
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
