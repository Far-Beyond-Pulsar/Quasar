//! Sound that is made as it is heard: another player's voice, a synthesiser.

use crate::BLOCK;

/// One channel of sound with no length, whose samples are asked for when they
/// are played. It is played at its own speed, whatever a voice's pitch: there
/// is nothing further on in it to go faster through. It ends when its voice is
/// stopped.
///
/// It is called on the mixer's thread, and must not allocate, lock or wait.
pub trait Live: Send {
    /// Make the next samples, at [`RATE`](crate::RATE).
    fn fill(&mut self, out: &mut [f32]);

    /// Nobody hears the next `frames` samples.
    fn pass(&mut self, frames: usize);
}

/// A live sound and the block of it that is heard.
pub struct Playing {
    source: Box<dyn Live>,
    pub(crate) block: [f32; BLOCK],
}

impl Playing {
    pub(crate) fn new(source: Box<dyn Live>) -> Self {
        Self {
            source,
            block: [0.0; BLOCK],
        }
    }

    pub(crate) fn fill(&mut self) {
        self.source.fill(&mut self.block);
    }

    pub(crate) fn pass(&mut self) {
        self.source.pass(BLOCK);
    }
}
