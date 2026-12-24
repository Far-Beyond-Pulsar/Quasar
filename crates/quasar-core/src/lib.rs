//! Quasar's types and models that need no signal processing: frequency bands, what the air takes,
//! how level falls with distance, how directional speakers radiate, and the wait-free queue.

pub mod air;
pub mod balloon;
pub mod bands;
pub mod distance;
pub mod emitter_pattern;
pub mod source_directivity;
pub mod spsc;

pub use bands::*;
pub use distance::*;
pub use emitter_pattern::*;
