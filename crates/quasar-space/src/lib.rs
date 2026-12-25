//! How sound reaches a listener through a level: around corners, through
//! doorways, over walls and, weakly, through them.
//!
//! The open space is cut into boxes, [`Tile`] by tile, and a [`Map`] joins
//! them at the openings they share. A [`Search`] goes out from the listener
//! once: straight through every opening it sees, and on from every corner it
//! has to go around. After it, how any sound arrives is read off
//! ([`Search::hear`]), so what it costs does not grow with the sounds.
//!
//! Doors and gates move, and the space is not cut again for them: which
//! openings they shut, and how far, is a [`Shut`]'s to say. One across a
//! corridor needs no frame to shut it.
//!
//! What comes through a wall is as its [`Stuff`] and how thick it is say. One
//! too thin for the boxes to see stands in them as a [`Panel`].
//!
//! A portal is heard through as well: a search of its own goes on where it
//! leads to ([`Beyond`]).
//!
//! What walls throw back of one sound is [`Search::bounces`]'s to say.
//!
//! What the place around the listener does to every sound in it is a
//! [`Place`]'s to say.
//!
//! This is the way of the beam tracers (Funkhouser and others, "A Beam
//! Tracing Approach to Acoustic Modeling for Interactive Virtual
//! Environments", 1998), with sound bending at edges (Tsingos and others,
//! "Modeling Acoustics in Virtual Environments Using the Uniform Theory of
//! Diffraction", 2001). How much a corner takes is the knife edge of radio
//! planning (ITU-R P.526), one after the other (Epstein and Peterson, 1953).
//!
//! Lengths are metres, +Y is up.

mod beyond;
mod bounce;
mod loss;
mod map;
mod place;
mod search;
mod shut;
mod stuff;
mod tile;

pub use beyond::{Beyond, Opening, Passage};
pub use bounce::{Bounce, MOST_BOUNCES};
pub use loss::BANDS;
pub use map::Map;
pub use place::Place;
pub use search::{Arrival, Heard, Search};
pub use shut::{Mover, Shut};
pub use stuff::Stuff;
pub use tile::{COLUMN, COLUMNS, Panel, Solid, TILE, Tile, tile_at};
