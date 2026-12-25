//! What walls are made of: how much of a sound gets through them, how much
//! they take each time one meets them, and how much of the rest they scatter.
//!
//! A panel takes 6 dB more each time it is twice as heavy or the sound twice
//! as high, and less from the pitch on at which it rings of itself: the mass
//! law with Cremer's and Sharp's coincidence (Bies and Hansen, "Engineering
//! Noise Control", 7.2). The losses below are that, rounded, for the density
//! and stiffness of each at a thickness it is built in; from there any other
//! thickness is the mass law alone. What a wall takes of the sound in a room
//! is from the tables of builders (Vorländer, "Auralization", 2008, annex).
//!
//! A rough wall is no mirror: a share of what it throws back goes every which
//! way (the scattering coefficient of ISO 17497-1, more at high pitch, where
//! the waves are no longer than the wall is uneven). Only the rest makes a
//! bounce ([`Search::bounces`](crate::Search::bounces)). What is scattered is
//! not lost: it stays in the place, whose reverberation
//! ([`Place`](crate::Place)) counts all that walls do not take. The values are
//! estimates in the range that room simulators are given.

/// What something solid is made of, as sound meets it. Every value is by band
/// ([`BANDS`](crate::BANDS)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stuff {
    /// Decibels that so many metres of it take.
    pub loss: [f32; 3],
    pub metres: f32,
    /// Share of a sound that it takes and does not throw back.
    pub taken: [f32; 3],
    /// Share of what it throws back that goes every which way, not as from a
    /// mirror: 0 for a smooth wall, 1 for one that only scatters.
    pub scattered: [f32; 3],
}

const fn stuff(metres: f32, loss: [f32; 3], taken: [f32; 3], scattered: [f32; 3]) -> Stuff {
    Stuff {
        loss,
        metres,
        taken,
        scattered,
    }
}

impl Stuff {
    /// Nobody said what: between a brick wall and a light partition, with
    /// some furniture before it.
    pub const UNKNOWN: Self = stuff(
        0.15,
        [32.0, 44.0, 56.0],
        [0.10, 0.13, 0.18],
        [0.10, 0.20, 0.30],
    );
    pub const CONCRETE: Self = stuff(
        0.15,
        [40.0, 58.0, 76.0],
        [0.01, 0.02, 0.05],
        [0.05, 0.07, 0.10],
    );
    pub const STONE: Self = stuff(
        0.15,
        [42.0, 60.0, 78.0],
        [0.02, 0.04, 0.05],
        [0.10, 0.20, 0.30],
    );
    /// How much the ground takes is an estimate, here and below.
    pub const EARTH: Self = stuff(
        0.15,
        [49.0, 61.0, 73.0],
        [0.25, 0.50, 0.60],
        [0.15, 0.30, 0.50],
    );
    pub const SAND: Self = stuff(
        0.15,
        [49.0, 61.0, 73.0],
        [0.30, 0.50, 0.60],
        [0.10, 0.25, 0.40],
    );
    pub const GRASS: Self = stuff(
        0.15,
        [49.0, 61.0, 73.0],
        [0.25, 0.60, 0.70],
        [0.20, 0.40, 0.60],
    );
    pub const WOOD: Self = stuff(
        0.04,
        [30.0, 31.0, 49.0],
        [0.12, 0.09, 0.07],
        [0.05, 0.07, 0.10],
    );
    /// Steel. What it takes is an estimate.
    pub const METAL: Self = stuff(
        0.0015,
        [23.0, 35.0, 47.0],
        [0.04, 0.03, 0.03],
        [0.03, 0.05, 0.07],
    );
    pub const GLASS: Self = stuff(
        0.006,
        [25.0, 37.0, 38.0],
        [0.05, 0.03, 0.03],
        [0.02, 0.03, 0.05],
    );
    pub const PLASTIC: Self = stuff(
        0.006,
        [19.0, 31.0, 43.0],
        [0.03, 0.03, 0.02],
        [0.03, 0.05, 0.07],
    );
    pub const RUBBER: Self = stuff(
        0.01,
        [23.0, 35.0, 47.0],
        [0.04, 0.12, 0.10],
        [0.03, 0.05, 0.07],
    );
    /// What it takes is that of tiles.
    pub const ICE: Self = stuff(
        0.1,
        [27.0, 45.0, 63.0],
        [0.01, 0.02, 0.02],
        [0.02, 0.03, 0.05],
    );
    /// A curtain. Air goes through it: the losses are an estimate.
    pub const CLOTH: Self = stuff(
        0.01,
        [1.0, 3.0, 6.0],
        [0.45, 0.56, 0.71],
        [0.10, 0.20, 0.30],
    );
    /// A crowd.
    pub const FLESH: Self = stuff(
        0.2,
        [48.0, 60.0, 72.0],
        [0.46, 0.95, 0.95],
        [0.40, 0.60, 0.70],
    );

    pub const ASPHALT: Self = stuff(
        0.15,
        [40.0, 58.0, 76.0],
        [0.02, 0.03, 0.05],
        [0.05, 0.10, 0.20],
    );
    /// Loose. What it lets through is an estimate, as that of the next two.
    pub const GRAVEL: Self = stuff(
        0.15,
        [47.0, 59.0, 71.0],
        [0.60, 0.70, 0.80],
        [0.25, 0.50, 0.70],
    );
    /// What it takes is an estimate: its pores are full of water.
    pub const MUD: Self = stuff(
        0.15,
        [49.0, 61.0, 73.0],
        [0.05, 0.10, 0.15],
        [0.05, 0.10, 0.20],
    );
    pub const SNOW: Self = stuff(
        0.15,
        [34.0, 46.0, 58.0],
        [0.75, 0.95, 0.95],
        [0.10, 0.25, 0.40],
    );

    /// Share of a sound's energy that it throws back as a mirror does, by
    /// band: what it neither takes nor scatters.
    pub fn mirrored(&self) -> [f32; 3] {
        [0, 1, 2].map(|band| {
            let thrown = 1.0 - self.taken[band].clamp(0.0, 1.0);
            thrown * (1.0 - self.scattered[band].clamp(0.0, 1.0))
        })
    }

    /// Decibels that `metres` of it take.
    pub fn through(&self, metres: f32) -> [f32; 3] {
        let mut between = Between::default();
        between.add(self, metres);
        between.loss()
    }

    /// How heavy a metre of it is to each band, against the air.
    pub(crate) fn weight(&self) -> [f32; 3] {
        self.loss
            .map(|loss| (10f32.powf(loss / 10.0) - 1.0).max(0.0).sqrt() / self.metres)
    }
}

/// All that is solid on a straight line. What it weighs adds up, whatever it
/// is made of.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Between([f32; 3]);

impl Between {
    pub fn add(&mut self, stuff: &Stuff, metres: f32) {
        self.add_weight(&stuff.weight(), metres);
    }

    /// `metres` of what weighs so much each ([`Stuff::weight`]).
    pub fn add_weight(&mut self, weight: &[f32; 3], metres: f32) {
        self.0 = [0, 1, 2].map(|band| self.0[band] + weight[band] * metres);
    }

    /// Whether nothing is in between.
    pub fn is_clear(&self) -> bool {
        self.0 == [0.0; 3]
    }

    pub fn loss(&self) -> [f32; 3] {
        self.0.map(|weight| 10.0 * (1.0 + weight * weight).log10())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: [f32; 3], b: [f32; 3]) {
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 0.05), "{a:?}, {b:?}");
    }

    #[test]
    fn a_wall_takes_what_its_weight_says() {
        near(Stuff::UNKNOWN.through(0.0), [0.0; 3]);
        near(Stuff::UNKNOWN.through(0.15), [32.0, 44.0, 56.0]);
        // Twice as thick is 6 dB more.
        near(Stuff::UNKNOWN.through(0.3), [38.0, 50.0, 62.0]);
        near(Stuff::GLASS.through(0.006), Stuff::GLASS.loss);
    }

    #[test]
    fn walls_as_they_are_built_come_in_order() {
        let curtain = Stuff::CLOTH.through(0.01);
        let window = Stuff::GLASS.through(0.004);
        let wall = Stuff::CONCRETE.through(0.2);
        for band in 0..3 {
            assert!(curtain[band] + 10.0 < window[band]);
            assert!(window[band] + 15.0 < wall[band]);
        }
    }

    #[test]
    fn what_is_thrown_back_splits_as_the_wall_scatters() {
        let smooth = Stuff {
            scattered: [0.0; 3],
            ..Stuff::CONCRETE
        };
        near(smooth.mirrored(), smooth.taken.map(|taken| 1.0 - taken));
        let rough = Stuff {
            scattered: [0.25, 0.5, 1.0],
            ..smooth
        };
        let (mirrored, all) = (rough.mirrored(), smooth.mirrored());
        for band in 0..3 {
            let scattered = all[band] - mirrored[band];
            assert!((scattered / all[band] - rough.scattered[band]).abs() < 1e-6);
        }
    }

    #[test]
    fn two_walls_take_more_than_either() {
        let mut both = Between::default();
        assert!(both.is_clear());
        both.add(&Stuff::GLASS, 0.006);
        both.add(&Stuff::WOOD, 0.04);
        let (glass, wood) = (Stuff::GLASS.loss, Stuff::WOOD.loss);
        for (band, both) in both.loss().into_iter().enumerate() {
            let most = glass[band].max(wood[band]);
            assert!(both > most && both < most + 6.1);
        }
    }
}
