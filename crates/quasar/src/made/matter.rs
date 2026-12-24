/// What something is made of, as it sounds when it is struck or walked on.
/// Densities, stiffness and losses are those of engineers' tables (Cremer and
/// Heckl, "Structure-Borne Sound"); how loose ground sounds is by ear and
/// measurements of steps, and no table's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matter {
    /// Kilograms per cubic metre.
    pub density: f32,
    /// Young's modulus, pascals.
    pub stiffness: f32,
    /// The share of its ringing it turns into heat in each radian: how fast a
    /// pitch dies away is this times the pitch.
    pub loss: f32,
    /// Metres it is thick as a floor or a wall.
    pub built: f32,
    /// What comes loose from its surface.
    pub grit: Grit,
}

/// Grains that knock against each other under a foot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grit {
    /// How many a walking foot moves.
    pub grains: f32,
    /// The lowest and highest pitch of a grain, hertz.
    pub hertz: [f32; 2],
    /// Seconds a grain is heard.
    pub seconds: f32,
    /// How loud all of them are together.
    pub level: f32,
}

const fn grit(grains: f32, hertz: [f32; 2], seconds: f32, level: f32) -> Grit {
    Grit {
        grains,
        hertz,
        seconds,
        level,
    }
}

const fn matter(density: f32, stiffness: f32, loss: f32, built: f32, grit: Grit) -> Matter {
    Matter {
        density,
        stiffness,
        loss,
        built,
        grit,
    }
}

/// The dust that is on every hard floor.
const DUST: Grit = grit(45.0, [1200.0, 6000.0], 0.0012, 0.03);

impl Matter {
    /// Nobody said what: something dull, that is neither wood nor stone.
    pub const UNKNOWN: Self = matter(1200.0, 6.0e9, 0.05, 0.08, DUST);
    pub const CONCRETE: Self = matter(2300.0, 2.6e10, 0.02, 0.15, DUST);
    pub const STONE: Self = matter(
        2600.0,
        5.0e10,
        0.01,
        0.1,
        grit(45.0, [1000.0, 5000.0], 0.0014, 0.035),
    );
    pub const WOOD: Self = matter(
        600.0,
        1.1e10,
        0.02,
        0.022,
        grit(30.0, [900.0, 4000.0], 0.0015, 0.045),
    );
    /// Steel, as it is when it is riveted or stands on something: a bell's is
    /// ten times less.
    pub const METAL: Self = matter(
        7800.0,
        2.0e11,
        0.0025,
        0.006,
        grit(30.0, [2000.0, 8000.0], 0.002, 0.035),
    );
    pub const GLASS: Self = matter(
        2500.0,
        7.0e10,
        0.004,
        0.012,
        grit(20.0, [3000.0, 10000.0], 0.002, 0.05),
    );
    pub const PLASTIC: Self = matter(
        1050.0,
        2.5e9,
        0.045,
        0.012,
        grit(20.0, [1000.0, 5000.0], 0.0012, 0.05),
    );
    pub const RUBBER: Self = matter(
        1100.0,
        1.0e7,
        0.2,
        0.02,
        grit(4.0, [600.0, 2500.0], 0.002, 0.012),
    );
    pub const ICE: Self = matter(
        917.0,
        9.0e9,
        0.012,
        0.15,
        grit(20.0, [2500.0, 9000.0], 0.0015, 0.05),
    );
    pub const ASPHALT: Self = matter(
        2300.0,
        5.0e9,
        0.15,
        0.1,
        grit(40.0, [1200.0, 5000.0], 0.0012, 0.05),
    );
    pub const CLOTH: Self = matter(
        250.0,
        1.0e6,
        0.5,
        0.01,
        grit(120.0, [500.0, 2600.0], 0.004, 0.03),
    );
    pub const FLESH: Self = matter(
        1050.0,
        2.0e5,
        0.6,
        0.2,
        grit(20.0, [150.0, 900.0], 0.006, 0.05),
    );

    pub const EARTH: Self = matter(
        1500.0,
        3.0e7,
        0.3,
        0.3,
        grit(110.0, [300.0, 2400.0], 0.0025, 0.13),
    );
    pub const SAND: Self = matter(
        1600.0,
        2.0e7,
        0.5,
        0.3,
        grit(1500.0, [1500.0, 7000.0], 0.001, 0.05),
    );
    pub const GRASS: Self = matter(
        1300.0,
        1.5e7,
        0.5,
        0.3,
        grit(320.0, [1800.0, 7500.0], 0.004, 0.015),
    );
    pub const GRAVEL: Self = matter(
        1700.0,
        8.0e7,
        0.4,
        0.3,
        grit(170.0, [900.0, 5500.0], 0.002, 0.2),
    );
    pub const MUD: Self = matter(
        1700.0,
        3.0e6,
        0.6,
        0.3,
        grit(60.0, [180.0, 1100.0], 0.009, 0.12),
    );
    pub const SNOW: Self = matter(
        300.0,
        5.0e6,
        0.6,
        0.3,
        grit(900.0, [400.0, 3200.0], 0.003, 0.1),
    );

    /// A shoe.
    pub const SOLE: Self = matter(
        1100.0,
        2.5e9,
        0.15,
        0.02,
        grit(0.0, [500.0, 1000.0], 0.001, 0.0),
    );

    /// How fast sound runs along a thin plate of it.
    pub(super) fn speed(&self) -> f32 {
        (self.stiffness / self.density).sqrt()
    }
}
