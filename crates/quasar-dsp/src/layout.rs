//! The speaker layouts sound is panned over.

use crate::vbap::VbapPanner;

/// Speaker layout for VBAP panning.
#[derive(Clone, Debug)]
pub enum SpeakerLayout {
    Stereo,
    Surround51,
    Surround71,
    /// 7.1, the wides, and six above.
    Surround916,
    /// [`Self::Surround916`] and four below.
    Surround9164,
    Quad,
    Custom { positions: Vec<[f32; 3]> },
}

/// Unit-vector speaker directions for the named layouts (azimuth 0 = -Z,
/// +azimuth toward +X). Slot order follows the WASAPI / SMPTE channel order.
const STEREO_POSITIONS: [[f32; 3]; 2] = [
    [-0.5, 0.0, -0.866], // FL (-30°)
    [ 0.5, 0.0, -0.866], // FR (+30°)
];

/// 5.1: FL FR C LFE BL BR (surrounds at ±110°). LFE (slot 3) is never panned to.
const SURROUND51_POSITIONS: [[f32; 3]; 6] = [
    [-0.5, 0.0, -0.866],      // FL (-30°)
    [ 0.5, 0.0, -0.866],      // FR (+30°)
    [ 0.0, 0.0, -1.0],        // C
    [ 0.0, 0.0, -1.0],        // LFE (position unused)
    [-0.94, 0.0, 0.342],      // BL (-110°)
    [ 0.94, 0.0, 0.342],      // BR (+110°)
];

/// 7.1: FL FR C LFE BL BR SL SR (standard order). LFE (slot 3) is never panned to.
const SURROUND71_POSITIONS: [[f32; 3]; 8] = [
    [-0.5, 0.0, -0.866],      // FL (-30°)
    [ 0.5, 0.0, -0.866],      // FR (+30°)
    [ 0.0, 0.0, -1.0],        // C
    [ 0.0, 0.0, -1.0],        // LFE (position unused)
    [-0.5, 0.0, 0.866],       // BL (-150°)
    [ 0.5, 0.0, 0.866],       // BR (+150°)
    [-1.0, 0.0, 0.0],         // SL (-90°)
    [ 1.0, 0.0, 0.0],         // SR (+90°)
];

/// What 9.1.6 has after the eight of 7.1, and four below after those.
const ABOVE_AND_BELOW: [[f32; 3]; 12] = [
    [-0.5, 0.707, -0.5],      // TFL (-45°, 45° up)
    [ 0.5, 0.707, -0.5],      // TFR
    [-0.5, 0.707, 0.5],       // TBL (-135°, 45° up)
    [ 0.5, 0.707, 0.5],       // TBR
    [-0.866, 0.0, -0.5],      // WL (-60°)
    [ 0.866, 0.0, -0.5],      // WR (+60°)
    [-0.707, 0.707, 0.0],     // TML (-90°, 45° up)
    [ 0.707, 0.707, 0.0],     // TMR
    [-0.5, -0.707, -0.5],     // BFL (-45°, 45° down)
    [ 0.5, -0.707, -0.5],     // BFR
    [-0.5, -0.707, 0.5],      // BBL (-135°, 45° down)
    [ 0.5, -0.707, 0.5],      // BBR
];

const QUAD_POSITIONS: [[f32; 3]; 4] = [
    [-0.707, 0.0, -0.707],   // FL (-45°)
    [ 0.707, 0.0, -0.707],   // FR (+45°)
    [-0.707, 0.0, 0.707],    // BL (-135°)
    [ 0.707, 0.0, 0.707],    // BR (+135°)
];

/// Resolve a speaker layout to explicit speaker directions (unit vectors).
///
/// Named layouts use fixed unit-vector positions; Custom uses the caller's
/// positions. API thread only (allocates).
pub fn layout_positions(layout: &SpeakerLayout) -> Vec<[f32; 3]> {
    match layout {
        SpeakerLayout::Stereo => STEREO_POSITIONS.to_vec(),
        SpeakerLayout::Surround51 => SURROUND51_POSITIONS.to_vec(),
        SpeakerLayout::Surround71 => SURROUND71_POSITIONS.to_vec(),
        SpeakerLayout::Surround916 => [&SURROUND71_POSITIONS[..], &ABOVE_AND_BELOW[..8]].concat(),
        SpeakerLayout::Surround9164 => [&SURROUND71_POSITIONS[..], &ABOVE_AND_BELOW].concat(),
        SpeakerLayout::Quad => QUAD_POSITIONS.to_vec(),
        SpeakerLayout::Custom { positions } => positions.clone(),
    }
}

/// Output slots that carry the LFE channel (never receive panned signal).
///
/// Named layouts from 5.1 on have LFE at index 3; every other layout
/// (including Custom) has none.
pub fn layout_lfe(layout: &SpeakerLayout) -> &'static [usize] {
    match layout {
        SpeakerLayout::Surround51
        | SpeakerLayout::Surround71
        | SpeakerLayout::Surround916
        | SpeakerLayout::Surround9164 => &[3],
        _ => &[],
    }
}

/// Build the constant-power VBAP panner for a layout (positions + LFE slots).
/// API thread only (allocates).
pub fn layout_panner(layout: &SpeakerLayout) -> VbapPanner {
    VbapPanner::new(&layout_positions(layout), layout_lfe(layout))
}
