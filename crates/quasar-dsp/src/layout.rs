//! The speaker layouts sound is panned over.

use crate::vbap::VbapPanner;

/// Speaker layout for VBAP panning.
#[derive(Clone, Debug)]
pub enum SpeakerLayout {
    Stereo,
    Surround51,
    Surround714,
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
const SURROUND714_POSITIONS: [[f32; 3]; 8] = [
    [-0.5, 0.0, -0.866],      // FL (-30°)
    [ 0.5, 0.0, -0.866],      // FR (+30°)
    [ 0.0, 0.0, -1.0],        // C
    [ 0.0, 0.0, -1.0],        // LFE (position unused)
    [-0.5, 0.0, 0.866],       // BL (-150°)
    [ 0.5, 0.0, 0.866],       // BR (+150°)
    [-1.0, 0.0, 0.0],         // SL (-90°)
    [ 1.0, 0.0, 0.0],         // SR (+90°)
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
        SpeakerLayout::Surround714 => SURROUND714_POSITIONS.to_vec(),
        SpeakerLayout::Quad => QUAD_POSITIONS.to_vec(),
        SpeakerLayout::Custom { positions } => positions.clone(),
    }
}

/// Output slots that carry the LFE channel (never receive panned signal).
///
/// Named 5.1 and 7.1 layouts have LFE at index 3; every other layout
/// (including Custom) has none.
pub fn layout_lfe(layout: &SpeakerLayout) -> &'static [usize] {
    match layout {
        SpeakerLayout::Surround51 | SpeakerLayout::Surround714 => &[3],
        _ => &[],
    }
}

/// Build the constant-power VBAP panner for a layout (positions + LFE slots).
/// API thread only (allocates).
pub fn layout_panner(layout: &SpeakerLayout) -> VbapPanner {
    VbapPanner::new(&layout_positions(layout), layout_lfe(layout))
}
