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

/// 9.1.6, and four below after those: the eight of 7.1, those above in front
/// and in the back, the wides, those above at the sides, and those below. The
/// ones Windows has a name for are where it says it plays them
/// (`ISpatialAudioClient::GetStaticObjectPosition`), so that a sound between
/// them comes from where it would put one there itself. The wides and the
/// overhead sides are where home cinemas have them.
const SURROUND9164_POSITIONS: [[f32; 3]; 20] = [
    [-0.5, 0.0, -0.866],      // FL (-30°)
    [ 0.5, 0.0, -0.866],      // FR (+30°)
    [ 0.0, 0.0, -1.0],        // C
    [ 0.0, 0.0, -1.0],        // LFE (position unused)
    [-0.5, 0.0, 0.866],       // BL (-150°)
    [ 0.5, 0.0, 0.866],       // BR (+150°)
    [-0.985, 0.0, 0.174],     // SL (-100°)
    [ 0.985, 0.0, 0.174],     // SR (+100°)
    [-0.25, 0.866, -0.433],   // TFL (-30°, 60° up)
    [ 0.25, 0.866, -0.433],   // TFR
    [-0.25, 0.866, 0.433],    // TBL (-150°, 60° up)
    [ 0.25, 0.866, 0.433],    // TBR
    [-0.866, 0.0, -0.5],      // WL (-60°)
    [ 0.866, 0.0, -0.5],      // WR (+60°)
    [-0.277, 0.961, 0.0],     // TML (-90°, 74° up: above, between TFL and TBL)
    [ 0.277, 0.961, 0.0],     // TMR
    [-0.25, -0.866, -0.433],  // BFL (-30°, 60° down)
    [ 0.25, -0.866, -0.433],  // BFR
    [-0.25, -0.866, 0.433],   // BBL (-150°, 60° down)
    [ 0.25, -0.866, 0.433],   // BBR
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
        SpeakerLayout::Surround916 => SURROUND9164_POSITIONS[..16].to_vec(),
        SpeakerLayout::Surround9164 => SURROUND9164_POSITIONS.to_vec(),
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
