//! Object audio (`quasar_dsp::object`).

use quasar_dsp::layout::{layout_lfe, layout_panner, layout_positions, SpeakerLayout};
use quasar_dsp::object::{spread_gains, zones, ObjectMetadata, ObjectRenderer};

fn renderer(layout: SpeakerLayout) -> ObjectRenderer {
    ObjectRenderer::new(&layout_positions(&layout), layout_lfe(&layout))
}

fn gains(renderer: &ObjectRenderer, object: &ObjectMetadata) -> Vec<f32> {
    let mut out = vec![0.0; renderer.num_outputs()];
    renderer.gains(object, &mut out);
    out
}

fn power(gains: &[f32]) -> f32 {
    gains.iter().map(|g| g * g).sum()
}

/// How far the energy vector reaches: 1 one speaker, 0 all around.
fn focus(positions: &[[f32; 3]], gains: &[f32]) -> f32 {
    let along = |i: usize| -> f32 { gains.iter().zip(positions).map(|(g, p)| g * g * p[i]).sum() };
    (0..3).map(|i| along(i) * along(i)).sum::<f32>().sqrt() / power(gains)
}

#[test]
fn metadata_round_trips() {
    let object = ObjectMetadata {
        position: [1.5, -0.25, -3.0],
        gain: 0.7,
        spread: 0.3,
        size: 0.5,
        divergence: 0.4,
        divergence_angle: 0.6,
        zones: zones::FRONT | zones::ABOVE,
    };
    let bytes = object.to_bytes();
    assert_eq!(bytes.len(), ObjectMetadata::BYTES);
    assert_eq!(ObjectMetadata::from_bytes(&bytes), Some(object));
    assert_eq!(ObjectMetadata::from_bytes(&bytes[..39]), None);
    let mut other = bytes;
    other[0] = 2;
    assert_eq!(ObjectMetadata::from_bytes(&other), None);
}

#[test]
fn a_point_object_is_what_the_panner_says() {
    let layout = SpeakerLayout::Surround71;
    let panner = layout_panner(&layout);
    let to = [0.6, 0.0, -0.8];
    let mut want = [0.0; 8];
    panner.gains(0.6_f32.atan2(0.8), 0.0, &mut want);
    let object = ObjectMetadata {
        position: to,
        ..ObjectMetadata::default()
    };
    for (got, want) in gains(&renderer(layout), &object).iter().zip(want) {
        assert!((got - want).abs() < 1e-6);
    }
}

#[test]
fn spread_widens_smoothly_at_constant_power() {
    for layout in [
        SpeakerLayout::Stereo,
        SpeakerLayout::Surround51,
        SpeakerLayout::Surround9164,
    ] {
        let panner = layout_panner(&layout);
        let positions = layout_positions(&layout);
        let mut before = vec![0.0; positions.len()];
        spread_gains(&panner, [0.0, 0.0, -1.0], 0.0, &mut before);
        for step in 1..=200 {
            let mut now = vec![0.0; positions.len()];
            spread_gains(&panner, [0.0, 0.0, -1.0], step as f32 / 200.0, &mut now);
            assert!(
                (power(&now) - 1.0).abs() < 1e-4,
                "{layout:?}: {}",
                power(&now)
            );
            for (now, before) in now.iter().zip(&before) {
                let jump = now * now - before * before;
                assert!(jump.abs() < 0.12, "{layout:?} at {step}: {jump}");
            }
            before = now;
        }
    }
}

#[test]
fn spread_goes_from_one_speaker_to_all_around() {
    let layout = SpeakerLayout::Surround9164;
    let positions = layout_positions(&layout);
    let render = renderer(layout);
    // The first one is a point, of focus 1.
    let mut last = 1.1;
    for spread in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let object = ObjectMetadata {
            spread,
            ..ObjectMetadata::default()
        };
        let focus = focus(&positions, &gains(&render, &object));
        assert!(focus < last - 0.05, "at {spread}: {focus} after {last}");
        last = focus;
    }
    assert!(last < 0.25, "all around: {last}");
}

#[test]
fn size_covers_more_the_nearer_it_is() {
    let object = |far: f32, size: f32| ObjectMetadata {
        position: [0.0, 0.0, -far],
        size,
        ..ObjectMetadata::default()
    };
    assert_eq!(object(10.0, 0.0).effective_spread(), 0.0);
    // asin(1/2) is a sixth of a half turn.
    assert!((object(2.0, 1.0).effective_spread() - 1.0 / 6.0).abs() < 1e-5);
    assert!((object(1.0, 1.0).effective_spread() - 0.5).abs() < 1e-5);
    assert!((object(0.5, 1.0).effective_spread() - 0.75).abs() < 1e-5);
    let renderer = renderer(SpeakerLayout::Surround71);
    let near = gains(&renderer, &object(1.1, 1.0));
    let far = gains(&renderer, &object(50.0, 1.0));
    assert!(near[2] < far[2] - 0.1);
    assert!((power(&near) - 1.0).abs() < 1e-4);
}

#[test]
fn divergence_moves_power_to_the_sides() {
    let renderer = renderer(SpeakerLayout::Surround71);
    let object = |divergence| ObjectMetadata {
        divergence,
        divergence_angle: 30.0_f32.to_radians(),
        gain: 0.5,
        ..ObjectMetadata::default()
    };
    // Images at the front left and right speakers, which are at 30 degrees.
    for (divergence, centre, side) in [
        (0.0, 1.0, 0.0),
        (0.5, 1.0 / 3.0, 1.0 / 3.0),
        (1.0, 0.0, 0.5),
    ] {
        let got = gains(&renderer, &object(divergence));
        assert!((got[2] * got[2] - 0.25 * centre).abs() < 1e-3, "{got:?}");
        assert!((got[0] * got[0] - 0.25 * side).abs() < 1e-3, "{got:?}");
        assert!((got[1] * got[1] - 0.25 * side).abs() < 1e-3, "{got:?}");
        assert!((power(&got) - 0.25).abs() < 1e-4);
    }
}

#[test]
fn zones_keep_an_object_out_of_speakers() {
    let renderer = renderer(SpeakerLayout::Surround71);
    let behind = ObjectMetadata {
        position: [0.0, 0.0, 1.0],
        zones: zones::FRONT | zones::SIDE,
        ..ObjectMetadata::default()
    };
    let got = gains(&renderer, &behind);
    // The back pair (slots 4 and 5) is left out; the bass stays silent.
    assert!(got[3] == 0.0 && got[4] == 0.0 && got[5] == 0.0, "{got:?}");
    assert!((power(&got) - 1.0).abs() < 1e-4);
    // No speaker above: it plays from all.
    let nowhere = ObjectMetadata {
        zones: zones::ABOVE,
        ..ObjectMetadata::default()
    };
    assert!((gains(&renderer, &nowhere)[2] - 1.0).abs() < 1e-5);
}
