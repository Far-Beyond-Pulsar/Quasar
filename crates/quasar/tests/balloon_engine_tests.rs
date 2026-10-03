//! #148 at engine level: a measured balloon replaces the analytic pattern of an emitter.

use quasar_audio::quasar_backends::hw_stub::HardwareAcceleratorStub;
use quasar_audio::quasar_core::balloon::Balloon;
use quasar_audio::quasar_core::emitter_pattern::{EmitterModel, EmitterPattern, EmitterShape, EmitterTrace};
use quasar_audio::quasar_core::hybrid::HybridSamplingStrategy;
use quasar_audio::quasar_core::scene::Movability;
use quasar_audio::quasar_core::scene_output::{
    ChannelPull, ListenerConfig, PhysicalOutputLayout, SceneOutputConfig, SceneOutputId, SourceConfig,
};
use quasar_audio::quasar_dsp::audio_buffer::AudioBuffer;
use quasar_audio::SpatialAudioEngine;
use std::sync::Arc;

const SR: f32 = 48_000.0;
const BLOCK: usize = 256;
/// Per-band depth (dB) of the test balloon at 180 degrees.
const K: [f32; 8] = [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 24.0, 30.0];

fn engine() -> (SpatialAudioEngine, SceneOutputId) {
    let mut e = SpatialAudioEngine::new(0, SR, 15.0);
    e.set_backend(Box::new(HardwareAcceleratorStub::new()));
    e.set_strategy(HybridSamplingStrategy::RealTimeOnly);
    let s = e.load_source(SourceConfig { path: "t.wav".into(), channels: 1 }).expect("source");
    let o = e.add_scene_output(SceneOutputConfig::new([0.0; 3], Movability::Static));
    e.connect_pull(o, ChannelPull::new(s, 0, 0.0));
    e.add_listener(ListenerConfig {
        position: [0.0, 0.0, -4.0],
        heading: [0.0, 0.0, 1.0],
        physical_layout: PhysicalOutputLayout::Stereo,
    });
    e.debug_audio_stage = 2;
    (e, o)
}

/// dB = -K_b (1 - cos az cos el) / 2: 0 on axis, -K/2 at 90 degrees, -K behind.
fn test_balloon() -> Arc<Balloon> {
    Arc::new(
        Balloon::from_fn(10.0, 10.0, |az, el| {
            let c = az.to_radians().cos() * el.to_radians().cos();
            std::array::from_fn(|b| -K[b] * (1.0 - c) * 0.5)
        })
        .unwrap(),
    )
}

fn level(e: &mut SpatialAudioEngine, freq: f32) -> f32 {
    e.update_scene_spatial();
    let mut out = [AudioBuffer::new(2, BLOCK as u16)];
    let mut src = AudioBuffer::new(1, BLOCK as u16);
    let (mut acc, mut n) = (0.0_f64, 0usize);
    for b in 0..60 {
        for i in 0..BLOCK {
            let t = (b * BLOCK + i) as f32;
            src.set(0, i as u16, 0.4 * (std::f32::consts::TAU * freq * t / SR).sin());
        }
        e.process_audio_scene(&[&src], &mut out);
        if b >= 40 {
            for i in 0..BLOCK {
                let v = out[0].channel(0)[i] + out[0].channel(1)[i];
                acc += (v as f64) * (v as f64);
                n += 1;
            }
        }
    }
    ((acc / n as f64).sqrt()) as f32
}

fn db(a: f32, b: f32) -> f32 {
    20.0 * (a / b).log10()
}

/// Emitter orientation such that the listener (emitter -> listener = -Z) is `az` degrees to the
/// side / `el` degrees above the emitter's forward axis.
fn aim(az_deg: f32, el_deg: f32) -> [f32; 3] {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    [az.sin() * el.cos(), el.sin(), -az.cos() * el.cos()]
}

#[test]
fn rotating_the_emitter_rotates_the_balloon_per_band() {
    let balloon = test_balloon();
    // (band centre frequency, band index)
    for &(freq, band) in &[(250.0_f32, 2usize), (1000.0, 4), (4000.0, 6)] {
        let reference = {
            let (mut e, _) = engine();
            level(&mut e, freq)
        };
        // The listener sits at (az, el) from the emitter's forward axis in each case.
        for &(az, el) in &[(0.0_f32, 0.0_f32), (90.0, 0.0), (180.0, 0.0), (0.0, 90.0), (45.0, 30.0)] {
            let (mut e, o) = engine();
            e.set_scene_output_directivity(o, Some(aim(az, el)), 0.0);
            e.set_scene_output_balloon(o, Some(Arc::clone(&balloon)));
            let got = db(level(&mut e, freq), reference);
            let want = -K[band] * (1.0 - az.to_radians().cos() * el.to_radians().cos()) * 0.5;
            eprintln!("{freq:>6} Hz az {az:>5} el {el:>4}: engine {got:+.2} dB, table {want:+.2} dB");
            assert!((got - want).abs() < 0.6, "{freq} Hz az {az} el {el}: {got} dB vs table {want} dB");
        }
    }
}

#[test]
fn balloon_replaces_the_analytic_pattern_and_none_restores_the_default() {
    let (mut plain, _) = engine();
    let base = level(&mut plain, 1000.0);
    // A legacy cardioid-family emitter facing away, then the balloon replaces it.
    let (mut e, o) = engine();
    e.set_scene_output_directivity(o, Some([0.0, 0.0, 1.0]), 1.0);
    let cardioid_rear = db(level(&mut e, 1000.0), base);
    assert!(cardioid_rear < -20.0, "legacy cardioid rear {cardioid_rear}");
    e.set_scene_output_balloon(o, Some(test_balloon()));
    let rear_balloon = db(level(&mut e, 1000.0), base);
    assert!((rear_balloon + K[4]).abs() < 0.6, "balloon rear {rear_balloon} dB vs {} dB", -K[4]);
    // Removing it goes back to the cardioid (the `directivity` argument applies again).
    e.set_scene_output_balloon(o, None);
    let back = db(level(&mut e, 1000.0), base);
    assert!((back - cardioid_rear).abs() < 0.05, "{back} vs {cardioid_rear}");
}

#[test]
fn diffuse_send_and_reflection_directions_use_the_table() {
    let b = test_balloon();
    let p = EmitterPattern::Balloon(Arc::clone(&b));
    assert!((p.diffuse_send_gain() - b.diffuse_send_gain()).abs() < 1e-6);
    assert_eq!(p.diffuse_field_power(), b.diffuse_field_power());
    let m = EmitterModel::new(Some(p.clone()), EmitterShape::Default);
    assert!((m.diffuse_gain - b.diffuse_send_gain()).abs() < 1e-6, "cached send gain is the table's");
    assert!(m.diffuse_gain < 1.0 && m.diffuse_gain > 0.0);
    // A reflection leaving behind the emitter reads the table at 180 degrees (the backends and
    // the engine both go through `EmitterTrace::band_gains`).
    let t = EmitterTrace { pattern: Some(p), forward: [0.0, 0.0, -1.0], shape: EmitterShape::Default };
    let rear = t.band_gains([0.0, 0.0, 1.0]);
    for band in 0..8 {
        let want = 10f32.powf(-K[band] / 20.0);
        assert!((rear.0[band] / want - 1.0).abs() < 0.03, "band {band}: {} vs {want}", rear.0[band]);
    }
}
