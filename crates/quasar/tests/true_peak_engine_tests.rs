//! #147 at engine level: the true-peak option of the output safety stage and its reported latency.

use quasar_audio::quasar_backends::hw_stub::HardwareAcceleratorStub;
use quasar_audio::quasar_core::hybrid::HybridSamplingStrategy;
use quasar_audio::quasar_core::scene::Movability;
use quasar_audio::quasar_core::scene_output::{
    ChannelPull, ListenerConfig, ListenerId, PhysicalOutputLayout, SceneOutputConfig, SourceConfig,
};
use quasar_audio::quasar_dsp::audio_buffer::AudioBuffer;
use quasar_audio::quasar_dsp::limiter::OutputSafetyConfig;
use quasar_audio::SpatialAudioEngine;

const SR: f32 = 48_000.0;

fn engine() -> SpatialAudioEngine {
    let mut e = SpatialAudioEngine::new(0, SR, 15.0);
    e.set_backend(Box::new(HardwareAcceleratorStub::new()));
    e.set_strategy(HybridSamplingStrategy::RealTimeOnly);
    e.debug_audio_stage = 2;
    let s = e.load_source(SourceConfig { path: "s.wav".into(), channels: 1 }).expect("source");
    let o = e.add_scene_output(SceneOutputConfig::new([0.0, 0.0, -1.0], Movability::Static));
    e.connect_pull(o, ChannelPull::new(s, 0, 12.0));
    e.add_listener(ListenerConfig { position: [0.0; 3], heading: [0.0, 0.0, -1.0], physical_layout: PhysicalOutputLayout::Stereo });
    e.update_scene_spatial();
    e
}

fn render_fs4(e: &mut SpatialAudioEngine, blocks: usize) -> Vec<f32> {
    let mut left = Vec::new();
    let mut n = 0usize;
    for _ in 0..blocks {
        let mut inp = AudioBuffer::new(1, 256);
        for i in 0..256 {
            inp.set(0, i as u16, (std::f64::consts::SQRT_2 * (std::f64::consts::FRAC_PI_2 * (n + i) as f64 + std::f64::consts::FRAC_PI_4).sin()) as f32);
        }
        n += 256;
        let mut out = [AudioBuffer::new(2, 256)];
        e.process_audio_scene(&[&inp], &mut out);
        left.extend_from_slice(out[0].channel(0));
    }
    left
}

/// Brute-force 16x true peak over sample indices `[from, to)`: 1024-tap Kaiser (beta 10) sinc, f64.
fn reference_true_peak(x: &[f32], from: usize, to: usize) -> f64 {
    fn i0(x: f64) -> f64 {
        let (mut sum, mut term) = (1.0, 1.0);
        for k in 1..80 {
            term *= x * x / 4.0 / (k as f64 * k as f64);
            sum += term;
        }
        sum
    }
    const HALF: i64 = 512;
    let norm = i0(10.0);
    let mut table = vec![0.0f64; 16 * 2 * HALF as usize];
    for p in 0..16 {
        for (j, k) in (-HALF + 1..=HALF).enumerate() {
            let d = p as f64 / 16.0 - k as f64;
            let r = d / HALF as f64;
            let w = i0(10.0 * (1.0 - r * r).max(0.0).sqrt()) / norm;
            let s = if d.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
            table[p * 2 * HALF as usize + j] = s * w;
        }
    }
    let mut peak = 0.0f64;
    for n in from..to {
        for p in 0..16 {
            let row = &table[p * 2 * HALF as usize..(p + 1) * 2 * HALF as usize];
            let mut acc = 0.0;
            for (j, k) in (-HALF + 1..=HALF).enumerate() {
                let idx = n as i64 + k;
                if idx >= 0 && (idx as usize) < x.len() {
                    acc += x[idx as usize] as f64 * row[j];
                }
            }
            peak = peak.max(acc.abs());
        }
    }
    peak
}

#[test]
fn true_peak_option_reports_its_latency_and_holds_the_ceiling() {
    let ceiling = 10f32.powf(-1.0 / 20.0);
    let mut sp = engine();
    let mut tp = engine();
    let cfg = OutputSafetyConfig { true_peak: true, lookahead_ms: 1.0, ..OutputSafetyConfig::default() };
    tp.set_output_safety(ListenerId(0), cfg);
    assert_eq!(sp.output_latency_samples(ListenerId(0)), 0);
    assert_eq!(tp.output_latency_samples(ListenerId(0)), 48 + 7);
    let (a, b) = (render_fs4(&mut sp, 60), render_fs4(&mut tp, 60));
    let (peak_sp, peak_tp) = (reference_true_peak(&a, 8000, 8200) as f32, reference_true_peak(&b, 8000, 8200) as f32);
    eprintln!("engine, fs/4 +12 dB: sample-peak limiter true peak {peak_sp:.4}, true-peak limiter {peak_tp:.4}, ceiling {ceiling:.4}");
    assert!(peak_sp > ceiling * 1.2, "the sample-peak mode lets an inter-sample peak through");
    assert!(peak_tp <= ceiling, "true-peak mode: {peak_tp} vs {ceiling}");
}
