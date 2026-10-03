//! #87 at engine level: the selectable DBAP panner.

mod common;

use common::count_allocs;
use quasar_audio::quasar_backends::hw_stub::HardwareAcceleratorStub;
use quasar_audio::quasar_core::hybrid::HybridSamplingStrategy;
use quasar_audio::quasar_core::scene::Movability;
use quasar_audio::quasar_core::scene_output::{
    ChannelPull, ListenerConfig, ListenerId, PhysicalOutputLayout, SceneOutputConfig, SourceConfig,
};
use quasar_audio::quasar_dsp::audio_buffer::AudioBuffer;
use quasar_audio::quasar_dsp::dbap::{DbapConfig, DbapError, DbapPanner};
use quasar_audio::{PannerKind, SpatialAudioEngine};

const SR: f32 = 48_000.0;
const BLOCK: usize = 256;

/// Irregular 5-speaker array in the listener frame (metres, forward = -Z).
fn custom() -> Vec<[f32; 3]> {
    vec![[-2.0, 0.0, -2.6], [2.4, 0.0, -2.2], [-3.1, 0.0, 0.5], [2.9, 0.0, 1.2], [0.2, 0.0, 3.0]]
}

fn engine(layout: PhysicalOutputLayout, src: [f32; 3]) -> SpatialAudioEngine {
    let mut e = SpatialAudioEngine::new(0, SR, 15.0);
    e.set_backend(Box::new(HardwareAcceleratorStub::new()));
    e.set_strategy(HybridSamplingStrategy::RealTimeOnly);
    e.debug_audio_stage = 2;
    let s = e.load_source(SourceConfig { path: "s.wav".into(), channels: 1 }).expect("source");
    let o = e.add_scene_output(SceneOutputConfig::new(src, Movability::Static));
    e.connect_pull(o, ChannelPull::new(s, 0, 0.0));
    e.add_listener(ListenerConfig { position: [0.0; 3], heading: [0.0, 0.0, -1.0], physical_layout: layout });
    e.update_scene_spatial();
    e
}

fn run(e: &mut SpatialAudioEngine, ch: usize, blocks: usize, mut hook: impl FnMut(usize, &mut SpatialAudioEngine)) -> Vec<Vec<f32>> {
    let mut cap = vec![Vec::new(); ch];
    let mut ph = 0.0f32;
    for b in 0..blocks {
        hook(b, e);
        let mut inp = AudioBuffer::new(1, BLOCK as u16);
        for i in 0..BLOCK {
            inp.set(0, i as u16, 0.3 * ph.sin());
            ph += std::f32::consts::TAU * 200.0 / SR;
        }
        let mut out = [AudioBuffer::new(ch as u16, BLOCK as u16)];
        e.process_audio_scene(&[&inp], &mut out);
        for c in 0..ch {
            cap[c].extend_from_slice(out[0].channel(c as u16));
        }
    }
    cap
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt() as f32
}

fn tail_rms(c: &[Vec<f32>]) -> Vec<f32> {
    c.iter().map(|x| rms(&x[x.len() - 8 * BLOCK..])).collect()
}

#[test]
fn default_and_explicit_vbap_are_bit_identical() {
    let layout = PhysicalOutputLayout::Custom { positions: custom() };
    let src = [1.0, 0.0, -3.0];
    let mut a = engine(layout.clone(), src);
    let mut b = engine(layout.clone(), src);
    b.set_listener_panner(ListenerId(0), PannerKind::Vbap).unwrap();
    let mut c = engine(layout, src);
    c.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig::default())).unwrap();
    c.set_listener_panner(ListenerId(0), PannerKind::Vbap).unwrap();
    let (ra, rb, rc) = (run(&mut a, 5, 30, |_, _| {}), run(&mut b, 5, 30, |_, _| {}), run(&mut c, 5, 30, |_, _| {}));
    assert_eq!(ra, rb);
    // After DBAP -> VBAP before any block ran the engines are identical from the start.
    assert_eq!(ra, rc);
}

#[test]
fn engine_gains_match_the_dbap_panner_and_power_is_constant() {
    let layout = PhysicalOutputLayout::Custom { positions: custom() };
    let cfg = DbapConfig { rolloff_db: 8.0, blur: 0.15, ..DbapConfig::default() };
    let pan = DbapPanner::new(&custom(), &[], &cfg).unwrap();
    for src in [[0.0, 0.0, -3.0], [2.0, 0.0, -1.0], [-2.5, 0.0, 1.5], [0.4, 1.2, 2.0]] {
        let mut v = engine(layout.clone(), src);
        let mut d = engine(layout.clone(), src);
        d.set_listener_panner(ListenerId(0), PannerKind::Dbap(cfg.clone())).unwrap();
        let (rv, rd) = (tail_rms(&run(&mut v, 5, 40, |_, _| {})), tail_rms(&run(&mut d, 5, 40, |_, _| {})));
        // Direction of the source seen from the listener (listener-space az / el).
        let dist = (src[0] * src[0] + src[1] * src[1] + src[2] * src[2]).sqrt();
        let (az, el) = (src[0].atan2(-src[2]), (src[1] / dist).asin());
        let mut want = [0.0f32; 5];
        pan.gains(az, el, &mut want);
        // Both pannings are constant power: the same total power at the output.
        let (pv, pd): (f32, f32) = (rv.iter().map(|x| x * x).sum(), rd.iter().map(|x| x * x).sum());
        assert!((pd / pv - 1.0).abs() < 0.02, "src {src:?}: DBAP power {pd} vs VBAP {pv}");
        let total = pd.sqrt();
        for c in 0..5 {
            assert!((rd[c] / total - want[c]).abs() < 0.02, "src {src:?} ch {c}: engine {} vs DbapPanner {}", rd[c] / total, want[c]);
        }
    }
}

#[test]
fn lfe_is_excluded_with_dbap() {
    let mut e = engine(PhysicalOutputLayout::Surround51, [1.0, 0.0, -2.0]);
    e.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig { blur: 0.1, ..DbapConfig::default() })).unwrap();
    let r = tail_rms(&run(&mut e, 6, 40, |_, _| {}));
    assert!(r[3] < 1e-6, "LFE slot got {}", r[3]);
    let total: f32 = r.iter().map(|x| x * x).sum();
    assert!(total > 0.0);
}

#[test]
fn invalid_configurations_are_errors_and_change_nothing() {
    let mut e = engine(PhysicalOutputLayout::Custom { positions: custom() }, [0.0, 0.0, -3.0]);
    assert!(matches!(
        e.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig { weights: vec![1.0; 3], ..Default::default() })),
        Err(DbapError::BadWeights { given: 3, expected: 5 })
    ));
    assert!(e.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig { rolloff_db: 99.0, ..Default::default() })).is_err());
    let mut hrtf = engine(PhysicalOutputLayout::Hrtf, [0.0, 0.0, -3.0]);
    assert!(hrtf.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig::default())).is_err());
    let mut plain = engine(PhysicalOutputLayout::Custom { positions: custom() }, [0.0, 0.0, -3.0]);
    assert_eq!(run(&mut e, 5, 12, |_, _| {}), run(&mut plain, 5, 12, |_, _| {}));
}

#[test]
fn switching_the_panner_is_click_free_and_allocation_free() {
    let layout = PhysicalOutputLayout::Custom { positions: custom() };
    let mut e = engine(layout, [1.5, 0.0, -2.0]);
    let c = run(&mut e, 5, 60, |b, e| {
        if b == 20 {
            e.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig { blur: 0.2, ..Default::default() })).unwrap();
        }
        if b == 40 {
            e.set_listener_panner(ListenerId(0), PannerKind::Vbap).unwrap();
        }
    });
    let slope = 0.3 * std::f32::consts::TAU * 200.0 / SR;
    let worst = c.iter().map(|ch| ch.windows(2).skip(2 * BLOCK).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
    eprintln!("max sample jump across both panner switches {worst:.4} (tone slope bound {slope:.4})");
    assert!(worst < slope * 1.2, "click: {worst}");

    // Allocation-free on the audio thread (command applied inside the counted region).
    let mut e = engine(PhysicalOutputLayout::Custom { positions: custom() }, [1.5, 0.0, -2.0]);
    let mut renderer = e.audio_handle();
    let mut ph = 0.0f32;
    let mut inputs = Vec::new();
    for _ in 0..40 {
        let mut b = AudioBuffer::new(1, BLOCK as u16);
        for i in 0..BLOCK {
            b.set(0, i as u16, 0.3 * ph.sin());
            ph += std::f32::consts::TAU * 200.0 / SR;
        }
        inputs.push(b);
    }
    let mut out = [AudioBuffer::new(5, BLOCK as u16)];
    for b in inputs.iter().take(4) {
        renderer.process_audio_scene(&[b], &mut out);
    }
    e.set_listener_panner(ListenerId(0), PannerKind::Dbap(DbapConfig::default())).unwrap();
    let ((), n) = count_allocs(|| {
        for b in inputs.iter() {
            renderer.process_audio_scene(&[b], &mut out);
        }
    });
    assert_eq!(n, 0, "audio thread allocated {n} times with DBAP");
}
