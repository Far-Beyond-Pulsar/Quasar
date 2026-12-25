//! #147: true-peak limiting (4x polyphase detector) and TPDF dither.
//!
//! The reference true peak is computed by brute force: the signal is evaluated at 16x with a
//! 1025-tap Kaiser (beta 10) windowed sinc in f64, which is far more accurate than the 48-tap 4x
//! detector under test. The BS.1770-4 Annex 2 coefficient table is not reproduced; the detector
//! is validated against this reference instead.

use quasar_dsp::audio_buffer::AudioBuffer;
use quasar_dsp::limiter::{
    detector_true_peak, true_peak, true_peak_within, OutputSafety, OutputSafetyConfig,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static G: Counting = Counting;

const SR: f32 = 48_000.0;

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = x * x / 4.0;
    for k in 1..80 {
        term *= q / (k as f64 * k as f64);
        sum += term;
    }
    sum
}

/// Brute-force 16x true peak of `x` over sample indices `[from, to)`: `1024`-tap Kaiser (beta 10)
/// windowed sinc evaluated at 16 fractional positions per sample.
fn reference_true_peak(x: &[f32], from: usize, to: usize) -> f64 {
    use std::sync::OnceLock;
    const HALF: i64 = 512;
    const OS: usize = 16;
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let beta = 10.0;
        let norm = bessel_i0(beta);
        let mut t = vec![0.0; OS * 2 * HALF as usize];
        for p in 0..OS {
            let frac = p as f64 / OS as f64;
            for (j, k) in (-HALF + 1..=HALF).enumerate() {
                let d = frac - k as f64 + 0.0; // evaluation point (n + frac) minus sample (n + k)
                let r = d / HALF as f64;
                let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / norm;
                let s = if d.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
                t[p * 2 * HALF as usize + j] = s * w;
            }
        }
        t
    });
    let mut peak = 0.0f64;
    for n in from..to {
        for p in 0..OS {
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

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-12).log10()
}

fn run(stage: &mut OutputSafety, x: &[f32], block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for chunk in x.chunks(block) {
        let mut b = AudioBuffer::new(1, chunk.len() as u16);
        b.channel_mut(0).copy_from_slice(chunk);
        stage.process(&mut b);
        out.extend_from_slice(b.channel(0));
    }
    out
}

fn tp_cfg(lookahead_ms: f32) -> OutputSafetyConfig {
    OutputSafetyConfig { true_peak: true, lookahead_ms, ..OutputSafetyConfig::default() }
}

#[test]
fn detector_agrees_with_the_brute_force_reference() {
    let (mut worst_under, mut worst_over) = (0.0f64, 0.0f64);
    for &f in &[0.02, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.48] {
        for &ph in &[0.0, 0.7, 1.9, std::f64::consts::FRAC_PI_4, 3.1] {
            // Smooth edges (Hann ramps over 300 samples): a hard start would ring (Gibbs) above 0.9.
            let x: Vec<f32> = (0..1500)
                .map(|i| {
                    let e = (i.min(1499 - i) as f64 / 300.0).min(1.0);
                    let w = 0.5 - 0.5 * (std::f64::consts::PI * e).cos();
                    (0.9 * w * (2.0 * std::f64::consts::PI * f * i as f64 + ph).sin()) as f32
                })
                .collect();
            let est = detector_true_peak(&x) as f64;
            let reference = reference_true_peak(&x, 600, 700);
            // Use the reference only where it is well settled (middle of the signal); the estimate
            // is over the whole signal, so compare against the analytic peak 0.9 as well.
            let d = db(est) - db(reference);
            worst_under = worst_under.min(d);
            worst_over = worst_over.max(d);
            assert!((db(est) - db(0.9)).abs() < 0.25, "f={f} ph={ph}: estimate {est} vs analytic 0.9");
        }
    }
    eprintln!("detector vs reference over sines: worst under-read {worst_under:.3} dB, worst over-read {worst_over:.3} dB");
    assert!(worst_under > -0.25 && worst_over < 0.1);
    assert!(worst_under < -0.01, "sanity: the estimate is not trivially exact");
    // Sample peak of the fs/4 worst case is 3 dB lower than its true peak.
    let x: Vec<f32> = (0..1000).map(|i| (std::f64::consts::SQRT_2 * (std::f64::consts::FRAC_PI_2 * i as f64 + std::f64::consts::FRAC_PI_4).sin()) as f32).collect();
    let sample_peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!((sample_peak - 1.0).abs() < 1e-3);
    let tp = detector_true_peak(&x);
    eprintln!("fs/4 at 45 deg: sample peak {sample_peak:.4}, estimated true peak {tp:.4} (analytic 1.4142)");
    assert!((db(tp as f64) - db(2f64.sqrt())).abs() < 0.15, "tp {tp}");
}

/// Noise, clipped noise (a limiter's worst), something like music, and sines.
fn measurement_corpus() -> Vec<(String, Vec<f32>)> {
    let mut seed = 1u32;
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / 8_388_608.0 - 1.0
    };
    let mut corpus = Vec::new();
    for k in 0..4 {
        corpus.push((format!("noise {k}"), (0..3000).map(|_| 0.5 * noise()).collect()));
    }
    for k in 0..4 {
        let x = (0..3000).map(|_| (3.0 * noise()).clamp(-0.8, 0.8)).collect();
        corpus.push((format!("clipped noise {k}"), x));
    }
    for k in 0..4 {
        let phase = k as f32;
        let x = (0..3000)
            .map(|i| {
                let t = i as f32;
                let tones = 0.3 * (t * 0.031 + phase).sin() + 0.25 * (t * 0.57).sin() + 0.2 * (t * 1.9 + phase).sin();
                (tones + 0.05 * noise()).clamp(-0.55, 0.55)
            })
            .collect();
        corpus.push((format!("music-like {k}"), x));
    }
    for f in [0.02, 0.1, 0.25, 0.3, 0.4, 0.45, 0.48] {
        let x = (0..1500)
            .map(|i| (0.9 * (2.0 * std::f64::consts::PI * f * i as f64 + 0.7).sin()) as f32)
            .collect();
        corpus.push((format!("sine {f}"), x));
    }
    // What the engine puts out: loud material through its limiter.
    let loud: Vec<f32> = (0..7000).map(|i| 1.6 * ((i as f32) * 0.21).sin() + 0.8 * noise()).collect();
    let mut stage = OutputSafety::new(SR, OutputSafetyConfig { lookahead_ms: 1.0, ..OutputSafetyConfig::default() });
    corpus.push(("limiter output".into(), run(&mut stage, &loud, 256)));
    corpus
}

#[test]
fn offline_true_peak_is_within_0_05_db_of_the_reference() {
    for (name, x) in measurement_corpus() {
        let d = db(true_peak(&x) as f64) - db(reference_true_peak(&x, 0, x.len()));
        assert!(d.abs() < 0.05, "{name}: {d:+.3} dB");
    }
}

#[test]
fn a_slice_is_measured_without_its_cuts() {
    for (name, x) in measurement_corpus() {
        let (from, to) = (x.len() / 3, 2 * x.len() / 3);
        let d = db(true_peak_within(&x, from..to) as f64) - db(reference_true_peak(&x, from, to));
        assert!(d.abs() < 0.05, "{name}: {d:+.3} dB");
    }
    // Cut out of its material, a level stretch starts with a step, which overshoots.
    let level = vec![0.869f32; 4000];
    assert!(db(true_peak(&level) as f64) - db(0.869) > 0.5);
    assert!((db(true_peak_within(&level, 1000..3000) as f64) - db(0.869)).abs() < 0.05);
    assert_eq!(true_peak_within(&level, 4000..5000), 0.0);
    assert_eq!(true_peak(&[]), 0.0);
}

#[test]
fn nyquist_region_sines_at_every_phase_hold_the_ceiling() {
    let ceiling_lin = 10f64.powf(-1.0 / 20.0);
    let mut worst = f64::MIN;
    for &f in &[0.1, 0.25, 0.3, 0.4, 0.45, 0.49] {
        for k in 0..16 {
            let ph = k as f64 * std::f64::consts::PI / 16.0;
            let x: Vec<f32> = (0..6000).map(|i| (2.0 * (2.0 * std::f64::consts::PI * f * i as f64 + ph).sin()) as f32).collect();
            let mut st = OutputSafety::new(SR, tp_cfg(1.0));
            let y = run(&mut st, &x, 256);
            let over = db(reference_true_peak(&y, 3000, 3200)) - db(ceiling_lin);
            worst = worst.max(over);
            assert!(over < 0.01, "f={f} phase {k}/16: true peak {over:+.3} dB above the ceiling");
        }
    }
    eprintln!("Sine sweep, 6 frequencies x 16 phases: worst true peak {worst:+.3} dB re ceiling");
}

fn worst_case_signals() -> Vec<(&'static str, Vec<f32>)> {
    let n = 24_000;
    let sine = |f: f64, ph: f64, a: f64| -> Vec<f32> { (0..n).map(|i| (a * (2.0 * std::f64::consts::PI * f * i as f64 + ph).sin()) as f32).collect() };
    let mut v = vec![
        ("fs/4 sine, 45 deg, amp 1.5", sine(0.25, std::f64::consts::FRAC_PI_4, 1.5)),
        ("fs/4 sine, 45 deg, amp 3.0", sine(0.25, std::f64::consts::FRAC_PI_4, 3.0)),
        ("0.45 fs sine, amp 1.4", sine(0.45, 0.3, 1.4)),
        ("0.1 fs sine, amp 2.0", sine(0.1, 0.0, 2.0)),
    ];
    // Crafted inter-sample peak train: + + - - pattern of +-1 (true peak ~ 1.41).
    v.push(("++-- train x 1.2", (0..n).map(|i| if (i / 2) % 2 == 0 { 1.2 } else { -1.2 }).collect()));
    // A burst that appears suddenly (limiter must react before it).
    let mut burst = sine(0.25, std::f64::consts::FRAC_PI_4, 0.1);
    for (i, to) in (12_000..).zip(&mut burst[12_000..12_400]) {
        *to = (1.8 * (2.0 * std::f64::consts::PI * 0.25 * i as f64 + std::f64::consts::FRAC_PI_4).sin()) as f32;
    }
    v.push(("sudden fs/4 burst", burst));
    v
}

#[test]
fn true_peak_mode_holds_the_ceiling_where_sample_peak_mode_does_not() {
    let ceiling_lin = 10f64.powf(-1.0 / 20.0);
    for lookahead_ms in [0.0, 1.0, 3.0] {
        for (name, x) in worst_case_signals() {
            let mut tp = OutputSafety::new(SR, tp_cfg(lookahead_ms));
            let mut sp = OutputSafety::new(SR, OutputSafetyConfig { lookahead_ms, ..OutputSafetyConfig::default() });
            let y_tp = run(&mut tp, &x, 256);
            let y_sp = run(&mut sp, &x, 256);
            let from = 2_000; // skip the start-up
            let (lo, hi) = if name.starts_with("sudden") { (11_800, 12_900) } else { (from + 5_000, from + 5_400) };
            let ref_tp = reference_true_peak(&y_tp, lo, hi);
            let ref_sp = reference_true_peak(&y_sp, lo, hi);
            let over_tp = db(ref_tp) - db(ceiling_lin);
            let over_sp = db(ref_sp) - db(ceiling_lin);
            eprintln!("{name:<28} look-ahead {lookahead_ms} ms: true-peak mode {over_tp:+.3} dB re ceiling, sample-peak mode {over_sp:+.3} dB");
            let sample_peak = y_tp.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
            assert!(sample_peak <= ceiling_lin * 1.0000001, "{name}: sample peak {sample_peak}");
            // 4x oversampling cannot see the last ~0.17 dB at the Nyquist edge; everything here
            // is at or below 0.45 fs, where the bound is far tighter.
            assert!(over_tp < 0.1, "{name}, look-ahead {lookahead_ms} ms: true peak {over_tp:+.3} dB above the ceiling");
            assert!(over_tp > -3.0, "{name}: the limiter must not over-attenuate ({over_tp:+.3} dB)");
            if name.starts_with("fs/4") && lookahead_ms == 1.0 {
                assert!(over_sp > 1.0, "the sample-peak limiter lets this through by {over_sp:+.3} dB (test not vacuous)");
            }
        }
    }
}

#[test]
fn reported_latency_equals_measured_in_true_peak_mode() {
    for (lookahead_ms, expect) in [(0.0, 24 + 7), (1.0, 48 + 7)] {
        let cfg = tp_cfg(lookahead_ms);
        assert_eq!(cfg.latency_samples(SR), expect);
        let mut st = OutputSafety::new(SR, cfg);
        assert_eq!(st.latency_samples(), expect);
        let mut x = vec![0.0f32; 2000];
        x[500] = 0.4;
        let y = run(&mut st, &x, 256);
        let pos = y.iter().position(|&v| v != 0.0).unwrap();
        assert_eq!(pos, 500 + expect, "measured {} vs reported {expect}", pos - 500);
        assert_eq!(y[pos], 0.4, "below the ceiling the audio passes bit-exact");
    }
    // Sample-peak default unchanged.
    assert_eq!(OutputSafetyConfig::default().latency_samples(SR), 0);
}

#[test]
fn quiet_signal_is_bit_exact_in_true_peak_mode() {
    let x: Vec<f32> = (0..5000).map(|i| 0.3 * ((i as f32) * 0.123).sin()).collect();
    let mut st = OutputSafety::new(SR, tp_cfg(0.5));
    let lat = st.latency_samples();
    let y = run(&mut st, &x, 100);
    assert_eq!(&y[lat..], &x[..x.len() - lat]);
}

#[test]
fn dither_is_off_by_default_and_deterministic_when_on() {
    let x: Vec<f32> = (0..4000).map(|i| 0.2 * ((i as f32) * 0.05).sin()).collect();
    let mut off = OutputSafety::new(SR, OutputSafetyConfig::default());
    assert_eq!(run(&mut off, &x, 128), x);
    let c = OutputSafetyConfig { dither_bits: 16, ..OutputSafetyConfig::default() };
    let (mut a, mut b) = (OutputSafety::new(SR, c), OutputSafety::new(SR, c));
    let (ya, yb) = (run(&mut a, &x, 128), run(&mut b, &x, 200));
    assert_eq!(ya, yb, "same seed, same noise whatever the block size");
    assert_ne!(ya, x);
    let mut other = OutputSafety::new(SR, OutputSafetyConfig { dither_seed: 7, ..c });
    assert_ne!(run(&mut other, &x, 128), ya);
}

#[test]
fn dither_level_and_distribution_are_tpdf_at_one_lsb() {
    for bits in [16u8, 24] {
        let lsb = 2f64.powi(1 - bits as i32);
        let silence = vec![0.0f32; 400_000];
        let mut st = OutputSafety::new(SR, OutputSafetyConfig { dither_bits: bits, ..OutputSafetyConfig::default() });
        let y = run(&mut st, &silence, 256);
        let n = y.len() as f64;
        let mean: f64 = y.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var: f64 = y.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let max = y.iter().fold(0.0f64, |m, &v| m.max((v as f64).abs()));
        let inner = y.iter().filter(|&&v| (v as f64).abs() < 0.5 * lsb).count() as f64 / n;
        eprintln!("{bits} bit: mean {:.3e} LSB, rms {:.4} LSB (TPDF theory 0.4082), max {:.4} LSB, P(|d|<0.5 LSB) {inner:.4} (theory 0.75)", mean / lsb, var.sqrt() / lsb, max / lsb);
        assert!(mean.abs() < 0.01 * lsb);
        assert!((var.sqrt() / lsb - (1.0f64 / 6.0).sqrt()).abs() < 0.01, "rms {}", var.sqrt() / lsb);
        assert!(max < lsb, "TPDF is bounded by one LSB, got {}", max / lsb);
        assert!((inner - 0.75).abs() < 0.01);
    }
}

#[test]
fn dither_linearises_quantisation_of_a_sub_lsb_dc() {
    // 16-bit: DC of 0.3 LSB rounds to 0 every time; with TPDF the quantised mean recovers 0.3 LSB.
    let lsb = 2f64.powi(-15);
    let dc = (0.3 * lsb) as f32;
    let x = vec![dc; 200_000];
    let quant = |v: f32| (v as f64 / lsb).round() * lsb;
    let plain: f64 = x.iter().map(|&v| quant(v)).sum::<f64>() / x.len() as f64;
    let mut st = OutputSafety::new(SR, OutputSafetyConfig { dither_bits: 16, ..OutputSafetyConfig::default() });
    let y = run(&mut st, &x, 256);
    let dithered: f64 = y.iter().map(|&v| quant(v)).sum::<f64>() / y.len() as f64;
    eprintln!("quantised mean without dither {:.4} LSB, with TPDF {:.4} LSB (input 0.3 LSB)", plain / lsb, dithered / lsb);
    assert_eq!(plain, 0.0);
    assert!((dithered / lsb - 0.3).abs() < 0.01);
}

#[test]
fn true_peak_and_dither_do_not_allocate() {
    let mut st = OutputSafety::new(SR, OutputSafetyConfig { true_peak: true, lookahead_ms: 1.0, dither_bits: 16, ..OutputSafetyConfig::default() });
    let mut b = AudioBuffer::new(8, 256);
    for c in 0..8u16 {
        for i in 0..256u16 {
            b.set(c, i, 2.0 * ((i as f32 + c as f32) * 0.3).sin());
        }
    }
    st.process(&mut b);
    // Made before counting: a buffer allocates when it is made or cloned, `copy_from` does not.
    let mut b2 = b.clone();
    let before = ALLOCS.with(|c| c.get());
    for _ in 0..50 {
        b2.copy_from(&b);
        st.process(&mut b2);
    }
    let after = ALLOCS.with(|c| c.get());
    assert_eq!(after - before, 0);
}
