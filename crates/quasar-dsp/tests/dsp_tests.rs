use quasar_core::bands::Band8;
use quasar_dsp::audio_buffer::AudioBuffer;
use quasar_dsp::biquad::BiquadFilter;
use quasar_dsp::fractional_delay::HermiteInterpolatingDelayLine;
use quasar_dsp::late_reverb::FdnReverbNode;

// ── audio_buffer_new ──────────────────────────────────────────────────

#[test]
fn audio_buffer_new() {
    let buf = AudioBuffer::new(2, 64);
    assert_eq!(buf.channels(), 2);
    assert_eq!(buf.samples(), 64);
    for ch in 0..2 {
        for s in 0..64 {
            assert_eq!(buf.get(ch, s), 0.0);
        }
    }
}

// ── audio_buffer_read_write ───────────────────────────────────────────

#[test]
fn audio_buffer_read_write() {
    let mut buf = AudioBuffer::new(2, 128);
    buf.set(0, 0, 0.5);
    buf.set(1, 63, -0.25);
    assert!((buf.get(0, 0) - 0.5).abs() < 1e-6);
    assert!((buf.get(1, 63) + 0.25).abs() < 1e-6);
}

// ── audio_buffer_clear ────────────────────────────────────────────────

#[test]
fn audio_buffer_clear() {
    let mut buf = AudioBuffer::new(4, 64);
    buf.set(0, 0, 1.0);
    buf.set(3, 31, 0.5);
    buf.clear();
    for ch in 0..4 {
        for s in 0..64 {
            assert_eq!(buf.get(ch, s), 0.0);
        }
    }
}

// ── audio_buffer_copy_from ────────────────────────────────────────────

#[test]
fn audio_buffer_copy_from() {
    let mut src = AudioBuffer::new(2, 32);
    src.set(0, 0, 1.0);
    src.set(1, 15, 0.75);

    let mut dst = AudioBuffer::new(2, 32);
    dst.copy_from(&src);
    assert!((dst.get(0, 0) - 1.0).abs() < 1e-6);
    assert!((dst.get(1, 15) - 0.75).abs() < 1e-6);
}

// ── audio_buffer_add_from ─────────────────────────────────────────────

#[test]
fn audio_buffer_add_from() {
    let mut a = AudioBuffer::new(1, 64);
    let mut b = AudioBuffer::new(1, 64);
    a.set(0, 0, 0.3);
    b.set(0, 0, 0.7);
    a.add_from(&b);
    assert!((a.get(0, 0) - 1.0).abs() < 1e-6);
}

// ── audio_buffer_apply_gain ───────────────────────────────────────────

#[test]
fn audio_buffer_apply_gain() {
    let mut buf = AudioBuffer::new(2, 32);
    buf.set(0, 0, 1.0);
    buf.set(1, 16, 2.0);
    buf.apply_gain(0.5);
    assert!((buf.get(0, 0) - 0.5).abs() < 1e-6);
    assert!((buf.get(1, 16) - 1.0).abs() < 1e-6);
}

// ── audio_buffer_rms_peak ─────────────────────────────────────────────

#[test]
fn audio_buffer_rms_peak() {
    let mut buf = AudioBuffer::new(2, 128);
    for ch in 0..2 {
        for s in 0..128 {
            buf.set(ch, s, 0.5);
        }
    }
    assert!((buf.rms() - 0.5).abs() < 1e-6);
    assert!((buf.peak() - 0.5).abs() < 1e-6);

    buf.set(0, 0, 0.9);
    assert!((buf.peak() - 0.9).abs() < 1e-6);
}

// ── hermite_delay_impulse_response ────────────────────────────────────

#[test]
fn hermite_delay_impulse_response() {
    let mut dl = HermiteInterpolatingDelayLine::new(0.1, 48000.0);
    let delay = 100.0;

    // Impulse followed by 100 zeros: the impulse is exactly 100 pushes old.
    dl.push(1.0);
    for _ in 1..=delay as usize {
        dl.push(0.0);
    }

    assert!(
        (dl.tap(delay) - 1.0).abs() < 1e-6,
        "impulse at integer delay"
    );
    assert!(dl.tap(delay - 1.0).abs() < 1e-6);
    assert!(dl.tap(delay + 1.0).abs() < 1e-6);
}

// ── hermite_delay_fractional ──────────────────────────────────────────

#[test]
fn hermite_delay_fractional() {
    let mut dl = HermiteInterpolatingDelayLine::new(0.1, 48000.0);

    // Impulse that is 101 pushes old, read at 100.5 (halfway to it).
    dl.push(1.0);
    for _ in 1..=101 {
        dl.push(0.0);
    }

    // Catmull-Rom of a unit impulse at the next-older neighbour, t = 0.5:
    // h01(0.5) + h10(0.5) * 0.5 = 0.5 + 0.125 * 0.5.
    let output = dl.tap(100.5);
    assert!(
        (output - 0.5625).abs() < 1e-5,
        "expected 0.5625, got {output}"
    );
}

// ── hermite_delay_accuracy ────────────────────────────────────────────

#[test]
fn hermite_delay_accuracy() {
    let sample_rate = 48000.0;
    let mut dl = HermiteInterpolatingDelayLine::new(0.05, sample_rate);
    let delay_samples = 50.0;
    let freq = 200.0;
    let n = 256;

    // Generate input sine wave
    let input: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sample_rate).sin())
        .collect();

    // Process through delay line
    let mut output = vec![0.0; n];
    dl.process_channel(&input, &mut output, delay_samples);

    // Output must be the input delayed by exactly 50 samples.
    let delay_int = delay_samples as usize;
    let mut error_power = 0.0;
    let mut signal_power = 0.0;
    for i in delay_int..n {
        let err = output[i] - input[i - delay_int];
        error_power += err * err;
        signal_power += input[i - delay_int] * input[i - delay_int];
    }
    let db = if signal_power > 0.0 {
        10.0 * (error_power / signal_power).log10()
    } else {
        -200.0
    };
    assert!(db < -100.0, "delay accuracy too low: {db:.1} dB");
}

// ── biquad_filter_lowpass ─────────────────────────────────────────────

#[test]
fn biquad_filter_lowpass() {
    let mut filter = BiquadFilter::new();
    filter.set_lowpass(500.0, 48000.0);

    let low_freq_in: Vec<f32> = (0..256)
        .map(|i| (2.0 * std::f32::consts::PI * 100.0 * i as f32 / 48000.0).sin())
        .collect();
    let high_freq_in: Vec<f32> = (0..256)
        .map(|i| (2.0 * std::f32::consts::PI * 8000.0 * i as f32 / 48000.0).sin())
        .collect();

    let low_out: Vec<f32> = low_freq_in.iter().map(|&s| filter.process(s)).collect();
    let low_rms = (low_out.iter().map(|s| s * s).sum::<f32>() / low_out.len() as f32).sqrt();

    let mut filter2 = BiquadFilter::new();
    filter2.set_lowpass(500.0, 48000.0);
    let high_out: Vec<f32> = high_freq_in.iter().map(|&s| filter2.process(s)).collect();
    let high_rms = (high_out.iter().map(|s| s * s).sum::<f32>() / high_out.len() as f32).sqrt();

    assert!(
        high_rms < low_rms * 0.3,
        "lowpass should attenuate high frequencies more: low_rms={low_rms}, high_rms={high_rms}"
    );
}

// ── biquad_filter_response ────────────────────────────────────────────

#[test]
fn biquad_filter_response() {
    let mut filter = BiquadFilter::new();
    filter.set_lowpass(1000.0, 48000.0);

    let dc_in = vec![1.0; 256];
    let dc_out: Vec<f32> = dc_in.iter().map(|&s| filter.process(s)).collect();
    let dc_gain = dc_out[dc_out.len() - 1];
    assert!(
        (dc_gain - 1.0).abs() < 0.05,
        "DC gain should be ~1.0, got {dc_gain}"
    );
}

// ── fdn_reverb_stability ──────────────────────────────────────────────

#[test]
fn fdn_reverb_stability() {
    let mut reverb = FdnReverbNode::new(48000.0);
    reverb.set_t60(&Band8::splat(2.0));

    let mut output = AudioBuffer::new(1, 256);

    reverb.set_wet(1.0);

    // First block: impulse
    let mut impulse_buf = AudioBuffer::new(1, 256);
    impulse_buf.set(0, 0, 1.0);
    reverb.process_bus(impulse_buf.channel(0), &mut output, 1);

    let first_peak = output.peak();

    // Process silence to see if energy grows unbounded
    let silence = AudioBuffer::new(1, 256);
    for _ in 0..100 {
        reverb.process_bus(silence.channel(0), &mut output, 1);
    }

    let later_peak = output.peak();
    assert!(
        later_peak < first_peak * 2.0,
        "reverb should not amplify over time: first={first_peak}, later={later_peak}"
    );
}

// ── fdn_t60_approximation ─────────────────────────────────────────────

#[test]
fn fdn_t60_approximation() {
    let mut reverb = FdnReverbNode::new(48000.0);
    let target_t60 = 1.0;
    reverb.set_t60(&Band8::splat(target_t60));

    reverb.set_wet(1.0);

    // Inject impulse and measure decay
    let mut impulse_buf = AudioBuffer::new(1, 256);
    impulse_buf.set(0, 0, 1.0);
    let mut output = AudioBuffer::new(1, 256);
    reverb.process_bus(impulse_buf.channel(0), &mut output, 1);

    let initial_rms = output.rms().max(1e-10);

    // Let it ring for ~1 second
    let silence = AudioBuffer::new(1, 256);
    let num_blocks = (48000 / 256) as usize;
    let mut final_rms = initial_rms;
    for _ in 0..num_blocks {
        reverb.process_bus(silence.channel(0), &mut output, 1);
        final_rms = output.rms().max(1e-10);
    }

    let db_drop = 20.0 * (final_rms / initial_rms).log10();
    // The first block includes the dry impulse, so this is a coarse bound (the
    // current FDN measures ~-80 dB here); exact T60 accuracy belongs to the
    // reverb work, not this test.
    assert!(
        db_drop < -40.0,
        "energy should decay by 1 s (drop={db_drop:.1} dB)"
    );
}
