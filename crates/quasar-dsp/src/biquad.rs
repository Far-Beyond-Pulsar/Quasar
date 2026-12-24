/// A single biquad IIR filter section (Direct Form 1).
#[derive(Clone, Debug)]
pub struct BiquadFilter {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadFilter {
    /// Create a new biquad filter with unity gain (all-pass).
    pub fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// Set filter coefficients directly.
    pub fn set_coefficients(&mut self, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
    }

    /// Process a single sample through the filter.
    pub fn process(&mut self, sample: f32) -> f32 {
        let y = self.b0 * sample + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = sample;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Filter `buf` in place with per-sample coefficients (`b0[i] .. a2[i]` apply to sample `i`);
    /// identical to calling [`Self::set_coefficients`] then [`Self::process`] for each sample, but
    /// with the state held in registers. Processes `min` of all the slice lengths; afterwards the
    /// filter holds the coefficients of the last processed sample.
    pub fn process_block_varying(
        &mut self,
        buf: &mut [f32],
        b0: &[f32],
        b1: &[f32],
        b2: &[f32],
        a1: &[f32],
        a2: &[f32],
    ) {
        let n = buf
            .len()
            .min(b0.len())
            .min(b1.len())
            .min(b2.len())
            .min(a1.len())
            .min(a2.len());
        let (buf, b0, b1, b2, a1, a2) = (
            &mut buf[..n],
            &b0[..n],
            &b1[..n],
            &b2[..n],
            &a1[..n],
            &a2[..n],
        );
        let (mut x1, mut x2, mut y1, mut y2) = (self.x1, self.x2, self.y1, self.y2);
        for i in 0..n {
            let x = buf[i];
            let y = b0[i] * x + b1[i] * x1 + b2[i] * x2 - a1[i] * y1 - a2[i] * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            buf[i] = y;
        }
        self.x1 = x1;
        self.x2 = x2;
        self.y1 = y1;
        self.y2 = y2;
        if n > 0 {
            self.set_coefficients(b0[n - 1], b1[n - 1], b2[n - 1], a1[n - 1], a2[n - 1]);
        }
    }

    /// Reset filter state to zero.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// Configure as a lowpass filter with given cutoff frequency.
    pub fn set_lowpass(&mut self, cutoff_hz: f32, sample_rate: f32) {
        let w0 = 2.0 * std::f32::consts::PI * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let alpha = sin_w0 / (2.0 * q);

        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = (1.0 - cos_w0) * 0.5 * inv_a0;
        let b1 = (1.0 - cos_w0) * inv_a0;
        let b2 = (1.0 - cos_w0) * 0.5 * inv_a0;
        let a1 = (-2.0 * cos_w0) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        self.set_coefficients(b0, b1, b2, a1, a2);
    }

    /// Current coefficients `[b0, b1, b2, a1, a2]` (for per-sample interpolation).
    pub fn coefficients(&self) -> [f32; 5] {
        [self.b0, self.b1, self.b2, self.a1, self.a2]
    }

    /// Configure as a 2nd-order lowpass with an explicit Q (RBJ cookbook).
    ///
    /// Two sections with Q = 0.5412 and 1.3066 form a 4th-order Butterworth.
    pub fn set_lowpass_q(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let w0 = 2.0 * std::f32::consts::PI * cutoff_hz / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(1e-3));
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = (1.0 - cos_w0) * 0.5 * inv_a0;
        self.set_coefficients(
            b0,
            (1.0 - cos_w0) * inv_a0,
            b0,
            (-2.0 * cos_w0) * inv_a0,
            (1.0 - alpha) * inv_a0,
        );
    }

    /// Configure as a 2nd-order highpass with an explicit Q (RBJ cookbook; coefficients computed
    /// in f64). Two sections with Q = 1/sqrt(2) in series form a Linkwitz-Riley 4th-order highpass.
    pub fn set_highpass_q(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let w0 = 2.0 * std::f64::consts::PI * cutoff_hz as f64 / sample_rate as f64;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * (q as f64).max(1e-3));
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = (1.0 + cos_w0) * 0.5 * inv_a0;
        self.set_coefficients(
            b0 as f32,
            (-(1.0 + cos_w0) * inv_a0) as f32,
            b0 as f32,
            (-2.0 * cos_w0 * inv_a0) as f32,
            ((1.0 - alpha) * inv_a0) as f32,
        );
    }

    /// Like [`set_lowpass_q`](Self::set_lowpass_q) with the coefficients computed in f64 (use for
    /// low cut-offs where the poles sit close to the unit circle).
    pub fn set_lowpass_q_f64(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let w0 = 2.0 * std::f64::consts::PI * cutoff_hz as f64 / sample_rate as f64;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * (q as f64).max(1e-3));
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = (1.0 - cos_w0) * 0.5 * inv_a0;
        self.set_coefficients(
            b0 as f32,
            ((1.0 - cos_w0) * inv_a0) as f32,
            b0 as f32,
            (-2.0 * cos_w0 * inv_a0) as f32,
            ((1.0 - alpha) * inv_a0) as f32,
        );
    }

    /// Configure as a peaking (bell) EQ: `gain_db` at `center_hz`, bandwidth set by `q` (RBJ cookbook).
    pub fn set_peaking(&mut self, center_hz: f32, q: f32, gain_db: f32, sample_rate: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * center_hz / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(1e-3));
        let inv_a0 = 1.0 / (1.0 + alpha / a);
        self.set_coefficients(
            (1.0 + alpha * a) * inv_a0,
            (-2.0 * cos_w0) * inv_a0,
            (1.0 - alpha * a) * inv_a0,
            (-2.0 * cos_w0) * inv_a0,
            (1.0 - alpha / a) * inv_a0,
        );
    }

    /// Configure as a high shelf: `gain_db` above `corner_hz` (shelf slope S = 1, RBJ cookbook).
    pub fn set_high_shelf(&mut self, corner_hz: f32, gain_db: f32, sample_rate: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * corner_hz / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        // S = 1  =>  alpha = sin(w0)/2 * sqrt(2)
        let alpha = sin_w0 * 0.5 * std::f32::consts::SQRT_2;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let inv_a0 = 1.0 / ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        self.set_coefficients(
            a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha) * inv_a0,
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0) * inv_a0,
            a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            2.0 * ((a - 1.0) - (a + 1.0) * cos_w0) * inv_a0,
            ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        );
    }

    /// Configure as a low shelf: `gain_db` below `corner_hz` (shelf slope S = 1, RBJ cookbook).
    pub fn set_low_shelf(&mut self, corner_hz: f32, gain_db: f32, sample_rate: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * corner_hz / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 * 0.5 * std::f32::consts::SQRT_2;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let inv_a0 = 1.0 / ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        self.set_coefficients(
            a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha) * inv_a0,
            2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0) * inv_a0,
            a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0) * inv_a0,
            ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        );
    }
}

impl Default for BiquadFilter {
    fn default() -> Self {
        Self::new()
    }
}
