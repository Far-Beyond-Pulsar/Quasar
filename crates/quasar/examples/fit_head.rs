//! Makes the head that headphones are heard through (`mixer/head/head.bin`)
//! out of measurements of one, and says how true it is to them.
//!
//! `cargo run --release -p quasar-audio --example fit_head <folder> [file to write]`
//!
//! The folder is `D1/D1_HRIR_WAV/48K_24bit` of `D1.zip` in the SADIE II
//! database (<https://zenodo.org/records/12092466>): what the two ears of a
//! head get of a click, from 9,201 directions.
//!
//! An ear gets each click later or sooner, louder or softer, and coloured. The
//! delay is kept apart, as a table by direction. What is left hardly changes
//! from one direction to the next, so a few directions stand for all: each of
//! [`SPEAKERS`] gets the filter with which the panner that runs in the game
//! comes closest to every measured direction (least squares, by the share of
//! the sphere each stands for).

use std::f64::consts::{PI, TAU};
use std::ops::{Add, Mul, Sub};

use quasar_audio::RATE;
use quasar_audio::head::{AROUND, DELAYS, HIGH, SPEAKERS, STEP, TAPS, speakers};
use quasar_dsp::vbap::VbapPanner;

/// Samples a response is looked at over.
const N: usize = 1024;
/// Frequencies in it.
const F: usize = N / 2 + 1;

#[derive(Clone, Copy, Default)]
struct Complex(f64, f64);

impl Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1)
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0, self.1 - other.1)
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(
            self.0 * other.0 - self.1 * other.1,
            self.0 * other.1 + self.1 * other.0,
        )
    }
}

impl Complex {
    fn turned(angle: f64) -> Self {
        Self(angle.cos(), angle.sin())
    }
    fn power(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
    fn conjugate(self) -> Self {
        Self(self.0, -self.1)
    }
    fn times(self, scale: f64) -> Self {
        Self(self.0 * scale, self.1 * scale)
    }
}

/// The Fourier transform; `sign` is -1, or 1 for the way back (not scaled).
fn fourier(x: &mut [Complex], sign: f64) {
    let n = x.len();
    if n == 1 {
        return;
    }
    let mut even: Vec<Complex> = x.iter().copied().step_by(2).collect();
    let mut odd: Vec<Complex> = x.iter().copied().skip(1).step_by(2).collect();
    fourier(&mut even, sign);
    fourier(&mut odd, sign);
    for k in 0..n / 2 {
        let turned = odd[k] * Complex::turned(sign * TAU * k as f64 / n as f64);
        x[k] = even[k] + turned;
        x[k + n / 2] = even[k] - turned;
    }
}

fn spectrum(samples: &[f64]) -> Vec<Complex> {
    let mut x = vec![Complex::default(); N];
    for (x, sample) in x.iter_mut().zip(samples) {
        x.0 = *sample;
    }
    fourier(&mut x, -1.0);
    x.truncate(F);
    x
}

/// The samples of a spectrum's lower half, at `finer` times the rate.
fn samples(spectrum: &[Complex], finer: usize) -> Vec<f64> {
    let n = N * finer;
    let mut x = vec![Complex::default(); n];
    for (k, value) in spectrum.iter().enumerate() {
        x[k] = *value;
        if k > 0 {
            x[n - k] = value.conjugate();
        }
    }
    fourier(&mut x, 1.0);
    x.iter().map(|value| value.0 / N as f64).collect()
}

/// The response of the powers `power` that starts as soon as one can.
fn soonest(power: &[f64]) -> Vec<Complex> {
    let logs: Vec<Complex> = power
        .iter()
        .map(|power| Complex(0.5 * power.max(1e-10).ln(), 0.0))
        .collect();
    let mut cepstrum = samples(&logs, 1);
    for (i, value) in cepstrum.iter_mut().enumerate() {
        *value *= match i {
            0 => 1.0,
            i if i < N / 2 => 2.0,
            i if i == N / 2 => 1.0,
            _ => 0.0,
        };
    }
    let logs = spectrum(&cepstrum);
    logs.iter()
        .map(|log| Complex::turned(log.1).times(log.0.exp()))
        .collect()
}

fn hertz(k: usize) -> f64 {
    k as f64 * f64::from(RATE) / N as f64
}

/// Averages powers over a share of an octave, as an ear does.
struct Smooth(Vec<(usize, Vec<f64>)>);

impl Smooth {
    fn new(octaves: f64) -> Self {
        let octave = |k: usize| hertz(k).max(20.0).log2();
        let row = |k: usize| {
            let share = |i: usize| {
                let far = (octave(i) - octave(k)) / octaves;
                (-0.5 * far * far).exp() / hertz(i).max(20.0)
            };
            let near: Vec<usize> = (0..F)
                .filter(|&i| (octave(i) - octave(k)).abs() < 4.0 * octaves)
                .collect();
            let shares: Vec<f64> = near.iter().map(|&i| share(i)).collect();
            let all: f64 = shares.iter().sum();
            (near[0], shares.iter().map(|share| share / all).collect())
        };
        Self((0..F).map(row).collect())
    }

    fn play(&self, power: &[f64]) -> Vec<f64> {
        let at = |(first, shares): &(usize, Vec<f64>)| {
            shares
                .iter()
                .zip(&power[*first..])
                .map(|(s, p)| s * p)
                .sum()
        };
        self.0.iter().map(at).collect()
    }
}

/// One measured direction.
struct Measured {
    /// Degrees to the right of ahead, and up.
    around: f64,
    up: f64,
    to: [f64; 3],
    /// What the left and the right ear got.
    ears: [Vec<Complex>; 2],
}

fn direction(around: f64, up: f64) -> [f64; 3] {
    let (around, up) = (around.to_radians(), up.to_radians());
    [around.sin() * up.cos(), up.sin(), -around.cos() * up.cos()]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The two channels of a 24-bit WAV file at the mixer's rate.
fn read(path: &std::path::Path) -> Result<[Vec<f64>; 2], String> {
    let file = std::fs::read(path).map_err(|error| error.to_string())?;
    let word = |at: usize| {
        let bytes = file.get(at..at + 4).ok_or("it is cut off")?;
        Ok::<_, String>(u32::from_le_bytes(bytes.try_into().unwrap()) as usize)
    };
    let mut at = 12;
    loop {
        let (length, body) = (word(at + 4)?, at + 8);
        match &file[at..at + 4] {
            b"fmt " => {
                let (channels, rate) = (word(body)? >> 16, word(body + 4)?);
                let bits = word(body + 12)? >> 16;
                if (channels, rate, bits) != (2, RATE as usize, 24) {
                    return Err(format!("{channels} channels, {rate} Hz, {bits} bits"));
                }
            }
            b"data" => {
                let data = file.get(body..body + length).ok_or("it is cut off")?;
                let ear = |ear: usize| {
                    data.as_chunks::<6>()
                        .0
                        .iter()
                        .map(|frame| {
                            let sample = &frame[3 * ear..];
                            let high = i32::from_le_bytes([0, sample[0], sample[1], sample[2]]);
                            f64::from(high) / 2f64.powi(31)
                        })
                        .collect()
                };
                return Ok([ear(0), ear(1)]);
            }
            _ => {}
        }
        at = body + length + length % 2;
    }
}

/// Every file `azi_<degrees to the left>_ele_<degrees up>.wav`, with a comma
/// for the point.
fn measured(folder: &str) -> Result<Vec<Measured>, String> {
    let mut all = Vec::new();
    for entry in std::fs::read_dir(folder).map_err(|error| error.to_string())? {
        let path = entry.map_err(|error| error.to_string())?.path();
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let angles = name
            .strip_prefix("azi_")
            .and_then(|name| name.split_once("_ele_"))
            .and_then(|(left, up)| {
                let degrees = |text: &str| text.replace(',', ".").parse::<f64>().ok();
                Some((degrees(left)?, degrees(up)?))
            });
        let Some((left, up)) = angles else { continue };
        let ears = read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        all.push(Measured {
            around: (360.0 - left) % 360.0,
            up,
            to: direction(-left, up),
            ears: ears.map(|ear| spectrum(&ear)),
        });
    }
    all.sort_by(|a, b| (a.up, a.around).partial_cmp(&(b.up, b.around)).unwrap());
    Ok(all)
}

/// The closest measured direction to `to`.
fn closest(all: &[Measured], to: [f64; 3]) -> usize {
    let near = |a: &usize, b: &usize| dot(all[*a].to, to).total_cmp(&dot(all[*b].to, to));
    (0..all.len()).max_by(near).expect("something is measured")
}

/// The share of the sphere that is closest to each direction.
fn shares(all: &[Measured]) -> Vec<f64> {
    const POINTS: usize = 40_000;
    let mut shares = vec![0.0; all.len()];
    for i in 0..POINTS {
        let up = 1.0 - (2 * i + 1) as f64 / POINTS as f64;
        let (around, flat) = (i as f64 * 2.399_963_229_728_653, (1.0 - up * up).sqrt());
        let to = [around.cos() * flat, up, around.sin() * flat];
        shares[closest(all, to)] += 1.0 / POINTS as f64;
    }
    shares
}

/// The samples after which the ear got `heard`, a delayed `soonest`.
fn delay(heard: &[Complex], soonest: &[Complex]) -> f64 {
    const FINER: usize = 8;
    // What is above has no say in where a sound seems to be by its delay.
    let together: Vec<Complex> = heard
        .iter()
        .zip(soonest)
        .enumerate()
        .map(|(k, (a, b))| (*a * b.conjugate()).times(1.0 / (1.0 + (hertz(k) / 3000.0).powi(8))))
        .collect();
    let match_at = samples(&together, FINER);
    let longest = 256 * FINER;
    let best = (0..longest).max_by(|a, b| match_at[*a].total_cmp(&match_at[*b]));
    best.unwrap() as f64 / FINER as f64
}

/// The gains of the panner that is used, which add up to 1.
fn gains(panner: &VbapPanner, to: [f64; 3]) -> [f64; SPEAKERS] {
    let mut gains = [0.0f32; SPEAKERS];
    let around = to[0].atan2(-to[2]);
    panner.gains(
        around as f32,
        to[1].clamp(-1.0, 1.0).asin() as f32,
        &mut gains,
    );
    let all: f32 = gains.iter().sum();
    gains.map(|gain| f64::from(gain / all))
}

/// `matrix` x = `right` for every column of `right`; the matrix is symmetric
/// and positive.
fn solve(mut matrix: Vec<Vec<f64>>, mut right: Vec<Vec<Complex>>) -> Vec<Vec<Complex>> {
    let n = matrix.len();
    for at in 0..n {
        for below in at + 1..n {
            let (done, left) = matrix.split_at_mut(below);
            let share = left[0][at] / done[at][at];
            for (value, from) in left[0][at..].iter_mut().zip(&done[at][at..]) {
                *value -= share * from;
            }
            let (above, rest) = right.split_at_mut(below);
            for (value, from) in rest[0].iter_mut().zip(&above[at]) {
                *value = *value - from.times(share);
            }
        }
    }
    for at in (0..n).rev() {
        for (column, share) in matrix[at].iter().copied().enumerate().skip(at + 1) {
            let (above, rest) = right.split_at_mut(column);
            for (value, from) in above[at].iter_mut().zip(&rest[0]) {
                *value = *value - from.times(share);
            }
        }
        for value in &mut right[at] {
            *value = value.times(1.0 / matrix[at][at]);
        }
    }
    right
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let folder = args.next().ok_or("where are the measurements?")?;
    let all = measured(&folder)?;
    println!("{} directions", all.len());
    let share = shares(&all);
    // The head is taken as the same on both sides, which makes up for how
    // evenly it stood: the left ear stands for both.
    let mirrored: Vec<usize> = all
        .iter()
        .map(|m| closest(&all, [-m.to[0], m.to[1], m.to[2]]))
        .collect();
    let left = |at: usize| -> Vec<f64> {
        let (own, other) = (&all[at].ears[0], &all[mirrored[at]].ears[1]);
        let both = own.iter().zip(other);
        both.map(|(a, b)| 0.5 * (a.power() + b.power())).collect()
    };

    // What all directions have in common is the measuring's, not a direction's.
    let mut common = vec![0.0; F];
    for (at, share) in share.iter().enumerate() {
        for (common, power) in common.iter_mut().zip(left(at)) {
            *common += share * power;
        }
    }
    let common = Smooth::new(1.0 / 6.0).play(&common);
    let fine = Smooth::new(1.0 / 12.0);
    let wanted: Vec<Vec<Complex>> = (0..all.len())
        .map(|at| {
            let power: Vec<f64> = left(at)
                .iter()
                .zip(&common)
                .enumerate()
                .map(|(k, (power, common))| {
                    // A head is nothing to bass, and the measuring heard little
                    // of it.
                    let sure = (hertz(k).max(1.0) / 100.0).log2().clamp(0.0, 1.0);
                    (power / common).max(1e-9).powf(sure)
                })
                .collect();
            soonest(&fine.play(&power))
        })
        .collect();

    // The filters.
    let places = speakers();
    let panner = VbapPanner::new(&places, &[]);
    let panned: Vec<[f64; SPEAKERS]> = all.iter().map(|m| gains(&panner, m.to)).collect();
    let mut matrix = vec![vec![0.0; SPEAKERS]; SPEAKERS];
    let mut right = vec![vec![Complex::default(); F]; SPEAKERS];
    for ((panned, share), wanted) in panned.iter().zip(&share).zip(&wanted) {
        let used = || (0..SPEAKERS).filter(|&k| panned[k] > 0.0);
        for a in used() {
            for b in used() {
                matrix[a][b] += share * panned[a] * panned[b];
            }
            for (right, wanted) in right[a].iter_mut().zip(wanted) {
                *right = *right + wanted.times(share * panned[a]);
            }
        }
    }
    let filters: Vec<Vec<f64>> = solve(matrix, right)
        .iter()
        .map(|filter| {
            let mut filter = samples(filter, 1);
            filter.truncate(TAPS);
            let fade = TAPS / 4;
            for (i, tap) in filter[TAPS - fade..].iter_mut().enumerate() {
                *tap *= 0.5 + 0.5 * (PI * (i as f64 + 0.5) / fade as f64).cos();
            }
            filter
        })
        .collect();

    // The delays.
    let ear = |at: usize, ear: usize| {
        let heard = &all[at].ears[ear];
        let power: Vec<f64> = heard.iter().map(|value| value.power()).collect();
        delay(heard, &soonest(&power))
    };
    let own: Vec<[f64; 2]> = (0..all.len()).map(|at| [ear(at, 0), ear(at, 1)]).collect();
    let delays: Vec<f64> = (0..all.len())
        .map(|at| 0.5 * (own[at][0] + own[mirrored[at]][1]))
        .collect();
    let table: Vec<f64> = (0..HIGH * AROUND)
        .map(|at| {
            let up = -90.0 + (at / AROUND) as f64 * STEP as f64;
            let to = direction((at % AROUND) as f64 * STEP as f64, up);
            let (mut sum, mut weight) = (0.0, 0.0);
            for ((m, share), delay) in all.iter().zip(&share).zip(&delays) {
                let far = dot(m.to, to).clamp(-1.0, 1.0).acos().to_degrees() / 4.0;
                let near = share * (-0.5 * far * far).exp();
                sum += near * delay;
                weight += near;
            }
            sum / weight
        })
        .collect();
    let first = table
        .iter()
        .fold(f64::MAX, |least, delay| least.min(*delay));
    let table: [f32; DELAYS] = std::array::from_fn(|at| (table[at] - first) as f32);

    // How true it is.
    let coarse = Smooth::new(1.0 / 6.0);
    let bands = [(100.0, 1e3), (1e3, 4e3), (4e3, 8e3), (8e3, 16e3)];
    let mut wrong = [0.0; 4];
    let (mut late, mut weight) = (Vec::new(), 0.0);
    let made: Vec<Vec<Complex>> = filters.iter().map(|filter| spectrum(filter)).collect();
    for (at, m) in all.iter().enumerate().filter(|(_, m)| m.up > -60.0) {
        let mut heard = vec![Complex::default(); F];
        for (gain, made) in panned[at]
            .iter()
            .zip(&made)
            .filter(|(gain, _)| **gain > 0.0)
        {
            for (heard, made) in heard.iter_mut().zip(made) {
                *heard = *heard + made.times(*gain);
            }
        }
        let decibels = |response: &[Complex]| -> Vec<f64> {
            let power: Vec<f64> = response.iter().map(|value| value.power()).collect();
            let power = coarse.play(&power);
            power.iter().map(|power| 10.0 * power.log10()).collect()
        };
        let (heard, wanted) = (decibels(&heard), decibels(&wanted[at]));
        for (wrong, (low, high)) in wrong.iter_mut().zip(bands) {
            let of_band = |k: &usize| (low..high).contains(&hertz(*k));
            let far = (0..F).filter(of_band).map(|k| (heard[k] - wanted[k]).abs());
            *wrong += share[at] * far.sum::<f64>() / (0..F).filter(of_band).count() as f64;
        }
        weight += share[at];
        let ear = |to: [f64; 3]| {
            f64::from(quasar_audio::head::delay(
                &table,
                to.map(|value| value as f32),
            ))
        };
        let apart = ear(m.to) - ear([-m.to[0], m.to[1], m.to[2]]);
        let truth = delays[at] - delays[mirrored[at]];
        late.push((apart - truth).abs() * 1e6 / f64::from(RATE));
    }
    for (wrong, (low, high)) in wrong.iter().zip(bands) {
        println!("{low:5} to {high:5} Hz: {:.2} dB off", wrong / weight);
    }
    late.sort_by(f64::total_cmp);
    let at = |share: f64| late[(share * (late.len() - 1) as f64) as usize];
    println!(
        "between the ears: {:.0} us off, {:.0} in the worst twentieth",
        at(0.5),
        at(0.95)
    );

    if let Some(path) = args.next() {
        let filters = filters.iter().flatten().map(|tap| *tap as f32);
        let file: Vec<u8> = filters.chain(table).flat_map(f32::to_le_bytes).collect();
        std::fs::write(&path, &file).map_err(|error| error.to_string())?;
        println!("{} bytes in {path}", file.len());
    }
    Ok(())
}
