//! Symmetrizing an HRIR set by merging each ear with the other ear's mirrored
//! response, instead of discarding one ear.
//!
//! For direction `d`, `P = left(d)` and `Q = right(mirror(d))` are the same ear
//! of an ideally symmetric head. `Aligned` finds their fractional relative
//! delay by cross-correlation, averages the aligned complex spectra and places
//! the result midway between the two onsets, keeping the measured phase.
//! `MinPhase` instead builds the minimum-phase response of the mean log
//! magnitude at the mean onset delay, where each onset is the lag maximizing
//! an IR's correlation with its own minimum-phase version. The result is
//! `left(d)`, and mirrored, `right(mirror(d))`.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

type C = Complex<f64>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Mean of the two delay-aligned complex spectra, midway between onsets.
    Aligned,
    /// Minimum phase from the mean log magnitude, plus the mean onset delay.
    MinPhase,
}

/// FFT padding over the IR length. It keeps cepstral aliasing and the circular
/// wrap of the fractional delay negligible.
const PAD: usize = 8;
/// Cross-correlation upsampling for the delay estimate.
const UP: usize = 8;
/// Magnitude floor relative to each spectrum's peak (-200 dB).
const FLOOR: f64 = 1e-10;

pub struct Merger {
    n: usize,
    taps: usize,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    inv_up: Arc<dyn Fft<f64>>,
}

/// Per-direction diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Relative delay between the two ears' responses, in samples.
    pub delay_diff: f64,
    /// Mean |dB| difference between the two magnitude responses, 0.2-16 kHz.
    pub mag_diff_db: f64,
    /// Fraction of the merged response's energy cut off by truncation to `taps`.
    pub truncated: f64,
}

impl Merger {
    pub fn new(taps: usize) -> Merger {
        let n = (taps * PAD).next_power_of_two();
        let mut planner = FftPlanner::new();
        Merger {
            n,
            taps,
            fwd: planner.plan_fft_forward(n),
            inv: planner.plan_fft_inverse(n),
            inv_up: planner.plan_fft_inverse(n * UP),
        }
    }

    fn spectrum(&self, x: &[i32]) -> Vec<C> {
        let mut v = vec![C::default(); self.n];
        for (o, &s) in v.iter_mut().zip(x) {
            o.re = s as f64;
        }
        self.fwd.process(&mut v);
        v
    }

    fn inverse(&self, mut v: Vec<C>) -> Vec<C> {
        self.inv.process(&mut v);
        let s = 1.0 / self.n as f64;
        v.iter_mut().for_each(|c| *c *= s);
        v
    }

    fn log_mag(&self, x: &[C]) -> Vec<f64> {
        let peak = x.iter().map(|c| c.norm()).fold(0.0, f64::max);
        let floor = (peak * FLOOR).max(f64::MIN_POSITIVE);
        x.iter().map(|c| c.norm().max(floor).ln()).collect()
    }

    /// Minimum-phase spectrum with the given log magnitude (folded cepstrum).
    fn min_phase(&self, log_mag: &[f64]) -> Vec<C> {
        let n = self.n;
        let c = self.inverse(log_mag.iter().map(|&v| C::new(v, 0.0)).collect());
        let mut f = vec![C::default(); n];
        f[0] = C::new(c[0].re, 0.0);
        for k in 1..n / 2 {
            f[k] = C::new(2.0 * c[k].re, 0.0);
        }
        f[n / 2] = C::new(c[n / 2].re, 0.0);
        self.fwd.process(&mut f);
        f.iter().map(|z| z.exp()).collect()
    }

    /// Fractional lag of `x` relative to `m`: `x(t) ~ m(t - lag)`.
    fn lag(&self, x: &[C], m: &[C]) -> f64 {
        let (n, nu) = (self.n, self.n * UP);
        let mut y = vec![C::default(); nu];
        for k in 0..n / 2 {
            y[k] = x[k] * m[k].conj();
            if k > 0 {
                y[nu - k] = x[n - k] * m[n - k].conj();
            }
        }
        // Split Nyquist between the two halves to keep the result real.
        let ny = x[n / 2] * m[n / 2].conj() * 0.5;
        y[n / 2] = ny;
        y[nu - n / 2] = ny;
        self.inv_up.process(&mut y);
        let r: Vec<f64> = y.iter().map(|c| c.re).collect();
        let (i, _) = r
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("nonempty");
        let (a, b, c) = (r[(i + nu - 1) % nu], r[i], r[(i + 1) % nu]);
        let den = a - 2.0 * b + c;
        let frac = if den != 0.0 { 0.5 * (a - c) / den } else { 0.0 };
        let lag = if i < nu / 2 {
            i as f64
        } else {
            i as f64 - nu as f64
        };
        (lag + frac) / UP as f64
    }

    /// Signed angular frequency of bin `k`.
    fn omega(&self, k: usize) -> f64 {
        let k = if k <= self.n / 2 {
            k as f64
        } else {
            k as f64 - self.n as f64
        };
        std::f64::consts::TAU * k / self.n as f64
    }

    fn shift(&self, x: &mut [C], delay: f64) {
        for (k, c) in x.iter_mut().enumerate() {
            *c *= C::from_polar(1.0, -self.omega(k) * delay);
        }
    }

    /// Error of stored samples `got` against the unquantized `target`: SNR
    /// (target energy over error energy, dB), the mean and largest |dB|
    /// difference of the magnitude responses between 200 Hz and 20 kHz, and
    /// the frequency (Hz) and target level (dB below its peak) of the largest.
    pub fn fidelity(&self, got: &[i32], target: &[f64], rate: f64) -> (f64, f64, f64, f64, f64) {
        let (mut e, mut s) = (0.0, 0.0);
        for (&y, &t) in got.iter().zip(target) {
            e += (y as f64 - t).powi(2);
            s += t * t;
        }
        let snr = 10.0 * (s / e.max(f64::MIN_POSITIVE)).log10();
        let mut tv = vec![C::default(); self.n];
        for (o, &v) in tv.iter_mut().zip(target) {
            o.re = v;
        }
        self.fwd.process(&mut tv);
        let gv = self.spectrum(got);
        let hi = ((20_000.0 * self.n as f64 / rate) as usize).min(self.n / 2);
        // At very low sample rates the band is empty: `lo` stops at `hi`.
        let lo = ((200.0 * self.n as f64 / rate).ceil() as usize).min(hi);
        let peak = tv[..=self.n / 2]
            .iter()
            .map(|c| c.norm())
            .fold(0.0, f64::max);
        let (mut sum, mut max, mut at) = (0.0f64, 0.0f64, lo);
        for k in lo..hi {
            let d = 20.0 * (gv[k].norm().max(1e-12) / tv[k].norm().max(1e-12)).log10();
            sum += d.abs();
            if d.abs() > max {
                (max, at) = (d.abs(), k);
            }
        }
        // Where the worst deviation sits: frequency and the target's level there
        // relative to its own spectral peak.
        let level = 20.0 * (tv[at].norm().max(1e-12) / peak.max(1e-12)).log10();
        (
            snr,
            sum / (hi - lo).max(1) as f64,
            max,
            at as f64 * rate / self.n as f64,
            level,
        )
    }

    /// Interaural time difference (`left` relative to `right`, samples) from
    /// the cross-correlation below 1.5 kHz, the usual band for ITD estimates.
    /// Full-band peaks jump between lobes for lateral sources.
    pub fn itd(&self, left: &[i32], right: &[i32], rate: f64) -> f64 {
        let cut = (1500.0 * self.n as f64 / rate) as usize;
        let band = |x: Vec<C>| -> Vec<C> {
            x.into_iter()
                .enumerate()
                .map(|(k, c)| {
                    if k.min(self.n - k) <= cut {
                        c
                    } else {
                        C::default()
                    }
                })
                .collect()
        };
        self.lag(&band(self.spectrum(left)), &band(self.spectrum(right)))
    }

    /// Merged response of `p` and `q` (same ear, mirrored directions).
    pub fn merge(&self, p: &[i32], q: &[i32], mode: Mode, rate: f64) -> (Vec<f64>, Stats) {
        let (xp, mut xq) = (self.spectrum(p), self.spectrum(q));
        let (lp, lq) = (self.log_mag(&xp), self.log_mag(&xq));
        // p(t) ~ q(t - rel)
        let rel = self.lag(&xp, &xq);
        let h = match mode {
            Mode::Aligned => {
                self.shift(&mut xq, rel);
                let mut h: Vec<C> = xp.iter().zip(&xq).map(|(a, b)| (a + b) * 0.5).collect();
                self.shift(&mut h, -0.5 * rel);
                h
            }
            Mode::MinPhase => {
                let tp = self.lag(&xp, &self.min_phase(&lp));
                let tq = self.lag(&xq, &self.min_phase(&lq));
                let mean: Vec<f64> = lp.iter().zip(&lq).map(|(a, b)| 0.5 * (a + b)).collect();
                let mut h = self.min_phase(&mean);
                self.shift(&mut h, 0.5 * (tp + tq));
                h
            }
        };
        let full: Vec<f64> = self.inverse(h).iter().map(|c| c.re).collect();
        let total: f64 = full.iter().map(|v| v * v).sum();
        let kept: f64 = full[..self.taps].iter().map(|v| v * v).sum();

        let (lo, hi) = (
            (200.0 * self.n as f64 / rate).ceil() as usize,
            ((16_000.0 * self.n as f64 / rate) as usize).min(self.n / 2),
        );
        let db = 20.0 / std::f64::consts::LN_10;
        let mag_diff_db = if hi > lo {
            (lo..hi).map(|k| (lp[k] - lq[k]).abs() * db).sum::<f64>() / (hi - lo) as f64
        } else {
            0.0
        };
        let stats = Stats {
            delay_diff: rel,
            mag_diff_db,
            truncated: if total > 0.0 { 1.0 - kept / total } else { 0.0 },
        };
        (full[..self.taps].to_vec(), stats)
    }
}
