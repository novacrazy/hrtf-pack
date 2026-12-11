//! Backward-adaptive predictor shared by encoder and decoder. Everything is
//! computed from already-decoded samples with plain IEEE f64 operations in a
//! fixed order, so both sides produce bit-identical predictions.

use crate::params::{NSRC, Params};

/// Recursive least squares with exponential forgetting.
struct Rls {
    w: Vec<f64>,
    p: Vec<f64>,
}

impl Rls {
    fn new(k: usize, delta: f64) -> Rls {
        let mut p = vec![0.0; k * k];
        for i in 0..k {
            p[i * k + i] = delta;
        }
        Rls { w: vec![0.0; k], p }
    }

    fn update(&mut self, row: &[f64], pu: &mut [f64], lambda: f64, err: f64) {
        let k = row.len();
        for (i, v) in pu.iter_mut().enumerate() {
            *v = self.p[i * k..(i + 1) * k]
                .iter()
                .zip(row)
                .map(|(a, b)| a * b)
                .sum();
        }
        let denom = lambda + row.iter().zip(pu.iter()).map(|(a, b)| a * b).sum::<f64>();
        for (w, u) in self.w.iter_mut().zip(pu.iter()) {
            *w += u / denom * err;
        }
        // Update one triangle and mirror it: plain RLS drifts out of symmetry
        // and then diverges.
        let inv_l = 1.0 / lambda;
        for i in 0..k {
            for j in i..k {
                let v = (self.p[i * k + j] - pu[i] * pu[j] / denom) * inv_l;
                self.p[i * k + j] = v;
                self.p[j * k + i] = v;
            }
        }
    }
}

/// A neighbour IR and its alignment: `x[n]` is predicted from `ir[n - lag + j]`.
#[derive(Clone, Copy)]
pub(crate) struct Src<'a> {
    pub ir: &'a [i32],
    pub lag: i32,
}

pub(crate) struct Predictor {
    lo: f64,
    hi: f64,
    own: usize,
    window: isize,
    lambda: f64,
    step: f64,
    /// One model per (pass, region).
    rls: Vec<Rls>,
    s2: Vec<Vec<f64>>,
    ehist: Vec<f64>,
    row: Vec<f64>,
    pu: Vec<f64>,
    slot: usize,
    yhat: f64,
    p2: f64,
}

fn tap(ir: &[i32], n: isize) -> f64 {
    if n >= 0 && (n as usize) < ir.len() {
        ir[n as usize] as f64
    } else {
        0.0
    }
}

impl Predictor {
    /// `bits` is the signed sample width, and predictions are clamped to its range.
    pub fn new(p: &Params, slots: usize, bits: u8) -> Predictor {
        let k = p.inputs();
        let hi = ((1i64 << (bits - 1)) - 1) as f64;
        Predictor {
            lo: -hi - 1.0,
            hi,
            own: p.own,
            window: p.window as isize,
            lambda: p.lambda,
            step: p.stage2_step,
            rls: (0..slots).map(|_| Rls::new(k, p.delta)).collect(),
            s2: vec![vec![0.0; p.stage2_order]; slots],
            ehist: vec![0.0; p.stage2_order],
            row: vec![0.0; k],
            pu: vec![0.0; k],
            slot: 0,
            yhat: 0.0,
            p2: 0.0,
        }
    }

    pub fn begin_ir(&mut self) {
        self.ehist.fill(0.0);
    }

    /// Integer prediction of `x[n]`. `x[..n]` must already be decoded.
    pub fn predict(&mut self, slot: usize, x: &[i32], n: usize, srcs: &[Option<Src>; NSRC]) -> i32 {
        let ni = n as isize;
        let mut c = 0;
        for i in 1..=self.own as isize {
            self.row[c] = tap(x, ni - i);
            c += 1;
        }
        for src in srcs {
            for j in -self.window..=self.window {
                self.row[c] = src.map_or(0.0, |s| tap(s.ir, ni - s.lag as isize + j));
                c += 1;
            }
        }
        self.slot = slot;
        self.yhat = self.rls[slot]
            .w
            .iter()
            .zip(&self.row)
            .map(|(a, b)| a * b)
            .sum();
        self.p2 = self.s2[slot]
            .iter()
            .zip(&self.ehist)
            .map(|(a, b)| a * b)
            .sum();
        (self.yhat + self.p2).round().clamp(self.lo, self.hi) as i32
    }

    /// Adapt to the true sample after `predict`.
    pub fn update(&mut self, y: i32) {
        let e1 = y as f64 - self.yhat;
        self.rls[self.slot].update(&self.row, &mut self.pu, self.lambda, e1);
        if self.ehist.is_empty() {
            return;
        }
        let norm = 1.0 + self.ehist.iter().map(|v| v * v).sum::<f64>();
        let g = self.step * (e1 - self.p2) / norm;
        for (w, h) in self.s2[self.slot].iter_mut().zip(&self.ehist) {
            *w += g * h;
        }
        self.ehist.rotate_right(1);
        self.ehist[0] = e1;
    }
}
