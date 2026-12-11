//! Codec parameters, stored in every stream header so sets packed with
//! different tuning decode without code changes.

use crate::Error;
use crate::decode::Reader;
use crate::layout::Bounds;

/// Encoder tuning. The defaults were tuned on MIT KEMAR (44.1 kHz, 512 taps,
/// onsets around taps 25-60). Other sets may want their own values.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Past taps of the IR itself fed to the predictor.
    pub own: usize,
    /// Half-width of the tap window taken from each neighbour direction.
    pub window: usize,
    /// Largest neighbour alignment lag searched, in taps (at most 15).
    pub max_lag: usize,
    /// RLS forgetting factor, in (0, 1].
    pub lambda: f64,
    /// RLS initial inverse-correlation diagonal.
    pub delta: f64,
    /// Second-stage NLMS order over recent prediction errors (0 disables it).
    pub stage2_order: usize,
    /// Second-stage NLMS step size.
    pub stage2_step: f64,
    /// Probability adaptation shift of the range coder (1..=11).
    pub rate: u32,
    /// Decay shift of the running residual magnitude used as context (1..=8).
    pub avg_shift: u32,
    /// Mantissa bits below the leading one coded adaptively (0..=3).
    pub mantissa_bits: u32,
    /// Tap boundaries of regions with separate predictor models.
    pub pred_bounds: Vec<usize>,
    /// Tap boundaries of regions with separate entropy contexts.
    pub ctx_bounds: Vec<usize>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            own: 6,
            window: 3,
            max_lag: 8,
            lambda: 0.992,
            delta: 1e-2,
            stage2_order: 16,
            stage2_step: 0.002,
            rate: 5,
            avg_shift: 3,
            mantissa_bits: 2,
            pred_bounds: vec![25, 64, 128, 256],
            ctx_bounds: vec![25, 40, 64, 128, 256],
        }
    }
}

/// Neighbour sources per IR, fixed by the ring layout.
pub(crate) const NSRC: usize = 3;
/// Lags are coded with a 5-bit tree, so they span at most 32 values.
const MAX_MAX_LAG: usize = 15;
/// Cap on the predictor's input count, bounding its O(k^2) state.
const MAX_INPUTS: usize = 256;

impl Params {
    /// Predictor input count.
    pub(crate) fn inputs(&self) -> usize {
        self.own + NSRC * (2 * self.window + 1)
    }

    pub(crate) fn validate(&self, taps: usize) -> Result<(), &'static str> {
        if self.own > 255 || self.window > 255 || self.stage2_order > 255 {
            return Err("own, window and stage2_order must fit in a byte");
        }
        if self.inputs() > MAX_INPUTS {
            return Err("too many predictor inputs");
        }
        if self.max_lag > MAX_MAX_LAG {
            return Err("max_lag must be <= 15");
        }
        if !(self.lambda > 0.0 && self.lambda <= 1.0) {
            return Err("lambda must be in (0, 1]");
        }
        if !(self.delta.is_finite() && self.delta > 0.0) {
            return Err("delta must be positive");
        }
        if !(self.stage2_step.is_finite() && self.stage2_step >= 0.0) {
            return Err("stage2_step must be non-negative");
        }
        if !(1..=11).contains(&self.rate)
            || !(1..=8).contains(&self.avg_shift)
            || self.mantissa_bits > 3
        {
            return Err("rate, avg_shift or mantissa_bits out of range");
        }
        if !Bounds::valid(&self.pred_bounds, taps) || !Bounds::valid(&self.ctx_bounds, taps) {
            return Err("bounds must ascend and stay below taps");
        }
        Ok(())
    }

    #[cfg(feature = "encode")]
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        for v in [self.own, self.window, self.max_lag, self.stage2_order] {
            out.push(v as u8);
        }
        for v in [self.lambda, self.delta, self.stage2_step] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.rate, self.avg_shift, self.mantissa_bits] {
            out.push(v as u8);
        }
        for b in [&self.pred_bounds, &self.ctx_bounds] {
            out.push(b.len() as u8);
            for &v in b {
                out.extend_from_slice(&(v as u16).to_le_bytes());
            }
        }
    }

    pub(crate) fn read(r: &mut Reader, taps: usize) -> Result<Params, Error> {
        let mut bytes = [0usize; 4];
        for v in &mut bytes {
            *v = r.u8()? as usize;
        }
        let [own, window, max_lag, stage2_order] = bytes;
        let (lambda, delta, stage2_step) = (r.f64()?, r.f64()?, r.f64()?);
        let (rate, avg_shift, mantissa_bits) = (r.u8()? as u32, r.u8()? as u32, r.u8()? as u32);
        let mut bounds = || -> Result<Vec<usize>, Error> {
            let n = r.u8()?;
            (0..n).map(|_| Ok(r.u16()? as usize)).collect()
        };
        let pred_bounds = bounds()?;
        let ctx_bounds = bounds()?;
        let p = Params {
            own,
            window,
            max_lag,
            lambda,
            delta,
            stage2_order,
            stage2_step,
            rate,
            avg_shift,
            mantissa_bits,
            pred_bounds,
            ctx_bounds,
        };
        p.validate(taps).map_err(Error::InvalidHeader)?;
        Ok(p)
    }
}
