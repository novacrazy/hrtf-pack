use crate::layout::{Bounds, Layout, Ring};
use crate::params::{NSRC, Params};
use crate::predict::{Predictor, Src};
use crate::rc::{Encoder, Model, Prob};
use crate::{Error, MAGIC, MAX_BITS, VERSION, check_size, fnv1a};

/// An HRIR set to pack.
pub struct Input<'a> {
    pub sample_rate: u32,
    pub taps: usize,
    pub rings: Vec<Ring>,
    /// Source distance in metres.
    pub distance: f32,
    /// Samples are `value / 2^scale_log2`, each fitting `bits` signed bits.
    pub scale_log2: u8,
    /// `[measurement][ear (0 = left)][tap]`, measurements in ring order.
    pub samples: &'a [i32],
    /// Codec tuning, stored in the stream, so any valid choice decodes.
    pub params: Params,
    /// Thin each ring to this azimuth spacing in degrees before packing.
    /// Rings already this coarse or coarser are kept whole. Elsewhere the step
    /// must be a whole multiple of the ring's spacing. `None` keeps everything.
    pub azimuth_step: Option<f32>,
    /// Free-form key/value text stored after the payload (licence, title,
    /// references, ...). Keys are 1-255 bytes of UTF-8.
    pub text: Vec<(String, String)>,
    /// Near-lossless mode: code residuals quantized to a step, so every stored
    /// sample lands within a bounded error of a (possibly fractional) target.
    /// `None` stores `samples` exactly.
    pub near: Option<Near<'a>>,
}

/// Targets and error bound for near-lossless packing (JPEG-LS style).
///
/// Residuals are quantized with step `2 * max_error + 1`, so each stored
/// sample `y` satisfies `|y - target| <= max_error + 0.5` (integer sample
/// units), saving about `log2(2 * max_error + 1)` bits per sample. With
/// `max_error = 0` this is plain rounding of the targets. On `bits`-wide data,
/// `2^(bits - 17) - 1` keeps the error within that of rounding to 16 bits.
#[derive(Clone, Copy)]
pub struct Near<'a> {
    /// Same layout as `Input::samples`; `samples` must lie within
    /// `max_error + 0.5` of them.
    pub targets: &'a [f64],
    /// At most 32767.
    pub max_error: u16,
}

impl Near<'_> {
    fn step(&self) -> i64 {
        2 * self.max_error as i64 + 1
    }
}

/// Measurements kept when thinning each ring to `step` degrees, with the
/// thinned rings.
fn thin(input: &Input, lay: &Layout, step: f32) -> Result<(Vec<Ring>, Vec<usize>), Error> {
    if !(step.is_finite() && step > 0.0 && step <= 360.0) {
        return Err(Error::InvalidInput("azimuth_step must be in (0, 360]"));
    }
    let mut rings = Vec::with_capacity(input.rings.len());
    let mut kept = Vec::new();
    for (r, ring) in input.rings.iter().enumerate() {
        let n = ring.count;
        let ratio = step as f64 * n as f64 / 360.0;
        let stride = if ratio <= 1.0 + 1e-6 {
            1
        } else {
            let s = ratio.round();
            if (ratio - s).abs() > 1e-4 || n % s as usize != 0 {
                return Err(Error::InvalidInput(
                    "azimuth_step is not a whole multiple of a ring's spacing",
                ));
            }
            s as usize
        };
        rings.push(Ring {
            elevation: ring.elevation,
            count: n / stride,
        });
        kept.extend((0..n).step_by(stride).map(|k| lay.ring_start[r] + k));
    }
    Ok((rings, kept))
}

fn gather<T: Copy>(data: &[T], kept: &[usize], block: usize) -> Vec<T> {
    kept.iter()
        .flat_map(|&m| data[m * block..][..block].iter().copied())
        .collect()
}

/// Lag maximising the correlation of `x[n]` with `nb[n - lag]`. Ties go to the
/// smallest lag.
fn best_lag(x: &[i32], nb: &[i32], max_lag: i32) -> i32 {
    let mut best = (i64::MIN, 0);
    for lag in -max_lag..=max_lag {
        let mut c = 0i64;
        for (n, &v) in x.iter().enumerate() {
            let j = n as i64 - lag as i64;
            if (0..nb.len() as i64).contains(&j) {
                c += v as i64 * nb[j as usize] as i64;
            }
        }
        if c > best.0 {
            best = (c, lag);
        }
    }
    best.1
}

fn validate(input: &Input, rings: &[Ring], samples: &[i32]) -> Result<Layout, Error> {
    let taps = input.taps;
    if taps == 0 || taps > u16::MAX as usize {
        return Err(Error::InvalidInput("taps must be 1..=65535"));
    }
    if rings.is_empty() || rings.len() > u8::MAX as usize {
        return Err(Error::InvalidInput("ring count must be 1..=255"));
    }
    if rings
        .iter()
        .any(|r| r.count == 0 || r.count > u16::MAX as usize)
    {
        return Err(Error::InvalidInput("azimuth count must be 1..=65535"));
    }
    input.params.validate(taps).map_err(Error::InvalidInput)?;
    if input.text.len() > u16::MAX as usize
        || input
            .text
            .iter()
            .any(|(k, v)| k.is_empty() || k.len() > 255 || v.len() > u32::MAX as usize)
    {
        return Err(Error::InvalidInput(
            "text: at most 65535 fields, keys 1-255 bytes",
        ));
    }
    if input.scale_log2 > 30 {
        return Err(Error::InvalidInput("scale_log2 must be <= 30"));
    }
    let lay = Layout::new(
        taps,
        rings.to_vec(),
        Bounds(input.params.pred_bounds.clone()),
        Bounds(input.params.ctx_bounds.clone()),
    );
    check_size(lay.len(), taps, &input.params).map_err(Error::InvalidInput)?;
    if samples.len() != lay.len() * 2 * taps {
        return Err(Error::InvalidInput(
            "samples length != measurements * 2 * taps",
        ));
    }
    if samples.iter().any(|&s| sample_bits(s) > MAX_BITS) {
        return Err(Error::InvalidInput("samples must fit in 24 signed bits"));
    }
    Ok(lay)
}

/// Signed bits needed to hold `s`.
fn sample_bits(s: i32) -> u8 {
    let m = if s < 0 { !s } else { s };
    (33 - m.leading_zeros()) as u8
}

/// Pack a set. The right ear is dropped when it is the exact azimuth mirror of
/// the left.
pub fn encode(input: &Input) -> Result<Vec<u8>, Error> {
    let lay = validate(input, &input.rings, input.samples)?;
    if let Some(near) = &input.near {
        let bound = near.max_error as f64 + 0.5;
        let ok = near.max_error <= 32767
            && near.targets.len() == input.samples.len()
            && near
                .targets
                .iter()
                .zip(input.samples)
                .all(|(&t, &s)| t.is_finite() && (t - s as f64).abs() <= bound);
        if !ok {
            return Err(Error::InvalidInput(
                "near: max_error <= 32767; finite targets within max_error + 0.5 of samples",
            ));
        }
    }
    let targets = input.near.map(|n| (n.targets, n.step()));
    match input.azimuth_step {
        None => encode_set(input, &lay, &input.rings, input.samples, targets),
        Some(step) => {
            let (rings, kept) = thin(input, &lay, step)?;
            let block = 2 * input.taps;
            let samples = gather(input.samples, &kept, block);
            let thinned = targets.map(|(t, tol)| (gather(t, &kept, block), tol));
            let lay = validate(input, &rings, &samples)?;
            encode_set(
                input,
                &lay,
                &rings,
                &samples,
                thinned.as_ref().map(|(t, tol)| (t.as_slice(), *tol)),
            )
        }
    }
}

fn encode_set(
    input: &Input,
    lay: &Layout,
    rings: &[Ring],
    samples: &[i32],
    near: Option<(&[f64], i64)>,
) -> Result<Vec<u8>, Error> {
    let (len, taps) = (lay.len(), lay.taps);
    let ir = |m: usize, ear: usize| &samples[(2 * m + ear) * taps..][..taps];
    // With targets, the targets must mirror too, or the derived right ear could
    // leave its tolerance.
    let mirrored = (0..len).all(|m| ir(m, 1) == ir(lay.mirror(m), 0))
        && near.is_none_or(|(t, _)| {
            (0..len)
                .all(|m| t[(2 * m + 1) * taps..][..taps] == t[2 * lay.mirror(m) * taps..][..taps])
        });
    let ears = if mirrored { 1 } else { 2 };
    let mut coded: Vec<i32> = (0..ears)
        .flat_map(|e| (0..len).flat_map(move |m| ir(m, e).iter().copied()))
        .collect();
    let targets: Option<(Vec<f64>, i64)> = near.map(|(t, q)| {
        let v = (0..ears)
            .flat_map(|e| {
                (0..len).flat_map(move |m| t[(2 * m + e) * taps..][..taps].iter().copied())
            })
            .collect();
        (v, q)
    });
    let step = targets.as_ref().map_or(1, |(_, q)| *q);
    // Chosen values stay within the input's width, so the header can be
    // written after coding with the same `bits` the predictor used.
    let bits = coded.iter().map(|&s| sample_bits(s)).max().unwrap_or(1);
    let (lo, hi) = (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1);

    let p = &input.params;
    let max_lag = p.max_lag as i32;
    let mut e = Encoder::new(p.rate);
    let mut model = Model::new(p, lay.ctx.regions());
    let mut pred = Predictor::new(p, 2 * lay.pred.regions(), bits);
    let mut lag_probs = [Prob::default(); 32];
    let mut x = vec![0i32; taps];
    for ear in 0..ears {
        let base = ear * len * taps;
        for m in lay.order() {
            let at = base + m * taps;
            {
                let orig = &coded[at..][..taps];
                let srcs = lay.sources(m);
                let srcs: [Option<Src>; NSRC] = std::array::from_fn(|i| {
                    srcs[i].map(|s| {
                        let nb = &coded[base + s * taps..][..taps];
                        Src {
                            ir: nb,
                            lag: best_lag(orig, nb, max_lag),
                        }
                    })
                });
                for s in srcs.iter().flatten() {
                    e.tree(&mut lag_probs, 5, (s.lag + max_lag) as u32);
                }
                pred.begin_ir();
                let slot_base = lay.pass(m) * lay.pred.regions();
                for n in 0..taps {
                    let p = pred.predict(slot_base + lay.pred.region(n), &x[..n], n, &srcs);
                    // Quantized residual. The decoder rebuilds `p + q * r`,
                    // clamped to the sample range (which only moves toward
                    // the target, since the target is clamped into range
                    // first). With `q == 1` the decoder does not clamp, and
                    // the in-range target keeps `p + r` in range by itself.
                    let (r, y) = match &targets {
                        None => (orig[n] - p, orig[n]),
                        Some((t, q)) => {
                            let t = t[at + n].clamp(lo as f64, hi as f64);
                            let r = ((t - p as f64) / *q as f64).round() as i64;
                            (r as i32, (p as i64 + q * r).clamp(lo, hi) as i32)
                        }
                    };
                    model.encode(&mut e, lay.ctx.region(n), r);
                    pred.update(y);
                    x[n] = y;
                }
            }
            coded[at..][..taps].copy_from_slice(&x);
        }
    }
    let payload = e.finish();
    let len =
        u32::try_from(payload.len()).map_err(|_| Error::InvalidInput("payload over 4 GiB"))?;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.extend_from_slice(&input.sample_rate.to_le_bytes());
    out.extend_from_slice(&(taps as u16).to_le_bytes());
    out.push(ears as u8);
    out.push(input.scale_log2);
    out.push(bits);
    out.extend_from_slice(&(step as u16).to_le_bytes());
    out.extend_from_slice(&input.distance.to_le_bytes());
    out.push(rings.len() as u8);
    for r in rings {
        out.extend_from_slice(&r.elevation.to_le_bytes());
        out.extend_from_slice(&(r.count as u16).to_le_bytes());
    }
    p.write(&mut out);
    out.extend_from_slice(&fnv1a(coded.iter().copied()).to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend(payload);
    out.extend_from_slice(&(input.text.len() as u16).to_le_bytes());
    for (k, v) in &input.text {
        out.push(k.len() as u8);
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    Ok(out)
}
