use crate::layout::{Bounds, Layout, Ring};
use crate::params::{NSRC, Params};
use crate::predict::{Predictor, Src};
use crate::rc::{Decoder, Model, Prob};
use crate::{Error, Hrtf, MAGIC, MAX_BITS, VERSION, check_size, fnv1a};

pub(crate) struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.0.len() < n {
            return Err(Error::Truncated);
        }
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        Ok(h)
    }
    pub fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("2 bytes"),
        ))
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    fn f32(&mut self) -> Result<f32, Error> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub fn f64(&mut self) -> Result<f64, Error> {
        Ok(f64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
}

struct Header {
    sample_rate: u32,
    ears: usize,
    scale_log2: u8,
    bits: u8,
    step: u16,
    distance: f32,
    params: Params,
    layout: Layout,
    checksum: u32,
    payload_len: usize,
}

fn header(r: &mut Reader) -> Result<Header, Error> {
    if r.take(4)? != MAGIC {
        return Err(Error::BadMagic);
    }
    let v = r.u8()?;
    if v != VERSION {
        return Err(Error::UnsupportedVersion(v));
    }
    let sample_rate = r.u32()?;
    let taps = r.u16()? as usize;
    let ears = r.u8()? as usize;
    let scale_log2 = r.u8()?;
    let bits = r.u8()?;
    let step = r.u16()?;
    let distance = r.f32()?;
    if taps == 0
        || !(1..=2).contains(&ears)
        || scale_log2 > 30
        || !(1..=MAX_BITS).contains(&bits)
        || step == 0
    {
        return Err(Error::InvalidHeader("taps, ears, scale, bits or step"));
    }
    let mut rings = Vec::new();
    for _ in 0..r.u8()? {
        let elevation = r.f32()?;
        let count = r.u16()? as usize;
        if count == 0 {
            return Err(Error::InvalidHeader("empty ring"));
        }
        rings.push(Ring { elevation, count });
    }
    let params = Params::read(r, taps)?;
    let checksum = r.u32()?;
    let payload_len = r.u32()? as usize;
    let layout = Layout::new(
        taps,
        rings,
        Bounds(params.pred_bounds.clone()),
        Bounds(params.ctx_bounds.clone()),
    );
    check_size(layout.len(), taps, &params).map_err(Error::InvalidHeader)?;
    Ok(Header {
        sample_rate,
        ears,
        scale_log2,
        bits,
        step,
        distance,
        params,
        layout,
        checksum,
        payload_len,
    })
}

/// Text fields: count u16, then per field a key (u8 length + UTF-8) and a
/// value (u32 length + UTF-8). Must end the stream.
fn text(r: &mut Reader) -> Result<Vec<(String, String)>, Error> {
    let utf8 = |b: &[u8]| {
        String::from_utf8(b.to_vec()).map_err(|_| Error::InvalidHeader("text field is not UTF-8"))
    };
    let n = r.u16()?;
    let mut fields = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let klen = r.u8()? as usize;
        let key = utf8(r.take(klen)?)?;
        let vlen = r.u32()? as usize;
        let value = utf8(r.take(vlen)?)?;
        fields.push((key, value));
    }
    if !r.0.is_empty() {
        return Err(Error::InvalidHeader("trailing bytes after text fields"));
    }
    Ok(fields)
}

/// Reads only the text fields of a packed set, without decoding the samples.
pub fn text_fields(data: &[u8]) -> Result<Vec<(String, String)>, Error> {
    let mut r = Reader(data);
    let h = header(&mut r)?;
    r.take(h.payload_len)?;
    text(&mut r)
}

/// Decode a packed set.
pub fn decode(data: &[u8]) -> Result<Hrtf, Error> {
    let mut r = Reader(data);
    let h = header(&mut r)?;
    let lay = &h.layout;
    let (len, taps) = (lay.len(), lay.taps);
    let order = lay.order();
    let max_lag = h.params.max_lag as i32;
    let payload = r.take(h.payload_len)?;
    let text = text(&mut r)?;
    let mut d = Decoder::new(payload, h.params.rate);
    let mut model = Model::new(&h.params, lay.ctx.regions());
    let mut pred = Predictor::new(&h.params, 2 * lay.pred.regions(), h.bits);
    let mut lag_probs = [Prob::default(); 32];
    // coded[ear][m][tap]
    let mut coded = vec![0i32; h.ears * len * taps];
    let mut x = vec![0i32; taps];
    let (lo, hi) = (-(1i32 << (h.bits - 1)), (1i32 << (h.bits - 1)) - 1);
    for e in 0..h.ears {
        let base = e * len * taps;
        for &m in &order {
            let mut lags = [0i32; NSRC];
            let srcs = lay.sources(m);
            for (l, s) in lags.iter_mut().zip(&srcs) {
                if s.is_some() {
                    *l = d.tree(&mut lag_probs, 5) as i32 - max_lag;
                    if *l > max_lag {
                        return Err(Error::Corrupt);
                    }
                }
            }
            let srcs: [Option<Src>; NSRC] = std::array::from_fn(|i| {
                srcs[i].map(|s| Src {
                    ir: &coded[base + s * taps..][..taps],
                    lag: lags[i],
                })
            });
            pred.begin_ir();
            let slot_base = lay.pass(m) * lay.pred.regions();
            for n in 0..taps {
                let p = pred.predict(slot_base + lay.pred.region(n), &x[..n], n, &srcs);
                let y = p as i64 + h.step as i64 * model.decode(&mut d, lay.ctx.region(n)) as i64;
                // Lossless streams never leave the range. Near-lossless ones
                // may step past it, and the clamp only moves toward the target.
                let y = if h.step == 1 {
                    if !(lo as i64..=hi as i64).contains(&y) {
                        return Err(Error::Corrupt);
                    }
                    y as i32
                } else {
                    y.clamp(lo as i64, hi as i64) as i32
                };
                x[n] = y;
                pred.update(y);
            }
            coded[base + m * taps..][..taps].copy_from_slice(&x);
            // A valid stream never runs past its payload, so stop early on one
            // that does instead of decoding zeros until the checksum fails.
            if d.overrun() {
                return Err(Error::Corrupt);
            }
        }
    }
    if fnv1a(coded.iter().copied()) != h.checksum {
        return Err(Error::Corrupt);
    }
    let mut samples = vec![0i32; len * 2 * taps];
    for m in 0..len {
        for ear in 0..2 {
            let src = if h.ears == 2 {
                ear * len + m
            } else if ear == 0 {
                m
            } else {
                lay.mirror(m)
            };
            samples[(2 * m + ear) * taps..][..taps].copy_from_slice(&coded[src * taps..][..taps]);
        }
    }
    Ok(Hrtf {
        sample_rate: h.sample_rate,
        taps,
        rings: h.layout.rings.clone(),
        distance: h.distance,
        scale_log2: h.scale_log2,
        bits: h.bits,
        step: h.step,
        params: h.params,
        samples,
        text,
    })
}
