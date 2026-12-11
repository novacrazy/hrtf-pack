//! Lossless compression for HRIR sets measured on elevation rings with
//! uniformly spaced azimuths (MIT KEMAR style).
//!
//! Each IR is predicted sample by sample from its own past taps and from
//! lag-aligned taps of already-decoded neighbouring directions, using
//! recursive least squares (one model per tap region and azimuth parity) plus
//! a small NLMS stage on the prediction error. Residuals are range coded with
//! contexts on running magnitude and tap region. When the right ear is the
//! azimuth mirror of the left (as in the MIT KEMAR SOFA conversion), only the
//! left ear is stored.
//!
//! Decoding runs once, typically at startup. The packed MIT KEMAR normal-pinna
//! set (1420 IRs of 512 taps) is 290 KB, against 727 KB for one ear as raw
//! i16 and 425 KB for zstd level 22. Samples may be up to 24 bits wide.

mod decode;
#[cfg(feature = "encode")]
mod encode;
mod layout;
mod params;
mod predict;
mod rc;

pub use decode::{decode, text_fields};
#[cfg(feature = "encode")]
pub use encode::{Input, Near, encode};
pub use layout::Ring;
pub use params::Params;

const MAGIC: &[u8; 4] = b"HRTP";
const VERSION: u8 = 5;
/// Widest supported sample, in bits (24-bit PCM).
const MAX_BITS: u8 = 24;
/// Most samples in a set (both ears), bounding allocation on hostile headers.
const MAX_SAMPLES: usize = 1 << 28;
/// Most RLS matrix entries across all predictor slots (slots times inputs squared).
const MAX_STATE: usize = 1 << 23;
/// Most predictor work per set (samples times inputs squared), bounding decode time.
const MAX_WORK: u64 = 1 << 38;

/// Checks a set's size against the decoder's limits. The encoder applies the same
/// check, so every stream `encode` writes is one `decode` accepts.
pub(crate) fn check_size(
    measurements: usize,
    taps: usize,
    params: &Params,
) -> Result<(), &'static str> {
    let samples = measurements
        .checked_mul(taps)
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n > 0 && n <= MAX_SAMPLES)
        .ok_or("sample count out of range")?;
    let k = params.inputs();
    let slots = 2 * (params.pred_bounds.len() + 1);
    if slots * k * k > MAX_STATE {
        return Err("predictor state too large");
    }
    if samples as u64 * (k * k) as u64 > MAX_WORK {
        return Err("too much predictor work");
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("not an hrtf-pack stream")]
    BadMagic,
    #[error("unsupported format version {0}")]
    UnsupportedVersion(u8),
    #[error("stream truncated")]
    Truncated,
    #[error("invalid header: {0}")]
    InvalidHeader(&'static str),
    #[error("corrupt payload")]
    Corrupt,
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
}

/// A decoded HRIR set.
#[derive(Clone, Debug, PartialEq)]
pub struct Hrtf {
    pub sample_rate: u32,
    pub taps: usize,
    pub rings: Vec<Ring>,
    /// Source distance in metres.
    pub distance: f32,
    /// Samples are `value / 2^scale_log2`, each fitting `bits` signed bits.
    pub scale_log2: u8,
    /// Signed width of the widest sample, in bits (at most 24).
    pub bits: u8,
    /// Residual quantization step: 1 for lossless streams. For near-lossless
    /// ones, every sample is within `step / 2` of the encoder's target.
    pub step: u16,
    /// Codec tuning the set was packed with.
    pub params: Params,
    /// `[measurement][ear (0 = left)][tap]`, measurements in ring order.
    pub samples: Vec<i32>,
    /// Free-form key/value text (licence, title, references, ...), in stored order.
    pub text: Vec<(String, String)>,
}

impl Hrtf {
    pub fn len(&self) -> usize {
        self.samples.len() / (2 * self.taps)
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Raw integer IR of measurement `m`, ear `ear` (0 = left).
    pub fn ir(&self, m: usize, ear: usize) -> &[i32] {
        let o = (2 * m + ear) * self.taps;
        &self.samples[o..o + self.taps]
    }

    /// IR scaled to floating point.
    pub fn ir_f32(&self, m: usize, ear: usize) -> impl Iterator<Item = f32> + '_ {
        let s = 1.0 / (1u32 << self.scale_log2) as f32;
        self.ir(m, ear).iter().map(move |&v| v as f32 * s)
    }

    /// First text field named `key`.
    pub fn text_field(&self, key: &str) -> Option<&str> {
        self.text
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// (azimuth, elevation) in degrees of every measurement, in order.
    pub fn directions(&self) -> impl Iterator<Item = (f32, f32)> + '_ {
        self.rings.iter().flat_map(|r| {
            (0..r.count).map(move |k| (360.0 * k as f32 / r.count as f32, r.elevation))
        })
    }
}

/// The MIT KEMAR normal-pinna set (Gardner and Martin, 1995), packed.
/// Data provided without usage restrictions. Please cite
/// Gardner, W. G., and Martin, K. D. (1995). "HRTF measurements of a KEMAR,"
/// J. Acoust. Soc. Am. 97, 3907-3908.
#[cfg(feature = "mit-kemar")]
pub const MIT_KEMAR_NORMAL_PINNA: &[u8] = include_bytes!("../data/mit_kemar_normal_pinna.hrtp");

fn fnv1a(samples: impl Iterator<Item = i32>) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for s in samples {
        for b in s.to_le_bytes() {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
    }
    h
}
