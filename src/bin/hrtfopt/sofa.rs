//! SOFA (SimpleFreeFieldHRIR) loading and conversion to an exact ring grid.
//!
//! Datasets are read as raw bytes through sofar's HDF5 parser, so f64 samples
//! are checked for exactness before any conversion.

use std::collections::BTreeMap;

use hrtf_pack::Ring;
use sofar::hdf::{self, DataFormat, DataObject};

pub struct Sofa {
    pub sample_rate: f64,
    pub taps: usize,
    pub distance: f64,
    /// `[measurement][ear][tap]`.
    pub ir: Vec<f64>,
    /// (azimuth, elevation) in degrees, azimuth in [0, 360).
    pub dirs: Vec<(f64, f64)>,
    pub attributes: BTreeMap<String, String>,
}

type Res<T> = Result<T, String>;

fn child(parsed: &hdf::ParsedHdf, name: &str) -> Res<DataObject> {
    parsed
        .get_child(name)
        .ok_or_else(|| format!("missing dataset {name}"))?
        .map_err(|e| format!("parsing {name}: {e}"))
}

/// Dataset values as f64, exactly (f32 and integer data widen losslessly).
fn values(obj: &DataObject) -> Res<Vec<f64>> {
    let class = obj.dt.class_and_version & 0x0F;
    let size = obj.dt.size as usize;
    let d = &obj.data;
    let v = match (class, size) {
        (1, 8) => d
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        (1, 4) => d
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b) as f64)
            .collect(),
        // Fixed-point class bit field bit 3 marks signed data.
        (0, 4) if obj.dt.class_bit_field & 0x08 != 0 => d
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as f64)
            .collect(),
        (0, 4) => d
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b) as f64)
            .collect(),
        _ => return Err(format!("{}: unsupported data type", obj.name)),
    };
    if let Some(DataFormat::Float { bit_offset, .. }) = &obj.dt.data_fmt
        && *bit_offset != 0
    {
        return Err(format!("{}: unsupported float layout", obj.name));
    }
    // HDF5 byte-order bit (class bit field bit 0): big-endian is not handled.
    if obj.dt.class_bit_field & 1 != 0 {
        return Err(format!("{}: big-endian data not supported", obj.name));
    }
    Ok(v)
}

fn attr<'a>(obj: &'a DataObject, name: &str) -> Option<&'a str> {
    obj.parsed_attributes
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.value.as_deref())
}

pub fn load(path: &str) -> Res<Sofa> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let parsed =
        hdf::parse_with_children(&bytes).map_err(|e| format!("{path}: not HDF5/SOFA: {e}"))?;
    let attributes: BTreeMap<String, String> = parsed
        .root
        .parsed_attributes
        .iter()
        .filter_map(|a| a.value.clone().map(|v| (a.name.clone(), v)))
        .collect();
    match attributes.get("SOFAConventions").map(String::as_str) {
        Some("SimpleFreeFieldHRIR") => {}
        other => return Err(format!("expected SimpleFreeFieldHRIR, found {other:?}")),
    }

    let pos_obj = child(&parsed, "SourcePosition")?;
    let pos = values(&pos_obj)?;
    let m = pos.len() / 3;
    let cartesian = attr(&pos_obj, "Type").is_some_and(|t| t.eq_ignore_ascii_case("cartesian"));
    let ir_obj = child(&parsed, "Data.IR")?;
    let dims: Vec<u64> = ir_obj.ds.dimension_size.iter().copied().collect();
    let &[dm, dr, dn] = dims.as_slice() else {
        return Err(format!(
            "Data.IR has {} dimensions; need [M, R, N]",
            dims.len()
        ));
    };
    if m == 0 || dm as usize != m || dr != 2 || dn == 0 {
        return Err(format!(
            "Data.IR is [{dm}, {dr}, {dn}] for {m} directions; need [{m}, 2, N] with N > 0"
        ));
    }
    let taps = dn as usize;
    let ir = values(&ir_obj)?;
    if ir.len() != m * 2 * taps {
        return Err(format!(
            "Data.IR holds {} values, but its dimensions say {}",
            ir.len(),
            m * 2 * taps
        ));
    }
    let rate = values(&child(&parsed, "Data.SamplingRate")?)?;
    let sample_rate = *rate.first().ok_or("empty Data.SamplingRate")?;
    // An unreadable Data.Delay is an error too, never silently ignored.
    if let Some(delay) = parsed.get_child("Data.Delay") {
        let delay = delay.map_err(|e| format!("parsing Data.Delay: {e}"))?;
        if values(&delay)?.iter().any(|&d| d != 0.0) {
            return Err("non-zero Data.Delay is not supported".into());
        }
    }

    let mut dirs = Vec::with_capacity(m);
    let mut distance = None;
    for p in pos.as_chunks::<3>().0 {
        let (az, el, r) = if cartesian {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            (
                p[1].atan2(p[0]).to_degrees(),
                (p[2] / r).asin().to_degrees(),
                r,
            )
        } else {
            (p[0], p[1], p[2])
        };
        let r = (r * 1e4).round() / 1e4;
        match distance {
            None => distance = Some(r),
            Some(d) if d != r => return Err(format!("several source distances ({d} and {r} m)")),
            _ => {}
        }
        dirs.push((az.rem_euclid(360.0), el));
    }
    Ok(Sofa {
        sample_rate,
        taps,
        distance: distance.unwrap_or(1.0),
        ir,
        dirs,
        attributes,
    })
}

/// Exact integer samples and their scale (2^-15 or 2^-23).
pub fn to_pcm(ir: &[f64]) -> Res<(Vec<i32>, u8)> {
    for scale_log2 in [15u8, 23] {
        let s = (1u64 << scale_log2) as f64;
        let ok = ir.iter().all(|&v| {
            let q = v * s;
            q == q.round() && q >= -s && q < s
        });
        if ok {
            return Ok((ir.iter().map(|&v| (v * s) as i32).collect(), scale_log2));
        }
    }
    Err("samples are not exact 16- or 24-bit PCM; lossless packing needs integer data".into())
}

pub struct Grid {
    pub rings: Vec<Ring>,
    /// SOFA measurement index for each grid point, in ring order.
    pub order: Vec<usize>,
    /// Measurements not on any ring's uniform grid.
    pub dropped: usize,
}

fn key(deg: f64) -> i64 {
    (deg * 1e3).round() as i64
}

/// Groups directions into elevation rings and keeps, per ring, the finest
/// uniform azimuth grid starting at 0 whose points were all measured. A ring
/// with a single point (a pole) keeps it whatever its azimuth. A ring with no
/// point at azimuth 0 has no grid, and all of its points count as dropped.
pub fn grid(dirs: &[(f64, f64)]) -> Res<Grid> {
    let mut by_el: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (i, &(_, el)) in dirs.iter().enumerate() {
        by_el.entry(key(el)).or_default().push(i);
    }
    let mut rings = Vec::new();
    let mut order = Vec::new();
    let mut dropped = 0;
    for (el, idx) in by_el {
        let n = if let [only] = idx[..] {
            order.push(only);
            1
        } else {
            let mut at: BTreeMap<i64, usize> = BTreeMap::new();
            for &i in &idx {
                at.entry(key(dirs[i].0) % 360_000).or_insert(i);
            }
            let Some(n) = (1..=at.len())
                .rev()
                .find(|&n| (0..n).all(|k| at.contains_key(&key(360.0 * k as f64 / n as f64))))
            else {
                dropped += idx.len();
                continue;
            };
            for k in 0..n {
                order.push(at[&key(360.0 * k as f64 / n as f64)]);
            }
            n
        };
        dropped += idx.len() - n;
        rings.push(Ring {
            elevation: el as f32 / 1e3,
            count: n,
        });
    }
    if rings.len() > 255 {
        return Err(format!(
            "{} elevation rings; the format allows 255",
            rings.len()
        ));
    }
    Ok(Grid {
        rings,
        order,
        dropped,
    })
}
