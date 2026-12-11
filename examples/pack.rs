//! Packs a ring-ordered dump and verifies the round trip.
//!
//! Input is `<dump>.bin` plus `<dump>.rings`, as written by
//! `tools/sofa_to_rings.py`:
//! `cargo run --release --example pack --features encode -- <dump> [out.hrtp]`
//!
//! Without `out.hrtp` it only reports the size, so tuning runs never touch a
//! shipped blob. Any `Params` field can be overridden from the environment for
//! tuning, e.g. `LAMBDA=0.99 OWN=8 PRED_BOUNDS=25,64,128,256`; `AZIMUTH_STEP=5`
//! thins the rings before packing.

use std::str::FromStr;
use std::time::Instant;

use hrtf_pack::{Input, Params, Ring, decode, encode};

struct Sidecar {
    sample_rate: u32,
    taps: usize,
    distance: f32,
    scale_log2: u8,
    rings: Vec<Ring>,
}

fn sidecar(path: &str) -> Result<Sidecar, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<&str> = lines
        .next()
        .ok_or("empty .rings")?
        .split_whitespace()
        .collect();
    let [rate, taps, distance, scale] = head[..] else {
        return Err("first line: rate taps distance scale_log2".into());
    };
    let rings = lines
        .map(|l| {
            let mut it = l.split_whitespace();
            let elevation = it.next().ok_or("ring line")?.parse()?;
            let count = it.next().ok_or("ring line")?.parse()?;
            Ok(Ring { elevation, count })
        })
        .collect::<Result<_, Box<dyn std::error::Error>>>()?;
    Ok(Sidecar {
        sample_rate: rate.parse::<f64>()? as u32,
        taps: taps.parse()?,
        distance: distance.parse()?,
        scale_log2: scale.parse()?,
        rings,
    })
}

fn env<T: FromStr>(name: &str, v: &mut T) {
    if let Ok(s) = std::env::var(name) {
        *v = s.parse().unwrap_or_else(|_| panic!("bad {name}={s}"));
    }
}

fn env_bounds(name: &str, v: &mut Vec<usize>) {
    if let Ok(s) = std::env::var(name) {
        *v = s
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().expect("bound"))
            .collect();
    }
}

fn params_from_env() -> Params {
    let mut p = Params::default();
    env("OWN", &mut p.own);
    env("WINDOW", &mut p.window);
    env("MAX_LAG", &mut p.max_lag);
    env("LAMBDA", &mut p.lambda);
    env("DELTA", &mut p.delta);
    env("STAGE2_ORDER", &mut p.stage2_order);
    env("STAGE2_STEP", &mut p.stage2_step);
    env("RATE", &mut p.rate);
    env("AVG_SHIFT", &mut p.avg_shift);
    env("MANTISSA_BITS", &mut p.mantissa_bits);
    env_bounds("PRED_BOUNDS", &mut p.pred_bounds);
    env_bounds("CTX_BOUNDS", &mut p.ctx_bounds);
    p
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dump = args.next().ok_or("usage: pack <dump> [out.hrtp]")?;
    let out = args.next();
    let s = sidecar(&format!("{dump}.rings"))?;
    let bytes = std::fs::read(format!("{dump}.bin"))?;
    let samples: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect();
    let input = Input {
        sample_rate: s.sample_rate,
        taps: s.taps,
        rings: s.rings,
        distance: s.distance,
        scale_log2: s.scale_log2,
        samples: &samples,
        params: params_from_env(),
        azimuth_step: std::env::var("AZIMUTH_STEP")
            .ok()
            .map(|s| s.parse().expect("AZIMUTH_STEP")),
        text: Vec::new(),
        near: None,
    };
    let t = Instant::now();
    let packed = encode(&input)?;
    println!(
        "encoded {} -> {} bytes in {:?}",
        bytes.len(),
        packed.len(),
        t.elapsed()
    );
    let t = Instant::now();
    let h = decode(&packed)?;
    println!("decoded in {:?}", t.elapsed());
    // Match every decoded direction to its source measurement, so the check
    // also covers thinned sets.
    let block = 2 * input.taps;
    for (m, (az, el)) in h.directions().enumerate() {
        let mut start = 0;
        let mut src = None;
        for r in &input.rings {
            if r.elevation == el {
                let k = (az as f64 * r.count as f64 / 360.0).round() as usize;
                src = Some(start + k);
            }
            start += r.count;
        }
        let src = src.ok_or("decoded ring not in input")?;
        if h.samples[m * block..][..block] != samples[src * block..][..block] {
            return Err(format!("roundtrip mismatch at direction {m}").into());
        }
    }
    println!("roundtrip exact ({} directions)", h.len());
    if let Some(out) = out {
        std::fs::write(&out, &packed)?;
        println!("wrote {out}");
    }
    Ok(())
}
