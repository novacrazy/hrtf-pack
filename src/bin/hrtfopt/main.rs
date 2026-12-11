//! `hrtfopt`: losslessly pack a SOFA HRIR set into an hrtf-pack stream,
//! searching the codec parameters for the smallest output (OptiPNG-style).

mod merge;
mod sofa;
mod tune;

use std::time::Instant;

use argh::FromArgs;
use hrtf_pack::{Input, Near, Params, Ring, decode, encode};

#[derive(FromArgs)]
/// Losslessly pack a SOFA (SimpleFreeFieldHRIR) set into an .hrtp stream,
/// tuning the codec for the smallest size. The result is decoded and checked
/// sample-for-sample before it is written.
struct Args {
    /// input .sofa file
    #[argh(positional)]
    input: String,

    /// output path (default: the input path with an .hrtp extension)
    #[argh(option, short = 'o')]
    output: Option<String>,

    /// optimization level: 0 = no search, 1 = forgetting factor and region
    /// bounds, 2 = all parameters (default), 3 = wider moves
    #[argh(option, short = 'O', default = "2")]
    level: u8,

    /// thin every ring to this azimuth spacing in degrees before packing
    #[argh(option)]
    azimuth_step: Option<f32>,

    /// make the set L/R symmetric: "left" or "right" mirror that ear, "merge"
    /// averages both ears' responses after fractional-delay alignment, and
    /// "merge-minphase" uses the minimum phase of the mean log magnitude at the
    /// mean onset delay (onsets are unreliable on near-linear-phase sets)
    #[argh(option)]
    symmetrize: Option<String>,

    /// drop measurements that are not on a ring's uniform azimuth grid
    /// (otherwise their presence is an error)
    #[argh(switch)]
    drop_off_grid: bool,

    /// tune on a copy thinned to this azimuth spacing, then pack the full set
    /// with the tuned parameters (faster for dense sets, but the best
    /// forgetting factor depends on grid density, so results can be worse)
    #[argh(option)]
    tune_step: Option<f32>,

    /// worker threads (default: all cores)
    #[argh(option, short = 'j')]
    jobs: Option<usize>,

    /// report only, write nothing
    #[argh(switch, short = 'n')]
    dry_run: bool,

    /// extra text field to store, as key=value (repeatable), added after the
    /// SOFA file's global attributes, which are always copied
    #[argh(option)]
    text: Vec<String>,

    /// near-lossless: let each sample deviate up to max_error + 0.5 source
    /// LSBs from its (merged) value, saving about log2(2 * max_error + 1)
    /// bits per sample (127 on 24-bit data matches 16-bit rounding error)
    #[argh(option)]
    max_error: Option<u16>,
}

/// Early-onset estimate: 5th percentile over IRs of the first tap reaching
/// 10% of that IR's peak.
fn onset(samples: &[i32], taps: usize) -> i32 {
    let mut on: Vec<usize> = samples
        .chunks_exact(taps)
        .map(|ir| {
            let peak = ir.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            ir.iter()
                .position(|v| v.unsigned_abs() * 10 >= peak.max(1))
                .unwrap_or(0)
        })
        .collect();
    on.sort_unstable();
    on[on.len() / 20] as i32
}

/// Checks every decoded direction against the source: exactly, or within
/// `bound` of the targets for near-lossless packing. Returns the direction
/// count and, for near-lossless, the worst and RMS error in sample units.
fn verify(
    rings: &[Ring],
    samples: &[i32],
    near: Option<(&[f64], f64)>,
    taps: usize,
    rate: f64,
    text: &[(String, String)],
    packed: &[u8],
) -> Result<(usize, f64, f64), String> {
    let h = decode(packed).map_err(|e| format!("decode failed: {e}"))?;
    if h.text != text {
        return Err("text fields did not round-trip".into());
    }
    let block = 2 * taps;
    let (mut worst, mut sq, mut count) = (0.0f64, 0.0f64, 0usize);
    let merger = merge::Merger::new(taps);
    let mut fid = Vec::new();
    for (m, (az, el)) in h.directions().enumerate() {
        let mut start = 0;
        let mut src = None;
        for r in rings {
            if r.elevation == el {
                src = Some(start + (az as f64 * r.count as f64 / 360.0).round() as usize);
            }
            start += r.count;
        }
        let src = src.ok_or("decoded ring missing from input")?;
        let got = &h.samples[m * block..][..block];
        match near {
            None => {
                if got != &samples[src * block..][..block] {
                    return Err(format!("round-trip mismatch at direction {m}"));
                }
            }
            Some((targets, bound)) => {
                for (&y, &t) in got.iter().zip(&targets[src * block..][..block]) {
                    let e = (y as f64 - t).abs();
                    if e > bound {
                        return Err(format!(
                            "direction {m}: error {e} exceeds the bound {bound}"
                        ));
                    }
                    worst = worst.max(e);
                    sq += e * e;
                    count += 1;
                }
                for ear in 0..2 {
                    let o = ear * taps;
                    fid.push(merger.fidelity(
                        &got[o..][..taps],
                        &targets[src * block + o..][..taps],
                        rate,
                    ));
                }
            }
        }
    }
    if !fid.is_empty() {
        let (s50, _, _) = quantiles(fid.iter().map(|f| f.0).collect());
        let smin = fid.iter().map(|f| f.0).fold(f64::INFINITY, f64::min);
        let (a50, a90, _) = quantiles(fid.iter().map(|f| f.1).collect());
        let (x50, x90, xmax) = quantiles(fid.iter().map(|f| f.2).collect());
        let w = fid
            .iter()
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .expect("nonempty");
        println!(
            "  error vs unquantized, per IR: SNR median {s50:.1} / min {smin:.1} dB; \
             magnitude response deviation 0.2-20 kHz: mean {a50:.3} (p90 {a90:.3}) dB, \
             largest per IR median {x50:.2} / p90 {x90:.2} / max {xmax:.2} dB \
             (at {:.0} Hz, where that IR is {:.1} dB below its peak)",
            w.3, w.4
        );
    }
    Ok((h.len(), worst, (sq / count.max(1) as f64).sqrt()))
}

fn quantiles(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
    (q(0.5), q(0.9), q(1.0))
}

/// Makes the set exactly L/R symmetric: `right(d)` becomes `left(mirror(d))`.
/// Returns the rounded samples and the unrounded targets.
fn symmetrize(
    rings: &[Ring],
    samples: &[i32],
    taps: usize,
    how: &str,
    scale_log2: u8,
    rate: f64,
    jobs: usize,
) -> Result<(Vec<i32>, Vec<f64>), String> {
    let mut mirror = Vec::new();
    let mut start = 0;
    for r in rings {
        mirror.extend((0..r.count).map(|k| start + (r.count - k) % r.count));
        start += r.count;
    }
    let ir = |m: usize, ear: usize| &samples[(2 * m + ear) * taps..][..taps];
    let float = |x: &[i32]| x.iter().map(|&v| v as f64).collect::<Vec<f64>>();
    // New left ear for every direction, before rounding.
    let left: Vec<Vec<f64>> = match how {
        "left" => (0..mirror.len()).map(|m| float(ir(m, 0))).collect(),
        "right" => (0..mirror.len()).map(|m| float(ir(mirror[m], 1))).collect(),
        "merge" | "merge-minphase" => {
            let mode = if how == "merge" {
                merge::Mode::Aligned
            } else {
                merge::Mode::MinPhase
            };
            let merger = merge::Merger::new(taps);
            let idx: Vec<usize> = (0..mirror.len()).collect();
            let merged = tune::par_map(&idx, jobs, |&m| {
                merger.merge(ir(m, 0), ir(mirror[m], 1), mode, rate)
            });
            let (lo, hi) = (
                -((1i64 << scale_log2) as f64),
                ((1i64 << scale_log2) - 1) as f64,
            );
            let stats: Vec<merge::Stats> = merged.iter().map(|(_, s)| *s).collect();
            let (d50, d90, dmax) = quantiles(stats.iter().map(|s| s.delay_diff.abs()).collect());
            let (m50, m90, mmax) = quantiles(stats.iter().map(|s| s.mag_diff_db).collect());
            let (_, _, tmax) = quantiles(stats.iter().map(|s| s.truncated).collect());
            println!(
                "merged ears ({how}): L/R relative delay median {d50:.2} / p90 {d90:.2} / max {dmax:.2} samples; \
                 magnitude difference median {m50:.2} / p90 {m90:.2} / max {mmax:.2} dB; \
                 truncated energy max {:.2e}",
                tmax
            );
            merged
                .into_iter()
                .map(|(h, _)| h.iter().map(|&v| v.clamp(lo, hi)).collect())
                .collect()
        }
        _ => return Err("--symmetrize takes left, right, merge or merge-minphase".into()),
    };
    let mut targets = vec![0.0f64; samples.len()];
    for m in 0..mirror.len() {
        targets[2 * m * taps..][..taps].copy_from_slice(&left[m]);
        targets[(2 * m + 1) * taps..][..taps].copy_from_slice(&left[mirror[m]]);
    }
    let out: Vec<i32> = targets.iter().map(|&v| v.round() as i32).collect();

    // Binaural cues against the symmetric target (each cue averaged with its
    // mirrored, sign-flipped counterpart from the original set).
    let merger = merge::Merger::new(taps);
    let idx: Vec<usize> = (0..mirror.len()).collect();
    let cues = |set: &[i32]| {
        tune::par_map(&idx, jobs, |&m| {
            let l = &set[2 * m * taps..][..taps];
            let r = &set[(2 * m + 1) * taps..][..taps];
            let energy = |x: &[i32]| x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().max(1.0);
            (
                merger.itd(l, r, rate),
                10.0 * (energy(l) / energy(r)).log10(),
            )
        })
    };
    let (orig, new) = (cues(samples), cues(&out));
    let itd_err: Vec<f64> = (0..mirror.len())
        .map(|m| (new[m].0 - 0.5 * (orig[m].0 - orig[mirror[m]].0)).abs())
        .collect();
    let ild_err: Vec<f64> = (0..mirror.len())
        .map(|m| (new[m].1 - 0.5 * (orig[m].1 - orig[mirror[m]].1)).abs())
        .collect();
    let worst = (0..mirror.len())
        .max_by(|&a, &b| itd_err[a].total_cmp(&itd_err[b]))
        .unwrap_or(0);
    let worst_dir = {
        let mut m = worst;
        let mut dir = (0.0, 0.0);
        for r in rings {
            if m < r.count {
                dir = (360.0 * m as f64 / r.count as f64, r.elevation as f64);
                break;
            }
            m -= r.count;
        }
        dir
    };
    let (i50, i90, imax) = quantiles(itd_err);
    let (l50, l90, lmax) = quantiles(ild_err);
    let us = 1e6 / rate;
    println!(
        "symmetrized ({how}): ITD error vs symmetric target median {:.1} / p90 {:.1} / max {:.1} us; \
         ILD error median {l50:.2} / p90 {l90:.2} / max {lmax:.2} dB; worst ITD at az {:.1} el {:.1} \
         (original {:.1} us, mirrored {:.1} us)",
        i50 * us,
        i90 * us,
        imax * us,
        worst_dir.0,
        worst_dir.1,
        orig[worst].0 * us,
        orig[mirror[worst]].0 * us
    );
    Ok((out, targets))
}

fn describe(p: &Params) -> String {
    format!(
        "lambda {} own {} window {} stage2 {} rate {} avg_shift {} mantissa {} pred {:?} ctx {:?}",
        p.lambda,
        p.own,
        p.window,
        p.stage2_order,
        p.rate,
        p.avg_shift,
        p.mantissa_bits,
        p.pred_bounds,
        p.ctx_bounds
    )
}

fn run(args: Args) -> Result<(), String> {
    let t0 = Instant::now();
    let in_size = std::fs::metadata(&args.input).map(|m| m.len()).unwrap_or(0);
    let s = sofa::load(&args.input)?;
    let (pcm, scale_log2) = sofa::to_pcm(&s.ir)?;
    let g = sofa::grid(&s.dirs)?;
    if g.dropped > 0 && !args.drop_off_grid {
        return Err(format!(
            "{} of {} measurements are off the uniform ring grids; \
             pass --drop-off-grid to pack the remaining {}",
            g.dropped,
            s.dirs.len(),
            g.order.len()
        ));
    }
    let taps = s.taps;
    let block = 2 * taps;
    let mut samples: Vec<i32> = Vec::with_capacity(g.order.len() * block);
    for &i in &g.order {
        samples.extend_from_slice(&pcm[i * block..][..block]);
    }
    let jobs = args
        .jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    // Unrounded values to approximate in near-lossless mode.
    let mut targets: Vec<f64> = samples.iter().map(|&v| v as f64).collect();
    if let Some(how) = &args.symmetrize {
        (samples, targets) = symmetrize(
            &g.rings,
            &samples,
            taps,
            how,
            scale_log2,
            s.sample_rate,
            jobs,
        )?;
    }
    let near = args.max_error.map(|max_error| Near {
        targets: &targets,
        max_error,
    });
    println!(
        "{}: {} directions in {} rings ({} dropped), {} taps at {} Hz, {}-bit, {} m",
        args.input,
        g.order.len(),
        g.rings.len(),
        g.dropped,
        taps,
        s.sample_rate,
        scale_log2 + 1,
        s.distance
    );

    // SOFA global attributes, then a note of what was changed (Apache 2.0 and
    // similar licences ask for modified files to say so), then user fields.
    let mut text: Vec<(String, String)> = s
        .attributes
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut changes = Vec::new();
    if g.dropped > 0 {
        changes.push(format!("dropped {} off-grid measurements", g.dropped));
    }
    if let Some(side) = &args.symmetrize {
        changes.push(match side.as_str() {
            "merge" => "made L/R symmetric by averaging both ears' delay-aligned responses".into(),
            "merge-minphase" => "made L/R symmetric by merging both ears (minimum phase of the \
                                 mean log magnitude at the mean onset delay)"
                .into(),
            _ => format!("made L/R symmetric by mirroring the {side} ear"),
        });
    }
    if let Some(step) = args.azimuth_step {
        changes.push(format!("thinned rings to {step} deg azimuth spacing"));
    }
    if let Some(me) = args.max_error {
        changes.push(format!(
            "near-lossless: samples within {} of 2^-{scale_log2} of the source values",
            me as f64 + 0.5
        ));
    }
    if !changes.is_empty() {
        text.push(("hrtf-pack:Modified".into(), changes.join("; ")));
    }
    for kv in &args.text {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| format!("--text {kv:?}: expected key=value"))?;
        text.push((k.to_string(), v.to_string()));
    }

    let onset = onset(&samples, taps);
    let base = Input {
        sample_rate: s.sample_rate.round() as u32,
        taps,
        rings: g.rings.clone(),
        distance: s.distance as f32,
        scale_log2,
        samples: &samples,
        params: Params::default(),
        azimuth_step: args.azimuth_step,
        text: Vec::new(),
        near,
    };
    let tune_step = args.tune_step.or(args.azimuth_step);
    // Text adds the same bytes to every candidate, so tuning leaves it out.
    let packed_size = |k: &tune::Knobs| {
        encode(&Input {
            rings: base.rings.clone(),
            params: tune::params(k, onset, taps),
            azimuth_step: tune_step,
            text: Vec::new(),
            ..base
        })
        .map(|v| v.len())
    };
    let t = Instant::now();
    // The starting point runs outside the search, so a rejected input reports
    // the encoder's error. Inside the search a failing candidate is just skipped.
    let first = packed_size(&tune::START_KNOBS).map_err(|e| e.to_string())?;
    let eval = |k: &tune::Knobs| packed_size(k).ok();
    let found = tune::search(args.level, jobs, first, eval, |round, size, _| {
        println!("  round {round}: {size} bytes");
    });
    println!(
        "searched {} configurations in {} rounds ({:.1?}, {} threads); best {} bytes",
        found.evaluated,
        found.rounds,
        t.elapsed(),
        jobs,
        found.best_size
    );

    let params = tune::params(&found.best, onset, taps);
    let packed = encode(&Input {
        rings: base.rings.clone(),
        params: params.clone(),
        text: text.clone(),
        ..base
    })
    .map_err(|e| e.to_string())?;
    let t = Instant::now();
    let bound = args.max_error.map(|me| me as f64 + 0.5);
    let (n, worst, rms) = verify(
        &g.rings,
        &samples,
        bound.map(|b| (targets.as_slice(), b)),
        taps,
        s.sample_rate,
        &text,
        &packed,
    )?;
    let decode_time = t.elapsed();
    let bits = packed.len() as f64 * 8.0 / (n * taps) as f64;
    let fidelity = match bound {
        None => "round trip exact".to_string(),
        Some(b) => {
            let db = |e: f64| 20.0 * (e / (1u64 << scale_log2) as f64).log10();
            format!(
                "within bound {b} (worst {worst:.2}, RMS {rms:.2} = {:.1} dBFS)",
                db(rms)
            )
        }
    };
    println!(
        "packed {} directions: {} bytes ({:.2} bits/sample per ear, {:.1}x smaller than the SOFA file), \
         decode {:.1?}, {fidelity}",
        n,
        packed.len(),
        bits,
        in_size as f64 / packed.len() as f64,
        decode_time
    );
    println!("  {}", describe(&params));
    let text_bytes: usize = text.iter().map(|(k, v)| 5 + k.len() + v.len()).sum();
    println!("  {} text fields ({} bytes)", text.len(), text_bytes + 2);
    if let Some(l) = s.attributes.get("License") {
        println!("  license: {l}");
    }
    if !args.dry_run {
        let out = args.output.unwrap_or_else(|| {
            let p = std::path::Path::new(&args.input);
            p.with_extension("hrtp").to_string_lossy().into_owned()
        });
        std::fs::write(&out, &packed).map_err(|e| format!("{out}: {e}"))?;
        println!("wrote {out} ({:.1?} total)", t0.elapsed());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run(argh::from_env()) {
        eprintln!("hrtfopt: {e}");
        std::process::exit(1);
    }
}
