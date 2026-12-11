#![cfg(feature = "encode")]

use hrtf_pack::{Error, Input, Near, Params, Ring, decode, encode};

const TAPS: usize = 64;

fn rings() -> Vec<Ring> {
    [(-10.0, 8), (0.0, 8), (10.0, 6), (20.0, 5), (90.0, 1)]
        .into_iter()
        .map(|(elevation, count)| Ring { elevation, count })
        .collect()
}

/// Deterministic decaying pseudo-random IRs, `[m][ear][tap]`.
fn synth(len: usize, mirrored: bool) -> Vec<i32> {
    let mut s = 0x9e37_79b9u32;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s % 2001) as i32 - 1000
    };
    let mut out = vec![0i32; len * 2 * TAPS];
    for m in 0..len {
        for ear in 0..2 {
            for t in 0..TAPS {
                let env = 30_000 >> (t / 6).min(14);
                out[(2 * m + ear) * TAPS + t] = rnd() * env / 1000;
            }
        }
    }
    if mirrored {
        let rings = rings();
        let mut start = 0;
        for r in &rings {
            for k in 0..r.count {
                let mk = start + (r.count - k) % r.count;
                let src = (2 * mk) * TAPS;
                let dst = (2 * (start + k) + 1) * TAPS;
                let left: Vec<i32> = out[src..src + TAPS].to_vec();
                out[dst..dst + TAPS].copy_from_slice(&left);
            }
            start += r.count;
        }
    }
    out
}

fn input(samples: &[i32]) -> Input<'_> {
    Input {
        sample_rate: 48000,
        taps: TAPS,
        rings: rings(),
        distance: 1.2,
        scale_log2: 15,
        samples,
        // Bounds must stay below the 64 taps used here.
        params: Params {
            pred_bounds: vec![8, 24],
            ctx_bounds: vec![8, 16, 32],
            ..Params::default()
        },
        azimuth_step: None,
        text: Vec::new(),
        near: None,
    }
}

/// Header offset of the params block for `rings()`: magic, version, rate,
/// taps, ears, scale, bits, step, distance, ring count, then 6 bytes per ring.
const PARAMS_OFFSET: usize = 4 + 1 + 4 + 2 + 1 + 1 + 1 + 2 + 4 + 1 + 5 * 6;

fn len() -> usize {
    rings().iter().map(|r| r.count).sum()
}

#[test]
fn roundtrip_mirrored_and_stereo() {
    for mirrored in [true, false] {
        let samples = synth(len(), mirrored);
        let packed = encode(&input(&samples)).expect("encode");
        let h = decode(&packed).expect("decode");
        assert_eq!(h.samples, samples, "mirrored={mirrored}");
        assert_eq!(
            (h.sample_rate, h.taps, h.distance, h.scale_log2),
            (48000, TAPS, 1.2, 15)
        );
        assert_eq!(h.rings, rings());
        assert_eq!(h.len(), len());
    }
    // Mirrored input stores one ear, so it must pack smaller than stereo.
    let one = encode(&input(&synth(len(), true))).expect("encode").len();
    let two = encode(&input(&synth(len(), false))).expect("encode").len();
    assert!(one < two, "{one} vs {two}");
}

#[test]
fn custom_params_roundtrip_and_report() {
    let samples = synth(len(), false);
    let base = input(&samples).params;
    let variants = [
        Params {
            own: 0,
            window: 0,
            stage2_order: 0,
            ..base.clone()
        },
        Params {
            own: 12,
            window: 5,
            max_lag: 15,
            lambda: 1.0,
            ..base.clone()
        },
        Params {
            rate: 4,
            avg_shift: 1,
            mantissa_bits: 0,
            delta: 1.0,
            ..base.clone()
        },
        Params {
            mantissa_bits: 3,
            stage2_step: 0.0,
            pred_bounds: vec![],
            ctx_bounds: vec![],
            ..base.clone()
        },
    ];
    for p in variants {
        let packed = encode(&Input {
            params: p.clone(),
            ..input(&samples)
        })
        .expect("encode");
        let h = decode(&packed).expect("decode");
        assert_eq!(h.samples, samples, "{p:?}");
        assert_eq!(h.params, p);
    }
}

#[test]
fn azimuth_step_thins_rings() {
    let rings: Vec<Ring> = [(0.0, 8), (10.0, 4), (90.0, 1)]
        .into_iter()
        .map(|(elevation, count)| Ring { elevation, count })
        .collect();
    let samples = synth(13, false);
    let make = |step| Input {
        rings: rings.clone(),
        azimuth_step: Some(step),
        ..input(&samples)
    };
    // 90 deg keeps every other point of the 45-deg ring. The 90-deg ring and
    // the pole are already that coarse.
    let h = decode(&encode(&make(90.0)).expect("encode")).expect("decode");
    let kept = [0, 2, 4, 6, 8, 9, 10, 11, 12];
    let block = 2 * TAPS;
    let want: Vec<i32> = kept
        .iter()
        .flat_map(|&m| samples[m * block..(m + 1) * block].iter().copied())
        .collect();
    assert_eq!(h.samples, want);
    let counts: Vec<usize> = h.rings.iter().map(|r| r.count).collect();
    assert_eq!(counts, [4, 4, 1]);
    // 60 deg is not a whole multiple of the 45-deg spacing.
    assert!(matches!(encode(&make(60.0)), Err(Error::InvalidInput(_))));
    assert!(matches!(encode(&make(0.0)), Err(Error::InvalidInput(_))));
}

/// Sets every 7th sample to the extremes of a `bits`-wide signed integer.
fn with_extremes(bits: u32) -> Vec<i32> {
    let (lo, hi) = (-(1i32 << (bits - 1)), (1i32 << (bits - 1)) - 1);
    let mut samples = synth(len(), false);
    for (i, s) in samples.iter_mut().enumerate() {
        if i % 7 == 0 {
            *s = if i % 2 == 0 { hi } else { lo };
        }
    }
    samples
}

#[test]
fn extreme_samples_roundtrip() {
    for bits in [16, 24] {
        let samples = with_extremes(bits);
        let h = decode(&encode(&input(&samples)).expect("encode")).expect("decode");
        assert_eq!(h.samples, samples, "bits={bits}");
        assert_eq!(h.bits, bits as u8);
    }
}

#[test]
fn wide_samples_roundtrip() {
    // 24-bit data: the synthetic IRs scaled up by 2^8 plus low-bit noise.
    let mut samples = synth(len(), false);
    for (i, s) in samples.iter_mut().enumerate() {
        *s = *s * 256 + (i as i32 * 37) % 256 - 128;
    }
    let h = decode(&encode(&input(&samples)).expect("encode")).expect("decode");
    assert_eq!(h.samples, samples);
    // One past the 24-bit range is rejected.
    samples[5] = 1 << 23;
    assert!(matches!(
        encode(&input(&samples)),
        Err(Error::InvalidInput(_))
    ));
}

/// A stream whose samples exceed its declared width is rejected, not decoded.
#[test]
fn rejects_samples_wider_than_header() {
    let samples = with_extremes(16);
    let mut packed = encode(&input(&samples)).expect("encode");
    // bits byte: magic, version, rate, taps, ears, scale.
    let at = 4 + 1 + 4 + 2 + 1 + 1;
    assert_eq!(packed[at], 16);
    packed[at] = 15;
    assert!(decode(&packed).is_err());
}

#[test]
fn directions_follow_rings() {
    let samples = synth(len(), true);
    let h = decode(&encode(&input(&samples)).expect("encode")).expect("decode");
    let dirs: Vec<_> = h.directions().collect();
    assert_eq!(dirs.len(), len());
    assert_eq!(dirs[0], (0.0, -10.0));
    assert_eq!(dirs[1], (45.0, -10.0));
    assert_eq!(*dirs.last().expect("nonempty"), (0.0, 90.0));
}

/// 24-bit-scale targets: the synthetic IRs times 256 plus a fractional,
/// noise-like offset, as a merge would produce.
fn float_targets(mirrored: bool) -> Vec<f64> {
    synth(len(), mirrored)
        .iter()
        .enumerate()
        .map(|(i, &s)| s as f64 * 256.0 + ((i * 7919) % 1000) as f64 / 7.3 - 68.0)
        .collect()
}

fn near_input<'a>(samples: &'a [i32], targets: &'a [f64], max_error: u16) -> Input<'a> {
    Input {
        near: Some(Near { targets, max_error }),
        ..input(samples)
    }
}

#[test]
fn near_lossless_stays_within_tolerance() {
    // Stereo targets, and mirrored ones, where only one ear is stored and
    // the other is derived.
    for mirrored in [false, true] {
        let mut targets = float_targets(false);
        if mirrored {
            // Mirror the targets themselves, ring by ring.
            let mut start = 0;
            for r in rings() {
                for k in 0..r.count {
                    let src = 2 * (start + (r.count - k) % r.count) * TAPS;
                    let dst = (2 * (start + k) + 1) * TAPS;
                    let left: Vec<f64> = targets[src..src + TAPS].to_vec();
                    targets[dst..dst + TAPS].copy_from_slice(&left);
                }
                start += r.count;
            }
        }
        let rounded: Vec<i32> = targets.iter().map(|t| t.round() as i32).collect();
        let exact = encode(&input(&rounded)).expect("encode").len();
        let mut last = exact;
        for me in [0u16, 16, 127] {
            let tol = me as f64 + 0.5;
            let packed = encode(&near_input(&rounded, &targets, me)).expect("encode");
            let h = decode(&packed).expect("decode");
            let worst = h
                .samples
                .iter()
                .zip(&targets)
                .map(|(&y, &t)| (y as f64 - t).abs())
                .fold(0.0, f64::max);
            assert!(worst <= tol, "mirrored={mirrored} tol={tol}: error {worst}");
            assert!(packed.len() <= last, "tol={tol}: {} > {last}", packed.len());
            last = packed.len();
        }
        assert!(
            last < exact * 3 / 4,
            "max_error 127 saved too little: {last} vs {exact}"
        );
    }
}

#[test]
fn near_lossless_zero_error_on_integers_is_exact() {
    // Integer targets with max_error 0 leave exactly one choice per sample,
    // so the stream must match plain lossless packing byte for byte.
    let samples = synth(len(), false);
    let targets: Vec<f64> = samples.iter().map(|&s| s as f64).collect();
    let near = encode(&near_input(&samples, &targets, 0)).expect("encode");
    assert_eq!(near, encode(&input(&samples)).expect("encode"));
}

/// Targets half an LSB past the sample range with `max_error` 0. The encoder
/// clamps them into range, so the step-1 stream (which the decoder does not
/// clamp) still decodes.
#[test]
fn near_lossless_targets_past_the_range_decode() {
    let samples = with_extremes(16);
    let (lo, hi) = (i16::MIN as i32, i16::MAX as i32);
    let targets: Vec<f64> = samples
        .iter()
        .map(|&s| match s {
            s if s == hi => s as f64 + 0.5,
            s if s == lo => s as f64 - 0.5,
            s => s as f64,
        })
        .collect();
    let packed = encode(&near_input(&samples, &targets, 0)).expect("encode");
    let h = decode(&packed).expect("decode");
    let worst = h
        .samples
        .iter()
        .zip(&targets)
        .map(|(&y, &t)| (y as f64 - t).abs())
        .fold(0.0, f64::max);
    assert!(worst <= 0.5, "error {worst}");
}

#[test]
fn near_lossless_rejects_bad_targets() {
    let samples = synth(len(), false);
    let good: Vec<f64> = samples.iter().map(|&s| s as f64).collect();
    let mut nan = good.clone();
    nan[3] = f64::NAN;
    let mut far = good.clone();
    far[3] += 10.0;
    for (targets, me) in [
        (&good, 40000u16),
        (&nan, 1),
        (&far, 1),
        (&good[1..].to_vec(), 1),
    ] {
        assert!(matches!(
            encode(&near_input(&samples, targets, me)),
            Err(Error::InvalidInput(_))
        ));
    }
}

fn fields() -> Vec<(String, String)> {
    [
        ("License", "Apache-2.0, see LICENSE"),
        ("Title", "Kopfbezogene Übertragungsfunktion 头部"),
        ("Empty", ""),
        ("License", "a second field with the same key"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

#[test]
fn text_fields_roundtrip() {
    let samples = synth(len(), true);
    let packed = encode(&Input {
        text: fields(),
        ..input(&samples)
    })
    .expect("encode");
    let h = decode(&packed).expect("decode");
    assert_eq!(h.text, fields());
    assert_eq!(h.samples, samples);
    assert_eq!(h.text_field("License"), Some("Apache-2.0, see LICENSE"));
    assert_eq!(h.text_field("Missing"), None);
    assert_eq!(hrtf_pack::text_fields(&packed).expect("text"), fields());
    // The text section is a pure suffix: same payload with or without it.
    let bare = encode(&input(&samples)).expect("encode");
    assert_eq!(packed[..bare.len() - 2], bare[..bare.len() - 2]);
}

#[test]
fn rejects_bad_text() {
    let samples = synth(len(), true);
    for (k, v) in [
        (String::new(), "v".to_string()),
        ("k".repeat(256), String::new()),
    ] {
        let r = encode(&Input {
            text: vec![(k, v)],
            ..input(&samples)
        });
        assert!(matches!(r, Err(Error::InvalidInput(_))));
    }
    let packed = encode(&Input {
        text: vec![("k".into(), "v".into())],
        ..input(&samples)
    })
    .expect("encode");
    // Value byte is the last one: make it invalid UTF-8.
    let mut v = packed.clone();
    *v.last_mut().expect("nonempty") = 0xFF;
    assert!(matches!(decode(&v), Err(Error::InvalidHeader(_))));
    let mut v = packed.clone();
    v.push(0);
    assert!(matches!(decode(&v), Err(Error::InvalidHeader(_))));
    assert!(matches!(
        decode(&packed[..packed.len() - 1]),
        Err(Error::Truncated)
    ));
}

#[test]
fn rejects_bad_streams() {
    let samples = synth(len(), true);
    let packed = encode(&input(&samples)).expect("encode");
    assert!(matches!(decode(b"nope"), Err(Error::BadMagic)));
    assert!(matches!(decode(&packed[..10]), Err(Error::Truncated)));
    let mut v = packed.clone();
    v[4] = 99;
    assert!(matches!(decode(&v), Err(Error::UnsupportedVersion(99))));
    // max_lag (third params byte) beyond its 15 limit.
    let mut v = packed.clone();
    v[PARAMS_OFFSET + 2] = 200;
    assert!(matches!(decode(&v), Err(Error::InvalidHeader(_))));
    let mut v = packed.clone();
    let mid = v.len() / 2;
    v[mid] ^= 0x40;
    assert!(decode(&v).is_err());
}

/// A header claiming far less payload than the samples need. Decoding runs
/// off the end of the payload and stops as corrupt.
#[test]
fn rejects_payload_overrun() {
    let samples = synth(len(), true);
    let packed = encode(&input(&samples)).expect("encode");
    // After the params block for `input` (4 bytes, 3 f64s, 3 bytes, then the
    // two bound lists) come the checksum and the payload length.
    let len_at = PARAMS_OFFSET + 4 + 3 * 8 + 3 + (1 + 2 * 2) + (1 + 2 * 3) + 4;
    let payload_len =
        u32::from_le_bytes(packed[len_at..len_at + 4].try_into().expect("4 bytes")) as usize;
    let payload_at = len_at + 4;
    assert!(payload_at + payload_len <= packed.len());
    // Keep the header, 8 payload bytes and the text section.
    let keep = 8;
    let mut v = packed[..payload_at].to_vec();
    v[len_at..len_at + 4].copy_from_slice(&(keep as u32).to_le_bytes());
    v.extend_from_slice(&packed[payload_at..payload_at + keep]);
    v.extend_from_slice(&packed[payload_at + payload_len..]);
    assert!(matches!(decode(&v), Err(Error::Corrupt)));
}

#[test]
fn rejects_bad_input() {
    let samples = synth(len(), true);
    let bad = |f: fn(&mut Params)| {
        let mut i = input(&samples);
        f(&mut i.params);
        matches!(encode(&i), Err(Error::InvalidInput(_)))
    };
    assert!(bad(|p| p.pred_bounds = vec![24, 8]));
    assert!(bad(|p| p.ctx_bounds = vec![8, 64]));
    assert!(bad(|p| p.lambda = 0.0));
    assert!(bad(|p| p.lambda = f64::NAN));
    assert!(bad(|p| p.max_lag = 16));
    assert!(bad(|p| p.mantissa_bits = 4));
    assert!(bad(|p| p.rate = 0));
    let short = &samples[..samples.len() - 1];
    assert!(matches!(encode(&input(short)), Err(Error::InvalidInput(_))));
}

/// The default params target 512-tap 44.1 kHz sets. Check every bound fits.
#[test]
fn default_params_fit_512_taps() {
    let p = Params::default();
    assert!(p.pred_bounds.iter().chain(&p.ctx_bounds).all(|&b| b < 512));
}

#[cfg(feature = "mit-kemar")]
#[test]
fn mit_kemar_blob() {
    let h = decode(hrtf_pack::MIT_KEMAR_NORMAL_PINNA).expect("decode");
    assert_eq!(
        (h.len(), h.taps, h.sample_rate, h.bits),
        (710, 512, 44100, 16)
    );
    // Right ear is the azimuth mirror of the left.
    let mut m = 0;
    for r in &h.rings {
        for k in 0..r.count {
            assert_eq!(h.ir(m, 1), h.ir(m - k + (r.count - k) % r.count, 0));
            m += 1;
        }
    }
    // Compare against the exact-i16 dump of the SOFA file when it is available.
    let dump = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../new_rain/refs/hrtf/mit_kemar_i16.bin"
    );
    match std::fs::read(dump) {
        Ok(bytes) => {
            let want: Vec<i32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b) as i32)
                .collect();
            assert_eq!(h.samples, want);
        }
        Err(_) => eprintln!("skipping dump comparison: {dump} not found"),
    }
}
