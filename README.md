# hrtf-pack

Lossless compression for HRIR sets measured on elevation rings with uniformly
spaced azimuths (the MIT KEMAR layout).

Each IR is predicted sample by sample from its own past taps and lag-aligned
taps of already-decoded neighbouring directions (recursive least squares, one
model per tap region and azimuth parity, plus a small NLMS stage), and the
residuals are range coded. When the right ear is the exact azimuth mirror of
the left, only the left ear is stored.

| MIT KEMAR normal pinna, 1420 IRs x 512 taps | bytes |
|---|---|
| SOFA file (HDF5, gzip'd f64) | 1,171,764 |
| raw i16, one ear | 727,040 |
| LZ4 HC 12 (byte-planar) | 450,118 |
| zstd 22 (byte-planar) | 425,000 |
| **hrtf-pack** | **290,364** |

Samples may be 16- or 24-bit PCM, and the stream records the width.

Decoding takes about 0.3 s (one-off, at startup). The decoder has no runtime
dependencies.

```rust
let hrtf = hrtf_pack::decode(hrtf_pack::MIT_KEMAR_NORMAL_PINNA)?; // feature "mit-kemar"
let left: Vec<f32> = hrtf.ir_f32(m, 0).collect();
```

## hrtfopt

An OptiPNG-style packer: reads a SOFA (SimpleFreeFieldHRIR) file directly,
searches the codec parameters in parallel for the smallest output, decodes
the result and checks every sample, then writes the `.hrtp`.

```sh
cargo install --path . --features cli   # or: cargo run --release --features cli --bin hrtfopt --
hrtfopt mit_kemar_normal_pinna.sofa -O 3 -o mit.hrtp
hrtfopt D1_48K_24bit_256tap_FIR_SOFA.sofa --drop-off-grid --symmetrize merge --azimuth-step 5
```

| Flag | Meaning |
|---|---|
| `-O 0..3` | search effort: none / forgetting factor + region bounds / all parameters (default) / plus two-step moves |
| `--azimuth-step D` | thin every ring to `D` degrees before packing |
| `--symmetrize MODE` | make the set L/R symmetric: `merge` (recommended), `left`/`right` (mirror one ear), `merge-minphase` (see below) |
| `--drop-off-grid` | allow dropping measurements that are not on a ring's uniform grid (otherwise an error) |
| `--tune-step D` | tune on a thinned copy, pack the full set; faster but can be worse (the best forgetting factor depends on grid density) |
| `--text key=value` | add a text field (repeatable) |
| `--max-error N` | near-lossless: every sample within `N + 0.5` source LSBs of its (merged) value |
| `-j N`, `-n` | threads; dry run |

Input must be exact 16- or 24-bit PCM with a single source distance and zero
`Data.Delay`. Anything else is refused rather than packed lossily.

### Symmetrizing

For direction `d`, `left(d)` and `right(mirror(d))` are the same ear of an
ideally symmetric head. `merge` finds their fractional-sample relative delay
by cross-correlation, averages the aligned responses (keeping the measured
phase) and places the result midway between the two onsets.
`merge-minphase` instead uses the minimum-phase response of the mean log
magnitude at the mean onset delay. Its onset estimate is unreliable on
near-linear-phase sets such as SADIE II, which shows up as ITD error.
hrtfopt reports interaural cues against the symmetric target (each cue
averaged with its sign-flipped mirror, ITD from the cross-correlation below
1.5 kHz). SADIE II D1 48 kHz, 5 deg:

| Mode | ITD error median / max | ILD error median / max | Packed |
|---|---|---|---|
| `merge` | 0.1 / 1.0 us | 0.07 / 0.51 dB | 703,720 |
| `left` | 10.6 / 35.3 us | 0.21 / 1.09 dB | 711,679 |
| `merge-minphase` | 71.9 / 254.8 us | 0.07 / 1.04 dB | 596,570 |

On an already symmetric set (MIT KEMAR) `merge` reproduces the input exactly.

### Near-lossless

Merged sets are new signals that get rounded anyway, and the low bits of 24-bit
measurements are noise (8.000 bits of entropy in SADIE II's low byte). With
`--max-error N` (`Near` in the API) residuals are quantized JPEG-LS style
with step `2N + 1`: the decoder rebuilds `prediction + step * residual`, every
sample lands within `N + 0.5` of its target, and each sample costs about
`log2(2N + 1)` bits less. `N = 0` is plain rounding. The stream header records
the step (`Hrtf::step`, 1 = lossless). SADIE II D1 48 kHz, `merge`, 5 deg:

| `--max-error` | Packed | bits/sample | Worst / RMS error | Per-IR SNR median / min | Largest magnitude deviation per IR, p90 / max |
|---|---|---|---|---|---|
| none (exact) | 700,088 | 13.79 | 0 | - | - |
| 7 | 502,303 | 9.90 | 7.5 LSB / -125.8 dBFS | 94.9 / 84.1 dB | 0.01 / 0.31 dB |
| 31 | 399,083 | 7.86 | 31.5 LSB / -113.3 dBFS | 82.5 / 71.8 dB | 0.04 / 1.31 dB |
| 127 (16-bit rounding error) | 303,554 | 5.98 | 127.5 LSB / -101.1 dBFS | 70.3 / 59.6 dB | 0.17 / 16.8 dB |

Errors are measured against the unquantized merge output, and the magnitude
deviation covers 0.2-20 kHz. The largest deviations sit in deep notches
(about 66 dB below the IR's own peak) that the white quantization noise
partly fills.

Choosing the integer nearest the prediction without telling the decoder
(no step) saves almost nothing: it can only shorten each
residual by `N`, while 24-bit residuals are thousands of LSBs.

## Text fields

Like PNG's text chunks, a stream ends with free-form key/value UTF-8 fields
(`Hrtf::text`, `Hrtf::text_field("License")`, or `text_fields(bytes)` to read
them without decoding the samples). hrtfopt copies every global SOFA
attribute (License, Title, References, DatabaseName, ...) and adds an
`hrtf-pack:Modified` field describing any thinning, symmetrizing or dropped
points, as licences like Apache 2.0 ask modified files to say so.

Layout after the header: payload length (u32), payload, field count (u16), then
per field a key (u8 length + bytes) and a value (u32 length + bytes).

| Set (32 threads, 5950X) | Search | Packed |
|---|---|---|
| MIT KEMAR, `-O 3` | 3.3 s | 290,370 payload + 968 B text (embedded blob: 291,338) |
| SADIE II D1 48 kHz, sym, 5 deg | 6.4 s | 706,213 |
| SADIE II D1 48 kHz, sym, 1 deg | 27 s | 3,030,672 |

## Repacking

```sh
python tools/sofa_to_rings.py mit_kemar_normal_pinna.sofa mit
cargo run --release --example pack --features encode -- mit data/mit_kemar_normal_pinna.hrtp
```

`sofa_to_rings.py` writes `mit.bin` (i32 samples in ring order) and
`mit.rings` (rate, taps, distance, scale, ring list). It refuses input that is
not exact 16- or 24-bit PCM, so the chain is lossless end to end. The packer
verifies the round trip before writing. Without the output path it only reports the packed
size. For sets with extra off-grid azimuths, `--step <deg>` keeps the uniform
subset, and `--mirror-left` makes the set L/R symmetric from the left ear.

## Tuning for other sets

Every codec setting lives in `Params` and is written into the stream header,
so a set packed with its own tuning decodes with no code changes.
`Params::default()` is the MIT KEMAR tuning. The packing example reads
overrides from the environment for sweeps, e.g.

```sh
LAMBDA=0.99 OWN=8 WINDOW=3 PRED_BOUNDS=25,64,128,256 cargo run --release --example pack --features encode -- dump
```

Fields: `OWN WINDOW MAX_LAG LAMBDA DELTA STAGE2_ORDER STAGE2_STEP RATE
AVG_SHIFT MANTISSA_BITS PRED_BOUNDS CTX_BOUNDS`, plus `AZIMUTH_STEP` for
`Input::azimuth_step`, which thins every ring to that spacing (degrees) before
packing. Rings already that coarse are kept whole.

| SADIE II D1 (KU100), symmetrized | 1 deg (7922 dirs) | 2 deg | 5 deg (1586) |
|---|---|---|---|
| 44.1 kHz 16-bit | 993 KB | 594 KB | 289 KB |
| 48 kHz 24-bit | 3.13 MB | 1.62 MB | 711 KB |

At 48 kHz the low 8 bits of each sample are uniform noise (8.000 bits of
entropy), so 24-bit costs about 8 bits/sample more than the same data rounded
to 16 bits (311 KB at 5 deg), and the codec lands at that floor. 48 kHz tuning:
`LAMBDA=0.995 MANTISSA_BITS=1 PRED_BOUNDS=65,87,109,141,196 CTX_BOUNDS=65,87,109,141,196`.

The region bounds matter most when the sample rate or IR length differs (they
are in taps, placed around the onset).

## Data

`data/mit_kemar_normal_pinna.hrtp` is the MIT Media Lab KEMAR set (normal
pinna), measured by Bill Gardner and Keith Martin. The MIT KEMAR data is
provided without usage restrictions. Please cite
Gardner, W. G., and Martin, K. D. (1995). "HRTF measurements of a KEMAR,"
J. Acoust. Soc. Am. 97, 3907-3908.

## License

MIT OR Apache-2.0, at your option.
