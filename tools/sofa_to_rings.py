"""Dump a SimpleFreeFieldHRIR SOFA set in ring order for hrtf-pack.

Writes `<out>.bin` (little-endian i32, [M][2][N], rings ascending in elevation,
azimuths ascending from 0) and `<out>.rings` (first line: rate taps distance
scale_log2, then one "elevation count" line per ring).

Every ring must keep exactly the azimuths k * step for k = 0..360/step (a pole
keeps one point). Other measured azimuths are dropped and reported. Fails unless
the samples are exact 16- or 24-bit PCM (multiples of 2^-15 or 2^-23), so the
dump is lossless.

--mirror-left replaces each right-ear IR with the left-ear IR at the mirrored
azimuth, making the set exactly L/R symmetric (hrtf-pack then stores one ear).

usage: python sofa_to_rings.py in.sofa out [--step 1] [--mirror-left]
"""

import argparse

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--step", type=float, default=None, help="azimuth step in degrees")
ap.add_argument("--mirror-left", action="store_true")
args = ap.parse_args()

with h5py.File(args.src, "r") as f:
    assert f.attrs["SOFAConventions"] == b"SimpleFreeFieldHRIR"
    ir = f["Data.IR"][()]
    pos = f["SourcePosition"][()]
    fs = float(f["Data.SamplingRate"][()].ravel()[0])

# Smallest power-of-two scale that makes every sample an integer (16- or 24-bit PCM).
for scale_log2 in (15, 23):
    q = ir * 2.0**scale_log2
    if np.array_equal(q, np.round(q)):
        break
else:
    raise SystemExit("samples are not exact 16- or 24-bit PCM")
lim = 2**scale_log2
assert q.min() >= -lim and q.max() <= lim - 1
q = q.astype(np.int32)

az = np.round(pos[:, 0], 4) % 360
el = np.round(pos[:, 1], 4)
dist = np.unique(np.round(pos[:, 2], 4))
assert len(dist) == 1, f"several distances: {dist}"

order, rings, dropped = [], [], 0
for e in np.unique(el):
    idx = np.flatnonzero(el == e)
    if abs(e) == 90:
        assert len(idx) == 1, f"pole {e} has {len(idx)} points"
        order.append(idx[0])
        rings.append((e, 1))
        continue
    step = args.step if args.step else 360.0 / len(idx)
    n = round(360.0 / step)
    assert abs(n * step - 360.0) < 1e-6, f"step {step} does not divide 360"
    want = np.round(np.arange(n) * step, 4)
    lut = {a: i for a, i in zip(az[idx], idx)}
    missing = [a for a in want if a not in lut]
    assert not missing, f"ring {e}: missing azimuths {missing[:8]}"
    order.extend(lut[a] for a in want)
    rings.append((e, n))
    dropped += len(idx) - n

out = q[order].copy()
if args.mirror_left:
    start = 0
    for e, n in rings:
        for k in range(n):
            out[start + k, 1] = out[start + (n - k) % n, 0]
        start += n

taps = out.shape[2]
out.astype("<i4").tofile(args.out + ".bin")
with open(args.out + ".rings", "w") as f:
    f.write(f"{fs:g} {taps} {dist[0]:g} {scale_log2}\n")
    for e, n in rings:
        f.write(f"{e:g} {n}\n")
print(f"{len(order)} directions in {len(rings)} rings, {dropped} dropped, {taps} taps, fs {fs:g}, scale 2^-{scale_log2}")
