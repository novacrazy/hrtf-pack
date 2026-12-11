"""Dump a SimpleFreeFieldHRIR SOFA file as exact little-endian i16, [M][2][N].

Fails unless every sample is an exact multiple of 2^-15 (true for the MIT
KEMAR conversion), so the dump is lossless.

usage: python sofa_to_i16.py in.sofa out.bin
"""

import sys

import h5py
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src, "r") as f:
    assert f.attrs["SOFAConventions"] == b"SimpleFreeFieldHRIR"
    ir = f["Data.IR"][()]
    pos = f["SourcePosition"][()]
    print("IR", ir.shape, "fs", f["Data.SamplingRate"][()], "distance", np.unique(pos[:, 2]))
q = ir * 32768.0
assert np.array_equal(q, np.round(q)), "samples are not exact i16 / 32768"
assert q.min() >= -32768 and q.max() <= 32767
q.astype("<i2").tofile(dst)
print("wrote", dst)
