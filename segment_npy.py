#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, glob
import numpy as np

data_dir = "pick_the_bottle"
pattern  = "joint_positions_data_*.npy"
out_dir  = "grasp_segments"

segs = [
    (376, 543)
]  # 注意：t1 是“右开”，等同于你画图用的 M[t0:t1]

os.makedirs(out_dir, exist_ok=True)

files = sorted(glob.glob(os.path.join(data_dir, pattern)))
if not files:
    raise FileNotFoundError(os.path.join(data_dir, pattern))

frames = []
for fp in files:
    frames += list(np.load(fp, allow_pickle=True))

T = len(frames)
print("Total frames:", T)

all_cut = []
for t0, t1 in segs:
    t0 = max(0, min(t0, T))
    t1 = max(0, min(t1, T))
    cut = frames[t0:t1]
    all_cut += cut

    out = os.path.join(out_dir, f"grasp_{t0}_{t1}.npy")
    np.save(out, np.array(cut, dtype=object), allow_pickle=True)
    print("Saved:", out, "len=", len(cut))

out_all = os.path.join(out_dir, "grasp_only_all.npy")
np.save(out_all, np.array(all_cut, dtype=object), allow_pickle=True)
print("Saved merged:", out_all, "len=", len(all_cut))
