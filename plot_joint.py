#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, glob
import numpy as np
import matplotlib.pyplot as plt

data_dir = "pick_the_bottle"
pattern  = "joint_positions_data_*.npy"
per_fig  = 30
cols     = 4

t0, t1 = 0, None   # ✅ 你只需要改这里：例如 t0=1200, t1=1600

files = sorted(glob.glob(os.path.join(data_dir, pattern)))
if not files:
    raise FileNotFoundError(os.path.join(data_dir, pattern))

frames = []
for fp in files:
    frames += list(np.load(fp, allow_pickle=True))

keys = sorted({k for d in frames if isinstance(d, dict) for k in d.keys()})
T, J = len(frames), len(keys)

M = np.full((T, J), np.nan, np.float64)
for t, d in enumerate(frames):
    for j, k in enumerate(keys):
        v = d.get(k, np.nan)
        try: M[t, j] = float(v)
        except: pass

# ✅ 只看指定帧区间（不改原数据，只对画图生效）
idx = np.arange(T)
print(f"t0={t0}, t1={t1}")
print(f"T={T}")
t1 = T if t1 is None else min(t1, T)
M, idx = M[t0:t1], idx[t0:t1]

# 分页画所有关节（raw）
pages = (J + per_fig - 1) // per_fig
for p in range(pages):
    s, e = p*per_fig, min((p+1)*per_fig, J)
    n = e - s
    rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4.2*cols, 2.2*rows), sharex=True)
    ax = np.array(ax).reshape(-1)
    for i in range(rows*cols):
        if s+i >= e: ax[i].axis("off"); continue
        j = s+i
        ax[i].plot(idx, M[:, j], lw=1.0)  # ✅ x轴是真实frame号
        ax[i].set_title(keys[j], fontsize=9)
        ax[i].grid(alpha=0.3)
    fig.suptitle(f"joints page {p+1}/{pages}  frames[{t0}:{t1}]", fontsize=12)
    plt.tight_layout()
    plt.show()
