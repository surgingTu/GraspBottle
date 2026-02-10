#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import glob, os, json
import numpy as np

# driver = each finger's max-index joint
# LF: use LFJ3 as driver; fit LFJ1/2; fix LFJ4/5
GROUPS = {
    "FF": {"driver": "rh_FFJ3", "deps": ["rh_FFJ1", "rh_FFJ2"]},
    "MF": {"driver": "rh_MFJ3", "deps": ["rh_MFJ1", "rh_MFJ2"]},
    "RF": {"driver": "rh_RFJ3", "deps": ["rh_RFJ1", "rh_RFJ2"]},
    "TH": {"driver": "rh_THJ5", "deps": ["rh_THJ1", "rh_THJ2", "rh_THJ3", "rh_THJ4"]},
    "LF": {"driver": "rh_LFJ3", "deps": ["rh_LFJ1", "rh_LFJ2"]},  # ✅ LFJ4/5 fixed
}

DRIVER_ORDER = ["rh_FFJ3", "rh_MFJ3", "rh_RFJ3", "rh_THJ5", "rh_LFJ3"]


def fit_ab_r2(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 5: return None
    xm, ym = x.mean(), y.mean()
    denom = np.sum((x - xm) ** 2)
    if denom < 1e-12: return None
    a = np.sum((x - xm) * (y - ym)) / denom
    b = ym - a * xm
    yhat = a * x + b
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - ym) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return float(a), float(b), float(r2)

if __name__ == "__main__":
    data_dir = "grasp_segments"
    pattern = "grasp_*.npy"
    out_json = "hand_finger_test.json"
    out_q    = "hand_finger_driver_traj.npy"

    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No files found: {os.path.join(data_dir, pattern)}")

    frames = []
    for fp in files:
        frames.extend(list(np.load(fp, allow_pickle=True)))

    # collect needed joints
    need = set(DRIVER_ORDER)
    for g in GROUPS.values():
        need.add(g["driver"])
        need.update(g["deps"])
    need = sorted(need)

    series = {j: np.array([float(d.get(j, np.nan)) for d in frames], dtype=np.float64) for j in need}

    # fit
    results = {
    "driver_order": DRIVER_ORDER,
    "note": "Driver is max-index joint for each finger; LFJ3 is the LF driver; LFJ4/5 are fixed.",
    "groups": {}
    }

    for name, g in GROUPS.items():
        drv = g["driver"]
        x = series[drv]
        deps = {}
        for yj in g["deps"]:
            res = fit_ab_r2(x, series[yj])
            deps[yj] = None if res is None else {"a": res[0], "b": res[1], "r2": res[2]}
        results["groups"][name] = {"driver": drv, "dependents": deps}

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    q = np.stack([series[j] for j in DRIVER_ORDER], axis=1)
    np.save(out_q, q)

    print(f"Saved params -> {out_json}")
    print(f"Saved driver traj -> {out_q}  shape={q.shape}  order={DRIVER_ORDER}")
    print("LFJ4/5 are fixed; LFJ3 drives LFJ1/2.")
