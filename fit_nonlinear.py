#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple finger coupling fit from grasp segments.

Design goal (per your request):
- Keep the model SIMPLE.
- Thumb (TH): 1D sigmoid (logistic) coupling vs driver (grasp-like phase + saturation).
- Little finger (LF): also 1D sigmoid coupling vs driver (same style as thumb).
- Other fingers (FF/MF/RF): linear coupling.

Outputs:
- hand_finger_test.json : fitted parameters per dependent joint
- hand_finger_driver_traj.npy : driver trajectories stacked in DRIVER_ORDER

Data assumption:
Each grasp_*.npy stores a list of dict-like frames, each frame maps joint_name -> scalar.
"""

import glob, os, json
import numpy as np


# ---------------------------
# Configuration
# ---------------------------
GROUPS = {
    "FF": {"driver": "rh_FFJ3", "deps": ["rh_FFJ1", "rh_FFJ2"]},
    "MF": {"driver": "rh_MFJ3", "deps": ["rh_MFJ1", "rh_MFJ2"]},
    "RF": {"driver": "rh_RFJ3", "deps": ["rh_RFJ1", "rh_RFJ2"]},
    "TH": {"driver": "rh_THJ5", "deps": ["rh_THJ1", "rh_THJ2", "rh_THJ3", "rh_THJ4"]},
    "LF": {"driver": "rh_LFJ4", "deps": ["rh_LFJ1", "rh_LFJ2", "rh_LFJ3"]},  # LFJ5 excluded
}

# the order you want to export driver trajectories
DRIVER_ORDER = ["rh_FFJ3", "rh_MFJ3", "rh_RFJ3", "rh_THJ5", "rh_LFJ4"]


# ---------------------------
# Utilities
# ---------------------------
def _finite_xy(x, y, min_n=8):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < min_n:
        return None, None
    return x.astype(np.float64), y.astype(np.float64)

def r2_score(y, yhat):
    ym = np.mean(y)
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - ym) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

def _sigmoid(z):
    # numeric stability
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------
# Models
# ---------------------------
def fit_linear(x, y):
    """
    y_hat = a*x + b
    (a,b) solved by least squares closed form.
    """
    xy = _finite_xy(x, y)
    if xy[0] is None:
        return None
    x, y = xy
    xm, ym = x.mean(), y.mean()
    denom = np.sum((x - xm) ** 2)
    if denom < 1e-12:
        return None
    a = np.sum((x - xm) * (y - ym)) / denom
    b = ym - a * xm
    yhat = a * x + b
    return {"type": "linear", "a": float(a), "b": float(b), "r2": r2_score(y, yhat)}

def fit_sigmoid_1d(x, y, k_grid=None, c_grid=None, min_n=8):
    """
    1D sigmoid coupling (grasp-like):
      x_norm = (x - xmin)/(xmax - xmin) in [0,1]
      y_hat  = a * sigmoid(k*(x_norm - c)) + b

    Fit strategy (simple + robust):
      - grid search k, c
      - for each (k,c), solve (a,b) by least squares on basis s = sigmoid(...)
      - choose max R^2
    """
    xy = _finite_xy(x, y, min_n=min_n)
    if xy[0] is None:
        return None
    x, y = xy

    xmin, xmax = float(np.min(x)), float(np.max(x))
    if xmax - xmin < 1e-9:
        return None
    xn = (x - xmin) / (xmax - xmin)  # [0,1]

    # You can tune grids; these are modest and stable.
    if k_grid is None:
        k_grid = np.linspace(1.0, 18.0, 25)   # slope
    if c_grid is None:
        c_grid = np.linspace(0.05, 0.95, 19)  # center

    best = None
    best_r2 = -np.inf

    for k in k_grid:
        for c in c_grid:
            s = _sigmoid(k * (xn - c))
            sm, ym = s.mean(), y.mean()
            denom = np.sum((s - sm) ** 2)
            if denom < 1e-12:
                continue
            # least squares on y ≈ a*s + b
            a = np.sum((s - sm) * (y - ym)) / denom
            b = ym - a * sm
            yhat = a * s + b
            r2 = r2_score(y, yhat)
            if r2 > best_r2:
                best_r2 = r2
                best = {
                    "type": "sigmoid",
                    "xmin": xmin,
                    "xmax": xmax,
                    "k": float(k),
                    "c": float(c),
                    "a": float(a),
                    "b": float(b),
                    "r2": float(r2),
                }
    return best


# ---------------------------
# Main
# ---------------------------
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

    # collect all needed joint names
    need = set(DRIVER_ORDER)
    for g in GROUPS.values():
        need.add(g["driver"])
        need.update(g["deps"])
    need = sorted(need)

    # build time series per joint
    series = {
        j: np.array([float(d.get(j, np.nan)) for d in frames], dtype=np.float64)
        for j in need
    }

    results = {
        "driver_order": DRIVER_ORDER,
        "note": (
            "Simple coupling models. "
            "FF/MF/RF: linear. "
            "Thumb(TH): sigmoid (logistic) on normalized driver for grasp-like phase+saturation. "
            "Little(LF): sigmoid (logistic) on normalized driver for similar grasp closure behavior. "
            "LFJ5 excluded; LFJ4 drives LFJ1/2/3."
        ),
        "groups": {}
    }

    # fit per group
    for name, g in GROUPS.items():
        drv = g["driver"]
        x = series[drv]
        deps = {}

        for yj in g["deps"]:
            y = series[yj]
            if name in ["TH", "LF"]:
                model = fit_sigmoid_1d(x, y)
                if model is not None:
                    model["type"] = "thumb_logistic" if name == "TH" else "little_logistic"
            else:
                model = fit_linear(x, y)

            deps[yj] = None if model is None else model

        results["groups"][name] = {"driver": drv, "dependents": deps}

    # save outputs
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    q = np.stack([series[j] for j in DRIVER_ORDER], axis=1)
    np.save(out_q, q)

    # concise report
    def _summ(m):
        if m is None:
            return "None"
        t = m.get("type", "unknown")
        if t == "linear":
            return f"linear r2={m['r2']:.3f}"
        if t in ["thumb_logistic", "little_logistic", "sigmoid"]:
            return f"{t} r2={m['r2']:.3f} k={m['k']:.2f} c={m['c']:.2f}"
        return f"{t} r2={m.get('r2', float('nan')):.3f}"

    print(f"Saved params -> {out_json}")
    print(f"Saved driver traj -> {out_q}  shape={q.shape}  order={DRIVER_ORDER}")

    for fname in ["TH", "LF"]:
        grp = results["groups"][fname]["dependents"]
        print(f"\n[{fname}] model choices:")
        for k, v in grp.items():
            print(f"  {k}: {_summ(v)}")
