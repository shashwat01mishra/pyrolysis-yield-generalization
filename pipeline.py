#!/usr/bin/env python3
"""
DOP baseline pipeline — biomass pyrolysis product-yield prediction.

Stage 1  XGBoost point-estimate baseline      (parity with Cheenkachorn et al. 2025)
Stage 2  Quantile-regression intervals        (the proposed contribution)
Stage 3  Interval-coverage validation         (does a 90% interval contain 90%?)

Usage:
    python3 pipeline.py <data file> [--sheet NAME]

Accepts .csv / .xlsx. Column names are auto-detected from common aliases;
override by editing ALIASES below. Nothing is simulated — if a required
column is absent the script reports it and stops.
"""
import sys, json, argparse, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

warnings.filterwarnings("ignore")
RNG = 42

# ---------------------------------------------------------------- column map
ALIASES = {
    "cellulose":     ["cellulose", "cel", "c%", "cellulose(%)", "cellulose %", "cellulose_wt"],
    "hemicellulose": ["hemicellulose", "hemi", "hc", "hemicellulose(%)", "hemicellulose %"],
    "lignin":        ["lignin", "lig", "lignin(%)", "lignin %"],
    "ash":           ["ash", "ash content", "ash(%)", "ac"],
    "temperature":   ["temperature", "temp", "t", "final temperature", "pyrolysis temperature",
                      "temperature(c)", "temperature (°c)", "t(°c)", "t (°c)"],
    "heating_rate":  ["heating rate", "hr", "heating_rate", "heating rate(°c/min)",
                      "heating rate (°c/min)", "beta", "heatingrate", "heatingrate(°c/min)"],
    "residence":     ["residence time", "residence", "time", "holding time", "sweep time"],
    "char":          ["char", "biochar", "bio-char", "char yield", "biochar yield",
                      "char(%)", "solid yield", "solid"],
    "oil":           ["oil", "bio-oil", "biooil", "bio oil", "oil yield", "bio-oil yield",
                      "liquid yield", "liquid", "organic bio-oil yield", "bio-oil(%)"],
    "gas":           ["gas", "syngas", "gas yield", "gas(%)", "non-condensable gas"],
}
FEATURES = ["cellulose", "hemicellulose", "lignin", "ash", "temperature", "heating_rate", "residence"]
TARGETS  = ["char", "oil", "gas"]
REQUIRED_FEATURES = ["cellulose", "hemicellulose", "lignin", "temperature"]


def norm(s):
    return str(s).strip().lower().replace("_", " ").replace("  ", " ")


def detect(df):
    found, lut = {}, {norm(c): c for c in df.columns}
    for canon, alts in ALIASES.items():
        for a in alts:
            if norm(a) in lut:
                found[canon] = lut[norm(a)]
                break
        else:  # substring fallback
            for nc, orig in lut.items():
                if any(norm(a) in nc for a in alts):
                    found[canon] = orig
                    break
    return found


# ---------------------------------------------------------------- transforms
def alr(parts, eps=1e-6):
    """Additive log-ratio: compositional data -> unconstrained real space."""
    p = np.clip(np.asarray(parts, float), eps, None)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p[:, :-1] / p[:, [-1]])


def alr_inv(z):
    e = np.exp(np.column_stack([z, np.zeros(len(z))]))
    return 100.0 * e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- stages
def stage1_baseline(X, Y, names, folds=10, groups=None):
    """Per-target XGBoost with k-fold CV (GroupKFold if groups given). Returns metrics + OOF predictions."""
    kf = GroupKFold(n_splits=folds) if groups is not None else KFold(n_splits=folds, shuffle=True, random_state=RNG)
    rows, oof = [], np.zeros_like(Y)
    for j, name in enumerate(names):
        y = Y[:, j]
        for tr, te in kf.split(X, groups=groups):
            m = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=RNG, verbosity=0)
            m.fit(X[tr], y[tr])
            oof[te, j] = m.predict(X[te])
        pred = oof[:, j]
        mask = np.abs(y) > 1e-9
        rows.append({
            "target": name,
            "R2":   round(float(r2_score(y, pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, pred))), 3),
            "MAE":  round(float(mean_absolute_error(y, pred)), 3),
            "MAPE_pct": round(float(np.mean(np.abs((y[mask]-pred[mask])/y[mask]))*100), 2),
        })
    return pd.DataFrame(rows), oof


def stage2_intervals(X, Y, names, alpha=0.10, folds=10, groups=None):
    """Quantile XGBoost -> per-instance prediction intervals. Validates coverage."""
    lo_q, hi_q = alpha/2, 1-alpha/2
    kf = GroupKFold(n_splits=folds) if groups is not None else KFold(n_splits=folds, shuffle=True, random_state=RNG)
    rows = {}
    for j, name in enumerate(names):
        y = Y[:, j]
        lo = np.zeros(len(y)); hi = np.zeros(len(y))
        for tr, te in kf.split(X, groups=groups):
            for q, store in ((lo_q, lo), (hi_q, hi)):
                m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                                     n_estimators=400, max_depth=4, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8,
                                     random_state=RNG, verbosity=0)
                m.fit(X[tr], y[tr])
                store[te] = m.predict(X[te])
        lo2, hi2 = np.minimum(lo, hi), np.maximum(lo, hi)
        rows[name] = {
            "target": name,
            "nominal_coverage_pct": round((1-alpha)*100, 1),
            "empirical_coverage_pct": round(float(np.mean((y >= lo2) & (y <= hi2))*100), 2),
            "mean_interval_width": round(float(np.mean(hi2-lo2)), 3),
            "median_interval_width": round(float(np.median(hi2-lo2)), 3),
        }
    return pd.DataFrame(rows.values())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--sheet", default=0)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--folds", type=int, default=10)
    a = ap.parse_args()

    df = (pd.read_csv(a.data) if a.data.lower().endswith(".csv")
          else pd.read_excel(a.data, sheet_name=a.sheet))
    print(f"Loaded {a.data}: {df.shape[0]} rows x {df.shape[1]} cols\n")

    cols = detect(df)
    print("Detected columns:")
    for k in FEATURES + TARGETS:
        print(f"  {k:15} -> {cols.get(k, '** NOT FOUND **')}")
    print()

    missing = [c for c in REQUIRED_FEATURES if c not in cols]
    if missing:
        sys.exit(f"STOP: required feature columns absent: {missing}\n"
                 f"Available: {list(df.columns)}")
    have_t = [t for t in TARGETS if t in cols]
    if not have_t:
        sys.exit(f"STOP: no yield target columns found.\nAvailable: {list(df.columns)}")

    feats = [f for f in FEATURES if f in cols]
    work = df[[cols[c] for c in feats + have_t]].apply(pd.to_numeric, errors="coerce")
    work.columns = feats + have_t
    before = len(work)
    work = work.dropna()
    print(f"Rows: {before} -> {len(work)} after dropping incomplete cases")
    if len(work) < 40:
        sys.exit("STOP: too few complete rows for meaningful cross-validation.")

    Yraw = work[have_t].to_numpy(float)
    if len(have_t) == 3:
        s = Yraw.sum(axis=1)
        print(f"Yield closure: mean {s.mean():.1f}%, "
              f"{np.mean((s>90)&(s<110))*100:.0f}% of rows within 90-110%")
        keep = (s > 85) & (s < 115)
        work, Yraw = work[keep], Yraw[keep]
        print(f"Rows after closure filter: {len(work)}")

    X = work[feats].to_numpy(float)
    print(f"\nFeatures used: {feats}")
    print(f"Targets used:  {have_t}\n")

    print("=" * 62)
    print("STAGE 1 — XGBoost point-estimate baseline (10-fold CV)")
    print("=" * 62)
    m1, oof = stage1_baseline(X, Yraw, have_t, a.folds)
    print(m1.to_string(index=False))

    print("\n" + "=" * 62)
    print(f"STAGE 2 — Quantile intervals, nominal {100*(1-a.alpha):.0f}%")
    print("=" * 62)
    m2 = stage2_intervals(X, Yraw, have_t, a.alpha, a.folds)
    print(m2.to_string(index=False))

    m1.to_csv("results_baseline.csv", index=False)
    m2.to_csv("results_intervals.csv", index=False)
    meta = {"source_file": a.data, "n_rows_modelled": int(len(work)),
            "features": feats, "targets": have_t,
            "cv_folds": a.folds, "nominal_coverage": 1-a.alpha}
    json.dump(meta, open("run_metadata.json", "w"), indent=2)
    print("\nWrote results_baseline.csv, results_intervals.csv, run_metadata.json")


if __name__ == "__main__":
    main()
