#!/usr/bin/env python3
"""
Option A runs on pyrolysis.xlsx (Aye et al. 2026, Zenodo 10.5281/zenodo.19205977).

Run 1  bio-liquid yield, Stage 1 random KFold vs GroupKFold (by C/H/L composition),
       Stage 2 quantile intervals under GroupKFold.
Run 2  organic oil = bio-liquid - water (water-complete rows), Stage 1 GroupKFold.

Only cleaning step: drop exact duplicate rows. No imputation, no other filtering.
Hyperparameters are the pipeline.py defaults, untouched.
"""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from pipeline import stage1_baseline, stage2_intervals

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/pyrolysis.xlsx"
FEATS = ["Cellulose(wt%)", "Hemicellulose(wt%)", "Lignin(wt%)", "Ash(wt%)",
         "FixedCarbon(wt%)", "Volatiles(wt%)", "C(wt%)", "H(wt%)", "O(wt%)", "N(wt%)",
         "T(°C)", "HeatingRate(°C/min)", "ParticleSize(mm)", "FlowRate-Nitrogen(ml/min)"]
COMP = ["Cellulose(wt%)", "Hemicellulose(wt%)", "Lignin(wt%)"]
LIQ, WATER = "bio-liquid yield(wt%)", "Water content"

raw = pd.read_excel(DATA)
df = raw.drop_duplicates().reset_index(drop=True)
print(f"Loaded {raw.shape}; dropped {len(raw) - len(df)} exact duplicate rows -> {len(df)}")
assert df[FEATS + [LIQ]].notna().all().all(), "unexpected missing values in features/target"


def check_grouping(X, groups, folds=10):
    for tr, te in GroupKFold(folds).split(X, groups=groups):
        assert not set(groups[tr]) & set(groups[te]), "feedstock leaked across folds"


# ---------------------------------------------------------------- Run 1
X, Y = df[FEATS].to_numpy(float), df[[LIQ]].to_numpy(float)
g = df.groupby(COMP, sort=False).ngroup().to_numpy()
check_grouping(X, g)
print(f"\nRUN 1  bio-liquid yield  n={len(df)}  distinct compositions={g.max() + 1}")
r_rand, _ = stage1_baseline(X, Y, ["bio-liquid (random KFold)"])
r_grp, _ = stage1_baseline(X, Y, ["bio-liquid (GroupKFold)"], groups=g)
print(pd.concat([r_rand, r_grp]).to_string(index=False))
iv = stage2_intervals(X, Y, ["bio-liquid (GroupKFold)"], groups=g)
print(iv.to_string(index=False))

# ---------------------------------------------------------------- Run 2
w = df.dropna(subset=[WATER]).reset_index(drop=True)
oil = (w[LIQ] - w[WATER]).to_numpy(float)
print(f"\nRUN 2  organic oil  n={len(w)} (excluded {len(df) - len(w)} rows without water content)")
print(f"organic oil range {oil.min():.2f}..{oil.max():.2f}, rows <= 0: {(oil <= 0).sum()}")
X2, g2 = w[FEATS].to_numpy(float), w.groupby(COMP, sort=False).ngroup().to_numpy()
check_grouping(X2, g2)
print(f"distinct compositions={g2.max() + 1}")
r2, _ = stage1_baseline(X2, oil[:, None], ["organic oil (GroupKFold)"], groups=g2)
print(r2.to_string(index=False))

pd.concat([r_rand, r_grp, r2]).to_csv("results/results_option_a_stage1.csv", index=False)
iv.to_csv("results/results_option_a_intervals.csv", index=False)
print("\nWrote results/results_option_a_stage1.csv, results/results_option_a_intervals.csv")
