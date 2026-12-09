# Biomass pyrolysis yield prediction: does it generalise to an unseen feedstock?

A study project (SOP, BITS Pilani) on machine learning for biomass pyrolysis. It asks how
well an XGBoost yield model predicts for a biomass it hasn't seen, and whether its
prediction intervals are honest.

## The problem

Pyrolysis datasets contain the same feedstock many times, run at different temperatures,
heating rates and particle sizes. Under ordinary random k-fold cross-validation, rows of
the feedstock being tested are also in the training folds. The score then measures
interpolation within known feedstocks, not prediction for a new one. That is usually the
case that matters in practice.

## Approach

My code is `pipeline.py` and `run_option_a.py`.

- **Data.** `data/pyrolysis.xlsx` has 1057 rows. Dropping 11 exact duplicates leaves 1046. No
  other filtering or imputation.
- **Features (14).** Cellulose, hemicellulose, lignin, ash, fixed carbon, volatiles,
  C, H, O, N (wt %), temperature, heating rate, particle size, nitrogen flow rate.
- **Point model.** XGBoost: 400 trees, depth 4, learning rate 0.05, subsample and column
  sample 0.8. It's evaluated with 10-fold CV two ways:
  - random `KFold`
  - `GroupKFold`, grouped by feedstock composition (cellulose, hemicellulose, lignin). There
    are 651 distinct compositions, and the script asserts that no composition appears in
    both a training fold and its test fold.
- **Intervals.** Two quantile XGBoost models (5 % and 95 %) give a nominal 90 % prediction
  interval per row. Under GroupKFold I check how often the true value actually falls
  inside it.
- **Run 2: organic oil.** Bio-liquid yield minus water content. Only 412 rows report water
  content (314 compositions), so this run uses that subset, with GroupKFold.

## Results

These are the numbers committed in `results/results_option_a_stage1.csv` and
`results/results_option_a_intervals.csv`:

| Target | CV | R² | RMSE | MAE | MAPE % |
|---|---|---|---|---|---|
| Bio-liquid yield | random KFold | 0.719 | 5.24 | 3.46 | 9.37 |
| Bio-liquid yield | GroupKFold (by feedstock) | 0.176 | 8.96 | 6.18 | 16.74 |
| Organic oil (n = 412) | GroupKFold (by feedstock) | 0.651 | 5.74 | 3.53 | 22.98 |

| Interval | Nominal coverage | Actual coverage (GroupKFold) | Mean width |
|---|---|---|---|
| Bio-liquid yield | 90 % | 69.6 % | 17.5 wt % |

What this shows:

- **Random CV overstates generalisation.** Holding out whole feedstocks cuts R² from about
  0.71 to 0.16–0.32 (the range across library versions, below), and roughly doubles the
  error.
- **The intervals are too narrow for new feedstocks.** A nominal 90 % interval contains
  the true yield only about 70 % of the time.
- **Organic oil holds up better under GroupKFold** (0.65–0.69). It's fitted on a different,
  smaller subset, though, so it isn't directly comparable with the bio-liquid rows.

**Reproducibility note.** Rerunning `run_option_a.py` on the same data gives slightly
different numbers depending on library versions:

| | Committed | scikit-learn 1.5.2 / 1.6.1, XGBoost 2.1.4 | scikit-learn 1.9.1, XGBoost 2.1.4 |
|---|---|---|---|
| Bio-liquid, random KFold R² | 0.7187 | 0.7137 | 0.7137 |
| Bio-liquid, GroupKFold R² | 0.1755 | 0.1629 | 0.3249 |
| Organic oil, GroupKFold R² | 0.651 | 0.6916 | 0.6939 |
| 90 % interval coverage | 69.6 % | 69.98 % | 71.22 % |

GroupKFold's assignment of feedstocks to folds differs between scikit-learn versions.
The grouped R² is sensitive enough to that assignment to move between 0.16 and 0.32. The
conclusions above hold in every run, but no single grouped-CV number should be quoted
without that spread.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn xgboost openpyxl
python run_option_a.py data/pyrolysis.xlsx   # writes results/results_option_a_*.csv
```

`pipeline.py` also runs on its own (`python pipeline.py <data.csv|xlsx>`). That mode
auto-detects char, oil and gas yield columns and uses random KFold.

## What's open

- The grouped-CV estimate depends on fold assignment. Repeated GroupKFold over several
  shuffles would report its spread instead of a single number.
- The intervals need recalibration before they can be trusted for a new feedstock.

## Who wrote what

- **Dataset authors:** `data/pyrolysis.xlsx`, `data/README_pyrolysis.txt`, `third_party/BioML.py`,
  `third_party/SA_BioML_Pyrolysis.py` (and `third_party/SA_BioML_Pyrolysis.txt`, an identical copy). These are
  unmodified files from the Zenodo record below.
- **My work:** `pipeline.py`, `run_option_a.py`, and the results files
  `results/results_option_a_stage1.csv` and `results/results_option_a_intervals.csv`.
- `data/19205977.json` is the Zenodo metadata export for the record.

## Data & Citation

**Dataset.** Hnin Yee Aye, Fabrizio Scala, Libor Stepanec, Ohn Zin Lin, Dagmar Juchelkova
(2026). *Dataset for Mechanistic Machine Learning for Biomass Pyrolysis* [pyrolysis.xlsx].
Zenodo. https://doi.org/10.5281/zenodo.19205977

This is the citation recommended in the dataset's own `data/README_pyrolysis.txt`. The
Zenodo record itself lists three creators: Ohn Zin Lin, Hnin Yee Aye and Libor Štěpanec.

**License.** Creative Commons Attribution 4.0 International (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/. This is confirmed on the live Zenodo
record, which is open access.

**Changes to the data.** None. `data/pyrolysis.xlsx` and the other four files from the record
are byte-identical (md5) to the Zenodo versions. At analysis time, `run_option_a.py` drops
11 exact duplicate rows in memory, and Run 2 derives an organic-oil target (bio-liquid
minus water). Neither change is written back to the data file.

**Related publication** (the original database):
Pascarella AE, Coppola A, Marrone S, Chirone R, Sansone C, Salatino P. Critical assessment
of machine learning prediction of biomass pyrolysis. *Fuel* 2025;394:135000.
https://doi.org/10.1016/j.fuel.2025.135000
