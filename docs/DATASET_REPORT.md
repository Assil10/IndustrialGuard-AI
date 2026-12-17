# C-MAPSS dataset report (Stage 2)

All numbers below were computed from the downloaded files by
`python scripts/run_eda.py`; raw statistics are in `artifacts/experiments/*_eda.json`.

## Acquisition

- Source mirror: <https://github.com/huster123/c-mapss-full-dataset-/tree/master/Data>
- Original program: NASA Ames Prognostics Center of Excellence (PCoE), C-MAPSS simulator.
- Downloaded: 2026-12-17T11:00:36+00:00.
- Verification: SHA-256 checksums recorded in `data/raw/checksums.json` (gitignored).
  Example: `train_FD001.txt` = `963b5e22825b34d8b21c69e1aeb4af3e647050eb6…`.
- Parser validation: strictly increasing cycles per engine, positive IDs/cycles,
  no duplicate `(engine_id, cycle)` pairs, finite numeric sensors.

## Subset characteristics

| Subset | Train rows | Test rows | Train engines | Test engines | Constant sensors (train) |
|---|---:|---:|---:|---:|---|
| FD001 | 20,631 | 13,096 | 100 | 100 | s1, s5, s10, s16, s18, s19 |
| FD002 | 53,759 | 33,991 | 260 | 259 | none |
| FD003 | 24,720 | 16,596 | 100 | 100 | s1, s5, s16, s18, s19 |
| FD004 | 61,249 | 41,214 | 249 | 248 | none |

Capped RUL (cap = 125) statistics:

| Subset | Mean | Median | Fraction at cap |
|---|---:|---:|---:|
| FD001 | 86.83 | 103 | 39.4% |
| FD002 | 86.91 | 103 | 39.5% |
| FD003 | 93.14 | 123 | 49.4% |
| FD004 | 92.99 | 122 | 49.2% |

FD001 engine lifetimes range from 128 to 362 cycles (mean 206.31). Test trajectories
range from 31 to 303 cycles (mean 130.96).

## Degradation and correlation findings

- FD001 (single operating condition, single fault mode) shows strong monotone sensor
  signals: `s11` (r = −0.775), `s4` (−0.757), `s12` (+0.749), `s7` (+0.733).
- FD004 (six operating conditions, two fault modes) shows much weaker *global*
  correlations (strongest |r| ≈ 0.10 for `s14`). This is expected: operating-regime mixing
  masks degradation trends and motivates condition-aware preprocessing and drift analysis.
- Constant sensors are identified from training engines only and will be removed by
  the preprocessing pipeline; the removal list is persisted per subset.
- No missing values were detected in parsed train/test tables for any subset.

## Leakage controls established at this stage

1. RUL labels for training are derived only from each training engine's last observed cycle.
2. Official test RUL files are loaded for evaluation only; they are never passed to
   scalers, model fitting, or conformal calibration.
3. Engine-grouped split manifests will be generated before windowing and reused by
   every downstream experiment.

## Figures

Generated in `reports/figures/` (also copied to `artifacts/experiments/`):

- `eda_fd001_distributions.png`
- `eda_fd001_rul_correlations.png`
- `eda_fd001_degradation_trends.png`

Equivalent figures exist for FD002–FD004. They are generated from data, not hand-drawn.
