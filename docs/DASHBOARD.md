# Streamlit dashboard

Seven linked views over persisted experiment artifacts. The dashboard contains **no
hardcoded metrics**: every table, chart, and status value is loaded from `artifacts/`,
`reports/figures/`, or the YAML configuration files.

```powershell
python scripts/serve_dashboard.py --host 127.0.0.1 --port 8501
# or
streamlit run dashboard/app.py
```

## Design plan

**Palette.** Graphite `#101820` base, panel `#18222c`, hairline `#2b3a47`, amber `#f0ac43`
for caution or primary emphasis, teal `#38bfa7` for stable states, blue `#6aa9db` for
neutral metadata, and red `#e46a68` for critical states. This is an instrument-panel
palette: the amber belongs to warning thresholds, not decoration.

**Type.** IBM Plex Sans for prose and headings; IBM Plex Mono for values, metrics, and
commands. Values are allowed to be dense because this is an analytical console; prose is
kept below 80 characters. No tracked-out all-caps eyebrow labels or arrow-suffixed CTAs.

**Layout.** A persistent left rail holds the subset selector and the seven named views.
The main canvas is left-aligned and wide. The overview uses one horizontal signal strip;
the remaining pages use two-column chart/table pairs with generous gutters. Structural
lines encode split status and gate outcomes rather than decorating otherwise empty cards.

**Principles.** Show uncertainty next to accuracy. Keep drift and retraining visually
distinct from ordinary model performance. Treat missing artifacts as an explicit empty
state with the command that generates them. Reserve color for meaning, and keep motion
off by default.

## Pages

| Page | Reads | Answers |
|---|---|---|
| Mission control | registry, model comparison, conformal, drift, retraining | What state is the selected subset in? |
| Data and splits | EDA, preprocessing summary, split manifest | How were engines grouped and windows built? |
| Models | `*_all_models.json` or `*_baseline_comparison.json` | Which candidate performs best on official test? |
| Uncertainty | `*_conformal.json`, `*_ensemble_lstm.json` | Are nominal coverages achieved, and how wide are intervals? |
| Drift watch | `*_drift_report.json`, feature-test CSV | Which features moved and how did synthetic shifts affect error? |
| Retraining | `*_retraining.json`, registry, gate figure | Why was a challenger promoted, rejected, or held? |
| Service and reproduction | API smoke artifact, YAML configs, artifact inventory | Which endpoints work and how is the run reproduced? |

## Data contract

- Data loaders live in `src/industrialguard/dashboard/data.py` and are cached with
  `st.cache_data`.
- A missing artifact produces an empty state with the generating CLI command. The app
  does not substitute example values.
- Absolute model paths in persisted metadata are rendered as project-relative paths.
- The subset selector is populated from existing `*_preprocessing.json` artifacts.

## Verification

```powershell
python -m pytest -q tests/test_dashboard.py
```

The suite renders the main app and each of the seven views with `AppTest`, asserts that
the artifact loaders return the expected shapes, and checks that known computed metrics
from the experiments do not appear as literals in dashboard source code.

## Caveats

- The API and dashboard are local research interfaces. No authentication is implemented.
- Both cache the champion model; restart after a promotion.
- Coverage is marginal under exchangeability. After a drift alert, intervals are
  diagnostics until the model is revalidated.
- Synthetic shift scenarios and simulated newly labeled engines are not evidence from a
  deployed industrial system.
