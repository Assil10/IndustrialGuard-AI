# NASA C-MAPSS data

## Source attribution

The turbofan engine degradation dataset was created by the **NASA Ames Research Center
Prognostics Center of Excellence (PCoE)** as part of the C-MAPSS simulator suite.

- Original program page (historical): NASA PCoE Prognostic Data Repository
  <https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/>
- Current NASA Ames Intelligent Systems Division:
  <https://www.nasa.gov/ames/intelligent-systems>
- Public mirror used by `scripts/download_data.py` for reproducible automated download:
  <https://github.com/huster123/c-mapss-full-dataset-/tree/master/Data>

NASA does not claim copyright within the United States. This project does **not** claim
ownership of the dataset and does not commit raw or processed dataset files to Git.

Recommended citation (dataset):

> Saxena, A., Goebel, K., Simon, D., & Eklund, P. (2008). Damage propagation modeling
> for aircraft engine run-to-failure simulation. *International Conference on
> Prognostics and Health Management (PHM 2008)*. NASA Ames Research Center.

## Files

Four subsets are supported:

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---:|---:|---:|---:|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 249 | 248 | 6 | 2 |

Each `train_FDxxx.txt` row contains:

1. Engine unit number (1-based)
2. Operational cycle
3. Three operational settings
4. 21 sensor measurements (`s1` … `s21`)

Columns are whitespace-separated and have **no header row**.

`test_FDxxx.txt` contains truncated trajectories. The corresponding `RUL_FDxxx.txt`
contains one final-cycle RUL value per test engine, in engine order.

## Local storage

```
data/raw/         downloaded .txt files (gitignored)
data/processed/   engineered parquet/CSV artifacts (gitignored)
```

Download with checksum verification:

```powershell
python scripts/download_data.py --subsets FD001 FD002 FD003 FD004
```

## Licensing note

The MIT license in this repository applies to project source code only. Dataset usage
must comply with NASA's terms. Do not publish dataset files to Hugging Face or another
external registry without verifying licensing and attribution requirements.
