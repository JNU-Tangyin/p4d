# Property-for-Debt Capital Investment Decisions: An Auditable Symbolic Regression Framework

Code companion for the study *Property-for-Debt Capital Investment Decisions under Liquidity Constraints: An Auditable Symbolic Regression Framework* (submitted to The Engineering Economist).

## Overview

This project applies symbolic regression to Property-for-Debt (PfD) decisions of a Chinese construction enterprise (H Company), using 71 real projects (710 analytical records after Gaussian Copula augmentation). Two tasks:

- **Classification (investment screening)**: whether to accept a PfD project (historical accept/reject pattern)
- **Regression (profit prediction)**: expected profit (10k CNY), translated into two economic decision indicators: **cost headroom** and **minimum recovery threshold**

Main method: **PySR** ( PhySO and gplearn are retained in E1 for method comparison). Evaluation: 10-fold StratifiedGroupKFold (project-grouped, seed 42), feature selection and standardisation inside each fold.

## Repository structure

```
p4d/
├── main.py                      # Main entry (dual-task)
├── config/                      # Dataset & experiment configs
├── src/                         # Preprocessing, PySR/PhySO/gplearn wrappers, evaluation
├── experiments/                 # E1 method comparison / E2 seed sensitivity / E3 cost / E4 regression / E5 policy regret
├── scripts/                     # Analysis & figure scripts (incl. plots/)
├── data/                        # Project data (71 projects)
├── results/
│   ├── investment_decision/     # Paper-critical results: 10-fold metrics, F1 thresholds, regression CV, training history
│   └── outputs_summary/         # E1-E5 summary CSVs (incl. augmented variants)
├── figures/
│   ├── pysr/                    # Paper figures (PCA boundaries, Pareto front, convergence, etc.)
│   │   └── pca_analysis/point_data/   # Supervisor data package: point-level data + search records
│   └── ...                      # Earlier PhySO-era figures (kept for history)
└── docs/                        # Project handover & methodology notes (Chinese)
```

## Key results

| Task | Method | Metric (10-fold) |
|------|--------|------------------|
| Screening | PySR | F1 = 0.917 +/- 0.079 |
| Screening | gplearn | F1 = 0.895 +/- 0.094 |
| Screening | PhySO | F1 = 0.620 +/- 0.384 |
| Profit prediction | PySR | R2 = 0.946 |

## Supervisor data package (`figures/pysr/pca_analysis/point_data/`)

- `figure_S1_S5_pca_points_fold2.csv` - point-level PCA coordinates, true/predicted labels, probabilities for Fold 2 (Supplementary Figures S1 & S5)
- `figure_S5_pca_full_dataset_points.csv` - full-dataset PCA reference
- `sr_search_records/` - symbolic regression search records: hall-of-fame (Pareto fronts) for classification Fold 2 and regression Fold 5, per-generation training history, and an index of all 618 PySR runs
- `README_数据包说明.md` - exact reconstruction pipeline and documented caveats

Full raw search outputs (618 run directories, ~122 MB, hall_of_fame.csv + checkpoint.pkl each) are archived locally and not included in the repository; the index in `sr_search_records/all_runs_index.csv` references them by run ID.

## Environment

Python 3.8+; see `requirements.txt`. Key dependencies: pysr, physo, gplearn, scikit-learn, pandas, gcimpute (Gaussian Copula augmentation).

## Reproduction

```bash
python main.py --dataset investment_decision                 # classification (screening)
python main.py --dataset investment_decision_regression      # profit prediction
python experiments/E1_sr_comparison.py                       # method comparison
python experiments/E4_regression_cv.py                       # regression CV
```
