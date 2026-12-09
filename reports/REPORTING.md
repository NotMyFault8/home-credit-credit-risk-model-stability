# Reporting outputs

The project's reporting layer includes Python-generated charts, compact CSV summaries, an artifact-generated Markdown validation report, and a packaged Tableau workbook under `tableau/`. It runs locally and has no managed dashboard service.

## Chart

[`model-stability.png`](model-stability.png) shows final-holdout behavior for the full-source and internal-fallback models. The figure is generated from the evaluation outputs:

```bash
python scripts/plot_results.py reports/competition/bi reports/model-stability.png
```

To regenerate against the fictional end-to-end example, point the script at `reports/demo/bi` and write to a separate path so the real-data figure stays clearly identified.

## Summary tables

The pipeline writes small CSV tables under `reports/competition/bi/` and `reports/demo/bi/`:

- `risk_summary_weekly.csv` tracks scored volume, risk bands, model mode, observation cutoff and whether labels are mature.
- `model_performance_weekly.csv` tracks weekly AUC, Gini and Brier score where enough mature labels are available.
- `calibration_weekly.csv` groups raw and calibrated predictions into development-frozen score bins and includes application/event counts.
- `calibration_comparison.csv` quantifies raw versus calibrated AUC/Gini, Brier, log loss, ECE, O/E and calibration intercept/slope.
- `segment_performance.csv` compares overall and frozen application/risk segments, with explicit non-estimable states.
- `data_quality_weekly.csv` tracks numeric/categorical PSI, missingness and source coverage.
- `score_stability_weekly.csv` tracks raw/calibrated score distributions and PSI.
- `stability_alerts.csv` records threshold, affected week, model version and reference scope.
- `pipeline_runs.csv` records each pipeline run, its status, duration, row count and peak memory.

Python computes metrics before export. Keep model modes, weeks, label maturity and sample scope visible when comparing rows. AUC and Gini are not additive; use the overall evaluation metrics for whole-period comparisons. Empty metric cells mean unavailable, not zero.

Each new run also writes `MODEL_VALIDATION_REPORT.md`, `validation-calibration.svg` and `validation-weekly-auc.svg`. See the committed [validation report](MODEL_VALIDATION_REPORT.md) for the latest retrospective evidence.

The October 31 real-data extension evidence is published separately under [`competition-extension/`](competition-extension/) so the original October 24 aggregate artifacts remain intact.

## Cutoff table

[`competition/cutoff_table.md`](competition/cutoff_table.md) and [`competition/cutoff_table.csv`](competition/cutoff_table.csv) list approval rate and bad rate at fixed score thresholds for the full-source and internal-fallback models. The pipeline does not write these files. [`scripts/cutoff_table.py`](../scripts/cutoff_table.py) generates them separately from the October 24 run's predictions:

```bash
python scripts/cutoff_table.py artifacts/competition/predictions.parquet reports/competition
```

- **Rule:** an application is approved when its score is at or below the cutoff.
- **Approval rate:** approved applications divided by all holdout applications in that model mode.
- **Bad rate:** observed default rate among approved applications. An empty cell means no applications were approved.
- **Scope:** Week 88–91 holdout and raw, uncalibrated scores. A cutoff on calibrated scores would give a different approval rate for the same value.
- **Cutoffs:** a fixed probability grid from 0.01 to 0.20, plus 1.0 (approve all). The grid was set in advance and is not derived from holdout quantiles.

Columns in the CSV: `mode`, `model_version`, `score_cutoff`, `applications`, `approved`, `approval_rate`, `approved_bads`, `bad_rate`. Rates are fractions from 0 to 1. The figures are descriptive and retrospective, not a recommended lending policy.

See [measured results](RESULTS.md) for real-data values and limitations, and [the data guide](../docs/data-dictionary.md) for table grain and definitions.
