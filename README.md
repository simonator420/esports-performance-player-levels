# Multidimensional assessment of psychomotor performance across esports player levels

Minimal reproducibility repository for the paper's primary analysis of SciTEP performance outcomes across self-reported esports player levels.

## Contents

- `data/analysis_data.csv` — 125 records used in the primary models, with six analysis variables.
- `analysis/run_primary.py` — age-adjusted ordered player-level models for four outcomes.
- `analysis/run_sensitivity.py` — a minimal set of sensitivity models: unadjusted OLS, age-adjusted Huber regression and age-adjusted OLS after excluding professional players.
- `requirements.txt` — Python packages needed to run the analysis.
- `CITATION.cff` — citation metadata for this repository.

Manuscript files, source workbooks, participant forms, export files, linkage audits, images, and repeated-measurement records are not included.

## Reproduce the primary analysis

Use Python 3.12 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/run_primary.py
python analysis/run_sensitivity.py
```

The scripts write `analysis/primary_model_results.csv` and `analysis/sensitivity_model_results.csv`. Primary OLS models use HC3 robust standard errors. PPI is the primary outcome. The other three outcomes are secondary and use Holm adjustment in the primary analysis. Sensitivity models are included to assess whether the estimated player-level associations depend strongly on model specification or the small professional group.

## Data fields

- `age_adjustment_code` — transformed covariate used to adjust for age. Values are not age in years. The transformation preserves age adjustment in the primary models; the age coefficient is not interpretable in years.
- `player_level` — self-reported level, ordered recreational, amateur, semiprofessional, professional.
- `ppi_score` — overall PPI score.
- `reaction_time_exported` — SciTEP reaction time in milliseconds (ms); lower values indicate faster responses.
- `action_speed_exported` — SciTEP action speed in millimetres per millisecond (mm/ms); higher values indicate faster cursor movement.
- `accuracy_percent` — click hit rate reconstructed as 100 × destroyed targets / total clicks.

Rows are shuffled. There are no participant IDs, names, nicknames, exact ages, dates, test IDs, form names, source filenames, or linkage keys. Only first observations used in the primary models are present. The six returning participants' row-level paired results are omitted because this subset is small and creates additional re-identification risk.

## Citation

Please cite the associated manuscript and this repository. The manuscript is in preparation; add its final citation and an archived version DOI when available.
