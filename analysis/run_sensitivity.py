"""Run the minimal sensitivity analyses reported for the four study outcomes."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf


HERE = Path(__file__).resolve().parent
DATA = pd.read_csv(HERE.parent / "data" / "analysis_data.csv")
LEVELS = ["recreational", "amateur", "semiprofessional", "professional"]
DATA["player_level"] = pd.Categorical(
    DATA["player_level"], categories=LEVELS, ordered=True
)
DATA["level_score"] = DATA["player_level"].cat.codes.astype(float)

# All outcomes are standardized so that positive values indicate better performance.
OUTCOMES = {
    "ppi_score": ("PPI score", 1),
    "reaction_time_exported": ("Reaction time (ms)", -1),
    "action_speed_exported": ("Action speed (mm/ms)", 1),
    "accuracy_percent": ("Click hit rate (%)", 1),
}

MODEL_SPECS = (
    ("Age-adjusted OLS", "_z ~ level_score + age_adjustment_code", "ols", False),
    ("Unadjusted OLS", "_z ~ level_score", "ols", False),
    ("Age-adjusted Huber regression", "_z ~ level_score + age_adjustment_code", "huber", False),
    ("Age-adjusted OLS without professionals", "_z ~ level_score + age_adjustment_code", "ols", True),
)

rows = []
for outcome, (label, direction) in OUTCOMES.items():
    raw = DATA[outcome].astype(float)
    # Use the full-sample SD for every sensitivity model so effects remain comparable.
    standardized = direction * (raw - raw.mean()) / raw.std(ddof=1)
    model_data = DATA.assign(_z=standardized)

    for model_name, formula, estimator, exclude_professionals in MODEL_SPECS:
        subset = model_data
        if exclude_professionals:
            subset = subset.loc[subset["player_level"] != "professional"].copy()

        if estimator == "huber":
            fit = smf.rlm(formula, data=subset).fit()
        else:
            fit = smf.ols(formula, data=subset).fit(cov_type="HC3")

        ci = fit.conf_int().loc["level_score"]
        rows.append(
            {
                "Outcome": label,
                "Model": model_name,
                "N": int(fit.nobs),
                "Standardized effect per level": fit.params["level_score"],
                "95% CI lower": ci.iloc[0],
                "95% CI upper": ci.iloc[1],
                "P value": fit.pvalues["level_score"],
            }
        )

results = pd.DataFrame(rows)
results.to_csv(HERE / "sensitivity_model_results.csv", index=False)
print(results.to_string(index=False))
