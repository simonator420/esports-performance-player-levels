"""Reproduce the main age-adjusted player-level models from analysis_data.csv."""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
DATA = pd.read_csv(HERE.parent / "data" / "analysis_data.csv")
LEVELS = ["recreational", "amateur", "semiprofessional", "professional"]
DATA["player_level"] = pd.Categorical(DATA["player_level"], categories=LEVELS, ordered=True)
DATA["level_score"] = DATA["player_level"].cat.codes.astype(float)
OUTCOMES = {
    "ppi_score": ("PPI score", 1),
    "reaction_time_exported": ("Reaction time (exported units)", -1),
    "action_speed_exported": ("Action time (exported actionSpeed; lower is faster)", -1),
    "accuracy_percent": ("Accuracy (%)", 1),
}
rows = []
for outcome, (label, better) in OUTCOMES.items():
    raw = DATA[outcome].astype(float)
    z = better * (raw - raw.mean()) / raw.std(ddof=1)
    model_data = DATA.assign(_z=z)
    fit = smf.ols("_z ~ level_score + age_adjustment_code", data=model_data).fit(cov_type="HC3")
    ci = fit.conf_int().loc["level_score"]
    rows.append({
        "Outcome": label,
        "N": int(fit.nobs),
        "Standardized effect per level": fit.params["level_score"],
        "95% CI lower": ci.iloc[0],
        "95% CI upper": ci.iloc[1],
        "P value": fit.pvalues["level_score"],
    })
results = pd.DataFrame(rows)
results["Holm-adjusted P (secondary outcomes)"] = pd.NA
mask = results["Outcome"] != "PPI score"
results.loc[mask, "Holm-adjusted P (secondary outcomes)"] = multipletests(
    results.loc[mask, "P value"], method="holm"
)[1]
results.to_csv(HERE / "primary_model_results.csv", index=False)
print(results.to_string(index=False))
