"""Reproduce the extended analyses that can be run on the public dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor


HERE = Path(__file__).resolve().parent
OUT = HERE / "extended_results"
OUT.mkdir(exist_ok=True)
DATA = pd.read_csv(HERE.parent / "data" / "analysis_data.csv")
LEVELS = ["recreational", "amateur", "semiprofessional", "professional"]
DATA["player_level"] = pd.Categorical(DATA["player_level"], LEVELS, ordered=True)
DATA["level_score"] = DATA["player_level"].cat.codes.astype(float)
DATA["year_2026"] = (DATA["study_year"] == 2026).astype(int)
OUTCOMES = {
    "ppi_score": ("PPI score", 1),
    "reaction_time_exported": ("Reaction time (ms)", -1),
    "action_speed_exported": ("Action speed (mm/ms)", 1),
    "accuracy_percent": ("Click hit rate (%)", 1),
}
SEED = 42


def standardize(column, direction):
    values = DATA[column].astype(float)
    return direction * (values - values.mean()) / values.std(ddof=1)


def fit_effect(data, outcome, rhs="level_score + age_adjustment_code"):
    fit = smf.ols(f"{outcome} ~ {rhs}", data=data).fit(cov_type="HC3")
    ci = fit.conf_int().loc["level_score"]
    return fit, float(fit.params["level_score"]), float(ci.iloc[0]), float(ci.iloc[1])


def partial_r_squared(fit, term="level_score"):
    statistic = float(fit.tvalues[term])
    return statistic ** 2 / (statistic ** 2 + float(fit.df_resid))


for variable, (_, direction) in OUTCOMES.items():
    DATA[f"z_{variable}"] = standardize(variable, direction)


# Ordered models with and without year adjustment.
year_rows = []
for variable, (label, _) in OUTCOMES.items():
    for model, predictors, rhs in [
        ("M0", "Player level", "level_score"),
        ("M1 Primary", "Player level + age", "level_score + age_adjustment_code"),
        ("M2 Sensitivity", "Player level + age + study year", "level_score + age_adjustment_code + year_2026"),
    ]:
        fit, effect, low, high = fit_effect(DATA, f"z_{variable}", rhs)
        raw_fit = smf.ols(f"{variable} ~ {rhs}", data=DATA).fit(cov_type="HC3")
        raw_ci = raw_fit.conf_int().loc["level_score"]
        year_rows.append({
            "Outcome": label, "Model": model, "Predictors": predictors, "N": int(fit.nobs),
            "Raw coefficient": raw_fit.params["level_score"], "Raw 95% CI lower": raw_ci.iloc[0],
            "Raw 95% CI upper": raw_ci.iloc[1], "Standardized effect per level": effect,
            "Standardized 95% CI lower": low, "Standardized 95% CI upper": high,
            "P value": float(fit.pvalues["level_score"]),
            "Partial R2 for player level": partial_r_squared(fit),
        })
pd.DataFrame(year_rows).to_csv(OUT / "year_adjusted_models.csv", index=False)


# Categorical player-level models and age-adjusted means.
omnibus_rows, mean_rows = [], []
for variable, (label, direction) in OUTCOMES.items():
    fit = smf.ols(f"{variable} ~ C(player_level) + age_adjustment_code", DATA).fit(cov_type="HC3")
    terms = [name for name in fit.params.index if name.startswith("C(player_level)")]
    restriction = ", ".join(f"{name} = 0" for name in terms)
    test = fit.wald_test(restriction, scalar=True)
    omnibus_rows.append({"Outcome": label, "Wald statistic": float(test.statistic), "df": len(terms), "P value": float(test.pvalue)})
    mean_age = float(DATA["age_adjustment_code"].mean())
    for level in LEVELS:
        new = pd.DataFrame({"player_level": pd.Categorical([level], LEVELS, ordered=True), "age_adjustment_code": [mean_age]})
        prediction = fit.get_prediction(new).summary_frame(alpha=0.05).iloc[0]
        mean_rows.append({"Outcome": label, "Player level": level, "Adjusted mean": prediction["mean"],
                          "95% CI lower": prediction["mean_ci_lower"], "95% CI upper": prediction["mean_ci_upper"]})
pd.DataFrame(omnibus_rows).to_csv(OUT / "categorical_omnibus.csv", index=False)
pd.DataFrame(mean_rows).to_csv(OUT / "adjusted_means.csv", index=False)


# Spearman correlations with participant-level bootstrap confidence intervals.
rng = np.random.default_rng(SEED)
corr_variables = [(key, value[0]) for key, value in OUTCOMES.items()]
corr_rows = []
for i, (left, left_label) in enumerate(corr_variables):
    for right, right_label in corr_variables[i + 1:]:
        x, y = DATA[left].to_numpy(float), DATA[right].to_numpy(float)
        rho, p_value = stats.spearmanr(x, y)
        boot = np.empty(5000)
        for b in range(len(boot)):
            idx = rng.integers(0, len(DATA), len(DATA))
            boot[b] = stats.spearmanr(x[idx], y[idx]).statistic
        corr_rows.append({"Variable 1": left_label, "Variable 2": right_label,
                          "Spearman rho": rho, "95% CI lower": np.nanquantile(boot, 0.025),
                          "95% CI upper": np.nanquantile(boot, 0.975), "P value": p_value})
pd.DataFrame(corr_rows).to_csv(OUT / "correlations.csv", index=False)


# Fractional logistic sensitivity analysis for click hit rate.
DATA["accuracy_fraction"] = DATA["accuracy_percent"] / 100.0
fractional = smf.glm("accuracy_fraction ~ level_score + age_adjustment_code", DATA,
                     family=sm.families.Binomial()).fit(cov_type="HC0")
ci = fractional.conf_int().loc["level_score"]
pd.DataFrame([{
    "Term": "Player level (one-level increase)",
    "Log-odds coefficient": fractional.params["level_score"],
    "95% CI lower": ci.iloc[0], "95% CI upper": ci.iloc[1],
    "P value": fractional.pvalues["level_score"],
    "Odds ratio": np.exp(fractional.params["level_score"]),
}]).to_csv(OUT / "fractional_logit.csv", index=False)

prediction_rows = []
mean_age = float(DATA["age_adjustment_code"].mean())
for score, level in enumerate(LEVELS):
    new = pd.DataFrame({"level_score": [float(score)], "age_adjustment_code": [mean_age]})
    prediction = fractional.get_prediction(new).summary_frame(alpha=0.05).iloc[0]
    prediction_rows.append({"Player level": level, "Predicted click hit rate (%)": 100 * prediction["mean"],
                            "95% CI lower": 100 * prediction["mean_ci_lower"],
                            "95% CI upper": 100 * prediction["mean_ci_upper"]})
pd.DataFrame(prediction_rows).to_csv(OUT / "fractional_logit_predictions.csv", index=False)
fitted = fractional.predict(DATA)
average_marginal_effect = float(np.mean(100 * fitted * (1 - fitted) * fractional.params["level_score"]))
pd.DataFrame([{"Term": "Player level (one-level increase)",
               "Average marginal effect (percentage points)": average_marginal_effect}]).to_csv(
                   OUT / "fractional_logit_marginal_effect.csv", index=False)


# PPI reconstruction and component analyses. T2 was not administered, so its
# contribution is zero in these exports.
DATA["hits_component"] = DATA["target_count"] / 40.0
DATA["inverse_rt_component"] = 120.0 / DATA["reaction_time_exported"]
DATA["action_speed_component"] = DATA["action_speed_exported"] / 2.0
components = ["hits_component", "inverse_rt_component", "action_speed_component"]
component_labels = {"hits_component": "Hits / 40", "inverse_rt_component": "120 / reaction time",
                    "action_speed_component": "Action speed / 2", "ppi_score": "Exported PPI"}
DATA["ppi_reconstructed"] = 25.0 * DATA[components].sum(axis=1)
error = DATA["ppi_reconstructed"] - DATA["ppi_score"]
pd.DataFrame([{
    "Participants": len(DATA), "Maximum absolute error": error.abs().max(),
    "Mean absolute error": error.abs().mean(), "RMSE": np.sqrt(np.mean(error ** 2)),
    "Pearson correlation": stats.pearsonr(DATA["ppi_score"], DATA["ppi_reconstructed"]).statistic,
}]).to_csv(OUT / "ppi_reconstruction.csv", index=False)
DATA[components + ["ppi_score"]].rename(columns=component_labels).corr(method="spearman").to_csv(OUT / "ppi_component_correlations.csv")

component_rows = []
variance_sum = sum(DATA[c].var(ddof=1) for c in components)
for component in components:
    values = DATA[component]
    component_rows.append({"Component": component_labels[component], "N": len(values), "Mean": values.mean(),
                           "SD": values.std(ddof=1), "Variance": values.var(ddof=1), "Min": values.min(),
                           "Max": values.max(), "Share of summed component variances": values.var(ddof=1) / variance_sum})
pd.DataFrame(component_rows).to_csv(OUT / "ppi_component_descriptives.csv", index=False)

component_loo_rows = []
for omitted in components:
    remaining = [c for c in components if c != omitted]
    alt = 100.0 / len(remaining) * DATA[remaining].sum(axis=1)
    local = DATA.assign(z_alt=(alt - alt.mean()) / alt.std(ddof=1))
    fit, effect, low, high = fit_effect(local, "z_alt")
    component_loo_rows.append({"Omitted component": component_labels[omitted], "N": int(fit.nobs),
                               "Standardized effect": effect, "95% CI lower": low, "95% CI upper": high,
                               "P value": fit.pvalues["level_score"]})
pd.DataFrame(component_loo_rows).to_csv(OUT / "ppi_leave_one_component_out.csv", index=False)


# Nonparametric bootstrap confidence intervals for the primary coefficients.
def bootstrap_effect(data, outcome, iterations=10000, stratified=False):
    local_rng = np.random.default_rng(SEED)
    y = data[outcome].to_numpy(float)
    level = data["level_score"].to_numpy(float)
    age = data["age_adjustment_code"].to_numpy(float)
    groups = [np.flatnonzero(level == value) for value in range(4)]
    effects = np.empty(iterations)
    for iteration in range(iterations):
        if stratified:
            idx = np.concatenate([local_rng.choice(group, len(group), replace=True) for group in groups])
        else:
            idx = local_rng.integers(0, len(data), len(data))
        design = np.column_stack([np.ones(len(idx)), level[idx], age[idx]])
        effects[iteration] = np.linalg.lstsq(design, y[idx], rcond=None)[0][1]
    return effects


bootstrap_rows = []
for variable, (label, _) in OUTCOMES.items():
    point = smf.ols(f"z_{variable} ~ level_score + age_adjustment_code", DATA).fit().params["level_score"]
    for stratified in (False, True):
        effects = bootstrap_effect(DATA, f"z_{variable}", stratified=stratified)
        bootstrap_rows.append({"Outcome": label,
            "Bootstrap": "Stratified by player level" if stratified else "Unstratified participant bootstrap",
            "Iterations": 10000, "Seed": SEED, "Standardized point estimate": point,
            "Bootstrap 95% CI lower": np.quantile(effects, 0.025),
            "Bootstrap 95% CI upper": np.quantile(effects, 0.975), "Bootstrap SE": effects.std(ddof=1)})
pd.DataFrame(bootstrap_rows).to_csv(OUT / "bootstrap_confidence_intervals.csv", index=False)


# Leave-one-observation-out influence and model diagnostics without identifiers.
loo_rows, diagnostic_rows = [], []
for variable, (label, _) in OUTCOMES.items():
    fit = smf.ols(f"z_{variable} ~ level_score + age_adjustment_code", DATA).fit()
    full_effect = fit.params["level_score"]
    estimates = []
    for index in DATA.index:
        reduced = DATA.drop(index=index)
        estimates.append(smf.ols(f"z_{variable} ~ level_score + age_adjustment_code", reduced).fit().params["level_score"])
    estimates = np.asarray(estimates)
    loo_rows.append({"Outcome": label, "Full-sample estimate": full_effect,
                     "Minimum leave-one-out estimate": estimates.min(), "Maximum leave-one-out estimate": estimates.max(),
                     "Maximum absolute change": np.max(np.abs(estimates - full_effect))})
    influence = fit.get_influence()
    cooks, leverage = influence.cooks_distance[0], influence.hat_matrix_diag
    student = influence.resid_studentized_external
    bp = het_breuschpagan(fit.resid, fit.model.exog)
    design = pd.DataFrame(fit.model.exog, columns=fit.model.exog_names)
    n, p = int(fit.nobs), int(fit.df_model + 1)
    diagnostic_rows.append({"Outcome": label, "Breusch-Pagan P": bp[1],
        "Jarque-Bera P": stats.jarque_bera(fit.resid).pvalue, "Maximum Cook distance": cooks.max(),
        "Cook distance > 4/N, n": int(np.sum(cooks > 4 / n)), "Maximum leverage": leverage.max(),
        "Leverage > 2p/N, n": int(np.sum(leverage > 2 * p / n)),
        "Externally studentized residual |r| > 3, n": int(np.sum(np.abs(student) > 3)),
        "VIF player level": variance_inflation_factor(design.to_numpy(), design.columns.get_loc("level_score")),
        "VIF age": variance_inflation_factor(design.to_numpy(), design.columns.get_loc("age_adjustment_code"))})
pd.DataFrame(loo_rows).to_csv(OUT / "leave_one_observation_out.csv", index=False)
pd.DataFrame(diagnostic_rows).to_csv(OUT / "model_diagnostics.csv", index=False)

print(f"Extended results written to {OUT}")
