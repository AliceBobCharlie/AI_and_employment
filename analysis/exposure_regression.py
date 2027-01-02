#!/usr/bin/env python3
"""
exposure_regression.py -- regress the measures of AI exposure, the nine domains of
the OECD index, and the change in the share of workers aged 22-25 on the axes R1-R6.

Inputs: data/prepared/exposure.csv, data/prepared/master_clean.csv,
        data/prepared/labour_clean.csv, data/prepared/young_worker_share.csv,
        output/pca_rotated/occupation_coordinates.csv
Outputs, in output/exposure_regression/:
  coefficients.csv         one row per measure and axis
  fit.csv                  one row per measure
  correlations.csv         one row and one column per measure
  oecd_domains.csv         one row per domain of the OECD index and axis
  young_coefficients.csv   one row per survey, period and axis
  young_fit.csv            one row per survey and period
  young_correlations.csv   one row per survey and period
  young_groups.csv         one row per survey, period and exposure measure

The occupations are those of occupation_coordinates.csv. No regression or
correlation is weighted.

regress() fits an ordinary least squares regression of one column on the six
axes together. The axes are in standard deviations. The standard errors are
clustered by the codes in another column. The p values and the 95% confidence
intervals use the t distribution with one degree of freedom less than the number
of codes. In its table, coefficient is the change in the outcome per standard
deviation of the axis, and standardised is the coefficient over the standard
deviation of the outcome.

measure_regressions() regresses the measures named in MEASURES, in their original
values, with standard errors clustered by BLS code (bls_code). The Microsoft score
is the mean of the columns in MICROSOFT, the user score and the AI score. An
occupation without a value is left out of the tables of that measure. It returns:
  coefficients   the tables of regress()
  fit            the number of occupations and of BLS codes, the R2 of
                 regress(), and the five-fold cross-validated R2 of a ridge
                 regression on all O*NET feature columns (cv_r2() of
                 labour_market_regression.py). Occupations with the same BLS code
                 stay in the same fold.
  correlations   the Pearson correlations between the measures. Each pair uses
                 the occupations that have a value in both.
  oecd_domains   the tables of regress() for the score in each of the nine domains
                 of the OECD index. The score is the gap in the column of
                 OECD_DOMAINS multiplied by -1.

young_regressions() regresses the change in the share of workers aged 22-25, in
percentage points, over the periods in PERIODS. Each survey has one period after
2022 and one before. An occupation takes the shares of its Census code
(census_code of labour_clean.csv), and the standard errors are clustered by that
code. It returns:
  young_coefficients   the tables of regress()
  young_fit            the number of occupations and of Census codes, the mean and
                       the standard deviation of the change, and the R2 of
                       regress()
  young_correlations   the Pearson correlation of the change with each axis and
                       with the exposure columns in YOUNG_COMPARED. An occupation
                       without a value is left out of that correlation.
  young_groups         the mean change in the two most exposed fifths of the
                       occupations, the mean change in the other three, and the
                       first minus the second, for each exposure column in
                       YOUNG_COMPARED. An occupation without a value is left out
                       of both groups.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from labour_market_regression import FEATURE_PREFIXES, cv_r2

EXPOSURE = Path("data/prepared/exposure.csv")
MASTER = Path("data/prepared/master_clean.csv")
LABOUR = Path("data/prepared/labour_clean.csv")
YOUNG_SHARE = Path("data/prepared/young_worker_share.csv")
AXES = Path("output/pca_rotated/occupation_coordinates.csv")
OUT = Path("output/exposure_regression")

AXIS_NAMES = ["R1", "R2", "R3", "R4", "R5", "R6"]
MICROSOFT = ["exp_microsoft_user", "exp_microsoft_ai"]
MEASURES = {
    "exp_felten_aioe": "AIOE",
    "exp_eloundou_gpt_beta": "Eloundou et al., beta",
    "exp_eisfeldt_total": "Eisfeldt et al., total",
    "microsoft": "Microsoft",
    "exp_oecd_index_reversed": "OECD",
    "exp_claude_observed": "observed exposure",
    "exp_claude_automation_intensity": "automation intensity",
    "exp_claude_automation_coverage": "automation coverage",
}
YOUNG_COMPARED = [
    "exp_eloundou_gpt_beta", "exp_claude_observed",
    "exp_claude_automation_intensity", "exp_claude_automation_coverage",
]
OECD_DOMAINS = {
    "exp_oecd_gap_language": "language",
    "exp_oecd_gap_social": "social interaction",
    "exp_oecd_gap_problem_solving": "problem solving",
    "exp_oecd_gap_creativity": "creativity",
    "exp_oecd_gap_metacognition": "metacognition",
    "exp_oecd_gap_knowledge": "knowledge, learning and memory",
    "exp_oecd_gap_vision": "vision",
    "exp_oecd_gap_manipulation": "manipulation",
    "exp_oecd_gap_robotics": "robotic intelligence",
}

# survey, period -> the first and the last year
PERIODS = {
    ("acs", "after"): (2022, 2024),
    ("acs", "before"): (2019, 2022),
    ("cps", "after"): (2022, 2026),
    ("cps", "before"): (2020, 2022),
}


def regress(data, outcome, code):
    """The coefficient table of one outcome, and the R2. code is the column to cluster by."""
    y = data[outcome].to_numpy(float)
    X = np.column_stack([np.ones(len(data)), data[AXIS_NAMES]])
    inverse = np.linalg.inv(X.T @ X)
    coefficients = inverse @ X.T @ y
    residuals = y - X @ coefficients

    # Sum the scores within each code for the clustered covariance.
    scores = pd.DataFrame(X * residuals[:, None]).groupby(data[code].to_numpy()).sum()
    n, k, clusters = len(data), X.shape[1], len(scores)
    correction = clusters / (clusters - 1) * (n - 1) / (n - k)
    covariance = correction * inverse @ (scores.T.to_numpy() @ scores.to_numpy()) @ inverse
    errors = np.sqrt(np.diag(covariance))

    t = coefficients / errors
    margin = stats.t.ppf(0.975, clusters - 1) * errors
    table = pd.DataFrame({
        "axis": ["intercept"] + AXIS_NAMES, "coefficient": coefficients,
        "standardised": coefficients / y.std(ddof=1), "standard error": errors,
        "ci low": coefficients - margin, "ci high": coefficients + margin,
        "t": t, "p": 2 * stats.t.sf(np.abs(t), clusters - 1)})
    r2 = 1 - (residuals ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return table[table["axis"] != "intercept"], r2


def measure_regressions(occupations):
    master = pd.read_csv(MASTER, index_col="onet_soc")
    features = [c for c in master.columns if c.startswith(FEATURE_PREFIXES)]
    data = occupations.join(master[features])

    coefficients, fit = [], []
    for column, name in MEASURES.items():
        rated = data.dropna(subset=[column])
        table, r2 = regress(rated, column, "bls_code")
        table.insert(0, "measure", name)
        coefficients.append(table)

        codes = rated["bls_code"].to_numpy()
        fit.append({
            "measure": name, "occupations": len(rated), "BLS codes": len(np.unique(codes)),
            "R2, six axes": r2,
            "cross-validated R2, all features": cv_r2(
                rated[features].to_numpy(float), rated[column].to_numpy(float), codes)})
        print(f"[ok] {name}")

    correlations = occupations[list(MEASURES)].rename(columns=MEASURES).corr()
    correlations = correlations.rename_axis("measure").reset_index()

    domains = []
    for column, name in OECD_DOMAINS.items():
        rated = occupations.dropna(subset=[column])
        rated = rated.assign(score=-rated[column])
        table, _ = regress(rated, "score", "bls_code")
        table.insert(0, "domain", name)
        domains.append(table)
    print("[ok] OECD domains")
    return {"coefficients": pd.concat(coefficients), "fit": pd.DataFrame(fit),
            "correlations": correlations, "oecd_domains": pd.concat(domains)}


def young_regressions(occupations):
    codes = pd.read_csv(LABOUR, index_col="onet_soc", dtype={"census_code": str})["census_code"]
    shares = pd.read_csv(YOUNG_SHARE, index_col="census_code", dtype={"census_code": str})
    data = occupations.join(codes).join(shares, on="census_code")

    coefficients, fit, correlations, groups = [], [], [], []
    for (survey, period), (first, last) in PERIODS.items():
        data["change"] = 100 * (data[f"{survey}_{last}"] - data[f"{survey}_{first}"])
        known = data.dropna(subset=["change"])
        table, r2 = regress(known, "change", "census_code")
        labels = {"survey": survey, "period": period, "first year": first, "last year": last}
        coefficients.append(pd.DataFrame(labels, index=table.index).join(table))
        fit.append({
            **labels, "occupations": len(known), "Census codes": known["census_code"].nunique(),
            "mean change": known["change"].mean(), "sd of change": known["change"].std(),
            "R2, six axes": r2})
        correlations.append({**labels, **{
            MEASURES.get(column, column): known["change"].corr(known[column])
            for column in AXIS_NAMES + YOUNG_COMPARED}})
        for column in YOUNG_COMPARED:
            cut = data[column].quantile(0.6)
            high = data.loc[data[column] > cut, "change"].mean()
            low = data.loc[data[column] <= cut, "change"].mean()
            groups.append({**labels, "measure": MEASURES[column], "more exposed": high,
                           "less exposed": low, "difference": high - low})
        print(f"[ok] young workers, {survey}, {first} to {last}")
    return {"young_coefficients": pd.concat(coefficients), "young_fit": pd.DataFrame(fit),
            "young_correlations": pd.DataFrame(correlations),
            "young_groups": pd.DataFrame(groups)}


def main():
    axes = pd.read_csv(AXES, index_col="onet_soc")
    exposure = pd.read_csv(EXPOSURE, index_col="onet_soc").drop(columns="title")
    occupations = axes.join(exposure)
    occupations["microsoft"] = occupations[MICROSOFT].mean(axis=1)
    tables = {**measure_regressions(occupations), **young_regressions(occupations)}

    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    print(f"[ok] wrote the tables to {OUT}")


if __name__ == "__main__":
    main()