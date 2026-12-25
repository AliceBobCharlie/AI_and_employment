#!/usr/bin/env python3
"""
labour_market_regression.py -- measure how much of each labour-market variable
the 220 feature columns predict, and how each variable correlates with the
axes R1-R6.

Inputs: data/prepared/master_clean.csv, data/prepared/labour_clean.csv,
        data/prepared/master.csv and data/prepared/labour.csv (to tell
        published values from filled ones),
        output/pca_rotated/occupation_coordinates.csv
Output: one CSV per table in output/labour_market_regression/

published() sets the filled values of a variable to missing (observed()), so
every R2 and correlation is computed on published values. cv_r2() gives the
five-fold cross-validated R2 of a ridge regression, with the scaler and the
penalty fitted inside each training fold. Occupations that share a value
because they share a BLS code or a Census code stay in the same fold
(shared_data_groups()).

main() writes these tables:

  r2                 cv_r2() of each variable in TARGETS from all feature
                     columns, and the variance-weighted R2 of the ETE columns.
  ete_by_column      the R2 of each education, training and experience (ETE)
                     column (ete_by_column()).
  ete_summary        their median, the counts below 0.3 and above 0.6, and the
                     variance-weighted R2.
  descriptives       figures on employment, self-employment and union coverage
                     (descriptives()).
  axes_correlations  the correlation of each axis with the variables in
                     TARGETS and the mean required education category
                     (education_level(), axes_correlations()).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW = Path("data/prepared/master.csv")
RAW_LABOUR = Path("data/prepared/labour.csv")
MASTER = Path("data/prepared/master_clean.csv")
LABOUR_CLEAN = Path("data/prepared/labour_clean.csv")
OUT = Path("output/labour_market_regression")
AXES = Path("output/pca_rotated/occupation_coordinates.csv")
ALPHAS = np.logspace(-2, 5, 30)

# The feature matrix: Importance for four blocks; for Work Context, the Context
# scale and the category percentages of the two working-time items.
FEATURE_PREFIXES = ("skills_im__", "abilities_im__", "knowledge_im__",
                    "workact_im__", "workctx_cx__", "workctx_ctp__")

# Labour-market variables with the raw columns each is computed from (used to
# tell published values from filled ones).
WAGES = ["ext_wage_p10", "ext_wage_median", "ext_wage_p90"]
LABOUR = {
    "ext_wage_level_log": WAGES,
    "ext_wage_disp_p90p10": WAGES,
    "ext_prestige": ["ext_prestige"],
    "ext_sep_exit_rate": ["ext_sep_exit_rate"],
    "ext_sep_transfer_rate": ["ext_sep_transfer_rate"],
    "ext_union_cov_pct": ["ext_union_cov_pct"],
    "ext_self_employed_pct": ["ext_self_employed_pct"],
    "ext_employment_log": ["ext_employment"],
}

TARGETS = {
    "ext_prestige": "occupational prestige",
    "ext_wage_level_log": "log median wage",
    "ext_sep_exit_rate": "labour-force exit rate",
    "ext_sep_transfer_rate": "occupational transfer rate",
    "ext_union_cov_pct": "union coverage",
    "ext_self_employed_pct": "self-employment share",
    "ext_employment_log": "log employment",
    "ext_wage_disp_p90p10": "wage dispersion, p90/p10",
    "ext_age_19_21_share": "share aged 19-21",
    "ext_age_22_25_share": "share aged 22-25",
    "ext_age_26_34_share": "share aged 26-34",
    "ext_age_35_44_share": "share aged 35-44",
    "ext_age_45_54_share": "share aged 45-54",
    "ext_age_55_64_share": "share aged 55-64",
    "ext_age_65_up_share": "share aged 65 and over",
    "ext_female_share": "share of women",
    "ext_race_hispanic_share": "share Hispanic",
    "ext_race_black_share": "share Black",
    "ext_race_asian_pacific_share": "share Asian or Pacific Islander",
    "ext_race_other_share": "share of other races",
    "ext_credential_share": "share with a licence or certification",
    "ext_credential_government_share": "share with a government-issued credential",
    "ext_credential_required_share": "share with a credential required for the job",
    "ext_firm_under_10_share": "share in firms under 10 employees",
    "ext_firm_10_24_share": "share in firms of 10-24",
    "ext_firm_25_99_share": "share in firms of 25-99",
    "ext_firm_100_499_share": "share in firms of 100-499",
    "ext_firm_1000_up_share": "share in firms of 1,000 and over",
    "ext_btos_business_pct": "AI use by businesses in the occupation's industries",
}


def shared_data_groups(clean):
    """A group label per occupation: the lowest Census code under its BLS code.
    Occupations with the same BLS code or the same Census code get one label."""
    return clean.groupby("bls_code")["census_code"].transform("min").to_numpy()


def cv_r2(X, y, groups):
    """Out-of-fold R2 of a ridge regression, scaler and penalty fitted in-fold.
    Each group is in one fold. Rows where y is NaN are left out."""
    ok = ~np.isnan(y)
    X, y, groups = X[ok], y[ok], groups[ok]
    pred = np.empty_like(y)
    for train, test in GroupKFold(5).split(X, y, groups):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def observed(clean, raw, col):
    """True for occupations whose value of `col` in the clean table rests on a
    published value, False where clean_master.py or clean_lmv.py filled it in.

    A wage summary counts as published if any of its percentiles is (a wage at
    the OEWS cap is read from the source). Required education counts as
    published on either the RL or the RQ scale.
    """
    raw = raw.reindex(clean.index)
    if col in LABOUR:
        sources = LABOUR[col]
    elif col.startswith("ete_rl__"):
        sources = [c for c in raw.columns if c.startswith(("ete_rl__", "ete_rq__"))]
    elif col.startswith("ete_"):
        prefix = col.split("__", 1)[0] + "__"
        sources = [c for c in raw.columns if c.startswith(prefix)]
    else:
        sources = [col]
    return raw[sources].notna().any(axis=1).to_numpy()


def published(clean, raw, col):
    """The clean column with filled-in values set to NaN."""
    return np.where(observed(clean, raw, col), clean[col].to_numpy(float), np.nan)


def ete_by_column(clean, raw, X, groups):
    rows = []
    for col in [c for c in clean.columns if c.startswith("ete_")]:
        y = published(clean, raw, col)
        rows.append({"column": col, "occupations": int((~np.isnan(y)).sum()),
                     "variance": np.nanvar(y), "R2": cv_r2(X, y, groups)})
    return pd.DataFrame(rows)


def descriptives(clean, raw):
    raw = raw.reindex(clean.index)
    title = clean["title"]
    out = []

    emp = raw["ext_employment"].dropna()
    out += [("employment: occupations with a figure", len(emp)),
            ("employment: median", emp.median()),
            ("employment: minimum", emp.min()),
            ("employment: occupation with the minimum", title[emp.idxmin()]),
            ("employment: occupations above one million", int((emp > 1e6).sum())),
            ("employment: those occupations", "; ".join(title[emp[emp > 1e6].index]))]

    se = raw["ext_self_employed_pct"].dropna()
    top = se.sort_values(ascending=False).head(8)
    out += [("self-employment: occupations with a figure", len(se)),
            ("self-employment: median %", se.median()),
            ("self-employment: mean %", se.mean()),
            ("self-employment: maximum %", se.max()),
            ("self-employment: highest eight",
             "; ".join(f"{title[i]} {v:.1f}" for i, v in top.items())),
            ("self-employment: corr with log employment",
             clean["ext_self_employed_pct"].corr(clean["ext_employment_log"])),
            ("self-employment: corr with log median wage",
             clean["ext_self_employed_pct"].corr(clean["ext_wage_level_log"]))]

    un = raw["ext_union_cov_pct"].dropna() * 100     # stored as a share
    out += [("union: occupations with a figure", len(un)),
            ("union: median %", un.median()),
            ("union: lower quartile %", un.quantile(.25)),
            ("union: upper quartile %", un.quantile(.75)),
            ("union: share below 20%", (un < 20).mean()),
            ("union: occupations above 50%", int((un > 50).sum())),
            ("union: those occupations", "; ".join(title[un[un > 50].index])),
            ("union: distinct values (CPS classes behind them)", un.nunique())]
    return pd.DataFrame(out, columns=["quantity", "value"])


def education_level(clean, raw):
    """Mean required-education category, 1-11, from the ETE shares; NaN where
    the education block was filled in."""
    cols = {int(c.rsplit("__c", 1)[1]): c for c in clean.columns if c.startswith("ete_rl__")}
    w = clean[[cols[k] for k in sorted(cols)]].to_numpy(float)
    level = (w * np.array(sorted(cols))).sum(axis=1) / w.sum(axis=1)
    return np.where(observed(clean, raw, cols[min(cols)]), level, np.nan)


def axes_correlations(clean, raw):
    """The correlation of each axis with every variable, on published values."""
    axes = pd.read_csv(AXES, index_col=0).reindex(clean.index)
    names = [c for c in axes.columns if c.startswith("R")]
    variables = {label: published(clean, raw, col) for col, label in TARGETS.items()}
    variables["mean required education (ETE categories 1-11)"] = education_level(clean, raw)
    rows = []
    for label, v in variables.items():
        ok = ~np.isnan(v)
        rows.append({"variable": label, "occupations": int(ok.sum()),
                     **{a: np.corrcoef(axes.loc[ok, a], v[ok])[0, 1] for a in names}})
    return pd.DataFrame(rows)


def main():
    # features and labour market side by side, on the rows of the feature matrix
    clean = pd.read_csv(MASTER, index_col="onet_soc").join(
        pd.read_csv(LABOUR_CLEAN, index_col="onet_soc", dtype={"census_code": str}).drop(columns="title"))
    raw = pd.read_csv(RAW, index_col="onet_soc", low_memory=False).join(
        pd.read_csv(RAW_LABOUR, index_col="onet_soc", low_memory=False).drop(columns="title"))
    feats = [c for c in clean.columns if c.startswith(FEATURE_PREFIXES)]
    X = clean[feats].to_numpy(float)
    groups = shared_data_groups(clean)
    print(f"[ok] read {len(clean)} occupations, {len(feats)} feature columns, "
          f"{len(np.unique(groups))} groups with shared data")

    ete = ete_by_column(clean, raw, X, groups)
    weighted = (ete["R2"] * ete["variance"]).sum() / ete["variance"].sum()
    ete_summary = pd.DataFrame([
        ("columns", len(ete)),
        ("median R2", ete["R2"].median()),
        ("columns with R2 < 0.3", int((ete["R2"] < 0.3).sum())),
        ("columns with R2 > 0.6", int((ete["R2"] > 0.6).sum())),
        ("variance-weighted R2 of the block", weighted),
    ], columns=["quantity", "value"])

    rows = []
    for col, label in TARGETS.items():
        y = published(clean, raw, col)
        rows.append({"variable": label, "occupations": int((~np.isnan(y)).sum()),
                     "R2": cv_r2(X, y, groups)})
        print(f"[ok] {label}")
    rows.append({"variable": "education, training and experience (variance-weighted)",
                 "occupations": int(ete["occupations"].min()), "R2": weighted})
    table = pd.DataFrame(rows).sort_values("R2", ascending=False)

    tables = {"r2": table, "ete_summary": ete_summary,
              "ete_by_column": ete.sort_values("R2"),
              "descriptives": descriptives(clean, raw),
              "axes_correlations": axes_correlations(clean, raw)}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    print(f"[ok] wrote {', '.join(f'{name}.csv' for name in tables)} to {OUT}")


if __name__ == "__main__":
    main()