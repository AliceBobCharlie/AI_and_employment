#!/usr/bin/env python3
"""
check_lmv.py -- check the quality of the labour-market variables: missing
values, distributions, occupation codes, survey sample sizes and sampling
error, correlations, and the reduction of the wage distribution to a few
variables.

Inputs: data/prepared/labour.csv, data/prepared/labour_clean.csv,
        data/prepared/master_clean.csv (for the rows)
Output: one CSV per table in output/check_lmv/

main() reads RAW, on the rows of ROWS, and CLEAN. The steps run in this order.

1. external(): on RAW, which occupations miss which external variable
   (external_missing), and the count, missing cells, cells at the OEWS cap
   (WAGE_CAP), mean, sd, quantiles and skew of each variable
   (external_describe).
2. occupation_codes(): the codes of every occupation, whether it falls under
   a merged BLS code, and the number of occupations that share its Census code
   (occupation_codes); and the counts of each (occupation_codes_summary).
3. samples(): for each survey in SURVEY_SHARES, the smallest and median number
   of records of a Census code, and the codes and occupations with at least
   each number in SAMPLE_SIZES (samples).
4. sampling_error(): for each survey share p, over the Census codes: its
   variance, the mean sampling variance p(1 - p) / neff, and the reliability,
   1 - the second / the first (sampling_error).
5. share_sums(): the smallest and largest sum of each set of shares in
   SHARE_SETS over the occupations (share_sums).
6. correlations(): on CLEAN, the correlation of every pair of external
   variables (external_correlations).
7. wage_structure(): how far the five wage quantiles of CLEAN
   (WAGE_QUANTILES, logged) reduce to a few variables, on all occupations and
   without those with a quantile at WAGE_CAP:
   a. The share of the variance of the log quantiles in each principal
      component, and the loadings of the first three (wage_pca).
   b. The R2 of the five log quantiles together from the log median; the log
      median and the spread, log p90 - log p10; those and the skew,
      (log p90 - log p50) - (log p50 - log p10); and the mean of the five
      logs and the spread (wage_models).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/prepared/labour.csv")
CLEAN = Path("data/prepared/labour_clean.csv")
ROWS = Path("data/prepared/master_clean.csv")
OUT = Path("output/check_lmv")

# survey -> prefixes of the shares computed from it
SURVEY_SHARES = {"acs": ("ext_age_", "ext_female_", "ext_race_"),
                 "cps": ("ext_credential_",),
                 "asec": ("ext_firm_",),
                 "asec_class": ("ext_self_employed_",)}
SAMPLE_SIZES = [1, 30, 50, 100, 200]
SHARE_SETS = ["ext_age_", "ext_race_", "ext_firm_"]
WAGE_QUANTILES = ["ext_wage_p10", "ext_wage_p25", "ext_wage_median", "ext_wage_p75", "ext_wage_p90"]
WAGE_CAP = 239200       # OEWS top code


def share_r2(P, D):
    """R2 of the columns of P together from [1, D] by least squares."""
    D = np.column_stack([np.ones(len(P)), D])
    e = P - D @ np.linalg.lstsq(D, P, rcond=None)[0]
    return 1 - (e ** 2).sum() / ((P - P.mean(axis=0)) ** 2).sum()


# --------------------------------------------------------------------------- #
def external(raw):
    ext = [c for c in raw.columns if c.startswith("ext_")]
    X = raw[ext].apply(pd.to_numeric, errors="coerce")
    na = X.isna()
    missing = na[na.any(axis=1)].astype(int)
    missing.insert(0, "title", raw.loc[missing.index, "title"])
    missing["n missing"] = na.sum(axis=1)
    wages = [c for c in ext if c.startswith("ext_wage_")]
    describe = pd.DataFrame({"n": X.count(), "missing": na.sum(),
                             "at OEWS cap": (X[wages] == WAGE_CAP).sum().reindex(ext),
                             "mean": X.mean(), "sd": X.std(), "min": X.min(),
                             "q25": X.quantile(.25), "median": X.median(),
                             "q75": X.quantile(.75), "max": X.max(), "skew": X.skew()})
    return {"external_missing": missing.sort_values("n missing", ascending=False).reset_index(),
            "external_describe": describe.reset_index(names="variable")}


def occupation_codes(raw):
    table = raw[["title", "soc6", "bls_code", "census_code"]].copy()
    table["under merged BLS code"] = (table["bls_code"].notna()
                                      & (table["bls_code"] != table["soc6"])).astype(int)
    sharing = table["census_code"].map(table["census_code"].value_counts())
    table["occupations sharing Census code"] = sharing
    summary = pd.DataFrame([
        {"measure": "occupations", "value": len(table)},
        {"measure": "occupations without a Census code", "value": int(table["census_code"].isna().sum())},
        {"measure": "occupations under a merged BLS code", "value": int(table["under merged BLS code"].sum())},
        {"measure": "six-digit SOC codes", "value": table["soc6"].nunique()},
        {"measure": "Census codes", "value": table["census_code"].nunique()},
        {"measure": "occupations alone in their Census code", "value": int((sharing == 1).sum())},
        {"measure": "occupations sharing their Census code", "value": int((sharing > 1).sum())},
        {"measure": "most occupations in one Census code", "value": int(sharing.max())}])
    table = table.sort_values(["occupations sharing Census code", "census_code"], ascending=[False, True])
    return {"occupation_codes": table.reset_index(), "occupation_codes_summary": summary}


def samples(raw):
    rows = []
    for survey in SURVEY_SHARES:
        n = raw[f"n_{survey}"].fillna(0)
        by_code = n.groupby(raw["census_code"]).first()
        rows.append({"survey": survey, "smallest": by_code.min(), "median": by_code.median(),
                     **{f"codes >= {k}": int((by_code >= k).sum()) for k in SAMPLE_SIZES},
                     **{f"occupations >= {k}": int((n >= k).sum()) for k in SAMPLE_SIZES}})
    return {"samples": pd.DataFrame(rows)}


def sampling_error(raw):
    by_code = raw.dropna(subset=["census_code"]).drop_duplicates("census_code")
    rows = []
    for survey, prefixes in SURVEY_SHARES.items():
        for col in [c for c in raw.columns if c.startswith(prefixes)]:
            d = by_code[[col, f"neff_{survey}"]].dropna()
            p, neff = d[col], d[f"neff_{survey}"]
            variance, error = p.var(), (p * (1 - p) / neff).mean()
            rows.append({"variable": col, "survey": survey, "Census codes": len(d), "mean": p.mean(),
                         "variance": variance, "sampling variance": error,
                         "reliability": 1 - error / variance})
    return {"sampling_error": pd.DataFrame(rows)}


def share_sums(raw):
    rows = []
    for prefix in SHARE_SETS:
        cols = [c for c in raw.columns if c.startswith(prefix)]
        total = raw[cols].sum(axis=1, min_count=len(cols))
        rows.append({"shares": prefix, "columns": len(cols), "smallest sum": total.min(),
                     "largest sum": total.max()})
    return {"share_sums": pd.DataFrame(rows)}


def correlations(clean):
    R = clean[[c for c in clean.columns if c.startswith("ext_")]].corr()
    return {"external_correlations": R.reset_index(names="variable")}


# --------------------------------------------------------------------------- #
def wage_structure(clean):
    capped = (clean[WAGE_QUANTILES] >= WAGE_CAP).any(axis=1).to_numpy()
    subsets = {"all occupations": np.ones(len(clean), bool), "no quantile at the cap": ~capped}
    pca, models = [], []
    for label, keep in subsets.items():
        W = np.log(clean.loc[keep, WAGE_QUANTILES].to_numpy(float))
        _, sv, vt = np.linalg.svd(W - W.mean(axis=0), full_matrices=False)
        share = sv ** 2 / (sv ** 2).sum()
        for j in range(len(share)):
            loadings = {f"loading, {q.replace('ext_wage_', '')}": vt[j, i]
                        for i, q in enumerate(WAGE_QUANTILES)} if j < 3 else {}
            pca.append({"sample": label, "component": j + 1, "share": share[j],
                        "cumulative share": share[: j + 1].sum(), **loadings})
        med, spread = W[:, 2], W[:, 4] - W[:, 0]
        skew = (W[:, 4] - W[:, 2]) - (W[:, 2] - W[:, 0])
        models.append({"sample": label, "occupations": int(keep.sum()),
                       "R2, log median": share_r2(W, med),
                       "R2, log median and spread": share_r2(W, np.column_stack([med, spread])),
                       "R2, log median, spread and skew": share_r2(W, np.column_stack([med, spread, skew])),
                       "R2, mean of the logs and spread": share_r2(W, np.column_stack([W.mean(axis=1), spread]))})
    return {"wage_pca": pd.DataFrame(pca), "wage_models": pd.DataFrame(models)}


# --------------------------------------------------------------------------- #
def main():
    try:
        kept = pd.read_csv(ROWS, usecols=["onet_soc"])["onet_soc"]
        raw = pd.read_csv(RAW, index_col="onet_soc", low_memory=False, dtype={"census_code": str}).loc[kept]
        clean = pd.read_csv(CLEAN, index_col="onet_soc", dtype={"census_code": str})
    except (OSError, KeyError) as err:
        sys.exit(f"[fail] {type(err).__name__}: {err}")
    print(f"[ok] read {RAW} and {CLEAN}: {len(clean)} occupations")

    OUT.mkdir(parents=True, exist_ok=True)
    steps = (("external variables", lambda: external(raw)),
             ("occupation codes", lambda: occupation_codes(raw)),
             ("sample sizes", lambda: samples(raw)),
             ("sampling error", lambda: sampling_error(raw)),
             ("share sums", lambda: share_sums(raw)),
             ("correlations", lambda: correlations(clean)),
             ("wages", lambda: wage_structure(clean)))
    for label, step in steps:
        tables = step()
        for name, df in tables.items():
            df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"[ok] {label}: " + ", ".join(f"{name}.csv" for name in tables))


if __name__ == "__main__":
    main()