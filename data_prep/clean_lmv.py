#!/usr/bin/env python3
"""
clean_lmv.py -- keep the occupations of the feature matrix, drop redundant
categories, derive summary variables and fill the gaps of the labour-market
table.

Inputs: data/prepared/labour.csv, data/prepared/master_clean.csv (for the rows)
Output: data/prepared/labour_clean.csv

keep_feature_rows() keeps the occupations of master_clean.csv, in its order.
merge_education() fills the RL columns with the RQ columns, category by
category; an occupation has values on one of the two scales. is_redundant()
marks the columns dropped from each set of shares that sums to the whole: the
highest category of each education, training and experience scale, and the age,
race and firm-size groups in SHARES_DROPPED. The columns of UNUSED_PREFIX, the
importance of a professional certification and of an apprenticeship, are
dropped too.

fill_gaps() gives every missing cell the mean of its column over the
occupations in the same SOC major group (major_group()). add_derived() then
adds the wage ratios p90/p10 (ext_wage_disp_p90p10), p90/p50 and p50/p10, the
log of employment (log1p) and the log of the median wage.

The codes (CODE_COLUMNS) and the numbers of survey records (prefixes n_ and
neff_) are carried over unchanged.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("data/prepared/labour.csv")
ROWS = Path("data/prepared/master_clean.csv")
OUT = Path("data/prepared/labour_clean.csv")

ID_COLUMNS = ["onet_soc", "title"]
CODE_COLUMNS = ["soc6", "bls_code", "census_code"]
ETE_PREFIXES = ["ete_rl", "ete_rw", "ete_pt", "ete_oj"]
UNUSED_PREFIX = "ete_im__"
SHARES_DROPPED = ["ext_age_16_18_share", "ext_race_white_share", "ext_firm_500_999_share"]


def columns_with(df, prefix):
    return [c for c in df.columns if c.startswith(prefix)]


def keep_feature_rows(df):
    """Keep the occupations of the feature matrix, in its order."""
    rows = pd.read_csv(ROWS, usecols=["onet_soc"])["onet_soc"]
    absent = rows[~rows.isin(df["onet_soc"])]
    if len(absent):
        sys.exit(f"[fail] rows: {len(absent)} occupations of {ROWS} are not in {SRC}")
    kept = df.set_index("onet_soc").loc[rows].reset_index()
    print(f"[ok] rows: kept {len(kept)}, dropped {len(df) - len(kept)}")
    return kept


def merge_education(df):
    """Fold RQ into RL, category by category; an occupation has one or the other."""
    rq_cols = columns_with(df, "ete_rq__")
    for rq in rq_cols:
        rl = rq.replace("ete_rq__", "ete_rl__", 1)
        if (df[rl].notna() & df[rq].notna()).any():
            sys.exit(f"[fail] education: some occupations have both {rl} and {rq}")
        df[rl] = df[rl].fillna(df[rq])
    return df.drop(columns=rq_cols)


def category(col):
    """The category number at the end of an ete_ column name."""
    return int(re.search(r"__c(\d+)$", col).group(1))


def is_redundant(df, col):
    """True for the highest category of an ete_ scale and for SHARES_DROPPED."""
    if col in SHARES_DROPPED:
        return True
    prefix = col.split("__")[0]
    if prefix not in ETE_PREFIXES:
        return False
    return category(col) == max(category(c) for c in columns_with(df, prefix + "__"))


def major_group(codes):
    """The SOC major group of each code: its first two digits."""
    return codes.str[:2]


def fill_gaps(df, variables):
    """Fill each missing cell with the mean of its SOC major group."""
    filled = int(df[variables].isna().sum().sum())
    means = df[variables].groupby(major_group(df["onet_soc"])).transform("mean")
    df[variables] = df[variables].fillna(means)
    remaining = int(df[variables].isna().sum().sum())
    if remaining:
        sys.exit(f"[fail] gaps: {remaining} cells still missing after the fill")
    print(f"[ok] gaps: filled {filled} cells with major-group means")
    return df


def add_derived(df):
    """Add the wage ratios and the log columns."""
    return df.assign(
        ext_wage_p90p50=df["ext_wage_p90"] / df["ext_wage_median"],
        ext_wage_p50p10=df["ext_wage_median"] / df["ext_wage_p10"],
        ext_employment_log=np.log1p(df["ext_employment"]),
        ext_wage_level_log=np.log(df["ext_wage_median"]),
        ext_wage_disp_p90p10=df["ext_wage_p90"] / df["ext_wage_p10"],
    )


def clean(df):
    df = merge_education(keep_feature_rows(df))
    redundant = [c for c in df.columns if is_redundant(df, c)]
    unused = columns_with(df, UNUSED_PREFIX)
    df = df.drop(columns=redundant + unused)
    variables = columns_with(df, "ete_") + columns_with(df, "ext_")
    counts = columns_with(df, "n_") + columns_with(df, "neff_")
    print(f"[ok] columns: kept {len(variables)} variables, "
          f"dropped {len(redundant)} redundant categories and {len(unused)} unused ratings")

    df = df[ID_COLUMNS + CODE_COLUMNS + variables + counts].copy()
    df[variables] = df[variables].apply(pd.to_numeric, errors="coerce")
    return add_derived(fill_gaps(df, variables))


def main():
    try:
        df = pd.read_csv(SRC, low_memory=False, dtype={"census_code": str})
        df = clean(df)
    except (OSError, KeyError) as err:
        sys.exit(f"[fail] {type(err).__name__}: {err}")
    df.to_csv(OUT, index=False)
    print(f"[ok] wrote {OUT}: {df.shape[0]} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main()