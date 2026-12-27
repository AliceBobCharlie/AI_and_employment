#!/usr/bin/env python3
"""
btos.py -- average the share of businesses that use AI, from the Census
BTOS, over the industries that employ each occupation, in two versions.

Inputs: data/raw/labour market/Sector.xlsx, Subsector.xlsx
                                    Census BTOS, response estimates
        data/raw/crosswalk/oews_industry_2024.xlsx
                                    OEWS, employment by occupation and
                                    3-digit industry, May 2024
        data/prepared/labour_clean.csv
                                    the occupations and their BLS codes
Output: data/prepared/btos_ai_use.csv
        one row per occupation, with ai_use_pct and missing_pct of each
        version (prefixes published_ and backfilled_)

read_answers() reads the percentages of "Yes", "No" and "Do not know" to
QUESTION, by industry and survey period, from START on. "S" (suppressed) and
"." (industry not in the classification of that period) are read as missing.

Each version gives an industry one percentage, the mean over its periods:

  published    published_rates(): published "Yes" figures only. An industry with a
               suppressed "Yes" in any period is left out.
  backfilled   backfilled_rates(): a suppressed "Yes" is replaced by
               100 - No - Do not know. If "Do not know" is suppressed too, that
               of the sector in the same period is used (sector_unknown()), and
               a result below 0 is set to 0. Periods with "No" suppressed are
               skipped. An industry without any figure is left out.

occupation_rates() averages the industry percentages by BLS code, weighted by
the employment of the occupation in each industry (ai_use_pct). Industries
without a percentage are not in the average. missing_pct is their share of the
occupation's employment. An occupation employed only in such industries has a
blank ai_use_pct.
"""

import sys
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/labour market")
SECTORS = RAW / "Sector.xlsx"
SUBSECTORS = RAW / "Subsector.xlsx"
EMPLOYMENT = Path("data/raw/crosswalk/oews_industry_2024.xlsx")
OCCUPATIONS = Path("data/prepared/labour_clean.csv")
OUT = Path("data/prepared/btos_ai_use.csv")

QUESTION = "7"                # whether the business uses AI
START = "202524"              # first survey period of the current question
ANSWERS = {"Yes": "yes", "No": "no", "Do not know": "unknown"}
SUPPRESSED = "S"
# A sector that covers several two-digit codes is listed under the first one.
SECTOR_CODES = {"32": "31", "33": "31", "45": "44", "49": "48"}
MULTI_SECTOR = "XX"           # companies in several sectors


def read_answers(path):
    """One row per industry and period: the percentage of each answer, and
    whether "Yes" is suppressed."""
    d = pd.read_excel(path, sheet_name="Response Estimates", dtype=str)
    d = d.rename(columns={d.columns[0]: "industry"})
    d = d[(d["Question ID"] == QUESTION) & d["Answer"].isin(ANSWERS)]
    periods = [c for c in d.columns if c.isdigit() and c >= START]
    cells = d.melt(id_vars=["industry", "Answer"], value_vars=periods, var_name="period")
    table = cells.pivot(index=["industry", "period"], columns="Answer", values="value")
    table = table.rename(columns=ANSWERS)
    suppressed = table["yes"] == SUPPRESSED
    numbers = table.apply(lambda s: pd.to_numeric(s.str.rstrip("%"), errors="coerce"))
    return numbers.assign(suppressed=suppressed).reset_index()


def published_rates(industries):
    has_suppressed = industries.groupby("industry")["suppressed"].transform("any")
    return industries[~has_suppressed].groupby("industry")["yes"].mean()


def sector_unknown(sectors):
    """"Do not know" by sector and period. Where it is suppressed, the mean of
    the sectors that publish it in that period."""
    sectors = sectors[sectors["industry"] != MULTI_SECTOR]
    mean = sectors.groupby("period")["unknown"].transform("mean")
    filled = sectors["unknown"].fillna(mean)
    return filled.set_axis(pd.MultiIndex.from_frame(sectors[["industry", "period"]]))


def backfilled_rates(industries, sectors):
    sector = industries["industry"].str[:2].replace(SECTOR_CODES)
    keys = pd.MultiIndex.from_arrays([sector, industries["period"]])
    borrowed = pd.Series(sector_unknown(sectors).reindex(keys).to_numpy(), index=industries.index)
    unknown = industries["unknown"].fillna(borrowed)
    worked_out = (100 - industries["no"] - unknown).clip(lower=0)
    return industries["yes"].fillna(worked_out).groupby(industries["industry"]).mean()


def read_employment():
    """Employment by BLS occupation code and 3-digit industry."""
    d = pd.read_excel(EMPLOYMENT, dtype=str)
    d = d[(d["O_GROUP"].str.lower() == "detailed") & (d["I_GROUP"] == "3-digit")]
    return pd.DataFrame({
        "bls_code": d["OCC_CODE"].str[:7],
        "industry": d["NAICS"].str[:3],
        "employment": pd.to_numeric(d["TOT_EMP"].str.replace(",", ""), errors="coerce"),
    }).dropna()


def occupation_rates(rates, jobs):
    jobs = jobs.assign(rate=jobs["industry"].map(rates))
    rated = jobs.dropna(subset=["rate"])
    total = jobs.groupby("bls_code")["employment"].sum()
    covered = rated.groupby("bls_code")["employment"].sum().reindex(total.index, fill_value=0)
    weighted = (rated["employment"] * rated["rate"]).groupby(rated["bls_code"]).sum()
    return pd.DataFrame({"ai_use_pct": weighted / covered,
                         "missing_pct": (1 - covered / total) * 100})


def main():
    try:
        industries, sectors = read_answers(SUBSECTORS), read_answers(SECTORS)
        jobs = read_employment()
        table = pd.read_csv(OCCUPATIONS, usecols=["onet_soc", "title", "bls_code"])
    except (OSError, KeyError, ValueError) as err:
        sys.exit(f"[fail] {type(err).__name__}: {err}")

    versions = {"published": published_rates(industries),
                "backfilled": backfilled_rates(industries, sectors)}
    for name, rates in versions.items():
        by_code = occupation_rates(rates, jobs).add_prefix(f"{name}_")
        table = table.merge(by_code, left_on="bls_code", right_index=True, how="left")
        print(f"[ok] {name}: {table[f'{name}_ai_use_pct'].isna().sum()} occupations blank")
    table.to_csv(OUT, index=False)
    print(f"[ok] wrote {OUT}: {len(table)} rows")


if __name__ == "__main__":
    main()