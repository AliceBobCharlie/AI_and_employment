#!/usr/bin/env python3
"""
build_young_worker_share.py -- compute the share of workers aged 22-25 in each
Census occupation code, by year, from the ACS and from the CPS.

Inputs, in data/raw/labour market/:
  ipums_acs.csv           IPUMS USA, ACS one-year samples
  ipums_cps_monthly.csv   IPUMS CPS, basic monthly samples, every interview
Output: data/prepared/young_worker_share.csv, one row per census_code and one
        column per survey and year, named acs_<year> and cps_<year>

read_records() reads a file in chunks, keeps the rows that a function selects and
marks the workers aged YOUNG in the column young:
  employed_acs()   employed people aged 16 or over in a civilian occupation, a
                   code below FIRST_MILITARY_CODE, in the years from
                   ACS_FIRST_YEAR on
  employed_cps()   employed people aged 16 or over with a person number
                   (CPSIDV), in the months of CPS_MONTHS, the months that every
                   year from 2020 to 2026 has
check_cps() stops the script if an interview from 1 to 8 is absent, or if a year
lacks one of the months.

merge_interviews() turns the CPS interviews of a person in a year into one row,
with the sum of their weights. A person who changes occupation in the year, or
enters or leaves the ages YOUNG, has one row for each.

young_share() divides the weights of the workers aged YOUNG by the weights of
all workers, by occupation and year. The share runs from 0 to 1. It is 0 if the
occupation has workers but none aged YOUNG, and empty if it has no workers.
"""

import sys
from pathlib import Path

import pandas as pd

from build_lmv import ACS_FILE, AGE_BANDS, CHUNK, CPS_FILE, WORKING_AGES, compression

OUT = Path("data/prepared/young_worker_share.csv")

YOUNG = AGE_BANDS["22_25"]

ACS_CODED = ["YEAR", "AGE", "EMPSTAT", "OCC"]
ACS_WEIGHT = "PERWT"
ACS_EMPLOYED = [1]
ACS_FIRST_YEAR = 2018           # the first year coded with the 2018 Census occupation codes
FIRST_MILITARY_CODE = 9800

CPS_CODED = ["YEAR", "MONTH", "MISH", "AGE", "EMPSTAT", "OCC", "CPSIDV"]
CPS_WEIGHT = "WTFINL"
CPS_EMPLOYED = [10, 12]
CPS_MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11]    # no October in 2025, no December in 2026


def employed_acs(d):
    return (d["EMPSTAT"].isin(ACS_EMPLOYED) & d["AGE"].isin(WORKING_AGES)
            & (d["YEAR"] >= ACS_FIRST_YEAR)
            & (d["OCC"] > 0) & (d["OCC"] < FIRST_MILITARY_CODE))


def employed_cps(d):
    return (d["EMPSTAT"].isin(CPS_EMPLOYED) & d["AGE"].isin(WORKING_AGES)
            & d["MONTH"].isin(CPS_MONTHS) & (d["CPSIDV"] > 0))


def read_records(path, coded, weight, select):
    dtypes = {**{column: "Int64" for column in coded}, weight: "float64"}
    parts = []
    for d in pd.read_csv(path, usecols=[*coded, weight], dtype=dtypes, chunksize=CHUNK,
                         compression=compression(path)):
        keep = select(d) & (d[weight] > 0)
        parts.append(d[keep.fillna(False)])
    records = pd.concat(parts, ignore_index=True).rename(columns={weight: "weight"})
    records["young"] = records["AGE"].between(*YOUNG)
    return records


def check_cps(records):
    absent = sorted(set(range(1, 9)) - set(records["MISH"]))
    if absent:
        sys.exit(f"[fail] CPS: {CPS_FILE} has no records of interviews {absent}")
    months = records.groupby("YEAR")["MONTH"].nunique()
    incomplete = [int(year) for year in months.index[months < len(CPS_MONTHS)]]
    if incomplete:
        sys.exit(f"[fail] CPS: {CPS_FILE} lacks some of the months {CPS_MONTHS} in {incomplete}")


def merge_interviews(records):
    person = ["CPSIDV", "YEAR", "OCC", "young"]
    merged = records.groupby(person)["weight"].sum().reset_index()
    print(f"[ok] CPS: {len(records)} interviews merged into {len(merged)} rows")
    return merged


def young_share(records, survey):
    keys = ["OCC", "YEAR"]
    young = records[records["young"]]
    all_weights = records.groupby(keys)["weight"].sum()
    young_weights = young.groupby(keys)["weight"].sum().reindex(all_weights.index, fill_value=0)
    table = (young_weights / all_weights).unstack("YEAR")
    table.columns = [f"{survey}_{year}" for year in table.columns]
    print(f"[ok] {survey}: {len(records)} rows, {len(table)} occupation codes, "
          f"{', '.join(table.columns)}")
    return table


def main():
    try:
        acs = read_records(ACS_FILE, ACS_CODED, ACS_WEIGHT, employed_acs)
        cps = read_records(CPS_FILE, CPS_CODED, CPS_WEIGHT, employed_cps)
    except (OSError, ValueError) as err:
        sys.exit(f"[fail] survey files: {type(err).__name__}: {err}")
    check_cps(cps)
    cps = merge_interviews(cps)

    table = pd.concat([young_share(acs, "acs"), young_share(cps, "cps")], axis=1).sort_index()
    table.index = pd.Index([f"{code:04d}" for code in table.index], name="census_code")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT)
    print(f"[ok] wrote {OUT}: {table.shape[0]} rows x {table.shape[1]} columns")


if __name__ == "__main__":
    main()