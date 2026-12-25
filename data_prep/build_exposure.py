#!/usr/bin/env python3
"""
build_exposure.py -- assemble the published measures of AI exposure and AI use,
one row per O*NET-SOC code, and count the gaps.

Inputs: the O*NET text file Occupation Data, the two code lists read by
load_codes() of build_lmv.py, data/prepared/master_clean.csv (for the
occupations whose gaps are counted), and in data/raw/exposure/
  occ_level.csv                                      Eloundou et al., occupation scores
  AIOE_DataAppendix.xlsx                             Felten et al., Appendix A
  estz_occscores.csv                                 Eisfeldt et al., occupation scores
  OECD_AI_Capability_Gap_Index_public_data.xlsx      OECD, sheet Data
  microsoft_soc_metrics.csv                          Tomlinson et al., occupation scores
  job_exposure.csv                                   Anthropic, observed exposure
                                                     (vintage 2026_12)
  claude_1p_api.csv, claude_ai.csv                   Anthropic Economic Index v1.0
  Sector.xlsx, Subsector.xlsx                        Census BTOS, response estimates
  oews_industry_2024.xlsx                            OEWS, 3-digit industries, May 2024
in data/raw/crosswalk/
  soc_2010_to_2018_crosswalk.xlsx                    BLS, 2010 and 2018 SOC codes
and in data/raw/labour market/
  bls_projections_2024.xlsx                          BLS, table 1.2, employment in 2024,
                                                     self-employed included
Outputs:
  data/prepared/exposure.csv                         the table
  output/build_exposure/coverage.csv                 one row per variable: occupations
                                                     with a value, missing, and zero
  output/build_exposure/missing.csv                  one row per occupation with a gap:
                                                     1 where the variable is missing

occupation_codes() gives each O*NET-SOC code its six-digit code (soc6) and its
BLS matrix code (bls_code). Each source then gives its variables (prefix exp_),
indexed by O*NET-SOC code:

  load_eloundou()   by O*NET-SOC code. Share of tasks exposed, rated by GPT-4
                    (dv_) and by people (human_), for alpha, beta and gamma.
  load_oecd()       by O*NET-SOC code. The reversed index (higher = more
                    exposed) and the gap in each domain (higher = less exposed).
  load_felten()     by 2010 SOC code. The AIOE score.
  load_eisfeldt()   by 2010 SOC code. Total, core and supplemental exposure.
  load_microsoft()  by soc6, else by bls_code. The applicability score of what
                    users do with AI and of what the AI does itself.
  load_observed()   by soc6, else by bls_code. The observed exposure score.
  load_claude()     by O*NET-SOC code, for each file and area in CLAUDE_FILES.
                    Share of all use, share of that use that is automation, and
                    share that is work, in percent. Each is the mean over the
                    months of CLAUDE_MONTHS in which it is published; the column
                    months_ counts those months. Shares of use are published to
                    0.01, so 0 means less than 0.005 percent.
                    use_intensity() adds the intensity of use, by bls_code: the
                    share of all use divided by the share of all employment
                    (1 = as much use as employment). An unpublished month counts
                    as no use; a code with no published month has no value. The
                    column ending in _high is the highest value the rounding
                    allows, with unpublished shares taken as ROUNDING.
  load_btos()       by bls_code. Percent of businesses that use AI (business)
                    and whose employees use generative AI (employees), averaged
                    over the industries that employ the occupation, weighted by
                    its employment in each. industry_rates() gives the rate of a
                    3-digit industry: the mean of its published values from
                    BTOS_START on, else that of its sector. The column
                    cover_btos_ is the share of the occupation's employment in
                    industries with a rate.

from_soc2010() turns values by 2010 SOC code into values by O*NET-SOC code: the
mean over the 2010 codes that the crosswalk links to the occupation's soc6.

A source whose file is absent is skipped with a warning. No gap is filled.
"""

import sys
from pathlib import Path

import pandas as pd

from build_lmv import BLS_FILE, CROSSWALKS, load_codes, soc6
from build_master import occupations

RAW = Path("data/raw/exposure")
ROWS = Path("data/prepared/master_clean.csv")
OUT = Path("data/prepared/exposure.csv")
CHECKS = Path("output/build_exposure")

SOC_CROSSWALK = CROSSWALKS / "soc_2010_to_2018_crosswalk.xlsx"
ELOUNDOU_FILE = RAW / "occ_level.csv"
FELTEN_FILE = RAW / "AIOE_DataAppendix.xlsx"
EISFELDT_FILE = RAW / "estz_occscores.csv"
OECD_FILE = RAW / "OECD_AI_Capability_Gap_Index_public_data.xlsx"
MICROSOFT_FILE = RAW / "microsoft_soc_metrics.csv"
OBSERVED_FILE = RAW / "anthropic_job_exposure.csv"
BTOS_SECTORS = RAW / "Sector.xlsx"
BTOS_SUBSECTORS = RAW / "Subsector.xlsx"
INDUSTRY_FILE = RAW / "oews_industry_2024.xlsx"

ELOUNDOU_COLUMNS = {
    "dv_rating_alpha": "exp_eloundou_gpt_alpha", "dv_rating_beta": "exp_eloundou_gpt_beta",
    "dv_rating_gamma": "exp_eloundou_gpt_gamma", "human_rating_alpha": "exp_eloundou_human_alpha",
    "human_rating_beta": "exp_eloundou_human_beta", "human_rating_gamma": "exp_eloundou_human_gamma",
}
EISFELDT_COLUMNS = {
    "genaiexp_estz_total": "exp_eisfeldt_total", "genaiexp_estz_core": "exp_eisfeldt_core",
    "genaiexp_estz_supplemental": "exp_eisfeldt_supplemental",
}
OECD_COLUMNS = {
    "AI Capability Gap Index_Rev. norm.": "exp_oecd_index_reversed",
    "Lang_Gap": "exp_oecd_gap_language", "Soc_Gap": "exp_oecd_gap_social",
    "ProbSolv_Gap": "exp_oecd_gap_problem_solving", "Creativity_Gap": "exp_oecd_gap_creativity",
    "Metacognition_Gap": "exp_oecd_gap_metacognition", "KLM_Gap": "exp_oecd_gap_knowledge",
    "Vision_Gap": "exp_oecd_gap_vision", "Manip_Gap": "exp_oecd_gap_manipulation",
    "Robot_Gap": "exp_oecd_gap_robotics",
}
MICROSOFT_COLUMNS = {
    "ai_applicability_score_user": "exp_microsoft_user",
    "ai_applicability_score_ai_nonphysical": "exp_microsoft_ai",
}

# file, area -> name of the variables
CLAUDE_FILES = {
    (RAW / "claude_1p_api.csv", "GLOBAL"): "api",
    (RAW / "claude_ai.csv", "USA"): "chat_usa",
    (RAW / "claude_ai.csv", "GLOBAL"): "chat_global",
}
CLAUDE_METRICS = {
    "pct": "usage_pct", "collaboration_bucket_automation_pct": "automation_pct",
    "use_case_work_pct": "work_pct",
}
CLAUDE_MONTHS = [f"2026-{month:02d}-01" for month in range(4, 11)]
ROUNDING = 0.005              # half of the last digit published, in percent
CHUNK = 1_000_000

BTOS_START = "202524"         # first survey period of the current question on AI use
BTOS_QUESTIONS = {"7": "business", "8": "employees"}
# A sector that covers several two-digit codes is listed under the first one.
SECTOR_CODES = {"32": "31", "33": "31", "45": "44", "49": "48"}


# ---------------------------------------------------------------- occupation codes
def occupation_codes():
    """soc6 and bls_code of every O*NET-SOC code, indexed by O*NET-SOC code."""
    occ = occupations()
    occ["soc6"] = [soc6(code) for code in occ.index]
    codes = load_codes(set(occ["soc6"])).set_index("soc6")
    occ["bls_code"] = occ["soc6"].map(codes["bls_code"])
    return occ


def from_soc2010(values, occ):
    links = pd.read_excel(SOC_CROSSWALK, dtype=str, skiprows=8)
    links = pd.DataFrame({"soc2010": links["2010 SOC Code"].map(soc6),
                          "soc6": links["2018 SOC Code"].map(soc6)}).dropna()
    joined = links.merge(values, left_on="soc2010", right_index=True)
    by_soc = joined.groupby("soc6")[list(values.columns)].mean()
    return by_soc.reindex(occ["soc6"]).set_axis(occ.index)


# ---------------------------------------------------------------- exposure scores
def load_eloundou(occ):
    d = pd.read_csv(ELOUNDOU_FILE).set_index("O*NET-SOC Code")
    return d[list(ELOUNDOU_COLUMNS)].rename(columns=ELOUNDOU_COLUMNS)


def load_oecd(occ):
    # Row 3 holds the short column names, row 4 the units.
    d = pd.read_excel(OECD_FILE, sheet_name="Data", header=2).iloc[1:].set_index("OCC_Code")
    d = d[list(OECD_COLUMNS)].rename(columns=OECD_COLUMNS)
    return d.apply(pd.to_numeric, errors="coerce")


def load_felten(occ):
    d = pd.read_excel(FELTEN_FILE, sheet_name="Appendix A").set_index("SOC Code")
    return from_soc2010(d[["AIOE"]].rename(columns={"AIOE": "exp_felten_aioe"}), occ)


def load_eisfeldt(occ):
    d = pd.read_csv(EISFELDT_FILE).set_index("soc2010")
    return from_soc2010(d[list(EISFELDT_COLUMNS)].rename(columns=EISFELDT_COLUMNS), occ)


def by_soc6_or_bls(d, occ):
    """The row of each occupation's soc6, or of its bls_code if soc6 has none."""
    own = d.reindex(occ["soc6"]).set_axis(occ.index)
    merged = d.reindex(occ["bls_code"]).set_axis(occ.index)
    return own.fillna(merged)


def load_microsoft(occ):
    d = pd.read_csv(MICROSOFT_FILE).set_index("SOC Code")
    return by_soc6_or_bls(d[list(MICROSOFT_COLUMNS)].rename(columns=MICROSOFT_COLUMNS), occ)


def load_observed(occ):
    d = pd.read_csv(OBSERVED_FILE).set_index("occ_code")
    d = d[["observed_exposure"]].rename(columns={"observed_exposure": "exp_claude_observed"})
    return by_soc6_or_bls(d, occ)


# ---------------------------------------------------------------- Claude use
def read_claude(path, area):
    """The rows of one area with the metrics of CLAUDE_METRICS by occupation."""
    columns = ["date_start", "geo_id", "category_name", "hierarchy_level",
               "metric_id", "value", "node_external_id"]
    parts = []
    for d in pd.read_csv(path, usecols=columns, dtype={"node_external_id": str}, chunksize=CHUNK):
        keep = ((d["geo_id"] == area)
                & (d["category_name"] == "soc_occupation")
                & (d["hierarchy_level"] == 0)
                & d["metric_id"].isin(list(CLAUDE_METRICS))
                & d["date_start"].isin(CLAUDE_MONTHS))
        parts.append(d[keep])
    d = pd.concat(parts)
    absent = sorted(set(CLAUDE_MONTHS) - set(d["date_start"]))
    if absent:
        sys.exit(f"[fail] claude: {path} has no {area} rows for {absent}")
    return d


def employment_shares():
    """The share of all employment in each BLS occupation."""
    d = pd.read_excel(BLS_FILE, sheet_name="Table 1.2", skiprows=1)
    d.columns = [" ".join(str(c).split()) for c in d.columns]
    d = d[d["Occupation type"].astype(str).str.strip() == "Line item"]
    code = next(c for c in d.columns if c.lower().endswith("code"))
    jobs = pd.Series(pd.to_numeric(d["Employment, 2024"], errors="coerce").to_numpy(),
                     index=d[code].map(soc6)).dropna()
    return jobs / jobs.sum()


def use_intensity(use, occ):
    """Share of use over share of employment, and its highest possible value."""
    bls_code = occ["bls_code"]
    total = use.groupby(use["node_external_id"].map(bls_code))["value"].sum()
    share_of_use = total / len(CLAUDE_MONTHS)
    codes = bls_code.value_counts()
    highest = share_of_use.reindex(codes.index).fillna(0) + ROUNDING * codes
    jobs = employment_shares() * 100
    table = pd.DataFrame({"intensity": share_of_use / jobs, "intensity_high": highest / jobs})
    return table.reindex(bls_code).set_axis(occ.index)


def load_claude(path, area, occ):
    name = CLAUDE_FILES[(path, area)]
    rows = read_claude(path, area)
    by_metric = rows.groupby(["node_external_id", "metric_id"])["value"]
    means = by_metric.mean().unstack()
    months = by_metric.count().unstack()["pct"]
    table = pd.DataFrame({f"exp_claude_{name}_{label}": means[metric]
                          for metric, label in CLAUDE_METRICS.items()})
    table[f"months_claude_{name}"] = months
    intensity = use_intensity(rows[rows["metric_id"] == "pct"], occ)
    return table.join(intensity.add_prefix(f"exp_claude_{name}_"), how="outer")


# ---------------------------------------------------------------- business surveys
def btos_yes(path, question):
    """Mean percentage of "Yes" from BTOS_START on, by industry code."""
    d = pd.read_excel(path, sheet_name="Response Estimates", dtype=str)
    d = d[(d["Question ID"] == question) & (d["Answer"] == "Yes")].set_index(d.columns[0])
    periods = [c for c in d.columns if c.isdigit() and c >= BTOS_START]
    values = d[periods].apply(lambda s: pd.to_numeric(s.str.rstrip("%"), errors="coerce"))
    return values.mean(axis=1)


def industry_rates(industries, question):
    """The rate of each 3-digit industry, or of its sector if it has none."""
    industries = pd.Series(industries, index=industries)
    sectors = industries.str[:2].replace(SECTOR_CODES)
    own = industries.map(btos_yes(BTOS_SUBSECTORS, question))
    return own.fillna(sectors.map(btos_yes(BTOS_SECTORS, question)))


def load_btos(occ):
    jobs = pd.read_excel(INDUSTRY_FILE, dtype=str)
    jobs = jobs[(jobs["O_GROUP"].str.lower() == "detailed") & (jobs["I_GROUP"] == "3-digit")]
    jobs = pd.DataFrame({
        "bls_code": jobs["OCC_CODE"].map(soc6),
        "industry": jobs["NAICS"].str[:3],
        "employment": pd.to_numeric(jobs["TOT_EMP"].str.replace(",", ""), errors="coerce"),
    }).dropna()
    total = jobs.groupby("bls_code")["employment"].sum()

    table = {}
    for question, label in BTOS_QUESTIONS.items():
        rate = jobs["industry"].map(industry_rates(jobs["industry"].unique(), question))
        rated = jobs[rate.notna()]
        covered = rated.groupby("bls_code")["employment"].sum()
        weighted = (rated["employment"] * rate[rate.notna()]).groupby(rated["bls_code"]).sum()
        table[f"exp_btos_{label}_pct"] = weighted / covered
        table[f"cover_btos_{label}"] = covered / total
    return pd.DataFrame(table).reindex(occ["bls_code"]).set_axis(occ.index)


# ---------------------------------------------------------------- the table
def join_sources(occ):
    """Left-join every source whose files are present onto the occupations."""
    steps = [("Eloundou", lambda: load_eloundou(occ)), ("OECD", lambda: load_oecd(occ)),
             ("Felten", lambda: load_felten(occ)), ("Eisfeldt", lambda: load_eisfeldt(occ)),
             ("Microsoft", lambda: load_microsoft(occ)),
             ("observed exposure", lambda: load_observed(occ))]
    for (path, area), name in CLAUDE_FILES.items():
        steps.append((f"Claude {name}", lambda path=path, area=area: load_claude(path, area, occ)))
    steps.append(("BTOS", lambda: load_btos(occ)))

    table = occ
    for label, load in steps:
        try:
            source = load()
        except FileNotFoundError as err:
            print(f"[warn] {label}: skipped, no file {err.filename}")
            continue
        if source.index.duplicated().any():
            sys.exit(f"[fail] {label}: an occupation code appears more than once")
        table = table.join(source, how="left")
        print(f"[ok] {label}: {source.index.isin(occ.index).sum()} occupations, "
              f"{source.shape[1]} columns")
    return table.rename_axis("onet_soc")


def write_checks(table):
    """Count the gaps of the occupations of master_clean.csv."""
    rows = pd.read_csv(ROWS, usecols=["onet_soc"])["onet_soc"]
    kept = table.loc[rows]
    values = kept[[c for c in kept.columns if c.startswith("exp_")]]
    gaps = values.isna()

    coverage = pd.DataFrame({
        "occupations": len(values), "with a value": values.notna().sum(), "missing": gaps.sum(),
        "share missing": gaps.mean(), "zero": (values == 0).sum(), "min": values.min(),
        "median": values.median(), "max": values.max()})
    coverage.rename_axis("variable").to_csv(CHECKS / "coverage.csv")

    missing = gaps.astype(int)
    missing.insert(0, "title", kept["title"])
    missing["n missing"] = gaps.sum(axis=1)
    missing = missing[missing["n missing"] > 0].sort_values("n missing", ascending=False)
    missing.to_csv(CHECKS / "missing.csv")
    print(f"[ok] gaps: {int(gaps.sum().sum())} missing cells, {len(missing)} of "
          f"{len(values)} occupations with at least one")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    CHECKS.mkdir(parents=True, exist_ok=True)
    try:
        table = join_sources(occupation_codes())
        table.to_csv(OUT, encoding="utf-8")
        write_checks(table)
    except (OSError, ValueError, KeyError) as err:
        sys.exit(f"[fail] {type(err).__name__}: {err}")
    print(f"[ok] wrote {OUT}: {table.shape[0]} rows x {table.shape[1]} columns")


if __name__ == "__main__":
    main()