#!/usr/bin/env python3
"""
build_exposure.py -- assemble the published measures of AI exposure and AI use,
one row per O*NET-SOC code, and count the gaps.

Inputs: the O*NET 31.0 text file Occupation Data, the O*NET 30.2 text files Task
Statements and Task Ratings, the two code lists read by load_codes() of
build_lmv.py,
data/prepared/master_clean.csv (for the occupations whose gaps are counted), and
in data/raw/exposure/
  occ_level.csv                                      Eloundou et al., occupation scores
  AIOE_DataAppendix.xlsx                             Felten et al., Appendix A
  estz_occscores.csv                                 Eisfeldt et al., occupation scores
  OECD_AI_Capability_Gap_Index_public_data.xlsx      OECD, sheet Data
  microsoft_soc_metrics.csv                          Tomlinson et al., occupation scores
  anthropic_job_exposure.csv                         Anthropic, observed exposure
                                                     (vintage 2026_12)
  claude_1p_api.csv, claude_ai.csv, claude_code.csv  Anthropic Economic Index v1.0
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
  output/build_exposure/claude_tasks.csv             one row per file and published task:
                                                     its use, the times a year that all
                                                     workers do it, its two scores, and the
                                                     BLS codes that list it, empty if none
                                                     does
  output/build_exposure/claude_match.csv             one row per file: the share of use in
                                                     the tasks matched to O*NET, and what
                                                     the cap does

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
  load_claude()     by O*NET-SOC code. The coverage and the intensity of the
                    automated use of Claude, each from 0 to 1: one of each for
                    every file of CLAUDE_FILES, and their mean over the files
                    (exp_claude_automation_coverage and
                    exp_claude_automation_intensity).

load_claude() works in these steps:

  read_claude()     reads the tasks of one file of CLAUDE_FILES, for the whole world
                    and the months of CLAUDE_MONTHS.
  work_use()        gives each task of one file its share of all use in percent
                    (use), the share of its use that is work (work), the share
                    that is automation (automated), and the product of the three
                    (automation). use is the mean over CLAUDE_MONTHS, an
                    unpublished month counting as 0. work and automated are means
                    over the published months. A share that no month publishes is
                    0. work is 1 for every task of the files in ALL_WORK. Shares
                    of use are published to 0.01, so 0 means less than 0.005
                    percent.
  yearly_times()    gives each task of each occupation the times a worker does it
                    in a year: the TIMES_PER_YEAR of the seven frequency
                    categories, averaged with the share of workers in each, times
                    the share of workers for whom the task is relevant.
  listed_tasks()    lists the tasks of each occupation in O*NET 30.2, with their
                    yearly times. A task without yearly times gets the mean of
                    the occupation's other tasks, or the mean of all tasks if
                    none of them has any.
  worker_times()    adds the times a year that all workers of the occupation do
                    the task (all_times): yearly times multiplied by workers. The
                    workers of a bls_code are divided equally among its O*NET-SOC
                    codes that have tasks.
  add_scores()      gives each task of one file two scores from 0 to 1.
                    coverage_score is automated, and 0 without use at work. For
                    intensity_score, it adds up all_times over the occupations that
                    list the task, and divides automation by the sum. This is the
                    rate of the task. The cap is the CAP_QUANTILE quantile of the
                    rates above 0 in the file. The score is the rate divided by the
                    cap, and at most 1. A task without all_times has no
                    intensity_score.
  occupation_mean() gives each occupation the mean score of its tasks, weighted by
                    yearly times. Tasks are matched by their text. A task that the
                    file does not publish scores 0. A task without a score is left
                    out.
  match_summary()   makes the row of a file in claude_match.csv.

from_soc2010() turns values by 2010 SOC code into values by O*NET-SOC code: the
mean over the 2010 codes that the crosswalk links to the occupation's soc6.

A source whose file is absent is skipped with a warning. No other gap is filled.
"""

import sys
from pathlib import Path

import pandas as pd

from build_lmv import BLS_FILE, CROSSWALKS, load_codes, soc6
from build_master import occupations, read_text

RAW = Path("data/raw/exposure")
TASK_DIR = Path("data/raw/onet_30_2")     # the release whose tasks the Claude files use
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

CLAUDE_FILES = {
    "api": RAW / "claude_1p_api.csv",
    "code": RAW / "claude_code.csv",
    "chat": RAW / "claude_ai.csv",
}
ALL_WORK = ["api"]      # files whose use all counts as work
CLAUDE_METRICS = ["pct", "use_case_work_pct", "collaboration_bucket_automation_pct"]
CLAUDE_MONTHS = [f"2026-{month:02d}-01" for month in range(4, 11)]
# frequency category of O*NET -> times per year (260 workdays of 8 hours)
TIMES_PER_YEAR = {1: 1, 2: 4, 3: 24, 4: 104, 5: 260, 6: 780, 7: 2080}
CAP_QUANTILE = 0.95     # tasks with a higher rate of automated use score 1
CHUNK = 1_000_000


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
def read_claude(path):
    """The rows of the O*NET tasks with the metrics of CLAUDE_METRICS, for the whole world."""
    columns = ["date_start", "geo_id", "category_name", "hierarchy_level",
               "metric_id", "value", "node_name"]
    parts = []
    for d in pd.read_csv(path, usecols=columns, chunksize=CHUNK):
        keep = ((d["geo_id"] == "GLOBAL")
                & (d["category_name"] == "onet")
                & (d["hierarchy_level"] == 0)
                & d["metric_id"].isin(CLAUDE_METRICS)
                & d["date_start"].isin(CLAUDE_MONTHS))
        parts.append(d[keep])
    d = pd.concat(parts)
    absent = sorted(set(CLAUDE_MONTHS) - set(d["date_start"]))
    if absent:
        sys.exit(f"[fail] claude: {path} has no rows for {absent}")
    return d


def employment():
    """Workers in 2024 by BLS occupation."""
    d = pd.read_excel(BLS_FILE, sheet_name="Table 1.2", skiprows=1)
    d.columns = [" ".join(str(c).split()) for c in d.columns]
    d = d[d["Occupation type"].astype(str).str.strip() == "Line item"]
    code = next(c for c in d.columns if c.lower().endswith("code"))
    thousands = pd.to_numeric(d["Employment, 2024"], errors="coerce").to_numpy()
    return pd.Series(thousands * 1000, index=d[code].map(soc6)).dropna()


def work_use(tasks, all_work):
    """Each task's share of all use, its shares of work and automation, and their product."""
    by_task = tasks.groupby([tasks["node_name"].str.strip(), "metric_id"])["value"]
    use = by_task.sum().unstack()["pct"].fillna(0) / len(CLAUDE_MONTHS)
    shares = by_task.mean().unstack() / 100
    table = pd.DataFrame({"use": use, "work": shares["use_case_work_pct"],
                          "automated": shares["collaboration_bucket_automation_pct"]})
    table = table.fillna(0)
    if all_work:
        table["work"] = 1.0
    table["automation"] = table["use"] * table["work"] * table["automated"]
    return table


def yearly_times():
    """Times a year that a worker does each task, by O*NET-SOC code and task."""
    d = read_text(TASK_DIR / "Task Ratings.txt",
                  {"O*NET-SOC Code": "onet_soc", "Task ID": "task_id", "Scale ID": "scale",
                   "Category": "category", "Data Value": "value"})
    d["value"] = pd.to_numeric(d["value"], errors="coerce") / 100
    keys = ["onet_soc", "task_id"]
    frequency = d[d["scale"] == "FT"].copy()
    frequency["times"] = (pd.to_numeric(frequency["category"]).map(TIMES_PER_YEAR)
                          * frequency["value"])
    times = frequency.groupby(keys)["times"].sum(min_count=1)
    relevance = d[d["scale"] == "RT"].set_index(keys)["value"]
    return (times * relevance).rename("times")


def listed_tasks():
    """One row per occupation and task: onet_soc, task_id, task and times."""
    d = read_text(TASK_DIR / "Task Statements.txt",
                  {"O*NET-SOC Code": "onet_soc", "Task ID": "task_id", "Task": "task"})
    d["task"] = d["task"].str.strip()
    d = d.join(yearly_times(), on=["onet_soc", "task_id"])
    own_mean = d.groupby("onet_soc")["times"].transform("mean")
    d["times"] = d["times"].fillna(own_mean).fillna(d["times"].mean())
    return d


def worker_times(occ):
    """listed_tasks() with bls_code and all_times, the times a year for all workers."""
    d = listed_tasks()
    d["bls_code"] = d["onet_soc"].map(occ["bls_code"])
    codes = d.groupby("bls_code")["onet_soc"].nunique()
    d["all_times"] = d["bls_code"].map(employment() / codes) * d["times"]
    return d


def add_scores(use, listed):
    """use with all_times, the rate, the two scores and bls_codes of each task."""
    use = use.copy()
    use["all_times"] = listed.groupby("task")["all_times"].sum(min_count=1)
    use["coverage_score"] = use["automated"].where(use["use"] * use["work"] > 0, 0)

    use["rate"] = use["automation"] / use["all_times"].where(use["all_times"] > 0)
    use.loc[use["automation"] == 0, "rate"] = 0
    cap = use.loc[use["rate"] > 0, "rate"].quantile(CAP_QUANTILE)
    use["intensity_score"] = (use["rate"] / cap).clip(upper=1)

    codes = listed.dropna(subset=["bls_code"]).groupby("task")["bls_code"]
    use["bls_codes"] = codes.agg(lambda c: "; ".join(sorted(set(c))))
    return use.sort_values("use", ascending=False).rename_axis("task")


def occupation_mean(score, listed):
    """The mean score of each occupation's tasks, weighted by their yearly times."""
    d = listed[["onet_soc", "task", "times"]].copy()
    d["score"] = d["task"].map(score).where(d["task"].isin(score.index), 0)
    d = d.dropna(subset=["score"])
    d["weighted"] = d["score"] * d["times"]
    sums = d.groupby("onet_soc")[["weighted", "times"]].sum()
    return sums["weighted"] / sums["times"]


def match_summary(name, use, listed):
    """One row: the share of use matched to O*NET, and what the cap does."""
    matched = use.index.isin(listed["task"])
    cap = use.loc[use["rate"] > 0, "rate"].quantile(CAP_QUANTILE)
    capped = use[use["rate"] > cap]
    above = (capped["automation"] - cap * capped["all_times"]).sum()
    return pd.DataFrame({
        "source": [name],
        "share of use matched": [use.loc[matched, "use"].sum() / use["use"].sum()],
        "tasks with automated use": [(use["automation"] > 0).sum()],
        "tasks capped": [len(capped)],
        "share of automated use above the cap": [above / use["automation"].sum()]})


def load_claude(occ, checks):
    listed = worker_times(occ)
    coverage, intensity, tasks, summaries = {}, {}, [], []
    for name, path in CLAUDE_FILES.items():
        use = add_scores(work_use(read_claude(path), name in ALL_WORK), listed)
        coverage[name] = occupation_mean(use["coverage_score"], listed)
        intensity[name] = occupation_mean(use["intensity_score"], listed)
        by_task = use.reset_index()
        by_task.insert(0, "source", name)
        tasks.append(by_task)
        summaries.append(match_summary(name, use, listed))
    checks["claude_tasks"] = pd.concat(tasks)
    checks["claude_match"] = pd.concat(summaries)

    table = pd.DataFrame({f"exp_claude_{name}_automation_coverage": coverage[name]
                          for name in CLAUDE_FILES})
    for name in CLAUDE_FILES:
        table[f"exp_claude_{name}_automation_intensity"] = intensity[name]
    table["exp_claude_automation_coverage"] = pd.DataFrame(coverage).mean(axis=1)
    table["exp_claude_automation_intensity"] = pd.DataFrame(intensity).mean(axis=1)
    return table


# ---------------------------------------------------------------- the table
def join_sources(occ, checks):
    """Left-join every source whose files are present onto the occupations."""
    steps = [("Eloundou", lambda: load_eloundou(occ)), ("OECD", lambda: load_oecd(occ)),
             ("Felten", lambda: load_felten(occ)), ("Eisfeldt", lambda: load_eisfeldt(occ)),
             ("Microsoft", lambda: load_microsoft(occ)),
             ("observed exposure", lambda: load_observed(occ)),
             ("Claude use", lambda: load_claude(occ, checks))]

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
        print(f"[ok] {label}")
    return table.rename_axis("onet_soc")


def write_checks(table, checks):
    """Write the tables in checks, and count the gaps of the occupations of master_clean.csv."""
    for name, rows in checks.items():
        rows.to_csv(CHECKS / f"{name}.csv", index=False)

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
    print(f"[ok] wrote the checks to {CHECKS}")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    CHECKS.mkdir(parents=True, exist_ok=True)
    checks = {}
    try:
        table = join_sources(occupation_codes(), checks)
        table.to_csv(OUT, encoding="utf-8")
        write_checks(table, checks)
    except (OSError, ValueError, KeyError) as err:
        sys.exit(f"[fail] {type(err).__name__}: {err}")
    print(f"[ok] wrote {OUT}")


if __name__ == "__main__":
    main()