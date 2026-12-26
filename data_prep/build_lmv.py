#!/usr/bin/env python3
"""
build_lmv.py -- assemble the raw table of labour-market variables, one row per
O*NET-SOC code.

Inputs: the O*NET text files Education and Training and Experience, in
data/raw/crosswalk/
  bls_crosswalk_cps_soc.xlsx                      BLS matrix codes and their CPS codes
  2018-occupation-code-list-and-crosswalk.xlsx    Census occupation codes and their SOC codes
  oews_industry_2024.xlsx                         OEWS, employment by occupation and
                                                  3-digit industry, May 2024
and in data/raw/labour market/
  oews_2024.xlsx                                  OEWS national estimates, May 2024
  bls_projections_2024.xlsx                       BLS Employment Projections, tables 1.2 and 1.10
  union_coverage_2024.xlsx                        union coverage by CPS occupation, 2024
  prestige_2012.csv                               Occupational Prestige Ratings
  Sector.xlsx, Subsector.xlsx                     Census BTOS, response estimates
  ipums_acs.csv                                   IPUMS USA, ACS one-year samples
  ipums_cps_monthly.csv                           IPUMS CPS, basic monthly samples
  ipums_cps_asec.csv                              IPUMS CPS, ASEC samples
Output: data/prepared/labour.csv

occupations() and join_blocks() give the rows and every category of the
education, training and experience scales (prefix ete_). The external variables
have the prefix ext_.

load_codes() gives each six-digit SOC code (soc6) two more codes:
  bls_code     the code itself if the BLS crosswalk lists it. Otherwise the
               merged BLS code of the same broad group (same first five
               digits). A merged BLS code is one that O*NET does not list.
  census_code  the CPS code that the BLS crosswalk gives for bls_code. For a
               SOC code under a merged BLS code, the code in the Census list if
               the list has that SOC code.

Joined on bls_code:
  load_oews()      the mean, median and 10th, 25th, 75th and 90th percentiles
                   of annual pay. "#" is read as OEWS_CAP, and
                   the marks in OEWS_NOT_AVAILABLE as missing. Where annual
                   pay is missing, it is hourly pay times FULL_YEAR_HOURS,
                   rounded to 10 dollars ("#" is read as OEWS_HOURLY_CAP).
  load_bls()       labour-force exit and occupational transfer rates (table
                   1.10); employment in 2024, self-employed included (table
                   1.2), turned from thousands into persons.
  load_btos()      percent of businesses that use AI, averaged over the
                   industries that employ the occupation, weighted by its
                   employment in each. btos_rates() gives the mean of the
                   published "Yes" percentages from BTOS_START on.
                   industry_rates() gives a 3-digit industry its own rate,
                   else that of its sector. cover_btos is the share of the
                   occupation's employment in industries with a rate.
Joined on onet_soc:
  load_prestige()  the rating of the occupation's own title (own_rating()).
                   Without one, the average rating of the titles of its SOC
                   code. Codes that the file holds as dates are found again from
                   the SOC title (restore_codes()). The titles in RATED_IN_PARTS
                   have no code in the file and get the one given there.
Joined on census_code:
  load_union()     union coverage.
  survey_shares()  weighted shares of the workers of each occupation, from
                   individual records read in chunks of CHUNK rows. The file
                   may be gzip-compressed (compression()):
    acs    age bands (AGE_BANDS), women, and race and Hispanic origin
           (acs_flags()); employed people aged 16 or over, ACS_YEARS
    cps    workers with a certification or licence, with one issued by
           government, and with one that their job requires (credential_flags());
           employed people aged 16 or over in interviews 1 and 5, CPS_YEARS
    asec   employer size in the categories of FIRM_SIZES (firm_flags()); wage
           and salary workers in last year's longest job, ASEC_YEARS
    asec_class
           the self-employed, incorporated or not (class_flags()); wage and
           salary workers and the self-employed in last year's longest job,
           ASEC_YEARS
  For each survey, n_<survey> is the number of records behind the shares and
  neff_<survey> the effective number, (sum of weights)^2 / sum of squared
  weights.

No occupation is dropped, no gap is filled and no variable is derived.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from build_master import join_blocks, occupations

RAW = Path("data/raw/labour market")
CROSSWALKS = Path("data/raw/crosswalk")
OUT = Path("data/prepared/labour.csv")

BLS_CROSSWALK = CROSSWALKS / "bls_crosswalk_cps_soc.xlsx"
CENSUS_CODES = CROSSWALKS / "2018-occupation-code-list-and-crosswalk.xlsx"
CENSUS_SHEET = 1              # position of the 2018 code list in the workbook
INDUSTRY_FILE = CROSSWALKS / "oews_industry_2024.xlsx"
OEWS_FILE = RAW / "oews_2024.xlsx"
UNION_FILE = RAW / "union_coverage_2024.xlsx"
PRESTIGE_FILE = RAW / "prestige_2012.csv"
BLS_FILE = RAW / "bls_projections_2024.xlsx"
BTOS_SECTORS = RAW / "Sector.xlsx"
BTOS_SUBSECTORS = RAW / "Subsector.xlsx"
ACS_FILE = RAW / "ipums_acs.csv"
CPS_FILE = RAW / "ipums_cps_monthly.csv"
ASEC_FILE = RAW / "ipums_cps_asec.csv"

ETE_BLOCK = {"ete": ["Education", "Training and Experience"]}

# OEWS columns kept, and their names in the table.
OEWS_COLUMNS = {
    "A_MEAN": "ext_wage_mean", "A_MEDIAN": "ext_wage_median",
    "A_PCT10": "ext_wage_p10", "A_PCT25": "ext_wage_p25",
    "A_PCT75": "ext_wage_p75", "A_PCT90": "ext_wage_p90",
}
OEWS_TOP_CODE = "#"           # wage at or above the cap
OEWS_CAP = 239200
OEWS_HOURLY_CAP = 115         # the same cap per hour
FULL_YEAR_HOURS = 2080
OEWS_NOT_AVAILABLE = {"*", "**", "~"}

PRESTIGE_COLUMNS = {"OPR Job Title": "job", "OPR Job Rating": "ext_prestige",
                    "ONET SOC 2018 Code": "code", "ONET SOC 2018 Title": "soc_title",
                    "ONET SOC 2010 Code": "onet_code", "ONET SOC 2010 Title": "onet_title"}
TITLE_START = 50
# SOC codes whose rated parts have no code in the ratings file.
RATED_IN_PARTS = {
    "Painter": "27-1013", "Sculptor": "27-1013", "Illustrator": "27-1013",
    "Door-to-Door Sales Worker": "41-9091", "Street Vendor": "41-9091",
    "Convenience and/or Newsstand Vender": "41-9091",
}

BTOS_QUESTION = "7"           # whether the business uses AI
BTOS_START = "202524"         # first survey period of the current question
# A sector that covers several two-digit codes is listed under the first one.
SECTOR_CODES = {"32": "31", "33": "31", "45": "44", "49": "48"}

ACS_YEARS = [2022, 2023]
CPS_YEARS = [2023, 2024, 2025]
ASEC_YEARS = [2022, 2023, 2024, 2025, 2026]     # jobs held in 2021 to 2025
CHUNK = 500_000

WORKING_AGES = range(16, 121)
AGE_BANDS = {"16_18": (16, 18), "19_21": (19, 21), "22_25": (22, 25), "26_34": (26, 34),
             "35_44": (35, 44), "45_54": (45, 54), "55_64": (55, 64), "65_up": (65, 120)}
# FIRMSIZE codes, with the size classes of the ASEC questionnaire.
FIRM_SIZES = {"under_10": 1, "10_49": 2, "50_99": 5, "100_499": 7, "500_999": 8, "1000_up": 9}
# CLASSWLY codes.
SELF_EMPLOYED = [13, 14]                        # not incorporated, incorporated
WAGE_AND_SALARY = [22, 25, 27, 28]              # private, federal, state, local


# ---------------------------------------------------------------- occupation codes
def soc6(code):
    m = re.match(r"\d{2}-\d{4}", str(code).strip())
    return m.group(0) if m else None


def census4(code):
    """A Census occupation code as four digits; None for any other cell."""
    m = re.fullmatch(r"(\d{1,4})(\.0)?", str(code).strip())
    return m.group(1).zfill(4) if m else None


def load_codes(soc_codes):
    """soc6, bls_code and census_code for the SOC codes the BLS crosswalk covers."""
    bls = pd.read_excel(BLS_CROSSWALK, dtype=str, skiprows=4)
    bls = pd.DataFrame({"bls_code": bls["National Employment Matrix code"].map(soc6),
                        "census_code": bls["CPS code"].map(census4)}).dropna()
    cps_codes = bls.groupby("bls_code")["census_code"].unique()
    merged = [code for code in cps_codes.index if code not in soc_codes]

    listed = pd.read_excel(CENSUS_CODES, sheet_name=CENSUS_SHEET, header=None, dtype=str)
    census = {soc6(soc): census4(code) for code, soc in zip(listed[2], listed[3])
              if soc6(soc) and census4(code)}

    rows = []
    for soc in sorted(soc_codes):
        if soc in cps_codes.index:
            bls_code, matches = soc, list(cps_codes[soc])
        else:
            parents = [code for code in merged if code[:6] == soc[:6]]
            if not parents:
                continue
            if len(parents) > 1:
                sys.exit(f"[fail] codes: {soc} falls under several BLS codes: {parents}")
            bls_code = parents[0]
            matches = [census[soc]] if soc in census else list(cps_codes[bls_code])
        if len(matches) != 1:
            sys.exit(f"[fail] codes: {soc} matches several Census codes: {matches}")
        rows.append((soc, bls_code, matches[0]))
    codes = pd.DataFrame(rows, columns=["soc6", "bls_code", "census_code"])
    under_merged = int((codes["soc6"] != codes["bls_code"]).sum())
    print(f"[ok] codes: {len(codes)} SOC codes matched, {under_merged} of them under a merged BLS code")
    return codes


# ---------------------------------------------------------------- published tables
def read_oews_value(series, cap=OEWS_CAP):
    """OEWS cell -> number: '#' -> the cap, the not-available marks -> missing."""
    s = series.astype(str).str.strip()
    s = s.where(s != OEWS_TOP_CODE, str(cap))
    s = s.where(~s.isin(OEWS_NOT_AVAILABLE))
    return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")


def load_oews():
    df = pd.read_excel(OEWS_FILE, dtype=str)
    df = df[df["O_GROUP"].str.lower() == "detailed"].copy()
    df["bls_code"] = df["OCC_CODE"].map(soc6)
    for col, name in OEWS_COLUMNS.items():
        annual = read_oews_value(df[col])
        hourly = read_oews_value(df[col.replace("A_", "H_", 1)], OEWS_HOURLY_CAP)
        df[name] = annual.fillna((hourly * FULL_YEAR_HOURS).round(-1))
    return df[["bls_code"] + list(OEWS_COLUMNS.values())].drop_duplicates("bls_code")


def load_union():
    raw = pd.read_excel(UNION_FILE, dtype=str, skiprows=2)
    raw.columns = [str(c).strip() for c in raw.columns]
    code = next(c for c in raw.columns if c.lower().startswith("coc") or c.lower() == "code")
    rate = next(c for c in raw.columns
                if ("cov" in c.lower() and "%" in c) or "density" in c.lower() or "percent" in c.lower())
    u = pd.DataFrame({"census_code": raw[code].map(census4),
                      "ext_union_cov_pct": pd.to_numeric(raw[rate], errors="coerce")})
    return u.dropna(subset=["census_code"]).drop_duplicates("census_code")


def restore_codes(ratings, titles):
    """The soc6 of each rating whose code a spreadsheet has turned into a date,
    found by its SOC title in the O*NET list. Titles are compared on their first
    TITLE_START characters, because the file cuts long ones."""
    detailed = titles[titles.index.str.endswith(".00")]
    codes = pd.Series([soc6(code) for code in detailed.index], index=detailed.str[:TITLE_START])
    restored = ratings["soc_title"].str[:TITLE_START].map(codes[~codes.index.duplicated(keep=False)])
    if restored.isna().any():
        sys.exit("[fail] prestige: no code found for "
                 + "; ".join(ratings.loc[restored.isna(), "soc_title"].astype(str).unique()))
    return restored


def own_rating(ratings, titles):
    """The rating of each occupation's own title: the rated job with the same
    title, else the rating listed under the same O*NET title, else the rating
    listed under the same O*NET code and SOC code. Missing if there is none."""
    start = titles.str[:TITLE_START]
    start = start.where(~start.duplicated(keep=False))
    own = titles.map(ratings.groupby("job")["ext_prestige"].mean())
    by_title = ratings.groupby(ratings["onet_title"].str[:TITLE_START])["ext_prestige"].mean()
    own = own.fillna(start.map(by_title))
    same_code = ratings[ratings["onet_code"].map(soc6) == ratings["soc6"]]
    by_code = same_code.groupby("onet_code")["ext_prestige"].mean()
    return own.fillna(pd.Series(titles.index.map(by_code), index=titles.index))


def load_prestige():
    p = pd.read_csv(PRESTIGE_FILE, dtype=str)[list(PRESTIGE_COLUMNS)].rename(columns=PRESTIGE_COLUMNS)
    p["ext_prestige"] = pd.to_numeric(p["ext_prestige"], errors="coerce")
    p["soc6"] = p["code"].map(soc6)
    titles = occupations()["title"]

    damaged = p["code"].notna() & p["soc6"].isna()
    p.loc[damaged, "soc6"] = restore_codes(p[damaged], titles)
    p["soc6"] = p["soc6"].fillna(p["job"].map(RATED_IN_PARTS))

    own = own_rating(p, titles)
    soc_mean = pd.Series(titles.index.map(soc6), index=titles.index).map(
        p.groupby("soc6")["ext_prestige"].mean())
    print(f"[ok] prestige: {damaged.sum()} damaged codes restored, "
          f"{own.notna().sum()} occupations with a rating of their own")
    return own.fillna(soc_mean).rename("ext_prestige").rename_axis("onet_soc").reset_index()


def load_bls():
    def read_line_items(sheet):
        d = pd.read_excel(BLS_FILE, sheet_name=sheet, skiprows=1)
        d.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in d.columns]
        code = next(c for c in d.columns if "code" in c.lower())
        kind = next(c for c in d.columns if "occupation" in c.lower() and "type" in c.lower())
        d = d[d[kind].astype(str).str.strip() == "Line item"].copy()
        d["bls_code"] = d[code].map(soc6)
        return d

    def find(d, *words):
        return next(c for c in d.columns if all(w in c.lower() for w in words))

    t110 = read_line_items("Table 1.10")
    rates = pd.DataFrame({
        "bls_code": t110["bls_code"],
        "ext_sep_exit_rate": pd.to_numeric(t110[find(t110, "exit", "rate")], errors="coerce"),
        "ext_sep_transfer_rate": pd.to_numeric(t110[find(t110, "transfer", "rate")], errors="coerce"),
    }).drop_duplicates("bls_code")

    t12 = read_line_items("Table 1.2")
    jobs = pd.DataFrame({
        "bls_code": t12["bls_code"],
        "ext_employment": (pd.to_numeric(t12["Employment, 2024"], errors="coerce") * 1000).round(),
    }).drop_duplicates("bls_code")
    return rates.merge(jobs, on="bls_code", how="outer")


def btos_rates(path):
    """Mean percentage of "Yes" from BTOS_START on, by industry code."""
    d = pd.read_excel(path, sheet_name="Response Estimates", dtype=str)
    d = d[(d["Question ID"] == BTOS_QUESTION) & (d["Answer"] == "Yes")].set_index(d.columns[0])
    periods = [c for c in d.columns if c.isdigit() and c >= BTOS_START]
    values = d[periods].apply(lambda s: pd.to_numeric(s.str.rstrip("%"), errors="coerce"))
    return values.mean(axis=1)


def industry_rates(industries):
    """The rate of each 3-digit industry, or of its sector if it has none."""
    industries = pd.Series(industries, index=industries)
    sectors = industries.str[:2].replace(SECTOR_CODES)
    own = industries.map(btos_rates(BTOS_SUBSECTORS))
    return own.fillna(sectors.map(btos_rates(BTOS_SECTORS)))


def load_btos():
    d = pd.read_excel(INDUSTRY_FILE, dtype=str)
    d = d[(d["O_GROUP"].str.lower() == "detailed") & (d["I_GROUP"] == "3-digit")]
    jobs = pd.DataFrame({
        "bls_code": d["OCC_CODE"].map(soc6),
        "industry": d["NAICS"].str[:3],
        "employment": pd.to_numeric(d["TOT_EMP"].str.replace(",", ""), errors="coerce"),
    }).dropna()
    total = jobs.groupby("bls_code")["employment"].sum()

    jobs["rate"] = jobs["industry"].map(industry_rates(jobs["industry"].unique()))
    rated = jobs.dropna(subset=["rate"])
    covered = rated.groupby("bls_code")["employment"].sum()
    weighted = (rated["employment"] * rated["rate"]).groupby(rated["bls_code"]).sum()
    return pd.DataFrame({"ext_btos_business_pct": weighted / covered,
                         "cover_btos": covered / total}).rename_axis("bls_code").reset_index()


# ---------------------------------------------------------------- survey records
def acs_flags(d):
    """Age band, sex, and race and origin of each person, one column per group."""
    hispanic = d["HISPAN"].isin([1, 2, 3, 4])
    flags = {f"ext_age_{name}_share": d["AGE"].between(low, high)
             for name, (low, high) in AGE_BANDS.items()}
    flags["ext_female_share"] = d["SEX"] == 2
    flags["ext_race_hispanic_share"] = hispanic
    flags["ext_race_white_share"] = ~hispanic & (d["RACE"] == 1)
    flags["ext_race_black_share"] = ~hispanic & (d["RACE"] == 2)
    flags["ext_race_asian_pacific_share"] = ~hispanic & d["RACE"].isin([4, 5, 6])
    flags["ext_race_other_share"] = ~hispanic & d["RACE"].isin([3, 7, 8, 9])
    return flags


def credential_flags(d):
    return {"ext_credential_share": d["PROFCERT"] == 2,
            "ext_credential_government_share": d["STATECERT"] == 2,
            "ext_credential_required_share": d["JOBCERT"] == 2}


def firm_flags(d):
    return {f"ext_firm_{name}_share": d["FIRMSIZE"] == code for name, code in FIRM_SIZES.items()}


def class_flags(d):
    return {"ext_self_employed_share": d["CLASSWLY"].isin(SELF_EMPLOYED)}


# survey -> file, occupation column, weight, rows kept, columns behind the
# shares, and the function that turns them into groups
SURVEYS = {
    "acs": (ACS_FILE, "OCC", "PERWT",
            {"YEAR": ACS_YEARS, "EMPSTAT": [1], "AGE": WORKING_AGES},
            ["AGE", "SEX", "RACE", "HISPAN"], acs_flags),
    "cps": (CPS_FILE, "OCC", "WTFINL",
            {"YEAR": CPS_YEARS, "EMPSTAT": [10, 12], "MISH": [1, 5], "AGE": WORKING_AGES},
            ["PROFCERT", "STATECERT", "JOBCERT"], credential_flags),
    "asec": (ASEC_FILE, "OCCLY", "ASECWT",
             {"YEAR": ASEC_YEARS, "CLASSWLY": WAGE_AND_SALARY},
             ["FIRMSIZE"], firm_flags),
    "asec_class": (ASEC_FILE, "OCCLY", "ASECWT",
                   {"YEAR": ASEC_YEARS, "CLASSWLY": WAGE_AND_SALARY + SELF_EMPLOYED},
                   ["CLASSWLY"], class_flags),
}


def compression(path):
    """Return "gzip" if the file starts with the gzip signature, whatever its name; else None."""
    with open(path, "rb") as f:
        return "gzip" if f.read(2) == b"\x1f\x8b" else None


def survey_shares(survey):
    """One row per Census occupation code: the weighted share of its workers in
    each group, the number of records and the effective number of records."""
    path, occupation, weight, filters, sources, make_flags = SURVEYS[survey]
    coded = list(dict.fromkeys([occupation, *filters, *sources]))
    dtypes = {**{c: "Int64" for c in coded}, weight: "float64"}

    parts, years = [], set()
    for d in pd.read_csv(path, usecols=coded + [weight], dtype=dtypes, chunksize=CHUNK,
                         compression=compression(path)):
        keep = d[weight].notna()
        for column, values in filters.items():
            keep &= d[column].isin(values)
        d = d[keep]
        if d.empty:
            continue
        years |= set(d["YEAR"])
        flags = pd.DataFrame(make_flags(d)).fillna(False).astype("float64")
        groups = list(flags.columns)
        sums = flags.mul(d[weight], axis=0)
        sums["weight"] = d[weight]
        sums["weight_squared"] = d[weight] ** 2
        sums["records"] = 1
        parts.append(sums.groupby(d[occupation]).sum())
    absent = sorted(set(filters["YEAR"]) - years)
    if absent:
        sys.exit(f"[fail] {survey}: {path} has no usable records for {absent}")

    total = pd.concat(parts).groupby(level=0).sum()
    shares = total[groups].div(total["weight"], axis=0)
    shares[f"n_{survey}"] = total["records"]
    shares[f"neff_{survey}"] = total["weight"] ** 2 / total["weight_squared"]
    shares.insert(0, "census_code", [f"{code:04d}" for code in shares.index])
    print(f"[ok] {survey}: {int(total['records'].sum())} records, {len(shares)} occupation codes")
    return shares


# ---------------------------------------------------------------- the table
def join_external(table):
    """Left-join the codes and every external source onto the table."""
    rows = len(table)
    table = table.merge(load_codes(set(table["soc6"])), on="soc6", how="left")
    steps = (("OEWS", "bls_code", load_oews),
             ("union coverage", "census_code", load_union),
             ("prestige", "onet_soc", load_prestige),
             ("employment projections", "bls_code", load_bls),
             ("BTOS", "bls_code", load_btos))
    for label, key, load in steps:
        source = load()
        table = table.merge(source, on=key, how="left")
        print(f"[ok] {label}: {len(source)} codes read")
    for survey in SURVEYS:
        table = table.merge(survey_shares(survey), on="census_code", how="left")
    if len(table) != rows:
        sys.exit(f"[fail] join: row count changed from {rows} to {len(table)}")
    return table


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table = join_blocks(occupations(), ETE_BLOCK)
    table["soc6"] = table["onet_soc"].map(soc6)
    try:
        table = join_external(table)
    except (OSError, ValueError, KeyError, StopIteration) as err:
        sys.exit(f"[fail] external sources: {type(err).__name__}: {err}")
    table.to_csv(OUT, index=False, encoding="utf-8")
    print(f"[ok] wrote {OUT}: {table.shape[0]} rows x {table.shape[1]} columns")


if __name__ == "__main__":
    main()