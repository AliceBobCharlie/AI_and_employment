# AI and employment

This repository holds the data preparation, the analyses and the publishing
set-up behind a working paper on the dimensions of occupational space, built
from O\*NET descriptors of US occupations and joined to labour-market data.

**[The paper, with interactive figures](https://alicebobcharlie.github.io/AI_and_employment/)** ·
**[PDF of the latest release](https://github.com/AliceBobCharlie/AI_and_employment/releases/latest/download/paper.pdf)**

## Layout

```
data/raw/          raw downloads (not committed; see "Data" below)
data/prepared/     the tables data_prep/ builds, which every analysis reads (not committed)
data_prep/         build, clean and check the prepared tables
analysis/          the analyses; analysis/supplementary/ holds side experiments
output/            results, one folder per script
paper_draft.qmd    the paper
figures.qmd        a web page with the paper's figures at full size
publish/           the web page and PDF build (Quarto); publish/assets/ holds hand-made images
.github/workflows/ automatic publishing of the web page and the release PDF
```

Each of `data_prep/`, `analysis/` and `publish/` has a README describing what
its files do and how they depend on each other. Each script's docstring
describes how it works.

## Data

Nothing in `data/` is committed. The raw data are all publicly available;
place the files at these paths:

| source | path in `data/raw/` | used by |
|---|---|---|
| [O\*NET 31.0 database](https://www.onetcenter.org/database.html), text format | `onet_31_0/` | data_prep, analysis |
| [OEWS](https://www.bls.gov/oes/), national estimates, May 2024 | `labour market/oews_2024.xlsx` | data_prep |
| [OEWS](https://www.bls.gov/oes/), employment by occupation and 3-digit industry, May 2024 | `crosswalk/oews_industry_2024.xlsx` | data_prep |
| [BLS Employment Projections](https://www.bls.gov/emp/tables.htm) 2024–34, tables 1.2 and 1.10 | `labour market/bls_projections_2024.xlsx` | data_prep |
| [Census BTOS](https://www.census.gov/hfp/btos/), response estimates by sector and by subsector | `labour market/Sector.xlsx`, `labour market/Subsector.xlsx` | data_prep |
| [Union coverage by occupation, 2024](https://www.unionstats.com/) (Hirsch, Macpherson and Even) | `labour market/union_coverage_2024.xlsx` | data_prep |
| [Occupational Prestige Ratings](https://doi.org/10.7910/DVN/G1E4BF) (Hughes et al., 2024) | `labour market/prestige_2012.csv` | data_prep |
| [IPUMS USA](https://usa.ipums.org/), ACS one-year samples (not redistributable) | `labour market/ipums_acs.csv` | data_prep |
| the same | `ipums_acs.csv` | analysis/acs_young_share.py |
| [IPUMS CPS](https://cps.ipums.org/), basic monthly samples (not redistributable) | `labour market/ipums_cps_monthly.csv` | data_prep |
| [IPUMS CPS](https://cps.ipums.org/), ASEC samples (not redistributable) | `labour market/ipums_cps_asec.csv` | data_prep |
| [BLS crosswalk](https://www.bls.gov/emp/documentation/crosswalks.htm), National Employment Matrix/SOC to CPS | `crosswalk/bls_crosswalk_cps_soc.xlsx` | data_prep |
| [Census 2018 occupation code list](https://www.census.gov/topics/employment/industry-occupation/guidance/code-lists.html) and crosswalk | `crosswalk/2018-occupation-code-list-and-crosswalk.xlsx` | data_prep |
| [BLS crosswalk](https://www.bls.gov/soc/2018/crosswalks.htm), 2010 SOC to 2018 SOC | `crosswalk/soc_2010_to_2018_crosswalk.xlsx` | data_prep |
| Eloundou et al. (2024), occupation-level exposure | `exposure/occ_level.csv` | data_prep |
| [OECD AI Capability Gap Index](https://doi.org/10.1787/f3da0f0a-en) (OECD, 2026) | `exposure/OECD_AI_Capability_Gap_Index_public_data.xlsx` | data_prep |
| the other exposure files named in the docstring of `build_exposure.py` | `exposure/` | data_prep |

IPUMS and unionstats.com require publications that use their data to cite them; the
paper does.

`data_prep/Readme.md` says which columns are read from each.

## Reproducing

Python 3.11 or later, with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Run every script from the repository root, in three stages:

1. **Data preparation**: `data_prep/Readme.md`. Builds the tables in
   `data/prepared/` that the analyses read, and checks them.
2. **Analyses**: `analysis/Readme.md`. Each script writes its results to its
   own folder in `output/`, as CSV tables and PNG figures; the console
   reports run status only.
3. **Paper**: `publish/Readme.md`. Renders the web page and the PDF.

Seeds are fixed, so every run gives the same results.

## Committed outputs

Four files in `output/` are committed, because the paper draws on them and
no Python runs when it is built:

- `output/pca_rotated/occupation_coordinates.csv` and
  `output/pca_rotated/axis_loadings.csv`
- `output/resampling_stability/subspace_stability.png`
- `output/acs_young_share/acs_young_share.csv`

After re-running the scripts that write them, commit them again. Everything
else in `output/` is rebuilt by the scripts.

## Licence

The code is released under the MIT licence; the text and figures of the
paper under CC BY 4.0. The other data sources keep their own terms.

This repository includes information from the O\*NET® 31.0 Database by the
U.S. Department of Labor, Employment and Training Administration (USDOL/ETA).
Used under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
O\*NET® is a trademark of USDOL/ETA. The authors have modified all or some of
this information. USDOL/ETA has not approved, endorsed, or tested these
modifications.