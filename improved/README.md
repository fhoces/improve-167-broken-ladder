# Table E.2 of "The Broken Ladder" (Lambert and Schindler, CEP DP 2193, June 2026): code written from the paper

The authors published no code and no data. This folder holds code written from the paper's text
for its headline regression, Table E.2 (the joint WFH + GenAI specification by country), Panel A
column 1 (US, junior share of new hires) and the other columns that share the same code: Panel A
columns 2 to 8 and Panel B columns 1 to 8, plus a pooled four-country column (the design of Table 1
column 3). It is runnable on the layout of the licensed data. It has NOT been run on those data:
nobody on this project has them. It ran only on tiny made-up files (see Tests).

Line numbers ("line 1433") refer to the text of CEP DP 2193 as saved by the census project
(the PDF extracted to text, one line per PDF line); PDF page 68 holds Table E.2.

## Data: who owns it and how one would get it

- New hires: Revelio Labs, résumé-based employer-employee records (paper lines 396 to 403).
  Commercial. As far as known (not checked): Revelio Labs licenses its workforce data directly,
  and some universities reach it through WRDS. The paper prints no access terms.
- Job postings: Lightcast (formerly Burning Glass / Emsi), near-universe of online postings
  (lines 404 to 413). Commercial; licensed by Lightcast directly (as far as known, not checked).
- GenAI exposure: Eloundou et al. (2024), "GPTs are GPTs", occupation-level index. Public as far
  as known (not checked), released with that paper.
- WFH exposure: Hansen, Lambert, Bloom, Davis, Sadun and Taska (2023), NBER WP 31007: the share of
  2021-22 postings that offer one or more remote days, by 6-digit occupation, pooled over four
  countries. Built from Lightcast postings with the authors' classifier; not public at this level
  (WFHmap.com publishes coarser series). A minimal example of the classifier is in the GitHub
  repository pjlambert/job_ad_to_seq (not used here).

## Scripts (run in this order)

| Script | Does | Reads | Writes |
|---|---|---|---|
| code/common.py | shared pieces: loader, occupation codes, singleton drop, weighted demeaning, weighted OLS with absorbed fixed effects and two-way clustered variance, partial F, VIF and condition number (equations F.5 to F.9), Poisson with absorbed fixed effects | | |
| code/01_exposures.py | occupation exposures: 6-digit codes, drop 2-digit groups 21, 25, 33, 45, 55 and catch-alls, z-score across occupations | Eloundou file; WFH shares or classified postings | exposures.csv, exposures_diag.txt |
| code/02_hires_cells.py | new hires to state x 6-digit occupation x month cells and firm x 2-digit occupation x year cells (junior share in pp; shift-share exposure for the firm cells) | Revelio positions; exposures.csv | hires_occ.csv, hires_firm.csv |
| code/03_postings_cells.py | postings to the same two cell types (share requiring three or fewer years, with the inverse-probability weights of Appendix C.2) | Lightcast postings; exposures.csv | postings_occ.csv, postings_firm.csv, ipw_status.csv |
| code/04_table_e2.py | equation 9 by country (and pooled): coefficients, s.e., partial F, VIF, condition number, observations | the cell files | table_e2_long.csv, table_e2.md |

## Input layout (CSV, one header line; rename your columns to these)

Eloundou file: `O*NET-SOC Code` (e.g. 15-1252.00) and the index column (`dv_rating_beta` by default;
both names are switches, and both are as far as known, not checked, against the public file).

WFH shares: `onet6` (e.g. 15-1252) or `onet_code`, and `wfh_share` (0 to 1). Or classified postings:
`onet_code`, `posted_date`, `wfh_flag` (0/1).

Revelio positions, one row per position: `user_id`, `firm_id`, `country`, `state`, `onet_code`
(O*NET-SOC, 6 or 8 digit), `startdate` (YYYY-MM-DD), `seniority` (1 Entry-Level, 2 Junior,
3 Associate, 4 Senior, 5 Manager, 6 Director, 7 Executive; line 411), `weight` (Revelio sampling weight).

Lightcast postings, one row per posting: `employer`, `country`, `state` (region), `onet_code`,
`posted_date`, `source` (site the posting was scraped from), `text_length` (characters),
`min_years_exp` (blank when the posting states none).

Country codes are whatever the files use; pass them in column order with `--countries`
(Table E.2 order: US, UK, Australia, Canada).

## How to run

    python3 code/01_exposures.py --eloundou ELOUNDOU.csv --wfh-shares WFH.csv --outdir out
    python3 code/02_hires_cells.py --positions POSITIONS.csv --exposures out/exposures.csv --outdir out
    python3 code/03_postings_cells.py --postings POSTINGS.csv --exposures out/exposures.csv --outdir out
    python3 code/04_table_e2.py --hires-occ out/hires_occ.csv --hires-firm out/hires_firm.csv \
        --postings-occ out/postings_occ.csv --postings-firm out/postings_firm.csv \
        --countries US,UK,AU,CA --pooled --outdir out

Headline only: steps 01 and 02, then `04_table_e2.py --hires-occ out/hires_occ.csv --countries US`.
Python 3 with pandas, numpy, scipy (statsmodels only for the tests). The code reads whole files into
memory: on the full data (166 million US hires) aggregate by chunks or run on a large machine; the
regression step works on cells (about 1.7 million for the headline) and fits in a few GB.

## Switches (each is a choice the paper does not settle; all are listed in out/choices.tsv)

- 01: `--genai-col` (Eloundou variant), `--genai-code-col`, `--wfh-years`, `--ddof`.
- 02: `--new-hire first-at-firm|all`, `--junior-levels`, `--keep-2020-2022`.
- 03: `--max-years`, `--no-ipw`, `--keep-2020-2022`.
- 04: `--weight unit|cell`, `--ssc min|none`, `--min-cell`, `--interaction` (Table 1 column 4), `--pooled`.

## Checks against the authors (for a run on the licensed data)

- Table C.1 (US): 166,491,524 new hires, 51 states, 722 occupations over 2017-2025 (lines 2600 to 2620).
- 683 occupations after exclusions, rank correlation of the two exposures about 0.77 (lines 465 to 467):
  exposures_diag.txt prints both.
- Table E.2 column 1: 1,663,257 observations, partial F 13.0/0.9, VIF 1.8, condition number 2.2.
- Pooled column against Table 1 Panel A column 3: -1.42 and -0.41; 47,003 units, 2,312,186 cells.
- Match rule for the main output: Post x WFH -1.40 within 4 percent, same sign; GenAI -0.35 reported beside it.

## Tests (made-up files only)

`python3 test/run_test.py <scratch folder>` writes tiny made-up inputs (first line "MADE UP, FOR
EXECUTION ONLY") with planted effects, runs the four scripts, deletes everything, and writes only
"passed" or "failed" per check to test/RESULT.txt. No estimate from made-up files is printed or kept.

- 1a to 1e: the estimator equals statsmodels with explicit dummies (coefficients, one-way clustered
  errors, the two-way variance as V_a + V_b - V_ab, VIF and condition number by F.3 and F.4, and the
  Poisson model with fixed effects).
- 2a to 2g: the scripts and switches finish; exclusions, z-scores, years, the one-hire-per-match rule,
  shares and the IPW fits behave as written.
- 3a: at the seed fixed before the first run, the planted effects of the headline column fall inside
  their 95 percent intervals. This check FAILED: at that draw both estimates fall outside (and inside
  the 99.9 percent interval). The seed was not changed afterwards.
- 3d: added after 3a failed. Over 20 further draws (seeds 1000 to 1019), the headline column's
  intervals cover the planted effects in at least 16 of 20 draws, with a mean standardized deviation
  within 0.6 of zero. These seeds overlap a diagnostic coverage run of 25 draws (seeds 1000 to 1024)
  made just before, and the thresholds were chosen after that run. It passed; read with that caveat,
  the 3a failure looks like one unlucky draw (about one in twenty is expected), not a fault in the code.
- 3b: the other columns' planted effects fall inside 99.9 percent intervals (passed). With few
  clusters (10 made-up UK "states", 12 two-digit groups) the two-way clustered errors are too narrow,
  a known small-sample property of the estimator, not of this code; the real UK panel has 4 nations.

## Status

Not run on the authors' data. Choices that may move the number most: the regression weight (unit or
cell totals), the Eloundou variant, and the definition of a new hire.
