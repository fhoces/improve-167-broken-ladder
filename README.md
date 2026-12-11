# Improvement of "The Broken Ladder: AI, Remote Work, and Early-Career Hiring" (Lambert and Schindler)

CEP Discussion Paper 2193, June 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds the code of one improvement made by the census of quantitative analyses of AI and the US economy.
It was carried out on 10 December 2026. It holds code and no data.

## What is original and what is improved

| Folder | What it holds | Who wrote it |
|---|---|---|
| `original/` | A README: the authors published no code and no data for this paper, and where we looked | (nothing of the authors' to copy) |
| `improved/` | Python code for the paper's headline regression (Table E.2: the junior share of new hires and of postings on WFH and GenAI exposure, by country), the input layout, every choice the paper leaves open, and a test on made-up files | the census project |

## How to get the data

New hires from Revelio Labs and job postings from Lightcast, both commercial and licensed by the companies; the
occupation exposures as described in `improved/README.md`. Nothing was obtained in this improvement.

## Running

Python 3 with pandas, numpy and statsmodels. The commands, switches and input layout are in `improved/README.md`. The
test on made-up files: `python3 improved/test/run_test.py` (writes passed or failed to `improved/test/RESULT.txt`; one
check fails at its fixed seed, see the report, section 4).
