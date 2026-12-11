# Improvement report: The Broken Ladder

| | |
|---|---|
| Study | The Broken Ladder: AI, Remote Work, and Early-Career Hiring |
| Authors | Peter John Lambert and Yannick Schindler, 2026 |
| Version used | CEP Discussion Paper 2193, June 2026 |
| Census score before | 4 of 7: data private (Revelio and Lightcast); by the census rule that scores the more open of two outputs, the level rests on appendix Figure D.1(b), drawn from the public WFHmap.com series; the headline was at 3 of 7 |
| Census score after | 4 of 7, unchanged; the headline goes from 3 to 4 of 7: code written by the census project, not run on the authors' data; mark "our code" |
| Date | 10 December 2026 |
| Done by | Claude Opus 5.5 (search, plan and code), under the census project's improvement protocol |
| Cost | 5.67 dollars at list prices (assessment 0.34, search, plan and code 5.33) |

## 1. Summary
The paper argues that much of the fall in junior hiring blamed on generative AI follows remote work instead: in its
headline regression (Table E.2, Panel A, column 1, US) the junior share of new hires falls 1.40 points per standard
deviation of WFH exposure and 0.35 points per standard deviation of GenAI exposure, in the same regression. The authors
published no code, and the hires and postings data are commercial. This repository adds Python code, written from the
paper, that would produce Table E.2 from those data; the study's score stays at 4 of 7, and its headline moves from 3
to 4 of 7, because code for it now exists.

## 2. What the authors published
The paper only. Searched on 10 December 2026: GitHub (title and topic searches, Peter John Lambert's account, whose
job_ad_to_seq repository is a minimal example of the WFH classifier of an earlier paper by a shared author), OSF,
Harvard Dataverse, Zenodo, the CEP page of the paper, Peter John Lambert's web page and slides. None holds code or data
for this paper.

## 3. What was improved
`improved/code/` holds a regression engine written by hand (weighted least squares with fixed effects, two-way
clustered variance, variance inflation factors and condition numbers as the paper's appendix defines them, and a
Poisson model with fixed effects), and four scripts: the standardized WFH and GenAI exposures by occupation, the junior
share of new hires by cell, the junior share of postings by cell, and Table E.2 (Panels A and B, columns 1 to 8, plus a
pooled four-country column). `improved/out/choices.tsv` lists 25 choices with the paper's lines.

## 4. How it was checked
On made-up files with planted effects, 15 of 16 checks passed. The estimator matches statsmodels with explicit dummy
variables (coefficients, clustered errors, the Poisson model), the scripts and switches run, and the sample rules hold.
One check failed: at the seed fixed before the first run, both planted effects of the headline column fall outside
their 95 percent intervals (inside the 99.9 percent ones). The cause found: with few clusters (10 made-up states and 12
occupation groups) the two-way clustered standard errors come out too narrow; the real UK panel has only 4 nations, so
the same caution applies to the paper's own errors for the UK. A further check over 20 more draws (coverage and no
bias) passed; it was added after the failure, with thresholds set after a diagnostic run on overlapping draws, and is
weaker evidence for that reason. The census project ran the test again from this repository's copy, with the same
results. No number from the made-up files is kept.

## 5. What it does not do
It does not reproduce the paper's numbers: that needs the Revelio Labs and Lightcast data. It does not implement the
WFH classifier itself; it takes the classifier's occupation shares as an input. It loads whole files, so the full
Revelio file needs a machine with much memory.

## 6. Choices the paper does not state
The main ones: the regression weight (the unit's total weighted hires; cell totals as a switch); the GenAI index (the
beta column of the Eloundou et al. occupation file, as the paper says only "headline index"; that column counts core
tasks twice, a property of the source file); a new hire as a worker's first position at a firm; junior as seniority
levels 1 and 2 of seven; the years 2020 to 2022 dropped; exposures standardized across the kept occupations. All 25
are in `improved/out/choices.tsv`.

## 7. How to get the data
New hires: Revelio Labs, licensed by the company (some universities reach it through WRDS, as far as known). Job
postings: Lightcast, licensed by the company. GenAI exposure: public with Eloundou et al. (2024). WFH exposure by
occupation: built with the classifier of Hansen and others (NBER Working Paper 31007) on Lightcast postings, not public
at that level. Nothing was obtained in this improvement. The repository holds no data.

## 8. How to run it
Python 3 with pandas, numpy and statsmodels. The commands and switches are in `improved/README.md`.

## 9. Files
`original/README.md`: what the authors published and where we looked. `improved/`: the code, the choices, the test and
its result.
