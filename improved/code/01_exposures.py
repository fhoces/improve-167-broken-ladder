"""Step 1: occupation-level WFH and GenAI exposures, z-scored (paper lines 420 to 451).

GenAI: the Eloundou et al. (2024) occupation index (line 421; "headline index", line 3750).
WFH: the share of 2021-22 postings offering one or more remote days, by occupation, pooled
over the four countries (lines 426 to 429). Either give that share directly (--wfh-shares) or
give classified postings with a 0/1 column wfh_flag (--wfh-postings), from the classifier of
Hansen et al. (2023).

Then: keep 6-digit occupations, drop 2-digit groups 21, 25, 33, 45, 55 (line 448) and the
catch-all codes, which drop because they have no Eloundou value (line 451), keep occupations
with both measures, and z-score each measure across occupations (line 430).

Output: <outdir>/exposures.csv with onet6, wfh_raw, genai_raw, z_wfh, z_genai;
        <outdir>/exposures_diag.txt with the occupation count and the rank correlation
        (to compare with 683 and about 0.77, lines 465 to 467; do not use on made-up files).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXCLUDED_2DIGIT, occ2, onet6, read_table  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eloundou", required=True, help="CSV with one row per O*NET-SOC occupation")
    p.add_argument("--genai-code-col", default="O*NET-SOC Code")
    p.add_argument("--genai-col", default="dv_rating_beta",
                   help="Eloundou column used as the index (the paper says 'headline index' only)")
    p.add_argument("--wfh-shares", help="CSV with onet6 (or onet_code) and wfh_share")
    p.add_argument("--wfh-postings", help="classified postings CSV: onet_code, posted_date, wfh_flag")
    p.add_argument("--wfh-years", default="2021,2022")
    p.add_argument("--zscore-weight", choices=["none"], default="none",
                   help="z-score unweighted across occupations (the only option written)")
    p.add_argument("--ddof", type=int, default=1, help="degrees of freedom of the SD in the z-score")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()

    el = read_table(a.eloundou, dtype={a.genai_code_col: str})
    el["onet6"] = onet6(el[a.genai_code_col]).values
    # Several 8-digit O*NET-SOC codes can share one 6-digit SOC code: unweighted mean.
    g = el.groupby("onet6", as_index=False)[a.genai_col].mean().rename(columns={a.genai_col: "genai_raw"})

    if a.wfh_shares:
        wf = read_table(a.wfh_shares, dtype=str)
        if "onet6" not in wf.columns:
            wf["onet6"] = onet6(wf["onet_code"]).values
        wf["wfh_share"] = wf["wfh_share"].astype(float)
        wf = wf.groupby("onet6", as_index=False)["wfh_share"].mean()
    elif a.wfh_postings:
        po = read_table(a.wfh_postings, dtype={"onet_code": str},
                        usecols=lambda c: c in {"onet_code", "posted_date", "wfh_flag"})
        yrs = {int(y) for y in a.wfh_years.split(",")}
        po = po[pd.to_datetime(po["posted_date"]).dt.year.isin(yrs)]
        po["onet6"] = onet6(po["onet_code"]).values
        wf = po.groupby("onet6", as_index=False)["wfh_flag"].mean().rename(columns={"wfh_flag": "wfh_share"})
    else:
        sys.exit("give --wfh-shares or --wfh-postings")
    wf = wf.rename(columns={"wfh_share": "wfh_raw"})

    ex = g.merge(wf, on="onet6", how="inner")
    ex = ex[~occ2(ex["onet6"]).isin(EXCLUDED_2DIGIT).values]
    ex = ex.dropna(subset=["genai_raw", "wfh_raw"]).sort_values("onet6").reset_index(drop=True)
    for raw, z in (("wfh_raw", "z_wfh"), ("genai_raw", "z_genai")):
        ex[z] = (ex[raw] - ex[raw].mean()) / ex[raw].std(ddof=a.ddof)

    os.makedirs(a.outdir, exist_ok=True)
    ex.to_csv(os.path.join(a.outdir, "exposures.csv"), index=False)
    rho = ex["wfh_raw"].rank().corr(ex["genai_raw"].rank())
    with open(os.path.join(a.outdir, "exposures_diag.txt"), "w") as fh:
        fh.write(f"occupations\t{len(ex)}\nrank_correlation\t{rho:.4f}\n")


if __name__ == "__main__":
    main()
