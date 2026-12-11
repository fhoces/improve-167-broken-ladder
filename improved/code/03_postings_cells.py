"""Step 3: job postings (Lightcast layout) to the two cell panels (lines 404 to 413, 2539 to 2556).

Input, one row per posting (see README): employer, country, state, onet_code, posted_date,
source, text_length (characters), min_years_exp (blank when the posting states none).

Outcome: share (pp) of postings in a cell that require three or fewer years of experience
(line 413). Missing experience is handled by inverse-probability weights (Appendix C.2):
for each 3-digit occupation x year stratum, a Poisson model with fixed effects for 6-digit
occupation, posting source and year-month, of the 0/1 indicator "experience reported" on
log posting length, gives pi_i; reported postings get weight 1/pi_i, normalised within the
stratum so the weights sum to the number of reported postings. The cell share is the
weighted share among reported postings.

Outputs in <outdir>: postings_occ.csv (state x 6-digit occupation x month) and
postings_firm.csv (employer x 2-digit occupation x year, with shift-share exposures from the
unit's 2017-2019 6-digit posting mix). Column names as in step 2, with postings_n (all
postings, reported or not), reported_w and le3_w.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (POST_START, POST_YEARS, PRE_YEARS, codes, fe_poisson, occ2, occ3,  # noqa: E402
                    onet6, read_table, shift_share)


def ipw(df, pi_cap=1.0):
    """Inverse-probability weights per 3-digit occupation x year stratum (Appendix C.2)."""
    df["reported"] = df["min_years_exp"].notna().astype(float)
    df["loglen"] = np.log(df["text_length"].clip(lower=1))
    df["w_ipw"] = np.nan
    df["ipw_status"] = ""
    for key, s in df.groupby(["occ3", "year"]).groups.items():
        sub = df.loc[s]
        if sub["reported"].sum() == 0:
            df.loc[s, "ipw_status"] = "no reported posting"
            continue
        fes = [codes(sub["onet6"]), codes(sub["source"]), codes(sub["ym"])]
        try:
            keep, _, mu = fe_poisson(sub["reported"].to_numpy(), sub[["loglen"]].to_numpy(), fes)
        except np.linalg.LinAlgError:
            df.loc[s, "ipw_status"] = "model failed: unweighted"
            df.loc[s, "w_ipw"] = np.where(sub["reported"] == 1, 1.0, np.nan)
            continue
        pi = np.clip(mu, 1e-6, pi_cap)
        w = np.where((sub["reported"].to_numpy() == 1) & keep, 1.0 / pi, np.nan)
        nrep = np.nansum(sub["reported"].to_numpy() * keep)
        w = w * nrep / np.nansum(w)
        df.loc[s, "w_ipw"] = w
        df.loc[s, "ipw_status"] = "ok"
    return df


def cells(df, by):
    rep = df[df["reported"] == 1]
    a = df.groupby(by, as_index=False).agg(postings_n=("reported", "size"))
    b = rep.groupby(by, as_index=False).agg(reported_w=("w_ipw", "sum"), le3_w=("w_le3", "sum"))
    out = a.merge(b, on=by, how="left")
    out["share"] = 100.0 * out["le3_w"] / out["reported_w"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--postings", required=True)
    p.add_argument("--exposures", required=True)
    p.add_argument("--max-years", type=float, default=3.0, help="'three or fewer years' (line 413)")
    p.add_argument("--no-ipw", action="store_true", help="unweighted share among reported postings")
    p.add_argument("--keep-2020-2022", action="store_true")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()

    cols = ["employer", "country", "state", "onet_code", "posted_date", "source", "text_length", "min_years_exp"]
    df = read_table(a.postings, dtype={"onet_code": str, "state": str, "employer": str, "source": str},
                    usecols=cols)
    df["posted_date"] = pd.to_datetime(df["posted_date"])
    df["year"] = df["posted_date"].dt.year
    years = set(PRE_YEARS) | set(POST_YEARS)
    if a.keep_2020_2022:
        years |= {2020, 2021, 2022}
    df = df[df["year"].isin(years)].copy()
    df["ym"] = df["posted_date"].dt.strftime("%Y-%m")
    df["onet6"] = onet6(df["onet_code"]).values
    ex = read_table(a.exposures, dtype={"onet6": str})
    df = df[df["onet6"].isin(set(ex["onet6"]))].copy()
    df["occ3"] = occ3(df["onet6"]).values
    df["occ2"] = occ2(df["onet6"]).values
    df = df.reset_index(drop=True)

    if a.no_ipw:
        df["reported"] = df["min_years_exp"].notna().astype(float)
        df["w_ipw"] = np.where(df["reported"] == 1, 1.0, np.nan)
        df["ipw_status"] = "not used"
    else:
        df = ipw(df)
    df["w_le3"] = df["w_ipw"] * (df["min_years_exp"] <= a.max_years).astype(float)

    occ = cells(df, ["country", "state", "onet6", "ym", "year"])
    occ["post"] = (occ["year"] >= POST_START).astype(int)
    occ = occ.merge(ex[["onet6", "z_wfh", "z_genai"]], on="onet6", how="left")

    fj = df.groupby(["country", "employer", "occ2", "onet6", "year"], as_index=False).agg(n_w=("year", "size"))
    firm = cells(df, ["country", "employer", "occ2", "year"])
    firm["post"] = (firm["year"] >= POST_START).astype(int)
    firm = firm.merge(shift_share(fj, ["country", "employer", "occ2"], ex),
                      on=["country", "employer", "occ2"], how="left")
    firm = firm.rename(columns={"employer": "firm_id"})

    os.makedirs(a.outdir, exist_ok=True)
    occ.to_csv(os.path.join(a.outdir, "postings_occ.csv"), index=False)
    firm.to_csv(os.path.join(a.outdir, "postings_firm.csv"), index=False)
    df.groupby("ipw_status").size().rename("postings").to_csv(os.path.join(a.outdir, "ipw_status.csv"))


if __name__ == "__main__":
    main()
