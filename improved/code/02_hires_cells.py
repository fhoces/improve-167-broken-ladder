"""Step 2: new-hire records (Revelio Labs layout) to the two cell panels (lines 390 to 403).

Input, one row per position (see README for the column list): user_id, firm_id, country,
state, onet_code, startdate, seniority (1 to 7, 1 = Entry-Level, 2 = Junior; line 411), weight.

A new hire is a position that starts a new employer-employee match (lines 2530, 2617): the first
position of a user at a firm. Switch --new-hire all to count every position start.
Junior = seniority 1 or 2 (line 402). Revelio sampling weights are applied (line 401).
Years kept: 2017 to 2019 and 2023 to 2025 (Table 1 note, line 1433).

Outputs in <outdir>:
- hires_occ.csv: country, state, onet6, ym, year, post, hires_w, junior_w, share (pp),
  z_wfh, z_genai. One row per state x 6-digit occupation x month cell with hires.
- hires_firm.csv: country, firm_id, occ2, year, post, hires_w, junior_w, share (pp), z_wfh,
  z_genai, the shift-share exposures from each unit's 2017-2019 6-digit hiring mix (line 550).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import POST_START, POST_YEARS, PRE_YEARS, occ2, onet6, read_table, shift_share  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--positions", required=True)
    p.add_argument("--exposures", required=True, help="exposures.csv from step 1")
    p.add_argument("--new-hire", choices=["first-at-firm", "all"], default="first-at-firm")
    p.add_argument("--junior-levels", default="1,2")
    p.add_argument("--keep-2020-2022", action="store_true",
                   help="keep 2020 to 2022 (they would then count as pre-period)")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()

    cols = ["user_id", "firm_id", "country", "state", "onet_code", "startdate", "seniority", "weight"]
    df = read_table(a.positions, dtype={"onet_code": str, "state": str, "firm_id": str, "user_id": str},
                    usecols=cols)
    df["startdate"] = pd.to_datetime(df["startdate"])
    if a.new_hire == "first-at-firm":
        df = df.sort_values(["user_id", "firm_id", "startdate"])
        df = df[~df.duplicated(["user_id", "firm_id"], keep="first")]
    df["year"] = df["startdate"].dt.year
    years = set(PRE_YEARS) | set(POST_YEARS)
    if a.keep_2020_2022:
        years |= {2020, 2021, 2022}
    df = df[df["year"].isin(years)].copy()
    df["ym"] = df["startdate"].dt.strftime("%Y-%m")
    df["onet6"] = onet6(df["onet_code"]).values

    ex = read_table(a.exposures, dtype={"onet6": str})
    df = df[df["onet6"].isin(set(ex["onet6"]))].copy()   # exclusions and catch-alls (lines 448 to 451)
    df["occ2"] = occ2(df["onet6"]).values
    lv = {int(x) for x in a.junior_levels.split(",")}
    df["junior"] = df["seniority"].isin(lv).astype(float)
    df["jw"] = df["junior"] * df["weight"]

    occ = df.groupby(["country", "state", "onet6", "ym", "year"], as_index=False).agg(
        hires_w=("weight", "sum"), junior_w=("jw", "sum"), hires_n=("weight", "size"))
    occ["share"] = 100.0 * occ["junior_w"] / occ["hires_w"]
    occ["post"] = (occ["year"] >= POST_START).astype(int)
    occ = occ.merge(ex[["onet6", "z_wfh", "z_genai"]], on="onet6", how="left")

    fj = df.groupby(["country", "firm_id", "occ2", "onet6", "year"], as_index=False).agg(n_w=("weight", "sum"))
    firm = df.groupby(["country", "firm_id", "occ2", "year"], as_index=False).agg(
        hires_w=("weight", "sum"), junior_w=("jw", "sum"), hires_n=("weight", "size"))
    firm["share"] = 100.0 * firm["junior_w"] / firm["hires_w"]
    firm["post"] = (firm["year"] >= POST_START).astype(int)
    firm = firm.merge(shift_share(fj, ["country", "firm_id", "occ2"], ex),
                      on=["country", "firm_id", "occ2"], how="left")

    os.makedirs(a.outdir, exist_ok=True)
    occ.to_csv(os.path.join(a.outdir, "hires_occ.csv"), index=False)
    firm.to_csv(os.path.join(a.outdir, "hires_firm.csv"), index=False)


if __name__ == "__main__":
    main()
