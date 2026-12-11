"""Step 4: Table E.2, the joint WFH + GenAI specification by country (equation 9, lines 526 to 534).

y_it = b_WFH (Z_WFH_i x Post_t) + b_GenAI (Z_GenAI_i x Post_t) + a_i + d_t + e_it

Columns 1 to 4 (state x 6-digit occupation x month cells; Table E.2 note, lines 3403 to 3405):
  a_i = state x occupation, d_t = state x month, weights = total hires (postings),
  standard errors two-way clustered by 6-digit occupation and state.
Columns 5 to 8 (firm x 2-digit occupation x year cells; lines 3405 to 3407): estimated at the
  unit level, a_i = firm x occupation, d_t = year, weights = total hires (postings), two-way
  clustered by firm and 2-digit occupation; exposures are shift-share (step 2 or 3).
Panel A uses the hires cells (step 2), Panel B the postings cells (step 3).
--pooled adds the four-country column (state = country x state, time = country x state x
month, or country x year), the design of Table 1 column 3.

Rows: coefficients, standard errors, partial F (t squared), VIF, condition number, observations
(unit x period count after singleton and NA filtering, line 3408), and the cluster counts.
Outputs in <outdir>: table_e2_long.csv and table_e2.md.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import codes, drop_singletons, fe_wls, read_table  # noqa: E402

DESIGNS = {
    "occ": dict(unit=["country", "state", "onet6"], time=["country", "state", "ym"],
                cl=(["onet6"], ["country", "state"])),
    "firm": dict(unit=["country", "firm_id", "occ2"], time=["country", "year"],
                 cl=(["country", "firm_id"], ["occ2"])),
}


def estimate(df, design, size_col, weight="unit", ssc="min", min_cell=0.0, interaction=False):
    d = DESIGNS[design]
    df = df.copy()
    df["xw"] = df["z_wfh"] * df["post"]
    df["xg"] = df["z_genai"] * df["post"]
    xs, names = ["xw", "xg"], ["Post x WFH (1sd)", "Post x GenAI (1sd)"]
    if interaction:
        df["xi"] = df["z_wfh"] * df["z_genai"] * df["post"]
        xs.append("xi")
        names.append("Post x WFH x GenAI (1sd)")
    df = df.dropna(subset=["share", size_col] + xs)
    df = df[df[size_col] > min_cell]
    if weight == "unit":
        df["w"] = df.groupby(d["unit"])[size_col].transform("sum")
    else:
        df["w"] = df[size_col]
    df = df[df["w"] > 0].reset_index(drop=True)
    fu = codes(*[df[c] for c in d["unit"]])
    ft = codes(*[df[c] for c in d["time"]])
    keep = drop_singletons([fu, ft])
    df = df[keep].reset_index(drop=True)
    fu = codes(*[df[c] for c in d["unit"]])
    ft = codes(*[df[c] for c in d["time"]])
    cl = [codes(*[df[c] for c in cols]) for cols in d["cl"]]
    r = fe_wls(df["share"].to_numpy(), df[xs].to_numpy(), [fu, ft], df["w"].to_numpy(),
               cl, ssc=ssc, names=names)
    r["units"] = int(fu.max() + 1)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hires-occ")
    p.add_argument("--hires-firm")
    p.add_argument("--postings-occ")
    p.add_argument("--postings-firm")
    p.add_argument("--countries", default="US,UK,AU,CA", help="country codes as in the data, in column order")
    p.add_argument("--pooled", action="store_true", help="also the pooled four-country column")
    p.add_argument("--weight", choices=["unit", "cell"], default="unit")
    p.add_argument("--ssc", choices=["min", "none"], default="min")
    p.add_argument("--min-cell", type=float, default=0.0, help="drop cells with size at or below this")
    p.add_argument("--interaction", action="store_true", help="add Post x WFH x GenAI (Table 1 col. 4)")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()

    countries = a.countries.split(",")
    jobs = [("A", "occ", a.hires_occ, "hires_w"), ("A", "firm", a.hires_firm, "hires_w"),
            ("B", "occ", a.postings_occ, "postings_n"), ("B", "firm", a.postings_firm, "postings_n")]
    rows = []
    for panel, design, path, size_col in jobs:
        if not path:
            continue
        data = read_table(path, dtype={"onet6": str, "state": str, "firm_id": str, "occ2": str, "country": str})
        offset = 0 if design == "occ" else 4
        targets = [(str(i + 1 + offset), [c]) for i, c in enumerate(countries)]
        if a.pooled:
            targets.append(("pooled-" + design, countries))
        for col, cset in targets:
            sub = data[data["country"].isin(cset)]
            if sub.empty:
                continue
            r = estimate(sub, design, size_col, a.weight, a.ssc, a.min_cell, a.interaction)
            for j, nm in enumerate(r["names"]):
                rows.append(dict(panel=panel, column=col, country="+".join(cset), design=design, term=nm,
                                 coef=r["coef"][j], se=r["se"][j], partial_F=r["partial_F"][j],
                                 vif=r["vif"][j], cn=r["cn"], observations=r["n"], units=r["units"],
                                 clusters="/".join(map(str, r["n_clusters"])), nonpsd_variance=r["nonpsd"],
                                 weight=a.weight, ssc=a.ssc))
    out = pd.DataFrame(rows)
    os.makedirs(a.outdir, exist_ok=True)
    out.to_csv(os.path.join(a.outdir, "table_e2_long.csv"), index=False)

    lines = ["# Table E.2 layout (this run)", ""]
    for panel, g in out.groupby("panel"):
        cols = list(dict.fromkeys(g["column"]))
        lines.append(f"## Panel {panel}")
        lines.append("| | " + " | ".join(f"({c}) {g[g.column == c].country.iloc[0]}" for c in cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for term in dict.fromkeys(g["term"]):
            t = g[g.term == term].set_index("column")
            lines.append(f"| {term} | " + " | ".join(f"{t.coef[c]:.2f}" for c in cols) + " |")
            lines.append("| | " + " | ".join(f"({t.se[c]:.2f})" for c in cols) + " |")
        first = g.drop_duplicates("column").set_index("column")
        pf = g.groupby("column", sort=False)["partial_F"].apply(lambda s: "/".join(f"{v:.1f}" for v in s))
        lines.append("| Partial F | " + " | ".join(pf[c] for c in cols) + " |")
        lines.append("| VIF | " + " | ".join(f"{first.vif[c]:.1f}" for c in cols) + " |")
        lines.append("| Condition number | " + " | ".join(f"{first.cn[c]:.1f}" for c in cols) + " |")
        lines.append("| Observations | " + " | ".join(f"{first.observations[c]:,}" for c in cols) + " |")
        lines.append("")
    with open(os.path.join(a.outdir, "table_e2.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("wrote", os.path.join(a.outdir, "table_e2_long.csv"))


if __name__ == "__main__":
    main()
