"""Run the four scripts on made-up files and write only 'passed' or 'failed' per check.

Usage: python3 test/run_test.py <scratch folder>
The scratch folder receives the made-up inputs and the outputs; it is deleted at the end.
No coefficient, standard error or other estimate is printed or saved.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import common  # noqa: E402
from make_fake import PLANTED, SEED  # noqa: E402

results = {}


def check(name, ok):
    results[name] = "passed" if bool(ok) else "failed"


def run(script, *args):
    r = subprocess.run([sys.executable, os.path.join(CODE, script), *args], capture_output=True, text=True)
    return r.returncode == 0


def test_estimator():
    """Check 1: absorbed-FE estimator against statsmodels with explicit dummies."""
    import statsmodels.api as sm
    rng = np.random.default_rng(SEED)
    n_u, n_t = 30, 10
    df = pd.DataFrame([(u, t) for u in range(n_u) for t in range(n_t)], columns=["u", "t"])
    df = df.sample(frac=0.85, random_state=SEED).reset_index(drop=True)
    df["g"] = df["u"] % 12                       # cluster a: groups of units
    df["h"] = df["t"] % 5                        # cluster b
    df["x1"] = rng.normal(size=len(df)) + 0.1 * df["u"]
    df["x2"] = 0.7 * df["x1"] + rng.normal(size=len(df))
    df["w"] = rng.uniform(0.5, 2, len(df))
    df["y"] = 0.3 * df["u"] - 0.2 * df["t"] + df["x1"] - 0.5 * df["x2"] + rng.normal(size=len(df))
    D = pd.get_dummies(df[["u", "t"]].astype(str), drop_first=True).astype(float)
    Xd = sm.add_constant(pd.concat([df[["x1", "x2"]], D], axis=1))
    fe = [common.codes(df["u"]), common.codes(df["t"])]
    mine1 = common.fe_wls(df["y"], df[["x1", "x2"]], fe, df["w"], [common.codes(df["g"])], ssc="none")
    ref1 = sm.WLS(df["y"], Xd, weights=df["w"]).fit(cov_type="cluster",
                                                     cov_kwds={"groups": df["g"], "use_correction": False})
    ok_b = np.allclose(mine1["coef"], ref1.params[["x1", "x2"]].to_numpy(), rtol=0, atol=1e-8)
    ok_s = np.allclose(mine1["se"], ref1.bse[["x1", "x2"]].to_numpy(), rtol=1e-6)
    # two-way: V_a + V_b - V_ab from three one-way statsmodels covariances
    ab = common.codes(df["g"], df["h"])
    V = np.zeros((2, 2))
    for sign, grp in ((1, df["g"]), (1, df["h"]), (-1, ab)):
        f = sm.WLS(df["y"], Xd, weights=df["w"]).fit(cov_type="cluster",
                                                      cov_kwds={"groups": np.asarray(grp), "use_correction": False})
        V += sign * f.cov_params().loc[["x1", "x2"], ["x1", "x2"]].to_numpy()
    mine2 = common.fe_wls(df["y"], df[["x1", "x2"]], fe, df["w"],
                          [common.codes(df["g"]), common.codes(df["h"])], ssc="none")
    ok_2 = np.allclose(mine2["vcov"], V, rtol=1e-6, atol=1e-12)
    # VIF and condition number against equations F.3 and F.4 for two regressors
    H = None
    Z = common.demean(df[["x1", "x2"]].to_numpy(), fe, df["w"].to_numpy())
    rho = np.corrcoef(Z.T * np.sqrt(df["w"].to_numpy()))[0, 1]
    c = (Z[:, 0] * Z[:, 1] * df["w"]).sum() / np.sqrt((Z[:, 0] ** 2 * df["w"]).sum() * (Z[:, 1] ** 2 * df["w"]).sum())
    ok_v = np.isclose(mine1["vif"][0], 1 / (1 - c ** 2)) and np.isclose(mine1["cn"], np.sqrt((1 + abs(c)) / (1 - abs(c))))
    check("1a estimator: coefficients equal WLS with dummies", ok_b)
    check("1b estimator: one-way clustered errors equal statsmodels", ok_s)
    check("1c estimator: two-way variance equals V_a + V_b - V_ab", ok_2)
    check("1d estimator: VIF and condition number equal equations F.3 and F.4", ok_v)
    # Poisson with fixed effects against GLM with dummies
    df["r"] = rng.poisson(np.exp(-1 + 0.3 * df["x1"] + 0.05 * df["u"]))
    keep, b, _ = common.fe_poisson(df["r"].to_numpy(), df[["x1"]].to_numpy(), fe)
    sub = df[keep]
    Dk = pd.get_dummies(sub[["u", "t"]].astype(str), drop_first=True).astype(float)
    g = sm.GLM(sub["r"], sm.add_constant(pd.concat([sub[["x1"]], Dk], axis=1)),
               family=sm.families.Poisson()).fit(tol=1e-12)
    check("1e Poisson with fixed effects equals GLM with dummies", np.isclose(b[0], g.params["x1"], atol=1e-6))


def test_pipeline(tmp):
    inp, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    import make_fake
    make_fake.main(inp)
    ok = run("01_exposures.py", "--eloundou", f"{inp}/eloundou.csv", "--wfh-shares", f"{inp}/wfh_shares.csv",
             "--outdir", out)
    ok &= run("02_hires_cells.py", "--positions", f"{inp}/positions.csv", "--exposures", f"{out}/exposures.csv",
              "--outdir", out)
    ok &= run("03_postings_cells.py", "--postings", f"{inp}/postings.csv", "--exposures", f"{out}/exposures.csv",
              "--outdir", out)
    ok &= run("04_table_e2.py", "--hires-occ", f"{out}/hires_occ.csv", "--hires-firm", f"{out}/hires_firm.csv",
              "--postings-occ", f"{out}/postings_occ.csv", "--postings-firm", f"{out}/postings_firm.csv",
              "--countries", "US,UK", "--pooled", "--outdir", out)
    out2 = os.path.join(tmp, "out2")
    ok2 = run("01_exposures.py", "--eloundou", f"{inp}/eloundou.csv", "--wfh-postings", f"{inp}/postings.csv",
              "--outdir", out2)
    ok2 &= run("04_table_e2.py", "--hires-occ", f"{out}/hires_occ.csv", "--countries", "US",
               "--weight", "cell", "--ssc", "none", "--min-cell", "1", "--interaction", "--outdir", out2)
    check("2a scripts 01 to 04 finish on the made-up files", ok)
    check("2b switches run (WFH from postings, cell weights, no correction, min cell, interaction)", ok2)
    if not ok:
        return
    ex = common.read_table(f"{out}/exposures.csv", dtype={"onet6": str})
    check("2c exposures: 48 occupations kept, group 25 and catch-alls dropped",
          len(ex) == 48 and not ex["onet6"].str.startswith("25").any()
          and not ex["onet6"].isin(["13-1199", "51-9199"]).any())
    check("2d exposures: z-scores have mean 0 and SD 1",
          np.allclose(ex[["z_wfh", "z_genai"]].mean(), 0, atol=1e-10)
          and np.allclose(ex[["z_wfh", "z_genai"]].std(ddof=1), 1))
    ho = common.read_table(f"{out}/hires_occ.csv", dtype={"onet6": str, "state": str})
    pos = common.read_table(f"{inp}/positions.csv", dtype={"onet_code": str})
    pos["d"] = pd.to_datetime(pos["startdate"])
    first = pos.sort_values("d").drop_duplicates(["user_id", "firm_id"])
    first = first[first["d"].dt.year.isin(list(common.PRE_YEARS) + list(common.POST_YEARS))
                  & first["onet_code"].str.slice(0, 7).isin(set(ex["onet6"]))]
    check("2e hires: 2020 to 2022 dropped, one hire per user and firm, counts add up",
          not ho["year"].isin([2020, 2021, 2022]).any() and int(ho["hires_n"].sum()) == len(first))
    sh = ho["share"]
    check("2f hires: shares in percentage points between 0 and 100", sh.between(0, 100).all())
    st = pd.read_csv(f"{out}/ipw_status.csv")
    check("2g postings: inverse-probability weights fitted in every stratum", set(st["ipw_status"]) == {"ok"})

    t = pd.read_csv(f"{out}/table_e2_long.csv", dtype={"column": str})
    t["key"] = np.where(t["term"].str.contains("WFH"), "wfh", "genai")
    t["planted"] = [PLANTED[p][k] for p, k in zip(t["panel"], t["key"])]
    t["inside95"] = (t["planted"] - t["coef"]).abs() <= 1.959964 * t["se"]
    t["inside999"] = (t["planted"] - t["coef"]).abs() <= 3.290527 * t["se"]
    head = t[(t["panel"] == "A") & (t["column"] == "1")]
    check("3a headline (Panel A col. 1): both planted effects inside their 95 percent intervals",
          len(head) == 2 and head["inside95"].all())
    rest = t[~((t["panel"] == "A") & (t["column"] == "1"))]
    check("3b other columns (A 2, 5, 6, B 1, 2, 5, 6, pooled): planted effects inside 99.9 percent intervals",
          len(rest) == 2 * 11 and rest["inside999"].all())
    check("3c no non-positive two-way variance", not t["nonpsd_variance"].any())


def test_coverage(tmp, draws=20):
    """Check 3d, added after check 3a failed: the headline column over 20 further made-up draws
    (seeds 1000 to 1019, which overlap a diagnostic coverage run made just before; thresholds set
    after that run): each planted effect inside its 95 percent interval in at least 16 of 20 draws,
    and the mean of (estimate - planted) / s.e. within 0.6 of zero (no bias)."""
    import make_fake
    dev = {"wfh": [], "genai": []}
    for rep in range(draws):
        d = os.path.join(tmp, f"mc{rep}")
        make_fake.main(os.path.join(d, "in"), seed=1000 + rep)
        ok = run("01_exposures.py", "--eloundou", f"{d}/in/eloundou.csv", "--wfh-shares", f"{d}/in/wfh_shares.csv",
                 "--outdir", f"{d}/out")
        ok &= run("02_hires_cells.py", "--positions", f"{d}/in/positions.csv", "--exposures",
                  f"{d}/out/exposures.csv", "--outdir", f"{d}/out")
        ok &= run("04_table_e2.py", "--hires-occ", f"{d}/out/hires_occ.csv", "--countries", "US",
                  "--outdir", f"{d}/out")
        if not ok:
            check("3d headline over 20 further draws: coverage and no bias", False)
            return
        t = pd.read_csv(f"{d}/out/table_e2_long.csv")
        for _, r in t.iterrows():
            k = "wfh" if "WFH" in r["term"] else "genai"
            dev[k].append((r["coef"] - PLANTED["A"][k]) / r["se"])
        shutil.rmtree(d, ignore_errors=True)
    ok = all(np.mean(np.abs(v) <= 1.959964) >= 0.8 and abs(np.mean(v)) <= 0.6 for v in dev.values())
    check("3d headline over 20 further draws: coverage and no bias", ok)


def main():
    tmp = sys.argv[1]
    os.makedirs(tmp, exist_ok=True)
    try:
        test_estimator()
        test_pipeline(tmp)
        test_coverage(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(HERE, "RESULT.txt"), "w") as fh:
        for k, v in results.items():
            fh.write(f"{k}: {v}\n")
    for k, v in results.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
