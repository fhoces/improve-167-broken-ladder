"""Write tiny MADE-UP input files in the layout the code expects, with planted effects.

Nothing here is data. Every file starts with the line "MADE UP, FOR EXECUTION ONLY".
Planted effects are read from PLANTED by run_test.py; they are never printed or saved
elsewhere. Seed fixed before the first run: 20261210.
"""
import os
import sys

import numpy as np
import pandas as pd

SEED = 20261210
HEAD = "MADE UP, FOR EXECUTION ONLY\n"
PLANTED = {"A": {"wfh": -1.5, "genai": -0.4}, "B": {"wfh": -1.2, "genai": 0.3}}
GROUPS = ["11", "13", "15", "17", "19", "27", "29", "31", "41", "43", "47", "51"]
STATES = {"US": 24, "UK": 10}
FIRMS = 150


def write(df, path):
    with open(path, "w") as fh:
        fh.write(HEAD)
        df.to_csv(fh, index=False)


def main(outdir, seed=SEED):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    inc = [f"{g}-{m}0{k}1" for g in GROUPS for m in (1, 2) for k in (1, 2)]      # 48 included
    excl = ["25-1011", "25-1021", "25-2011", "25-2021"]                           # excluded group
    catch = ["13-1199", "51-9199"]                                                # no Eloundou value
    u = rng.normal(size=len(inc) + len(excl))
    v = rng.normal(size=len(inc) + len(excl))
    genai = 0.5 + 0.15 * u
    wfh = np.clip(0.3 + 0.12 * (0.8 * u + 0.6 * v), 0.01, 0.95)
    occ_all = inc + excl
    el = pd.DataFrame({"O*NET-SOC Code": [c + ".00" for c in occ_all], "dv_rating_beta": genai})
    extra = el.iloc[:5].copy()                      # second 8-digit code under the same 6-digit code
    extra["O*NET-SOC Code"] = extra["O*NET-SOC Code"].str.replace(".00", ".01", regex=False)
    extra["dv_rating_beta"] = extra["dv_rating_beta"].to_numpy()  # same value: the mean is unchanged
    write(pd.concat([el, extra]), os.path.join(outdir, "eloundou.csv"))
    wf = pd.DataFrame({"onet6": occ_all + catch, "wfh_share": list(wfh) + [0.3, 0.1]})
    write(wf, os.path.join(outdir, "wfh_shares.csv"))

    zi = pd.DataFrame({"onet6": occ_all, "g": genai, "w": wfh}).iloc[:len(inc)]
    zw = ((zi["w"] - zi["w"].mean()) / zi["w"].std(ddof=1)).to_numpy()
    zg = ((zi["g"] - zi["g"].mean()) / zi["g"].std(ddof=1)).to_numpy()
    zw = np.concatenate([zw, np.zeros(len(excl) + len(catch))])
    zg = np.concatenate([zg, np.zeros(len(excl) + len(catch))])
    occs = occ_all + catch
    wfh_all = np.concatenate([wfh, [0.3, 0.1]])

    months = pd.period_range("2017-01", "2025-12", freq="M")
    pos, posts = [], []
    uid = 0
    for cty, ns in STATES.items():
        states = [f"{cty}{s:02d}" for s in range(ns)]
        firms = np.array([f"{cty}F{f:03d}" for f in range(FIRMS)])
        occ_eff = rng.normal(0, 0.05, len(occs))
        sm_eff = rng.normal(0, 0.03, (ns, len(months)))
        st_eff = rng.normal(0, 0.03, ns)
        S, O, M = np.meshgrid(np.arange(ns), np.arange(len(occs)), np.arange(len(months)), indexing="ij")
        S, O, M = S.ravel(), O.ravel(), M.ravel()
        post = np.array([m.year >= 2023 for m in months])[M]
        for kind in ("A", "B"):
            n = rng.poisson(2.5, size=len(S))
            s, o, m, pst = (np.repeat(x, n) for x in (S, O, M, post))
            pl = PLANTED[kind]
            base = 0.6 if kind == "A" else 0.5
            p = base + occ_eff[o] + st_eff[s] + sm_eff[s, m] + pst * (pl["wfh"] * zw[o] + pl["genai"] * zg[o]) / 100
            hit = rng.random(len(s)) < np.clip(p, 0.02, 0.98)
            day = rng.integers(1, 28, len(s))
            date = [f"{months[mm].year}-{months[mm].month:02d}-{dd:02d}" for mm, dd in zip(m, day)]
            fid = firms[rng.integers(0, FIRMS, len(s))]
            if kind == "A":
                sen = np.where(hit, rng.integers(1, 3, len(s)), rng.integers(3, 8, len(s)))
                ids = np.arange(uid, uid + len(s))
                uid += len(s)
                d = pd.DataFrame({"user_id": [f"u{i}" for i in ids], "firm_id": fid, "country": cty,
                                  "state": np.array(states)[s], "onet_code": [occs[k] + ".00" for k in o],
                                  "startdate": date, "seniority": sen,
                                  "weight": np.round(rng.uniform(0.5, 2.0, len(s)), 3)})
                dup = d.sample(frac=0.05, random_state=seed % (2**32)).copy()   # later position at the same firm
                dup["startdate"] = (pd.to_datetime(dup["startdate"]) + pd.Timedelta(days=200)).dt.strftime("%Y-%m-%d")
                dup["seniority"] = rng.integers(3, 8, len(dup))
                pos += [d, dup]
            else:
                loglen = rng.normal(7.5, 0.5, len(s))
                rep = rng.random(len(s)) < np.clip(0.45 * np.exp(0.4 * (loglen - 7.5)), 0.01, 0.95)
                yrs = np.where(hit, rng.integers(0, 4, len(s)), rng.integers(4, 11, len(s))).astype(float)
                yrs[~rep] = np.nan
                posts.append(pd.DataFrame({
                    "employer": fid, "country": cty, "state": np.array(states)[s],
                    "onet_code": [occs[k] + ".00" for k in o], "posted_date": date,
                    "source": rng.choice(["s1", "s2", "s3", "s4"], len(s)),
                    "text_length": np.round(np.exp(loglen)).astype(int), "min_years_exp": yrs,
                    "wfh_flag": (rng.random(len(s)) < wfh_all[o]).astype(int)}))
    write(pd.concat(pos), os.path.join(outdir, "positions.csv"))
    write(pd.concat(posts), os.path.join(outdir, "postings.csv"))


if __name__ == "__main__":
    main(sys.argv[1])
