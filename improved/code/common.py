"""Shared pieces for the Table E.2 code of Lambert and Schindler (2026), CEP DP 2193.

Written from the paper (no code of the authors is public). Paper lines refer to the
text of CEP DP 2193 as saved in the census (database/text/167/1.txt).

Contents:
- read_table: CSV loader that skips a first line starting with "MADE UP" (test files only).
- occupation helpers: 6-digit, 3-digit and 2-digit codes from an O*NET-SOC code.
- drop_singletons: iterative removal of observations alone in any fixed-effect group
  ("after singleton-FE/NA filtering", line 3408).
- demean: weighted alternating projections over any number of fixed-effect sets.
- fe_wls: weighted OLS with absorbed fixed effects, two-way clustered variance,
  partial F (t squared), VIF and condition number by equations F.5 to F.9 (lines 4140 to 4185).
- fe_poisson: Poisson regression with absorbed fixed effects (IRLS), for the
  inverse-probability weights of Appendix C.2 (lines 2539 to 2556).
"""
import numpy as np
import pandas as pd

EXCLUDED_2DIGIT = {"21", "25", "33", "45", "55"}  # line 448
PRE_YEARS = (2017, 2018, 2019)                     # Table 1 note, line 1433
POST_YEARS = (2023, 2024, 2025)                    # Table 1 note, line 1433
POST_START = 2023                                  # Post_t = 1{year(t) >= 2023}, line 530


def read_table(path, **kw):
    """Read a CSV; skip a first line that starts with 'MADE UP' (made-up test files)."""
    with open(path, "r", encoding="utf-8") as fh:
        first = fh.readline()
    skip = 1 if first.startswith("MADE UP") else 0
    return pd.read_csv(path, skiprows=skip, **kw)


def onet6(code):
    """'15-1252.00' -> '15-1252' (6-digit SOC part of an O*NET-SOC code)."""
    return pd.Series(code, dtype="string").str.slice(0, 7)


def occ3(code6):
    """'15-1252' -> '15-1' (3-digit group: major group plus minor-group digit)."""
    return pd.Series(code6, dtype="string").str.slice(0, 4)


def occ2(code6):
    """'15-1252' -> '15' (2-digit major group)."""
    return pd.Series(code6, dtype="string").str.slice(0, 2)


def codes(*cols):
    """Integer codes for the combination of one or more columns."""
    if len(cols) == 1:
        return pd.factorize(pd.Series(cols[0]).astype("string"), sort=False)[0]
    df = pd.DataFrame({i: pd.Series(c).astype("string").values for i, c in enumerate(cols)})
    return df.groupby(list(df.columns), sort=False).ngroup().to_numpy()


def drop_singletons(fe_list, mask=None, max_iter=100):
    """Boolean mask of observations kept after iteratively dropping FE singletons."""
    n = len(fe_list[0])
    keep = np.ones(n, dtype=bool) if mask is None else mask.copy()
    for _ in range(max_iter):
        changed = False
        for g in fe_list:
            cnt = np.bincount(g[keep], minlength=g.max() + 1)
            bad = keep & (cnt[g] <= 1)
            if bad.any():
                keep &= ~bad
                changed = True
        if not changed:
            break
    return keep


def demean(M, fe_list, w, tol=1e-10, max_iter=10000):
    """Weighted alternating projections: residual of each column of M on all FE sets.

    Equal to [I - A (A'WA)^-1 A'W] M with A the FE dummies (equation F.5) at convergence.
    """
    M = np.array(M, dtype=float, copy=True)
    if M.ndim == 1:
        M = M[:, None]
    sw = [np.bincount(g, weights=w) for g in fe_list]
    for _ in range(max_iter):
        delta = 0.0
        for g, s in zip(fe_list, sw):
            for j in range(M.shape[1]):
                m = np.bincount(g, weights=w * M[:, j]) / s
                M[:, j] -= m[g]
                delta = max(delta, np.abs(m).max())
        if delta < tol:
            break
    return M


def _meat(Xw_e, g):
    """Sum over clusters of the outer product of the cluster score sums."""
    k = Xw_e.shape[1]
    S = np.zeros((g.max() + 1, k))
    for j in range(k):
        S[:, j] = np.bincount(g, weights=Xw_e[:, j], minlength=g.max() + 1)
    return S.T @ S


def fe_wls(y, X, fe_list, w, clusters, ssc="min", names=None, tol=1e-10):
    """Weighted OLS of y on X with absorbed fixed effects and clustered variance.

    clusters: list of one or two integer code arrays. With two (a, b) the variance is
    V_a + V_b - V_ab (Cameron, Gelbach and Miller), V_ab clustered on the a-by-b pairs.
    ssc: 'min'  -> each part times G/(G-1) * (N-1)/(N-K), G the smaller cluster count,
                   K the number of slope coefficients (fixed effects nested in the clusters
                   are not counted);
         'none' -> no small-sample correction.
    Returns a dict with coef, se, vcov, n, partial_F, vif, cn, and a flag if the
    two-way variance has a non-positive diagonal (reported, not repaired).
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    w = np.asarray(w, dtype=float)
    Z = demean(np.column_stack([y, X]), fe_list, w, tol=tol)
    yt, Xt = Z[:, 0], Z[:, 1:]
    H = Xt.T @ (w[:, None] * Xt)               # equation F.6
    B = np.linalg.inv(H)
    beta = B @ (Xt.T @ (w * yt))
    e = yt - Xt @ beta
    n, k = Xt.shape
    Xw_e = Xt * (w * e)[:, None]

    if len(clusters) == 1:
        parts = [(1.0, clusters[0])]
    else:
        a, b = clusters
        ab = codes(a, b)
        parts = [(1.0, a), (1.0, b), (-1.0, ab)]
    G = min(len(np.unique(c)) for c in clusters)
    c = (G / (G - 1.0)) * ((n - 1.0) / (n - k)) if ssc == "min" else 1.0
    V = np.zeros((k, k))
    for sign, g in parts:
        V += sign * c * (B @ _meat(Xw_e, g) @ B)
    d = np.diag(V)
    nonpsd = bool((d <= 0).any())
    se = np.where(d > 0, np.sqrt(np.clip(d, 0, None)), np.nan)

    S = np.diag(1.0 / np.sqrt(np.diag(H)))
    R = S @ H @ S                                # equation F.7
    vif = np.diag(np.linalg.inv(R)) if k > 1 else np.array([1.0])   # equation F.8
    ev = np.linalg.eigvalsh(R)
    cn = float(np.sqrt(ev.max() / ev.min())) if k > 1 else 1.0      # equation F.9
    names = names or [f"x{j}" for j in range(k)]
    return {
        "names": names, "coef": beta, "se": se, "vcov": V, "n": n,
        "partial_F": (beta / se) ** 2, "vif": vif, "cn": cn,
        "n_clusters": [len(np.unique(c_)) for c_ in clusters], "nonpsd": nonpsd,
    }


def fe_poisson(y, X, fe_list, w=None, tol=1e-8, max_iter=200):
    """Poisson pseudo-maximum likelihood with absorbed fixed effects, by IRLS.

    Observations in an FE group whose outcome sums to zero are dropped first (their
    predicted mean is zero; they carry no information). Returns (keep_mask, beta, mu)
    with mu the fitted mean for kept observations.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n = len(y)
    w0 = np.ones(n) if w is None else np.asarray(w, dtype=float)
    keep = np.ones(n, dtype=bool)
    for _ in range(100):
        changed = False
        for g in fe_list:
            s = np.bincount(g[keep], weights=y[keep], minlength=g.max() + 1)
            bad = keep & (s[g] <= 0)
            if bad.any():
                keep &= ~bad
                changed = True
        if not changed:
            break
    yk, Xk, wk = y[keep], X[keep], w0[keep]
    fk = [pd.factorize(g[keep])[0] for g in fe_list]
    mu = (yk + yk.mean()) / 2.0
    eta = np.log(mu)
    beta = np.zeros(Xk.shape[1])
    dev_old = np.inf
    for _ in range(max_iter):
        z = eta + (yk - mu) / mu
        ww = wk * mu
        Zt = demean(np.column_stack([z, Xk]), fk, ww, tol=1e-12)
        zt, Xt = Zt[:, 0], Zt[:, 1:]
        beta = np.linalg.solve(Xt.T @ (ww[:, None] * Xt), Xt.T @ (ww * zt))
        resid = zt - Xt @ beta
        eta = z - resid
        mu = np.exp(eta)
        pos = yk > 0
        dev = 2.0 * np.sum(wk * (np.where(pos, yk * np.log(np.where(pos, yk, 1.0) / mu), 0.0) - (yk - mu)))
        if abs(dev - dev_old) / max(abs(dev), 1.0) < tol:
            break
        dev_old = dev
    mu_full = np.full(n, np.nan)
    mu_full[keep] = mu
    return keep, beta, mu_full


def shift_share(cells_j, unit_cols, exposures):
    """Z_nb = sum_j s_pre_nb,j Z_j with s the unit's 2017-2019 6-digit mix (line 550)."""
    pre = cells_j[cells_j["year"].isin(PRE_YEARS)]
    mix = pre.groupby(unit_cols + ["onet6"], as_index=False)["n_w"].sum()
    mix["s"] = mix["n_w"] / mix.groupby(unit_cols)["n_w"].transform("sum")
    mix = mix.merge(exposures[["onet6", "z_wfh", "z_genai"]], on="onet6", how="inner")
    mix["z_wfh"] *= mix["s"]
    mix["z_genai"] *= mix["s"]
    return mix.groupby(unit_cols, as_index=False)[["z_wfh", "z_genai"]].sum()
