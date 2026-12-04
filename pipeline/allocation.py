"""Alokasi aset berbasis aliran likuiditas: pilihan aset + besaran investasi vs kas.

Langkah (semuanya walk-forward: tiap tanggal hanya memakai data yang sudah terbit saat itu):
  1. Sinyal likuiditas point-in-time: Global Liquidity Index (PC1 dari faktor likuiditas ter-z) dengan
     bobot PCA yang di-fit ulang hanya dari data s/d tanggal itu, plus momentum 4 minggu.
     Sinyal diberi jeda ±1,5 minggu (data Rabu minggu lalu dipakai untuk keputusan Jumat).
  2. Sensitivitas tiap aset: regresi return 4 minggu ke depan terhadap level & momentum GLI
     (t-stat Newey-West, lag 4). Kemiringan di-shrink ala James-Stein: b · max(0, 1 − 1/t²).
     Drift (intercept) di-shrink ke rata-rata Sharpe kelas asetnya.
  3. Expected return sekarang = drift + b · sinyal likuiditas sekarang.
  4. Pilihan aset (komposisi): mean-variance long-only, max w'μ − w'Σw/2, 0 ≤ w ≤ cap, lalu dinormalisasi.
  5. Besaran investasi (porsi vs kas): return 4 minggu keranjang pilihan tadi diregresikan ke sinyal
     likuiditas (t-stat Newey-West, shrink James-Stein). Porsi = porsi dasar × E[return | likuiditas sekarang]
     / rata-rata E[return] historis, dibatasi 0..maks. Ini timing ala Moreira & Muir (2017): bobot ∝ expected
     return kondisional. Kalau bukti likuiditasnya lemah, porsi tetap di porsi dasar.
  6. Backtest: rebalance tiap 4 minggu, biaya transaksi per turnover, kas dapat yield T-bill 3 bulan.
     Pembanding: (a) metode yang sama tanpa sinyal likuiditas (porsi tetap = porsi dasar), (b) equal-weight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 4            # horizon (minggu) = periode rebalance
LAG_DAYS = 9     # Jumat t memakai data likuiditas Rabu <= t − 9 hari
MIN_TRAIN = 104  # minggu
WIN = 520        # jendela training maks (10 thn)


# ------------------------------------------------------------------ sinyal likuiditas point-in-time
def _pc1(Zt: pd.DataFrame) -> pd.Series | None:
    Zt = Zt.dropna(how="all").fillna(0.0)
    Zt = Zt.loc[:, Zt.std() > 0]
    if len(Zt) < 52 or Zt.shape[1] < 2:
        return None
    vals, vecs = np.linalg.eigh(np.cov(Zt.values.T))
    w = vecs[:, np.argmax(vals)]
    if w[0] < 0:
        w = -w
    w = w / np.abs(w).sum()
    g = Zt @ w
    sd = float(g.std()) or 1.0
    return g / sd


def gli_pit(Z: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Level & momentum 4 mgg GLI yang hanya memakai data s/d (tanggal − LAG_DAYS)."""
    Z = Z.sort_index()
    out = []
    for d in dates:
        cut = d - pd.Timedelta(days=LAG_DAYS)
        Zt = Z[Z.index <= cut].iloc[-WIN:]
        g = _pc1(Zt)
        if g is None or len(g) < 6:
            out.append((np.nan, np.nan))
            continue
        out.append((float(g.iloc[-1]), float(g.iloc[-1] - g.iloc[-5])))
    return pd.DataFrame(out, index=dates, columns=["gli", "mom"])


# ------------------------------------------------------------------ statistik
def _ols_nw(y: np.ndarray, X: np.ndarray, lag: int = H) -> tuple[np.ndarray, np.ndarray]:
    """OLS + standard error Newey-West (return 4 minggu saling tumpang tindih)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for l_ in range(1, lag + 1):
        w = 1 - l_ / (lag + 1)
        G = u[l_:].T @ u[:-l_]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 1e-18, None))
    return b, b / se


def _group(cls: str) -> str:
    return "idx" if cls.startswith("Indeks") else "fx" if cls == "Forex" else "cmd" if cls in ("Logam", "Komoditas") else cls


def _fit(R4: pd.DataFrame, S: pd.DataFrame, i: int, classes: dict) -> dict:
    """Estimasi per aset di posisi i (hanya target yang sudah terealisasi: j + H <= i)."""
    lo = max(0, i - WIN)
    hi = i - H + 1
    res = {}
    sh_cls: dict[str, list] = {}
    for a in R4.columns:
        y = R4[a].iloc[lo:hi]
        x = S.iloc[lo:hi]
        m = y.notna() & x.notna().all(axis=1)
        if m.sum() < MIN_TRAIN:
            continue
        yv, xv = y[m].values, x[m].values
        X = np.column_stack([np.ones(len(yv)), xv])
        b, t = _ols_nw(yv, X)
        sd = float(np.std(yv))
        res[a] = {"a": b[0], "b": b[1:], "t": t[1:], "t_a": t[0], "sd4": sd, "n": int(m.sum()),
                  "mean": float(np.mean(yv))}
        sh_cls.setdefault(_group(classes[a]), []).append(np.mean(yv) / sd if sd > 0 else 0.0)
    prior = {g: float(np.mean(v)) for g, v in sh_cls.items()}
    for a, r in res.items():
        w = r["n"] / (r["n"] + 260.0)                       # makin panjang histori, makin percaya drift sendiri
        sh = r["mean"] / r["sd4"] if r["sd4"] > 0 else 0.0
        r["drift"] = (w * sh + (1 - w) * prior.get(_group(classes[a]), 0.0)) * r["sd4"]
        r["b_js"] = r["b"] * np.clip(1 - 1 / np.maximum(r["t"] ** 2, 1e-9), 0, None)
    return res


def _optimize(mu: np.ndarray, cov: np.ndarray, kappa: float, cap: float, gross: float) -> np.ndarray:
    """max w'μ − w'Σw/(2κ) s.t. 0<=w<=cap, Σw<=gross. Projected gradient (n kecil)."""
    n = len(mu)
    if n == 0 or not np.any(mu > 0):
        return np.zeros(n)
    L = np.linalg.eigvalsh(cov).max() / kappa
    step = 1.0 / max(L, 1e-9)
    w = np.zeros(n)
    for _ in range(3000):
        g = mu - cov @ w / kappa
        w_new = _project(w + step * g, cap, gross)
        if np.abs(w_new - w).max() < 1e-7:
            w = w_new
            break
        w = w_new
    return w


def _project(v: np.ndarray, cap: float, gross: float) -> np.ndarray:
    """Proyeksi ke {0<=w<=cap, Σw<=gross}."""
    w = np.clip(v, 0, cap)
    if w.sum() <= gross:
        return w
    lo, hi = 0.0, float(v.max())
    for _ in range(60):
        th = (lo + hi) / 2
        if np.clip(v - th, 0, cap).sum() > gross:
            lo = th
        else:
            hi = th
    return np.clip(v - hi, 0, cap)


def _cov(Rw: pd.DataFrame, i: int, cols: list[str]) -> np.ndarray:
    X = Rw[cols].iloc[max(0, i - 156):i + 1].fillna(0.0).values
    C = np.cov(X.T) * 52
    D = np.diag(np.diag(C))
    return 0.5 * C + 0.5 * D                                # shrink korelasi 50% ke nol


def _stats(r: pd.Series, rf: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 10:
        return {}
    ex = r - rf.reindex(r.index).fillna(0.0)
    eq = np.exp(np.log1p(r).cumsum())
    yrs = len(r) / 52
    return {"cagr": round(float(eq.iloc[-1] ** (1 / yrs) - 1) * 100, 2),
            "vol": round(float(r.std() * np.sqrt(52)) * 100, 2),
            "sharpe": round(float(ex.mean() / ex.std() * np.sqrt(52)), 2) if ex.std() > 0 else None,
            "maxdd": round(float((eq / eq.cummax() - 1).min()) * 100, 2)}


def _sharpe_boot(a: pd.Series, b: pd.Series, rf: pd.Series, block: int = 13, reps: int = 1000) -> float | None:
    """P(Sharpe a > Sharpe b) via block bootstrap berpasangan."""
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 3 * block:
        return None
    ex = d.sub(rf.reindex(d.index).fillna(0.0), axis=0).values
    n = len(ex)
    rng = np.random.default_rng(0)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    s = ex[idx]                                              # reps × n × 2
    sh = s.mean(1) / s.std(1)
    return round(float((sh[:, 0] > sh[:, 1]).mean()), 3)


# ------------------------------------------------------------------ utama
def run(closes: dict[str, pd.Series], meta: dict[str, dict], Z: pd.DataFrame, rf_daily: pd.Series | None,
        base: float = 0.7, cap: float = 0.25, gross: float = 1.0, cost_bp: float = 10.0) -> dict:
    """closes: {id: harga harian}; meta: {id: {"name","class"}}; Z: faktor likuiditas ter-z (mingguan, tanda sudah searah)."""
    px = pd.DataFrame(closes).sort_index()
    pw = px.resample("W-FRI").last()
    Rw = np.log(pw).diff()
    R4 = sum(Rw.shift(-k) for k in range(1, H + 1))           # return 4 minggu ke depan dari t
    S = gli_pit(Z, pw.index)
    rf = (rf_daily.resample("W-FRI").last().reindex(pw.index).ffill() / 100 / 52) if rf_daily is not None else pd.Series(0.0, index=pw.index)
    rf = rf.fillna(0.0)
    classes = {a: meta[a]["class"] for a in px.columns}
    cols_all = list(px.columns)

    def weights_at(i: int, use_liq: bool) -> tuple[dict, dict, dict]:
        fit = _fit(R4, S, i, classes)
        cols = [a for a in cols_all if a in fit and pd.notna(Rw[a].iloc[i])]
        info = {"exposure": 0.0, "mu_p": None, "mu_p_avg": None, "b_p": None, "t_p": None}
        if not cols:
            return {}, fit, info
        x = S.iloc[i].values
        if np.isnan(x).any():
            use_liq = False
        mu4 = np.array([fit[a]["drift"] + (float(fit[a]["b_js"] @ x) if use_liq else 0.0) for a in cols])
        w = _optimize(mu4 * 13, _cov(Rw, i, cols), 1.0, cap, 1.0)
        if w.sum() <= 1e-6:
            return {}, fit, info
        w = w / w.sum()
        wd = dict(zip(cols, w))
        # --- besaran investasi: regresi return keranjang terhadap likuiditas
        lo, hi = max(0, i - WIN), i - H + 1
        yb = sum(R4[a].iloc[lo:hi].fillna(0.0) * wa for a, wa in wd.items())
        xs = S.iloc[lo:hi]
        m = xs.notna().all(axis=1) & R4[cols].iloc[lo:hi].notna().any(axis=1)
        exp_ = base
        if use_liq and m.sum() >= MIN_TRAIN:
            X = np.column_stack([np.ones(int(m.sum())), xs[m].values])
            b, t = _ols_nw(yb[m].values, X)
            bj = b[1:] * np.clip(1 - 1 / np.maximum(t[1:] ** 2, 1e-9), 0, None)
            mu_now = b[0] + float(bj @ x)
            mu_avg = b[0] + float(bj @ xs[m].values.mean(0))
            exp_ = 0.0 if mu_avg <= 0 else float(np.clip(base * mu_now / mu_avg, 0.0, gross))
            info.update(mu_p=mu_now * 13, mu_p_avg=mu_avg * 13, b_p=b[1:] * 13, t_p=t[1:], bj_p=bj * 13)
        info["exposure"] = exp_
        return {a: wa * exp_ for a, wa in wd.items()}, fit, info

    # ---------------- backtest walk-forward
    first = next((i for i in range(len(pw)) if S.iloc[:i + 1].dropna().shape[0] >= MIN_TRAIN + H), None)
    hist = {"liq": [], "static": [], "ew": []}
    exp_hist, turn = [], {"liq": 0.0, "static": 0.0}
    rets = {k: pd.Series(np.nan, index=pw.index) for k in hist}
    if first is not None:
        cur = {"liq": {}, "static": {}}
        for i in range(first, len(pw) - 1):
            if (i - first) % H == 0:
                for k, ul in (("liq", True), ("static", False)):
                    w_new, _, _ = weights_at(i, ul)
                    keys = set(w_new) | set(cur[k])
                    tv = sum(abs(w_new.get(a, 0) - cur[k].get(a, 0)) for a in keys)
                    turn[k] += tv
                    cur[k] = w_new
                    rets[k].iloc[i + 1] = -tv * cost_bp / 1e4      # biaya dibebankan di minggu berikutnya
                exp_hist.append({"d": str(pw.index[i].date()), "exp": round(sum(cur["liq"].values()), 3),
                                 "gli": None if pd.isna(S["gli"].iloc[i]) else round(float(S["gli"].iloc[i]), 2)})
            r_next = np.expm1(Rw.iloc[i + 1])
            for k in ("liq", "static"):
                w = cur[k]
                pr = sum(w[a] * (r_next[a] if pd.notna(r_next[a]) else 0.0) for a in w) + (1 - sum(w.values())) * rf.iloc[i + 1]
                rets[k].iloc[i + 1] = (0.0 if pd.isna(rets[k].iloc[i + 1]) else rets[k].iloc[i + 1]) + pr
            avail = r_next.dropna()
            rets["ew"].iloc[i + 1] = float(avail.mean()) if len(avail) else 0.0
    yrs = max(1e-9, rets["liq"].notna().sum() / 52)
    bt = None
    if rets["liq"].notna().sum() > 52:
        eq = {k: np.exp(np.log1p(v.dropna()).cumsum()) for k, v in rets.items()}
        idx = eq["liq"].index
        step = max(1, len(idx) // 260)
        bt = {
            "start": str(idx[0].date()), "weeks": int(len(idx)),
            "liq": {**_stats(rets["liq"], rf), "turnover": round(turn["liq"] / yrs * 100, 0),
                    "avg_exp": round(float(np.mean([e["exp"] for e in exp_hist])) * 100, 1) if exp_hist else None},
            "static": {**_stats(rets["static"], rf), "turnover": round(turn["static"] / yrs * 100, 0)},
            "ew": _stats(rets["ew"], rf),
            "p_beats_static": _sharpe_boot(rets["liq"], rets["static"], rf),
            "p_beats_ew": _sharpe_boot(rets["liq"], rets["ew"], rf),
            "curve": [{"d": str(d.date()), "liq": round(float(eq["liq"].get(d, np.nan)), 4),
                       "static": round(float(eq["static"].get(d, np.nan)), 4), "ew": round(float(eq["ew"].get(d, np.nan)), 4)}
                      for d in idx[::step]],
            "exposure": exp_hist,
            "rule": (f"Rebalance tiap {H} minggu, porsi dasar {base:.0%}, maks {cap:.0%} per aset sebelum diskalakan, total maks {gross:.0%}, "
                     f"biaya {cost_bp:g} bp per turnover, kas mendapat yield T-bill 3 bulan. Return dalam mata uang kuotasi masing-masing aset."),
        }

    # ---------------- alokasi sekarang (pakai sinyal likuiditas terbaru)
    i_now = len(pw) - 1
    S_now = gli_pit(Z, pd.DatetimeIndex([pw.index[i_now] + pd.Timedelta(days=LAG_DAYS)]))   # data terbaru, tanpa jeda
    S.iloc[i_now] = S_now.iloc[0].values
    w_now, fit, info = weights_at(i_now, True)
    w_static, _, _ = weights_at(i_now, False)
    x = S.iloc[i_now].values
    cols = [a for a in w_now]
    cov = _cov(Rw, i_now, cols) if cols else np.zeros((0, 0))
    wv = np.array([w_now[a] for a in cols])
    assets = []
    for a in cols_all:
        f = fit.get(a)
        if not f:
            continue
        liq_part = float(f["b_js"] @ x) if not np.isnan(x).any() else 0.0
        mu4 = f["drift"] + liq_part
        y, s_ = R4[a].iloc[:i_now - H + 1], S["gli"].iloc[:i_now - H + 1]
        up, dn = y[s_ > 0.5].mean(), y[s_ < -0.5].mean()
        assets.append({
            "id": a, "name": meta[a]["name"], "class": meta[a]["class"],
            "w": round(float(w_now.get(a, 0.0)), 4), "w_static": round(float(w_static.get(a, 0.0)), 4),
            "mu_ann": round(mu4 * 13 * 100, 2), "mu_drift_ann": round(f["drift"] * 13 * 100, 2), "mu_liq_ann": round(liq_part * 13 * 100, 2),
            "vol_ann": round(float(Rw[a].iloc[-156:].std() * np.sqrt(52)) * 100, 1),
            "beta_gli": round(float(f["b"][0]) * 100, 2), "t_gli": round(float(f["t"][0]), 2),
            "beta_mom": round(float(f["b"][1]) * 100, 2), "t_mom": round(float(f["t"][1]), 2),
            "ret_exp": None if pd.isna(up) else round(float(np.expm1(up)) * 100, 2),
            "ret_con": None if pd.isna(dn) else round(float(np.expm1(dn)) * 100, 2),
            "n": f["n"],
        })
    port_mu = float(sum(w_now[a] * next(x_["mu_ann"] for x_ in assets if x_["id"] == a) for a in cols)) if cols else 0.0
    port_vol = float(np.sqrt(wv @ cov @ wv)) * 100 if len(wv) else 0.0
    rf_now = float(rf.iloc[-1]) * 52 * 100
    return {
        "as_of": str(pw.index[i_now].date()),
        "signal": {"gli": None if np.isnan(x[0]) else round(float(x[0]), 2), "mom": None if np.isnan(x[1]) else round(float(x[1]), 2)},
        "invested": round(float(wv.sum()), 4) if len(wv) else 0.0,
        "invested_static": round(float(sum(w_static.values())), 4),
        "cash": round(1 - float(wv.sum()), 4) if len(wv) else 1.0,
        "rf_ann": round(rf_now, 2),
        "exp_ret": round(port_mu + (1 - float(wv.sum() if len(wv) else 0)) * rf_now, 2),
        "exp_vol": round(port_vol, 2),
        "sizing": {"base": base, "mu_p": None if info.get("mu_p") is None else round(info["mu_p"] * 100, 2),
                   "mu_p_avg": None if info.get("mu_p_avg") is None else round(info["mu_p_avg"] * 100, 2),
                   "beta_gli": None if info.get("b_p") is None else round(float(info["b_p"][0]) * 100, 2),
                   "t_gli": None if info.get("t_p") is None else round(float(info["t_p"][0]), 2),
                   "beta_mom": None if info.get("b_p") is None else round(float(info["b_p"][1]) * 100, 2),
                   "t_mom": None if info.get("t_p") is None else round(float(info["t_p"][1]), 2)},
        "params": {"base": base, "cap": cap, "gross": gross, "cost_bp": cost_bp, "horizon_w": H, "lag_days": LAG_DAYS},
        "assets": sorted(assets, key=lambda r: (-r["w"], -r["mu_ann"])),
        "backtest": bt,
    }
