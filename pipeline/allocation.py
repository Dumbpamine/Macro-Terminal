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
     Obligasi (aset dengan carry_tenor): drift = carry point-in-time (yield Treasury di tenor aset) + premi historis
     di atas carry yang di-shrink James-Stein ke nol; regresi likuiditas memakai return di atas carry.
  7. Rating per aset: Sharpe ex-ante = (expected return kondisional − yield kas) / volatilitas 3 tahun, dipetakan ke
     skala AAA…C (lihat RATINGS).

Pilihan fleksibel: estimasi per aset per tanggal (langkah 1–3) tidak bergantung pada aset mana yang boleh dibeli, jadi
disimpan sebagai "engine" (build_engine/export_engine). Langkah 4–6 (simulate) dihitung ulang untuk subset aset, porsi
dasar, dan rating minimum pilihan pengguna. Dashboard menjalankan port JavaScript 1:1 dari simulate, sehingga hasil di
browser identik dengan pipeline (data dibulatkan sebelum simulasi, PRNG bootstrap sama).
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


def _fit(R4: pd.DataFrame, S: pd.DataFrame, i: int, classes: dict, C4: pd.DataFrame | None = None) -> dict:
    """Estimasi per aset di posisi i (hanya target yang sudah terealisasi: j + H <= i).

    C4 (opsional): carry 4 minggu point-in-time per aset obligasi (yield Treasury di tenor aset / 13). Untuk aset ini
    regresi memakai return di atas carry, lalu drift = carry sekarang + rata-rata kelebihan (di-shrink ke nol). Expected
    return obligasi jadi ikut naik-turun dengan level suku bunga, bukan hanya rata-rata historis."""
    lo = max(0, i - WIN)
    hi = i - H + 1
    res = {}
    sh_cls: dict[str, list] = {}
    for a in R4.columns:
        y = R4[a].iloc[lo:hi]
        x = S.iloc[lo:hi]
        has_c = C4 is not None and a in C4 and not np.isnan(C4[a].iloc[i])
        if has_c:
            y = y - C4[a].iloc[lo:hi]
        m = y.notna() & x.notna().all(axis=1)
        if m.sum() < MIN_TRAIN:
            continue
        yv, xv = y[m].values, x[m].values
        X = np.column_stack([np.ones(len(yv)), xv])
        b, t = _ols_nw(yv, X)
        sd = float(np.std(yv))
        res[a] = {"a": b[0], "b": b[1:], "t": t[1:], "t_a": t[0], "sd4": sd, "n": int(m.sum()),
                  "mean": float(np.mean(yv)), "carry": float(C4[a].iloc[i]) if has_c else None}
        if not has_c:
            sh_cls.setdefault(_group(classes[a]), []).append(np.mean(yv) / sd if sd > 0 else 0.0)
    prior = {g: float(np.mean(v)) for g, v in sh_cls.items()}
    for a, r in res.items():
        w = r["n"] / (r["n"] + 260.0)                       # makin panjang histori, makin percaya drift sendiri
        sh = r["mean"] / r["sd4"] if r["sd4"] > 0 else 0.0
        if r["carry"] is not None:
            # carry + premi di atas carry, di-shrink James-Stein ke 0: selisih realisasi vs carry sebagian besar
            # adalah perubahan yield satu arah di sampel (mis. 2022), bukan premi yang bisa diharapkan berulang
            r["drift"] = r["carry"] + r["mean"] * float(np.clip(1 - 1 / max(r["t_a"] ** 2, 1e-9), 0, 1))
        else:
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


COV_WIN = 156    # minggu untuk kovarians & volatilitas
# Rating = Sharpe ex-ante: (expected return kondisional − yield kas) / volatilitas, per tahun (Sharpe 1994),
# dipetakan ke skala ala rating kredit. "B" ke atas = diperkirakan mengalahkan kas.
RATINGS = (("AAA", 0.50), ("AA", 0.40), ("A", 0.30), ("BBB", 0.20), ("BB", 0.10), ("B", 0.0),
           ("CCC", -0.10), ("CC", -0.20), ("C", None))


def rating(sr: float | None) -> str | None:
    if sr is None or not np.isfinite(sr):
        return None
    for g, th in RATINGS:
        if th is None or sr >= th:
            return g
    return None


def _cov(rw: np.ndarray, i: int, cols: list[int]) -> np.ndarray:
    """rw: N×T log return mingguan. Kovarians tahunan 157 minggu terakhir, korelasi di-shrink 50% ke nol."""
    X = np.nan_to_num(rw[cols, max(0, i - COV_WIN):i + 1])
    C = np.atleast_2d(np.cov(X)) * 52
    return 0.5 * C + 0.5 * np.diag(np.diag(C))


def _vol(rw: np.ndarray, i: int, cols: list[int]) -> np.ndarray:
    """Volatilitas tahunan 156 minggu terakhir (NaN dilewati, minimal 26 data)."""
    X = rw[cols, max(0, i - COV_WIN + 1):i + 1]
    out = np.full(len(cols), np.nan)
    for k in range(len(cols)):
        v = X[k][~np.isnan(X[k])]
        if len(v) >= 26:
            out[k] = v.std(ddof=1) * np.sqrt(52)
    return out


def _r4(rw: np.ndarray) -> np.ndarray:
    """Return 4 minggu ke depan dari t (NaN kalau ada minggu yang kosong)."""
    R4 = np.full(rw.shape, np.nan)
    for t in range(rw.shape[1] - H):
        R4[:, t] = rw[:, t + 1:t + H + 1].sum(1)
    return R4


def _mulberry32(seed: int):
    """PRNG kecil yang identik dengan versi JavaScript di dashboard (supaya bootstrap bisa direproduksi di browser)."""
    M = 0xFFFFFFFF
    st = [seed & M]

    def nxt() -> float:
        st[0] = (st[0] + 0x6D2B79F5) & M
        a = st[0]
        t = ((a ^ (a >> 15)) * (a | 1)) & M
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & M)) & M) ^ t
        return ((t ^ (t >> 14)) & M) / 4294967296
    return nxt


def _stats(r: np.ndarray, rf: np.ndarray) -> dict:
    if len(r) < 10:
        return {}
    ex = r - rf
    eq = np.exp(np.cumsum(np.log1p(r)))
    yrs = len(r) / 52
    sd = ex.std(ddof=1)
    return {"cagr": round(float(eq[-1] ** (1 / yrs) - 1) * 100, 2),
            "vol": round(float(r.std(ddof=1) * np.sqrt(52)) * 100, 2),
            "sharpe": round(float(ex.mean() / sd * np.sqrt(52)), 2) if sd > 0 else None,
            "maxdd": round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 2)}


def _sharpe_boot(a: np.ndarray, b: np.ndarray, rf: np.ndarray, block: int = 13, reps: int = 1000) -> float | None:
    """P(Sharpe a > Sharpe b) via block bootstrap berpasangan (Künsch 1989)."""
    n = len(a)
    if n < 3 * block:
        return None
    ea, eb = a - rf, b - rf
    rnd = _mulberry32(0)
    nb = -(-n // block)
    win = 0
    for _ in range(reps):
        st = [int(rnd() * (n - block + 1)) for _ in range(nb)]
        idx = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        xa, xb = ea[idx], eb[idx]
        win += (xa.mean() / xa.std()) > (xb.mean() / xb.std())
    return round(win / reps, 3)


def _sig(x: float, d: int = 6) -> float:
    return float(f"{x:.{d}g}")


# ------------------------------------------------------------------ engine (bagian yang tidak bergantung pada pilihan aset)
def build_engine(closes: dict[str, pd.Series], meta: dict[str, dict], Z: pd.DataFrame, rf_daily: pd.Series | None,
                 carry: pd.DataFrame | None = None) -> dict:
    """Semua estimasi per aset per tanggal rebalance. Pilihan aset/kelas, porsi dasar, dan filter rating dihitung
    belakangan (di simulate, dan identik di browser) dari engine ini."""
    px = pd.DataFrame(closes).sort_index()
    pw = px.resample("W-FRI").last()
    Rw = np.log(pw).diff()
    T = len(pw)
    S = gli_pit(Z, pw.index)
    first = next((i for i in range(T) if S.iloc[:i + 1].dropna().shape[0] >= MIN_TRAIN + H), None)
    # keputusan hari ini memakai data likuiditas terbaru (tanpa jeda); baris ini tidak pernah dipakai di backtest
    S.iloc[T - 1] = gli_pit(Z, pd.DatetimeIndex([pw.index[T - 1] + pd.Timedelta(days=LAG_DAYS)])).iloc[0].values
    rf = (rf_daily.resample("W-FRI").last().reindex(pw.index).ffill() / 100 / 52) if rf_daily is not None else pd.Series(0.0, index=pw.index)
    rf = rf.fillna(0.0)
    ids = list(px.columns)
    classes = {a: meta[a]["class"] for a in ids}
    R4 = sum(Rw.shift(-k) for k in range(1, H + 1))
    C4 = None
    if carry is not None and not carry.empty:
        cw = carry.sort_index().resample("W-FRI").last().reindex(pw.index).ffill(limit=2)
        C4 = np.log1p(cw / 100) * H / 52                  # yield % per tahun -> log return 4 minggu
        C4 = C4[[c for c in C4.columns if c in ids]]
    fit_idx = (list(range(first, T - 1, H)) if first is not None else []) + [T - 1]
    fits = np.full((len(fit_idx), len(ids), 3), np.nan)
    fit_now = {}
    for r, i in enumerate(fit_idx):
        f = _fit(R4, S, i, classes, C4)
        for k, a in enumerate(ids):
            if a in f:
                fits[r, k] = [_sig(f[a]["drift"]), _sig(f[a]["b_js"][0]), _sig(f[a]["b_js"][1])]
        if i == T - 1:
            fit_now = f
    return {"dates": pw.index, "ids": ids, "names": [meta[a]["name"] for a in ids], "classes": [classes[a] for a in ids],
            "rw": np.round(Rw.values.T * 1e5) / 1e5,          # presisi 0,1 bp, sama persis dengan data di browser
            "s": np.round(S.values, 4), "rf": np.round(rf.values, 9), "first": first, "fit_idx": fit_idx, "fits": fits,
            "fit_now": fit_now, "R4": R4, "S": S}


def export_engine(E: dict, params: dict) -> dict:
    def ints(row):
        return [None if np.isnan(v) else int(round(v * 1e5)) for v in row]
    return {"v": 1, "as_of": str(E["dates"][-1].date()), "dates": [str(d.date()) for d in E["dates"]],
            "ids": E["ids"], "names": E["names"], "classes": E["classes"],
            "rw": [ints(r) for r in E["rw"]], "rw_scale": 100000,
            "s": [None if np.isnan(r).any() else [float(r[0]), float(r[1])] for r in E["s"]],
            "rf": [float(x) for x in E["rf"]], "first": E["first"], "fit_idx": E["fit_idx"],
            "fits": [[None if np.isnan(f[0]) else [float(f[0]), float(f[1]), float(f[2])] for f in F] for F in E["fits"]],
            "params": {**params, "horizon_w": H, "win": WIN, "min_train": MIN_TRAIN, "cov_win": COV_WIN},
            "ratings": [[g, th] for g, th in RATINGS]}


def sr_at(E: dict, i: int, cols: list[int], use_liq: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mu4, vol tahunan, Sharpe ex-ante) untuk aset `cols` di tanggal fit i."""
    F = E["fits"][E["fit_idx"].index(i)]
    x = E["s"][i]
    liq = use_liq and not np.isnan(x).any()
    mu4 = F[cols, 0] + (F[cols, 1:] @ x if liq else 0.0)
    vol = _vol(E["rw"], i, cols)
    return mu4, vol, (mu4 * 13 - E["rf"][i] * 52) / vol


# ------------------------------------------------------------------ simulasi (bergantung pada pilihan aset; dicerminkan 1:1 di browser)
def simulate(E: dict, sel: set | None = None, base: float = 0.7, cap: float = 0.25, gross: float = 1.0,
             cost_bp: float = 10.0, min_sr: float | None = None) -> dict:
    ids, rw, S, rf = E["ids"], E["rw"], E["s"], E["rf"]
    T = rw.shape[1]
    use = [k for k, a in enumerate(ids) if sel is None or a in sel]
    R4 = _r4(rw)
    fpos = {i: r for r, i in enumerate(E["fit_idx"])}

    def weights_at(i: int, use_liq: bool) -> tuple[dict, dict]:
        F = E["fits"][fpos[i]]
        cols = [k for k in use if not np.isnan(F[k, 0]) and not np.isnan(rw[k, i])]
        info = {"exposure": 0.0}
        if not cols:
            return {}, info
        x = S[i]
        liq = use_liq and not np.isnan(x).any()
        mu4 = F[cols, 0] + (F[cols, 1:] @ x if liq else 0.0)
        if min_sr is not None:                              # filter rating walk-forward (rating di tanggal itu)
            sr = (mu4 * 13 - rf[i] * 52) / _vol(rw, i, cols)
            keep = [j for j in range(len(cols)) if sr[j] >= min_sr]
            cols, mu4 = [cols[j] for j in keep], mu4[keep]
            if not cols:
                return {}, info
        w = _optimize(mu4 * 13, _cov(rw, i, cols), 1.0, cap, 1.0)
        if w.sum() <= 1e-6:
            return {}, info
        w = w / w.sum()
        # --- besaran investasi: regresi return keranjang terhadap likuiditas
        lo, hi = max(0, i - WIN), i - H + 1
        yb = np.zeros(hi - lo)
        for k, wk in zip(cols, w):
            yb += np.nan_to_num(R4[k, lo:hi]) * wk
        xs = S[lo:hi]
        m = ~np.isnan(xs).any(1) & (~np.isnan(R4[cols, lo:hi])).any(0)
        exp_ = base
        if liq and m.sum() >= MIN_TRAIN:
            X = np.column_stack([np.ones(int(m.sum())), xs[m]])
            b, t = _ols_nw(yb[m], X)
            bj = b[1:] * np.clip(1 - 1 / np.maximum(t[1:] ** 2, 1e-9), 0, None)
            mu_now = b[0] + float(bj @ x)
            mu_avg = b[0] + float(bj @ xs[m].mean(0))
            exp_ = 0.0 if mu_avg <= 0 else float(np.clip(base * mu_now / mu_avg, 0.0, gross))
            info.update(mu_p=mu_now * 13, mu_p_avg=mu_avg * 13, b_p=b[1:] * 13, t_p=t[1:])
        info["exposure"] = exp_
        return {k: wk * exp_ for k, wk in zip(cols, w)}, info

    # ---------------- backtest walk-forward
    first = E["first"]
    rets = {k: np.full(T, np.nan) for k in ("liq", "static", "ew")}
    exp_hist, turn = [], {"liq": 0.0, "static": 0.0}
    if first is not None and use:
        cur = {"liq": {}, "static": {}}
        for i in range(first, T - 1):
            if (i - first) % H == 0:
                for k, ul in (("liq", True), ("static", False)):
                    w_new, _ = weights_at(i, ul)
                    tv = sum(abs(w_new.get(a, 0.0) - cur[k].get(a, 0.0)) for a in set(w_new) | set(cur[k]))
                    turn[k] += tv
                    cur[k] = w_new
                    rets[k][i + 1] = -tv * cost_bp / 1e4      # biaya dibebankan di minggu berikutnya
                exp_hist.append({"d": str(E["dates"][i].date()), "exp": round(sum(cur["liq"].values()), 3),
                                 "gli": None if np.isnan(S[i, 0]) else round(float(S[i, 0]), 2)})
            r_next = np.expm1(rw[:, i + 1])
            for k in ("liq", "static"):
                w = cur[k]
                pr = sum(wa * (0.0 if np.isnan(r_next[a]) else r_next[a]) for a, wa in w.items()) + (1 - sum(w.values())) * rf[i + 1]
                rets[k][i + 1] = (0.0 if np.isnan(rets[k][i + 1]) else rets[k][i + 1]) + pr
            av = [r_next[a] for a in use if not np.isnan(r_next[a])]
            rets["ew"][i + 1] = float(np.mean(av)) if av else 0.0
    ok = ~np.isnan(rets["liq"])
    bt = None
    if ok.sum() > 52:
        r = {k: v[ok] for k, v in rets.items()}
        rfo = rf[ok]
        dates = E["dates"][ok]
        yrs = ok.sum() / 52
        eq = {k: np.exp(np.cumsum(np.log1p(v))) for k, v in r.items()}
        step = max(1, len(dates) // 260)
        bt = {
            "start": str(dates[0].date()), "weeks": int(len(dates)),
            "liq": {**_stats(r["liq"], rfo), "turnover": round(float(turn["liq"] / yrs * 100), 0),
                    "avg_exp": round(float(np.mean([e["exp"] for e in exp_hist])) * 100, 1) if exp_hist else None},
            "static": {**_stats(r["static"], rfo), "turnover": round(float(turn["static"] / yrs * 100), 0)},
            "ew": _stats(r["ew"], rfo),
            "p_beats_static": _sharpe_boot(r["liq"], r["static"], rfo),
            "p_beats_ew": _sharpe_boot(r["liq"], r["ew"], rfo),
            "curve": [{"d": str(dates[j].date()), **{k: round(float(eq[k][j]), 4) for k in ("liq", "static", "ew")}}
                      for j in range(0, len(dates), step)],
            "exposure": exp_hist,
        }

    # ---------------- alokasi sekarang
    i_now = T - 1
    w_now, info = weights_at(i_now, True)
    w_st, _ = weights_at(i_now, False)
    cols = list(w_now)
    wv = np.array([w_now[k] for k in cols])
    port_vol = float(np.sqrt(wv @ _cov(rw, i_now, cols) @ wv)) * 100 if cols else 0.0
    mu_now = {}
    if cols:
        mu4, _, _ = sr_at(E, i_now, cols)
        mu_now = dict(zip(cols, mu4 * 13 * 100))
    inv = float(wv.sum()) if cols else 0.0
    rf_now = float(rf[-1]) * 52 * 100
    x = S[i_now]
    return {
        "w": {ids[k]: v for k, v in w_now.items()}, "w_static": {ids[k]: v for k, v in w_st.items()},
        "signal": {"gli": None if np.isnan(x[0]) else round(float(x[0]), 2), "mom": None if np.isnan(x[1]) else round(float(x[1]), 2)},
        "invested": round(inv, 4), "invested_static": round(float(sum(w_st.values())), 4), "cash": round(1 - inv, 4),
        "rf_ann": round(rf_now, 2),
        "exp_ret": round(float(sum(w_now[k] * mu_now[k] for k in cols) + (1 - inv) * rf_now), 2),
        "exp_vol": round(port_vol, 2),
        "sizing": {"base": base, "mu_p": None if info.get("mu_p") is None else round(float(info["mu_p"]) * 100, 2),
                   "mu_p_avg": None if info.get("mu_p_avg") is None else round(float(info["mu_p_avg"]) * 100, 2),
                   "beta_gli": None if info.get("b_p") is None else round(float(info["b_p"][0]) * 100, 2),
                   "t_gli": None if info.get("t_p") is None else round(float(info["t_p"][0]), 2),
                   "beta_mom": None if info.get("b_p") is None else round(float(info["b_p"][1]) * 100, 2),
                   "t_mom": None if info.get("t_p") is None else round(float(info["t_p"][1]), 2)},
        "backtest": bt,
    }


# ------------------------------------------------------------------ utama
def run(closes: dict[str, pd.Series], meta: dict[str, dict], Z: pd.DataFrame, rf_daily: pd.Series | None,
        base: float = 0.7, cap: float = 0.25, gross: float = 1.0, cost_bp: float = 10.0, carry: pd.DataFrame | None = None) -> dict:
    """closes: {id: harga harian}; meta: {id: {"name","class"}}; Z: faktor likuiditas ter-z (mingguan, tanda sudah searah).
    Hasil default = semua aset. Kunci "_engine" berisi data untuk menghitung ulang alokasi di browser (pilihan kelas aset,
    profil risiko, filter rating)."""
    E = build_engine(closes, meta, Z, rf_daily, carry)
    sim = simulate(E, None, base, cap, gross, cost_bp)
    ids, T = E["ids"], len(E["dates"])
    i_now = T - 1
    fit = E["fit_now"]
    R4, S = E["R4"], E["S"]
    x = S.iloc[i_now].values
    have = [k for k, a in enumerate(ids) if a in fit]
    _, vol, sr = sr_at(E, i_now, have) if have else (None, [], [])
    assets = []
    for j, k in enumerate(have):
        a = ids[k]
        f = fit[a]
        liq_part = float(f["b_js"] @ x) if not np.isnan(x).any() else 0.0
        mu4 = f["drift"] + liq_part
        y, s_ = R4[a].iloc[:i_now - H + 1], S["gli"].iloc[:i_now - H + 1]
        up, dn = y[s_ > 0.5].mean(), y[s_ < -0.5].mean()
        srj = None if not np.isfinite(sr[j]) else float(sr[j])
        assets.append({
            "id": a, "name": E["names"][k], "class": E["classes"][k],
            "w": round(float(sim["w"].get(a, 0.0)), 4), "w_static": round(float(sim["w_static"].get(a, 0.0)), 4),
            "mu_ann": round(mu4 * 13 * 100, 2), "mu_drift_ann": round(f["drift"] * 13 * 100, 2), "mu_liq_ann": round(liq_part * 13 * 100, 2),
            "vol_ann": None if np.isnan(vol[j]) else round(float(vol[j]) * 100, 1),
            "sr": None if srj is None else round(srj, 3), "rating": rating(srj),
            "beta_gli": round(float(f["b"][0]) * 100, 2), "t_gli": round(float(f["t"][0]), 2),
            "beta_mom": round(float(f["b"][1]) * 100, 2), "t_mom": round(float(f["t"][1]), 2),
            "ret_exp": None if pd.isna(up) else round(float(np.expm1(up)) * 100, 2),
            "ret_con": None if pd.isna(dn) else round(float(np.expm1(dn)) * 100, 2),
            "n": f["n"],
            "carry_ann": None if f.get("carry") is None else round(float(np.expm1(f["carry"] * 13)) * 100, 2),
        })
    params = {"base": base, "cap": cap, "gross": gross, "cost_bp": cost_bp, "horizon_w": H, "lag_days": LAG_DAYS}
    bt = sim["backtest"]
    if bt:
        bt["rule"] = (f"Rebalance tiap {H} minggu, porsi dasar {base:.0%}, maks {cap:.0%} per aset sebelum diskalakan, total maks {gross:.0%}, "
                      f"biaya {cost_bp:g} bp per turnover, kas mendapat yield T-bill 3 bulan. Return dalam mata uang kuotasi masing-masing aset.")
    return {
        "as_of": str(E["dates"][i_now].date()),
        **{k: sim[k] for k in ("signal", "invested", "invested_static", "cash", "rf_ann", "exp_ret", "exp_vol", "sizing")},
        "params": params,
        "ratings": [[g, th] for g, th in RATINGS],
        "assets": sorted(assets, key=lambda r: (-r["w"], -r["mu_ann"])),
        "backtest": bt,
        "_engine": export_engine(E, params),
    }
