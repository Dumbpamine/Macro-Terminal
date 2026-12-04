"""Model inti Macro Terminal: Layer 1 (likuiditas), 2 (positioning), 4 (regime), 5 (forecast).

Layer 3 (narasi) menyusul di Fase 4.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")


def rolling_z(s: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    mp = min_periods or max(20, window // 3)
    m = s.rolling(window, min_periods=mp).mean()
    sd = s.rolling(window, min_periods=mp).std()
    return (s - m) / sd.replace(0, np.nan)


def _wk(s: pd.Series, how: str = "last") -> pd.Series:
    r = s.resample("W-WED")
    return r.last() if how == "last" else r.mean()


# =================================================================== LAYER 1
def liquidity(fred: dict[str, pd.Series], gcb: pd.Series | None = None) -> dict:
    """Net Fed Liquidity, Liquidity Impulse, dan Global Liquidity Index (bobot PCA)."""
    walcl = _wk(fred["WALCL"])
    tga = _wk(fred["WDTGAL"])
    rrp = _wk(fred["RRPONTSYD"], "mean").reindex(walcl.index).fillna(0) * 1000  # miliar -> juta
    nl = (walcl - tga - rrp).dropna()

    def wk_last(k):
        return _wk(fred[k]).reindex(nl.index).ffill() if k in fred else pd.Series(np.nan, index=nl.index)

    raw = pd.DataFrame(
        {
            "Net Fed liquidity (Δ13w)": nl.pct_change(13),
            "Dollar broad (Δ13w)": wk_last("DTWEXBGS").pct_change(13),
            "Real yield 10Y (Δ13w)": wk_last("DFII10").diff(13),
            "HY spread (Δ13w)": wk_last("BAMLH0A0HYM2").diff(13),
            "Funding stress (SOFR−IORB)": _wk(fred["SOFR"], "mean").reindex(nl.index)
            - _wk(fred["IORB"], "mean").reindex(nl.index).ffill()
            if "SOFR" in fred and "IORB" in fred
            else pd.Series(np.nan, index=nl.index),
        }
    )
    sign = [1, -1, -1, -1, -1]
    if gcb is not None and len(gcb) > 60:
        # neraca bank sentral utama dunia (Fed, ECB, BoJ, PBoC, BoE, SNB) dalam USD
        raw.insert(1, "Global CB assets USD (Δ13w)", gcb.reindex(nl.index, method="ffill").pct_change(13))
        sign.insert(1, 1)
    sign = pd.Series(sign, index=raw.columns)
    Z = raw.apply(lambda c: rolling_z(c, 156, 52)) * sign
    Zfit = Z.iloc[-520:].dropna(how="all").fillna(0.0)

    cov = np.cov(Zfit.values.T)
    vals, vecs = np.linalg.eigh(cov)
    w = vecs[:, np.argmax(vals)]
    if w[0] < 0:  # orientasi: Net Fed liquidity berbobot positif
        w = -w
    w = w / np.abs(w).sum()
    expl = float(vals.max() / vals.sum())

    gli_raw = Z.fillna(0.0) @ w
    scale = float(gli_raw.iloc[-520:].std()) or 1.0
    gli = gli_raw / scale
    li = rolling_z(nl.pct_change(13), 156, 52)
    mom = gli - gli.shift(4)

    g, m = float(gli.iloc[-1]), float(mom.iloc[-1])
    state = "Expanding" if g > 0.5 else "Contracting" if g < -0.5 else "Neutral"
    zl = Z.iloc[-1].fillna(0.0)
    factors = [
        {
            "name": k,
            "z": round(float(zl[k]), 2),
            "weight": round(float(w[i]), 3),
            "contrib": round(float(w[i] * zl[k] / scale), 3),
            "raw": None if pd.isna(raw[k].iloc[-1]) else round(float(raw[k].iloc[-1]), 5),
        }
        for i, k in enumerate(raw.columns)
    ]
    hist = pd.DataFrame({"nl": nl / 1e6, "gli": gli, "li": li}).iloc[-160:].dropna(subset=["nl"])
    return {
        "state": state,
        "gli": round(g, 2),
        "gli_mom4w": round(m, 2),
        "li": round(float(li.iloc[-1]), 2),
        "net_liq_tn": round(float(nl.iloc[-1]) / 1e6, 3),
        "net_liq_chg13w_pct": round(float(nl.pct_change(13).iloc[-1]) * 100, 2),
        "pc1_explained": round(expl, 2),
        "factors": factors,
        "as_of": str(nl.index[-1].date()),
        "history": [
            {"d": str(i.date()), "nl": round(r.nl, 3), "gli": None if pd.isna(r.gli) else round(r.gli, 2)}
            for i, r in hist.iterrows()
        ],
        "_nl_musd": float(nl.iloc[-1]),
        "_gli": gli,
        "_li": li,
        "_Z": Z,
    }


# =================================================================== LAYER 4
REGIME_LABELS = ["Risk-on", "Neutral", "Risk-off"]


def _filtered_probs(model, Xs: np.ndarray) -> np.ndarray:
    """Forward pass HMM (log-space) -> probabilitas filtered per waktu."""
    from scipy.stats import multivariate_normal

    K = model.n_components
    ll = np.column_stack([
        multivariate_normal(mean=model.means_[k], cov=model.covars_[k], allow_singular=True).logpdf(Xs) for k in range(K)
    ])
    logA = np.log(np.clip(model.transmat_, 1e-300, None))
    a = np.log(np.clip(model.startprob_, 1e-300, None)) + ll[0]
    out = np.empty_like(ll)
    out[0] = np.exp(a - np.logaddexp.reduce(a))
    for t in range(1, len(Xs)):
        a = np.logaddexp.reduce(a[:, None] + logA, axis=0) + ll[t]
        a = a - np.logaddexp.reduce(a)
        out[t] = np.exp(a)
    return out


def regime_hmm(px: pd.DataFrame, cols: dict, seed: int = 7) -> dict:
    """HMM 3-state risk-on/neutral/risk-off dari return cross-asset mingguan."""
    from hmmlearn.hmm import GaussianHMM

    sub = px[[cols["equity"], cols["rates"], cols["dollar"], cols["gold"], cols["vol"]]]
    wk = sub.resample("W-FRI").last()
    # label minggu = tanggal data terakhir yang benar-benar ada (bukan Jumat di masa depan)
    last_day = sub.dropna(how="all").index.to_series().resample("W-FRI").last()
    wk.index = pd.DatetimeIndex(last_day.reindex(wk.index).values)
    wk = wk[wk.index.notna()]
    X = pd.DataFrame(
        {
            "eq": np.log(wk[cols["equity"]]).diff(),
            "rates": wk[cols["rates"]].diff(),
            "usd": np.log(wk[cols["dollar"]]).diff(),
            "gold": np.log(wk[cols["gold"]]).diff(),
            "vol": np.log(wk[cols["vol"]]).diff(),
        }
    ).dropna().iloc[-520:]
    mu, sd = X.mean(), X.std()
    Xs = ((X - mu) / sd).values

    best, best_ll = None, -np.inf
    for s in range(seed, seed + 5):  # beberapa inisialisasi, ambil likelihood terbaik
        m = GaussianHMM(n_components=3, covariance_type="full", n_iter=300, random_state=s, min_covar=1e-3)
        try:
            m.fit(Xs)
            ll = m.score(Xs)
        except Exception:
            continue
        if ll > best_ll:
            best, best_ll = m, ll
    model = best
    post = _filtered_probs(model, Xs)  # P(S_t | x_1..t): tidak memakai data masa depan
    # label: Sharpe equity per state (mean / vol). Tertinggi = Risk-on, terendah = Risk-off
    eq_sd = np.sqrt(np.array([model.covars_[k][0, 0] for k in range(3)]))
    score = model.means_[:, 0] / eq_sd - 0.25 * model.means_[:, 4]  # VIX naik -> lebih risk-off
    order = np.argsort(-score)
    post = post[:, order]
    A = model.transmat_[np.ix_(order, order)]
    pi = post[-1]

    fc = {f"{h}w": [round(float(x), 3) for x in pi @ np.linalg.matrix_power(A, h)] for h in (1, 4, 13)}
    states = pd.Series(post.argmax(1), index=X.index)
    eq_ann = (X["eq"].groupby(states.values).mean() * 52).reindex(range(3))
    eq_vol = (X["eq"].groupby(states.values).std() * np.sqrt(52)).reindex(range(3))
    hist = pd.DataFrame(post, index=X.index, columns=REGIME_LABELS).iloc[-104:]
    cur = int(pi.argmax())
    return {
        "labels": REGIME_LABELS,
        "current": REGIME_LABELS[cur],
        "probs": [round(float(x), 3) for x in pi],
        "transition": [[round(float(x), 3) for x in row] for row in A],
        "expected_duration_w": [round(1 / max(1e-6, 1 - A[i, i]), 1) for i in range(3)],
        "forecast": fc,
        "state_stats": [
            {"label": REGIME_LABELS[i], "eq_ret_ann": round(float(eq_ann[i]) * 100, 1), "eq_vol_ann": round(float(eq_vol[i]) * 100, 1),
             "weeks": int((states == i).sum())}
            for i in range(3)
        ],
        "as_of": str(X.index[-1].date()),
        "history": [{"d": str(i.date()), **{k: round(float(v), 3) for k, v in r.items()}} for i, r in hist.iterrows()],
        "_states": states,           # weekly state index (internal)
        "_post": pd.DataFrame(post, index=X.index, columns=REGIME_LABELS),
        "_A": A,
        "_pi": pi,
    }


def quadrant(fred: dict[str, pd.Series]) -> dict:
    """Kuadran growth × inflasi, probabilistik."""
    ip = fred["INDPRO"].resample("MS").last()
    cpi = fred["CPIAUCSL"].resample("MS").last()
    yoy = ip.pct_change(12)
    g_raw = (yoy - yoy.shift(3)).dropna()
    pi_raw = ((cpi / cpi.shift(3)) ** 4 - 1 - cpi.pct_change(12)).dropna()
    G = rolling_z(g_raw, 120, 36).dropna()
    P = rolling_z(pi_raw, 120, 36).dropna()
    g, p = float(G.iloc[-1]), float(P.iloc[-1])
    pg, pp = norm.cdf(g), norm.cdf(p)
    probs = {
        "Goldilocks": pg * (1 - pp),
        "Reflation": pg * pp,
        "Stagflation": (1 - pg) * pp,
        "Deflation": (1 - pg) * (1 - pp),
    }
    hist = pd.DataFrame({"G": G, "Pi": P}).dropna().iloc[-24:]
    return {
        "G": round(g, 2),
        "Pi": round(p, 2),
        "probs": {k: round(float(v), 3) for k, v in probs.items()},
        "top": max(probs, key=probs.get),
        "as_of_growth": str(G.index[-1].date()),
        "as_of_inflation": str(P.index[-1].date()),
        "trail": [{"d": str(i.date())[:7], "G": round(r.G, 2), "Pi": round(r.Pi, 2)} for i, r in hist.iterrows()],
        "_G": G,
        "_P": P,
    }


# =================================================================== LAYER 2
def _atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=5).mean()


def liquidity_map(h: pd.Series, l: pd.Series, c: pd.Series, lookback: int = 250, k: int = 5) -> dict:
    """Liquidity pool = swing high/low yang belum disentuh + high/low bulan lalu. Bias tarikan atas/bawah."""
    h, l, c = h.iloc[-lookback:], l.iloc[-lookback:], c.iloc[-lookback:]
    atr = float(_atr(h, l, c).iloc[-1])
    price = float(c.iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return {"bias": 0.0, "above": [], "below": [], "atr": None}
    levels = []
    hv, lv = h.values, l.values
    for i in range(k, len(hv) - k):
        if hv[i] == hv[i - k : i + k + 1].max() and hv[i + 1 :].max() < hv[i]:
            levels.append(hv[i])
        if lv[i] == lv[i - k : i + k + 1].min() and lv[i + 1 :].min() > lv[i]:
            levels.append(lv[i])
    pm = c.index[-1].to_period("M") - 1
    mask = c.index.to_period("M") == pm
    if mask.any():
        levels += [float(h[mask].max()), float(l[mask].min())]
    levels = sorted(x for x in levels if np.isfinite(x))
    # gabungkan level berdekatan (< 0.3 ATR) -> strength = jumlah
    merged: list[list[float]] = []
    for x in levels:
        if merged and abs(x - merged[-1][0]) < 0.3 * atr:
            merged[-1][1] += 1
            merged[-1][0] = (merged[-1][0] + x) / 2
        else:
            merged.append([x, 1.0])
    pools = [{"level": lv_, "strength": s, "dist_atr": (lv_ - price) / atr} for lv_, s in merged if 0.05 < abs(lv_ - price) / atr <= 12]
    up = sorted([p for p in pools if p["dist_atr"] > 0], key=lambda p: p["dist_atr"])
    dn = sorted([p for p in pools if p["dist_atr"] < 0], key=lambda p: -p["dist_atr"])
    wu = sum(p["strength"] / p["dist_atr"] for p in up)
    wd = sum(p["strength"] / -p["dist_atr"] for p in dn)
    bias = (wu - wd) / (wu + wd) if (wu + wd) > 0 else 0.0

    def fmt(ps):
        return [{"level": round(p["level"], 5), "dist_atr": round(p["dist_atr"], 2), "strength": int(p["strength"])} for p in ps[:3]]

    return {"bias": round(float(bias), 2), "above": fmt(up), "below": fmt(dn), "atr": round(atr, 5)}


def positioning(c: pd.Series, cot: pd.DataFrame | None, invert: bool = False) -> dict:
    """Crowding (COT + CTA proxy), fragility, dan P(unwind) via logistic regression historis."""
    from sklearn.linear_model import LogisticRegression

    r = np.log(c).diff()
    rv20 = r.rolling(20).std() * np.sqrt(252)
    rv63 = r.rolling(63).std() * np.sqrt(252)
    rv120 = r.rolling(120).std() * np.sqrt(252)
    target = rv63.rolling(756, min_periods=250).median()
    scale = (target / rv63).clip(upper=1.0)
    sig = sum(np.sign(np.log(c / c.shift(L))) for L in (21, 63, 252)) / 3
    cta = (sig * scale).clip(-1, 1)

    cot_pos = pd.Series(np.nan, index=c.index)
    cot_out = None
    if cot is not None and not cot.empty:
        net = -cot["net"] if invert else cot["net"]
        mn, mx = net.rolling(156, min_periods=52).min(), net.rolling(156, min_periods=52).max()
        coti = ((net - mn) / (mx - mn)).clip(0, 1)
        avail = coti.copy()
        avail.index = avail.index + pd.Timedelta(days=3)  # data Selasa, rilis Jumat
        cot_pos = (2 * avail - 1).reindex(c.index.union(avail.index)).ffill().reindex(c.index)
        cot_out = {
            "index": None if pd.isna(coti.iloc[-1]) else round(float(coti.iloc[-1]), 2),
            "net": int(net.iloc[-1]),
            "net_pct_oi": round(float((net / cot["oi"]).iloc[-1]) * 100, 1),
            "chg_1w": int(net.iloc[-1] - net.iloc[-2]) if len(net) > 1 else None,
            "date": str(cot.index[-1].date()),
        }

    crowd = pd.concat([cot_pos, cta], axis=1).mean(axis=1, skipna=True)
    vr = rv20 / rv120
    frag = pd.Series(norm.cdf(rolling_z(vr, 756, 250)), index=c.index)

    # --- P(unwind): label = harga bergerak melawan arah crowded > 1σ dalam 21 hari
    df = pd.DataFrame({"C": crowd, "F": frag, "c": c, "rv20": rv20}).dropna()
    fwd = np.log(df["c"].shift(-21) / df["c"])
    sig21 = df["rv20"] / np.sqrt(252) * np.sqrt(21)
    label = (np.sign(df["C"]) * fwd < -1.0 * sig21).astype(float)
    feats = pd.DataFrame({"aC": df["C"].abs(), "F": df["F"], "aCF": df["C"].abs() * df["F"]})
    train = feats.iloc[:-21].iloc[::5]
    y = label.iloc[:-21].iloc[::5]
    base = float(y.mean()) if len(y) else np.nan
    p_unwind, model_ok = base, False
    if len(y) > 150 and 10 <= y.sum() <= len(y) - 10:
        lr = LogisticRegression(C=1.0, max_iter=500).fit(train.values, y.values)
        p_unwind = float(lr.predict_proba(feats.iloc[[-1]].values)[0, 1])
        model_ok = True

    C_now, F_now = float(crowd.iloc[-1]), float(frag.iloc[-1])
    return {
        "crowding": round(C_now, 2),
        "crowd_dir": "Long" if C_now > 0.15 else "Short" if C_now < -0.15 else "Netral",
        "cta": round(float(cta.iloc[-1]), 2),
        "fragility": round(F_now, 2),
        "p_unwind": None if not np.isfinite(p_unwind) else round(p_unwind, 3),
        "p_unwind_base": None if not np.isfinite(base) else round(base, 3),
        "p_unwind_model": model_ok,
        "cot": cot_out,
        "rv20": round(float(rv20.iloc[-1]) * 100, 1),
        "_series": pd.DataFrame({"crowd": crowd, "frag": frag, "cta": cta, "cot": cot_pos, "vr": vr, "rv20": rv20}),
    }


# =================================================================== VOL (HAR-RV)
def har_vol(c: pd.Series) -> float:
    r = np.log(c).diff().dropna().iloc[-1500:]
    rv = r**2
    d = pd.DataFrame({"y": rv.shift(-1), "d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(22).mean()}).dropna()
    X = np.column_stack([np.ones(len(d)), d[["d", "w", "m"]].values])
    beta, *_ = np.linalg.lstsq(X, d["y"].values, rcond=None)
    last = np.array([1, rv.iloc[-1], rv.iloc[-5:].mean(), rv.iloc[-22:].mean()])
    f = float(last @ beta)
    if not np.isfinite(f) or f <= 0:
        f = float(rv.iloc[-22:].mean())
    return float(np.sqrt(f * 252))


# =================================================================== LAYER 5
def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sig(x):
    return 1 / (1 + np.exp(-x))


def fractional_kelly(R: np.ndarray, p_up: float, frac: float, cap: float = 1.0) -> dict:
    """Fractional Kelly dari distribusi return simulasi (bukan rumus taruhan biner).

    R      : return sederhana per path di horizon h (hasil Monte Carlo)
    p_up   : probabilitas naik versi gabungan model; path di-reweight supaya P(R>0) = p_up
    frac   : fraksi Kelly (mis. 0.25); full Kelly = argmax E[log(1 + f·R)]
    cap    : batas |full Kelly| yang boleh dipakai untuk posisi (1.0 = tanpa leverage);
             full Kelly tetap dilaporkan apa adanya (dicari s/d ±500%)
    """
    R = np.asarray(R, dtype=float)
    R = R[np.isfinite(R)]
    # buang drift historis: arah & edge datang dari p_up (yang sudah memuat base rate M0),
    # jadi drift simulasi tidak dihitung dua kali. Bentuk distribusi (vol, ekor) tetap.
    R = R - np.median(R)
    up = R > 0
    q = up.mean() if len(R) else 0.0
    if len(R) < 50 or q in (0.0, 1.0):
        return {"full": 0.0, "frac": 0.0, "g_full": 0.0, "g_frac": 0.0}
    pu = float(np.clip(p_up, 0.01, 0.99))
    w = np.where(up, pu / q, (1 - pu) / (1 - q))
    w = w / w.sum()
    # batas agar 1 + f·R > 0 di semua path (tidak bangkrut)
    lim = 5.0                                    # ruang pencarian full Kelly
    lo = -lim if R.max() <= 0 else max(-lim, -0.999 / R.max())
    hi = lim if R.min() >= 0 else min(lim, 0.999 / -R.min())
    fs = np.linspace(lo, hi, 1001)
    G = np.log1p(np.outer(fs, R)) @ w           # E[log(1+fR)] per f
    i = int(np.argmax(G))
    f_full = float(fs[i]) if G[i] > 0 else 0.0
    f_frac = float(np.clip(frac * f_full, -frac * cap, frac * cap))  # posisi dibatasi fraksi × cap
    g_frac = float(np.log1p(f_frac * R) @ w)
    return {"full": round(f_full, 3), "frac": round(f_frac, 3),
            "g_full": round(float(max(G[i], 0.0)) * 100, 3), "g_frac": round(g_frac * 100, 3)}


def forecast_asset(
    c: pd.Series,
    states_w: pd.Series,
    A: np.ndarray,
    pi: np.ndarray,
    horizons: list[int],
    n_paths: int,
    weights: dict,
    shrink: float,
    kelly_k: float,
    seed: int = 11,
    kelly_cap: float = 1.0,
    extra: dict | None = None,
    dist: dict | None = None,
) -> dict:
    """M0 base rate + M1 options-implied + M2 regime-switching MC + M3 ML
    -> log opinion pool (bobot dinormalisasi atas model yang tersedia) -> shrink -> Kelly.
    extra = {h: {"m1": p, "m3": p}} untuk model yang dihitung di modul lain."""
    extra = extra or {}
    dist = dist or {}
    use = dist.get("use") or {}
    rng = np.random.default_rng(seed)
    r = np.log(c).diff().dropna()
    # state harian = state minggu yang sudah selesai sebelum hari itu (hindari look-ahead)
    sd = states_w.copy()
    sd.index = sd.index + pd.Timedelta(days=1)
    st = sd.reindex(r.index.union(sd.index)).ffill().reindex(r.index)
    pools = {k: r[st == k].values for k in range(3)}
    allr = r.values
    for k in range(3):
        if len(pools[k]) < 60:
            pools[k] = allr

    H = max(horizons)
    n_weeks = int(np.ceil(H / 5))
    # simulasi state mingguan
    cur = rng.choice(3, size=n_paths, p=pi / pi.sum())
    paths = np.empty((n_paths, n_weeks * 5))
    for w in range(n_weeks):
        for k in range(3):
            idx = np.where(cur == k)[0]
            if len(idx):
                paths[idx, w * 5 : (w + 1) * 5] = rng.choice(pools[k], size=(len(idx), 5))
        nxt = np.empty_like(cur)
        for k in range(3):
            idx = np.where(cur == k)[0]
            if len(idx):
                nxt[idx] = rng.choice(3, size=len(idx), p=A[k] / A[k].sum())
        cur = nxt
    cum = np.cumsum(paths[:, :H], axis=1)
    price = float(c.iloc[-1])

    out = {}
    for h in horizons:
        fwd = (np.log(c.shift(-h) / c)).dropna()
        p0 = float((fwd > 0).mean())
        p2 = float((cum[:, h - 1] > 0).mean())
        probs = {"m0": p0, "m2": p2}
        for k, v in (extra.get(h) or {}).items():
            if v is not None and np.isfinite(v):
                probs[k] = float(v)
        wsrc = weights.get(h, weights) if isinstance(weights.get(h), dict) else weights
        ws = {k: wsrc.get(k, 0.0) for k in probs}
        tot = sum(ws.values()) or 1.0
        pstar = float(_sig(sum(ws[k] / tot * _logit(probs[k]) for k in probs)))
        pt = p0 + shrink * (pstar - p0)
        # distribusi magnitude: FHS (vol saat ini) kalau lolos validasi walk-forward, selain itu MC regime
        fhs = use.get(h) and h in (dist.get("samples") or {})
        R_h = dist["samples"][h] if fhs else cum[:, h - 1]
        q = np.percentile(R_h, [5, 25, 50, 75, 95])
        kel = fractional_kelly(np.expm1(R_h), pt, kelly_k, kelly_cap)
        kelly = kel["frac"]
        out[f"{h}d"] = {
            "p0": round(p0, 3),
            "p2": round(p2, 3),
            "p1": None if "m1" not in probs else round(probs["m1"], 3),
            "p3": None if "m3" not in probs else round(probs["m3"], 3),
            "w": {k: round(ws[k] / tot, 3) for k in probs},
            "pstar": round(pstar, 3),
            "p_shrunk": round(pt, 3),
            "edge": round(pstar - p0, 3),
            "q": [round(price * float(np.exp(x)), 6) for x in q],
            "q_pct": [round(float(np.expm1(x)) * 100, 2) for x in q],
            "kelly": round(float(kelly), 3),          # fractional Kelly (porsi modal, + long / − short)
            "kelly_full": kel["full"],
            "kelly_frac": kelly_k,
            "kelly_g": kel["g_frac"],                 # ekspektasi log-growth per horizon di fraksi ini (%)
            "dist": "fhs" if fhs else "mc",
            "vol": (dist.get("vol") or {}).get(h),    # vol tahunan yang diharapkan sepanjang horizon (%)
        }
    qs = np.percentile(cum, [5, 25, 50, 75, 95], axis=0)
    fan_src = "mc"
    mid = sorted(horizons)[len(horizons) // 2]
    ff = dist.get("fan") or {}
    if use.get(mid) and all(d in ff for d in range(1, H + 1)):
        qs = np.array([ff[d] for d in range(1, H + 1)]).T
        fan_src = "fhs"
    step = 1
    fan = {
        "days": list(range(0, H + 1, step)),
        "q05": [price] + [round(price * float(np.exp(x)), 6) for x in qs[0]],
        "q25": [price] + [round(price * float(np.exp(x)), 6) for x in qs[1]],
        "q50": [price] + [round(price * float(np.exp(x)), 6) for x in qs[2]],
        "q75": [price] + [round(price * float(np.exp(x)), 6) for x in qs[3]],
        "q95": [price] + [round(price * float(np.exp(x)), 6) for x in qs[4]],
        "src": fan_src,
    }
    return {"horizons": out, "fan": fan}


# =================================================================== TRACK RECORD
def evaluate_track(log: pd.DataFrame, closes: dict[str, pd.Series], min_n: int = 30, eta: float = 20.0,
                   prior: dict | None = None) -> dict:
    """Nilai forecast yang horizonnya sudah lewat. Bobot model ∝ exp(-eta * Brier) setelah min_n forecast;
    sebelum itu pakai bobot prior (dari backtest walk-forward)."""
    prior = prior or {"m0": 0.25, "m1": 0.2, "m2": 0.25, "m3": 0.3}
    base = {"n_matured": 0, "brier": {}, "weights": prior, "active": False}
    if log is None or log.empty:
        return base
    rows = []
    for _, x in log.iterrows():
        c = closes.get(x["asset"])
        if c is None:
            continue
        d0 = pd.Timestamp(x["run_date"])
        after = c[c.index > d0]
        h = int(x["h"])
        if len(after) < h:
            continue
        px_h = float(after.iloc[h - 1])
        rec = {"o": float(px_h > x["price"]), "h": h, "star": x["pstar"], "date": x["run_date"]}
        for k in ("q05", "q25", "q75", "q95"):
            rec[k] = x[k] if k in x and pd.notna(x.get(k)) else np.nan
        rec["px"] = px_h
        for m, col in (("m0", "p0"), ("m1", "p1"), ("m2", "p2"), ("m3", "p3")):
            rec[m] = x[col] if col in x and pd.notna(x.get(col)) else np.nan
        rows.append(rec)
    if not rows:
        return base
    ev = pd.DataFrame(rows)
    brier = {}
    for m in ("m0", "m1", "m2", "m3", "star"):
        e = ev[[m, "o"]].dropna()
        if len(e):
            brier[m] = round(float(((e[m] - e["o"]) ** 2).mean()), 4)
    active = len(ev) >= min_n
    weights = dict(prior)
    if active:
        ex = {m: np.exp(-eta * brier[m]) for m in ("m0", "m1", "m2", "m3") if m in brier}
        tot = sum(ex.values())
        weights = {m: round(v / tot, 3) for m, v in ex.items()}
    ev["bin"] = pd.cut(ev["star"], [0, 0.4, 0.475, 0.525, 0.6, 1.0], include_lowest=True)
    calib = [
        {"bin": str(b), "pred": round(float(g["star"].mean()), 3), "obs": round(float(g["o"].mean()), 3), "n": int(len(g))}
        for b, g in ev.groupby("bin", observed=True)
    ]
    bss = round(1 - brier["star"] / brier["m0"], 3) if brier.get("m0") else None
    ci = None
    try:
        from ml import bss_ci
        ci = bss_ci(ev.rename(columns={"star": "p", "m0": "base", "o": "y"}), block_weeks=4, reps=500)
    except Exception:
        pass
    cov = {}
    iv = ev.dropna(subset=["q05", "q95"])
    if len(iv):
        cov = {"n": int(len(iv)),
               "cov90": round(float(((iv["px"] >= iv["q05"]) & (iv["px"] <= iv["q95"])).mean()), 3),
               "cov50": round(float(((iv["px"] >= iv["q25"]) & (iv["px"] <= iv["q75"])).mean()), 3)}
    return {"n_matured": int(len(ev)), "brier": brier, "bss_vs_base": bss, "bss_ci": ci, "coverage": cov,
            "weights": weights, "active": active, "calibration": calib}
