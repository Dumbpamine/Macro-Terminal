"""Fase 3 — Options & volatilitas.

- M1: probabilitas risk-neutral P_Q(S_T > S0) dari smile IV (Breeden–Litzenberger versi IV)
- Expected move (ATM IV), skew 25-delta proxy, gamma exposure (GEX) + gamma flip
- Struktur term VIX dan MOVE
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _bs_d(S, K, T, r, sig):
    sig = np.maximum(sig, 1e-4)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    return d1, d1 - sig * np.sqrt(T)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("bid", "ask", "lastPrice", "impliedVolatility", "openInterest", "strike"):
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["openInterest"] = df["openInterest"].fillna(0)
    df = df[(df["impliedVolatility"] > 0.01) & (df["impliedVolatility"] < 3)]
    return df.sort_values("strike")


def _smile(calls: pd.DataFrame, puts: pd.DataFrame, S: float) -> pd.DataFrame:
    """IV OTM: put di bawah spot, call di atas spot (lebih likuid & bersih)."""
    p = puts[puts["strike"] <= S][["strike", "impliedVolatility"]]
    c = calls[calls["strike"] > S][["strike", "impliedVolatility"]]
    sm = pd.concat([p, c]).dropna().sort_values("strike")
    sm = sm[(sm["strike"] > 0.6 * S) & (sm["strike"] < 1.4 * S)]
    return sm


def prob_above(S: float, T: float, r: float, smile: pd.DataFrame, K: float | None = None) -> float | None:
    """P_Q(S_T > K) = N(d2) − vega·∂σ/∂K·e^{rT}. ∂σ/∂K dari regresi lokal smile ±8%."""
    K = K or S
    near = smile[(smile["strike"] > K * 0.92) & (smile["strike"] < K * 1.08)]
    if len(near) < 4:
        return None
    x, y = near["strike"].values, near["impliedVolatility"].values
    w = np.exp(-(((x - K) / (0.04 * K)) ** 2))
    A = np.column_stack([np.ones_like(x), x - K])
    beta = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    sig, dsig = float(beta[0]), float(beta[1])
    d1, d2 = _bs_d(S, K, T, r, sig)
    vega = S * norm.pdf(d1) * np.sqrt(T)
    p = norm.cdf(d2) - np.exp(r * T) * vega * dsig
    return float(np.clip(p, 0.01, 0.99))


def atm_iv(smile: pd.DataFrame, S: float) -> float | None:
    near = smile.iloc[(smile["strike"] - S).abs().argsort()[:4]]
    return float(near["impliedVolatility"].mean()) if len(near) else None


def iv_at(smile: pd.DataFrame, K: float) -> float | None:
    if smile.empty or K < smile["strike"].min() or K > smile["strike"].max():
        return None
    return float(np.interp(K, smile["strike"].values, smile["impliedVolatility"].values))


def gex(chains: list[dict], S: float, r: float, max_dte: int = 45) -> dict | None:
    """GEX naif (dealer long call, short put): Γ·OI·100·S²·1% per strike. Satuan: miliar USD per 1% gerak."""
    rows = []
    for ch in chains:
        if ch["dte"] > max_dte:
            continue
        T = max(ch["dte"], 1) / 365
        for df, sign in ((ch["calls"], 1), (ch["puts"], -1)):
            d = df[(df["openInterest"] > 0) & (df["strike"] > 0.75 * S) & (df["strike"] < 1.25 * S)]
            for K, iv, oi in d[["strike", "impliedVolatility", "openInterest"]].itertuples(index=False):
                rows.append((K, iv, oi, T, sign))
    if len(rows) < 10:
        return None
    a = np.array(rows, dtype=float)
    K, iv, oi, T, sg = a.T

    def total(spot):
        d1, _ = _bs_d(spot, K, T, r, iv)
        g = norm.pdf(d1) / (spot * iv * np.sqrt(T))
        return sg * g * oi * 100 * spot**2 * 0.01

    now = total(S)
    by = pd.DataFrame({"K": K, "g": now, "sg": sg}).groupby("K")
    net = by["g"].sum()
    calls = pd.DataFrame({"K": K, "g": now})[sg > 0].groupby("K")["g"].sum()
    puts = pd.DataFrame({"K": K, "g": now})[sg < 0].groupby("K")["g"].sum()
    grid = np.linspace(0.9 * S, 1.1 * S, 81)
    tot = np.array([total(x).sum() for x in grid])
    flip = None
    sgn = np.sign(tot)
    idx = np.where(np.diff(sgn) != 0)[0]
    if len(idx):
        i = idx[np.argmin(np.abs(grid[idx] - S))]
        flip = float(grid[i] - tot[i] * (grid[i + 1] - grid[i]) / (tot[i + 1] - tot[i]))
    prof = net[(net.index > 0.9 * S) & (net.index < 1.1 * S)]
    return {
        "total_bn": round(float(now.sum()) / 1e9, 3),
        "flip": None if flip is None else round(flip, 4),
        "call_wall": None if calls.empty else round(float(calls.idxmax()), 4),
        "put_wall": None if puts.empty else round(float(puts.idxmin()), 4),
        "regime": "Positif (vol teredam)" if now.sum() > 0 else "Negatif (vol membesar)",
        "profile": [{"k": round(float(k), 4), "g": round(float(v) / 1e9, 4)} for k, v in prof.items()],
    }


def analyze_options(raw: dict, horizons: list[int], r: float, invert: bool = False) -> dict | None:
    """Ringkasan per ETF: M1 per horizon (hari bursa), expected move, skew, GEX."""
    S = raw.get("spot")
    if not S or not raw.get("chains"):
        return None
    chains = [{**ch, "calls": _clean(ch["calls"]), "puts": _clean(ch["puts"])} for ch in raw["chains"]]
    pts = []
    for ch in chains:
        sm = _smile(ch["calls"], ch["puts"], S)
        if len(sm) < 6:
            continue
        T = max(ch["dte"], 1) / 365
        p = prob_above(S, T, r, sm)
        iv = atm_iv(sm, S)
        if p is not None and iv is not None:
            pts.append({"dte": ch["dte"], "T": T, "p": p, "iv": iv, "sm": sm})
    if not pts:
        return None
    pts.sort(key=lambda x: x["dte"])
    out_h = {}
    for h in horizons:
        days = h * 365 / 252
        ds = [x["dte"] for x in pts]
        if days < ds[0] * 0.5 or days > ds[-1] * 1.5:
            continue
        p = float(np.interp(days, ds, [x["p"] for x in pts]))
        iv = float(np.interp(days, ds, [x["iv"] for x in pts]))
        if invert:
            p = 1 - p
        out_h[h] = {"p": round(p, 3), "iv": round(iv * 100, 1), "move_pct": round(iv * np.sqrt(days / 365) * 100, 2)}
    m30 = min(pts, key=lambda x: abs(x["dte"] - 30))
    iv_p, iv_c = iv_at(m30["sm"], 0.95 * S), iv_at(m30["sm"], 1.05 * S)
    skew = None if iv_p is None or iv_c is None else round((iv_p - iv_c) * 100, 2)
    if invert and skew is not None:
        skew = -skew
    term = [{"dte": x["dte"], "iv": round(x["iv"] * 100, 1)} for x in pts]
    return {"etf": raw["etf"], "spot": round(S, 4), "horizons": out_h, "skew_95_105": skew, "term": term,
            "gex": gex(chains, S, r)}


def vol_structure(close: pd.DataFrame) -> dict | None:
    """VIX term structure (9D, 1M, 3M, 6M) sekarang vs 1 bulan lalu, rasio VIX/VIX3M, MOVE."""
    names = [("^VIX9D", "9H"), ("^VIX", "1B"), ("^VIX3M", "3B"), ("^VIX6M", "6B")]
    have = [(t, l) for t, l in names if t in close and close[t].dropna().shape[0] > 30]
    if len(have) < 2:
        return None

    def curve(i):
        return [{"tenor": l, "v": round(float(close[t].dropna().iloc[i]), 2)} for t, l in have]

    out = {"now": curve(-1), "m1": curve(-22)}
    if "^VIX" in close and "^VIX3M" in close:
        ratio = (close["^VIX"] / close["^VIX3M"]).dropna()
        out["ratio"] = round(float(ratio.iloc[-1]), 3)
        out["ratio_pct"] = round(float((ratio.iloc[-756:] < ratio.iloc[-1]).mean()) * 100, 0)
        out["state"] = "Backwardation (stres)" if ratio.iloc[-1] > 1 else "Contango (normal)"
        rr = ratio.iloc[-260:]
        out["ratio_hist"] = [{"d": str(i.date()), "v": round(float(v), 3)} for i, v in rr.iloc[::2].items()]
    if "^MOVE" in close and close["^MOVE"].dropna().shape[0] > 260:
        mv = close["^MOVE"].dropna()
        z = (mv.iloc[-1] - mv.iloc[-756:].mean()) / mv.iloc[-756:].std()
        out["move"] = {"v": round(float(mv.iloc[-1]), 1), "z": round(float(z), 2), "chg_1m": round(float(mv.iloc[-1] - mv.iloc[-22]), 1)}
    vix = close["^VIX"].dropna() if "^VIX" in close else None
    if vix is not None and len(vix) > 260:
        out["vix_pct"] = round(float((vix.iloc[-2520:] < vix.iloc[-1]).mean()) * 100, 0)
    return out
