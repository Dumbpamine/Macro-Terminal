"""Data sintetis untuk uji pipeline & preview dashboard tanpa internet.

Angka di sini BUKAN data pasar asli. Dashboard menandai mode demo dengan jelas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _regime_path(n_weeks: int, rng) -> np.ndarray:
    A = np.array([[0.93, 0.05, 0.02], [0.06, 0.90, 0.04], [0.05, 0.10, 0.85]])
    s = np.zeros(n_weeks, dtype=int)
    for i in range(1, n_weeks):
        s[i] = rng.choice(3, p=A[s[i - 1]])
    return s


def make_demo(cfg: dict, seed: int = 42):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.utcnow().tz_localize(None).normalize()
    days = pd.bdate_range(end=end, periods=252 * cfg.get("history_years", 12))
    n = len(days)
    wk = _regime_path(n // 5 + 2, rng)
    state = np.repeat(wk, 5)[:n]

    # faktor umum (equity-like) per regime
    mu = np.array([0.0007, 0.0002, -0.0012])
    sd = np.array([0.008, 0.011, 0.020])
    f = rng.normal(mu[state], sd[state])

    def asset(beta, vol, drift=0.0, start=100.0):
        e = rng.normal(0, vol, n)
        r = drift + beta * f + e
        return start * np.exp(np.cumsum(r))

    tick = {}
    specs = {
        "GC=F": (-0.15, 0.009, 0.00025, 1200), "SI=F": (0.3, 0.017, 0.0001, 16), "^NDX": (1.3, 0.006, 0.0002, 4200),
        "^GSPC": (1.0, 0.003, 0.0001, 2000), "^GDAXI": (0.9, 0.007, 0.0001, 9500), "^N225": (0.8, 0.009, 0.0001, 17000),
        "^HSI": (0.7, 0.011, -0.00005, 22000), "EURUSD=X": (0.12, 0.005, -0.00002, 1.25), "JPY=X": (0.2, 0.005, 0.00006, 100),
        "GBPUSD=X": (0.15, 0.005, -0.00003, 1.5), "AUDUSD=X": (0.35, 0.006, -0.00004, 0.9), "CL=F": (0.8, 0.02, 0.0, 70),
        "HG=F": (0.6, 0.012, 0.00005, 2.8), "BTC-USD": (1.8, 0.035, 0.0011, 300), "DX-Y.NYB": (-0.25, 0.004, 0.00003, 85),
    }
    for t, (b, v, d, s0) in specs.items():
        tick[t] = asset(b, v, d, s0)
    # yield 10Y & VIX (level)
    tnx = np.clip(2.0 + np.cumsum(rng.normal(0, 0.04, n)) + 0.0003 * np.arange(n) * 0.5, 0.5, 5.5)
    tick["^TNX"] = tnx
    vix = np.empty(n)
    vix[0] = 15
    lvl = np.array([13, 18, 32])
    for i in range(1, n):
        vix[i] = max(9, vix[i - 1] + 0.08 * (lvl[state[i]] - vix[i - 1]) + rng.normal(0, 1.0))
    tick["^VIX"] = vix
    close = pd.DataFrame(tick, index=days)
    spread = close.pct_change().rolling(20, min_periods=1).std().fillna(0.01).values
    high = close * (1 + np.abs(rng.normal(0, 1, close.shape)) * spread * 0.8)
    low = close * (1 - np.abs(rng.normal(0, 1, close.shape)) * spread * 0.8)
    prices = {"close": close, "high": high, "low": low}

    # ---------------- FRED sintetis
    wds = pd.date_range(days[0], end, freq="W-WED")
    nw = len(wds)
    t = np.linspace(0, 1, nw)
    walcl = (4.2e6 + 4.6e6 * np.exp(-((t - 0.72) ** 2) / 0.02) + 2.3e6 * t) * (1 + rng.normal(0, 0.003, nw))
    tga = np.clip(450e3 + 350e3 * np.sin(np.arange(nw) / 9) + rng.normal(0, 60e3, nw), 50e3, 1.8e6)
    ddays = pd.date_range(days[0], end, freq="B")
    td = np.linspace(0, 1, len(ddays))
    rrp = np.clip(2300 * np.exp(-((td - 0.78) ** 2) / 0.006) + rng.normal(0, 30, len(ddays)), 0, None)
    def rw(start, step, lo, hi, idx):
        return pd.Series(np.clip(start + np.cumsum(rng.normal(0, step, len(idx))), lo, hi), index=idx)
    mdays = pd.date_range(days[0], end, freq="MS")[:-1]
    cpi = 235 * np.exp(np.cumsum(0.0022 + 0.0012 * np.sin(np.arange(len(mdays)) / 14) + rng.normal(0, 0.0012, len(mdays))))
    ip = 100 + 4 * np.sin(np.arange(len(mdays)) / 18) + np.cumsum(rng.normal(0.02, 0.35, len(mdays)))
    sofr_idx = ddays[ddays >= "2018-04-03"]
    iorb_idx = ddays[ddays >= "2021-07-29"]
    fred = {
        "WALCL": pd.Series(walcl, index=wds),
        "WDTGAL": pd.Series(tga, index=wds),
        "RRPONTSYD": pd.Series(rrp, index=ddays),
        "DFII10": rw(0.5, 0.03, -1.2, 2.8, ddays),
        "DGS10": pd.Series(tnx[-len(ddays):] if len(tnx) >= len(ddays) else np.resize(tnx, len(ddays)), index=ddays),
        "DGS2": rw(1.0, 0.035, 0.1, 5.2, ddays),
        "DTWEXBGS": rw(112, 0.25, 100, 130, ddays),
        "BAMLH0A0HYM2": rw(4.0, 0.05, 2.6, 9.5, ddays),
        "SOFR": rw(2.0, 0.02, 0.01, 5.4, sofr_idx),
        "IORB": rw(2.0, 0.015, 0.05, 5.4, iorb_idx),
        "CPIAUCSL": pd.Series(cpi, index=mdays),
        "INDPRO": pd.Series(ip, index=mdays),
    }

    # ---------------- COT sintetis (Selasa)
    tues = pd.date_range(days[0], end - pd.Timedelta(days=2), freq="W-TUE")
    cot = {}
    for a in cfg["assets"]:
        if not a.get("cot"):
            continue
        x = np.zeros(len(tues))
        for i in range(1, len(tues)):
            x[i] = 0.95 * x[i - 1] + rng.normal(0, 0.12)
        oi = np.abs(400_000 + rng.normal(0, 30_000, len(tues)))
        net = x * 0.25 * oi
        cot[a["cot"]] = pd.DataFrame({"net": net, "oi": oi, "net_pct_oi": net / oi}, index=tues)

    calendar = []
    return fred, cot, prices, calendar
