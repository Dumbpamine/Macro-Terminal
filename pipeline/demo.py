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
    # ticker tambahan (aset global & kurs di config) tanpa spesifikasi khusus
    extra = [a["yahoo"] for a in cfg["assets"]] + [x for c in cfg.get("global_macro", {}).get("countries", [])
                                                   for x in (c.get("equity"), c.get("fx")) if x]
    for t in dict.fromkeys(extra):
        if t not in tick:
            tick[t] = asset(rng.uniform(0.2, 1.1), rng.uniform(0.004, 0.012), 0.0001, rng.uniform(1, 5000))
    # yield 10Y & VIX (level)
    tnx = np.clip(2.0 + np.cumsum(rng.normal(0, 0.04, n)) + 0.0003 * np.arange(n) * 0.5, 0.5, 5.5)
    tick["^TNX"] = tnx
    # ETF obligasi: return = carry − durasi × Δyield + noise spread (supaya demo punya hubungan suku bunga yang realistis)
    dy = np.diff(tnx, prepend=tnx[0])
    for a in cfg["assets"]:
        if a.get("dur"):
            D = float(a["dur"])
            cr = (tnx + (1.5 if "Kredit" in a["class"] or "EM" in a["class"] else 0.0)) / 100 / 252
            r = cr - D * dy / 100 + rng.normal(0, 0.0008 + 0.0002 * D, n) + (0.15 * f if "Kredit" in a["class"] else 0)
            tick[a["yahoo"]] = 100 * np.exp(np.cumsum(r))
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
    close["^IRX"] = np.clip(tnx - 0.6, 0.05, None)    # T-bill 3 bln (yield kas), tanpa menyentuh urutan acak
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
    # 2Y mengikuti 10Y (kurva demo yang masuk akal); seri acak di atas tetap diambil supaya urutan RNG sama
    fred["DGS2"] = (fred["DGS10"] - 0.35 + 0.6 * (fred["DGS2"] - fred["DGS2"].mean()) / fred["DGS2"].std()).clip(lower=0.05)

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


def make_demo_extras(cfg: dict, prices: dict, seed: int = 7) -> dict:
    """Data sintetis untuk Fase 3–4: indeks vol, rantai opsi, GDELT, Polymarket, tanggal rilis."""
    rng = np.random.default_rng(seed)
    close = prices["close"]
    idx = close.index
    vix = close["^VIX"]
    close["^VIX9D"] = vix * (1 + rng.normal(0, 0.05, len(idx))) * (0.93 + 0.12 * (vix > 22))
    close["^VIX3M"] = vix * 0.92 + 2.2 + rng.normal(0, 0.3, len(idx))
    close["^VIX6M"] = vix * 0.85 + 3.6 + rng.normal(0, 0.3, len(idx))
    mv = np.empty(len(idx)); mv[0] = 100
    for i in range(1, len(idx)):
        mv[i] = max(50, mv[i - 1] + 0.05 * (95 - mv[i - 1]) + 0.5 * (vix.iloc[i] - vix.iloc[i - 1]) + rng.normal(0, 2))
    close["^MOVE"] = mv
    for k in ("high", "low"):
        for t in ("^VIX9D", "^VIX3M", "^VIX6M", "^MOVE"):
            prices[k][t] = close[t]

    # ---- rantai opsi sintetis per ETF
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    opts = {}
    for a in cfg["assets"]:
        etf = a.get("etf")
        if not etf or a["yahoo"] not in close:
            continue
        S = float(close[a["yahoo"]].iloc[-1]) / (10 if a["class"] != "Forex" else 0.01)
        S = round(S, 2) if S > 5 else 50.0
        atm = float(np.log(close[a["yahoo"]]).diff().iloc[-20:].std() * np.sqrt(252)) * 1.1
        chains = []
        for dte in (7, 14, 21, 30, 63, 91):
            T = dte / 365
            Ks = np.round(np.linspace(0.75 * S, 1.25 * S, 41), 2)
            m = Ks / S - 1
            iv = np.clip(atm - 0.35 * atm * m * 3 + 1.5 * m**2, 0.05, 2.5)
            from scipy.stats import norm as _n
            d1 = (np.log(S / Ks) + 0.5 * iv**2 * T) / (iv * np.sqrt(T))
            d2 = d1 - iv * np.sqrt(T)
            cp = S * _n.cdf(d1) - Ks * _n.cdf(d2)
            pp = Ks * _n.cdf(-d2) - S * _n.cdf(-d1)
            oi_c = (rng.gamma(2, 400, len(Ks)) * np.exp(-((m - 0.05) / 0.08) ** 2) * 6).round()
            oi_p = (rng.gamma(2, 400, len(Ks)) * np.exp(-((m + 0.06) / 0.08) ** 2) * 6).round()
            mk = lambda px, oi: pd.DataFrame({"strike": Ks, "bid": px * 0.98, "ask": px * 1.02, "lastPrice": px,
                                              "impliedVolatility": iv, "openInterest": oi})
            chains.append({"expiry": str((today + pd.Timedelta(days=dte)).date()), "dte": dte,
                           "calls": mk(cp, oi_c), "puts": mk(pp, oi_p)})
        opts[etf] = {"etf": etf, "spot": S, "chains": chains}

    # ---- GDELT sintetis
    days = pd.date_range(today - pd.Timedelta(days=90), today, freq="D")
    gd = {}
    for k in (cfg.get("themes") or {}):
        base = rng.uniform(0.05, 0.6)
        v = base * np.exp(np.cumsum(rng.normal(0, 0.06, len(days))))
        if rng.random() < 0.4:
            v[-8:] *= rng.uniform(1.4, 2.4)
        tone = -1.5 + np.cumsum(rng.normal(0, 0.08, len(days)))
        arts = [{"title": f"Contoh headline sintetis tema {k} #{i + 1}", "url": "https://example.com/", "domain": "example.com",
                 "seendate": today.strftime("%Y%m%dT000000Z")} for i in range(4)]
        gd[k] = {"vol": pd.Series(v, index=days), "tone": pd.Series(tone, index=days), "arts": arts}

    fed = [{"title": "Fed decision in January? (DEMO)", "end": str((today + pd.Timedelta(days=40)).date()),
            "markets": [{"label": "50+ bps decrease", "p": 0.04}, {"label": "25 bps decrease", "p": 0.31},
                        {"label": "No change", "p": 0.62}, {"label": "25+ bps increase", "p": 0.03}]}]
    fomc = [str(d.date()) for d in pd.date_range(idx[0], today, freq="45D")]
    cpi = [str(d.date()) for d in pd.date_range(idx[0], today, freq="MS") + pd.Timedelta(days=12)]
    return {"options": opts, "gdelt": gd, "fed": fed, "fomc": fomc, "cpi": cpi}
