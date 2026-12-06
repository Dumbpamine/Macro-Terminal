"""Fase 3 — Scenario tree untuk event besar (FOMC) + risiko event CPI.

Probabilitas skenario: Polymarket (market-implied). Dampak per aset: event study historis
r_aset = β · Δyield2Y pada hari FOMC, lalu dampak skenario = β · pass_through · surprise(bp).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def parse_bp(label: str) -> int | None:
    t = label.lower()
    if "no change" in t or "hold" in t or "unchanged" in t or "pause" in t:
        return 0
    m = re.search(r"(\d+)\+?\s*(bp|bps|basis)", t)
    n = int(m.group(1)) if m else None
    if n is None:
        return None
    if any(w in t for w in ("decrease", "cut", "lower")):
        return -n
    if any(w in t for w in ("increase", "hike", "raise")):
        return n
    return None


def fed_scenarios(events: list[dict]) -> dict | None:
    """Ambil event Fed terdekat, ubah ke tabel skenario {bp: p}, dinormalisasi."""
    for ev in events:
        rows = []
        for m in ev["markets"]:
            bp = parse_bp(m["label"])
            if bp is not None:
                rows.append((bp, m["p"]))
        if len(rows) >= 2:
            df = pd.DataFrame(rows, columns=["bp", "p"]).groupby("bp")["p"].sum()
            if df.sum() <= 0:
                continue
            df = df / df.sum()
            exp_bp = float((df.index.values * df.values).sum())
            return {"title": ev["title"], "end": ev.get("end"), "source": "Polymarket",
                    "outcomes": [{"bp": int(k), "p": round(float(v), 3)} for k, v in df.sort_index().items()],
                    "expected_bp": round(exp_bp, 1)}
    return None


def event_betas(close: pd.DataFrame, assets: list[dict], y2: pd.Series, fomc_dates: list[str]) -> dict:
    """β per aset (%, per 1bp Δ2Y) di hari FOMC. Tanpa tanggal FOMC -> semua hari (ditandai)."""
    y2 = y2.dropna()
    dy = (y2.diff() * 100).rename("dy")  # bp
    days = pd.DatetimeIndex(pd.to_datetime(fomc_dates)) if fomc_dates else None
    out = {}
    for a in assets:
        t = a["yahoo"]
        if t not in close:
            continue
        r = (np.log(close[t]).diff() * 100).rename("r")
        df = pd.concat([r, dy], axis=1).dropna()
        if len(df) < 20:
            continue
        df = df[df.index >= df.index[-1] - pd.Timedelta(days=365 * 12)]
        sub = df[df.index.isin(days)] if days is not None and len(days) else df
        if len(sub) < 20:
            sub, mode = df, "semua hari"
        else:
            mode = "hari FOMC" if days is not None and len(days) else "semua hari"
        x, y = sub["dy"].values, sub["r"].values
        if np.var(x) <= 0:
            continue
        beta = float(np.cov(x, y)[0, 1] / np.var(x))
        out[a["id"]] = {"beta_pct_per_bp": round(beta, 4), "n": int(len(sub)), "mode": mode,
                        "abs_move_pct": round(float(np.abs(y).mean()), 3)}
    return out


def scenario_table(sc: dict | None, betas: dict, pass_through: float, ids: list[str]) -> dict | None:
    if not sc:
        return None
    rows = []
    for o in sc["outcomes"]:
        surprise = o["bp"] - sc["expected_bp"]
        imp = {i: round(betas[i]["beta_pct_per_bp"] * pass_through * surprise, 2) for i in ids if i in betas}
        rows.append({"bp": o["bp"], "p": o["p"], "surprise_bp": round(surprise, 1), "impact": imp})
    ev_risk = {}
    for i in ids:
        if i in betas:
            vals = np.array([r["impact"].get(i, 0) for r in rows])
            ps = np.array([r["p"] for r in rows])
            ev_risk[i] = round(float(np.sqrt((ps * vals**2).sum())), 2)  # std dampak lintas skenario
    return {**sc, "rows": rows, "event_risk_pct": ev_risk, "pass_through": pass_through}


def event_vol(close: pd.DataFrame, assets: list[dict], dates: list[str], label: str) -> dict | None:
    """Rasio |return| hari rilis vs hari biasa (mis. CPI). Ekspektasi gerak rilis berikutnya = rasio × σ harian."""
    if not dates:
        return None
    days = pd.DatetimeIndex(pd.to_datetime(dates))
    out = {}
    for a in assets:
        t = a["yahoo"]
        if t not in close:
            continue
        r = (np.log(close[t]).diff() * 100).dropna()
        r = r[r.index >= r.index[-1] - pd.Timedelta(days=365 * 10)]
        ev = r[r.index.isin(days)].abs()
        if len(ev) < 15:
            continue
        normal = r[~r.index.isin(days)].abs().mean()
        sd_now = float(r.iloc[-20:].std())
        ratio = float(ev.mean() / normal)
        out[a["id"]] = {"ratio": round(ratio, 2), "n": int(len(ev)), "exp_move_pct": round(ratio * sd_now * 0.8, 2)}
    return {"event": label, "assets": out} if out else None
