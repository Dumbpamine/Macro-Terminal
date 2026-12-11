"""Suku bunga & obligasi: kurva yield Treasury AS, spread, dan sensitivitas suku bunga tiap ETF obligasi.

- Kurva: T-bill 3 bln (^IRX), 2Y (DGS2), 5Y (^FVX), 10Y (^TNX), 30Y (^TYX). Spread 10Y−2Y dan 10Y−3M
  (kurva terbalik mendahului resesi AS, Estrella & Mishkin 1998). Breakeven inflasi = 10Y nominal − 10Y riil (DFII10).
- Durasi empiris: regresi return harian ETF terhadap perubahan yield (poin %) di tenor yang sama, 1 tahun terakhir.
  −β ≈ durasi efektif yang benar-benar terjadi di pasar (untuk obligasi kredit/EM ikut memuat efek spread).
- Skenario yield ±100 bp (paralel): Δharga ≈ −D·Δy + ½·C·Δy², C ≈ D² + D (perkiraan konveksitas obligasi bullet).
- Carry 12 bulan ≈ yield sekarang (yield awal adalah prediktor terbaik return obligasi jangka menengah,
  Leibowitz 1986 / Fama & Bliss 1987). Untuk ETF yang punya carry_tenor dipakai yield Treasury di tenor itu.
- Korelasi saham–obligasi (S&P 500 vs Treasury 7-10Y, 1 tahun): negatif = obligasi melindungi portofolio
  saham; positif (rezim inflasi, mis. 2022) = obligasi tidak lagi jadi lindung nilai.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def curve_frame(close: pd.DataFrame, curve: dict, dgs2: pd.Series | None) -> pd.DataFrame:
    """Kurva yield harian (kolom = tenor tahun, nilai %), hanya tenor yang datanya ada."""
    cols = {}
    for ten, tk in curve.items():
        if tk in close and close[tk].notna().any():
            cols[float(ten)] = close[tk]
    if dgs2 is not None and not dgs2.empty:
        cols[2.0] = dgs2
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols).sort_index()
    df = df[sorted(df.columns)]
    return df.dropna(how="all").ffill(limit=5)


def yield_at(cf: pd.DataFrame, tenor: float) -> pd.Series:
    """Yield (%) di tenor tertentu, interpolasi linear antar tenor yang tersedia di tiap tanggal."""
    ten = np.array(cf.columns, dtype=float)
    vals = cf.values
    out = np.full(len(cf), np.nan)
    for i in range(len(cf)):
        m = ~np.isnan(vals[i])
        if m.sum() >= 2:
            out[i] = np.interp(tenor, ten[m], vals[i][m])
        elif m.sum() == 1:
            out[i] = vals[i][m][0]
    return pd.Series(out, index=cf.index)


def carry_frame(cf: pd.DataFrame, assets: list[dict], close: pd.DataFrame | None = None) -> pd.DataFrame:
    """Yield (%) harian per aset obligasi untuk carry point-in-time model alokasi: Treasury di carry_tenor, atau seri
    yield lokal `yld` (mis. SBN) kalau ada. carry_off = tanpa carry (mis. SBN versi USD: carry rupiah tidak berlaku)."""
    cols = {}
    for a in assets:
        if a.get("carry_off"):
            continue
        if a.get("yld") and close is not None and a["yld"] in close and close[a["yld"]].notna().any():
            cols[a["id"]] = close[a["yld"]].dropna()
        elif a.get("carry_tenor") and not cf.empty:
            cols[a["id"]] = yield_at(cf, float(a["carry_tenor"]))
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def _chg(s: pd.Series, days: int) -> float | None:
    s = s.dropna()
    if len(s) < 2:
        return None
    ref = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
    return None if ref.empty else round(float(s.iloc[-1] - ref.iloc[-1]), 3)


def _beta_dy(px: pd.Series, y: pd.Series, n: int = 252) -> tuple[float | None, float | None]:
    """β return harian ETF terhadap Δyield (poin %), 1 tahun terakhir. Return (durasi empiris = −β, R²)."""
    j = pd.concat([np.log(px).diff().rename("r"), y.diff().rename("dy")], axis=1, join="inner").dropna().iloc[-n:]
    if len(j) < 120 or j["dy"].std() == 0:
        return None, None
    b = float(np.cov(j["r"], j["dy"])[0, 1] / j["dy"].var())
    r2 = float(np.corrcoef(j["r"], j["dy"])[0, 1] ** 2)
    return round(-b * 100, 2), round(r2, 2)


def run(close: pd.DataFrame, assets: list[dict], curve: dict, fred: dict, etf_yields: dict | None = None,
        rows: dict | None = None) -> dict:
    """close: harga bersih (kolom ticker Yahoo). assets: entri config kelas Obligasi."""
    cf = curve_frame(close, curve, fred.get("DGS2"))
    out: dict = {"curve": [], "spreads": {}, "bonds": [], "hist": []}
    if not cf.empty:
        last = cf.dropna(how="all").index[-1]
        for ten in cf.columns:
            s = cf[ten].dropna()
            if s.empty:
                continue
            out["curve"].append({"tenor": ten, "label": f"{int(ten * 12)}B" if ten < 1 else f"{int(ten)}Y",
                                 "y": round(float(s.iloc[-1]), 3), "d": str(s.index[-1].date()),
                                 "chg_1m": _chg(s, 30), "chg_3m": _chg(s, 91), "chg_1y": _chg(s, 365)})
        out["as_of"] = str(last.date())
        y10, y2, y3m = (cf[t] if t in cf else None for t in (10.0, 2.0, 0.25))
        sp = {}
        if y10 is not None and y2 is not None:
            s = (y10 - y2).dropna()
            if len(s):
                sp["10y2y"] = {"v": round(float(s.iloc[-1]), 3), "chg_3m": _chg(s, 91),
                               "inv_days_1y": int((s.iloc[-252:] < 0).sum())}
        if y10 is not None and y3m is not None:
            s = (y10 - y3m).dropna()
            if len(s):
                sp["10y3m"] = {"v": round(float(s.iloc[-1]), 3), "chg_3m": _chg(s, 91),
                               "inv_days_1y": int((s.iloc[-252:] < 0).sum())}
        real = fred.get("DFII10")
        if real is not None and y10 is not None and not real.empty:
            j = pd.concat([y10.rename("n"), real.rename("r")], axis=1, join="inner").dropna()
            if len(j):
                sp["real10"] = {"v": round(float(j["r"].iloc[-1]), 3), "chg_3m": _chg(j["r"], 91)}
                be = j["n"] - j["r"]
                sp["breakeven10"] = {"v": round(float(be.iloc[-1]), 3), "chg_3m": _chg(be, 91)}
        out["spreads"] = sp
        # histori 2 tahun mingguan untuk grafik (10Y, 2Y, 3M, spread)
        w = cf.resample("W-FRI").last().iloc[-104:]
        for d, r in w.iterrows():
            out["hist"].append({"d": str(d.date()), **{("y" + str(int(t * 12)) + "m" if t < 1 else "y" + str(int(t))):
                                                         (None if pd.isna(r[t]) else round(float(r[t]), 3)) for t in w.columns}})
    # korelasi saham–obligasi
    if "^GSPC" in close and "IEF" in close:
        rr = np.log(close[["^GSPC", "IEF"]].resample("W-FRI").last()).diff().dropna()
        if len(rr) > 60:
            c1 = float(rr.iloc[-52:].corr().iloc[0, 1])
            roll = rr.rolling(52).corr().xs("^GSPC", level=1)["IEF"].dropna()
            out["stock_bond_corr"] = {"v": round(c1, 2), "avg_5y": round(float(roll.iloc[-260:].mean()), 2) if len(roll) else None}
    # per ETF obligasi
    ey = etf_yields or {}
    for a in assets:
        tk = a["yahoo"]
        if tk not in close or close[tk].dropna().empty:
            continue
        px = close[tk].dropna()
        ten = float(a.get("carry_tenor") or a.get("dur") or 10)
        loc = close[a["yld"]].dropna() if a.get("yld") and a["yld"] in close else None   # yield lokal (SBN)
        ust = loc if loc is not None and len(loc) else (yield_at(cf, ten) if not cf.empty else None)
        d_emp, r2 = _beta_dy(px, ust) if ust is not None else (None, None)
        D = float(a.get("dur") or (d_emp or 0))
        C = D * D + D
        scen = {f"{bp:+d}": round((-D * bp / 1e4 + 0.5 * C * (bp / 1e4) ** 2) * 100, 2) for bp in (-100, -50, 50, 100)}
        y_etf = (ey.get(tk) or {}).get("yield")
        y_ust = None if ust is None or ust.dropna().empty else round(float(ust.dropna().iloc[-1]), 2)
        y_loc = None if loc is None or loc.empty else round(float(loc.iloc[-1]), 2)
        carry = y_etf if y_etf is not None else (None if a.get("carry_off") else y_loc if y_loc is not None
                                                 else (y_ust if a.get("carry_tenor") else None))
        row = (rows or {}).get(a["id"]) or {}
        out["bonds"].append({
            "id": a["id"], "name": a["name"], "class": a["class"], "ticker": tk,
            "dur": a.get("dur"), "dur_emp": d_emp, "r2": r2, "tenor": a.get("carry_tenor"),
            "y_ust": y_ust if a.get("carry_tenor") and loc is None else None, "y_etf": y_etf, "y_loc": y_loc,
            "carry_12m": carry, "scen": scen,
            # breakeven: kenaikan yield (bp) yang menghapus carry 12 bulan
            "be_bp": None if carry is None or not D else round(carry / D * 100),
            "chg_1m": (row.get("chg") or {}).get("1m"), "chg_3m": (row.get("chg") or {}).get("3m"),
        })
    return out
