"""Indonesia: yield SBN (INDOGB), indeks total return SBN sintetis, dan ringkasan pasar obligasi Indonesia.

Sumber: yield SBN 10Y & 15Y harian dan indeks IDX (sektoral IDX-IC, IDX30, Kompas100, dll.) dari endpoint grafik CNBC,
karena tidak tersedia di Yahoo. BI rate dan inflasi Indonesia dari BIS (sudah diambil globalmacro.py).

Indeks total return SBN tenor konstan dibentuk dari yield, cara standar menyusun return obligasi pemerintah historis
(Swinkels 2019, "Data: International government bond returns since 1947", Data in Brief 25; Jordà et al. 2019, "The Rate
of Return on Everything", QJE): tiap hari dianggap memegang obligasi par bertenor T dengan kupon = yield kemarin, lalu
dinilai ulang pada yield hari ini.
    r_t = c·Δhari/365 + P(y_t; c, T) − 1,   c = y_{t−1},   P = harga obligasi kupon semesteran (par = 1)
Roll-down dan biaya transaksi diabaikan, jadi ini proxy pasar SBN, bukan reksa dana yang bisa dibeli.
Versi USD = indeks rupiah dibagi kurs USD/IDR (tanpa hedge).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ matematika obligasi
def par_price(y: np.ndarray, c: np.ndarray, T: float) -> np.ndarray:
    """Harga obligasi kupon semesteran c (desimal) di yield y (desimal), jatuh tempo T tahun. Par = 1."""
    n = 2 * T
    h = y / 2
    v = (1 + h) ** -n
    with np.errstate(divide="ignore", invalid="ignore"):
        ann = np.where(np.abs(h) > 1e-9, (1 - v) / h, n)
    return c / 2 * ann + v


def mod_duration(y: float, T: float) -> float:
    """Durasi modifikasi obligasi par (kupon = yield), kupon semesteran."""
    y = max(float(y), 1e-6)
    return float((1 - (1 + y / 2) ** (-2 * T)) / y)


def clean_yield(s: pd.Series) -> pd.Series:
    """Yield %: buang nilai tidak masuk akal dan lonjakan satu hari ≥1,5 poin yang langsung berbalik (tick salah)."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[(s > 0) & (s < 40)]
    if len(s) < 3:
        return s
    d1, d2 = s.diff(), s.diff(-1)
    bad = (d1.abs() >= 1.5) & (d2.abs() >= 1.5) & (np.sign(d1) == np.sign(d2))
    return s[~bad]


def tr_index(y_pct: pd.Series, tenor: float, fx: pd.Series | None = None, base: float = 100.0) -> pd.Series:
    """Indeks total return obligasi par tenor konstan dari yield harian (%). fx = USD/IDR (versi USD kalau diisi)."""
    y = clean_yield(y_pct) / 100
    if len(y) < 30:
        return pd.Series(dtype=float)
    yv = y.values
    dt = np.diff(y.index.values).astype("timedelta64[D]").astype(float)
    c = yv[:-1]
    r = c * dt / 365 + par_price(yv[1:], c, tenor) - 1
    idx = pd.Series(base * np.concatenate([[1.0], np.cumprod(1 + r)]), index=y.index)
    if fx is not None:
        f = pd.to_numeric(fx, errors="coerce").dropna()
        f = f[f > 0].reindex(idx.index.union(f.index)).ffill(limit=5).reindex(idx.index)
        idx = (idx / f).dropna()
        if len(idx):
            idx = idx / idx.iloc[0] * base
    return idx


# ------------------------------------------------------------------ ambil & sisipkan ke tabel harga
def _put(prices: dict, col: str, close: pd.Series, high: pd.Series | None = None, low: pd.Series | None = None):
    for k, s in (("close", close), ("high", high if high is not None else close), ("low", low if low is not None else close),
                 ("adj_close", close)):
        df = prices.get(k)
        if df is None:
            continue
        df = df.drop(columns=[col], errors="ignore")
        prices[k] = df.join(s.rename(col), how="outer").sort_index()


def inject(prices: dict, cfg: dict, fetch_cnbc, years: int, issues: list | None = None) -> dict:
    """Ambil indeks IDX + yield SBN dari CNBC, bentuk indeks total return SBN sintetis, sisipkan ke `prices`
    (kolom = nilai field `yahoo` aset / simbol yield). Return {simbol: jumlah baris}."""
    syms = [a["yahoo"] for a in cfg["assets"] if a.get("src") == "cnbc"] + list((cfg.get("id_yield_curve") or {}).values())
    got = {}
    for sym in dict.fromkeys(syms):
        try:
            df = fetch_cnbc(sym, years)
        except Exception as e:  # satu simbol gagal tidak menghentikan pipeline
            if issues is not None:
                issues.append({"level": "warn", "source": f"CNBC {sym}", "msg": str(e)[:160]})
            print(f"  ! CNBC {sym}: {e}", flush=True)
            continue
        if df.empty:
            if issues is not None:
                issues.append({"level": "warn", "source": f"CNBC {sym}", "msg": "data kosong"})
            continue
        _put(prices, sym, df["close"], df["high"], df["low"])
        got[sym] = len(df)
    synth(prices, cfg)
    return got


def synth(prices: dict, cfg: dict) -> None:
    """Sisipkan indeks total return SBN sintetis (aset src: sbn) dari kolom yield yang sudah ada di prices['close']."""
    close = prices["close"]
    for a in cfg["assets"]:
        if a.get("src") != "sbn" or a.get("yld") not in close:
            continue
        fx = close[a["fx"]] if a.get("fx") and a["fx"] in close else None
        if a.get("fx") and fx is None:
            continue
        tr = tr_index(close[a["yld"]], float(a.get("tenor", 10)), fx)
        if len(tr):
            _put(prices, a["yahoo"], tr)
        close = prices["close"]


# ------------------------------------------------------------------ ringkasan pasar obligasi Indonesia
def _chg(s: pd.Series, days: int) -> float | None:
    s = s.dropna()
    if len(s) < 2:
        return None
    ref = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
    return None if ref.empty else round(float(s.iloc[-1] - ref.iloc[-1]), 3)


def _pct_rank(s: pd.Series, years: int = 5) -> float | None:
    s = s.dropna()
    s = s[s.index >= s.index[-1] - pd.DateOffset(years=years)] if len(s) else s
    return None if len(s) < 100 else round(float((s < s.iloc[-1]).mean() * 100), 0)


def run(close: pd.DataFrame, cfg: dict, graw: dict | None, ust10: pd.Series | None) -> dict | None:
    curve_cfg = cfg.get("id_yield_curve") or {}
    ys = {float(t): clean_yield(close[s]) for t, s in curve_cfg.items() if s in close and close[s].notna().sum() > 30}
    if not ys:
        return None
    g = graw or {}
    out: dict = {"curve": [], "spreads": {}, "hist": [], "ex": []}
    # BI rate (BIS, harian) & inflasi (BIS, % yoy bulanan)
    bi = None
    for k in ("rate", "rate_m"):
        df = g.get(k)
        if df is not None and "ID" in df and df["ID"].notna().any():
            s = df["ID"].dropna()
            bi = s if bi is None else bi.combine_first(s)
    if bi is not None and len(bi):
        out["bi"] = {"v": round(float(bi.iloc[-1]), 2), "d": str(bi.index[-1].date()), "chg_1y": _chg(bi, 365)}
        out["curve"].append({"tenor": 0, "label": "BI rate", "y": out["bi"]["v"], "d": out["bi"]["d"],
                             "chg_1m": _chg(bi, 30), "chg_3m": _chg(bi, 91), "chg_1y": _chg(bi, 365)})
    cpi = g.get("cpi")
    infl = None
    if cpi is not None and "ID" in cpi and cpi["ID"].notna().any():
        c = cpi["ID"].dropna()
        infl = float(c.iloc[-1])
        out["cpi"] = {"v": round(infl, 2), "d": str(c.index[-1].date())[:7]}
    for t in sorted(ys):
        s = ys[t]
        out["curve"].append({"tenor": t, "label": f"SBN {int(t)}Y", "y": round(float(s.iloc[-1]), 3), "d": str(s.index[-1].date()),
                             "chg_1m": _chg(s, 30), "chg_3m": _chg(s, 91), "chg_1y": _chg(s, 365),
                             "dur": round(mod_duration(float(s.iloc[-1]) / 100, t), 2)})
    y10 = ys.get(10.0)
    sp = out["spreads"]
    if y10 is not None and ust10 is not None and ust10.notna().any():
        j = pd.concat([y10.rename("id"), ust10.dropna().rename("us")], axis=1).sort_index().ffill(limit=3).dropna()
        if len(j):
            s = j["id"] - j["us"]
            sp["vs_ust"] = {"v": round(float(s.iloc[-1]), 3), "chg_3m": _chg(s, 91), "pct_5y": _pct_rank(s)}
    if y10 is not None and 15.0 in ys:
        s = (ys[15.0] - y10).dropna()
        if len(s):
            sp["15y10y"] = {"v": round(float(s.iloc[-1]), 3), "chg_3m": _chg(s, 91)}
    if y10 is not None and bi is not None:
        j = pd.concat([y10.rename("y"), bi.rename("b")], axis=1).sort_index().ffill().dropna()
        if len(j):
            s = j["y"] - j["b"]
            sp["vs_bi"] = {"v": round(float(s.iloc[-1]), 3), "chg_3m": _chg(s, 91)}
    if y10 is not None and infl is not None:
        sp["real10"] = {"v": round(float(y10.iloc[-1]) - infl, 2)}
    # histori 2 tahun mingguan
    cols = {f"y{int(t)}": s for t, s in ys.items()}
    if ust10 is not None:
        cols["ust10"] = ust10
    if bi is not None:
        cols["bi"] = bi
    w = pd.DataFrame(cols).sort_index().ffill(limit=5).resample("W-FRI").last()
    if "bi" in w:
        w["bi"] = w["bi"].ffill()          # BI rate = fungsi tangga, berlaku sampai diubah
    w = w[w.index <= (y10 if y10 is not None else next(iter(ys.values()))).index[-1] + pd.Timedelta(days=6)].iloc[-104:]
    for d, r in w.iterrows():
        out["hist"].append({"d": str(d.date()), **{k: (None if pd.isna(v) else round(float(v), 3)) for k, v in r.items()}})
    # korelasi: IHSG vs SBN 10Y (return mingguan 1 thn) dan Δyield SBN vs rupiah
    sbn = next((a["yahoo"] for a in cfg["assets"] if a.get("src") == "sbn" and not a.get("fx") and a.get("tenor") == 10), None)
    if sbn in close and "^JKSE" in close:
        rr = np.log(close[["^JKSE", sbn]].resample("W-FRI").last()).diff().dropna().iloc[-52:]
        if len(rr) > 30:
            out["corr_ihsg"] = round(float(rr.corr().iloc[0, 1]), 2)
    if y10 is not None and "IDR=X" in close:
        j = pd.concat([y10.resample("W-FRI").last().diff().rename("dy"),
                       np.log(close["IDR=X"].dropna().resample("W-FRI").last()).diff().rename("fx")], axis=1).dropna().iloc[-52:]
        if len(j) > 30:
            out["corr_idr"] = round(float(j.corr().iloc[0, 1]), 2)
    # ringkasan eksekutif (berbasis aturan)
    ex = out["ex"]
    if y10 is not None:
        y = float(y10.iloc[-1])
        c1 = _chg(y10, 30) or 0
        ex.append(f"Yield SBN 10Y {y:.2f}% ({'naik' if c1 > 0 else 'turun' if c1 < 0 else 'tetap'} {abs(c1) * 100:.0f} bp dalam sebulan): "
                  f"{'harga SBN tertekan' if c1 > 0.1 else 'harga SBN menguat' if c1 < -0.1 else 'harga SBN relatif stabil'}.")
    if "vs_ust" in sp:
        v, p = sp["vs_ust"]["v"], sp["vs_ust"]["pct_5y"]
        ex.append(f"Selisih SBN 10Y dengan US Treasury 10Y {v * 100:.0f} bp"
                  + (f", persentil {p:.0f} dalam 5 tahun ({'premi risiko tinggi, menarik bagi asing' if p >= 70 else 'premi tipis, SBN relatif mahal' if p <= 30 else 'kisaran normal'})." if p is not None else "."))
    if "real10" in sp:
        r = sp["real10"]["v"]
        ex.append(f"Yield riil SBN 10Y ≈ {r:.2f}% (yield − inflasi {infl:.2f}%): "
                  + ("positif besar, imbal hasil riil menarik." if r >= 3 else "positif." if r > 0 else "negatif, inflasi menggerus kupon."))
    if "vs_bi" in sp:
        v = sp["vs_bi"]["v"]
        ex.append(f"SBN 10Y {'di atas' if v >= 0 else 'di bawah'} BI rate {abs(v) * 100:.0f} bp: "
                  + ("kurva normal, pasar tidak memperkirakan pemangkasan besar." if v >= 0.75 else "kurva datar, pasar memperkirakan BI rate turun." if v >= 0 else "kurva terbalik."))
    return out
