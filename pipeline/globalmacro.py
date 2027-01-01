"""Makro global (tanpa API key): suku bunga & inflasi bank sentral (BIS), neraca bank sentral (BIS),
dan likuiditas bank sentral global dalam USD.

Sumber:
  BIS WS_CBPOL    suku bunga kebijakan harian
  BIS WS_LONG_CPI CPI y/y bulanan (unit 771)
  BIS WS_CBTA     total aset bank sentral bulanan, miliar USD
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

BIS = "https://stats.bis.org/api/v1/data"


def _bis(flow: str, key: str, start: str, get) -> pd.DataFrame:
    r = get(f"{BIS}/{flow}/{key}/all", {"startPeriod": start, "format": "csv"}, timeout=(10, 90))
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    return df.dropna(subset=["OBS_VALUE"])


def _cached(path: Path) -> tuple[pd.DataFrame, str] | None:
    """Data run sebelumnya + tanggal ambilnya (waktu tulis disimpan sebagai nama index di CSV)."""
    try:
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index)
        return (df, str(df.index.name)) if len(df) else None
    except Exception:
        return None


def fetch(areas: list[str], get, cache_dir: Path, issues: list[dict]) -> dict:
    """get = fetch._get (retry + skip host mati). Return dict DataFrame (kolom = kode negara BIS).
    Tiap seri diambil terpisah; yang gagal memakai data run sebelumnya (.state/bis), jadi gangguan BIS
    tidak mengosongkan makro global dan likuiditas bank sentral."""
    a = "+".join(areas)
    cache_dir.mkdir(parents=True, exist_ok=True)
    flows = {
        "rate": ("suku bunga harian", "WS_CBPOL", f"D.{a}", "2023-01-01"),
        # histori panjang (bulanan) untuk carry forex di model kuant; kalau kosong, carry pakai histori harian
        "rate_m": ("suku bunga bulanan", "WS_CBPOL", f"M.{a}", "2005-01"),
        "cpi": ("inflasi", "WS_LONG_CPI", f"M.{a}.771", "2022-01"),
        "cbta": ("neraca bank sentral", "WS_CBTA", f"M.{a}..USD.", "2007-01"),
    }
    out = {}
    for k, (label, flow, key, start) in flows.items():
        path = cache_dir / f"{k}.csv"
        try:
            d = _bis(flow, key, start, get)
            if d.empty:
                raise RuntimeError("respons kosong")
            df = d.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE", aggfunc="last")
            df.index = pd.to_datetime(df.index)
            out[k] = df.sort_index()
            out[k].to_csv(path, index_label=str(pd.Timestamp.utcnow().date()))
        except Exception as e:
            old = _cached(path)
            if old:
                out[k] = old[0]
            issues.append({"level": "warn", "source": f"BIS {label}",
                           "msg": (f"gagal diambil, pakai data run {old[1]}" if old else "gagal diambil, belum ada data cadangan")
                           + f" ({str(e)[:120]})"})
    return out


def global_cb_assets(raw: dict, walcl: pd.Series | None, banks: list[str]) -> pd.Series | None:
    """Total aset bank sentral utama (triliun USD), mingguan. Fed pakai H.4.1 mingguan kalau ada,
    bank lain pakai BIS bulanan (di-ffill, nilai bulan = akhir bulan)."""
    cb = raw.get("cbta")
    if cb is None or cb.empty:
        return None
    cols = [b for b in banks if b in cb.columns]
    m = cb[cols].copy()
    m.index = m.index + pd.offsets.MonthEnd(0)
    idx = pd.date_range(m.index.min(), pd.Timestamp.utcnow().tz_localize(None), freq="W-WED")
    w = m.reindex(m.index.union(idx)).ffill().reindex(idx)
    if walcl is not None and len(walcl) and "US" in banks:
        # BIS WS_CBTA tidak memuat Fed: pakai H.4.1 mingguan (juta -> miliar USD)
        fed = walcl.resample("W-WED").last().reindex(idx).ffill() / 1e3
        w["US"] = fed.combine_first(w["US"]) if "US" in w else fed
    tot = w.sum(axis=1, min_count=max(1, w.shape[1] - 1)) / 1e3  # miliar -> triliun
    return tot.dropna()


def table(raw: dict, countries: list[dict], close: pd.DataFrame, walcl: pd.Series | None = None) -> list[dict]:
    """Ringkasan per negara: suku bunga, inflasi, suku bunga riil, neraca BS, saham & mata uang 1 bulan."""
    rate, cpi, cbta = raw.get("rate"), raw.get("cpi"), raw.get("cbta")
    if cbta is not None and walcl is not None and len(walcl) and "US" not in cbta:
        cbta = cbta.copy()
        fed = walcl.resample("ME").last() / 1e3  # juta -> miliar USD, akhir bulan
        fed.index = fed.index.to_period("M").to_timestamp()
        cbta = cbta.reindex(cbta.index.union(fed.index))
        cbta["US"] = fed

    def last(df, c):
        if df is None or c not in df:
            return None, None
        s = df[c].dropna()
        return (float(s.iloc[-1]), s.index[-1]) if len(s) else (None, None)

    def chg(df, c, days):
        if df is None or c not in df:
            return None
        s = df[c].dropna()
        if len(s) < 2:
            return None
        prev = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
        return None if prev.empty else float(s.iloc[-1] - prev.iloc[-1])

    def px1m(t, inv=False):
        if not t or t not in close:
            return None
        s = close[t].dropna()
        if len(s) < 22:
            return None
        r = float(s.iloc[-1] / s.iloc[-22] - 1)
        return round((1 / (1 + r) - 1 if inv else r) * 100, 2)

    rows = []
    for c in countries:
        k = c["bis"]
        r, rd = last(rate, k)
        p, pd_ = last(cpi, k)
        b, bd = last(cbta, k)
        b12 = None
        if cbta is not None and k in cbta:
            s = cbta[k].dropna()
            if len(s) > 12:
                b12 = round(float(s.iloc[-1] / s.iloc[-13] - 1) * 100, 1)
        rows.append({
            "code": k, "name": c["name"], "flag": c.get("flag", ""),
            "rate": None if r is None else round(r, 2), "rate_date": None if rd is None else str(rd.date()),
            "rate_chg_3m": None if chg(rate, k, 91) is None else round(chg(rate, k, 91), 2),
            "cpi": None if p is None else round(p, 2), "cpi_date": None if pd_ is None else str(pd_.date())[:7],
            "real": None if (r is None or p is None) else round(r - p, 2),
            "cb_assets_bn": None if b is None else round(b, 0), "cb_date": None if bd is None else str(bd.date())[:7],
            "cb_chg_12m": b12,
            "eq": c.get("equity"), "eq_1m": px1m(c.get("equity")),
            "fx": c.get("fx"), "fx_1m": px1m(c.get("fx"), c.get("fx_invert", False)),
        })
    return rows


def demo_raw(countries: list[dict], seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.utcnow().tz_localize(None).normalize()
    d = pd.bdate_range(end=end, periods=500)
    mth = pd.date_range(end=end - pd.offsets.MonthBegin(2), periods=230, freq="MS")
    rate, cpi, cb = {}, {}, {}
    for i, c in enumerate(countries):
        k = c["bis"]
        base = rng.uniform(0.25, 11)
        rate[k] = np.round(base + np.cumsum(rng.choice([0, 0, 0, -0.25, 0.25], len(d), p=[.97, .0, .0, .015, .015])), 2)
        cpi[k] = np.clip(base * 0.6 + np.cumsum(rng.normal(0, 0.15, len(mth))) * 0.2, -1, 12)
        cb[k] = np.abs(rng.uniform(200, 7000) * np.exp(np.cumsum(rng.normal(0.004, 0.02, len(mth)))))
    R = pd.DataFrame(rate, index=d)
    rm = pd.DataFrame({k: np.clip(R[k].iloc[0] + np.cumsum(rng.normal(0, 0.15, len(mth))), 0, 25) for k in R}, index=mth)
    return {"rate": R, "rate_m": rm, "cpi": pd.DataFrame(cpi, index=mth), "cbta": pd.DataFrame(cb, index=mth)}
