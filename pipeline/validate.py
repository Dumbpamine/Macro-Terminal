"""Validasi data sebelum masuk model. Hasilnya daftar isu yang ditampilkan di dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Batas basi (hari kalender) per frekuensi
STALE_DAYS = {"daily": 6, "weekly": 12, "monthly": 80}  # seri bulanan bertanggal awal bulan + jeda rilis ±6 minggu

FRED_FREQ = {
    "WALCL": "weekly", "WDTGAL": "weekly", "RRPONTSYD": "daily", "DFII10": "daily",
    "DGS10": "daily", "DGS2": "daily", "DTWEXBGS": "daily", "BAMLH0A0HYM2": "daily",
    "SOFR": "daily", "IORB": "daily", "CPIAUCSL": "monthly", "INDPRO": "monthly",
}


def _issue(level: str, source: str, msg: str) -> dict:
    return {"level": level, "source": source, "msg": msg}


def check_series(s: pd.Series, source: str, freq: str, now: pd.Timestamp) -> list[dict]:
    out: list[dict] = []
    if s is None or s.dropna().empty:
        return [_issue("error", source, "data kosong")]
    s = s.dropna()
    age = (now - s.index[-1]).days
    if age > STALE_DAYS[freq]:
        out.append(_issue("warn", source, f"data terakhir {s.index[-1].date()} ({age} hari lalu)"))
    if s.index.duplicated().any():
        out.append(_issue("warn", source, "ada tanggal duplikat (sudah dibuang)"))
    return out


def check_prices(px: pd.DataFrame, now: pd.Timestamp, sigma_flag: float = 10.0) -> tuple[pd.DataFrame, list[dict]]:
    """Tandai lonjakan > sigma_flag sigma (tidak dihapus, hanya dilaporkan) + data basi."""
    issues: list[dict] = []
    px = px[~px.index.duplicated(keep="last")].sort_index()
    for c in px.columns:
        s = px[c].dropna()
        if c in ("^TNX", "^VIX", "^VIX9D", "^VIX3M", "^VIX6M", "^MOVE", "^FVX", "^IRX"):  # level, bukan harga: cek basi saja
            if not s.empty and (now - s.index[-1]).days > STALE_DAYS["daily"]:
                issues.append(_issue("warn", c, f"data terakhir {s.index[-1].date()}"))
            continue
        if s.empty:
            issues.append(_issue("error", c, "harga kosong"))
            continue
        r = np.log(s).diff().dropna()
        sd = r.rolling(250, min_periods=60).std()
        z = (r / sd).abs()
        spikes = z[z > sigma_flag]
        if len(spikes):
            d = spikes.index[-1].date()
            issues.append(_issue("warn", c, f"{len(spikes)} lonjakan >{sigma_flag:.0f}σ (terakhir {d}), cek data"))
        age = (now - s.index[-1]).days
        if age > STALE_DAYS["daily"]:
            issues.append(_issue("warn", c, f"harga terakhir {s.index[-1].date()} ({age} hari lalu)"))
    return px, issues


def check_units(net_liq_musd: float) -> list[dict]:
    """Sanity check satuan Net Fed Liquidity (harusnya triliunan USD = jutaan dlm juta USD)."""
    if not (1.5e6 < net_liq_musd < 12e6):
        return [_issue("error", "NetLiq", f"nilai {net_liq_musd:,.0f} juta USD di luar rentang wajar, cek satuan")]
    return []
