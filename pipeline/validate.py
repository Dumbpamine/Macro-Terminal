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


def check_units(net_liq_musd: float) -> list[dict]:
    """Sanity check satuan Net Fed Liquidity (harusnya triliunan USD = jutaan dlm juta USD)."""
    if not (1.5e6 < net_liq_musd < 12e6):
        return [_issue("error", "NetLiq", f"nilai {net_liq_musd:,.0f} juta USD di luar rentang wajar, cek satuan")]
    return []


# ------------------------------------------------------------------ pembersihan harga
LEVEL_TICKERS = {"^TNX", "^VIX", "^VIX9D", "^VIX3M", "^VIX6M", "^MOVE", "^FVX", "^IRX", "^TYX"}
STUCK_RUN = 5          # ≥5 hari bursa berturut-turut dengan harga persis sama = kuotasi basi
TICK_Z = 8.0           # lonjakan > 8σ (σ robust) ...
TICK_MIN = 0.04        # ... dan > 4% ...
TICK_REVERT = 0.8      # ... yang berbalik ≥80% di hari berikutnya = tick salah (bukan gerak pasar)
GAP_BDAYS = 7          # bolong > 7 hari bursa dilaporkan (libur panjang Imlek/Golden Week ±5–6 hari)


def _robust_sd(r: pd.Series, win: int = 250) -> pd.Series:
    """σ robust dari median absolute deviation (×1,4826), hanya dari data sebelum hari itu (tanpa look-ahead)."""
    mad = (r - r.rolling(win, min_periods=40).median()).abs().rolling(win, min_periods=40).median()
    sd = (1.4826 * mad).shift(1)
    return sd.fillna(r.abs().expanding(min_periods=20).median().shift(1) * 1.4826)


def clean_prices(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, crypto: set[str], now: pd.Timestamp,
                 sigma_flag: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], dict]:
    """Bersihkan harga harian Yahoo sebelum masuk model. Return (close, high, low, isu, laporan per ticker).

    Yang diperbaiki (diganti NaN, tidak diisi tebakan):
      - tanggal duplikat / zona waktu / jam: indeks dinormalisasi ke tanggal, baris terakhir yang dipakai
      - tanggal di masa depan (selisih jam server)
      - harga ≤ 0 (mis. WTI 20 Apr 2020) atau tidak terhingga
      - baris akhir pekan untuk aset non-crypto (Yahoo kadang menyalin harga Jumat)
      - kuotasi basi: ≥5 hari bursa berturut-turut dengan harga persis sama (hari ke-2 dst dibuang)
      - tick salah: lonjakan >8σ (σ robust atau σ 20 hari, mana yang lebih besar) dan >4% yang berbalik ≥80% esok harinya
      - high/low yang tidak memuat close (high = max(high, close), low = min(low, close))
    Yang hanya dilaporkan: lonjakan besar yang tidak berbalik, bolong data, data basi."""
    issues: list[dict] = []
    report: dict = {}

    def norm(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize() if getattr(df.index, "tz", None) is None \
            else pd.to_datetime(df.index).tz_convert(None).normalize()
        return df[~df.index.duplicated(keep="last")].sort_index()

    close, high, low = norm(close), norm(high), norm(low)
    close = close[close.index <= now.normalize() + pd.Timedelta(days=1)]
    close = close.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    high, low = high.reindex(close.index), low.reindex(close.index)
    wkend = close.index.dayofweek >= 5
    for c in close.columns:
        s = close[c]
        rep = {"raw": int(s.notna().sum())}
        if c in LEVEL_TICKERS:   # yield / indeks vol: level, bukan harga. Hanya buang akhir pekan & nilai mustahil
            bad = s.notna() & ((s < -5) | (s > 200))
            close.loc[bad, c] = np.nan
            close.loc[wkend & close[c].notna(), c] = np.nan
            s = close[c].dropna()
            if not s.empty and (now - s.index[-1]).days > STALE_DAYS["daily"]:
                issues.append(_issue("warn", c, f"data terakhir {s.index[-1].date()}"))
            continue
        nonpos = s.notna() & (s <= 0)
        rep["nonpos"] = int(nonpos.sum())
        s = s.mask(nonpos)
        if c not in crypto:
            we = wkend & s.notna()
            rep["weekend"] = int(we.sum())
            s = s.mask(we)
        # kuotasi basi: run harga identik
        v = s.dropna()
        run_id = (v != v.shift()).cumsum()
        run_len = v.groupby(run_id).transform("size")
        pos_in_run = v.groupby(run_id).cumcount()
        stuck = v[(run_len >= STUCK_RUN) & (pos_in_run > 0)].index
        rep["stuck"] = int(len(stuck))
        s.loc[stuck] = np.nan
        # tick salah (dua putaran: tick ganda yang berdekatan)
        ticks = 0
        for _ in range(2):
            v = s.dropna()
            if len(v) < 60:
                break
            r = np.log(v).diff()
            # σ lokal: max(σ robust 1 thn, σ realisasi 20 hari sebelumnya). Di pasar panik (mis. Maret 2020) gerak
            # besar yang berbalik adalah gerak asli, jadi ambangnya ikut naik.
            sd = np.maximum(_robust_sd(r), r.rolling(20, min_periods=10).std().shift(1).fillna(0))
            nxt = r.shift(-1)
            bad = (r.abs() > np.maximum(TICK_Z * sd, TICK_MIN)) & (np.sign(nxt) == -np.sign(r)) & (nxt.abs() >= TICK_REVERT * r.abs())
            bad &= sd.notna()
            if not bad.any():
                break
            ticks += int(bad.sum())
            rep.setdefault("tick_dates", []).extend(str(d.date()) for d in bad[bad].index)
            s.loc[bad[bad].index] = np.nan
        rep["ticks"] = ticks
        close[c] = s
        v = s.dropna()
        if v.empty:
            issues.append(_issue("error", c, "harga kosong"))
            report[c] = rep
            continue
        # laporan: lonjakan yang tersisa, bolong, basi
        r = np.log(v).diff().dropna()
        z = (r / _robust_sd(r).reindex(r.index)).abs()
        spikes = z[z > sigma_flag]
        rep["big_moves"] = int(len(spikes))
        recent_sp = spikes[spikes.index >= now - pd.Timedelta(days=30)]
        if len(recent_sp):   # gerak ekstrem lama (mis. Maret 2020) sudah diketahui; yang baru perlu dicek
            issues.append(_issue("warn", c, f"gerak >{sigma_flag:.0f}σ yang tidak berbalik pada {recent_sp.index[-1].date()}, dibiarkan (bisa gerak pasar asli), cek data"))
        bd = np.busday_count(v.index[:-1].values.astype("datetime64[D]"), v.index[1:].values.astype("datetime64[D]")) if len(v) > 1 else np.array([0])
        rep["max_gap_bd"] = int(bd.max()) if len(bd) else 0
        rep["gaps"] = int((bd > GAP_BDAYS).sum())
        recent = int(((bd > GAP_BDAYS) & (v.index[1:] >= now - pd.Timedelta(days=365))).sum()) if len(v) > 1 else 0
        # kelengkapan = jumlah data 12 bulan terakhir dibanding median per tahun di histori aset itu sendiri
        # (libur bursa tiap negara otomatis ikut terhitung, jadi 100% = normal)
        yr = pd.Series(1, index=v.index).groupby(((now - v.index).days // 365)).sum()
        full = yr[yr.index >= 1].iloc[:-1] if len(yr) > 2 else yr[yr.index >= 1]
        ref = float(full.median()) if len(full) else None
        rep["coverage"] = round(min(1.0, float(yr.get(0, 0)) / ref) * 100, 1) if ref else None
        rep.update(first=str(v.index[0].date()), last=str(v.index[-1].date()), obs=int(len(v)))
        age = (now - v.index[-1]).days
        if age > STALE_DAYS["daily"]:
            issues.append(_issue("warn", c, f"harga terakhir {v.index[-1].date()} ({age} hari lalu)"))
        if recent:
            issues.append(_issue("warn", c, f"{recent} bolong data >{GAP_BDAYS} hari bursa dalam 12 bulan terakhir"))
        fixed = rep["nonpos"] + rep.get("weekend", 0) + rep["stuck"] + rep["ticks"]
        if fixed:
            parts = [f"{rep[k]} {lab}" for k, lab in (("ticks", "tick salah"), ("stuck", "harga basi berulang"),
                                                     ("weekend", "baris akhir pekan"), ("nonpos", "harga ≤ 0")) if rep.get(k)]
            rep["fixed"] = fixed
            rep["note"] = "dibersihkan: " + ", ".join(parts)
        report[c] = rep
    # high/low konsisten dengan close
    hi = high.where(high.notna(), close)
    lo = low.where(low.notna(), close)
    hi = np.fmax(hi, close).where(close.notna())
    lo = np.fmin(lo, close).where(close.notna())
    lo = lo.where(lo > 0, close)
    close = close.dropna(how="all")
    return close, hi.reindex(close.index), lo.reindex(close.index), issues, report


def check_series_values(s: pd.Series, source: str, now: pd.Timestamp, sigma_flag: float = 12.0) -> tuple[pd.Series, list[dict]]:
    """Seri makro: buang tanggal duplikat & tanggal masa depan, laporkan lompatan yang tidak wajar."""
    out: list[dict] = []
    if s is None or s.dropna().empty:
        return s, out
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    fut = s.index > now + pd.Timedelta(days=2)
    if fut.any():
        out.append(_issue("warn", source, f"{int(fut.sum())} observasi bertanggal masa depan dibuang"))
        s = s[~fut]
    d = s.diff().dropna()
    if len(d) > 60:
        mad = (d - d.median()).abs().median() * 1.4826
        if mad > 0:
            big = d[(d - d.median()).abs() > sigma_flag * mad]
            if len(big) and big.index[-1] >= s.index[-1] - pd.Timedelta(days=30):
                out.append(_issue("warn", source, f"lompatan tidak wajar {big.iloc[-1]:+.4g} pada {big.index[-1].date()}, cek sumber"))
    return s, out


def cross_check(fred: dict, close: pd.DataFrame) -> list[dict]:
    """Bandingkan dua sumber untuk angka yang sama (beda jauh = salah satu sumber bermasalah)."""
    out: list[dict] = []
    pairs = (("DGS10", "^TNX", 0.15, "Yield 10Y"),)
    for sid, tk, tol, lab in pairs:
        a, b = fred.get(sid), close.get(tk) if tk in close else None
        if a is None or b is None:
            continue
        j = pd.concat([a.rename("a"), b.dropna().rename("b")], axis=1, join="inner").dropna().iloc[-20:]
        if len(j) < 5:
            continue
        diff = float((j["a"] - j["b"]).abs().median())
        if diff > tol:
            out.append(_issue("warn", lab, f"{sid} vs {tk} beda median {diff:.2f} poin (20 hari terakhir), cek sumber"))
    return out
