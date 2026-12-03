"""Ambil data mentah: FRED, CFTC COT, harga (Yahoo Finance)."""
from __future__ import annotations

import io
import os
import time

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "macro-terminal/0.1 (personal research)"}


_HOST_FAILS: dict[str, int] = {}   # host -> jumlah request gagal berturut-turut
_HOST_GIVE_UP = 3                   # setelah 3 gagal beruntun, host dilewati (hemat waktu run)


def _get(url: str, params: dict | None = None, tries: int = 2, timeout=(10, 30)) -> requests.Response:
    host = url.split("/")[2]
    if _HOST_FAILS.get(host, 0) >= _HOST_GIVE_UP:
        raise RuntimeError(f"{host} dilewati: {_HOST_GIVE_UP} request sebelumnya gagal")
    last = None
    for i in range(tries):
        t0 = time.time()
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                _HOST_FAILS[host] = 0
                return r
            last = RuntimeError(f"HTTP {r.status_code} {url}")
        except requests.RequestException as e:  # network hiccup
            last = e
        print(f"  ! {host} percobaan {i + 1} gagal ({time.time() - t0:.0f}s): {last}", flush=True)
        if i + 1 < tries:
            time.sleep(2 * (i + 1))
    _HOST_FAILS[host] = _HOST_FAILS.get(host, 0) + 1
    raise last  # type: ignore[misc]


# ---------------------------------------------------------------- FRED
def fetch_fred(series_id: str, start: str = "2008-01-01") -> pd.Series:
    """Seri FRED. Pakai API kalau FRED_API_KEY ada, kalau tidak pakai CSV publik (tanpa key)."""
    key = os.getenv("FRED_API_KEY")
    if key:
        r = _get(
            "https://api.stlouisfed.org/fred/series/observations",
            {"series_id": series_id, "api_key": key, "file_type": "json", "observation_start": start},
        )
        obs = r.json()["observations"]
        s = pd.Series({o["date"]: o["value"] for o in obs})
    else:
        r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": series_id, "cosd": start})
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip() for c in df.columns]
        date_col = df.columns[0]  # 'observation_date' (baru) atau 'DATE' (lama)
        s = pd.Series(df[series_id].values, index=df[date_col].values)
    s.index = pd.to_datetime(s.index)
    s = pd.to_numeric(s.replace(".", np.nan), errors="coerce").dropna()
    s.name = series_id
    return s.sort_index()


def fetch_fred_calendar(days_ahead: int = 21) -> list[dict]:
    """Kalender rilis penting dari FRED (butuh FRED_API_KEY). Tanpa key -> list kosong."""
    key = os.getenv("FRED_API_KEY")
    if not key:
        return []
    today = pd.Timestamp.utcnow().normalize().tz_localize(None)
    r = _get(
        "https://api.stlouisfed.org/fred/releases/dates",
        {
            "api_key": key,
            "file_type": "json",
            "realtime_start": today.strftime("%Y-%m-%d"),
            "realtime_end": (today + pd.Timedelta(days=days_ahead)).strftime("%Y-%m-%d"),
            "include_release_dates_with_no_data": "true",
            "limit": 1000,
            "sort_order": "asc",
        },
    )
    wanted = {
        "Consumer Price Index": "CPI",
        "Employment Situation": "NFP / Employment",
        "Gross Domestic Product": "GDP",
        "Personal Income and Outlays": "PCE",
        "H.4.1 Factors Affecting Reserve Balances": "Fed balance sheet (H.4.1)",
        "Producer Price Index": "PPI",
        "Advance Monthly Sales for Retail and Food Services": "Retail sales",
        "FOMC Press Release": "FOMC",
    }
    out = []
    for item in r.json().get("release_dates", []):
        name = item.get("release_name", "")
        for k, label in wanted.items():
            if name.startswith(k):
                out.append({"date": item["date"], "event": label})
    # unik + urut
    seen, uniq = set(), []
    for e in sorted(out, key=lambda x: x["date"]):
        if (e["date"], e["event"]) not in seen:
            seen.add((e["date"], e["event"]))
            uniq.append(e)
    return uniq


# ---------------------------------------------------------------- CFTC COT
COT_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"  # Legacy - Futures Only


def fetch_cot(code: str, weeks: int = 520) -> pd.DataFrame:
    """Posisi noncommercial (spekulan) untuk satu kontrak. Kolom: net, oi, net_pct_oi."""
    r = _get(
        COT_URL,
        {
            "$where": f"cftc_contract_market_code='{code}'",
            "$order": "report_date_as_yyyy_mm_dd DESC",
            "$limit": weeks,
        },
    )
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    cols = {c.lower(): c for c in df.columns}

    def col(*names):
        for n in names:
            if n in cols:
                return cols[n]
        raise KeyError(f"COT kolom tidak ditemukan: {names}")

    d = pd.to_datetime(df[col("report_date_as_yyyy_mm_dd")])
    lng = pd.to_numeric(df[col("noncomm_positions_long_all")], errors="coerce")
    sht = pd.to_numeric(df[col("noncomm_positions_short_all")], errors="coerce")
    oi = pd.to_numeric(df[col("open_interest_all")], errors="coerce")
    out = pd.DataFrame({"net": lng - sht, "oi": oi}, index=d).sort_index()
    out = out.dropna(subset=["net", "oi"])  # baris CFTC yang kolom posisinya kosong
    out = out[out["oi"] > 0]
    out = out[~out.index.duplicated(keep="last")]
    out["net_pct_oi"] = out["net"] / out["oi"]
    return out


# ---------------------------------------------------------------- Harga
def fetch_prices(tickers: list[str], years: int = 12) -> dict[str, pd.DataFrame]:
    """OHLC harian dari Yahoo Finance (yfinance). Return dict {'close','high','low'} -> DataFrame (kolom = ticker)."""
    import yfinance as yf

    tickers = sorted(set(tickers))
    data = yf.download(
        tickers=tickers,
        period=f"{years}y",
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
        timeout=30,
    )
    out = {}
    for field in ("Close", "High", "Low"):
        f = data[field]
        if isinstance(f, pd.Series):
            f = f.to_frame(tickers[0])
        f.index = pd.to_datetime(f.index).tz_localize(None)
        out[field.lower()] = f.sort_index()
    return out
