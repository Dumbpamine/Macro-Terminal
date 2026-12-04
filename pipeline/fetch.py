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
        # CSV publik sering timeout dari runner GitHub (IP cloud). Cukup 1 percobaan singkat,
        # setelah itu run.py memakai cache seri dari run sebelumnya.
        try:
            r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": series_id, "cosd": start},
                     tries=1, timeout=(10, 20))
        except Exception:
            _HOST_FAILS["fred.stlouisfed.org"] = _HOST_GIVE_UP  # sekali gagal, seri lain langsung ke cadangan
            raise
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip() for c in df.columns]
        date_col = df.columns[0]  # 'observation_date' (baru) atau 'DATE' (lama)
        s = pd.Series(df[series_id].values, index=df[date_col].values)
    s.index = pd.to_datetime(s.index)
    s = pd.to_numeric(s.replace(".", np.nan), errors="coerce").dropna()
    s.name = series_id
    return s.sort_index()


# ---------------------------------------------------------------- Cadangan FRED (tanpa API key)
# Sumber resmi yang bisa diakses dari runner GitHub. Satuan disamakan dengan seri FRED aslinya.
DDP = "https://www.federalreserve.gov/datadownload/Output.aspx"
DDP_PACKAGES = {  # paket siap-pakai Fed Data Download Program
    "H41": "ccfdc0c8cb86be87af324da79a6f8826",  # H.4.1 Tabel 5 (neraca konsolidasi), juta USD
    "H15": "bf17364827e38702b42a58cf8eaa3f78",  # Treasury constant maturities, %
    "H10": "122e3bcb627e8e53f1bf72a1a09cfb81",  # indeks dolar harian
}
FALLBACK = {
    "WALCL": ("ddp", "H41", "RESPPMA_N.WW"),
    "WDTGAL": ("ddp", "H41", "RESPPLLDT_N.WW"),
    "DGS10": ("ddp", "H15", "RIFLGFCY10_N.B"),
    "DGS2": ("ddp", "H15", "RIFLGFCY02_N.B"),
    "DTWEXBGS": ("ddp", "H10", "JRXWTFB_N.B"),
    "RRPONTSYD": ("nyfed_rrp",),
    "SOFR": ("nyfed_sofr",),
    "DFII10": ("dbnomics", "FED/H15/RIFLGFCY10_XII_N.B"),
    "INDPRO": ("dbnomics", "FED/G17_IP_MARKET_GROUPS/IP.B50001.S"),
    "CPIAUCSL": ("bls", "CUSR0000SA0"),
}
_DDP_CACHE: dict[str, pd.DataFrame] = {}


DDP_LASTOBS = {"H41": 1000, "H15": 5000, "H10": 5000}  # ±19 tahun; nilai lebih besar dibalas kosong


def _ddp_package(rel: str) -> pd.DataFrame:
    if rel not in _DDP_CACHE:
        lastobs = DDP_LASTOBS[rel]
        r = _get(DDP, {"rel": rel, "series": DDP_PACKAGES[rel], "lastobs": lastobs, "from": "", "to": "",
                       "filetype": "csv", "label": "include", "layout": "seriescolumn", "type": "package"},
                 timeout=(10, 60))
        lines = r.text.lstrip("\ufeff").splitlines()
        hdr = next((i for i, ln in enumerate(lines) if ln.startswith('"Time Period"')), None)
        if hdr is None:
            raise RuntimeError(f"Fed DDP {rel}: respons tanpa header data ({len(r.text)} byte)")
        df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), index_col=0, na_values=["ND", "NA", "NC"])
        df.index = pd.to_datetime(df.index)
        _DDP_CACHE[rel] = df
    return _DDP_CACHE[rel]


def fetch_fallback(series_id: str, start: str = "2008-01-01") -> pd.Series:
    """Ambil seri FRED dari sumber aslinya (Fed DDP, NY Fed, BLS, DBnomics). KeyError kalau tidak ada cadangan."""
    kind, *arg = FALLBACK[series_id]
    if kind == "ddp":
        s = _ddp_package(arg[0])[arg[1]]
    elif kind == "nyfed_rrp":
        r = _get("https://markets.newyorkfed.org/api/rp/reverserepo/propositions/search.json",
                 {"startDate": max(start, "2013-09-23")}, timeout=(10, 60))
        ops = r.json()["repo"]["operations"]
        s = pd.Series({o["operationDate"]: o.get("totalAmtAccepted", 0) / 1e9 for o in ops})  # USD -> miliar
        s = s.groupby(level=0).sum()  # hari dengan 2 operasi (2014-2015)
    elif kind == "nyfed_sofr":
        r = _get("https://markets.newyorkfed.org/api/rates/secured/sofr/search.json",
                 {"startDate": max(start, "2018-04-02")}, timeout=(10, 60))
        s = pd.Series({x["effectiveDate"]: x["percentRate"] for x in r.json()["refRates"]})
    elif kind == "dbnomics":
        r = _get(f"https://api.db.nomics.world/v22/series/{arg[0]}", {"observations": 1}, timeout=(10, 60))
        doc = r.json()["series"]["docs"][0]
        s = pd.Series(doc["value"], index=doc["period"])
    elif kind == "bls":  # API v1 tanpa key: maks 10 tahun per request
        y0, y1 = int(start[:4]), pd.Timestamp.utcnow().year
        vals = {}
        for a in range(y0, y1 + 1, 10):
            r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/", headers=UA, timeout=(10, 60),
                              json={"seriesid": [arg[0]], "startyear": str(a), "endyear": str(min(a + 9, y1))})
            j = r.json()
            if j.get("status") != "REQUEST_SUCCEEDED":
                raise RuntimeError(f"BLS: {j.get('message')}")
            for o in j["Results"]["series"][0]["data"]:
                if o["period"].startswith("M") and o["period"] != "M13":
                    vals[f"{o['year']}-{o['period'][1:]}-01"] = o["value"]
        s = pd.Series(vals)
    else:
        raise KeyError(series_id)
    s.index = pd.to_datetime(s.index)
    s = pd.to_numeric(s.replace(["NA", "ND", "."], np.nan), errors="coerce").dropna()
    s = s[s.index >= start]
    if s.empty:
        raise RuntimeError(f"cadangan {kind} untuk {series_id} kosong")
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
    # Yahoo kadang mengembalikan kolom kosong untuk 1-2 ticker; coba ulang satu per satu
    empty = [t for t in tickers if t not in out["close"] or out["close"][t].dropna().empty]
    for t in empty:
        try:
            d = yf.download(t, period=f"{years}y", interval="1d", auto_adjust=False, progress=False, timeout=30)
            if d.empty:
                continue
            d.index = pd.to_datetime(d.index).tz_localize(None)
            for field in ("Close", "High", "Low"):
                col = d[field]
                col = col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col
                out[field.lower()] = out[field.lower()].combine_first(col.rename(t).to_frame())
            print(f"  ulang {t}: OK", flush=True)
        except Exception as e:
            print(f"  ulang {t} gagal: {e}", flush=True)
    return out
