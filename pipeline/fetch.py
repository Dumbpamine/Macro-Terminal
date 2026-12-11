"""Ambil data mentah: FRED, CFTC COT, harga (Yahoo Finance)."""
from __future__ import annotations

import io
import json
import os
import time

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "macro-terminal/0.2 (personal research)"}
# fredgraph.csv di belakang CDN yang suka menahan user-agent non-browser
BROWSER_UA = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
}


_HOST_FAILS: dict[str, int] = {}   # host -> jumlah request gagal berturut-turut
_HOST_GIVE_UP = 3                   # setelah 3 gagal beruntun, host dilewati (hemat waktu run)


def _get(url: str, params: dict | None = None, tries: int = 2, timeout=(10, 30), headers: dict | None = None) -> requests.Response:
    host = url.split("/")[2]
    if _HOST_FAILS.get(host, 0) >= _HOST_GIVE_UP:
        raise RuntimeError(f"{host} dilewati: {_HOST_GIVE_UP} request sebelumnya gagal")
    last = None
    for i in range(tries):
        t0 = time.time()
        try:
            r = requests.get(url, params=params, headers=headers or UA, timeout=timeout)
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
                     headers=BROWSER_UA, tries=1, timeout=(10, 20))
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
    # .values: tanpa ini pandas me-reindex Series (RangeIndex) ke tanggal -> semua NaN
    out = pd.DataFrame({"net": (lng - sht).values, "oi": oi.values}, index=pd.DatetimeIndex(d.values)).sort_index()
    out = out.dropna(subset=["net", "oi"])  # baris CFTC yang kolom posisinya kosong
    out = out[out["oi"] > 0]
    out = out[~out.index.duplicated(keep="last")]
    out["net_pct_oi"] = out["net"] / out["oi"]
    return out


# ---------------------------------------------------------------- Harga
def fetch_prices(tickers: list[str], years: int = 12) -> dict[str, pd.DataFrame]:
    """OHLC + Adj Close (termasuk dividen/kupon) harian dari Yahoo Finance. threads=False (cache sqlite yfinance bisa 'database is locked'),
    lalu ticker yang gagal dicoba ulang satu per satu."""
    import yfinance as yf

    tickers = sorted(set(tickers))

    def dl(tks):
        d = yf.download(tickers=tks, period=f"{years}y", interval="1d", auto_adjust=False,
                        progress=False, group_by="column", threads=False)
        out = {}
        for field in ("Close", "High", "Low", "Adj Close"):
            f = d[field] if field in d else pd.DataFrame()
            if isinstance(f, pd.Series):
                f = f.to_frame(tks[0])
            f.index = pd.to_datetime(f.index).tz_localize(None)
            out[field.lower().replace(" ", "_")] = f
        return out

    out = dl(tickers)
    missing = [t for t in tickers if t not in out["close"] or out["close"][t].dropna().empty]
    for t in missing:
        time.sleep(1.0)
        try:
            one = dl([t])
            for k in out:
                if k in one and t in one[k]:
                    out[k] = out[k].drop(columns=[t], errors="ignore").join(one[k][[t]], how="outer")
            print(f"  retry {t}: OK", flush=True)
        except Exception as e:
            print(f"  retry {t}: gagal {e}", flush=True)
    return {k: v.sort_index() for k, v in out.items()}


# ---------------------------------------------------------------- CNBC (indeks IDX & yield SBN yang tidak ada di Yahoo)
def fetch_cnbc(symbol: str, years: int = 12) -> pd.DataFrame:
    """Bar harian CNBC (endpoint grafik publik, tanpa key): kolom close/high/low, index tanggal. Kosong kalau simbol tidak ada."""
    end = pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(days=1)
    start = end - pd.DateOffset(years=years)
    url = (f"https://ts-api.cnbc.com/harmony/app/bars/{requests.utils.quote(symbol, safe='')}/1D/"
           f"{start:%Y%m%d}000000/{end:%Y%m%d}000000/adjusted/EST5EDT.json")
    r = _get(url, headers=BROWSER_UA, timeout=(10, 40))
    bars = ((r.json() or {}).get("barData") or {}).get("priceBars") or []
    if not bars:
        return pd.DataFrame(columns=["close", "high", "low"])
    df = pd.DataFrame(bars)
    df.index = pd.to_datetime(df["tradeTime"].str[:8], format="%Y%m%d")
    out = df[["close", "high", "low"]].apply(pd.to_numeric, errors="coerce")
    out = out[out["close"] > 0]
    return out[~out.index.duplicated(keep="last")].sort_index()


# ---------------------------------------------------------------- FRED: riwayat tanggal rilis (butuh key)
def fetch_release_dates(name_prefix: str, start: str = "2010-01-01") -> list[str]:
    """Tanggal rilis historis (mis. 'Consumer Price Index', 'FOMC Press Release')."""
    key = os.getenv("FRED_API_KEY")
    if not key:
        return []
    r = _get("https://api.stlouisfed.org/fred/releases", {"api_key": key, "file_type": "json", "limit": 1000})
    rid = None
    for rel in r.json().get("releases", []):
        if rel.get("name", "").startswith(name_prefix):
            rid = rel["id"]
            break
    if rid is None:
        return []
    r = _get("https://api.stlouisfed.org/fred/release/dates",
             {"api_key": key, "file_type": "json", "release_id": rid, "realtime_start": start,
              "include_release_dates_with_no_data": "true", "limit": 10000, "sort_order": "asc"})
    return [d["date"] for d in r.json().get("release_dates", [])]


# ---------------------------------------------------------------- Options (Yahoo via yfinance)
def fetch_options(etf: str, target_days: list[int], max_days: int = 100) -> dict | None:
    """Rantai opsi untuk expiry terdekat ke tiap target hari kalender (dan semua <= 60 hari untuk GEX)."""
    import yfinance as yf

    tk = yf.Ticker(etf)
    exps = list(tk.options or [])
    if not exps:
        return None
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    dte = {e: (pd.Timestamp(e) - today).days for e in exps}
    valid = [e for e in exps if 2 <= dte[e] <= max_days]
    if not valid:
        return None
    pick = set()
    for t in target_days:
        pick.add(min(valid, key=lambda e: abs(dte[e] - t)))
    for e in valid:  # expiry pendek untuk GEX (maks 4)
        if dte[e] <= 45 and len([x for x in pick if dte[x] <= 45]) < 4:
            pick.add(e)
    chains = []
    for e in sorted(pick):
        time.sleep(0.4)
        oc = tk.option_chain(e)
        chains.append({"expiry": e, "dte": dte[e], "calls": oc.calls, "puts": oc.puts})
    spot = None
    try:
        spot = float(tk.fast_info["last_price"])
    except Exception:
        h = tk.history(period="5d")
        spot = float(h["Close"].iloc[-1]) if len(h) else None
    return {"etf": etf, "spot": spot, "chains": chains}


# ---------------------------------------------------------------- GDELT DOC 2.0 (berita global, gratis)
GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
_last_gdelt = [0.0]


def fetch_gdelt(query: str, mode: str, timespan: str = "3m", maxrecords: int = 8, quick: bool = False) -> dict:
    """mode: timelinevol | timelinetone | artlist. GDELT minta jeda >= 5 detik antar request.
    quick=True: satu percobaan singkat (dipakai untuk mengecek apakah GDELT bisa diakses)."""
    if quick:
        r = requests.get(GDELT, params={"query": query, "mode": mode, "format": "json", "timespan": timespan},
                         headers=UA, timeout=(5, 15))
        _last_gdelt[0] = time.time()
        if r.status_code != 200:
            raise RuntimeError(f"GDELT HTTP {r.status_code}")
        return r.json()
    wait = 5.5 - (time.time() - _last_gdelt[0])
    if wait > 0:
        time.sleep(wait)
    params = {"query": query, "mode": mode, "format": "json", "timespan": timespan}
    if mode == "artlist":
        params.update({"maxrecords": maxrecords, "sort": "hybridrel"})
    r = None
    for attempt in range(3):
        try:
            r = requests.get(GDELT, params=params, headers=UA, timeout=(10, 40))
        except requests.RequestException as e:
            _last_gdelt[0] = time.time()
            if attempt == 2:
                raise
            print(f"  ! GDELT {mode} percobaan {attempt + 1}: {e}", flush=True)
            time.sleep(10)
            continue
        _last_gdelt[0] = time.time()
        if r.status_code == 200:
            break
        print(f"  ! GDELT {mode} HTTP {r.status_code}, tunggu {20 * (attempt + 1)}s", flush=True)
        if r.status_code != 429 or attempt == 2:
            raise RuntimeError(f"GDELT HTTP {r.status_code}")
        time.sleep(20 * (attempt + 1))
    try:
        return r.json()
    except ValueError:
        raise RuntimeError(f"GDELT bukan JSON: {r.text[:120]}")


# ---------------------------------------------------------------- Cadangan narasi: Wikipedia pageviews + Google News RSS
WIKI_UA = {"User-Agent": "macro-terminal/0.2 (https://github.com/Dumbpamine/Macro-Terminal; personal research)"}


def fetch_wiki_pageviews(article: str, days: int = 95) -> pd.Series:
    """Pageview harian Wikipedia bahasa Inggris (user, semua akses)."""
    from urllib.parse import quote

    end = pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=days)
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/"
           f"{quote(article, safe='')}/daily/{start:%Y%m%d}/{end:%Y%m%d}")
    r = _get(url, headers=WIKI_UA, timeout=(10, 30))
    items = r.json().get("items", [])
    s = pd.Series({pd.Timestamp(str(i["timestamp"])[:8]): float(i["views"]) for i in items})
    return s.sort_index()


def fetch_gnews(query: str, n: int = 4, when: str = "3d") -> list[dict]:
    """Headline terbaru dari Google News RSS (tanpa key)."""
    import xml.etree.ElementTree as ET

    q = query.replace(" sourcelang:english", "") + f" when:{when}"
    r = _get("https://news.google.com/rss/search", {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"},
             headers=BROWSER_UA, timeout=(10, 20), tries=1)
    root = ET.fromstring(r.content)
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src = it.find("source")
        dom = (src.text or "").strip() if src is not None and src.text else ""
        if dom and title.endswith(" - " + dom):
            title = title[: -len(dom) - 3]
        pd_ = it.findtext("pubDate") or ""
        try:
            d = pd.Timestamp(pd_).strftime("%Y%m%d")
        except Exception:
            d = ""
        out.append({"title": title[:180], "url": it.findtext("link") or "", "domain": dom, "date": d})
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------- Polymarket (probabilitas keputusan Fed)
def fetch_polymarket_fed() -> list[dict]:
    """Event 'Fed decision' yang masih buka. Return list event {title, end, markets:[{label, p}]}."""
    out = []
    for slug in ("fed-rates", "fed", "fomc"):
        try:
            r = _get("https://gamma-api.polymarket.com/events",
                     {"tag_slug": slug, "closed": "false", "active": "true", "limit": 50,
                      "order": "endDate", "ascending": "true"})
        except Exception:
            continue
        for ev in r.json():
            title = ev.get("title", "")
            if "fed" not in title.lower() or "decision" not in title.lower():
                continue
            mk = []
            for m in ev.get("markets", []):
                try:
                    outcomes = json.loads(m.get("outcomes") or "[]")
                    prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                except Exception:
                    continue
                if m.get("closed"):
                    continue
                if "Yes" in outcomes and prices:
                    mk.append({"label": m.get("groupItemTitle") or m.get("question", ""), "p": prices[outcomes.index("Yes")]})
            if mk:
                out.append({"title": title, "end": ev.get("endDate"), "markets": mk, "slug": ev.get("slug")})
        if out:
            break
    return sorted(out, key=lambda e: e.get("end") or "")


# ---------------------------------------------------------------- Claude (ringkasan narasi, opsional)
def claude_brief(prompt: str, model: str = "claude-haiku-5-5", max_tokens: int = 700) -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip()


def fetch_etf_yields(tickers: list[str]) -> dict[str, dict]:
    """Yield distribusi 12 bulan & kategori ETF obligasi dari Yahoo (opsional, untuk tampilan)."""
    import yfinance as yf

    out = {}
    for t in tickers:
        try:
            time.sleep(0.3)
            i = yf.Ticker(t).info or {}
            y = i.get("yield")
            if y is None and i.get("dividendYield") is not None:
                y = float(i["dividendYield"]) / 100
            out[t] = {"yield": None if y is None else round(float(y) * 100, 2), "category": i.get("category")}
        except Exception as e:  # satu ETF gagal tidak masalah
            print(f"  ! yield {t}: {e}", flush=True)
    return out
