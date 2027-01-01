"""Orkestrasi Macro Terminal.

python pipeline/run.py            # data live (dipakai GitHub Actions)
python pipeline/run.py --demo     # data sintetis untuk uji/preview
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import globalmacro as G  # noqa: E402
import indo as ID  # noqa: E402
import layers as L  # noqa: E402
import quant as Q  # noqa: E402
import rates as RT  # noqa: E402
import validate as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T0 = time.time()


def log(msg: str):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "pipeline" / "config.yaml").read_text())


def safe(issues: list, source: str, fn, *a, level: str = "warn", **k):
    """Jalankan fn; kalau gagal catat isu dan return None (satu modul gagal tidak menjatuhkan run)."""
    try:
        return fn(*a, **k)
    except Exception as e:
        traceback.print_exc()
        issues.append({"level": level, "source": source, "msg": f"{type(e).__name__}: {str(e)[:160]}"})
        return None


MONTHLY_TTL_H = 20  # seri bulanan cukup diambil ulang ~1x sehari (hemat kuota BLS/DBnomics)


def load_fred(cfg: dict, state_dir: Path, issues: list[dict]) -> tuple[dict, dict]:
    """Seri makro: FRED -> sumber resmi cadangan -> cache run sebelumnya (.state/fred)."""
    import fetch as F

    cache_dir = state_dir / "fred"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    now = pd.Timestamp.utcnow().tz_localize(None)
    fred, src = {}, {}
    for sid in cfg["fred"]:
        path = cache_dir / f"{sid}.csv"
        cached = None
        if path.exists():
            try:
                cached = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(sid)
            except Exception:
                cached = None
        fetched_at = pd.Timestamp(meta[sid]["t"]) if sid in meta else None
        if (cached is not None and fetched_at is not None and V.FRED_FREQ.get(sid) == "monthly"
                and now - fetched_at < pd.Timedelta(hours=MONTHLY_TTL_H)):
            fred[sid], src[sid] = cached, meta[sid].get("src", "cache")
            continue
        errs, s, used = [], None, None
        for name, fn in (("FRED", F.fetch_fred), ("cadangan", F.fetch_fallback)):
            if name == "cadangan" and sid not in F.FALLBACK:
                continue
            try:
                s, used = fn(sid), name
                break
            except Exception as e:
                errs.append(f"{name}: {str(e)[:160]}")
        if s is not None and not s.empty:
            fred[sid], src[sid] = s, used
            s.to_frame(sid).to_csv(path)
            meta[sid] = {"t": now.isoformat(), "src": used}
        elif cached is not None:
            fred[sid], src[sid] = cached, "cache"
            issues.append({"level": "warn", "source": sid,
                           "msg": f"semua sumber gagal, pakai data run sebelumnya ({'; '.join(errs)})"})
        else:
            hint = "" if os.getenv("FRED_API_KEY") else " — seri ini hanya ada di FRED, isi secret FRED_API_KEY"
            issues.append({"level": "warn" if sid not in CORE_FRED else "error", "source": sid,
                           "msg": f"gagal ambil ({'; '.join(errs)}){hint if sid not in F.FALLBACK else ''}"})
    meta_path.write_text(json.dumps(meta))
    return fred, src


CORE_FRED = ("WALCL", "WDTGAL", "RRPONTSYD", "CPIAUCSL", "INDPRO")


# =================================================================== DATA
def get_data(cfg: dict, demo: bool, state_dir: Path) -> dict:
    issues: list[dict] = []
    gm = cfg.get("global_macro", {})
    gm_tk = [t for c in gm.get("countries", []) for t in (c.get("equity"), c.get("fx")) if t]
    tickers = [a["yahoo"] for a in cfg["assets"] if not a.get("src")] + list(cfg["regime_inputs"].values()) + cfg.get("vol_tickers", []) + ["^FVX", "^IRX"] + list((cfg.get("yield_curve") or {}).values())
    tickers = list(dict.fromkeys(tickers + gm_tk))
    if demo:
        from demo import make_demo, make_demo_extras

        fred, cot, prices, cal = make_demo(cfg)
        prices["close"]["^FVX"] = prices["close"]["^TNX"] * 0.9
        prices["close"]["^TYX"] = prices["close"]["^TNX"] + 0.4
        tnx = prices["close"]["^TNX"]
        for i, sym in enumerate((cfg.get("id_yield_curve") or {}).values()):   # yield SBN demo = 10Y AS + premi
            prices["close"][sym] = tnx + 2.6 + 0.3 * i
        ex = make_demo_extras(cfg, prices)
        return {"fred": fred, "cot": cot, "prices": prices, "cal": cal, "issues": issues, "options": ex["options"],
                "gdelt": ex["gdelt"], "fed": ex["fed"], "fomc": ex["fomc"], "cpi": ex["cpi"], "fetch": None, "fred_src": {},
                "global": G.demo_raw(gm.get("countries", [])), "etf_yields": {}}

    import fetch as F

    log("Ambil FRED...")
    fred, fred_src = load_fred(cfg, state_dir, issues)
    log(f"FRED {len(fred)}/{len(cfg['fred'])} {fred_src}. Ambil COT...")
    cot = {}
    for a in cfg["assets"]:
        if a.get("cot"):
            d = safe(issues, f"COT {a['id']}", F.fetch_cot, a["cot"])
            if d is not None and not d.empty:
                cot[a["cot"]] = d
    log(f"COT {len(cot)} kontrak. Ambil harga Yahoo...")
    try:
        prices = F.fetch_prices(tickers, cfg.get("history_years", 12))
    except Exception as e:
        raise SystemExit(f"Harga gagal diambil, pipeline berhenti: {e}")
    log("Harga OK. Indeks IDX & yield SBN (CNBC)...")
    got = safe(issues, "CNBC (IDX & SBN)", ID.inject, prices, cfg, F.fetch_cnbc, cfg.get("history_years", 12), issues) or {}
    log(f"CNBC {len(got)} simbol. Makro global (BIS)...")
    areas = [c["bis"] for c in gm.get("countries", [])]
    graw = safe(issues, "Makro global BIS", G.fetch, areas, F._get, state_dir / "bis", issues) if areas else None
    log("Ambil opsi...")
    opts = {}
    for a in cfg["assets"]:
        etf = a.get("etf")
        if etf and etf not in opts:
            raw = safe(issues, f"Opsi {etf}", F.fetch_options, etf, [7, 30, 91])
            if raw:
                opts[etf] = raw
    log(f"Opsi {len(opts)} ETF. Kalender, Polymarket, tanggal rilis...")
    cal = safe(issues, "Kalender FRED", F.fetch_fred_calendar) or []
    fed = safe(issues, "Polymarket", F.fetch_polymarket_fed) or []
    fomc = safe(issues, "Tanggal FOMC", F.fetch_release_dates, "FOMC Press Release") or []
    bond_tk = [a["yahoo"] for a in cfg["assets"] if a["class"].startswith("Obligasi") and not a.get("src")]
    ety = safe(issues, "Yield ETF obligasi", F.fetch_etf_yields, bond_tk) or {}
    cpi = safe(issues, "Tanggal CPI", F.fetch_release_dates, "Consumer Price Index") or []
    return {"fred": fred, "cot": cot, "prices": prices, "cal": cal, "issues": issues, "options": opts,
            "gdelt": None, "fed": fed, "fomc": fomc, "cpi": cpi, "fetch": F, "fred_src": fred_src, "global": graw,
            "etf_yields": ety}


def weekly_calendar(now: pd.Timestamp) -> list[dict]:
    """Rilis mingguan yang jadwalnya tetap (tidak butuh API key). Tanggal dalam WIB."""
    wib = (now + pd.Timedelta(hours=7)).normalize()
    out = []
    for wd, label in ((4, "Fed balance sheet H.4.1 (Jumat ~04:30 WIB)"), (5, "COT CFTC (Sabtu ~03:30 WIB)")):
        d = wib + pd.Timedelta(days=(wd - wib.weekday()) % 7)
        out.append({"date": str(d.date()), "event": label})
    return out


def pct(c: pd.Series, n: int) -> float | None:
    if len(c) <= n:
        return None
    return round(float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100, 2)


def telegram(msg: str):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": msg}, timeout=20)
    except Exception:
        pass


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dq_table(cfg: dict, dq: dict) -> list[dict]:
    """Laporan kebersihan data per aset (untuk tab Data)."""
    out = []
    for a in cfg["assets"]:
        r = dq.get(a["yahoo"])
        if not r:
            continue
        out.append({"id": a["id"], "name": a["name"], "ticker": a["yahoo"], "obs": r.get("obs"), "first": r.get("first"),
                    "last": r.get("last"), "coverage": r.get("coverage"), "gaps": r.get("gaps", 0), "max_gap": r.get("max_gap_bd"),
                    "fixed": r.get("fixed", 0), "note": r.get("note"), "tick_dates": (r.get("tick_dates") or [])[-5:]})
    return out


# =================================================================== MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "data"))
    ap.add_argument("--state", default=str(ROOT / ".state"))
    ap.add_argument("--no-ml", action="store_true", help="lewati backtest ML (lebih cepat)")
    args = ap.parse_args()
    out_dir, state_dir = Path(args.out), Path(args.state)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)

    cfg = load_cfg()
    H = cfg["horizons"]
    now = pd.Timestamp.utcnow().tz_localize(None)
    D = get_data(cfg, args.demo, state_dir)
    fred, cot, prices, issues = D["fred"], D["cot"], D["prices"], D["issues"]

    for sid in list(fred):
        fred[sid], iv = V.check_series_values(fred[sid], sid, now)
        issues += iv + V.check_series(fred[sid], sid, V.FRED_FREQ.get(sid, "daily"), now)
    # harga model = Adj Close (memuat dividen/kupon; untuk indeks, futures, kurs sama dengan Close).
    # high/low diskalakan dengan faktor penyesuaian yang sama supaya liquidity map konsisten.
    raw_close = prices["close"]
    adj = prices.get("adj_close")
    close0, high0, low0 = raw_close.copy(), prices["high"].reindex(raw_close.index), prices["low"].reindex(raw_close.index)
    if adj is not None and not adj.empty:
        adj = adj.reindex(raw_close.index)
        for c in raw_close.columns:
            if c in adj and adj[c].notna().sum() >= 0.9 * raw_close[c].notna().sum() > 0:
                f = (adj[c] / raw_close[c]).where(lambda x: (x > 0) & np.isfinite(x))
                if (f.dropna() - 1).abs().max() > 1e-6:
                    close0[c], high0[c], low0[c] = adj[c], high0[c] * f, low0[c] * f
    crypto = {a["yahoo"] for a in cfg["assets"] if a["class"] == "Crypto"}
    close, high, low, pv, dq = V.clean_prices(close0, high0, low0, crypto, now)
    for a in cfg["assets"]:                 # histori sebelum `start` dibuang (mis. masa listing/bubble altcoin)
        if a.get("start") and a["yahoo"] in close:
            cut = close.index < pd.Timestamp(a["start"])
            for df in (close, high, low):
                if a["yahoo"] in df:
                    df.loc[cut, a["yahoo"]] = np.nan
    issues += pv + V.cross_check(fred, close)
    result: dict = {"meta": {}, "alerts": []}

    # ---------------- Layer 1 & 4
    log("Layer 1, 4...")
    gm = cfg.get("global_macro", {})
    graw = D.get("global") or {}
    gcb = safe(issues, "Likuiditas global", G.global_cb_assets, graw, fred.get("WALCL"), gm.get("liquidity_banks", [])) if graw else None
    liq = safe(issues, "Layer 1 likuiditas", L.liquidity, fred, gcb, level="error") if fred else None
    gtab = safe(issues, "Tabel makro global", G.table, graw, gm.get("countries", []), close, fred.get("WALCL")) if graw else None
    result["global"] = {
        "countries": gtab or [],
        "gcb": None if gcb is None else [{"d": str(i.date()), "v": round(float(v), 3)} for i, v in gcb.iloc[-260:].items()],
        "gcb_chg13w": None if gcb is None or len(gcb) < 14 else round(float(gcb.iloc[-1] / gcb.iloc[-14] - 1) * 100, 2),
        "banks": gm.get("liquidity_banks", []),
    }
    if liq:
        issues += V.check_units(liq["_nl_musd"])
    result["liquidity"] = liq
    rg = safe(issues, "Layer 4 HMM", L.regime_hmm, close, cfg["regime_inputs"], level="error")
    result["regime"] = rg
    qd = safe(issues, "Layer 4 kuadran", L.quadrant, fred) if fred else None
    result["quadrant"] = qd

    # ---------------- Layer 2 per aset
    log("Layer 2...")
    rows, pos_series = {}, {}
    for a in cfg["assets"]:
        t = a["yahoo"]
        if t not in close or close[t].dropna().shape[0] < 500:
            issues.append({"level": "warn", "source": a["id"], "msg": "histori harga kurang, dilewati"})
            continue
        c = close[t].dropna()
        h_, l_ = high[t].reindex(c.index).fillna(c), low[t].reindex(c.index).fillna(c)
        row = {"id": a["id"], "name": a["name"], "class": a["class"], "twelve": a.get("twelve") or "",
               "last": round(float(c.iloc[-1]), 6), "last_date": str(c.index[-1].date()),
               "chg": {"1d": pct(c, 1), "1w": pct(c, 5), "1m": pct(c, 21), "3m": pct(c, 63)},
               "spark": [round(float(x), 6) for x in c.iloc[-120:].values]}
        row["pos"] = safe(issues, f"{a['id']} Layer 2", L.positioning, c, cot.get(a.get("cot")), a.get("cot_invert", False))
        if row["pos"]:
            pos_series[a["id"]] = row["pos"]["_series"]
        row["liqmap"] = safe(issues, f"{a['id']} liq map", L.liquidity_map, h_, l_, c)
        hv = safe(issues, f"{a['id']} HAR", L.har_vol, c)
        row["vol_har"] = None if hv is None else round(hv * 100, 1)
        rows[a["id"]] = row

    # ---------------- Fase 3a: opsi & vol
    log("Opsi & volatilitas...")
    import options as O

    r_free = float(close["^IRX"].dropna().iloc[-1]) / 100 if "^IRX" in close and close["^IRX"].notna().any() else 0.04
    if "DGS2" in fred:
        r_free = float(fred["DGS2"].iloc[-1]) / 100
    opt_out, m1 = {}, {}
    for a in cfg["assets"]:
        etf = a.get("etf")
        if etf and etf in D["options"] and a["id"] in rows:
            res = safe(issues, f"Opsi {etf}", O.analyze_options, D["options"][etf], H, r_free, a.get("etf_invert", False))
            if res:
                opt_out[a["id"]] = res
                m1[a["id"]] = {h: v["p"] for h, v in res["horizons"].items()}
                rows[a["id"]]["options"] = res
    result["vol"] = safe(issues, "Struktur vol", O.vol_structure, close)

    # ---------------- Fase 3b: ML (M3) + backtest walk-forward
    ml = None
    if not args.no_ml:
        log("ML walk-forward...")
        import ml as M

        macro = {"gli": (liq or {}).get("_gli"), "li": (liq or {}).get("_li"), "post": (rg or {}).get("_post"),
                 "G": (qd or {}).get("_G"), "P": (qd or {}).get("_P")}
        cls_map = {c_: i for i, c_ in enumerate(sorted({a["class"] for a in cfg["assets"]}))}
        daily = {}
        for a in cfg["assets"]:
            if a["id"] in rows:
                daily[a["id"]] = M.build_daily(a["id"], cls_map[a["class"]], close[a["yahoo"]].dropna(),
                                               pos_series.get(a["id"]), macro, close)
        ml = safe(issues, "ML (M3)", M.run_ml, daily, H)
    result["ml"] = ml
    prior = dict(cfg.get("model_prior", {"m0": 0.25, "m1": 0.2, "m2": 0.25, "m3": 0.3}))
    mid = str(sorted(H)[len(H) // 2])
    if not ml or not ml.get("current"):
        prior["m3"] = 0.0

    # ---------------- track record -> bobot
    log_path = ROOT / "data" / "forecast_log.csv"
    flog = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    closes_by_id = {a["id"]: close[a["yahoo"]].dropna() for a in cfg["assets"] if a["yahoo"] in close}
    track = L.evaluate_track(flog, closes_by_id, prior=prior)
    result["track"] = {**track, "prior": prior}

    # ---------------- bobot per horizon: M3 nol di horizon yang skill walk-forward-nya tidak positif
    w_by_h = {}
    for h in H:
        w = dict(track["weights"])
        mh = ((ml or {}).get("horizons") or {}).get(str(h)) or {}
        bss_h, ppos_h = mh.get("bss"), (mh.get("ci") or {}).get("p_pos")
        # M3 hanya ikut kalau skill walk-forward positif DAN cukup meyakinkan (≥75% resample bootstrap > 0)
        if not track.get("active") and (bss_h is None or bss_h <= 0.002 or (ppos_h is not None and ppos_h < 0.75)):
            w["m3"] = 0.0
        elif not track.get("active"):
            w["m3"] = max(w.get("m3", 0), cfg.get("model_prior", {}).get("m3", 0.3))
        w_by_h[h] = w
    result["track"]["weights_by_h"] = {str(h): w for h, w in w_by_h.items()}

    # ---------------- validasi walk-forward distribusi (FHS vs return historis mentah)
    log("Validasi walk-forward distribusi...")
    qv = safe(issues, "Validasi distribusi", Q.validate_all,
              {aid: close[a["yahoo"]].dropna() for a in cfg["assets"] if (aid := a["id"]) in rows}, H)
    use_fhs = {}
    for h in H:
        qh = ((qv or {}).get("horizons") or {}).get(str(h)) or {}
        sp, si = qh.get("skill_pinball"), qh.get("skill_is90")
        # FHS dipakai hanya kalau out-of-sample tidak kalah di pinball loss DAN lebih baik di interval score
        use_fhs[h] = sp is not None and si is not None and sp >= 0 and si > 0
    if qv:
        qv["use_fhs"] = {str(h): v for h, v in use_fhs.items()}
    result["quant"] = qv

    # ---------------- Layer 5: forecast gabungan
    log("Forecast gabungan...")
    new_log = []
    for a in cfg["assets"]:
        row = rows.get(a["id"])
        if not row or rg is None:
            continue
        extra = {h: {"m1": (m1.get(a["id"]) or {}).get(h), "m3": ((ml or {}).get("current", {}).get(a["id"]) or {}).get(h)} for h in H}
        dist = safe(issues, f"{a['id']} distribusi FHS", Q.fhs_dist, close[a["yahoo"]].dropna(), H) or {}
        dist["use"] = use_fhs
        fc = safe(issues, f"{a['id']} forecast", L.forecast_asset, close[a["yahoo"]].dropna(), rg["_states"], rg["_A"], rg["_pi"],
                  H, cfg["mc_paths"], w_by_h, cfg["shrink_lambda"], cfg["kelly_fraction"], extra=extra,
                  kelly_cap=cfg.get("kelly_cap", 1.0), dist=dist)
        if fc:
            row["forecast"], row["fan"] = fc["horizons"], fc["fan"]
            for hk, v in fc["horizons"].items():
                new_log.append({"run_date": row["last_date"], "asset": a["id"], "h": int(hk[:-1]), "price": row["last"],
                                "p0": v["p0"], "p1": v["p1"], "p2": v["p2"], "p3": v["p3"], "pstar": v["pstar"],
                                "q05": v["q"][0], "q25": v["q"][1], "q75": v["q"][3], "q95": v["q"][4]})
    if new_log and not args.demo:
        nl = pd.DataFrame(new_log)
        flog = pd.concat([flog, nl]).drop_duplicates(subset=["run_date", "asset", "h"], keep="first") if not flog.empty else nl
        flog.to_csv(log_path, index=False)

    # ---------------- suku bunga & obligasi
    log("Suku bunga & obligasi...")
    bonds = [a for a in cfg["assets"] if a["class"].startswith("Obligasi") and a["id"] in rows]
    result["rates"] = safe(issues, "Suku bunga & obligasi", RT.run, close, bonds, cfg.get("yield_curve") or {}, fred,
                           D.get("etf_yields"), rows)
    cf = RT.curve_frame(close, cfg.get("yield_curve") or {}, fred.get("DGS2"))
    carry = safe(issues, "Carry obligasi", RT.carry_frame, cf, bonds, close)
    result["rates"] = result["rates"] or {}
    result["rates"]["id"] = safe(issues, "Obligasi Indonesia", ID.run, close, cfg, graw, close["^TNX"] if "^TNX" in close else None)

    # ---------------- model kuantitatif pendukung (faktor lintas aset, mean-reversion, regresi faktor)
    log("Model kuant (faktor)...")
    import factors as FX

    qf_cfg = cfg.get("quant_factors") or {}
    cm = safe(issues, "Carry (faktor)", FX.carry_monthly, qf_cfg.get("fx_carry") or {}, graw, carry,
              close["^IRX"].dropna() if "^IRX" in close else None,
              {a["id"]: "ID" for a in bonds if a.get("src") == "sbn"})
    regf = {k: close[t] for k, t in (qf_cfg.get("regression") or {}).items() if k != "vol" and t in close}
    result["factors"] = safe(issues, "Model kuant", FX.run, {a["id"]: close[a["yahoo"]].dropna() for a in cfg["assets"] if a["id"] in rows},
                             {a["id"]: {"name": a["name"], "class": a["class"]} for a in cfg["assets"]}, cm, regf)

    # ---------------- alokasi berbasis likuiditas (pilihan aset + porsi investasi vs kas)
    log("Alokasi likuiditas...")
    import allocation as AL

    al_cfg = cfg.get("allocation", {})
    result["allocation"] = None
    if liq is not None and liq.get("_Z") is not None:
        result["allocation"] = safe(
            issues, "Alokasi likuiditas", AL.run,
            {a["id"]: close[a["yahoo"]].dropna() for a in cfg["assets"] if a["id"] in rows},
            {a["id"]: {"name": a["name"], "class": a["class"]} for a in cfg["assets"]},
            liq["_Z"], close["^IRX"].dropna() if "^IRX" in close else None,
            profiles=al_cfg.get("risk_profiles"), profile=al_cfg.get("default_profile", "m"), cap=al_cfg.get("max_weight", 0.25),
            gross=al_cfg.get("max_invested", 1.0), cost_bp=al_cfg.get("cost_bp", 10), carry=carry)
    if result["allocation"]:
        # data untuk menghitung ulang alokasi di browser (pilihan kelas aset, profil risiko, filter rating)
        eng = result["allocation"].pop("_engine", None)
        if eng:
            ename = "alloc_demo.json" if args.demo else "alloc_latest.json"
            (out_dir / ename).write_text(json.dumps(clean(eng), ensure_ascii=False, separators=(",", ":")))
            result["allocation"]["engine"] = "data/" + ename

    # ---------------- Fase 3c: scenario tree
    log("Scenario tree...")
    import scenario as S

    y2 = fred.get("DGS2")
    if y2 is None and "^FVX" in close:
        y2 = close["^FVX"]
    betas = safe(issues, "Event betas", S.event_betas, close, cfg["assets"], y2, D["fomc"]) if y2 is not None else {}
    sc = S.fed_scenarios(D["fed"]) if D["fed"] else None
    result["scenario"] = {
        "fomc": S.scenario_table(sc, betas or {}, cfg.get("fed_pass_through", 0.6), list(rows)),
        "betas": betas, "fomc_dates_known": len(D["fomc"]),
        "cpi": safe(issues, "Event vol CPI", S.event_vol, close, cfg["assets"], D["cpi"], "CPI"),
    }

    # ---------------- Fase 4: narasi (GDELT di-refresh maks. tiap 3 jam; gagal -> pakai data terakhir)
    log("Narrative Engine...")
    import narrative as N

    prev_path = state_dir / "prev.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() and not args.demo else {}
    prev_nar = (prev or {}).get("narrative") if not args.demo else None
    age_h = None
    if prev_nar and prev_nar.get("fetched_at"):
        age_h = (now - pd.Timestamp(prev_nar["fetched_at"])).total_seconds() / 3600
    if prev_nar and age_h is not None and age_h < cfg.get("narrative_refresh_hours", 3):
        nar = prev_nar
        log(f"Narasi: pakai hasil {age_h:.1f} jam lalu")
    else:
        nar = safe(issues, "Narrative", N.run_narrative, cfg, close, D["gdelt"], D["fetch"], issues)
        if nar:
            nar["fetched_at"] = now.strftime("%Y-%m-%d %H:%M")
        elif prev_nar:
            nar = {**prev_nar, "stale": True}
            issues.append({"level": "warn", "source": "Narrative", "msg": f"GDELT gagal, memakai data narasi {prev_nar.get('fetched_at')} UTC"})
    result["narrative"] = nar
    if nar:
        for aid, v in nar["assets"].items():
            if aid in rows:
                rows[aid]["narr"] = v

    result["assets"] = list(rows.values())
    result["focus"] = cfg.get("focus", [])

    # ---------------- kalender
    nxt = []
    if sc and sc.get("end"):
        nxt.append({"date": str(sc["end"])[:10], "event": f"FOMC (Polymarket: {sc['title']})"})
    result["calendar"] = sorted(D["cal"] + weekly_calendar(now) + nxt, key=lambda x: x["date"])[:16]

    # ---------------- alert
    alerts = []
    if prev:
        pr, pl = (prev.get("regime") or {}), (prev.get("liquidity") or {})
        if rg and pr.get("current") and pr["current"] != rg["current"]:
            alerts.append(f"Regime berubah: {pr['current']} → {rg['current']} (P={max(rg['probs']):.0%})")
        if liq and pl.get("state") and pl["state"] != liq["state"]:
            alerts.append(f"Likuiditas: {pl['state']} → {liq['state']} (GLI {liq['gli']})")
        if liq and pl.get("as_of") and pl["as_of"] != liq["as_of"]:
            alerts.append(f"Data Fed balance sheet baru ({liq['as_of']}), Net liq {liq['net_liq_tn']} T")
        pa = {x["id"]: x for x in prev.get("assets", [])}
        for x in result["assets"]:
            p0 = pa.get(x["id"], {})
            pu, ppu = (x.get("pos") or {}).get("p_unwind"), (p0.get("pos") or {}).get("p_unwind")
            if pu is not None and pu >= 0.4 and (ppu or 0) < 0.4:
                alerts.append(f"{x['id']}: P(unwind) naik ke {pu:.0%} (crowded {x['pos']['crowd_dir']})")
            g, pg = ((x.get("options") or {}).get("gex") or {}), ((p0.get("options") or {}).get("gex") or {})
            if g.get("total_bn") is not None and pg.get("total_bn") is not None and np.sign(g["total_bn"]) != np.sign(pg["total_bn"]):
                alerts.append(f"{x['id']}: GEX berbalik {'positif' if g['total_bn'] > 0 else 'negatif'} ({g['total_bn']} bn/1%)")
        new_cot = [x["id"] for x in result["assets"] if ((x.get("pos") or {}).get("cot") or {}).get("date")
                   not in (None, (((pa.get(x["id"]) or {}).get("pos") or {}).get("cot") or {}).get("date"))]
        if new_cot:
            alerts.append("COT baru: " + ", ".join(new_cot))
        pv_ = (prev.get("vol") or {}).get("ratio")
        v_ = (result["vol"] or {}).get("ratio")
        if pv_ is not None and v_ is not None and (pv_ <= 1) != (v_ <= 1):
            alerts.append(f"VIX term structure {'backwardation' if v_ > 1 else 'kembali contango'} (VIX/VIX3M {v_})")
        if nar and prev.get("narrative"):
            was = {t["key"]: t["state"] for t in prev["narrative"].get("themes", [])}
            for t in ([] if nar is prev_nar else nar["themes"]):
                if t["state"] == "Memanas" and was.get(t["key"]) != "Memanas":
                    alerts.append(f"Narasi memanas: {t['label']} (z {t['zI']})")
    result["alerts"] = ([{"t": now.strftime("%Y-%m-%d %H:%M"), "msg": m} for m in alerts] + (prev.get("alerts", []) if prev else []))[:40]

    # ---------------- ringkasan + AI brief
    result["summary"] = {
        "liquidity_state": (liq or {}).get("state"), "gli": (liq or {}).get("gli"),
        "regime": (rg or {}).get("current"), "regime_p": max(rg["probs"]) if rg else None,
        "quadrant": (qd or {}).get("top"),
    }
    brief = None
    if not args.demo and D["fetch"] is not None and os.getenv("ANTHROPIC_API_KEY"):
        compact = {
            "summary": result["summary"],
            "liquidity": {k: (liq or {}).get(k) for k in ("state", "gli", "gli_mom4w", "net_liq_chg13w_pct")},
            "themes": [{k: t[k] for k in ("label", "zI", "mom", "state")} for t in (nar or {}).get("themes", [])[:5]],
            "assets": [{"id": x["id"], "p21": (x.get("forecast") or {}).get("21d", {}).get("pstar"),
                        "crowding": (x.get("pos") or {}).get("crowding"), "p_unwind": (x.get("pos") or {}).get("p_unwind"),
                        "narr": (x.get("narr") or {}).get("score"), "flags": (x.get("narr") or {}).get("flags")} for x in result["assets"]],
            "fomc": (result["scenario"]["fomc"] or {}).get("outcomes"), "vol": {k: (result["vol"] or {}).get(k) for k in ("ratio", "state")},
        }
        brief = safe(issues, "AI brief", N.ai_brief, clean(compact), D["fetch"])
    result["brief"] = brief or (prev.get("brief") if prev and not args.demo else None)

    ml_ok = bool(ml and ml.get("current"))
    result["meta"] = {
        "generated_at_utc": now.strftime("%Y-%m-%d %H:%M"),
        "mode": "demo" if args.demo else "live",
        "last_obs": {k: str(s.dropna().index[-1].date()) for k, s in fred.items() if len(s.dropna())},
        "fred_source": D.get("fred_src", {}),
        "price_last": str(close.dropna(how="all").index[-1].date()),
        "issues": issues,
        "data_quality": dq_table(cfg, dq),
        "runtime_s": round(time.time() - T0, 1),
        "models": {
            "M0 base rate": "aktif",
            "M1 options-implied": f"aktif untuk {len(m1)} aset" if m1 else "tidak ada data opsi di run ini",
            "M2 regime-switching MC": "aktif" if rg else "gagal",
            "M3 ML classifier": ("skill walk-forward " + ", ".join(f"{h}H {v['bss']:+.3f}" for h, v in ml["horizons"].items())
                                 + "; bobot 0 di horizon yang skill-nya tidak signifikan" if ml_ok else "gagal / dilewati"),
            "Narrative (GDELT)": f"aktif, {len(nar['themes'])} tema" if nar else "gagal / tidak ada data",
            "Scenario tree": "aktif" if result["scenario"]["fomc"] else "menunggu data Polymarket",
            "Model kuant (faktor)": (lambda F: f"aktif, {len(F['assets'])} aset; IC skor gabungan {((F.get('validation') or {}).get('score') or {}).get('ic')}"
                                     if F else "gagal")(result.get("factors")),
            "Distribusi FHS": ("dipakai di horizon " + ", ".join(f"{h}H" for h in H if use_fhs.get(h)) if any(use_fhs.values())
                               else "belum lebih baik dari return historis, pakai MC regime") if qv else "validasi gagal",
            "FRED API": (f"key terpasang, {sum(1 for v in D.get('fred_src', {}).values() if v == 'FRED')} seri dari FRED"
                         if os.getenv("FRED_API_KEY") else "secret FRED_API_KEY belum diisi (pakai sumber cadangan)")
                        if not args.demo else "demo",
            "AI brief": "aktif" if brief else "opsional: tambah secret ANTHROPIC_API_KEY",
        },
    }

    import summary as X

    result["exec"] = safe(issues, "Ringkasan eksekutif", X.build, result) or {}
    payload = json.dumps(clean(result), ensure_ascii=False, separators=(",", ":"))
    fname = "demo.json" if args.demo else "latest.json"
    (out_dir / fname).write_text(payload)
    if not args.demo:
        prev_path.write_text(payload)
    log(f"OK -> {out_dir / fname} ({len(payload) / 1e3:.0f} KB) | aset {len(rows)} | isu {len(issues)} | alert baru {len(alerts)}")
    # ringkasan untuk log Actions
    mlh = (ml or {}).get("horizons", {})
    log("Ringkasan: " + " | ".join([
        f"regime {(rg or {}).get('current')}",
        f"likuiditas {(liq or {}).get('state')}",
        f"opsi {len(m1)} aset",
        "M3 BSS " + ", ".join(f"{h}H {v.get('bss')}" for h, v in mlh.items()),
        f"narasi {(nar or {}).get('mode')} {len((nar or {}).get('themes', []))} tema, top {((nar or {}).get('themes') or [{}])[0].get('label')}",
        f"FOMC {'ada' if result['scenario']['fomc'] else 'tidak ada'} ({len(D['fed'])} event Polymarket)",
        f"vol {(result['vol'] or {}).get('state')}",
    ]))
    if alerts and not args.demo:
        telegram("Macro Terminal\n" + "\n".join("• " + m for m in alerts))


if __name__ == "__main__":
    main()
