"""Orkestrasi Macro Terminal.

python pipeline/run.py            # data live (dipakai GitHub Actions)
python pipeline/run.py --demo     # data sintetis untuk uji/preview
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import layers as L  # noqa: E402
import validate as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "pipeline" / "config.yaml").read_text())


def get_data(cfg: dict, demo: bool):
    issues: list[dict] = []
    if demo:
        from demo import make_demo

        fred, cot, prices, cal = make_demo(cfg)
        return fred, cot, prices, cal, issues

    import fetch as F

    import time

    t0 = time.time()
    print("Ambil FRED...", flush=True)
    fred = {}
    for sid in cfg["fred"]:
        try:
            fred[sid] = F.fetch_fred(sid)
        except Exception as e:
            issues.append({"level": "error", "source": sid, "msg": f"gagal ambil FRED: {e}"})
    print(f"FRED: {len(fred)}/{len(cfg['fred'])} seri ({time.time() - t0:.0f}s). Ambil COT...", flush=True)
    cot = {}
    for a in cfg["assets"]:
        code = a.get("cot")
        if not code:
            continue
        try:
            cot[code] = F.fetch_cot(code)
        except Exception as e:
            issues.append({"level": "warn", "source": f"COT {a['id']}", "msg": f"gagal ambil COT: {e}"})
    print(f"COT: {len(cot)} kontrak ({time.time() - t0:.0f}s). Ambil harga Yahoo...", flush=True)
    tickers = [a["yahoo"] for a in cfg["assets"]] + list(cfg["regime_inputs"].values())
    try:
        prices = F.fetch_prices(tickers, cfg.get("history_years", 12))
    except Exception as e:
        raise SystemExit(f"Harga gagal diambil, pipeline berhenti: {e}")
    print(f"Harga OK ({time.time() - t0:.0f}s).", flush=True)
    try:
        cal = F.fetch_fred_calendar()
    except Exception as e:
        cal = []
        issues.append({"level": "warn", "source": "calendar", "msg": f"kalender gagal: {e}"})
    return fred, cot, prices, cal, issues


def weekly_calendar(now: pd.Timestamp) -> list[dict]:
    """Rilis mingguan yang jadwalnya tetap (tidak butuh API key)."""
    out = []
    for wd, label in ((3, "Fed balance sheet H.4.1 (Jumat ~04:30 WIB)"), (4, "COT CFTC (Sabtu ~03:30 WIB)")):
        d = now + pd.Timedelta(days=(wd - now.weekday()) % 7)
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
    """Ubah NaN/inf/numpy jadi JSON-safe."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "data"))      # output dashboard (di-deploy, tidak di-commit)
    ap.add_argument("--state", default=str(ROOT / ".state"))           # snapshot run sebelumnya (actions/cache)
    args = ap.parse_args()
    out_dir, state_dir = Path(args.out), Path(args.state)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)

    cfg = load_cfg()
    now = pd.Timestamp.utcnow().tz_localize(None)
    fred, cot, prices, cal, issues = get_data(cfg, args.demo)

    # ---------------- validasi
    for sid, s in fred.items():
        issues += V.check_series(s, sid, V.FRED_FREQ.get(sid, "daily"), now)
    close, pv = V.check_prices(prices["close"], now)
    issues += pv
    high = prices["high"].reindex(close.index)
    low = prices["low"].reindex(close.index)

    result: dict = {"meta": {}, "alerts": []}

    # ---------------- Layer 1
    try:
        liq = L.liquidity(fred)
        issues += V.check_units(liq["_nl_musd"])
        result["liquidity"] = liq
    except Exception as e:
        traceback.print_exc()
        issues.append({"level": "error", "source": "Layer 1", "msg": str(e)})
        result["liquidity"] = None

    # ---------------- Layer 4
    rg = None
    try:
        rg = L.regime_hmm(close, cfg["regime_inputs"])
        result["regime"] = rg
    except Exception as e:
        traceback.print_exc()
        issues.append({"level": "error", "source": "Layer 4 HMM", "msg": str(e)})
        result["regime"] = None
    try:
        result["quadrant"] = L.quadrant(fred)
    except Exception as e:
        traceback.print_exc()
        issues.append({"level": "error", "source": "Layer 4 kuadran", "msg": str(e)})
        result["quadrant"] = None

    # ---------------- track record -> bobot model
    log_path = ROOT / "data" / "forecast_log.csv"   # track record, di-commit ke repo
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    closes_by_id = {a["id"]: close[a["yahoo"]].dropna() for a in cfg["assets"] if a["yahoo"] in close}
    track = L.evaluate_track(log, closes_by_id)
    result["track"] = track

    # ---------------- per aset: Layer 2 + Layer 5
    assets_out, new_log = [], []
    for a in cfg["assets"]:
        t = a["yahoo"]
        if t not in close or close[t].dropna().shape[0] < 500:
            issues.append({"level": "warn", "source": a["id"], "msg": "histori harga kurang, dilewati"})
            continue
        c = close[t].dropna()
        h, l_ = high[t].reindex(c.index).fillna(c), low[t].reindex(c.index).fillna(c)
        row = {
            "id": a["id"], "name": a["name"], "class": a["class"], "twelve": a.get("twelve") or "",
            "last": round(float(c.iloc[-1]), 6), "last_date": str(c.index[-1].date()),
            "chg": {"1d": pct(c, 1), "1w": pct(c, 5), "1m": pct(c, 21), "3m": pct(c, 63)},
            "spark": [round(float(x), 6) for x in c.iloc[-120:].values],
        }
        try:
            row["pos"] = L.positioning(c, cot.get(a.get("cot")), a.get("cot_invert", False))
        except Exception as e:
            traceback.print_exc()
            row["pos"] = None
            issues.append({"level": "warn", "source": a["id"], "msg": f"Layer 2: {e}"})
        try:
            row["liqmap"] = L.liquidity_map(h, l_, c)
        except Exception as e:
            row["liqmap"] = None
            issues.append({"level": "warn", "source": a["id"], "msg": f"liq map: {e}"})
        try:
            row["vol_har"] = round(L.har_vol(c) * 100, 1)
        except Exception:
            row["vol_har"] = None
        if rg is not None:
            try:
                fc = L.forecast_asset(
                    c, rg["_states"], rg["_A"], rg["_pi"], cfg["horizons"], cfg["mc_paths"],
                    track["weights"], cfg["shrink_lambda"], cfg["kelly_fraction"],
                )
                row["forecast"] = fc["horizons"]
                row["fan"] = fc["fan"]
                for hk, v in fc["horizons"].items():
                    new_log.append({"run_date": row["last_date"], "asset": a["id"], "h": int(hk[:-1]),
                                    "price": row["last"], "p0": v["p0"], "p2": v["p2"], "pstar": v["pstar"]})
            except Exception as e:
                traceback.print_exc()
                issues.append({"level": "warn", "source": a["id"], "msg": f"forecast: {e}"})
        assets_out.append(row)
    result["assets"] = assets_out

    # ---------------- simpan log forecast (sekali per tanggal harga)
    if new_log and not args.demo:
        nl = pd.DataFrame(new_log)
        log = pd.concat([log, nl]).drop_duplicates(subset=["run_date", "asset", "h"], keep="first") if not log.empty else nl
        log.to_csv(log_path, index=False)

    # ---------------- kalender
    result["calendar"] = sorted(cal + weekly_calendar(now), key=lambda x: x["date"])[:14]

    # ---------------- alert (bandingkan dengan run sebelumnya)
    prev_path = state_dir / "prev.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}
    alerts = []
    if prev:
        pr, pl = (prev.get("regime") or {}), (prev.get("liquidity") or {})
        if rg and pr.get("current") and pr["current"] != rg["current"]:
            alerts.append(f"Regime berubah: {pr['current']} → {rg['current']} (P={max(rg['probs']):.0%})")
        if result["liquidity"] and pl.get("state") and pl["state"] != result["liquidity"]["state"]:
            alerts.append(f"Likuiditas: {pl['state']} → {result['liquidity']['state']} (GLI {result['liquidity']['gli']})")
        if result["liquidity"] and pl.get("as_of") and pl["as_of"] != result["liquidity"]["as_of"]:
            alerts.append(f"Data Fed balance sheet baru ({result['liquidity']['as_of']}), Net liq {result['liquidity']['net_liq_tn']} T")
        prev_pu = {x["id"]: (x.get("pos") or {}).get("p_unwind") for x in prev.get("assets", [])}
        for x in assets_out:
            pu = (x.get("pos") or {}).get("p_unwind")
            if pu is not None and pu >= 0.4 and (prev_pu.get(x["id"]) or 0) < 0.4:
                alerts.append(f"{x['id']}: P(unwind) naik ke {pu:.0%} (crowded {x['pos']['crowd_dir']})")
        prev_cot = {x["id"]: ((x.get("pos") or {}).get("cot") or {}).get("date") for x in prev.get("assets", [])}
        new_cot = [x["id"] for x in assets_out if ((x.get("pos") or {}).get("cot") or {}).get("date") not in (None, prev_cot.get(x["id"]))]
        if new_cot:
            alerts.append("COT baru: " + ", ".join(new_cot))
    result["alerts"] = [{"t": now.strftime("%Y-%m-%d %H:%M"), "msg": m} for m in alerts] + (prev.get("alerts", []) if prev else [])
    result["alerts"] = result["alerts"][:30]

    # ---------------- ringkasan + meta
    result["summary"] = {
        "liquidity_state": (result["liquidity"] or {}).get("state"),
        "gli": (result["liquidity"] or {}).get("gli"),
        "regime": (rg or {}).get("current"),
        "regime_p": max(rg["probs"]) if rg else None,
        "quadrant": (result["quadrant"] or {}).get("top"),
    }
    result["meta"] = {
        "generated_at_utc": now.strftime("%Y-%m-%d %H:%M"),
        "mode": "demo" if args.demo else "live",
        "last_obs": {k: str(s.dropna().index[-1].date()) for k, s in fred.items() if len(s.dropna())},
        "price_last": str(close.dropna(how="all").index[-1].date()),
        "issues": issues,
        "models": {
            "M0 base rate": "aktif",
            "M1 market-implied (options)": "nonaktif — butuh data options (Fase 3)",
            "M2 regime-switching MC": "aktif",
            "M3 ML classifier": "Fase 3",
            "Narrative (Layer 3)": "Fase 4",
        },
    }

    payload = json.dumps(clean(result), ensure_ascii=False, separators=(",", ":"))
    fname = "demo.json" if args.demo else "latest.json"
    (out_dir / fname).write_text(payload)
    if not args.demo:
        prev_path.write_text(payload)
    print(f"OK -> {out_dir/fname} | aset {len(assets_out)} | isu {len(issues)} | alert baru {len(alerts)}")
    if alerts and not args.demo:
        telegram("Macro Terminal\n" + "\n".join("• " + m for m in alerts))


if __name__ == "__main__":
    main()
