"""Fase 4 — Narrative Engine.

Sumber: GDELT DOC 2.0 (berita global, gratis). Per tema:
  intensitas I = porsi liputan harian (TimelineVol), sentimen S = rata-rata tone (TimelineTone)
  z-score terhadap ~90 hari terakhir, momentum = perubahan 5 hari.
Skor narasi aset N_i = Σ β_iθ · tanh(zI_θ / 2) / Σ|β_iθ|  ∈ [-1, 1]
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _series(js: dict) -> pd.Series:
    tl = (js or {}).get("timeline") or []
    if not tl:
        return pd.Series(dtype=float)
    data = tl[0].get("data") or []
    idx = pd.to_datetime([str(x.get("date", ""))[:8] for x in data], format="%Y%m%d", errors="coerce")
    s = pd.Series([float(x.get("value", np.nan)) for x in data], index=idx).dropna()
    s = s[s.index.notna()]
    return s.groupby(level=0).mean().sort_index()


def theme_metrics(vol: pd.Series, tone: pd.Series) -> dict | None:
    if vol is None or len(vol) < 20:
        return None
    v = vol.asfreq("D").interpolate(limit=3).dropna()
    base, now = v.iloc[:-3], v.iloc[-3:].mean()
    sd = base.std() or np.nan
    zI = float((now - base.mean()) / sd) if sd and np.isfinite(sd) else 0.0
    m5, p5 = v.iloc[-5:].mean(), v.iloc[-10:-5].mean()
    mom = float((m5 - p5) / sd) if sd and np.isfinite(sd) else 0.0
    out = {"zI": round(zI, 2), "mom": round(mom, 2), "share": round(float(now), 4),
           "spark": [round(float(x), 4) for x in v.iloc[-60:].values]}
    if tone is not None and len(tone) >= 20:
        t = tone.asfreq("D").interpolate(limit=3).dropna()
        tb, tn = t.iloc[:-3], t.iloc[-3:].mean()
        out["tone"] = round(float(tn), 2)
        out["zT"] = round(float((tn - tb.mean()) / (tb.std() or 1)), 2)
    out["state"] = ("Memanas" if zI > 1 and mom > 0 else "Puncak / mulai basi" if zI > 1 else
                    "Naik" if mom > 0.5 else "Mereda" if mom < -0.5 else "Normal")
    return out


def asset_scores(themes: dict, metrics: dict, close: pd.DataFrame, assets: list[dict]) -> dict:
    out = {}
    for a in assets:
        aid, t = a["id"], a["yahoo"]
        num, den, parts = 0.0, 0.0, []
        for k, th in themes.items():
            b = float((th.get("beta") or {}).get(aid, 0))
            m = metrics.get(k)
            if not b or not m:
                continue
            press = float(np.tanh(m["zI"] / 2))
            num += b * press
            den += abs(b)
            parts.append({"theme": k, "label": th["label"], "contrib": round(b * press, 3)})
        if not den:
            continue
        N = num / den
        flags = []
        c = close[t].dropna() if t in close else None
        if c is not None and len(c) > 60:
            r20 = float(np.log(c.iloc[-1] / c.iloc[-21]))
            sd20 = float(np.log(c).diff().iloc[-60:].std() * np.sqrt(20)) or np.nan
            move = r20 / sd20 if sd20 else 0.0
            if abs(N) > 0.2 and np.sign(N) != np.sign(r20) and abs(move) > 0.5:
                flags.append("Divergence: narasi dan harga berlawanan arah")
            for p in parts:
                m = metrics[p["theme"]]
                b = float(themes[p["theme"]]["beta"].get(aid, 0))
                if m["zI"] > 1 and m["mom"] <= 0 and b * move > 1.5:
                    flags.append(f"Priced-in: {p['label']}")
        parts.sort(key=lambda x: -abs(x["contrib"]))
        out[aid] = {"score": round(N, 3), "top": parts[:3], "flags": flags}
    return out


def headlines_from(js: dict, n: int = 4) -> list[dict]:
    arts = (js or {}).get("articles") or []
    out = []
    for a in arts[: n * 2]:
        title = (a.get("title") or "").strip()
        if not title or any(title == o["title"] for o in out):
            continue
        out.append({"title": title[:180], "url": a.get("url", ""), "domain": a.get("domain", ""),
                    "date": str(a.get("seendate", ""))[:8]})
        if len(out) >= n:
            break
    return out


def run_narrative(cfg: dict, close: pd.DataFrame, raw: dict | None = None, fetch=None, issues: list | None = None) -> dict | None:
    """raw (demo) = {theme: {'vol','tone','arts'}}. Live: GDELT dulu (dicek singkat); kalau tidak bisa diakses,
    pakai cadangan Wikipedia pageviews (intensitas perhatian) + Google News RSS (headline)."""
    themes = cfg.get("themes") or {}
    if not themes:
        return None
    metrics, heads = {}, {}
    mode = "demo" if raw is not None else "gdelt"

    if raw is None:
        first = next(iter(themes.values()))
        try:
            probe = fetch.fetch_gdelt(first["query"], "timelinevol", "3m", quick=True)
            if not _series(probe).shape[0]:
                raise RuntimeError("respons kosong")
        except Exception as e:
            mode = "wiki"
            if issues is not None:
                issues.append({"level": "warn", "source": "GDELT", "msg": f"tidak bisa diakses ({str(e)[:80]}); pakai Wikipedia pageviews + Google News"})

    fails = 0
    for k, th in themes.items():
        try:
            if mode == "demo":
                vol, tone = raw[k]["vol"], raw[k]["tone"]
            elif mode == "gdelt":
                vol = _series(fetch.fetch_gdelt(th["query"], "timelinevol", "3m"))
                tone = _series(fetch.fetch_gdelt(th["query"], "timelinetone", "3m"))
            else:
                arts = th.get("wiki") or []
                if not arts:
                    continue
                parts = [fetch.fetch_wiki_pageviews(a) for a in arts]
                vol = pd.concat(parts, axis=1).sum(axis=1, min_count=1).dropna()
                tone = None
            m = theme_metrics(vol, tone)
            if m:
                metrics[k] = {**m, "label": th["label"]}
        except Exception as e:
            fails += 1
            if issues is not None:
                issues.append({"level": "warn", "source": f"Narasi {k}", "msg": str(e)[:140]})
            if mode == "gdelt" and fails >= 2 and not metrics:
                return None
    if not metrics:
        return None
    hot = sorted(metrics, key=lambda k: -metrics[k]["zI"])[:4]
    for k in hot:
        try:
            if mode == "demo":
                js = raw[k]["arts"]
                heads[k] = headlines_from(js if isinstance(js, dict) else {"articles": js})
            elif mode == "gdelt":
                heads[k] = headlines_from(fetch.fetch_gdelt(themes[k]["query"], "artlist", "3d"))
            else:
                heads[k] = fetch.fetch_gnews(themes[k].get("news") or themes[k]["query"])
        except Exception:
            try:
                heads[k] = fetch.fetch_gnews(themes[k].get("news") or themes[k]["query"]) if fetch else []
            except Exception:
                heads[k] = []
    scores = asset_scores({k: v for k, v in themes.items() if k in metrics}, metrics, close, cfg["assets"])
    rows = sorted(({"key": k, **v} for k, v in metrics.items()), key=lambda x: -x["zI"])
    src = {"demo": "data sintetis", "gdelt": "GDELT DOC 2.0 (liputan berita global, 90 hari)",
           "wiki": "Wikipedia pageviews (perhatian publik, 90 hari) + headline Google News; GDELT tidak bisa diakses"}[mode]
    return {"themes": rows, "headlines": heads, "assets": scores, "source": src, "mode": mode}


def ai_brief(summary: dict, fetch) -> str | None:
    """Ringkasan 5 poin dalam Bahasa Indonesia oleh Claude (butuh ANTHROPIC_API_KEY)."""
    import json

    prompt = (
        "Kamu analis makro. Dari data dashboard berikut (JSON), tulis ringkasan pagi dalam Bahasa Indonesia, "
        "maksimal 5 poin pendek: kondisi likuiditas & regime, narasi dominan dan apakah sudah priced-in, "
        "aset dengan probabilitas paling condong, risiko event terdekat. Pakai angka dari data, jangan mengarang. "
        "Tanpa pembuka/penutup, tanpa saran investasi.\n\n" + json.dumps(summary, ensure_ascii=False)[:12000]
    )
    return fetch.claude_brief(prompt)
