"""Fase 3 — M3: ML classifier terkalibrasi + backtest walk-forward.

Panel mingguan semua aset (pooled). Model: HistGradientBoosting (dangkal, teregularisasi) + kalibrasi Platt
di 20% terakhir jendela training. Walk-forward dengan purge supaya label tidak bocor ke data uji.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FEATURES = [
    "mom21", "mom63", "mom252", "dd52", "vr", "rv_z", "crowd", "frag", "cta", "cot",
    "gli", "li", "p_on", "p_off", "G", "Pi", "vix_z", "vix_ts", "move_z", "dxy63", "cls",
]
LABELS = {
    "mom21": "Momentum 1 bln", "mom63": "Momentum 3 bln", "mom252": "Momentum 12 bln", "dd52": "Jarak dari high 52 mgg",
    "vr": "Rasio vol 20/120", "rv_z": "Vol z-score", "crowd": "Crowding", "frag": "Fragility", "cta": "CTA proxy",
    "cot": "Posisi COT", "gli": "GLI", "li": "Liquidity impulse", "p_on": "P(risk-on)", "p_off": "P(risk-off)",
    "G": "Growth z", "Pi": "Inflasi z", "vix_z": "VIX z", "vix_ts": "VIX/VIX3M", "move_z": "MOVE z",
    "dxy63": "Dolar 3 bln", "cls": "Kelas aset",
}


def _rz(s: pd.Series, w: int = 756) -> pd.Series:
    m, sd = s.rolling(w, min_periods=200).mean(), s.rolling(w, min_periods=200).std()
    return (s - m) / sd


def _asof(series: pd.Series | None, idx: pd.DatetimeIndex, lag_days: int = 0) -> pd.Series:
    if series is None or len(series) == 0:
        return pd.Series(np.nan, index=idx)
    s = series.dropna().copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(idx)).ffill().reindex(idx)


def build_daily(asset_id, cls_code, c, pos_series, macro, close) -> pd.DataFrame:
    idx = c.index
    d = pd.DataFrame(index=idx)
    lc = np.log(c)
    for L in (21, 63, 252):
        d[f"mom{L}"] = lc - lc.shift(L)
    d["dd52"] = c / c.rolling(252, min_periods=120).max() - 1
    if pos_series is not None:
        ps = pos_series.reindex(idx)
        d["vr"], d["crowd"], d["frag"], d["cta"], d["cot"] = ps["vr"], ps["crowd"], ps["frag"], ps["cta"], ps["cot"]
        d["rv_z"] = _rz(ps["rv20"])
    else:
        for k in ("vr", "crowd", "frag", "cta", "cot", "rv_z"):
            d[k] = np.nan
    d["gli"] = _asof(macro.get("gli"), idx, 2)      # data Rabu, rilis Kamis sore
    d["li"] = _asof(macro.get("li"), idx, 2)
    post = macro.get("post")
    d["p_on"] = _asof(post["Risk-on"] if post is not None else None, idx, 0)
    d["p_off"] = _asof(post["Risk-off"] if post is not None else None, idx, 0)
    d["G"] = _asof(macro.get("G"), idx, 45)          # data bulanan, rilis ~6 minggu kemudian
    d["Pi"] = _asof(macro.get("P"), idx, 45)
    def col(t):
        return close[t].reindex(idx).ffill() if t in close else pd.Series(np.nan, index=idx)
    vix, vix3, mv, dxy = col("^VIX"), col("^VIX3M"), col("^MOVE"), col("DX-Y.NYB")
    d["vix_z"], d["vix_ts"], d["move_z"] = _rz(vix), vix / vix3, _rz(mv)
    d["dxy63"] = np.log(dxy) - np.log(dxy.shift(63))
    d["cls"] = cls_code
    d["asset"] = asset_id
    d["c"] = c
    return d


def _weekly(d: pd.DataFrame) -> pd.DataFrame:
    last = d.index.to_series().resample("W-FRI").last().dropna()
    return d.loc[last.values]


class _Model:
    """HGB dangkal + kalibrasi isotonic. Kolom yang kosong total di data training diabaikan."""

    def __init__(self, seed=0):
        self.seed = seed
        self.iso = None

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression

        cut = int(len(X) * 0.8)
        Xt = X[:cut]  # filter kolom berdasarkan bagian yang benar-benar dipakai training
        ok = [j for j in range(X.shape[1])
              if np.isfinite(Xt[:, j]).sum() > 50 and len(np.unique(Xt[np.isfinite(Xt[:, j]), j])) >= 3]
        self.cols = np.array(ok, dtype=int)
        cat = [i for i, c in enumerate(self.cols) if c == FEATURES.index("cls")]
        self.m = HistGradientBoostingClassifier(
            max_depth=2, learning_rate=0.03, max_iter=150, l2_regularization=5.0,
            min_samples_leaf=200, max_features=0.6, categorical_features=cat or None, random_state=self.seed,
        )
        X = X[:, self.cols]
        self.m.fit(X[:cut], y[:cut])
        raw = self.m.predict_proba(X[cut:])[:, 1]
        # Platt scaling di log-odds (lebih halus & tahan overfit dibanding isotonic untuk sinyal lemah)
        z = np.log(np.clip(raw, 1e-4, 1 - 1e-4) / (1 - np.clip(raw, 1e-4, 1 - 1e-4)))
        self.iso = LogisticRegression(C=0.5).fit(z.reshape(-1, 1), y[cut:])
        return self

    def predict(self, X):
        raw = np.clip(self.m.predict_proba(X[:, self.cols])[:, 1], 1e-4, 1 - 1e-4)
        z = np.log(raw / (1 - raw)).reshape(-1, 1)
        return self.iso.predict_proba(z)[:, 1]


def run_ml(daily: dict[str, pd.DataFrame], horizons: list[int], start_weeks: int = 208, step: int = 26) -> dict:
    """daily: {asset_id: DataFrame dari build_daily}. Return prediksi terkini + metrik backtest."""
    panels = []
    for aid, d in daily.items():
        d = d.copy()
        for h in horizons:
            d[f"y{h}"] = (np.log(d["c"].shift(-h) / d["c"]) > 0).astype(float).where(d["c"].shift(-h).notna())
            d[f"r{h}"] = np.log(d["c"].shift(-h) / d["c"])
        panels.append(_weekly(d))
    P = pd.concat(panels).sort_index()
    P = P[P["mom252"].notna()]
    weeks = np.array(sorted(P.index.unique()))
    out = {"horizons": {}, "current": {}, "importance": [], "features": FEATURES}
    if len(weeks) < start_weeks + 52:
        out["error"] = f"histori kurang ({len(weeks)} minggu)"
        return out

    for h in horizons:
        purge = int(np.ceil(h / 5)) + 1
        preds = []
        last_fold = None
        for i in range(start_weeks, len(weeks), step):
            t0, t1 = weeks[i], weeks[min(i + step, len(weeks) - 1)]
            tr = P[(P.index < weeks[max(0, i - purge)]) & P[f"y{h}"].notna()]
            te = P[(P.index >= t0) & ((P.index < t1) if i + step < len(weeks) else True) & P[f"y{h}"].notna()]
            if len(tr) < 1000 or te.empty:
                continue
            m = _Model().fit(tr[FEATURES].values, tr[f"y{h}"].values)
            base = tr.groupby("asset")[f"y{h}"].mean()
            p = m.predict(te[FEATURES].values)
            preds.append(pd.DataFrame({"date": te.index, "asset": te["asset"].values, "p": p,
                                       "base": te["asset"].map(base).fillna(tr[f"y{h}"].mean()).values,
                                       "y": te[f"y{h}"].values, "ret": te[f"r{h}"].values}))
            last_fold = (m, te)
        if not preds:
            continue
        oos = pd.concat(preds)
        bs_m = float(((oos["p"] - oos["y"]) ** 2).mean())
        bs_b = float(((oos["base"] - oos["y"]) ** 2).mean())
        blk = max(4, int(np.ceil(h / 5)) * 2)
        per = []
        for aid, g in oos.groupby("asset"):
            bm, bb = ((g["p"] - g["y"]) ** 2).mean(), ((g["base"] - g["y"]) ** 2).mean()
            ci = bss_ci(g, block_weeks=blk, reps=400)
            per.append({"asset": aid, "n": int(len(g)), "brier": round(float(bm), 4), "brier_base": round(float(bb), 4),
                        "bss": round(float(1 - bm / bb), 3) if bb > 0 else None,
                        "ci": None if ci is None else [ci["lo"], ci["hi"]], "p_pos": None if ci is None else ci["p_pos"],
                        "logloss": round(float(-np.mean(g["y"] * np.log(np.clip(g["p"], 1e-4, 1)) + (1 - g["y"]) * np.log(np.clip(1 - g["p"], 1e-4, 1)))), 4),
                        "hit": round(float(((g["p"] > 0.5) == (g["y"] > 0.5)).mean()), 3)})
        bins = pd.cut(oos["p"], [0, 0.35, 0.45, 0.5, 0.55, 0.65, 1], include_lowest=True)
        calib = [{"bin": str(b), "pred": round(float(g["p"].mean()), 3), "obs": round(float(g["y"].mean()), 3), "n": int(len(g))}
                 for b, g in oos.groupby(bins, observed=True)]
        res = {"n_oos": int(len(oos)), "start": str(pd.Timestamp(oos["date"].min()).date()),
               "brier": round(bs_m, 4), "brier_base": round(bs_b, 4), "bss": round(1 - bs_m / bs_b, 4) if bs_b else None,
               "per_asset": per, "calibration": calib, "ci": bss_ci(oos, block_weeks=blk),
               "decomp": brier_decomp(oos["p"].values, oos["y"].values)}
        if h == min(horizons):
            res["strategy"] = _strategy(oos)
        out["horizons"][str(h)] = res

        # importance (permutasi, fold terakhir) untuk horizon tengah
        if h == sorted(horizons)[len(horizons) // 2] and last_fold is not None:
            m, te = last_fold
            X, y = te[FEATURES].values.copy(), te[f"y{h}"].values
            b0 = ((m.predict(X) - y) ** 2).mean()
            rng = np.random.default_rng(0)
            imp = []
            for j, f in enumerate(FEATURES):
                inc = []
                for _ in range(5):
                    Xp = X.copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    inc.append(((m.predict(Xp) - y) ** 2).mean() - b0)
                imp.append({"f": f, "label": LABELS[f], "v": round(float(np.mean(inc)) * 1e4, 2)})
            out["importance"] = sorted(imp, key=lambda x: -x["v"])[:10]

        # model final -> prediksi terkini per aset
        tr = P[P[f"y{h}"].notna()]
        m = _Model().fit(tr[FEATURES].values, tr[f"y{h}"].values)
        for aid, d in daily.items():
            row = d[FEATURES].iloc[[-1]]
            out["current"].setdefault(aid, {})[h] = round(float(m.predict(row.values)[0]), 3)
    return out


def brier_decomp(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Dekomposisi Murphy: Brier = reliability − resolution + uncertainty.
    reliability kecil = probabilitas jujur (terkalibrasi); resolution besar = model bisa membedakan kondisi."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    ybar = y.mean()
    rel = res = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            w = m.mean()
            rel += w * (p[m].mean() - y[m].mean()) ** 2
            res += w * (y[m].mean() - ybar) ** 2
    return {"reliability": round(float(rel) * 1e4, 2), "resolution": round(float(res) * 1e4, 2),
            "uncertainty": round(float(ybar * (1 - ybar)) * 1e4, 1)}


def bss_ci(oos: pd.DataFrame, pcol: str = "p", block_weeks: int = 13, reps: int = 1000, seed: int = 0) -> dict | None:
    """Brier skill score + interval kepercayaan 90% via block bootstrap per tanggal.

    Forecast di horizon panjang saling tumpang tindih (autokorelasi), jadi yang di-resample adalah blok
    tanggal berurutan (default 13 minggu), bukan observasi satu per satu. p_pos = porsi resample dengan BSS > 0."""
    o = oos[[pcol, "base", "y", "date"]].dropna()
    if len(o) < 50:
        return None
    o = o.assign(em=(o[pcol] - o["y"]) ** 2, eb=(o["base"] - o["y"]) ** 2)
    g = o.groupby("date")[["em", "eb"]].sum().sort_index()
    em, eb = g["em"].values, g["eb"].values
    nd = len(g)
    L = max(1, min(block_weeks, nd // 4))
    nb = int(np.ceil(nd / L))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, nd - L + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(reps, -1)[:, :nd]
    bss = 1 - em[idx].sum(1) / eb[idx].sum(1)
    point = 1 - em.sum() / eb.sum()
    lo, hi = np.percentile(bss, [5, 95])
    return {"bss": round(float(point), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "p_pos": round(float((bss > 0).mean()), 3), "n_dates": int(nd)}


def _strategy(oos: pd.DataFrame, band: float = 0.03) -> dict:
    """Sinyal arah mingguan: long jika p > 0.5+band, short jika p < 0.5−band. Return log mingguan, equal weight."""
    o = oos.copy()
    o["pos"] = np.where(o["p"] > 0.5 + band, 1, np.where(o["p"] < 0.5 - band, -1, 0))
    o["sr"] = o["pos"] * o["ret"]
    port = o.groupby("date")["sr"].mean()
    bh = o.groupby("date")["ret"].mean()

    def stats(r):
        r = r.dropna()
        if r.empty:
            return {}
        eq = np.exp(r.cumsum())
        dd = float((eq / eq.cummax() - 1).min())
        yrs = len(r) / 52
        return {"cagr": round(float(eq.iloc[-1] ** (1 / yrs) - 1) * 100, 2) if yrs > 0 else None,
                "vol": round(float(r.std() * np.sqrt(52)) * 100, 2),
                "sharpe": round(float(r.mean() / r.std() * np.sqrt(52)), 2) if r.std() > 0 else None,
                "maxdd": round(dd * 100, 2)}

    act = o[o["pos"] != 0]
    curve = pd.DataFrame({"s": np.exp(port.cumsum()), "b": np.exp(bh.cumsum())})
    curve = curve.iloc[:: max(1, len(curve) // 260)]
    per_asset = {}
    for aid, g in o.groupby("asset"):
        g = g.sort_values("date")
        per_asset[aid] = {
            **stats(g.set_index("date")["sr"]),
            "hit": round(float((np.sign(g["ret"]) == g["pos"])[g["pos"] != 0].mean()), 3) if (g["pos"] != 0).any() else None,
            "exposure": round(float((g["pos"] != 0).mean()), 2),
            "curve": [{"d": str(pd.Timestamp(d).date()), "s": round(float(s), 4), "b": round(float(b), 4)}
                      for d, s, b in zip(g["date"].values[::4], np.exp(g["sr"].cumsum()).values[::4], np.exp(g["ret"].cumsum()).values[::4])],
        }
    return {
        "signal": stats(port), "buyhold": stats(bh),
        "hit": round(float((np.sign(act["ret"]) == act["pos"]).mean()), 3) if len(act) else None,
        "exposure": round(float((o["pos"] != 0).mean()), 2),
        "curve": [{"d": str(pd.Timestamp(i).date()), "s": round(float(r.s), 4), "b": round(float(r.b), 4)} for i, r in curve.iterrows()],
        "per_asset": per_asset,
        "rule": f"Long jika P > {0.5 + band:.2f}, short jika P < {0.5 - band:.2f}, rebalance mingguan (horizon 5 hari), bobot sama antar aset, tanpa biaya transaksi.",
    }
