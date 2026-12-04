"""Forecast distribusi kuantitatif + validasi walk-forward.

Model distribusi: Filtered Historical Simulation (FHS) dengan term structure volatilitas.
  1. sigma_t  = EWMA volatilitas harian (lambda 0.94, RiskMetrics), hanya pakai data s/d hari t.
  2. sigma_h  = rata-rata volatilitas yang diharapkan selama h hari ke depan:
                var_h = L + (sigma_t² − L) · (1 − φ^h) / (h · (1 − φ)),  L = varians jangka panjang.
                φ (kecepatan vol kembali normal) dipilih per aset & horizon dengan loss QLIKE.
  3. z_h      = return h hari / (sigma_h · √h) -> distribusi empiris (ekor gemuk, skew asli tetap).
  4. forecast = z_h historis × sigma_h hari ini × √h.

Pembanding (model lama): kuantil return h hari historis mentah, tanpa penyesuaian volatilitas.
Validasi: tiap 5 hari bursa selama 5 tahun terakhir, kuantil hanya dihitung dari data yang sudah
diketahui pada tanggal itu (tanpa look-ahead), lalu dibandingkan dengan return yang benar-benar terjadi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAM = 0.94
PHI = 0.985
QS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
MIN_TRAIN = 500


def _vol_parts(c: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(log return harian, varians EWMA s/d t, varians jangka panjang expanding s/d t)."""
    r = np.log(c).diff().dropna()
    r2 = r**2
    s2 = r2.ewm(alpha=1 - LAM, adjust=False, min_periods=20).mean()
    long = r2.expanding(min_periods=250).mean()
    return r, s2, long


PHI_GRID = (0.9, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 1.0)


def _var_h(s2: pd.Series, long: pd.Series, h: int, phi: float = PHI) -> pd.Series:
    k = 1.0 if phi >= 1 else (1 - phi**h) / (h * (1 - phi))
    return long + (s2 - long) * k


def pick_phi(c: pd.Series, h: int, r: pd.Series, s2: pd.Series, long: pd.Series, until: int | None = None) -> float:
    """Pilih kecepatan mean-reversion vol (φ) dengan loss QLIKE, hanya pakai data s/d index `until`."""
    lc = np.log(c.reindex(r.index))
    R2 = ((lc.shift(-h) - lc) ** 2).values
    end = len(R2) - h if until is None else max(0, until - h + 1)
    best, bl = PHI, np.inf
    for phi in PHI_GRID:
        V = (_var_h(s2, long, h, phi) * h).values[:end]
        y = R2[:end]
        m = np.isfinite(V) & np.isfinite(y) & (V > 0)
        if m.sum() < 250:
            return PHI
        loss = float(np.mean(y[m] / V[m] + np.log(V[m])))
        if loss < bl:
            best, bl = phi, loss
    return best


def _zh(c: pd.Series, h: int, r: pd.Series, s2: pd.Series, long: pd.Series,
        phi: float = PHI) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(return h hari ke depan dari t, skala sigma_h·√h di t, z_h = return/skala)."""
    lc = np.log(c.reindex(r.index))
    Rh = lc.shift(-h) - lc
    scale = np.sqrt(_var_h(s2, long, h, phi) * h)
    return Rh, scale, Rh / scale


def fhs_dist(c: pd.Series, horizons: list[int], fan_max: int | None = None) -> dict:
    """Distribusi log-return h hari untuk forecast live.

    Return {"samples": {h: array log-return}, "fan": {d: [q05..q95] log-return} , "vol": {h: vol tahunan %}}."""
    c = c.dropna()
    r, s2, long = _vol_parts(c)
    out = {"samples": {}, "fan": {}, "vol": {}, "sigma_now": float(np.sqrt(s2.iloc[-1] * 252) * 100),
           "sigma_long": float(np.sqrt(long.iloc[-1] * 252) * 100)}
    H = fan_max or max(horizons)
    phis = {h: pick_phi(c, h, r, s2, long) for h in horizons}
    out["phi"] = {h: phis[h] for h in horizons}
    for h in sorted(set(list(range(1, H + 1)) + list(horizons))):
        hn = min(horizons, key=lambda x: abs(x - h))
        Rh, scale, z = _zh(c, h, r, s2, long, phis[hn])
        z = z.dropna().values
        if len(z) < MIN_TRAIN:
            continue
        sc_now = float(scale.iloc[-1])
        if h in horizons:
            out["samples"][h] = z * sc_now
            out["vol"][h] = round(sc_now / np.sqrt(h) * np.sqrt(252) * 100, 1)
        if h <= H:
            out["fan"][h] = np.quantile(z, QS) * sc_now
    return out


def _pinball(qv: np.ndarray, y: float) -> float:
    d = y - qv
    return float(np.mean(np.maximum(QS * d, (QS - 1) * d)))


def _iscore(lo: float, hi: float, y: float, alpha: float = 0.1) -> float:
    return (hi - lo) + (2 / alpha) * max(lo - y, 0) + (2 / alpha) * max(y - hi, 0)


def validate(c: pd.Series, horizons: list[int], years: int = 5, step: int = 5) -> dict:
    """Walk-forward satu aset. Return metrik per horizon + rekaman mentah untuk agregasi."""
    c = c.dropna()
    r, s2, long = _vol_parts(c)
    n = len(r)
    res = {}
    for h in horizons:
        last = n - h - 1                       # origin terakhir yang hasilnya sudah diketahui
        first = max(MIN_TRAIN + h, last - years * 252)
        phi = pick_phi(c, h, r, s2, long, until=first)   # φ dipilih dari data sebelum periode uji
        Rh, scale, z = _zh(c, h, r, s2, long, phi)
        Rv, Sv, Zv = Rh.values, scale.values, z.values
        vol_now = np.sqrt(s2.values)
        recs = []
        for t in range(last, first, -step):
            known = t - h + 1                  # z/Rh di index < known sudah terealisasi di t
            zt, rt = Zv[:known], Rv[:known]
            zt, rt = zt[np.isfinite(zt)], rt[np.isfinite(rt)]
            y, sc = Rv[t], Sv[t]
            if len(zt) < MIN_TRAIN or not np.isfinite(y) or not np.isfinite(sc):
                continue
            qf = np.quantile(zt, QS) * sc
            qr = np.quantile(rt, QS)
            recs.append((
                y, qf, qr, float((zt <= Zv[t]).mean()),
                vol_now[t] > np.nanmedian(vol_now[max(0, t - 756):t + 1]),
            ))
        if len(recs) < 30:
            continue
        res[h] = recs
    return res


def _summ(recs: list) -> dict:
    y = np.array([x[0] for x in recs])
    qf = np.array([x[1] for x in recs])
    qr = np.array([x[2] for x in recs])
    hv = np.array([x[4] for x in recs])

    def cov(q, lo, hi, m=None):
        m = np.ones(len(y), bool) if m is None else m
        if not m.any():
            return None
        return round(float(((y[m] >= q[m, lo]) & (y[m] <= q[m, hi])).mean()), 3)

    pf = np.mean([_pinball(q, v) for q, v in zip(qf, y)])
    pr = np.mean([_pinball(q, v) for q, v in zip(qr, y)])
    isf = np.mean([_iscore(q[0], q[4], v) for q, v in zip(qf, y)])
    isr = np.mean([_iscore(q[0], q[4], v) for q, v in zip(qr, y)])
    return {
        "n": int(len(y)),
        "fhs": {"cov90": cov(qf, 0, 4), "cov50": cov(qf, 1, 3), "cov90_hi": cov(qf, 0, 4, hv), "cov90_lo": cov(qf, 0, 4, ~hv),
                "width90": round(float(np.mean(np.expm1(qf[:, 4]) - np.expm1(qf[:, 0]))) * 100, 2),
                "pinball": round(float(pf) * 1e4, 2), "is90": round(float(isf) * 100, 2)},
        "raw": {"cov90": cov(qr, 0, 4), "cov50": cov(qr, 1, 3), "cov90_hi": cov(qr, 0, 4, hv), "cov90_lo": cov(qr, 0, 4, ~hv),
                "width90": round(float(np.mean(np.expm1(qr[:, 4]) - np.expm1(qr[:, 0]))) * 100, 2),
                "pinball": round(float(pr) * 1e4, 2), "is90": round(float(isr) * 100, 2)},
        "skill_pinball": round(float(1 - pf / pr), 3) if pr > 0 else None,
        "skill_is90": round(float(1 - isf / isr), 3) if isr > 0 else None,
    }


def validate_all(closes: dict[str, pd.Series], horizons: list[int], years: int = 5, step: int = 5) -> dict:
    """Validasi walk-forward semua aset -> ringkasan per horizon (gabungan + per aset + histogram PIT)."""
    per: dict[int, dict] = {h: {} for h in horizons}
    pool: dict[int, list] = {h: [] for h in horizons}
    for aid, c in closes.items():
        try:
            v = validate(c, horizons, years, step)
        except Exception as e:  # satu aset gagal tidak menjatuhkan semua
            print(f"  ! validasi {aid}: {e}", flush=True)
            continue
        for h, recs in v.items():
            per[h][aid] = _summ(recs)
            pool[h] += recs
    out = {"method": "FHS-EWMA", "years": years, "step": step, "lambda": LAM, "horizons": {}}
    for h in horizons:
        if not pool[h]:
            continue
        s = _summ(pool[h])
        pit = np.array([x[3] for x in pool[h]])
        hist = np.histogram(pit, bins=10, range=(0, 1))[0]
        s["pit"] = [round(float(x) / len(pit), 4) for x in hist]
        s["per_asset"] = [{"asset": a, **{k: v for k, v in d.items()}} for a, d in per[h].items()]
        out["horizons"][str(h)] = s
    return out
