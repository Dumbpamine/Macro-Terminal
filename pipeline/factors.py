"""Model kuantitatif pendukung: faktor lintas aset, mean-reversion, dan regresi faktor makro.

Semua sinyal dibentuk dari data s/d akhir bulan t lalu diuji terhadap return bulan t+1 (walk-forward tanpa parameter
yang di-fit, jadi tidak ada look-ahead). Return dinilai dalam satuan risiko (return / volatilitas ex-ante), seperti di
literatur, supaya aset bervolatilitas tinggi (crypto) tidak mendominasi.

Sinyal (per aset, akhir bulan):
  TSMOM   Time-series momentum: return 12 bulan / volatilitas ex-ante (Moskowitz, Ooi & Pedersen 2012, "Time Series
          Momentum", JFE). Positif = tren naik. Volatilitas ex-ante = EWMA return harian, pusat massa 60 hari (sama dengan paper).
  XSMOM   Momentum cross-sectional: return 12 bulan tanpa bulan terakhir (12-1) / vol, diperingkat di dalam kelompok aset
          (Jegadeesh & Titman 1993; Asness, Moskowitz & Pedersen 2013, "Value and Momentum Everywhere", JF).
  VALUE   Value lintas aset: log(rata-rata harga 4,5–5,5 tahun lalu / harga sekarang), diperingkat di dalam kelompok
          (definisi AMP 2013 untuk komoditas & mata uang; reversal jangka panjang ala De Bondt & Thaler 1985).
  Return forex di semua sinyal & validasi = spot + carry (return posisi forward), bukan kurs spot saja.
  CARRY   Carry: forex = selisih suku bunga kebijakan (BIS) mata uang yang dibeli vs dijual; obligasi = yield Treasury di
          tenor aset − T-bill 3 bulan. Dibagi vol, diperingkat di dalam kelompok (Koijen, Moskowitz, Pedersen & Vrugt
          2018, "Carry", JFE).
  STR     Reversal jangka pendek: −return 1 bulan / vol (Jegadeesh 1990; Lehmann 1990). Dilaporkan, tidak ikut skor gabungan.
  Skor kuant = rata-rata TSMOM (dibatasi ±2), XSMOM, VALUE, CARRY yang tersedia. Menggabungkan value + momentum
          (berkorelasi negatif) memberi Sharpe lebih stabil daripada masing-masing (AMP 2013).

Diagnostik per aset (sekarang):
  Mean-reversion  z-score jarak harga ke rata-rata 200 hari + half-life Ornstein-Uhlenbeck dari regresi AR(1)
                  deviasi harian (Uhlenbeck & Ornstein 1930; Poterba & Summers 1988).
  Variance ratio  VR(4) return mingguan 3 tahun + statistik z tahan heteroskedastisitas (Lo & MacKinlay 1988):
                  VR > 1 signifikan = cenderung trending, VR < 1 signifikan = cenderung mean-reverting.
  Regresi faktor  Return mingguan 3 tahun terhadap faktor makro: saham dunia, dolar, perubahan yield 10Y, komoditas
                  (model faktor makro ala Chen, Roll & Ross 1986). Standard error Newey-West (1987). Hasil: beta,
                  t-stat, R², alpha tahunan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COM = 60          # pusat massa EWMA volatilitas (hari), Moskowitz-Ooi-Pedersen 2012
MIN_GROUP = 4     # minimal aset per kelompok untuk peringkat cross-sectional
MIN_XS = 8        # minimal aset per bulan untuk IC
SIGNALS = ("tsmom", "xsmom", "value", "carry", "str", "score")
LABEL = {"tsmom": "Momentum time-series", "xsmom": "Momentum cross-sectional", "value": "Value (reversal 5 thn)",
         "carry": "Carry", "str": "Reversal 1 bulan", "score": "Skor kuant gabungan"}


def group_of(cls: str) -> str:
    if cls.startswith(("Indeks", "Saham", "Properti")):
        return "Saham"
    if cls.startswith("Obligasi"):
        return "Obligasi"
    if cls == "Forex":
        return "Forex"
    if cls in ("Logam", "Komoditas", "Pertanian"):
        return "Komoditas"
    return cls


# ------------------------------------------------------------------ input carry
def carry_monthly(fx_map: dict, graw: dict | None, bond_yield: pd.DataFrame | None, tbill: pd.Series | None,
                  bond_cash: dict | None = None) -> pd.DataFrame:
    """Carry tahunan (%) per aset, akhir bulan. fx_map: {id aset: kode BIS mata uang lawan USD}.
    bond_cash: {id obligasi: kode BIS} untuk obligasi mata uang lokal; carry = yield − suku bunga kebijakan negara itu
    (bukan T-bill AS), mis. SBN rupiah − BI rate."""
    out = {}
    g = graw or {}
    rm, rd = g.get("rate_m"), g.get("rate")
    pol = None
    if rm is not None and not rm.empty:
        pol = rm.copy()
        pol.index = pol.index + pd.offsets.MonthEnd(0)
    if rd is not None and not rd.empty:
        d = rd.resample("ME").last()
        pol = d if pol is None else d.combine_first(pol)
    if pol is not None and "US" in pol:
        pol = pol.sort_index().ffill(limit=3)
        for aid, ccy in (fx_map or {}).items():
            if ccy not in pol:
                continue
            long_usd = aid.startswith("USD") or aid == "DXY"
            diff = pol[ccy] - pol["US"]
            out[aid] = -diff if long_usd else diff
    if bond_yield is not None and not bond_yield.empty and tbill is not None and len(tbill.dropna()):
        by = bond_yield.resample("ME").last()
        tb = tbill.resample("ME").last().reindex(by.index).ffill()
        for c in by.columns:
            cc = (bond_cash or {}).get(c)
            if cc:
                if pol is not None and cc in pol:
                    out[c] = by[c] - pol[cc].reindex(by.index).ffill()
                continue
            out[c] = by[c] - tb
    return pd.DataFrame(out).sort_index() if out else pd.DataFrame()


# ------------------------------------------------------------------ helpers
def _gz(df: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Peringkat terstandar di dalam kelompok per baris (bulan). Kelompok < MIN_GROUP aset = NaN."""
    out = pd.DataFrame(np.nan, index=df.index, columns=df.columns)
    for g in set(groups.values()):
        cols = [c for c in df.columns if groups.get(c) == g]
        if len(cols) < MIN_GROUP:
            continue
        sub = df[cols]
        n = sub.notna().sum(axis=1)
        rk = sub.rank(axis=1)
        mu = (n + 1) / 2
        sd = np.sqrt((n ** 2 - 1) / 12)
        z = rk.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
        z[n < MIN_GROUP] = np.nan
        out[cols] = z
    return out


def _ols_nw(y: np.ndarray, X: np.ndarray, lag: int = 2) -> tuple[np.ndarray, np.ndarray]:
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for l_ in range(1, lag + 1):
        w = 1 - l_ / (lag + 1)
        G = u[l_:].T @ u[:-l_]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.clip(np.diag(V), 1e-18, None))


def variance_ratio(r: np.ndarray, q: int = 4) -> tuple[float | None, float | None]:
    """Lo & MacKinlay (1988): VR(q) dengan return overlapping + z* tahan heteroskedastisitas."""
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 8 * q:
        return None, None
    mu = r.mean()
    e = r - mu
    v1 = (e ** 2).sum() / (n - 1)
    rq = np.convolve(r, np.ones(q), "valid")
    m = q * (n - q + 1) * (1 - q / n)
    vq = ((rq - q * mu) ** 2).sum() / m
    if v1 <= 0:
        return None, None
    vr = vq / v1
    den = (e ** 2).sum() ** 2
    theta = 0.0
    for j in range(1, q):
        dj = float((e[j:] ** 2 * e[:-j] ** 2).sum()) * n / den
        theta += (2 * (q - j) / q) ** 2 * dj
    z = (vr - 1) * np.sqrt(n) / np.sqrt(theta) if theta > 0 else None     # √n(VR−1) ~ N(0, θ)
    return float(vr), None if z is None else float(z)


def mean_reversion(c: pd.Series) -> dict:
    """z-score jarak ke MA200 (dibanding 3 thn terakhir) + half-life OU dari AR(1) deviasi harian."""
    c = c.dropna()
    if len(c) < 450:
        return {}
    lc = np.log(c)
    dev = (lc - lc.rolling(200).mean()).dropna().iloc[-756:]
    if len(dev) < 250:
        return {}
    sd = float(dev.std())
    z = float(dev.iloc[-1] / sd) if sd > 0 else None
    x, dx = dev.values[:-1], np.diff(dev.values)
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, dx, rcond=None)[0][1]
    hl = float(-np.log(2) / np.log(1 + b)) if -1 < b < 0 else None
    return {"ma_dev": round(float(np.expm1(dev.iloc[-1])) * 100, 2), "ma_z": None if z is None else round(z, 2),
            "half_life": None if hl is None or hl > 2000 else round(hl)}


def factor_regression(rw: pd.Series, F: pd.DataFrame, n: int = 156) -> dict:
    """Return mingguan aset terhadap faktor (kolom F), n minggu terakhir."""
    j = pd.concat([rw.rename("_y"), F], axis=1, join="inner").dropna().iloc[-n:]
    if len(j) < 78:
        return {}
    y = j["_y"].values
    X = np.column_stack([np.ones(len(j)), j[F.columns].values])
    b, t = _ols_nw(y, X)
    e = y - X @ b
    r2 = 1 - e.var() / y.var() if y.var() > 0 else None
    return {"beta": {k: round(float(v), 3) for k, v in zip(F.columns, b[1:])},
            "t": {k: round(float(np.clip(v, -99, 99)), 2) for k, v in zip(F.columns, t[1:])},
            "alpha": round(float(b[0]) * 52 * 100, 2), "alpha_t": round(float(np.clip(t[0], -99, 99)), 2),
            "r2": None if r2 is None else round(float(r2), 3), "idio_vol": round(float(e.std() * np.sqrt(52)) * 100, 1),
            "n": int(len(j))}


def _ser_stats(x: pd.Series) -> dict:
    x = x.dropna()
    n = len(x)
    if n < 24:
        return {"months": n}
    sd = float(x.std())
    return {"months": n, "mean": float(x.mean()), "sharpe": round(float(x.mean() / sd * np.sqrt(12)), 2) if sd > 0 else None,
            "t": round(float(x.mean() / (sd / np.sqrt(n))), 2) if sd > 0 else None, "hit": round(float((x > 0).mean()), 3)}


# ------------------------------------------------------------------ utama
def run(closes: dict[str, pd.Series], meta: dict[str, dict], carry_m: pd.DataFrame | None = None,
        reg_factors: dict[str, pd.Series] | None = None) -> dict:
    """closes: {id: harga harian (Adj Close bersih)}; meta: {id: {"name","class"}}; carry_m: carry %/thn akhir bulan;
    reg_factors: {nama: seri harian} untuk regresi faktor ("rates" = level yield, dipakai perubahannya)."""
    ids = [a for a in closes if len(closes[a].dropna()) >= 300]
    P = pd.DataFrame({a: closes[a] for a in ids}).sort_index()
    groups = {a: group_of(meta[a]["class"]) for a in ids}
    # volatilitas ex-ante per aset (EWMA harian, pusat massa 60 hari), disetahunkan dengan jumlah hari bursa aset itu
    vol_d = {}
    for a in ids:
        c = P[a].dropna()
        r = np.log(c).diff().dropna()
        span_y = max((c.index[-1] - c.index[0]).days / 365.25, 1e-9)
        ppy = len(r) / span_y
        vol_d[a] = np.sqrt(r.pow(2).ewm(com=COM, min_periods=60).mean() * ppy)
    V = pd.DataFrame(vol_d).resample("ME").last()
    PM = P.resample("ME").last()
    cm = None
    if carry_m is not None and not carry_m.empty:
        cm = carry_m.reindex(PM.index).ffill(limit=2).reindex(columns=ids)
        # forex: harga Yahoo = kurs spot saja. Posisi forex sungguhan (forward/futures) juga menerima selisih bunga, jadi
        # return total = spot + carry bulan sebelumnya / 12. Tanpa ini, sinyal carry diuji ke return yang salah (KMPV 2018).
        # Obligasi tidak perlu: Adj Close ETF sudah memuat kupon.
        fx = [a for a in ids if groups[a] == "Forex" and a in cm and cm[a].notna().any()]
        if fx:
            acc = (cm[fx].shift(1).fillna(0) / 100 / 12).where(PM[fx].notna(), 0).cumsum()
            PM[fx] = PM[fx] * np.exp(acc)
    # bulan berjalan dihitung sampai data terakhir (sinyal "sekarang"); bulan yang belum lengkap tidak dipakai di validasi
    L = np.log(PM)
    r1 = L - L.shift(1)
    r12 = L - L.shift(12)
    r12_1 = L.shift(1) - L.shift(12)
    val_raw = np.log(PM.rolling(13, min_periods=10).mean().shift(54)) - L
    S = {"tsmom": (r12 / V).clip(-4, 4), "xsmom": _gz(r12_1 / V, groups), "value": _gz(val_raw, groups),
         "str": _gz(-r1 / V, groups)}
    if cm is not None:
        S["carry_raw"] = cm
        S["carry"] = _gz(cm / (V * 100), groups)
    else:
        S["carry_raw"] = pd.DataFrame(np.nan, index=PM.index, columns=ids)
        S["carry"] = S["carry_raw"].copy()
    comp = pd.concat([S["tsmom"].clip(-2, 2), S["xsmom"], S["value"], S["carry"]], keys=range(4))
    S["score"] = comp.groupby(level=1).mean().reindex(PM.index)

    # ---------------- validasi walk-forward (sinyal akhir bulan t -> return bulan t+1, dalam satuan vol)
    Y = (r1.shift(-1) / V)
    Y = Y.iloc[:-1]                                   # baris terakhir: bulan depan belum terjadi
    if len(PM) and PM.index[-1] > P.index[-1]:        # bulan berjalan belum selesai -> juga belum bisa jadi sinyal uji
        Y = Y.iloc[:-1]
    Yrel = _gz(Y, groups)
    val = {}
    curves = {}
    for k in SIGNALS:
        s = S[k].reindex(Y.index)
        ics, ls, dr = [], [], []
        for d in Y.index:
            x, yr, ya = s.loc[d], Yrel.loc[d], Y.loc[d]
            m = x.notna() & yr.notna()
            if m.sum() >= MIN_XS and x[m].std() > 0:
                ics.append((d, float(np.corrcoef(x[m], yr[m])[0, 1])))
                # long-short dalam kelompok: bobot = sinyal ter-peringkat (dinetralkan per kelompok), return dalam satuan vol
                xz = _gz(x[m].to_frame().T, groups).iloc[0] if k == "tsmom" or k == "score" else x[m]
                w = xz.dropna()
                if len(w) and w.abs().sum() > 0:
                    ls.append((d, float((w * ya[w.index]).sum() / w.abs().sum())))
            if k in ("tsmom", "score"):
                m2 = x.notna() & ya.notna()
                if m2.sum() >= MIN_XS:
                    dr.append((d, float((np.sign(x[m2]) * ya[m2]).mean())))
        ic = pd.Series(dict(ics))
        lss = pd.Series(dict(ls))
        o = {"label": LABEL[k]}
        if len(ic) >= 24:
            o.update(ic=round(float(ic.mean()), 4), ic_t=round(float(ic.mean() / (ic.std() / np.sqrt(len(ic)))), 2),
                     ic_hit=round(float((ic > 0).mean()), 3), start=str(ic.index[0].date()))
            o["ls"] = _ser_stats(lss)
            o["ls"].pop("mean", None)
            r5 = ic[ic.index > ic.index[-1] - pd.DateOffset(years=5)]
            o["ic_5y"] = round(float(r5.mean()), 4) if len(r5) >= 24 else None
            curves[k + "_ls"] = lss
        if dr:
            drs = pd.Series(dict(dr))
            o["dir"] = _ser_stats(drs)
            o["dir"].pop("mean", None)
            curves[k + "_dir"] = drs
        val[k] = o
    # pembanding untuk sinyal arah: long semua aset (bobot sama dalam satuan risiko)
    base = Y.mean(axis=1)[Y.notna().sum(axis=1) >= MIN_XS]
    bstats = _ser_stats(base)
    bstats.pop("mean", None)
    # kurva kumulatif, diskalakan ke volatilitas 10%/thn (skala ex-post hanya untuk tampilan)
    curve = []
    if curves:
        cdf = pd.DataFrame(curves).dropna(how="all")
        sc = cdf.apply(lambda x: x / x.std() * 0.10 / np.sqrt(12) if x.std() > 0 else x * 0)
        cum = np.exp(sc.fillna(0).cumsum())
        keep = [c for c in ("score_ls", "tsmom_dir", "xsmom_ls", "value_ls", "carry_ls", "score_dir") if c in cum]
        curve = [{"d": str(d.date()), **{c: round(float(cum.at[d, c]), 4) for c in keep}} for d in cum.index]

    # ---------------- sinyal sekarang + diagnostik per aset
    last = PM.index[-1]
    reg = None
    if reg_factors:
        cols = {}
        for k, s in reg_factors.items():
            if s is None or s.dropna().empty:
                continue
            w = s.dropna().resample("W-FRI").last()
            cols[k] = w.diff() if k == "rates" else np.log(w).diff()
        reg = pd.DataFrame(cols).dropna() if cols else None
    assets = []
    for a in ids:
        c = P[a].dropna()
        row = {"id": a, "name": meta[a]["name"], "class": meta[a]["class"], "group": groups[a]}
        for k in ("tsmom", "xsmom", "value", "carry", "str", "score"):
            v = S[k].at[last, a] if a in S[k] else np.nan
            row[k] = None if pd.isna(v) else round(float(v), 2)
        cr = S["carry_raw"].at[last, a]
        row["carry_ann"] = None if pd.isna(cr) else round(float(cr), 2)
        r12v = r12.at[last, a]
        row["ret12"] = None if pd.isna(r12v) else round(float(np.expm1(r12v)) * 100, 1)
        vv = V.at[last, a]
        row["vol"] = None if pd.isna(vv) else round(float(vv) * 100, 1)
        row.update(mean_reversion(c))
        wk = np.log(c.resample("W-FRI").last()).diff().dropna()
        vr, vz = variance_ratio(wk.values[-156:])
        row["vr"] = None if vr is None else round(vr, 2)
        row["vr_z"] = None if vz is None else round(vz, 2)
        row["mr_state"] = (None if vz is None else "trending" if vz > 1.96 else "mean-reverting" if vz < -1.96 else "acak")
        if reg is not None and not reg.empty:
            row["reg"] = factor_regression(wk, reg)
        sc = row["score"]
        row["label"] = (None if sc is None else "Kuat positif" if sc >= 0.75 else "Positif" if sc >= 0.25
                        else "Netral" if sc > -0.25 else "Negatif" if sc > -0.75 else "Kuat negatif")
        assets.append(row)
    return {"as_of": str(P.index[-1].date()), "month": str(last.date()), "assets": assets, "validation": val,
            "baseline_dir": bstats, "curve": curve, "factors": list(reg.columns) if reg is not None else [],
            "groups": sorted(set(groups.values())), "labels": LABEL}
