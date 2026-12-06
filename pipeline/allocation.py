"""Alokasi aset berbasis aliran likuiditas: pilihan aset + besaran investasi vs kas.

Langkah (semuanya walk-forward: tiap tanggal hanya memakai data yang sudah terbit saat itu):
  1. Sinyal likuiditas point-in-time: Global Liquidity Index (PC1 dari faktor likuiditas ter-z) dengan
     bobot PCA yang di-fit ulang hanya dari data s/d tanggal itu, plus momentum 4 minggu.
     Sinyal diberi jeda ±1,5 minggu (data Rabu minggu lalu dipakai untuk keputusan Jumat).
  2. Sensitivitas tiap aset: regresi return 4 minggu ke depan terhadap level & momentum GLI
     (t-stat Newey-West, lag 4). Kemiringan di-shrink ala James-Stein: b · max(0, 1 − 1/t²).
     Drift (intercept) di-shrink ke rata-rata Sharpe kelas asetnya.
  3. Expected return sekarang = drift + b · sinyal likuiditas sekarang.
  4. Pilihan aset + besaran investasi sekaligus: Kelly fraksional dengan batas drawdown (growth-optimal).
     Return majemuk (CAGR) jangka panjang portofolio ≈ r_f + w'μ − ½·w'Σw (μ = expected return aritmetika di atas kas),
     dan w yang memaksimalkan ini adalah portofolio Kelly (Kelly 1956; Breiman 1961; Thorp 2006). Kelly penuh
     memaksimalkan CAGR tapi drawdown-nya besar dan sangat sensitif terhadap salah estimasi; Kelly fraksional c·Kelly
     mengorbankan sedikit CAGR untuk risiko yang jauh lebih kecil (MacLean, Thorp & Ziemba 2010). Fraksi c dipilih dari
     batas drawdown profil risiko: untuk return lognormal, P(nilai portofolio pernah turun ke α × puncak/modal) =
     α^(2/c − 1), jadi syarat P ≤ β memberi c = 2 / (1 + ln β / ln α) (Risk-Constrained Kelly, Busseti, Ryu & Boyd 2016).
     Optimasi: max w'μ − w'Σw/(2c), 0 ≤ w ≤ cap, Σw ≤ maks; sisanya kas. Porsi investasi (Σw) otomatis turun saat
     expected return kondisional likuiditas melemah atau volatilitas naik (bobot ∝ μ/σ², sejalan dengan Moreira & Muir
     2017), dan naik saat sebaliknya.
  5. Proyeksi jangka panjang (longrun): Monte Carlo 1.000 jalur sampai 40 tahun. Return mingguan historis portofolio
     strategis (tanpa tilt likuiditas, karena efek likuiditas hanya berlaku ~1 bulan) di-bootstrap dengan stationary
     bootstrap (Politis & Romano 1994, blok rata-rata 26 minggu) sehingga fat tail, krisis berurutan, dan korelasi antar
     aset ikut terbawa, lalu dipusatkan ke capital market assumption (drift jangka panjang hasil shrinkage). Tiap jalur
     juga menarik drift acak dari ketidakpastian estimasi (σ/√tahun data), sehingga sebaran hasil 25+ tahun tidak
     terlalu sempit (Pástor & Stambaugh 2012). Hasil: persentil CAGR & kekayaan, max drawdown, serta lump sum vs DCA
     (Constantinides 1979; Rozeff 1994; Vanguard 2012).
  6. Backtest: rebalance tiap 4 minggu, biaya transaksi per turnover, kas dapat yield T-bill 3 bulan.
     Pembanding: (a) metode yang sama tanpa sinyal likuiditas (porsi tetap = porsi dasar), (b) equal-weight.
     Obligasi (aset dengan carry_tenor): drift = carry point-in-time (yield Treasury di tenor aset) + premi historis
     di atas carry yang di-shrink James-Stein ke nol; regresi likuiditas memakai return di atas carry.
     Pembanding tambahan (c) risk parity: equal risk contribution, tiap aset menyumbang risiko yang sama
     (Maillard, Roncalli & Teïletche 2010), diselesaikan dengan cyclical coordinate descent pada bentuk konveks Spinu
     (Griveau-Billion, Richard & Roncalli 2013), lalu diskalakan ke anggaran volatilitas profil (tanpa leverage; forex
     tidak ikut). Tanpa expected return,
     jadi menguji apakah estimasi return (drift + likuiditas) menambah nilai di atas diversifikasi risiko murni.
  7. Rating per aset: Sharpe ex-ante = (expected return kondisional − yield kas) / volatilitas 3 tahun, dipetakan ke
     skala AAA…C (lihat RATINGS).

Pilihan fleksibel: estimasi per aset per tanggal (langkah 1–3) tidak bergantung pada aset mana yang boleh dibeli, jadi
disimpan sebagai "engine" (build_engine/export_engine). Langkah 4–6 (simulate, longrun) dihitung ulang untuk subset aset,
profil risiko, dan rating minimum pilihan pengguna. Dashboard menjalankan port JavaScript 1:1 dari simulate, sehingga hasil di
browser identik dengan pipeline (data dibulatkan sebelum simulasi, PRNG bootstrap sama).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 4            # horizon (minggu) = periode rebalance
LAG_DAYS = 9     # Jumat t memakai data likuiditas Rabu <= t − 9 hari
MIN_TRAIN = 104  # minggu
WIN = 520        # jendela training maks (10 thn)


# ------------------------------------------------------------------ sinyal likuiditas point-in-time
def _pc1(Zt: pd.DataFrame) -> pd.Series | None:
    Zt = Zt.dropna(how="all").fillna(0.0)
    Zt = Zt.loc[:, Zt.std() > 0]
    if len(Zt) < 52 or Zt.shape[1] < 2:
        return None
    vals, vecs = np.linalg.eigh(np.cov(Zt.values.T))
    w = vecs[:, np.argmax(vals)]
    if w[0] < 0:
        w = -w
    w = w / np.abs(w).sum()
    g = Zt @ w
    sd = float(g.std()) or 1.0
    return g / sd


def gli_pit(Z: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Level & momentum 4 mgg GLI yang hanya memakai data s/d (tanggal − LAG_DAYS)."""
    Z = Z.sort_index()
    out = []
    for d in dates:
        cut = d - pd.Timedelta(days=LAG_DAYS)
        Zt = Z[Z.index <= cut].iloc[-WIN:]
        g = _pc1(Zt)
        if g is None or len(g) < 6:
            out.append((np.nan, np.nan))
            continue
        out.append((float(g.iloc[-1]), float(g.iloc[-1] - g.iloc[-5])))
    return pd.DataFrame(out, index=dates, columns=["gli", "mom"])


# ------------------------------------------------------------------ statistik
def _ols_nw(y: np.ndarray, X: np.ndarray, lag: int = H) -> tuple[np.ndarray, np.ndarray]:
    """OLS + standard error Newey-West (return 4 minggu saling tumpang tindih)."""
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
    se = np.sqrt(np.clip(np.diag(V), 1e-18, None))
    return b, b / se


def _group(cls: str) -> str:
    """Kelompok aset untuk prior drift & CMA. Saham sektor/faktor dan REIT ikut kelompok indeks saham."""
    if cls.startswith(("Indeks", "Saham", "Properti")):
        return "idx"
    return "fx" if cls == "Forex" else "cmd" if cls in ("Logam", "Komoditas", "Pertanian") else cls


def _fit(R4: pd.DataFrame, S: pd.DataFrame, i: int, classes: dict, C4: pd.DataFrame | None = None) -> dict:
    """Estimasi per aset di posisi i (hanya target yang sudah terealisasi: j + H <= i).

    C4 (opsional): carry 4 minggu point-in-time per aset obligasi (yield Treasury di tenor aset / 13). Untuk aset ini
    regresi memakai return di atas carry, lalu drift = carry sekarang + rata-rata kelebihan (di-shrink ke nol). Expected
    return obligasi jadi ikut naik-turun dengan level suku bunga, bukan hanya rata-rata historis."""
    lo = max(0, i - WIN)
    hi = i - H + 1
    res = {}
    sh_cls: dict[str, list] = {}
    for a in R4.columns:
        y = R4[a].iloc[lo:hi]
        x = S.iloc[lo:hi]
        has_c = C4 is not None and a in C4 and not np.isnan(C4[a].iloc[i])
        if has_c:
            y = y - C4[a].iloc[lo:hi]
        m = y.notna() & x.notna().all(axis=1)
        if m.sum() < MIN_TRAIN:
            continue
        yv, xv = y[m].values, x[m].values
        X = np.column_stack([np.ones(len(yv)), xv])
        b, t = _ols_nw(yv, X)
        sd = float(np.std(yv))
        res[a] = {"a": b[0], "b": b[1:], "t": t[1:], "t_a": t[0], "sd4": sd, "n": int(m.sum()),
                  "mean": float(np.mean(yv)), "carry": float(C4[a].iloc[i]) if has_c else None}
        if not has_c:
            sh_cls.setdefault(_group(classes[a]), []).append(np.mean(yv) / sd if sd > 0 else 0.0)
    prior = {g: float(np.mean(v)) for g, v in sh_cls.items()}
    for a, r in res.items():
        w = r["n"] / (r["n"] + 260.0)                       # makin panjang histori, makin percaya drift sendiri
        sh = r["mean"] / r["sd4"] if r["sd4"] > 0 else 0.0
        if r["carry"] is not None:
            # carry + premi di atas carry, di-shrink James-Stein ke 0: selisih realisasi vs carry sebagian besar
            # adalah perubahan yield satu arah di sampel (mis. 2022), bukan premi yang bisa diharapkan berulang
            r["drift"] = r["carry"] + r["mean"] * float(np.clip(1 - 1 / max(r["t_a"] ** 2, 1e-9), 0, 1))
        else:
            r["drift"] = (w * sh + (1 - w) * prior.get(_group(classes[a]), 0.0)) * r["sd4"]
        r["b_js"] = r["b"] * np.clip(1 - 1 / np.maximum(r["t"] ** 2, 1e-9), 0, None)
    return res


def _optimize(mu: np.ndarray, cov: np.ndarray, kappa: float, cap: float, gross: float) -> np.ndarray:
    """max w'μ − w'Σw/(2κ) s.t. 0<=w<=cap, Σw<=gross. Projected gradient dipercepat (FISTA, Beck & Teboulle 2009)
    dengan adaptive restart (O'Donoghue & Candès 2015); n kecil."""
    n = len(mu)
    if n == 0 or not np.any(mu > 0):
        return np.zeros(n)
    L = float(np.abs(cov).sum(1).max()) / kappa          # batas atas λmax (Gershgorin), sama persis di browser
    step = 1.0 / max(L, 1e-9)
    w = np.zeros(n)
    y = w.copy()
    t = 1.0
    for _ in range(3000):
        g = mu - cov @ y / kappa
        w_new = _project(y + step * g, cap, gross)
        if np.abs(w_new - w).max() < 1e-9:
            w = w_new
            break
        if float(g @ (w_new - w)) < 0:                     # restart saat arah memburuk
            t = 1.0
            y = w_new
        else:
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = w_new + ((t - 1) / t_new) * (w_new - w)
            t = t_new
        w = w_new
    return w


def _erc(C: np.ndarray, tol: float = 1e-10, sweeps: int = 500) -> np.ndarray:
    """Bobot equal risk contribution (jumlah 1). Spinu: min ½x'Σx − Σ b·ln x (b = 1/n), w = x/Σx; tiap koordinat punya
    solusi tertutup x_i = (−s + √(s² + 4σ_ii·b)) / (2σ_ii), s = Σ_{j≠i} σ_ij x_j (Griveau-Billion, Richard & Roncalli 2013).
    Mulai dari inverse-vol. Dicerminkan 1:1 di browser (ALG.erc)."""
    n = len(C)
    if n == 0:
        return np.zeros(0)
    b = 1.0 / n
    x = 1.0 / np.sqrt(np.diag(C))
    x = x / x.sum()
    for _ in range(sweeps):
        mx = 0.0
        for i in range(n):
            cii = C[i, i]
            s_ = float(C[i] @ x) - cii * x[i]
            xi = (-s_ + np.sqrt(s_ * s_ + 4 * cii * b)) / (2 * cii)
            mx = max(mx, abs(xi - x[i]))
            x[i] = xi
        if mx < tol:
            break
    return x / x.sum()


def _project(v: np.ndarray, cap: float, gross: float) -> np.ndarray:
    """Proyeksi ke {0<=w<=cap, Σw<=gross}."""
    w = np.clip(v, 0, cap)
    if w.sum() <= gross:
        return w
    lo, hi = 0.0, float(v.max())
    for _ in range(60):
        th = (lo + hi) / 2
        if np.clip(v - th, 0, cap).sum() > gross:
            lo = th
        else:
            hi = th
    return np.clip(v - hi, 0, cap)


COV_WIN = 156    # minggu untuk kovarians & volatilitas
# Rating = Sharpe ex-ante: (expected return kondisional − yield kas) / volatilitas, per tahun (Sharpe 1994),
# dipetakan ke skala ala rating kredit. "B" ke atas = diperkirakan mengalahkan kas.
RATINGS = (("AAA", 0.50), ("AA", 0.40), ("A", 0.30), ("BBB", 0.20), ("BB", 0.10), ("B", 0.0),
           ("CCC", -0.10), ("CC", -0.20), ("C", None))


def rating(sr: float | None) -> str | None:
    if sr is None or not np.isfinite(sr):
        return None
    for g, th in RATINGS:
        if th is None or sr >= th:
            return g
    return None


def _cov(rw: np.ndarray, i: int, cols: list[int], win: int = COV_WIN, shrink: float = 0.5) -> np.ndarray:
    """rw: N×T log return mingguan. Kovarians tahunan `win` minggu terakhir, korelasi di-shrink `shrink` ke nol.
    Shrink 0,5 untuk optimasi (stabil terhadap noise); 0 (kovarians mentah) untuk mengukur risiko, supaya diversifikasi
    tidak terlihat lebih besar dari aslinya (korelasi naik saat krisis)."""
    X = np.nan_to_num(rw[cols, max(0, i - win):i + 1])
    C = np.atleast_2d(np.cov(X)) * 52
    return (1 - shrink) * C + shrink * np.diag(np.diag(C))


def _vol(rw: np.ndarray, i: int, cols: list[int]) -> np.ndarray:
    """Volatilitas tahunan 156 minggu terakhir (NaN dilewati, minimal 26 data)."""
    X = rw[cols, max(0, i - COV_WIN + 1):i + 1]
    out = np.full(len(cols), np.nan)
    for k in range(len(cols)):
        v = X[k][~np.isnan(X[k])]
        if len(v) >= 26:
            out[k] = v.std(ddof=1) * np.sqrt(52)
    return out


def _mulberry32(seed: int):
    """PRNG kecil yang identik dengan versi JavaScript di dashboard (supaya bootstrap bisa direproduksi di browser)."""
    M = 0xFFFFFFFF
    st = [seed & M]

    def nxt() -> float:
        st[0] = (st[0] + 0x6D2B79F5) & M
        a = st[0]
        t = ((a ^ (a >> 15)) * (a | 1)) & M
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & M)) & M) ^ t
        return ((t ^ (t >> 14)) & M) / 4294967296
    return nxt


def _stats(r: np.ndarray, rf: np.ndarray) -> dict:
    if len(r) < 10:
        return {}
    ex = r - rf
    eq = np.exp(np.cumsum(np.log1p(r)))
    yrs = len(r) / 52
    sd = ex.std(ddof=1)
    return {"cagr": round(float(eq[-1] ** (1 / yrs) - 1) * 100, 2),
            "vol": round(float(r.std(ddof=1) * np.sqrt(52)) * 100, 2),
            "sharpe": round(float(ex.mean() / sd * np.sqrt(52)), 2) if sd > 0 else None,
            "maxdd": round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 2)}


def _sharpe_boot(a: np.ndarray, b: np.ndarray, rf: np.ndarray, block: int = 13, reps: int = 1000) -> float | None:
    """P(Sharpe a > Sharpe b) via block bootstrap berpasangan (Künsch 1989)."""
    n = len(a)
    if n < 3 * block:
        return None
    ea, eb = a - rf, b - rf
    rnd = _mulberry32(0)
    nb = -(-n // block)
    win = 0
    for _ in range(reps):
        st = [int(rnd() * (n - block + 1)) for _ in range(nb)]
        idx = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        xa, xb = ea[idx], eb[idx]
        win += (xa.mean() / xa.std()) > (xb.mean() / xb.std())
    return round(win / reps, 3)


def _sig(x: float, d: int = 6) -> float:
    return float(f"{x:.{d}g}")


# ------------------------------------------------------------------ engine (bagian yang tidak bergantung pada pilihan aset)
def build_engine(closes: dict[str, pd.Series], meta: dict[str, dict], Z: pd.DataFrame, rf_daily: pd.Series | None,
                 carry: pd.DataFrame | None = None) -> dict:
    """Semua estimasi per aset per tanggal rebalance. Pilihan aset/kelas, porsi dasar, dan filter rating dihitung
    belakangan (di simulate, dan identik di browser) dari engine ini."""
    px = pd.DataFrame(closes).sort_index()
    # buang hari terakhir yang hanya berisi sebagian kecil aset (mis. Sabtu/Minggu: cuma crypto). Tanpa ini, run akhir
    # pekan membuat minggu baru yang isinya hanya BTC, dan alokasi "sekarang" hanya bisa memilih BTC.
    ok = px.notna().sum(axis=1) >= 0.5 * px.shape[1]
    if ok.any():
        px = px.loc[:ok[ok].index.max()]
    pw = px.resample("W-FRI").last()
    Rw = np.log(pw).diff()
    T = len(pw)
    S = gli_pit(Z, pw.index)
    first = next((i for i in range(T) if S.iloc[:i + 1].dropna().shape[0] >= MIN_TRAIN + H), None)
    # keputusan hari ini memakai data likuiditas terbaru (tanpa jeda); baris ini tidak pernah dipakai di backtest
    S.iloc[T - 1] = gli_pit(Z, pd.DatetimeIndex([pw.index[T - 1] + pd.Timedelta(days=LAG_DAYS)])).iloc[0].values
    rf = (rf_daily.resample("W-FRI").last().reindex(pw.index).ffill() / 100 / 52) if rf_daily is not None else pd.Series(0.0, index=pw.index)
    rf = rf.fillna(0.0)
    ids = list(px.columns)
    classes = {a: meta[a]["class"] for a in ids}
    R4 = sum(Rw.shift(-k) for k in range(1, H + 1))
    C4 = None
    if carry is not None and not carry.empty:
        cw = carry.sort_index().resample("W-FRI").last().reindex(pw.index).ffill(limit=2)
        C4 = np.log1p(cw / 100) * H / 52                  # yield % per tahun -> log return 4 minggu
        C4 = C4[[c for c in C4.columns if c in ids]]
    fit_idx = (list(range(first, T - 1, H)) if first is not None else []) + [T - 1]
    fits = np.full((len(fit_idx), len(ids), 3), np.nan)
    fit_now = {}
    for r, i in enumerate(fit_idx):
        f = _fit(R4, S, i, classes, C4)
        for k, a in enumerate(ids):
            if a in f:
                fits[r, k] = [_sig(f[a]["drift"]), _sig(f[a]["b_js"][0]), _sig(f[a]["b_js"][1])]
        if i == T - 1:
            fit_now = f
    return {"dates": pw.index, "ids": ids, "names": [meta[a]["name"] for a in ids], "classes": [classes[a] for a in ids],
            "rw": np.round(Rw.values.T * 1e5) / 1e5,          # presisi 0,1 bp, sama persis dengan data di browser
            "s": np.round(S.values, 4), "rf": np.round(rf.values, 9), "first": first, "fit_idx": fit_idx, "fits": fits,
            "fit_now": fit_now, "R4": R4, "S": S}


def export_engine(E: dict, params: dict) -> dict:
    def ints(row):
        return [None if np.isnan(v) else int(round(v * 1e5)) for v in row]
    return {"v": 1, "as_of": str(E["dates"][-1].date()), "dates": [str(d.date()) for d in E["dates"]],
            "ids": E["ids"], "names": E["names"], "classes": E["classes"],
            "rw": [ints(r) for r in E["rw"]], "rw_scale": 100000,
            "s": [None if np.isnan(r).any() else [float(r[0]), float(r[1])] for r in E["s"]],
            "rf": [float(x) for x in E["rf"]], "first": E["first"], "fit_idx": E["fit_idx"],
            "fits": [[None if np.isnan(f[0]) else [float(f[0]), float(f[1]), float(f[2])] for f in F] for F in E["fits"]],
            "params": {**params, "horizon_w": H, "win": WIN, "min_train": MIN_TRAIN, "cov_win": COV_WIN,
                       "cma_sr": CMA_SR, "cma_y0": CMA_Y0},
            "ratings": [[g, th] for g, th in RATINGS]}


def sr_at(E: dict, i: int, cols: list[int], use_liq: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mu4, vol tahunan, Sharpe ex-ante) untuk aset `cols` di tanggal fit i."""
    F = E["fits"][E["fit_idx"].index(i)]
    x = E["s"][i]
    liq = use_liq and not np.isnan(x).any()
    mu4 = F[cols, 0] + (F[cols, 1:] @ x if liq else 0.0)
    vol = _vol(E["rw"], i, cols)
    return mu4, vol, (mu4 * 13 - E["rf"][i] * 52) / vol


# ------------------------------------------------------------------ simulasi (bergantung pada pilihan aset; dicerminkan 1:1 di browser)
def kelly_frac(dd: float, p: float) -> float:
    """Fraksi Kelly c agar P(pernah turun dd dari puncak/modal) <= p, untuk return lognormal: α^(2/c−1) <= p, α = 1 − dd."""
    lam = np.log(p) / np.log(1 - dd)
    return float(2 / (1 + lam))


# Capital market assumption (CMA) jangka panjang: Sharpe aritmetika per kelompok aset sebagai prior, dicampur dengan
# Sharpe historis aset sendiri seolah prior bernilai CMA_Y0 tahun data. Prior: saham global ~0,25 (premi ekuitas vs T-bill
# 1900– ±3,5–4,5%/thn, vol ±17–20%; Dimson, Marsh & Staunton 2002), komoditas spot 0 (return riil jangka panjang ±0;
# Erb & Harvey 2006), forex 0 (tidak ada premi struktural), crypto 0,1 (belum ada histori jangka panjang, prior hati-hati). Obligasi memakai carry (yield) point-in-time, proxy expected return jangka panjang terbaik.
CMA_SR = {"idx": 0.25, "Crypto": 0.1, "cmd": 0.0, "fx": 0.0}
CMA_Y0 = 30.0


def _cma(E: dict, i: int, cols: list[int], C: np.ndarray) -> np.ndarray:
    """Expected return aritmetika di atas kas per tahun (jangka panjang) untuk aset `cols`."""
    F = E["fits"][E["fit_idx"].index(i)]
    rf_a = E["rf"][i] * 52
    sd = np.sqrt(np.diag(C))
    out = np.empty(len(cols))
    for j, k in enumerate(cols):
        mu_h = F[k, 0] * 13 + sd[j] ** 2 / 2 - rf_a
        cls = E["classes"][k]
        if cls.startswith("Obligasi"):
            out[j] = mu_h
            continue
        y = float(np.sum(~np.isnan(E["rw"][k, :i + 1]))) / 52
        wy = y / (y + CMA_Y0)
        sr_h = mu_h / sd[j] if sd[j] > 0 else 0.0
        out[j] = (wy * sr_h + (1 - wy) * CMA_SR.get(_group(cls), 0.0)) * sd[j]
    return out


def simulate(E: dict, sel: set | None = None, frac: float = 0.22, vmax: float | None = 0.10, cap: float = 0.25,
             gross: float = 1.0, cost_bp: float = 10.0, min_sr: float | None = None, dd: float | None = None) -> dict:
    """frac = fraksi Kelly (1 = Kelly penuh); vmax = anggaran volatilitas tahunan (None = tanpa batas).
    dd (opsional) hanya untuk laporan peluang drawdown."""
    ids, rw, S, rf = E["ids"], E["rw"], E["s"], E["rf"]
    T = rw.shape[1]
    use = [k for k, a in enumerate(ids) if sel is None or a in sel]
    fpos = {i: r for r, i in enumerate(E["fit_idx"])}

    def weights_at(i: int, use_liq: bool, fr: float = frac, vm: float | None = vmax, cma: bool = False) -> tuple[dict, dict]:
        F = E["fits"][fpos[i]]
        cols = [k for k in use if not np.isnan(F[k, 0]) and not np.isnan(rw[k, i])]
        info = {"exposure": 0.0}
        if not cols:
            return {}, info
        x = S[i]
        liq = use_liq and not np.isnan(x).any()
        mu4 = F[cols, 0] + (F[cols, 1:] @ x if liq else 0.0)
        if min_sr is not None:                              # filter rating walk-forward (rating di tanggal itu)
            sr = (mu4 * 13 - rf[i] * 52) / _vol(rw, i, cols)
            keep = [j for j in range(len(cols)) if sr[j] >= min_sr]
            cols, mu4 = [cols[j] for j in keep], mu4[keep]
            if not cols:
                return {}, info
        win = WIN if cma else COV_WIN                       # strategis: risiko jangka panjang (10 thn)
        C = _cov(rw, i, cols, win)
        Cr = _cov(rw, i, cols, win, 0.0)
        # mu4 = expected log return; Kelly butuh return aritmetika di atas kas: μ = E[log r] + σ²/2 − r_f
        mu = _cma(E, i, cols, C) if cma else mu4 * 13 + np.diag(C) / 2 - rf[i] * 52
        w = _optimize(mu, C, fr, cap, gross)
        if w.sum() <= 1e-6:
            return {}, info
        if vm is not None:                                  # anggaran risiko: skala turun kalau vol > batas profil
            v = float(np.sqrt(w @ Cr @ w))
            if v > vm:
                w = w * (vm / v)
        info.update(exposure=float(w.sum()), mu_p=float(w @ mu), var_p=float(w @ Cr @ w), rf=float(rf[i] * 52))
        return {k: float(wk) for k, wk in zip(cols, w)}, info

    def rp_at(i: int) -> dict:
        """Risk parity (ERC) atas aset terpilih yang punya data di i, diskalakan ke anggaran vol, maks `gross`/`cap`.
        Forex tidak ikut: risk parity klasik membagi risiko antar kelas aset yang punya premi (saham, obligasi, komoditas);
        pair forex bervolatilitas rendah tanpa premi struktural akan menyedot bobot terbesar."""
        F = E["fits"][fpos[i]]
        cols = [k for k in use if not np.isnan(F[k, 0]) and not np.isnan(rw[k, i]) and E["classes"][k] != "Forex"]
        if not cols:
            return {}
        C = _cov(rw, i, cols)
        keep = [j for j in range(len(cols)) if C[j, j] > 0]
        if not keep:
            return {}
        cols = [cols[j] for j in keep]
        C = C[np.ix_(keep, keep)]
        w = _erc(C)
        Cr = _cov(rw, i, cols, COV_WIN, 0.0)
        v = float(np.sqrt(w @ Cr @ w))
        sc = gross if vmax is None or v <= 0 else min(gross, vmax / v)
        w = np.minimum(w * sc, cap)
        return {k: float(wk) for k, wk in zip(cols, w)}

    # ---------------- backtest walk-forward
    first = E["first"]
    rets = {k: np.full(T, np.nan) for k in ("liq", "static", "ew", "rp")}
    exp_hist, turn = [], {"liq": 0.0, "static": 0.0, "rp": 0.0}
    if first is not None and use:
        cur = {"liq": {}, "static": {}, "rp": {}}
        for i in range(first, T - 1):
            if (i - first) % H == 0:
                for k, ul in (("liq", True), ("static", False), ("rp", None)):
                    w_new = rp_at(i) if k == "rp" else weights_at(i, ul)[0]
                    tv = sum(abs(w_new.get(a, 0.0) - cur[k].get(a, 0.0)) for a in set(w_new) | set(cur[k]))
                    turn[k] += tv
                    cur[k] = w_new
                    rets[k][i + 1] = -tv * cost_bp / 1e4      # biaya dibebankan di minggu berikutnya
                exp_hist.append({"d": str(E["dates"][i].date()), "exp": round(sum(cur["liq"].values()), 3),
                                 "gli": None if np.isnan(S[i, 0]) else round(float(S[i, 0]), 2)})
            r_next = np.expm1(rw[:, i + 1])
            for k in ("liq", "static", "rp"):
                w = cur[k]
                pr = sum(wa * (0.0 if np.isnan(r_next[a]) else r_next[a]) for a, wa in w.items()) + (1 - sum(w.values())) * rf[i + 1]
                rets[k][i + 1] = (0.0 if np.isnan(rets[k][i + 1]) else rets[k][i + 1]) + pr
            av = [r_next[a] for a in use if not np.isnan(r_next[a])]
            rets["ew"][i + 1] = float(np.mean(av)) if av else 0.0
    ok = ~np.isnan(rets["liq"])
    bt = None
    if ok.sum() > 52:
        r = {k: v[ok] for k, v in rets.items()}
        rfo = rf[ok]
        dates = E["dates"][ok]
        yrs = ok.sum() / 52
        eq = {k: np.exp(np.cumsum(np.log1p(v))) for k, v in r.items()}
        step = max(1, len(dates) // 260)
        bt = {
            "start": str(dates[0].date()), "weeks": int(len(dates)),
            "liq": {**_stats(r["liq"], rfo), "turnover": round(float(turn["liq"] / yrs * 100), 0),
                    "avg_exp": round(float(np.mean([e["exp"] for e in exp_hist])) * 100, 1) if exp_hist else None},
            "static": {**_stats(r["static"], rfo), "turnover": round(float(turn["static"] / yrs * 100), 0)},
            "ew": _stats(r["ew"], rfo),
            "rp": {**_stats(r["rp"], rfo), "turnover": round(float(turn["rp"] / yrs * 100), 0)},
            "p_beats_static": _sharpe_boot(r["liq"], r["static"], rfo),
            "p_beats_ew": _sharpe_boot(r["liq"], r["ew"], rfo),
            "p_beats_rp": _sharpe_boot(r["liq"], r["rp"], rfo),
            "curve": [{"d": str(dates[j].date()), **{k: round(float(eq[k][j]), 4) for k in ("liq", "static", "ew", "rp")}}
                      for j in range(0, len(dates), step)],
            "exposure": exp_hist,
        }

    # ---------------- alokasi sekarang
    i_now = T - 1
    w_now, info = weights_at(i_now, True)
    w_st, _ = weights_at(i_now, False)
    w_rp = rp_at(i_now)
    cols = list(w_now)
    wv = np.array([w_now[k] for k in cols])
    port_vol = float(np.sqrt(wv @ _cov(rw, i_now, cols, COV_WIN, 0.0) @ wv)) * 100 if cols else 0.0
    mu_now = {}
    if cols:
        mu4, _, _ = sr_at(E, i_now, cols)
        mu_now = dict(zip(cols, mu4 * 13 * 100))
    inv = float(wv.sum()) if cols else 0.0
    rf_now = float(rf[-1]) * 52 * 100
    x = S[i_now]
    sz = {"frac": round(frac, 4), "dd": dd}
    if info.get("mu_p") is not None:
        mp, vp, r0 = info["mu_p"], info["var_p"], info["rf"]
        sz.update(mu_p=round(mp * 100, 2), vol_p=round(float(np.sqrt(vp)) * 100, 2),
                  exp_cagr=round((r0 + mp - vp / 2) * 100, 2),
                  full_kelly=round(mp / vp, 2) if vp > 0 else None)  # leverage Kelly penuh untuk keranjang ini
        if dd is not None and vp > 0:
            ex = 2 * (r0 + mp) / vp - 1
            sz["p_dd"] = round(float((1 - dd) ** ex) if ex > 0 else 1.0, 4)
    else:
        sz.update(exp_cagr=round(rf_now, 2))
    return {
        "w": {ids[k]: v for k, v in w_now.items()}, "w_static": {ids[k]: v for k, v in w_st.items()},
        "w_rp": {ids[k]: v for k, v in w_rp.items()}, "invested_rp": round(float(sum(w_rp.values())), 4),
        "signal": {"gli": None if np.isnan(x[0]) else round(float(x[0]), 2), "mom": None if np.isnan(x[1]) else round(float(x[1]), 2)},
        "invested": round(inv, 4), "invested_static": round(float(sum(w_st.values())), 4), "cash": round(1 - inv, 4),
        "rf_ann": round(rf_now, 2),
        "exp_ret": round(float(sum(w_now[k] * mu_now[k] for k in cols) + (1 - inv) * rf_now), 2),
        "exp_vol": round(port_vol, 2),
        "sizing": sz,
        "backtest": bt,
        "_strategic": lambda fr, vm: weights_at(i_now, False, fr, vm, True)[0],
    }


# ------------------------------------------------------------------ proyeksi jangka panjang (Monte Carlo)
QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def _mb_vec(seeds: np.ndarray):
    """mulberry32 tervektorisasi: satu aliran per jalur (identik dengan rnd32 di browser)."""
    M = np.uint64(0xFFFFFFFF)
    st = seeds.astype(np.uint64) & M

    def nxt() -> np.ndarray:
        nonlocal st
        st = (st + np.uint64(0x6D2B79F5)) & M
        a = st
        t = ((a ^ (a >> np.uint64(15))) * (a | np.uint64(1))) & M
        t = ((t + (((t ^ (t >> np.uint64(7))) * (t | np.uint64(61))) & M)) & M) ^ t
        return ((t ^ (t >> np.uint64(14))) & M).astype(np.float64) / 4294967296
    return nxt


def _q(a: np.ndarray) -> list:
    return [float(v) for v in np.quantile(a, QS)]


def longrun(E: dict, ports: dict[str, dict], main: str, years: int = 40, paths: int = 1000, block: int = 26,
            hist_max: int = 1040, dca_months: tuple = (3, 6, 12, 24), dd: dict | None = None) -> dict | None:
    """Monte Carlo jangka panjang untuk beberapa portofolio strategis {nama: {kolom: bobot}} dengan bilangan acak yang
    sama (common random numbers), plus lump sum vs DCA untuk portofolio `main`. Dicerminkan 1:1 di browser (ALG.longrun)."""
    rw, rf, T = E["rw"], E["rf"], E["rw"].shape[1]
    held = sorted({k for w in ports.values() for k, v in w.items() if v > 0})
    start = max(1, T - hist_max)
    if held:
        ok = ~np.isnan(rw[held, :]).any(0)
        s2 = next((t for t in range(start, T) if ok[t:].all()), T)
        if T - s2 >= 260:
            start = s2
    Nh = T - start
    if Nh < 104:
        return None
    rfw = float(rf[T - 1])
    W = years * 52
    cma = dict(zip(held, _cma(E, T - 1, held, _cov(rw, T - 1, held, WIN)))) if held else {}
    # --- return mingguan historis tiap portofolio, dipusatkan ke drift jangka panjang (capital market assumption)
    Ls, info = {}, {}
    for name, w in ports.items():
        P = np.full(Nh, (1 - sum(w.values())) * rfw)
        for k, wk in w.items():
            if wk <= 0:
                continue
            x = rw[k, start:T]
            e = np.nan_to_num(x - np.nanmean(x))
            m = (rfw * 52 + cma[k]) / 52 - np.nanvar(x, ddof=1) / 2   # log drift mingguan dari CMA aritmetika
            P = P + wk * np.expm1(m + e)
        L = np.log1p(P)
        se = float(L.std(ddof=1)) * np.sqrt(52) / np.sqrt(Nh / 52)   # ketidakpastian drift per tahun
        Ls[name] = (L, se)
        info[name] = {"w": {E["ids"][k]: round(v, 4) for k, v in w.items() if v > 0},
                      "cma": {E["ids"][k]: round((cma[k] + rfw * 52) * 100, 2) for k, v in w.items() if v > 0}, "invested": round(float(sum(w.values())), 4),
                      "mu": round(float(L.mean()) * 52 * 100, 2), "vol": round(float(L.std(ddof=1)) * np.sqrt(52) * 100, 2),
                      "se": round(se * 100, 2)}
    # --- jalur bootstrap (stationary bootstrap, Politis & Romano 1994)
    nxt = _mb_vec((np.arange(paths, dtype=np.uint64) * np.uint64(2654435761) + np.uint64(12345)))
    u1, u2 = nxt(), nxt()
    z = np.sqrt(-2 * np.log(1 - u1)) * np.cos(2 * np.pi * u2)
    idx = np.empty((paths, W), dtype=np.int64)
    cur = np.floor(nxt() * Nh).astype(np.int64)
    idx[:, 0] = cur
    for t in range(1, W):
        a, b = nxt(), nxt()
        jump = a < 1.0 / block
        cur = np.where(jump, np.floor(b * Nh).astype(np.int64), (cur + 1) % Nh)
        idx[:, t] = cur
    yrs = np.arange(1, years + 1)
    ye = yrs * 52 - 1

    def summarize(Wy: np.ndarray, mdd: np.ndarray, ddl: float | None) -> list:
        out = []
        for j, y in enumerate(yrs):
            wq = _q(Wy[:, j])
            cash = (1 + rfw) ** (52 * y)
            o = {"y": int(y), "w": [round(v, 4) for v in wq], "cagr": [round((v ** (1 / y) - 1) * 100, 2) for v in wq],
                 "p_loss": round(float(np.mean(Wy[:, j] < 1)), 4), "p_cash": round(float(np.mean(Wy[:, j] < cash)), 4),
                 "mdd50": round(float(np.quantile(mdd[:, j], 0.5)) * 100, 1), "mdd5": round(float(np.quantile(mdd[:, j], 0.05)) * 100, 1)}
            if ddl is not None:
                o["p_dd"] = round(float(np.mean(mdd[:, j] <= -ddl)), 4)
            out.append(o)
        return out

    res = {}
    lw_main = None
    for name, (L, se) in Ls.items():
        lw = L[idx] + (z * se / 52)[:, None]
        cum = np.cumsum(lw, axis=1)
        peak = np.maximum.accumulate(np.maximum(cum, 0.0), axis=1)
        mdd = np.expm1(np.minimum.accumulate(cum - peak, axis=1))
        res[name] = {**info[name], "years": summarize(np.exp(cum[:, ye]), mdd[:, ye], (dd or {}).get(name))}
        if name == main:
            lw_main = lw
            g = np.exp(L)[idx] * np.exp(z * se / 52)[:, None]   # = exp(lw), dihitung sama persis seperti di browser
    # --- lump sum vs DCA (modal sama, horizon sama; uang yang belum masuk dapat yield kas)
    dca = []
    if lw_main is not None:
        Wls = np.exp(np.cumsum(lw_main, axis=1))[:, ye]
        for m in dca_months:
            inst = {int(round(j * 52 / 12)) for j in range(m)}
            cash, inv = np.ones(paths), np.zeros(paths)
            pk, md = np.ones(paths), np.zeros(paths)
            Wy, My = np.empty((paths, years)), np.empty((paths, years))
            for t in range(W):
                if t in inst:
                    inv = inv + 1.0 / m
                    cash = cash - 1.0 / m
                inv = inv * g[:, t]
                cash = cash * (1 + rfw)
                tot = inv + cash
                pk = np.maximum(pk, tot)
                md = np.minimum(md, tot / pk - 1)
                if t % 52 == 51:
                    Wy[:, t // 52], My[:, t // 52] = tot, md
            rows = summarize(Wy, My, None)
            for j, r in enumerate(rows):
                r["p_ls_win"] = round(float(np.mean(Wls[:, j] > Wy[:, j])), 4)
            dca.append({"months": m, "years": rows})
    return {"paths": paths, "years": years, "block": block, "hist_weeks": int(Nh), "hist_start": str(E["dates"][start].date()),
            "rf": round(rfw * 52 * 100, 2), "main": main, "ports": res, "dca": dca}


# ------------------------------------------------------------------ utama
# dd = batas drawdown, p = peluang maks melewatinya (menentukan fraksi Kelly), vol = anggaran volatilitas tahunan.
# Anggaran vol ≈ dd / 2,5: drawdown terburuk portofolio terdiversifikasi historis kira-kira 2–3× volatilitas tahunannya
# (mis. 60/40 vol ±10% → ±30% di 2008); dicek ulang lewat Monte Carlo (p_dd).
PROFILES = {"k": {"name": "Konservatif", "dd": 0.15, "p": 0.10, "vol": 0.06},
            "m": {"name": "Moderat", "dd": 0.25, "p": 0.10, "vol": 0.10},
            "a": {"name": "Agresif", "dd": 0.40, "p": 0.10, "vol": 0.16}}


def run(closes: dict[str, pd.Series], meta: dict[str, dict], Z: pd.DataFrame, rf_daily: pd.Series | None,
        profiles: dict | None = None, profile: str = "m", cap: float = 0.25, gross: float = 1.0, cost_bp: float = 10.0,
        carry: pd.DataFrame | None = None, lr_years: int = 40, lr_paths: int = 1000) -> dict:
    """closes: {id: harga harian}; meta: {id: {"name","class"}}; Z: faktor likuiditas ter-z (mingguan, tanda sudah searah).
    Hasil default = semua aset. Kunci "_engine" berisi data untuk menghitung ulang alokasi di browser (pilihan kelas aset,
    profil risiko, filter rating)."""
    profiles = {k: {**v, "frac": round(kelly_frac(v["dd"], v["p"]), 4)} for k, v in (profiles or PROFILES).items()}
    P = profiles[profile]
    E = build_engine(closes, meta, Z, rf_daily, carry)
    sim = simulate(E, None, P["frac"], P.get("vol"), cap, gross, cost_bp, dd=P["dd"])
    strat = sim.pop("_strategic")
    ports = {k: strat(v["frac"], v.get("vol")) for k, v in profiles.items()}
    ports["kelly"] = strat(1.0, None)
    lr = longrun(E, ports, profile, lr_years, lr_paths, dd={k: v["dd"] for k, v in profiles.items()})
    ids, T = E["ids"], len(E["dates"])
    i_now = T - 1
    fit = E["fit_now"]
    R4, S = E["R4"], E["S"]
    x = S.iloc[i_now].values
    have = [k for k, a in enumerate(ids) if a in fit]
    _, vol, sr = sr_at(E, i_now, have) if have else (None, [], [])
    assets = []
    for j, k in enumerate(have):
        a = ids[k]
        f = fit[a]
        liq_part = float(f["b_js"] @ x) if not np.isnan(x).any() else 0.0
        mu4 = f["drift"] + liq_part
        y, s_ = R4[a].iloc[:i_now - H + 1], S["gli"].iloc[:i_now - H + 1]
        up, dn = y[s_ > 0.5].mean(), y[s_ < -0.5].mean()
        srj = None if not np.isfinite(sr[j]) else float(sr[j])
        assets.append({
            "id": a, "name": E["names"][k], "class": E["classes"][k],
            "w": round(float(sim["w"].get(a, 0.0)), 4), "w_static": round(float(sim["w_static"].get(a, 0.0)), 4),
            "w_rp": round(float(sim["w_rp"].get(a, 0.0)), 4),
            "mu_ann": round(mu4 * 13 * 100, 2), "mu_drift_ann": round(f["drift"] * 13 * 100, 2), "mu_liq_ann": round(liq_part * 13 * 100, 2),
            "vol_ann": None if np.isnan(vol[j]) else round(float(vol[j]) * 100, 1),
            "sr": None if srj is None else round(srj, 3), "rating": rating(srj),
            "beta_gli": round(float(f["b"][0]) * 100, 2), "t_gli": round(float(f["t"][0]), 2),
            "beta_mom": round(float(f["b"][1]) * 100, 2), "t_mom": round(float(f["t"][1]), 2),
            "ret_exp": None if pd.isna(up) else round(float(np.expm1(up)) * 100, 2),
            "ret_con": None if pd.isna(dn) else round(float(np.expm1(dn)) * 100, 2),
            "n": f["n"],
            "carry_ann": None if f.get("carry") is None else round(float(np.expm1(f["carry"] * 13)) * 100, 2),
        })
    params = {"profiles": profiles, "profile": profile, "cap": cap, "gross": gross, "cost_bp": cost_bp, "horizon_w": H,
              "lag_days": LAG_DAYS, "lr_years": lr_years, "lr_paths": lr_paths}
    bt = sim["backtest"]
    if bt:
        bt["rule"] = (f"Rebalance tiap {H} minggu, Kelly fraksional {P['frac']:.2f}× (profil {P['name']}), maks {cap:.0%} per aset, total maks {gross:.0%}, "
                      f"biaya {cost_bp:g} bp per turnover, kas mendapat yield T-bill 3 bulan. Return dalam mata uang kuotasi masing-masing aset.")
    return {
        "as_of": str(E["dates"][i_now].date()),
        **{k: sim[k] for k in ("signal", "invested", "invested_static", "invested_rp", "cash", "rf_ann", "exp_ret", "exp_vol", "sizing")},
        "params": params,
        "ratings": [[g, th] for g, th in RATINGS],
        "assets": sorted(assets, key=lambda r: (-r["w"], -r["mu_ann"])),
        "backtest": bt,
        "longrun": lr,
        "_engine": export_engine(E, params),
    }
