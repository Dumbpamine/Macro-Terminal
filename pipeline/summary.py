"""Ringkasan eksekutif berbasis aturan (tanpa LLM) untuk tiap bagian analisis dan tiap aset.

Format tiap ringkasan: {"head": satu kalimat inti, "points": 2–4 poin kunci, "so": artinya / implikasi}.
Semua angka diambil dari hasil pipeline yang sama dengan yang tampil di dashboard.
"""
from __future__ import annotations

import traceback

LIQ = {"Expanding": "mengembang", "Contracting": "menyusut", "Neutral": "netral"}


def _p(x, d=0):
    return "—" if x is None else f"{x * 100:.{d}f}%"


def _s(x, d=1, suf=""):
    return "—" if x is None else f"{x:+.{d}f}{suf}"


def _pct(x):
    return "—" if x is None else f"{x:.0f}"


def _mid(fc: dict) -> dict | None:
    return (fc or {}).get("21d") or next(iter((fc or {}).values()), None)


def _ml_h(res: dict, h: str = "21") -> dict:
    return (((res.get("ml") or {}).get("horizons") or {}).get(h)) or {}


def _q_h(res: dict, h: str = "21") -> dict:
    return (((res.get("quant") or {}).get("horizons") or {}).get(h)) or {}


# ------------------------------------------------------------------ bagian
def overview(res: dict) -> dict:
    L, R, Q, V = res.get("liquidity") or {}, res.get("regime") or {}, res.get("quadrant") or {}, res.get("vol") or {}
    parts = []
    if L.get("state"):
        parts.append(f"likuiditas {LIQ.get(L['state'], L['state'])}")
    if R.get("current"):
        parts.append(f"regime {R['current']} ({_p(max(R['probs']))})")
    if Q.get("top"):
        parts.append(f"makro condong {Q['top']}")
    head = ("Kondisi saat ini: " + ", ".join(parts) + ".") if parts else "Sebagian data makro belum tersedia di run ini."
    rows = [(a["name"], _mid(a.get("forecast"))) for a in res.get("assets", [])]
    rows = [(n, f) for n, f in rows if f and f.get("pstar") is not None]
    pts = []
    if rows:
        up = sorted(rows, key=lambda x: -x[1]["pstar"])[:3]
        dn = sorted(rows, key=lambda x: x[1]["pstar"])[:3]
        pts.append("Peluang naik 21 hari tertinggi: " + ", ".join(f"{n} {_p(f['pstar'])}" for n, f in up) + ".")
        pts.append("Terendah: " + ", ".join(f"{n} {_p(f['pstar'])}" for n, f in dn) + ".")
    if V.get("state"):
        pts.append(f"Volatilitas {V['state']}, VIX/VIX3M {V.get('ratio')}, VIX di persentil {_pct(V.get('vix_pct'))}.")
    Al = res.get("allocation")
    if Al:
        top = [a["name"] for a in Al["assets"] if a["w"] > 0][:3]
        pts.append(f"Alokasi likuiditas: {_p(Al['invested'])} investasi, {_p(Al['cash'])} kas" + (f"; terbesar {', '.join(top)}." if top else "."))
    th = ((res.get("narrative") or {}).get("themes") or [])
    if th:
        pts.append(f"Narasi terkuat: {th[0]['label']} (z {_s(th[0].get('zI'))}, {th[0].get('state', '').lower()}).")
    m21, q21 = _ml_h(res), _q_h(res)
    ci = m21.get("ci") or {}
    if ci or q21:
        sig = ci.get("p_pos") is not None and ci["p_pos"] >= 0.9
        so = ("Sinyal arah model ML 21 hari signifikan (P(skill>0) " + _p(ci.get("p_pos")) + "), probabilitas arah layak dipakai. "
              if sig else "Sinyal arah model belum terbukti signifikan" + (f" (P(skill>0) {_p(ci.get('p_pos'))})" if ci else "")
              + ", jadi perlakukan peluang naik/turun sebagai kecenderungan lemah. ")
        if q21:
            so += f"Rentang harga lebih bisa dipegang: interval 90% terbukti memuat {_p(q21['fhs']['cov90'])} hasil di uji walk-forward."
    else:
        so = "Kualitas forecast belum terukur di run ini."
    return {"head": head, "points": pts, "so": so.strip()}


def liquidity(res: dict) -> dict | None:
    L, Q, G = res.get("liquidity") or {}, res.get("quadrant") or {}, res.get("global") or {}
    if not L and not Q:
        return None
    st = L.get("state")
    head = (f"Likuiditas {LIQ.get(st, st)}: Global Liquidity Index {_s(L.get('gli'), 2)}, "
            f"{'naik' if (L.get('gli_mom4w') or 0) > 0 else 'turun'} {abs(L.get('gli_mom4w') or 0):.2f} dalam 4 minggu.") if st else "Data likuiditas belum lengkap."
    pts = []
    if L.get("net_liq_tn") is not None:
        pts.append(f"Net Fed liquidity ${L['net_liq_tn']:.2f} T, {_s(L.get('net_liq_chg13w_pct'), 1, '%')} dalam 13 minggu.")
    if G.get("gcb_chg13w") is not None:
        pts.append(f"Neraca 6 bank sentral besar {_s(G['gcb_chg13w'], 1, '%')} dalam 13 minggu (dalam USD).")
    if Q.get("top"):
        pts.append(f"Kuadran makro: {Q['top']} ({_p((Q.get('probs') or {}).get(Q['top']))}); growth {_s(Q.get('G'), 2)}, inflasi {_s(Q.get('Pi'), 2)}.")
    so = {"Expanding": "Likuiditas yang mengembang secara historis mendukung aset berisiko, emas, dan crypto.",
          "Contracting": "Likuiditas yang menyusut secara historis menjadi hambatan bagi aset berisiko; ukuran posisi long sebaiknya lebih hati-hati.",
          }.get(st, "Likuiditas netral: bukan pendorong utama saat ini, arah pasar lebih ditentukan faktor lain.")
    if Q.get("top") == "Stagflation":
        so += " Kuadran stagflasi biasanya berat bagi saham dan obligasi, relatif baik untuk komoditas dan emas."
    elif Q.get("top") == "Goldilocks":
        so += " Kuadran goldilocks biasanya paling ramah untuk saham."
    return {"head": head, "points": pts, "so": so}


def global_macro(res: dict) -> dict | None:
    cs = [c for c in (res.get("global") or {}).get("countries", []) if c.get("rate") is not None]
    if not cs:
        return None
    cut = [c["name"] for c in cs if (c.get("rate_chg_3m") or 0) < 0]
    hike = [c["name"] for c in cs if (c.get("rate_chg_3m") or 0) > 0]
    head = f"{len(cut)} dari {len(cs)} bank sentral memangkas suku bunga dalam 3 bulan terakhir, {len(hike)} menaikkan."
    pts = []
    rr = [c for c in cs if c.get("real") is not None]
    if rr:
        hi, lo = max(rr, key=lambda c: c["real"]), min(rr, key=lambda c: c["real"])
        pts.append(f"Suku bunga riil tertinggi {hi['name']} {_s(hi['real'], 2, '%')}, terendah {lo['name']} {_s(lo['real'], 2, '%')}.")
    eq = [c for c in cs if c.get("eq_1m") is not None]
    if eq:
        b, w = max(eq, key=lambda c: c["eq_1m"]), min(eq, key=lambda c: c["eq_1m"])
        pts.append(f"Saham 1 bulan: terkuat {b['name']} {_s(b['eq_1m'], 1, '%')}, terlemah {w['name']} {_s(w['eq_1m'], 1, '%')}.")
    idn = next((c for c in cs if c.get("code") == "ID"), None)
    if idn:
        pts.append(f"Indonesia: BI rate {idn['rate']:.2f}%, riil {_s(idn.get('real'), 2, '%')}, IHSG {_s(idn.get('eq_1m'), 1, '%')} dan rupiah {_s(idn.get('fx_1m'), 1, '%')} dalam 1 bulan.")
    so = ("Siklus global sedang melonggar, umumnya positif untuk likuiditas dan aset berisiko." if len(cut) > len(hike) + 1
          else "Siklus global sedang mengetat, waspadai tekanan ke valuasi dan mata uang EM." if len(hike) > len(cut) + 1
          else "Arah kebijakan global campuran; perbedaan antarnegara lebih penting daripada tren global.")
    return {"head": head, "points": pts, "so": so}


def regime(res: dict) -> dict | None:
    R = res.get("regime") or {}
    if not R.get("current"):
        return None
    labs, cur = R["labels"], R["current"]
    i = labs.index(cur)
    f4 = (R.get("forecast") or {}).get("4w") or []
    stay4 = f4[i] if f4 else None
    head = f"Pasar dalam regime {cur} dengan keyakinan {_p(max(R['probs']))}."
    pts = []
    if R.get("expected_duration_w"):
        pts.append(f"Rata-rata regime ini bertahan ±{R['expected_duration_w'][i]:.0f} minggu.")
    if stay4 is not None:
        pts.append(f"Peluang masih di regime yang sama 4 minggu lagi: {_p(stay4)}.")
    if f4 and "Risk-off" in labs:
        pts.append(f"Peluang masuk Risk-off dalam 4 minggu: {_p(f4[labs.index('Risk-off')])}.")
    so = {"Risk-on": "Lingkungan mendukung aset berisiko; drawdown cenderung dangkal.",
          "Risk-off": "Lingkungan defensif: volatilitas tinggi, korelasi naik, ukuran posisi sebaiknya diperkecil.",
          }.get(cur, "Regime netral: tidak ada angin kencang dari sisi risk appetite.")
    return {"head": head, "points": pts, "so": so}


def vol(res: dict) -> dict | None:
    V = res.get("vol") or {}
    if not V:
        return None
    head = f"Struktur volatilitas {V.get('state', '—')}: VIX/VIX3M {V.get('ratio')}, VIX di persentil {_pct(V.get('vix_pct'))} historis."
    pts = []
    mv = V.get("move") or {}
    if mv.get("v") is not None:
        pts.append(f"MOVE (vol obligasi) {mv['v']}, z {_s(mv.get('z'), 2)}, {_s(mv.get('chg_1m'), 1)} dalam 1 bulan.")
    neg = [a["name"] for a in res.get("assets", []) if (((a.get("options") or {}).get("gex") or {}).get("total_bn") or 0) < 0]
    pos = [a["name"] for a in res.get("assets", []) if (((a.get("options") or {}).get("gex") or {}).get("total_bn") or 0) > 0]
    if neg or pos:
        pts.append(f"GEX negatif (gerak bisa membesar): {', '.join(neg[:5]) or 'tidak ada'}; positif (gerak teredam): {len(pos)} aset.")
    so = ("Backwardation = stres jangka pendek; permintaan lindung nilai tinggi dan rentang harga melebar."
          if (V.get("ratio") or 0) > 1 else
          "Contango = kondisi normal; tapi VIX di persentil tinggi berarti premi opsi mahal." if (V.get("vix_pct") or 0) >= 80 else
          "Contango = kondisi normal, pasar tidak sedang membayar mahal untuk proteksi.")
    return {"head": head, "points": pts, "so": so}


def narrative(res: dict) -> dict | None:
    N = res.get("narrative") or {}
    th = N.get("themes") or []
    if not th:
        return None
    hot = [t for t in th if (t.get("zI") or 0) > 1]
    head = (f"{len(hot)} narasi sedang memanas, terkuat {th[0]['label']} (z {_s(th[0].get('zI'))})." if hot
            else f"Tidak ada narasi yang memanas; teratas {th[0]['label']} (z {_s(th[0].get('zI'))}).")
    pts = [f"{t['label']}: z {_s(t.get('zI'))}, momentum {_s(t.get('mom'), 2)}, {t.get('state', '').lower()}." for t in th[:3]]
    sc = [(a["name"], (a.get("narr") or {}).get("score")) for a in res.get("assets", [])]
    sc = [x for x in sc if x[1] is not None]
    if sc:
        b, w = max(sc, key=lambda x: x[1]), min(sc, key=lambda x: x[1])
        pts.append(f"Paling didukung narasi: {b[0]} ({_s(b[1], 2)}); paling ditekan: {w[0]} ({_s(w[1], 2)}).")
    so = "Narasi yang memanas sering sudah tercermin di harga; perhatikan bendera priced-in sebelum mengikuti arah narasi."
    return {"head": head, "points": pts, "so": so}


def event(res: dict) -> dict | None:
    S = res.get("scenario") or {}
    F = S.get("fomc") or {}
    cal = res.get("calendar") or []
    if not F and not cal:
        return None
    pts = []
    if F.get("outcomes"):
        top = max(F["outcomes"], key=lambda o: o["p"])
        lab = "tahan" if top["bp"] == 0 else f"{'naik' if top['bp'] > 0 else 'pangkas'} {abs(top['bp'])}bp"
        head = f"Skenario FOMC paling mungkin: {lab} ({_p(top['p'])}), ekspektasi {_s(F.get('expected_bp'), 1, 'bp')}."
        er = {k: v for k, v in (F.get("event_risk_pct") or {}).items() if v}
        if not er and top["p"] >= 0.95:
            pts.append("Pasar menganggap keputusan FOMC hampir pasti; risiko kejutan suku bunga kecil.")
        if er:
            names = {a["id"]: a["name"] for a in res.get("assets", [])}
            t3 = sorted(er.items(), key=lambda x: -(x[1] or 0))[:3]
            pts.append("Paling sensitif ke FOMC: " + ", ".join(f"{names.get(k, k)} ±{v:.2f}%" for k, v in t3) + ".")
    else:
        head = "Belum ada pasar Polymarket untuk FOMC berikutnya."
    cpi = ((S.get("cpi") or {}).get("assets")) or {}
    if cpi:
        names = {a["id"]: a["name"] for a in res.get("assets", [])}
        t3 = sorted(cpi.items(), key=lambda x: -(x[1].get("exp_move_pct") or 0))[:3]
        pts.append("Gerak terbesar di hari CPI: " + ", ".join(f"{names.get(k, k)} ±{v['exp_move_pct']:.2f}%" for k, v in t3) + ".")
    if cal:
        pts.append("Jadwal terdekat: " + "; ".join(f"{c['date']} {c['event']}" for c in cal[:3]) + ".")
    so = "Hindari menambah posisi besar tepat sebelum event dengan gerak harian yang mendekati jarak stop kamu."
    return {"head": head, "points": pts, "so": so}


def quality(res: dict) -> dict | None:
    Qd = res.get("quant") or {}
    hs = Qd.get("horizons") or {}
    if not hs:
        return None
    q21 = hs.get("21") or next(iter(hs.values()))
    F, R = q21["fhs"], q21["raw"]
    used = [h for h, v in (Qd.get("use_fhs") or {}).items() if v]
    head = (f"Interval 90% model FHS memuat {_p(F['cov90'], 1)} hasil aktual (target 90%) di uji walk-forward 21 hari, "
            f"vs {_p(R['cov90'], 1)} untuk return historis mentah.")
    pts = [f"Saat volatilitas tinggi: FHS {_p(F['cov90_hi'], 1)} vs mentah {_p(R['cov90_hi'], 1)}; saat rendah: {_p(F['cov90_lo'], 1)} vs {_p(R['cov90_lo'], 1)}.",
           f"Skor kuantil (pinball) FHS {_s(q21['skill_pinball'] * 100, 1, '%')} vs model mentah.",
           ("FHS dipakai di horizon " + ", ".join(f"{h} hari" for h in used) + ".") if used else "FHS belum lebih baik di horizon mana pun; dashboard tetap memakai MC regime."]
    so = ("Rentang harga dan ukuran Kelly sudah memakai distribusi yang tervalidasi; interval bisa dipakai sebagai acuan stop dan target."
          if used else "Rentang harga masih dari simulasi regime; perlakukan sebagai perkiraan kasar.")
    return {"head": head, "points": pts, "so": so}


def backtest(res: dict) -> dict | None:
    hs = ((res.get("ml") or {}).get("horizons")) or {}
    if not hs:
        return None
    sig = [h for h, v in hs.items() if (v.get("ci") or {}).get("p_pos", 0) >= 0.9]
    v21 = hs.get("21") or next(iter(hs.values()))
    ci = v21.get("ci") or {}
    head = (f"Skill arah model ML 21 hari {_s(v21.get('bss'), 3)} vs base rate"
            + (f", interval 90% {_s(ci.get('lo'), 3)} s/d {_s(ci.get('hi'), 3)}." if ci else "."))
    pts = [f"Horizon dengan skill signifikan (P>0 ≥ 90%): {', '.join(h + ' hari' for h in sig) or 'belum ada'}."]
    pa = [x for x in v21.get("per_asset", []) if x.get("p_pos") is not None]
    nm = {a["id"]: a["name"] for a in res.get("assets", [])}
    good = [nm.get(x["asset"], x["asset"]) for x in sorted(pa, key=lambda x: -x["p_pos"]) if x["p_pos"] >= 0.9]
    if pa:
        pts.append(f"Aset dengan skill 21 hari meyakinkan: {', '.join(good[:6]) or 'belum ada'} ({len(good)} dari {len(pa)}).")
    st = (hs.get("5") or {}).get("strategy") or {}
    if st.get("signal"):
        pts.append(f"Strategi sinyal 5 hari: Sharpe {st['signal'].get('sharpe')} vs buy & hold {st['buyhold'].get('sharpe')}, max drawdown {st['signal'].get('maxdd')}%.")
    so = ("Ada bukti statistik bahwa model mengalahkan base rate; bobot M3 aktif di horizon itu." if sig
          else "Belum ada bukti statistik yang kuat; M3 diberi bobot nol sampai skill-nya meyakinkan, jadi forecast bersandar pada base rate, opsi, dan regime.")
    return {"head": head, "points": pts, "so": so}


def data(res: dict) -> dict | None:
    m = res.get("meta") or {}
    iss = m.get("issues") or []
    err = [x for x in iss if x.get("level") == "error"]
    head = (f"{len(err)} error dan {len(iss) - len(err)} peringatan data di run ini." if iss else "Semua sumber data sehat di run ini.")
    pts = [f"{k}: {v}" for k, v in (m.get("models") or {}).items() if k in ("FRED API", "Distribusi FHS", "M3 ML classifier")]
    so = "Error data membuat bagian terkait memakai cache run sebelumnya; cek daftar di bawah kalau angka terlihat basi." if iss else "Angka di dashboard berasal dari data terbaru."
    return {"head": head, "points": pts, "so": so}


def _lr_y(L: dict, name: str, h: int) -> dict | None:
    P = (L or {}).get("ports", {}).get(name)
    return P["years"][min(h, len(P["years"])) - 1] if P else None


def allocation(res: dict, h: int = 25) -> dict | None:
    """Cermin alExec/alExecPts/alExecSo di dashboard (default: semua aset, profil default, horizon 25 tahun)."""
    Al = res.get("allocation")
    if not Al:
        return None
    sz, bt, Lr = Al.get("sizing") or {}, Al.get("backtest") or {}, Al.get("longrun")
    L = res.get("liquidity") or {}
    prof = (Al.get("params") or {}).get("profiles", {})
    names = {k: v["name"] for k, v in prof.items()}
    pname = names.get((Al.get("params") or {}).get("profile"), "")
    held = [a for a in Al["assets"] if a["w"] > 0]
    st = LIQ.get(L.get("state"), L.get("state") or "—")
    head = (f"Investasikan {_p(Al['invested'])} modal dan simpan {_p(Al['cash'])} sebagai kas: komposisi yang memaksimalkan CAGR "
            f"(Kelly {sz.get('frac', 0):.2f}×) dalam anggaran risiko profil {pname}; likuiditas {st} (GLI {_s(Al['signal'].get('gli'), 2)}).")
    pts = []
    if held:
        pts.append("Pilihan: " + ", ".join(f"{a['name']} {_p(a['w'], 1)}" for a in held[:6]) + ".")
    if sz.get("exp_cagr") is not None:
        pts.append(f"Perkiraan CAGR alokasi saat ini {_s(sz['exp_cagr'], 1, '%')}/thn (disetahunkan dari expected return 1 bulan; vol {sz.get('vol_p', 0):.1f}%)"
                   + (f"; Kelly penuh akan memakai {sz['full_kelly']:.1f}× modal di keranjang ini, profil ini sengaja jauh di bawahnya supaya drawdown terkendali."
                      if sz.get("full_kelly") is not None else "."))
    y = _lr_y(Lr, Lr["main"], h) if Lr else None
    if y:
        npath = f"{Lr['paths']:,}".replace(",", ".")
        pts.append(f"Proyeksi {h} tahun (portofolio strategis, {npath} simulasi): CAGR median {_s(y['cagr'][2], 1, '%')} "
                   f"(90% di antara {_s(y['cagr'][0], 1, '%')} dan {_s(y['cagr'][4], 1, '%')}), peluang rugi {_p(y['p_loss'], 1)}, "
                   f"max drawdown median {y['mdd50']:.0f}% (terburuk 5%: {y['mdd5']:.0f}%).")
        d12 = next((d for d in Lr.get("dca", []) if d["months"] == 12), None)
        if d12:
            dy = d12["years"][h - 1]
            pts.append(f"Lump sum vs DCA 12 bulan: lump sum menang di {_p(dy['p_ls_win'])} simulasi; CAGR median "
                       f"{_s(y['cagr'][2], 2, '%')} vs {_s(dy['cagr'][2], 2, '%')}.")
    if bt.get("liq"):
        pts.append(f"Backtest sejak {bt['start']}: CAGR {bt['liq'].get('cagr'):.1f}% (max drawdown {bt['liq'].get('maxdd'):.1f}%, "
                   f"Sharpe {bt['liq'].get('sharpe'):.2f}) vs tanpa likuiditas {bt['static'].get('cagr'):.1f}% vs equal-weight {bt['ew'].get('cagr'):.1f}%.")
    rated = sorted([a for a in Al["assets"] if a.get("sr") is not None], key=lambda a: -a["sr"])
    if rated:
        lose = sum(1 for a in rated if a["sr"] < 0)
        pts.append("Rating teratas: " + ", ".join(f"{a['name']} {a['rating']}" for a in rated[:4])
                   + (f"; {lose} dari {len(rated)} aset diperkirakan kalah dari kas (CCC ke bawah)." if lose else "."))
    so = ""
    if Lr:
        tr = []
        for k in [*names, "kelly"]:
            yy = _lr_y(Lr, k, h)
            if yy:
                tr.append(f"{'Kelly penuh' if k == 'kelly' else names[k]} {_s(yy['cagr'][2], 1, '%')} (drawdown terburuk {yy['mdd5']:.0f}%)")
        if tr:
            so += (f"CAGR median {h} tahun per profil: {', '.join(tr)}. Tiap naik level, drawdown terburuk bertambah jauh lebih banyak "
                   "daripada tambahan CAGR-nya; pilih profil dengan drawdown yang sanggup kamu tahan tanpa menjual. ")
    so += ("Kalau modalnya sudah ada, lump sum lebih sering menang dari DCA karena pasar lebih sering naik daripada turun; "
           "DCA hanya mengurangi penyesalan jangka pendek. ")
    pb = bt.get("p_beats_static")
    if pb is not None:
        so += (f"Sinyal likuiditas terbukti menambah nilai di backtest (P {_p(pb)}), jadi ikuti perubahan porsi investasi." if pb >= 0.9 else
               f"Sinyal likuiditas cenderung membantu (P {_p(pb)}) tapi belum meyakinkan; ikuti arahnya dengan ukuran moderat." if pb >= 0.6 else
               f"Backtest belum membuktikan timing likuiditas lebih baik dari porsi tetap (P {_p(pb)}); pegang portofolio strategis sebagai jangkar.")
    return {"head": head, "points": pts, "so": so.strip()}


# ------------------------------------------------------------------ per aset
def rates(res: dict) -> dict | None:
    R = res.get("rates") or {}
    cv = {c["tenor"]: c for c in R.get("curve", [])}
    if not cv and not R.get("bonds"):
        return None
    y10, y2 = cv.get(10.0), cv.get(2.0)
    sp = R.get("spreads") or {}
    bp = lambda v: "—" if v is None else f"{v * 100:+.0f} bp"
    if y10:
        move = y10.get("chg_3m") or 0
        trend = "naik" if move > 0.15 else "turun" if move < -0.15 else "datar"
        head = f"Yield Treasury 10Y {y10['y']:.2f}% ({trend}, {bp(y10.get('chg_3m'))} dalam 3 bulan)"
        if y2:
            head += f", 2Y {y2['y']:.2f}%"
        head += "."
    else:
        head = "Kurva yield belum lengkap di run ini."
    pts = []
    s1 = sp.get("10y2y") or sp.get("10y3m")
    if s1:
        lab = "10Y−2Y" if sp.get("10y2y") else "10Y−3M"
        pts.append(f"Spread {lab} {bp(s1['v'])}: " + ("kurva terbalik, sinyal klasik resesi AS 6–18 bulan ke depan." if s1["v"] < 0
                                                    else "kurva normal (positif)." if s1["v"] > 0.25 else "kurva hampir datar."))
    if sp.get("real10"):
        pts.append(f"Yield riil 10Y {sp['real10']['v']:.2f}%, breakeven inflasi {sp.get('breakeven10', {}).get('v', float('nan')):.2f}%.")
    sb = R.get("stock_bond_corr")
    if sb:
        pts.append(f"Korelasi saham–obligasi 1 tahun {sb['v']:+.2f} (rata-rata 5 thn {sb.get('avg_5y')}): "
                   + ("obligasi masih jadi lindung nilai saham." if sb["v"] < 0 else "obligasi bergerak searah saham, efek diversifikasinya berkurang."))
    bonds = [b for b in R.get("bonds", []) if b.get("carry_12m") is not None and b.get("be_bp") is not None]
    if bonds:
        best = max(bonds, key=lambda b: b["be_bp"])
        pts.append(f"Bantalan carry terbesar: {best['name']} (carry {best['carry_12m']:.1f}%, impas kalau yield naik {best['be_bp']} bp dalam setahun).")
    al = {a["id"]: a for a in (res.get("allocation") or {}).get("assets", [])}
    held = [al[b["id"]]["name"] for b in R.get("bonds", []) if (al.get(b["id"]) or {}).get("w", 0) > 0]
    if y10 and (y10.get("chg_3m") or 0) > 0.25:
        so = "Yield sedang naik: durasi panjang (TLT/IEF) paling tertekan; durasi pendek dan carry tinggi lebih aman sampai tren berbalik."
    elif y10 and (y10.get("chg_3m") or 0) < -0.25:
        so = "Yield sedang turun: obligasi durasi panjang paling diuntungkan; perhatikan apakah penurunan didorong perlambatan ekonomi."
    else:
        so = "Yield relatif stabil: return obligasi didominasi carry, jadi yield awal adalah perkiraan terbaik return 12 bulan."
    if held:
        so += f" Model alokasi saat ini memegang: {', '.join(held[:4])}."
    return {"head": head, "points": pts, "so": so}


def sbn(res: dict) -> dict | None:
    """Obligasi Indonesia: poin dari pipeline/indo.py (ex) + arah kebijakan."""
    I = (res.get("rates") or {}).get("id") or {}
    ex = I.get("ex") or []
    if not ex:
        return None
    sp = I.get("spreads") or {}
    y10 = next((c for c in I.get("curve", []) if c.get("tenor") == 10), None)
    mv = (y10 or {}).get("chg_3m") or 0
    if mv > 0.3:
        so = "Yield SBN naik dalam 3 bulan: tenor panjang paling tertekan. Tunggu tren berbalik atau pilih tenor pendek."
    elif mv < -0.3:
        so = "Yield SBN turun dalam 3 bulan: SBN tenor panjang diuntungkan; carry rupiah tetap tinggi dibanding Treasury."
    else:
        so = "Yield SBN stabil: return didominasi kupon, jadi yield sekarang adalah perkiraan terbaik return 12 bulan dalam rupiah."
    ci = I.get("corr_idr")
    if ci is not None and ci > 0.3:
        so += f" Yield SBN naik bersamaan dengan rupiah melemah (korelasi {ci:+.2f}): investor USD kena dua kali saat tekanan datang."
    al = {a["id"]: a for a in (res.get("allocation") or {}).get("assets", [])}
    held = [al[i]["name"] for i in ("SBN10", "SBN15", "SBN10USD") if (al.get(i) or {}).get("w", 0) > 0]
    if held:
        so += f" Model alokasi memegang: {', '.join(held)}."
    return {"head": ex[0], "points": ex[1:], "so": so}


def asset(a: dict, res: dict) -> dict | None:
    fc = a.get("forecast") or {}
    f = fc.get("21d")
    if not f:
        return None
    edge = f["pstar"] - f["p0"]
    if f["pstar"] >= 0.55:
        lean = "condong naik" if edge >= -0.02 else "condong naik, tapi lebih lemah dari rata-rata historisnya"
    elif f["pstar"] <= 0.45:
        lean = "condong turun"
    else:
        lean = "netral" if abs(edge) < 0.03 else ("netral, di bawah rata-rata historisnya" if edge < 0 else "netral, di atas rata-rata historisnya")
    head = (f"{a['name']}: peluang naik 21 hari {_p(f['pstar'])} vs base rate {_p(f['p0'])} "
            f"(edge {_s(edge * 100, 1)} poin), {lean}.")
    pts = [f"Rentang 90% dalam 21 hari: {_s(f['q_pct'][0], 1, '%')} s/d {_s(f['q_pct'][4], 1, '%')}"
           + (f", vol diharapkan {f['vol']:.0f}%/thn." if f.get("vol") is not None else ".")]
    votes = {k: f.get(k) for k in ("p1", "p2", "p3") if f.get(k) is not None}
    names = {"p1": "opsi", "p2": "regime", "p3": "ML"}
    if votes:
        up = [names[k] for k, v in votes.items() if v > 0.5]
        dn = [names[k] for k, v in votes.items() if v <= 0.5]
        pts.append(f"Model yang melihat naik: {', '.join(up) or 'tidak ada'}; turun: {', '.join(dn) or 'tidak ada'}.")
    p = a.get("pos") or {}
    if p.get("crowd_dir"):
        pts.append(f"Positioning {p['crowd_dir'].lower()} (crowding {_s(p.get('crowding'), 2)}), peluang unwind 21 hari {_p(p.get('p_unwind'))}.")
    b = next((x for x in (res.get("rates") or {}).get("bonds", []) if x["id"] == a["id"]), None)
    if b and b.get("dur") is not None:
        pts.append(f"Suku bunga: durasi {b['dur']:.1f} thn (empiris {b.get('dur_emp') if b.get('dur_emp') is not None else '—'}), "
                   f"yield +1% → {b['scen']['+100']:+.1f}%, −1% → {b['scen']['-100']:+.1f}%"
                   + (f"; carry {b['carry_12m']:.1f}%/thn." if b.get("carry_12m") is not None else "."))
    q = next((x for x in (res.get("factors") or {}).get("assets", []) if x["id"] == a["id"]), None)
    r_ = next((x for x in (res.get("allocation") or {}).get("assets", []) if x["id"] == a["id"]), None)
    if q and q.get("score") is not None:
        pts.append(f"Model kuant: skor {q['score']:+.2f} ({q['label'].lower()}), momentum {_s(q.get('tsmom'), 2)}, value {_s(q.get('value'), 2)}"
                   + (f", carry {q['carry_ann']:+.1f}%/thn" if q.get("carry_ann") is not None else "")
                   + (f"; rating {r_['rating']} (Sharpe ex-ante {r_['sr']:+.2f})" if r_ and r_.get("rating") else "") + ".")
    k = f.get("kelly")
    if k and abs(k) >= 0.01:
        pts.append(f"Fractional Kelly: {'long' if k > 0 else 'short'} {_p(abs(k), 1)} modal.")
    mh = next((x for x in _ml_h(res).get("per_asset", []) if x["asset"] == a["id"]), None)
    qh = next((x for x in _q_h(res).get("per_asset", []) if x["asset"] == a["id"]), None)
    trust = []
    if mh and mh.get("p_pos") is not None:
        trust.append(f"skill arah ML di aset ini {_s(mh['bss'], 3)} (P>0 {_p(mh['p_pos'])})")
    if qh:
        trust.append(f"interval 90% historis memuat {_p(qh['fhs']['cov90'])} hasil")
    strong = mh and (mh.get("p_pos") or 0) >= 0.9 and abs(edge) >= 0.03
    so = ("Sinyal arah cukup kuat dan didukung bukti backtest. " if strong
          else "Sinyal arah lemah atau belum terbukti; lebih aman fokus ke rentang harga daripada arah. ")
    if p.get("p_unwind") is not None and p["p_unwind"] >= 0.4:
        so += f"Waspada: posisi {p['crowd_dir'].lower()} sudah ramai dan rawan unwind. "
    if trust:
        so += "Keandalan: " + "; ".join(trust) + "."
    return {"head": head, "points": pts, "so": so.strip()}


def kuant(res: dict) -> dict | None:
    F = res.get("factors") or {}
    A = F.get("assets") or []
    if not A:
        return None
    rated = {a["id"]: a for a in (res.get("allocation") or {}).get("assets", [])}
    sc = [a for a in A if a.get("score") is not None]
    top = sorted(sc, key=lambda a: -a["score"])[:4]
    bot = sorted(sc, key=lambda a: a["score"])[:3]
    pos = sum(1 for a in sc if a["score"] >= 0.25)
    neg = sum(1 for a in sc if a["score"] <= -0.25)
    head = (f"{len(A)} aset dinilai: {pos} skor kuant positif, {neg} negatif. "
            f"Terkuat {', '.join(a['name'] for a in top[:3])}.")
    pts = []
    both = [a for a in top if (rated.get(a["id"]) or {}).get("rating") in ("AAA", "AA", "A")]
    pts.append("Skor tertinggi: " + ", ".join(f"{a['name']} {a['score']:+.2f}" + (f" ({rated[a['id']]['rating']})" if rated.get(a["id"], {}).get("rating") else "")
                                             for a in top) + ".")
    pts.append("Terlemah: " + ", ".join(f"{a['name']} {a['score']:+.2f}" for a in bot) + ".")
    tr = [a["name"] for a in A if a.get("mr_state") == "trending"]
    mr = [a["name"] for a in A if a.get("mr_state") == "mean-reverting"]
    if tr or mr:
        pts.append(f"Variance ratio signifikan: trending {', '.join(tr[:5]) or 'tidak ada'}; mean-reverting {', '.join(mr[:5]) or 'tidak ada'}.")
    ext = [a for a in A if a.get("ma_z") is not None and abs(a["ma_z"]) >= 2.5]
    if ext:
        pts.append("Jauh dari MA200 (|z| ≥ 2,5): " + ", ".join(f"{a['name']} z {a['ma_z']:+.1f}" for a in ext[:5]) + ".")
    V = F.get("validation") or {}
    ok = [v["label"].lower() for k, v in V.items() if k != "score" and v.get("ic_t") is not None and v["ic_t"] >= 2]
    bad = [v["label"].lower() for k, v in V.items() if k != "score" and v.get("ic_t") is not None and v["ic_t"] <= -2]
    s_ = V.get("score") or {}
    so = ""
    if s_.get("ic") is not None:
        so += (f"Skor gabungan secara walk-forward: IC {s_['ic']:+.3f} (t {s_['ic_t']:+.1f})"
               + (f", Sharpe arah {s_['dir']['sharpe']:.2f} vs long semua {(F.get('baseline_dir') or {}).get('sharpe')}" if s_.get("dir") else "") + ". ")
    so += (f"Sinyal yang terbukti signifikan: {', '.join(ok)}. " if ok else "Belum ada sinyal tunggal yang signifikan secara statistik (|t| ≥ 2); pakai sebagai konfirmasi, bukan alasan utama. ")
    if bad:
        so += f"Terbalik signifikan (lebih baik dibaca kebalikannya): {', '.join(bad)}. "
    if both:
        so += f"Rating tinggi dan skor kuant kuat sekaligus: {', '.join(a['name'] for a in both)}."
    return {"head": head, "points": pts, "so": so.strip()}


SECTIONS = {"ringkasan": overview, "kuant": kuant, "alokasi": allocation, "likuiditas": liquidity, "global": global_macro, "obligasi": rates, "sbn": sbn, "regime": regime, "vol": vol,
            "narasi": narrative, "event": event, "kualitas": quality, "backtest": backtest, "data": data}


def build(res: dict) -> dict:
    out = {}
    for k, fn in SECTIONS.items():
        try:
            v = fn(res)
            if v:
                out[k] = v
        except Exception:
            traceback.print_exc()
    for a in res.get("assets", []):
        try:
            v = asset(a, res)
            if v:
                a["exec"] = v
        except Exception:
            traceback.print_exc()
    return out
