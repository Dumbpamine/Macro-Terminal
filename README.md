# Macro Terminal — Fase 1–2 (MVP)

Dashboard makro cross-asset yang **update sendiri**: GitHub Actions menarik data sesuai jadwal rilis, menghitung model, lalu men-deploy dashboard ke GitHub Pages. Harga bisa live di browser lewat WebSocket Twelve Data.

## Yang sudah jalan
| Layer | Isi |
|---|---|
| L1 Likuiditas | Net Fed liquidity (WALCL − TGA − RRP), Liquidity Impulse, GLI berbobot PCA + kontribusi faktor |
| L2 Positioning | COT index 3 tahun, CTA proxy, crowding, fragility, P(unwind) via logistic regression, liquidity map (swing high/low belum tersentuh) |
| L4 Regime | HMM 3-state risk-on/neutral/risk-off, matriks transisi, forecast regime 1/4/13 minggu, kuadran growth × inflasi probabilistik |
| L5 Forecast | M0 base rate + M2 regime-switching Monte Carlo → log opinion pool → shrinkage → Kelly ¼; fan chart 63 hari |
| Evaluasi | Setiap forecast dicatat di `data/forecast_log.csv`, dinilai otomatis (Brier, skill vs base, kalibrasi). Bobot model jadi adaptif setelah 30 forecast jatuh tempo |
| Alert | Regime/likuiditas berganti, P(unwind) tembus 40%, data Fed/COT baru → Telegram (opsional) |

Belum: M1 options-implied & GEX, M3 ML classifier (Fase 3), Narrative Engine (Fase 4).

## Setup (±10 menit)
1. Buat repo GitHub baru, misalnya `macro-terminal`, lalu upload seluruh isi folder ini (termasuk folder `.github`).
   - Repo **public**: Pages & Actions gratis tanpa batas.
   - Repo **private**: GitHub Pages butuh paket berbayar, dan menit Actions dibatasi 2.000/bulan.
2. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
3. (Opsional) **Settings → Secrets and variables → Actions → New repository secret**:
   - `FRED_API_KEY` — gratis di fredaccount.stlouisfed.org. Dipakai untuk kalender rilis (CPI, NFP, FOMC…), HY spread, dan IORB. Tanpa key, situs FRED memblokir runner GitHub, jadi seri lain diambil langsung dari sumber resminya (lihat di bawah).
   - `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` — notifikasi alert.
4. **Actions → Update Macro Terminal → Run workflow** untuk run pertama.
5. Buka `https://<username>.github.io/macro-terminal/`.
6. Harga live: klik **Harga live** di dashboard, isi API key Twelve Data (tersimpan hanya di browser kamu).

## Sumber data makro
Urutan per seri: **FRED** → **sumber resmi cadangan** → **cache run sebelumnya** (`.state/fred`, disimpan lewat actions/cache).

| Seri | Cadangan tanpa key |
|---|---|
| WALCL, WDTGAL | Fed Data Download Program, H.4.1 Tabel 5 |
| DGS10, DGS2 | Fed DDP, H.15 |
| DTWEXBGS | Fed DDP, H.10 |
| RRPONTSYD, SOFR | API NY Fed |
| CPIAUCSL | API BLS v1 |
| DFII10, INDPRO | DBnomics (mirror Fed, telat ±2–4 minggu) |
| BAMLH0A0HYM2, IORB | hanya FRED (butuh `FRED_API_KEY`) |

Seri bulanan cukup diambil ulang ±1x sehari; run lain memakai cache.

## Jadwal otomatis (WIB)
- Tiap jam menit :10, Senin–Jumat → harga, yield, VIX, RRP, TGA
- 20:35 hari kerja → setelah rilis CPI/NFP/PPI
- Jumat 04:40 → Fed balance sheet (H.4.1)
- Sabtu 03:50 → COT
- Minggu 07:30 → refresh akhir pekan

Dashboard yang sedang terbuka mengecek data baru tiap 5 menit dan menyegarkan diri sendiri.

## Tambah aset
Tambah satu baris di `pipeline/config.yaml` (ticker Yahoo, simbol Twelve Data, kode COT). Semua layer otomatis menghitung aset baru.

## Jalan lokal
```bash
pip install -r requirements.txt
python pipeline/run.py          # data asli (butuh internet)
python pipeline/run.py --demo   # data sintetis
python -m http.server -d docs 8000   # buka http://localhost:8000
```

## Struktur
```
pipeline/  fetch.py (FRED, CFTC, Yahoo) · validate.py · layers.py (model) · run.py (orkestrasi) · demo.py · config.yaml
docs/      index.html (dashboard) · data/latest.json (hasil run, tidak di-commit) · data/demo.json
data/      forecast_log.csv (track record, di-commit)
.github/workflows/update.yml
```

## Catatan jujur
- Data Yahoo untuk futures (GC=F, CL=F, dst.) adalah kontrak front-month kontinu: ada gap kecil saat roll.
- State HMM historis memakai smoothed posterior, jadi conditioning historis di M2 sedikit optimistis. Track record live adalah ukuran yang jujur.
- Output model, bukan saran investasi.
