# Macro Terminal — v2 (Fase 1–4)

Dashboard makro cross-asset yang **update sendiri**: GitHub Actions menarik data sesuai jadwal rilis, menghitung model, lalu men-deploy dashboard ke GitHub Pages. Harga bisa live di browser lewat WebSocket Twelve Data.

## Yang sudah jalan
| Layer | Isi |
|---|---|
| L1 Likuiditas | Net Fed liquidity (WALCL − TGA − RRP), Liquidity Impulse, GLI berbobot PCA + kontribusi faktor |
| L2 Positioning | COT index 3 tahun, CTA proxy, crowding, fragility, P(unwind) logistic, liquidity map |
| L3 Narasi | 10 tema makro dari GDELT (intensitas & tone liputan global, z-score 90 hari), momentum, skor narasi per aset, priced-in & divergence, headline |
| L4 Regime | HMM 3-state (probabilitas *filtered*, tanpa data masa depan), transisi, kuadran growth × inflasi |
| Vol & opsi | Kurva VIX, VIX/VIX3M, MOVE; per ETF: P(naik) risk-neutral dari smile IV, expected move, skew, GEX + gamma flip + call/put wall |
| L5 Forecast | M0 base rate · M1 options-implied · M2 regime-switching MC · M3 ML (HistGradientBoosting + isotonic) → log opinion pool → shrink → **fractional Kelly** (¼ × argmax E[log(1+f·R)] dari distribusi Monte Carlo, dibatasi `kelly_cap`) |
| Backtest | Walk-forward M3 dengan purge: Brier skill per horizon & per aset, kalibrasi, strategi sinyal vs buy & hold, feature importance |
| Event | Scenario tree FOMC (probabilitas Polymarket × β aset terhadap yield 2Y di hari FOMC), risiko event CPI |
| Track record | Semua forecast dicatat di `data/forecast_log.csv`, dinilai otomatis; bobot model adaptif setelah 30 forecast jatuh tempo |
| Suku bunga & obligasi | Kurva yield Treasury AS (3B, 2Y, 5Y, 10Y, 30Y), spread 10Y−2Y / 10Y−3M, yield riil & breakeven, korelasi saham–obligasi; per ETF obligasi: durasi (asumsi & empiris), carry, skenario yield ±100 bp, titik impas. Di tab Alokasi expected return obligasi = carry point-in-time + premi historis yang di-shrink |
| Alokasi | Objektif **CAGR maksimum dengan risiko terkendali**: Kelly fraksional (MacLean, Thorp & Ziemba 2010; Busseti, Ryu & Boyd 2016) dengan anggaran volatilitas per profil (Konservatif 6%, Moderat 10%, Agresif 16%), expected return bergantung likuiditas, rating AAA–C, aset bisa dipilih sesuai akses. Proyeksi 10–40 tahun: Monte Carlo 1.000 jalur stationary bootstrap (Politis & Romano 1994) + capital market assumption + ketidakpastian drift (Pástor & Stambaugh 2012): persentil CAGR, kekayaan, max drawdown. Lump sum vs DCA 3/6/12/24 bulan (Constantinides 1979; Vanguard 2012). Semua dihitung ulang di browser untuk pilihan kamu. |
| Model kuant (tab Kuant) | Penilaian semua aset: rating AAA–C + skor kuant dari momentum time-series (Moskowitz, Ooi & Pedersen 2012), momentum cross-sectional dan value lintas aset (Asness, Moskowitz & Pedersen 2013), carry forex dari suku bunga BIS dan carry obligasi (Koijen dkk. 2018), reversal 1 bulan (Jegadeesh 1990); diagnostik mean-reversion (half-life Ornstein-Uhlenbeck, variance ratio Lo & MacKinlay 1988) dan regresi faktor makro (saham dunia, dolar, yield 10Y, komoditas; Chen, Roll & Ross 1986). Tiap sinyal divalidasi walk-forward bulanan: IC, t-stat, Sharpe long-short & arah. Pembanding risk parity (ERC, Maillard, Roncalli & Teïletche 2010) di backtest Alokasi |
| Kebersihan data | Harga model = Adj Close (dividen/kupon ikut). Dibuang sebelum model: tick salah yang langsung berbalik, harga ≤ 0, harga basi berulang, baris akhir pekan non-crypto, tanggal duplikat/masa depan. Cek silang DGS10 vs ^TNX. Laporan per aset di tab Data |
| Dashboard | Watchlist fokus (★), harga live Twelve Data, link langsung `#aset-XAUUSD`, alert Telegram, ringkasan pagi AI (opsional) |

## Cakupan global
- **Aset (104)**:
  - Indeks global: MSCI ACWI, MSCI EAFE, MSCI EM.
  - Amerika: Nasdaq 100, S&P 500, Dow Jones, Russell 2000, S&P/TSX, IPC Meksiko, Bovespa.
  - Eropa: DAX, Euro Stoxx 50, Stoxx 600, FTSE 100, CAC 40, SMI, IBEX 35, FTSE MIB, AEX.
  - Asia-Pasifik: Nikkei, Hang Seng, Shanghai, Nifty 50, KOSPI, TAIEX, ASX 200, NZX 50, IHSG, STI, KLCI, SET, PSEi, Vietnam (VNM).
  - Timur Tengah & Afrika: Tadawul, BIST 100, TA-125, Afrika Selatan (EZA).
  - Saham AS per sektor (11 SPDR + semikonduktor), faktor (momentum, kualitas, volatilitas rendah, value, dividen), REIT AS & global.
  - Obligasi: US Treasury 1-3Y / 7-10Y / 20Y+, TIPS, agregat AS, MBS, korporasi IG, high yield, pemerintah global ex-AS (unhedged & hedge USD), EM USD, EM mata uang lokal.
  - Forex: DXY, EUR, JPY, GBP, AUD, NZD, CAD, CHF, CNY, IDR, INR, KRW, SGD, MXN, BRL, ZAR.
  - Komoditas: emas, perak, platinum, palladium, WTI, Brent, gas alam, tembaga, indeks komoditas luas (DBC), jagung, gandum, kedelai, kopi, gula, kakao, kapas.
  - Crypto: Bitcoin, Ethereum, Solana, XRP, BNB.
- **SBN Indonesia**: belum ada ETF/indeks SBN dengan histori harian gratis di Yahoo (R-ABFII.JK tidak tersedia), jadi eksposur SBN lewat EM mata uang lokal (EMLC).
- **Makro global** (BIS, tanpa key): suku bunga kebijakan, inflasi y/y, suku bunga riil, dan neraca bank sentral untuk 20 ekonomi: AS, Kawasan Euro, Inggris, Jepang, Tiongkok, India, Indonesia, Korea, Australia, Brasil, Swiss, Kanada, Meksiko, Selandia Baru, Thailand, Malaysia, Filipina, Arab Saudi, Turki, Afrika Selatan.
- **Likuiditas bank sentral global**: total aset Fed + ECB + BoJ + PBoC + BoE + SNB dalam USD; ikut jadi faktor di Global Liquidity Index.
- Negara/aset baru cukup ditambah di `pipeline/config.yaml` (`assets` dan `global_macro.countries`).

## Setup (±10 menit)
1. Buat repo GitHub baru, misalnya `macro-terminal`, lalu upload seluruh isi folder ini (termasuk folder `.github`).
   - Repo **public**: Pages & Actions gratis tanpa batas.
   - Repo **private**: GitHub Pages butuh paket berbayar, dan menit Actions dibatasi 2.000/bulan.
2. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
3. (Opsional) **Settings → Secrets and variables → Actions → New repository secret**:
   - `FRED_API_KEY` — gratis di fredaccount.stlouisfed.org. Dipakai untuk kalender rilis (CPI, NFP, FOMC…), HY spread, dan IORB. Tanpa key, situs FRED memblokir runner GitHub, jadi seri lain diambil langsung dari sumber resminya (lihat di bawah).
   - `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` — notifikasi alert.
   - `ANTHROPIC_API_KEY` — ringkasan pagi 5 poin oleh Claude di atas dashboard.

   > **`FRED_API_KEY` sangat disarankan.** Jalur CSV publik FRED sering timeout dari server GitHub; tanpa key, layer likuiditas, kuadran, kalender, dan risiko event CPI bisa kosong.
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
pipeline/  fetch.py (FRED, CFTC, Yahoo) · validate.py (pembersihan data) · rates.py (suku bunga & obligasi) · factors.py (model kuant) · allocation.py (alokasi) · layers.py (model) · run.py (orkestrasi) · demo.py · config.yaml
docs/      index.html (dashboard) · data/latest.json (hasil run, tidak di-commit) · data/demo.json
data/      forecast_log.csv (track record, di-commit)
.github/workflows/update.yml
```

## Catatan jujur
- M3 hanya mendapat bobot besar kalau skill walk-forward-nya positif; kalau tidak, bobotnya otomatis 10%.
- Parameter HMM dan bobot PCA GLI diestimasi dengan seluruh sampel (look-ahead kecil di backtest); probabilitas regime sendiri sudah filtered.
- GEX memakai asumsi dealer naif (long call, short put) dan ETF sebagai proxy (GLD untuk gold, QQQ untuk Nasdaq, dst.).
- Probabilitas opsi adalah risk-neutral (mengandung premi risiko), bukan peluang dunia nyata.
- Skor narasi memakai β prior di `config.yaml` (bisa kamu ubah), bukan hasil estimasi.
- Data Yahoo untuk futures (GC=F, CL=F, dst.) adalah kontrak front-month kontinu: ada gap kecil saat roll.
- State HMM historis memakai smoothed posterior, jadi conditioning historis di M2 sedikit optimistis. Track record live adalah ukuran yang jujur.
- Model kuant tidak memakai parameter yang di-fit, jadi validasinya bebas look-ahead; tapi IC lintas aset biasanya kecil (±0,02–0,05). Pakai sebagai konfirmasi, dan lihat t-stat-nya sebelum percaya.
- Carry komoditas dan saham (struktur futures, dividend yield) belum ada sumber gratis harian, jadi carry hanya untuk forex dan obligasi.
- Output model, bukan saran investasi.
