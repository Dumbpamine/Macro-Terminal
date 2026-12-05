"""Uji data asli (dihapus sebelum PR): jalankan pipeline, cetak ringkasan alokasi ke log."""
import json, subprocess, sys
r = subprocess.run([sys.executable, "pipeline/run.py", "--out", "tmp/out", "--state", "/tmp/st", "--no-ml"], capture_output=True, text=True)
print(r.stdout[-5000:]); print(r.stderr[-4000:])
d = json.load(open("tmp/out/latest.json"))
Al = d.get("allocation") or {}
print("ALLOC", Al.get("invested"), Al.get("exp_ret"), json.dumps(Al.get("sizing")))
bt = Al.get("backtest") or {}
print("BT", json.dumps({k: bt.get(k) for k in ("start", "liq", "static", "ew", "p_beats_static", "p_beats_ew")}))
for a in Al.get("assets", []):
    if a["w"] > 0 or a["w_static"] > 0:
        print("AL", a["id"], a["rating"], a["w"], a["w_static"], a["mu_ann"], a["vol_ann"])
L = Al.get("longrun") or {}
print("LR", {k: L.get(k) for k in ("hist_weeks", "hist_start", "rf")})
for n, p in (L.get("ports") or {}).items():
    print("PORT", n, p["invested"], p["mu"], p["vol"], p["se"], json.dumps(p["w"]), json.dumps(p["cma"]))
    for y in (10, 25, 40):
        print("  Y", y, json.dumps(p["years"][y - 1]))
for D in L.get("dca") or []:
    print("DCA", D["months"], json.dumps(D["years"][24]))
for i in d["meta"]["issues"]:
    print("ISSUE", json.dumps(i, ensure_ascii=False))
