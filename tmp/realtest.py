"""Uji data asli (dihapus sebelum PR): jalankan pipeline lalu cetak ringkasan ke log."""
import json, subprocess, sys
r = subprocess.run([sys.executable, "pipeline/run.py", "--out", "/tmp/out", "--state", "/tmp/st"], capture_output=True, text=True)
print(r.stdout[-6000:]); print(r.stderr[-4000:])
d = json.load(open("/tmp/out/latest.json"))
R = d.get("rates") or {}
print("CURVE", json.dumps(R.get("curve")))
print("SPREADS", json.dumps(R.get("spreads")), "SBCORR", R.get("stock_bond_corr"))
for b in R.get("bonds", []):
    print("BOND", json.dumps(b))
Al = d.get("allocation") or {}
print("ALLOC invested", Al.get("invested"), "exp_ret", Al.get("exp_ret"), "bt", json.dumps({k: (Al.get("backtest") or {}).get(k) for k in ("liq", "static", "ew", "p_beats_static", "start")}))
for a in Al.get("assets", []):
    print("AL", a["id"], a["class"], a["rating"], a["w"], a["mu_ann"], a["carry_ann"], a["vol_ann"], a["sr"])
for q in d["meta"].get("data_quality", []):
    if q.get("fixed") or q.get("gaps") or (q.get("coverage") or 100) < 97:
        print("DQ", json.dumps(q))
print("TICKS", [(q["id"], q.get("tick_dates")) for q in d["meta"]["data_quality"] if q.get("tick_dates")])
for i in d["meta"]["issues"]:
    print("ISSUE", json.dumps(i, ensure_ascii=False))
print("EXEC", json.dumps(d["exec"].get("obligasi"), ensure_ascii=False))
print("FC", [(a["id"], (a.get("forecast") or {}).get("21d", {}).get("pstar")) for a in d["assets"] if a["class"].startswith("Obligasi")])
# run 3
