import sys, json, subprocess, numpy as np, pandas as pd
sys.path.insert(0, "pipeline")
import allocation as AL
eng_path = sys.argv[1]
j = json.load(open(eng_path))
E = {"ids": j["ids"], "dates": pd.DatetimeIndex(j["dates"]),
     "rw": np.array([[np.nan if v is None else v / j["rw_scale"] for v in r] for r in j["rw"]]),
     "s": np.array([[np.nan, np.nan] if r is None else r for r in j["s"]]), "rf": np.array(j["rf"]),
     "first": j["first"], "fit_idx": j["fit_idx"],
     "fits": np.array([[[np.nan] * 3 if f is None else f for f in F] for F in j["fits"]])}
cls = dict(zip(j["ids"], j["classes"]))
cases = [dict(sel=None, base=0.7, cap=0.25, min_sr=None),
         dict(sel=[a for a in j["ids"] if cls[a] in ("Indeks Asia", "Logam")], base=0.7, cap=0.25, min_sr=None),
         dict(sel=[a for a in j["ids"] if cls[a] in ("Crypto", "Logam", "Indeks Amerika")], base=0.5, cap=0.25, min_sr=None),
         dict(sel=None, base=0.9, cap=0.25, min_sr=0.2),
         dict(sel=["XAUUSD"], base=0.7, cap=0.25, min_sr=None),
         dict(sel=[a for a in j["ids"] if cls[a] == "Forex"], base=0.7, cap=0.25, min_sr=0.0)]
json.dump(cases, open("/tmp/cases.json", "w"))
subprocess.run(["node", ".github/tmp-test/parity.js", eng_path, "/tmp/cases.json", "/tmp/js_out.json"], check=True)
js = json.load(open("/tmp/js_out.json"))
worst = 0
for c, r in zip(cases, js):
    p = AL.simulate(E, None if c["sel"] is None else set(c["sel"]), c["base"], c["cap"], 1.0, 10.0, c["min_sr"])
    dw = max([abs(p["w"].get(a, 0) - r["w"].get(a, 0)) for a in set(p["w"]) | set(r["w"])] or [0])
    worst = max(worst, dw)
    pb, rb = p["backtest"] or {}, r["backtest"] or {}
    print(f"sel={len(c['sel']) if c['sel'] else 'all'} base={c['base']} min={c['min_sr']} | js {r['ms']}ms | dw {dw:.1e}")
    for k in ("invested", "invested_static", "exp_ret", "exp_vol"):
        if p[k] != r[k]: print("   diff", k, p[k], r[k])
    if p["sizing"] != r["sizing"]: print("   sizing", p["sizing"], r["sizing"])
    for k in ("liq", "static", "ew"):
        if pb.get(k) != rb.get(k): print("   bt", k, pb.get(k), rb.get(k))
    for k in ("p_beats_static", "p_beats_ew", "start", "weeks"):
        if pb.get(k) != rb.get(k): print("   bt", k, pb.get(k), rb.get(k))
    if pb:
        dc = max(abs(a[k] - b[k]) for a, b in zip(pb["curve"], rb["curve"]) for k in ("liq", "static", "ew"))
        de = max(abs(a["exp"] - b["exp"]) for a, b in zip(pb["exposure"], rb["exposure"]))
        if dc or de: print("   curve/exposure max diff", dc, de)
    print("   py", p["invested"], pb.get("liq", {}).get("sharpe"), pb.get("p_beats_static"), {k: round(v, 3) for k, v in p["w"].items() if v > 0})
print("worst dw", worst)
