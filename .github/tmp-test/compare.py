import sys, pickle, json, time
sys.path.insert(0, "pipeline"); sys.path.insert(0, ".github/tmp-test")
import al_orig, allocation as AL
a, k = pickle.load(open("/tmp/al_inputs.pkl", "rb"))
t = time.time(); o = al_orig.run(*a, **k); t1 = time.time() - t
t = time.time(); n = AL.run(*a, **k); t2 = time.time() - t
eng = n.pop("_engine")
print(f"time orig {t1:.1f}s new {t2:.1f}s | engine {len(json.dumps(eng, separators=(',', ':'))) / 1e3:.0f} KB")
for key in ("invested", "invested_static", "cash", "exp_ret", "exp_vol", "signal", "sizing"):
    print(key, "orig", o[key], "| new", n[key])
for key in ("liq", "static", "ew", "p_beats_static", "p_beats_ew", "start", "weeks"):
    print("bt", key, "orig", o["backtest"][key], "| new", n["backtest"][key])
ow = {x["id"]: x["w"] for x in o["assets"]}
print("max |dw| vs orig", max(abs(x["w"] - ow[x["id"]]) for x in n["assets"]))
print("max |d curve|", max(abs(x[c] - y[c]) for x, y in zip(o["backtest"]["curve"], n["backtest"]["curve"]) for c in ("liq", "static", "ew")))
for x in n["assets"]:
    print(f"  {x['id']:8s} {x['class']:15s} w {x['w']:.4f} rating {x['rating']:>4s} sr {x['sr']:+.3f} mu {x['mu_ann']:+.2f} vol {x['vol_ann']}")
