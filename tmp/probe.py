import json
d=json.load(open("docs/data/latest.json"))
m=d["meta"]
print("ISSUES",json.dumps(m.get("issues"),ensure_ascii=False)[:3000])
I=(d.get("rates") or {}).get("id") or {}
print("SBN",json.dumps({k:v for k,v in I.items() if k!="hist"},ensure_ascii=False))
print("SBNHIST",json.dumps(I.get("hist",[])[-3:]))
print("BONDS",[(b["id"],b.get("carry_12m"),b.get("dur_emp"),b.get("r2"),b.get("chg_3m")) for b in d["rates"]["bonds"]])
new="NASCOMP NYSE SPXEW SOX DJT DJU BEL20 OMXS30 OMXC25 ATX ISEQ HSCEI HSTECH SZCOMP TOPIX KOSDAQ SENSEX NIFTYBANK NIFTYIT IHSG LQ45 IDX30 IDX80 KOMPAS100 JII ISSI SRIKEHATI HIDIV20 BUMN20 IDXV30 IDXG30 IDXQ30 IDXFIN IDXENER IDXBASIC IDXINDUS IDXNCYC IDXCYC IDXHLTH IDXPROP IDXTECH IDXINFRA IDXTRANS JSETOP40 SBN10 SBN15 SBN10USD".split()
dq={r["id"]:r for r in m.get("data_quality",[])}
for i in new: print("DQ",i,json.dumps(dq.get(i)))
A={a["id"]:a for a in d["assets"]}
print("MISSING",[i for i in new if i not in A])
for i in ["SBN10","SBN15","SBN10USD","IDXFIN","IDX30"]:
    a=A.get(i) or {}; print("ASSET",i,a.get("last"),a.get("chg"),((a.get("forecast") or {}).get("21d") or {}).get("p_up"))
al={a["id"]:a for a in (d.get("allocation") or {}).get("assets",[])}
print("ALLOC",[(k,v.get("w"),v.get("rating"),v.get("carry_ann")) for k,v in al.items() if k.startswith("SBN") or v.get("w",0)>0])
print("EXEC",json.dumps((d.get("exec") or {}).get("sbn"),ensure_ascii=False))
print("RUNTIME", m.get("runtime_s") or m.get("elapsed"))
