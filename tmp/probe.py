import requests
UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
def cnbc(s):
    try:
        r=requests.get(f"https://ts-api.cnbc.com/harmony/app/bars/{s}/1D/20100101000000/20261211000000/adjusted/EST5EDT.json",headers=UA,timeout=25)
        bd=r.json().get("barData") or {}; b=bd.get("priceBars") or []
        if b: print("OK",s,len(b), b[0]["tradeTime"][:8], b[-1]["tradeTime"][:8], b[-1]["close"], bd.get("companyName"))
    except Exception as e: print("ERR",s,e)
secs="ENERGY ENER BASIC INDUST INDS NONCYC NCYC CYCLIC CYCL HEALTH HLTH PROPERT PROP TECHNO TECH INFRA INFR TRANS TRAN FINANCE FINA".split()
c=[]
for x in secs: c+= ["IDX"+x, ".JK"+x, ".IDX"+x, ".JKIDX"+x]
c+="""KOMPAS100 .JKKOMPAS100 .JKKOMP100 .JKK100 SRI-KEHATI .JKSRI .JKSRIKEHATI IDXHIDIV20 .JKIDXHIDIV20 .JKHIDIV20 IDXBUMN20 .JKBUMN20 .JKIDXBUMN20 ISSI .JKISSI .JKMBX .JKDBX IDXV30 IDXG30 IDXQ30 .JKIDXV30 .JKIDXG30 .JKIDXQ30 .JKSMC .JKINFOBANK15 .JKINFO15 .JKBISNIS27 .JKPEFINDO25 .JKJII70 JII70 .JKMNC36 .JKSMINFRA18 SMINFRA18 IDXESGL .JKESGL ESGQKEHATI .JKAGRI .JKMINING .JKMISC .JKCONS .JKFIN .JKINFA .JKBIND .JKTRADE .JKPROP .JKMBX .JKDBX
ID10YUSD INDON10 IDUSD10Y TH5Y-TH US5Y US2Y""".split()
for s in c: cnbc(s)
print("DONE")
