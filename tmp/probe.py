import json, requests, yfinance as yf
UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
def cnbc(s):
    try:
        r=requests.get(f"https://ts-api.cnbc.com/harmony/app/bars/{s}/1D/20100101000000/20261211000000/adjusted/EST5EDT.json",headers=UA,timeout=25)
        b=(r.json().get("barData") or {}).get("priceBars") or []
        print("CNBC",s,len(b), b[0]["tradeTime"][:8] if b else "", b[-1]["tradeTime"][:8] if b else "", b[-1]["close"] if b else r.text[:150])
    except Exception as e: print("CNBC",s,"ERR",e)
for s in ["ID1Y-ID","ID3Y-ID","ID5Y-ID","ID5Y","ID7Y-ID","ID15Y-ID","ID20Y-ID","ID30Y-ID","ID10Y-ID","US10Y","MY10Y-MY","TH10Y-TH","PH10Y-PH","IN10Y","CN10Y","JP10Y","DE10Y","GB10Y","BR10Y","MX10Y",
          ".JKSE",".JKLQ45",".JKFINA",".JKIDX30",".IDX30",".JKII","IDXFINANCE",".IDXFIN",".JKFIN",".IDXENER",".JKENER",".JKBASIC",".JKKOMPAS100",".JKIDX80","ID1M-ID","IDR=","IDR="]:
    cnbc(s)
for q in ["IDX Sector Financials","IDXFINANCE","IDX30","Indonesia sector index","KOMPAS100","IDX80","SRI-KEHATI","IDX Energy"]:
    try:
        res=yf.Search(q,max_results=10).quotes
        print("SEARCH",q,[(x.get("symbol"),x.get("shortname") or x.get("longname"),x.get("quoteType")) for x in res])
    except Exception as e: print("SEARCH",q,"ERR",e)
tk="""XIIT.JK R-LQ45X.JK XIJI.JK XISI.JK XISR.JK XPSG.JK XIIC.JK XIHD.JK XISC.JK XIPI.JK XIQE.JK XPFT.JK XPES.JK XKMS.JK
BBCA.JK BBRI.JK BMRI.JK BBNI.JK ADRO.JK AADI.JK PTBA.JK ITMG.JK MEDC.JK PGAS.JK ANTM.JK INCO.JK MDKA.JK INKP.JK SMGR.JK TPIA.JK ICBP.JK INDF.JK UNVR.JK MYOR.JK CPIN.JK AMRT.JK TLKM.JK ISAT.JK EXCL.JK TOWR.JK JSMR.JK BSDE.JK CTRA.JK PWON.JK SMRA.JK KLBF.JK MIKA.JK SIDO.JK HEAL.JK ASII.JK UNTR.JK ACES.JK MAPI.JK ERAA.JK GOTO.JK BUKA.JK EMTK.JK DCII.JK MTEL.JK ADMR.JK HMSP.JK GGRM.JK SCMA.JK AKRA.JK BRPT.JK""".split()
out={}
for t in tk:
    try:
        h=yf.Ticker(t).history(period="max",auto_adjust=False)
        out[t]=[len(h),str(h.index[0].date()),str(h.index[-1].date())] if len(h) else None
        try: out[t].append(yf.Ticker(t).info.get("shortName"))
        except Exception: pass
    except Exception as e: out[t]=str(e)[:60]
print("YAHOO",json.dumps(out))
