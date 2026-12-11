import json, requests, yfinance as yf, pandas as pd, traceback
UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
tk = """R-ABFII.JK XIIT.JK R-LQ45X.JK XBNI.JK XIJI.JK XISI.JK XISR.JK XPLC.JK XPID.JK XPSG.JK
^JKLQ45 ^JKII ^JKIDX30 ^JKIDX80 ^JKKOMPAS100 ^JKFINA ^JKENER ^JKBASIC ^JKINDUS ^JKNCYC ^JKCYCL ^JKHLTH ^JKPROP ^JKTECH ^JKINFA ^JKTRAN ^JKSRIKEHATI ^JKISSI ^JKMBX ^JKDBX ^JKSMINFRA18 ^JKIDXHIDIV20 ^JKBUMN20 ^JKIDXV30 ^JKIDXG30 ^JKIDXQ30 ^JKSKEHATI ^JKSMC
^IXIC ^NYA ^HSCE 399001.SZ 000300.SS 399006.SZ ^BSESN ^NSEBANK ^CNXIT ^KQ11 ^BFX ^OMX ^ATX ^OSEAX ^OMXC25 ^MERV ^IPSA ^JN0U.JO ^AORD ^CASE30 ^TOPX 1306.T ^SOX ^DJT ^DJU ^W5000 RSP ^SPXEW ^XU100 ^HSTECH HSTECH.HK 3033.HK ^TWOII ^PSI20 ^ISEQ ^WIG20 WIG20.WA ^BUX ^PX ^GSPTSE VWO FM IDX EIDO EMLC LEMB ALD GOVT VGIT""".split()
out={}
for t in tk:
    try:
        h=yf.Ticker(t).history(period="max",auto_adjust=False)
        if len(h): out[t]={"n":len(h),"first":str(h.index[0].date()),"last":str(h.index[-1].date()),"close":round(float(h["Close"].iloc[-1]),3)}
        else: out[t]=None
    except Exception as e: out[t]=f"ERR {e}"[:80]
print("YAHOO",json.dumps(out))
def probe(name,url,**kw):
    try:
        r=requests.get(url,headers=UA,timeout=25,**kw); print("URL",name,r.status_code,len(r.text),r.text[:400].replace("\n"," "))
    except Exception as e: print("URL",name,"ERR",e)
for s in ["10idy.b","5idy.b","2idy.b"]:
    probe("stooq "+s,f"https://stooq.com/q/d/l/?s={s}&i=d")
for s in ["ID10Y-ID","ID5Y-ID","ID10Y","ID2Y-ID"]:
    probe("cnbc "+s,f"https://ts-api.cnbc.com/harmony/app/bars/{s}/1D/20150101000000/20261210000000/adjusted/EST5EDT.json")
probe("dbn search","https://api.db.nomics.world/v22/search?q=indonesia%20government%20bond%20yield&limit=10")
probe("dbn imf","https://api.db.nomics.world/v22/series/IMF/IFS/M.ID.FIGB_PA?observations=1")
probe("dbn oecd","https://api.db.nomics.world/v22/series/OECD/MEI/IDN.IRLTLT01.ST.M?observations=1")
probe("abo","https://asianbondsonline.adb.org/indonesia/data.php")
probe("phei","https://www.phei.co.id/en-us/data/yield-curve")
probe("wgb","https://www.worldgovernmentbonds.com/bond-historical-data/indonesia/10-years/")
probe("inv","https://api.investing.com/api/financialdata/historical/29296?start-date=2024-01-01&end-date=2026-12-10&time-frame=Daily&add-missing-rows=false",)
probe("bi","https://www.bi.go.id/id/statistik/indikator/default.aspx")
