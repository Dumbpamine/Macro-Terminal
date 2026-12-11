import json, yfinance as yf
tk="""IDXFINANCE.JK IDXENERGY.JK IDXBASIC.JK IDXINDUST.JK IDXNONCYC.JK IDXCYCLIC.JK IDXHEALTH.JK IDXPROPERT.JK IDXTECHNO.JK IDXINFRA.JK IDXTRANS.JK
IDX30.JK IDX80.JK KOMPAS100.JK SRI-KEHATI.JK IDXHIDIV20.JK IDXBUMN20.JK IDXV30.JK IDXG30.JK IDXQ30.JK ISSI.JK JII70.JK MBX.JK DBX.JK IDXSMC-LIQ.JK IDXSMC-COM.JK INFOBANK15.JK BISNIS-27.JK PEFINDO25.JK ESGQKEHATI.JK IDXESGL.JK LQ45.JK JII.JK IDXLQ45LCL.JK""".split()
out={}
for t in tk:
    try:
        h=yf.Ticker(t).history(period="max",auto_adjust=False)
        out[t]=[len(h),str(h.index[0].date()),str(h.index[-1].date()),round(float(h.Close.iloc[-1]),2)] if len(h) else None
    except Exception as e: out[t]=str(e)[:60]
print("YAHOO",json.dumps(out))
