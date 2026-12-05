import yfinance as yf, pandas as pd
tk=["SHY","IEF","TLT","TIP","BWX","LQD","HYG","EMB","EMLC","IGOV","R-ABFII.JK","XIIT.JK","^TYX","^FVX","^IRX","^TNX","GOVT","VGIT","BNDX","CL=F","^JKSE"]
d=yf.download(tk,period="12y",interval="1d",auto_adjust=False,progress=False,group_by="column",threads=False)
print(d.columns.get_level_values(0).unique().tolist())
for t in tk:
    c=d["Close"][t].dropna(); a=d["Adj Close"][t].dropna() if "Adj Close" in d else c
    if c.empty: print(t,"EMPTY");continue
    r=c.pct_change().dropna()
    same=(c.diff()==0).mean()
    print(t,len(c),c.index[0].date(),c.index[-1].date(),round(c.iloc[-1],3),"adj0/close0",round(a.iloc[0]/c.iloc[0],3),"zero-chg%",round(same*100,1),"wkend",(c.index.dayofweek>=5).sum(),"min",round(c.min(),3),"maxabs r",round(r.abs().max(),3))
for t in ["SHY","IEF","TLT","LQD","HYG","EMB","EMLC","BWX","TIP","R-ABFII.JK"]:
    try:
        i=yf.Ticker(t).info; print(t,{k:i.get(k) for k in ("yield","trailingAnnualDividendYield","dividendYield","totalAssets","category")})
    except Exception as e: print(t,"info err",e)
