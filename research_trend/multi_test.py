from multi import *
def go(lab,tk,start,yen,periods,N=8,vt=.08,tp=.13,sl=.07,h=252,ctl=False,lb="avg"):
    O,C=panel(tk,start,yen)
    mom,v=weights(C,lb,0,0,1)
    if ctl:mom=(C.notna()&C.shift(252).notna()).astype(float).replace(0,np.nan)
    q=trades(O,C,mom,v,40 if ctl else N,"iv",tp,sl,h,vt=vt);o=[]
    for a,b in periods:o.append(dict(data=lab,p=f"{a}-{b}",**sm(q[(q.date>=str(a))&(q.date<str(b+1))])))
    return o,q
if __name__=="__main__":
    pd.set_option("display.width",200);R=[];Q={}
    for lab,tk,st0,yen,pr in(("US$",US,"2003-01-01",0,((2004,2014),(2015,2019),(2020,2026))),("US円換算",US,"2005-01-01",1,((2006,2014),(2015,2019),(2020,2026))),("東証ETF",JP,"2009-01-05",0,((2010,2014),(2015,2019),(2020,2026)))):
        for ctl in(False,True):
            o,q=go(lab+("_対照(全部)" if ctl else "_主候補"),tk,st0,yen,pr,ctl=ctl);R+=o;Q[lab,ctl]=q
    print(pd.DataFrame(R).round(3).to_string())
    for k in(("US$",False),("東証ETF",False)):
        q=Q[k];print(k,q.groupby(q.date.dt.year).ret.agg(n="size",win=lambda x:(x>0).mean(),mean="mean",worst="min").round(3).T.to_string())
    Q["東証ETF",False].to_csv("data/jp_trades.csv")
