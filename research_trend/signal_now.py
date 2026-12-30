"""主役銘柄の投げ売り後反転: 指定日の終値でシグナル判定（live2.py・state/ には一切触れない）
使い方: python research_trend/signal_now.py 2025-04-08   事前に data/jq/bars を更新しておくこと
買い: 翌営業日寄付に10銘柄を均等額 / 各銘柄 +12%指値・-9.5%逆指値 / 最長20営業日で翌寄付売り / 買い後10営業日は次の買いをしない"""
import sys,glob;sys.path.insert(0,"research_trend")
from explore1 import *
def main(day):
    fs=[f for f in sorted(glob.glob("data/jq/bars/*.parquet")) if f[-18:-8]<=day][-420:];b=pd.concat([pd.read_parquet(f,columns=["Date","Code","AdjO","AdjH","AdjL","AdjC","Va"]) for f in fs])
    b.columns=["date","Code","open","high","low","close","value"];m=json.load(open("data/master.json"))["data"];nm={r["Code"]:r["CoName"] for r in m};etf={r["Code"] for r in m if r["S33"]=="9999"}
    b=b[(b.Code.str[4]=="0")&~b.Code.isin(etf)].dropna(subset=["close"]);b["date"]=pd.to_datetime(b.date);b["ticker"]=b.Code.str[:4]+".T"
    M=mats(b);F=build(M,sec,400,3e8);g=F["m"];x=g.iloc[-1];low=g.b25min.rolling(5).min().iloc[-1];on=bool(low<.05 and x.adv>.80 and x.m1>.01)
    print(f"{M['close'].index[-1]:%Y-%m-%d} シグナル{'あり' if on else 'なし'} | 25日線上の比率: 直近最小{low:.1%}(条件<5%) 現在{x.b25:.1%} | 値上がり比率{x.adv:.1%}(条件>80%) | 平均騰落{x.m1:+.2%}(条件>+1%)")
    if on:
        days=np.zeros(len(g),bool);days[-1]=True;s=pick(F,F["rk120"]>.8,-F["d25"],10,days=days)
        for c in M["close"].columns[s.si]:print("  ",c,nm.get(c[:4]+"0","(廃止)"),f"25日線乖離{F['d25'][c].iloc[-1]:+.1%} 半年騰落{F['r120'][c].iloc[-1]:+.1%}")
        return set(M["close"].columns[s.si])
if __name__=="__main__":
    a=main(sys.argv[1]);b=pd.read_parquet("data/base_JQ.parquet");b=set(b[b.date==sys.argv[1]].ticker)
    if b:print("検証時の銘柄と一致:",len(a&b),"/",len(b))
