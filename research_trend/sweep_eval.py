import pandas as pd,numpy as np,glob
X=pd.concat(map(pd.read_parquet,glob.glob("data/swo_*.parquet")),ignore_index=True);print("rules",len(X))
X=X[(X.n0>=60)&(X.mo0>=12)&(X.n1>=15)&(X.n2>=15)];print("usable",len(X))
print("corr(探索,確認) 勝率 %.2f 平均 %.2f | (確認,最終) 勝率 %.2f 平均 %.2f | (探索,最終) %.2f %.2f"%(X.w0.corr(X.w1,"spearman"),X.r0.corr(X.r1,"spearman"),X.w1.corr(X.w2,"spearman"),X.r1.corr(X.r2,"spearman"),X.w0.corr(X.w2,"spearman"),X.r0.corr(X.r2,"spearman")))
P=lambda p,w=.7,r=.05:(X[f"w{p}"]>=w)&(X[f"r{p}"]>=r)
print("基準達成率 期間別",[round(P(p).mean(),4) for p in range(3)],"個数",[int(P(p).sum()) for p in range(3)])
for w,r in((.7,.05),(.68,.045),(.65,.04)):
    a=P(0,w,r);print(w,r,"探索合格",a.sum(),"→確認でも70/5",(a&P(1)).sum(),"→最終も",(a&P(1)&P(2)).sum()," 探索合格の以後の平均: 18-21 勝率%.3f 平均%.3f / 22-26 勝率%.3f 平均%.3f"%(X[a].w1.mean(),X[a].r1.mean(),X[a].w2.mean(),X[a].r2.mean()))
print("全ルール平均",X[["w0","r0","w1","r1","w2","r2"]].mean().round(3).to_dict())
b=(X.w0>=.65)&(X.r0>=.04)&(X.w1>=.65)&(X.r1>=.04);pd.set_option("display.width",250);pd.set_option("display.max_colwidth",70)
print(X[b].sort_values("r0",ascending=False)[["m","s","rk","sg","k","e","n0","w0","r0","n1","w1","r1","min1","mo1"]].head(20).round(3).to_string())
print("探索・確認とも65/4合格",b.sum(),"→最終期",X[b][["w2","r2","min2"]].mean().round(3).to_dict(),"最終70/5達成",(b&P(2)).sum())
