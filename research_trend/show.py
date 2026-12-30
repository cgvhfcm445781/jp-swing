import pandas as pd,glob
X=pd.concat(map(pd.read_csv,glob.glob("data/crash_?.csv")));pd.set_option("display.width",220);print(len(X))
for c in("t","s","tp","h","k"):print(X.groupby(c)[["nb","bwin","bmean","bworst","win","o10"]].mean().round(3).to_string())
print(X[X.bwin>=.65].sort_values("bmean",ascending=False).head(25).round(3).to_string())
