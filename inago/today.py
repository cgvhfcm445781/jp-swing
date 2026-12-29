"""今日の判定: python inago/fetch.py && python inago/panel.py && python inago/today.py （引け後〜翌朝寄付前に実行）
総悲観(25日線より上の銘柄 5%未満)なら翌朝寄付で買う10銘柄を表示。資金は各銘柄 1/10 の等金額"""
import sys; sys.path.insert(0,'inago')
from basket import P
import pandas as pd
def pick(p,d):
    x=p.b.iloc[p.by[d]]; x=x[(x.vol_ma20>2e8)&(x.C>=100)&(x.age>60)&(x.jump==0)&(x.mx60>.12)&(x.d25<-.15)]
    return x.sort_values('mx60',ascending=False).head(20)
if __name__=='__main__':
    p=P('data/panel.parquet','2022-03-01',sys.argv[1] if len(sys.argv)>1 else '2100-01-01'); d=pd.Timestamp(p.days[-1]); br=p.M.mk_br[d]
    print(f"{d.date()} 時点  25日線より上の銘柄: {br*100:.1f}%  → {'★買いシグナル' if br<.05 else '待機（5%未満になるまで買わない）'}")
    if br<.05:
        x=pick(p,d); print('上から10銘柄を翌朝寄付で等金額買い（寄らない場合は11位以下で補充）'); print(x[['Code','C','mx60','d25']].round(3).to_string(index=False))
        print('出口: 約定値の-10%に逆指値 / +20%に指値。10銘柄合計が引けで+10%以上・-8%以下、または20営業日経過で翌朝寄付に全部売り')
