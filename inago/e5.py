from basket import *
import pickle
y=P('data/ypanel.parquet','2005-06-01','2021-12-31'); pickle.dump(0,open('/dev/null','wb'))
for tn,tr in TR.items():
    for sn,(f,k,a) in SEL.items():
        for tp,sl,h in((.10,.08,20),(.15,.08,30)):
            print(f'{tn:9s}{sn:10s}tp{tp} h{h}',st(y.run(tr,f,k,10,tp,sl,h,asc=a)))
