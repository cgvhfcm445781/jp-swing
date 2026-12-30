import sys;sys.path.insert(0,"research_trend")
from explore1 import *
F=pickle.load(open("data/cache_post.pkl","rb"))[1];m=F["m"];print(m.b25min.groupby(m.index.year).min().round(3).to_dict())
