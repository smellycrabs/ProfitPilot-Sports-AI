import numpy as np, pandas as pd
from scipy.stats import norm
exec(open('exp_lines.py').read().split('SD = ')[0].split("print(\"sign")[0])
d = d.copy()
SD=13.15
fav_spread=d.spread_line.abs().values; fav_margin=np.where(d.spread_line>0,d.result,-d.result)
rows=[]
for s_out in sorted(d.season.unique()):
    tr=d[d.season!=s_out]; trs=tr.spread_line.abs().values; trm=np.where(tr.spread_line>0,tr.result,-tr.result)
    te=np.where(d.season.values==s_out)[0]
    for i in te:
        s=fav_spread[i]; w=np.exp(-0.5*((trs-s)/1.0)**2)
        for k in (3,7):
            if abs(s-k)<=2:
                p_key=(w*(trm==k)).sum()/w.sum()
                p_norm=norm.cdf(k+0.5,s,SD)-norm.cdf(k-0.5,s,SD)
                rows.append((k,s,int(fav_margin[i]==k),p_key,p_norm))
r=pd.DataFrame(rows,columns=['k','spread','push','p_key','p_norm'])
print(r.groupby('k').agg(n=('push','size'),actual=('push','mean'),key_model=('p_key','mean'),normal_model=('p_norm','mean')).round(4))
ll=lambda p,y:-(y*np.log(p)+(1-y)*np.log(1-p))
for k in (3,7):
    s=r[r.k==k]; print(k,'log loss key=%.4f normal=%.4f'%(ll(s.p_key,s.push).mean(),ll(s.p_norm,s.push).mean()))
