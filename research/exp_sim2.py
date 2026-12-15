import sim_market as sm, numpy as np, pandas as pd
from sim_market import *
A=dict(method='multiplicative', agg='mean'); B=dict(method='additive', agg='mean'); E=dict(method='additive', agg='weighted', sharp_w=6)

print("== No sharp book in the feed (props reality): soft books only")
rows=[]
for scen in ('sides','props'):
    for nsoft in (3,5,8):
        for lab,kw in (('A current',A),('B additive',B),('D median add',dict(method='additive',agg='median'))):
            vals=[sm.evaluate(*sm.simulate(scenario=scen,seed=s,n_soft=nsoft,with_sharp=False),kw,label=lab) for s in (1,2)]
            rows.append(dict(scen=scen,books=nsoft,config=lab,flagged=np.mean([v['flagged'] for v in vals]),
                est=np.mean([v['est_ev'] for v in vals]),true=np.mean([v['true_ev'] for v in vals]),
                pos=np.mean([v['share_truly_pos'] for v in vals])))
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\n== Threshold sweep (props, 1 sharp + 6 soft): what min EV filter keeps real edges")
p,q=sm.simulate(scenario='props',seed=5)
rows=[]
for th in (0.0,0.02,0.04,0.06,0.08):
    for lab,kw in (('A current',A),('E sharp-weighted',E)):
        r=sm.evaluate(p,q,kw,min_ev=th,label=lab); r['min_ev']=th; rows.append(r)
print(pd.DataFrame(rows)[['min_ev','config','flagged','est_ev','true_ev','share_truly_pos']].round(4).to_string(index=False))

print("\n== Parlays: same-book, different games, legs flagged at est EV >= 2%")
rng=np.random.default_rng(9)
for scen in ('sides','props'):
    p,q=sm.simulate(scenario=scen,seed=21,n=30000)
    for lab,kw in (('A current',A),('E sharp-weighted',E)):
        est,_=estimate(q,'soft0',**kw); d=dec_from_am(q['soft0'][:,0])
        flag=np.where(est*d-1>=0.02)[0]
        for legs in (2,3):
            idx=rng.choice(flag,(4000,legs))
            est_p=np.prod(est[idx],1); true_p=np.prod(p[idx],1); D=np.prod(d[idx],1)
            print(f"{scen:5s} {lab:17s} {legs}-leg: shown EV {np.mean(est_p*D-1):+.3f}  true EV {np.mean(true_p*D-1):+.3f}  truly +EV {np.mean(true_p*D>1):.2f}")
