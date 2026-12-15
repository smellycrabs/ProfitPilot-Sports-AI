import os, numpy as np, pandas as pd
GAMES = os.environ.get('NFL_GAMES_CSV', 'https://github.com/nflverse/nfldata/raw/master/data/games.csv')
from devig_lib import *
rng = np.random.default_rng(7)
g = pd.read_csv(GAMES)
d = g.dropna(subset=['home_moneyline','away_moneyline','result']).copy()
d = d[(d.result != 0)]
r = np.c_[implied(d.home_moneyline), implied(d.away_moneyline)]
d['overround'] = r.sum(1) - 1
y = (d.result > 0).astype(int).values  # home win
print(f"games={len(d)} seasons {d.season.min()}-{d.season.max()} median overround={d.overround.median():.4f}")
probs = {m: f(r)[:,0] for m, f in METHODS.items()}
def ll(p): p=np.clip(p,1e-6,1-1e-6); return -(y*np.log(p)+(1-y)*np.log(1-p))
def br(p): return (p-y)**2
rows=[]
base_ll = ll(probs['multiplicative']); base_br = br(probs['multiplicative'])
for m,p in probs.items():
    L, B = ll(p), br(p)
    dl = L - base_ll
    boots = [dl[idx].mean() for idx in (rng.integers(0,len(dl),len(dl)) for _ in range(2000))]
    rows.append(dict(method=m, log_loss=L.mean(), brier=B.mean(),
        dLL_vs_mult=dl.mean(), ci_lo=np.percentile(boots,2.5), ci_hi=np.percentile(boots,97.5)))
print(pd.DataFrame(rows).round(5).to_string(index=False))

# calibration of favorite probability by bucket
fav = np.maximum(probs['multiplicative'], 1-probs['multiplicative'])
favwin = np.where(probs['multiplicative']>=0.5, y, 1-y)
bins = [0.5,0.6,0.7,0.8,0.9,1.0]
d2 = pd.DataFrame({'bucket':pd.cut(fav,bins), 'favwin':favwin})
for m,p in probs.items():
    d2[m] = np.where(probs['multiplicative']>=0.5, p, 1-p)
cal = d2.groupby('bucket',observed=True).agg(n=('favwin','size'), actual=('favwin','mean'),
    **{m:(m,'mean') for m in probs})
print("\nFavorite win rate vs predicted, by bucket:"); print(cal.round(4).to_string())

# logistic calibration slope: outcome ~ a + b*logit(p)
import statsmodels.api as sm
for m in ['multiplicative','power','additive']:
    p=np.clip(probs[m],1e-6,1-1e-6); x=sm.add_constant(np.log(p/(1-p)))
    fit=sm.Logit(y,x).fit(disp=0); print(m, 'intercept=%.3f slope=%.3f (CI %.3f-%.3f)'%(fit.params[0],fit.params[1],*fit.conf_int()[1]))

# era split
for lo,hi in [(2006,2017),(2018,2026)]:
    msk=((d.season>=lo)&(d.season<=hi)).values
    print(lo,hi,'n=',msk.sum(), {m: round(ll(p)[msk].mean(),5) for m,p in probs.items()})
