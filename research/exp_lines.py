import os, numpy as np, pandas as pd
GAMES = os.environ.get('NFL_GAMES_CSV', 'https://github.com/nflverse/nfldata/raw/master/data/games.csv')
from devig_lib import *
from scipy.stats import norm
g = pd.read_csv(GAMES)
d = g.dropna(subset=['home_moneyline','away_moneyline','result','spread_line']).copy()
d = d[d.game_type.notna()]
print("sign check: corr(spread_line,result)=%.3f mean result-spread=%.2f"%(d[['spread_line','result']].corr().iloc[0,1], (d.result-d.spread_line).mean()))
# ---------- Key-number margin model: P(margin=k | spread s), kernel-weighted, season held out
M = np.arange(-60, 61)
def margin_dist(train_spread, train_margin, s, bw=1.0):
    w = np.exp(-0.5*((train_spread - s)/bw)**2)
    # shift each training game's margin by (s - its spread) rounded? -> no: keep raw margins (key numbers live in raw margins)
    hist = np.bincount((train_margin+60).clip(0,120).astype(int), weights=w, minlength=121)
    hist = hist + 1e-3  # tiny smoothing
    return hist/hist.sum()
def p_cover(dist, line):  # P(margin > line) excluding pushes, plus push prob
    win = dist[M > line].sum(); push = dist[M == line].sum()
    return win, push

SD = (d.result - d.spread_line).std()
print("residual SD = %.2f"%SD)
rows=[]
seasons = sorted(d.season.unique())
for s_out in seasons:
    tr = d[d.season != s_out]; te = d[d.season == s_out]
    for _, gm in te.iterrows():
        dist = margin_dist(tr.spread_line.values, tr.result.values, gm.spread_line)
        for off in (-3.5,-1.5,-0.5,0,0.5,1.5,3.5):
            L = gm.spread_line + off
            if L == round(L): continue  # skip integer lines (push handling) for log-loss test
            pw, pp = p_cover(dist, L)
            pn = 1 - norm.cdf(L, loc=gm.spread_line, scale=SD)
            y = int(gm.result > L)
            rows.append((s_out, off, L, y, pw, pn))
r = pd.DataFrame(rows, columns=['season','off','line','y','p_key','p_normal'])
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
r['ll_key']=ll(r.p_key,r.y); r['ll_norm']=ll(r.p_normal,r.y)
print("\nAlt-line cover prediction (leave-one-season-out), n=%d"%len(r))
print(r.groupby('off')[['ll_key','ll_norm']].mean().round(4).assign(diff=lambda x:x.ll_key-x.ll_norm).to_string())
diff = r.ll_key - r.ll_norm
rng=np.random.default_rng(1); b=[diff.values[rng.integers(0,len(diff),len(diff))].mean() for _ in range(1000)]
print("overall key-minus-normal log loss: %.5f  CI(%.5f, %.5f)"%(diff.mean(), *np.percentile(b,[2.5,97.5])))

# ---------- Push rates & half-point value at key numbers (all data)
fav_margin = np.where(d.spread_line>0, d.result, -d.result)  # favorite's margin
fav_spread = d.spread_line.abs()
for k in (3,7,10,14):
    near = (fav_spread>=k-1.5)&(fav_spread<=k+1.5)
    print(f"key {k}: P(fav margin == {k} | spread within 1.5) = {(fav_margin[near]==k).mean():.3f}  (n={near.sum()})")

# ---------- Cross-market: moneyline vs spread-implied win prob
d = d[d.result!=0]
y = (d.result>0).astype(int).values
r_ml = np.c_[implied(d.home_moneyline), implied(d.away_moneyline)]
p_ml = additive(r_ml)[:,0]
p_sp = np.empty(len(d))
for s_out in seasons:
    tr = g.dropna(subset=['result','spread_line']); tr = tr[tr.season!=s_out]
    idx = np.where(d.season.values==s_out)[0]
    for i in idx:
        dist = margin_dist(tr.spread_line.values, tr.result.values, d.spread_line.values[i])
        w = dist[M>0].sum(); l = dist[M<0].sum(); p_sp[i] = w/(w+l)
L = lambda p: ll(p,y).mean()
print("\nWin prob log loss: moneyline(no-vig)=%.5f spread-implied=%.5f average=%.5f"%(L(p_ml),L(p_sp),L((p_ml+p_sp)/2)))
print("mean |ML - spread| prob gap = %.3f; 90th pct = %.3f"%(np.abs(p_ml-p_sp).mean(), np.percentile(np.abs(p_ml-p_sp),90)))

lm=ll(p_ml,y); la=ll((p_ml+p_sp)/2,y); dd=la-lm
rng=np.random.default_rng(3); b=[dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(2000)]
print("avg-minus-ML log loss %.5f CI(%.5f,%.5f)"%(dd.mean(),*np.percentile(b,[2.5,97.5])))
for w in (0.25,0.5,0.75): print(w, round(ll((1-w)*p_ml+w*p_sp,y).mean(),5))
