"""Synthetic multi-book market where the true probability is known.

Each event is a two-way market. Books see the truth through noise in logit
space: a shared 'copy feed' component plus their own error. The sharp book is
less noisy with low margin. Some soft prices are stale (moved off truth).
Books add margin with the power method (longshots carry more of it).
"""
import numpy as np, pandas as pd
from scipy.special import logit, expit

def power_vig(p2, margin):
    # find k with sum p^k = 1+margin
    lo, hi = np.full(len(p2), 0.5), np.full(len(p2), 1.0)
    for _ in range(50):
        k = (lo+hi)/2; s = (p2**k[:,None]).sum(1)
        too = s > 1+margin; lo = np.where(too, k, lo); hi = np.where(too, hi, k)
    return p2**((lo+hi)/2)[:,None]

def to_american_round(q):  # implied prob -> american int (books quote integers)
    dec = 1/q
    a = np.where(dec >= 2, np.round((dec-1)*100), -np.round(100/(dec-1)))
    a = np.where(a == -100, 100, a)
    return a

def dec_from_am(a): return np.where(a > 0, 1+a/100, 1+100/np.abs(a))

def simulate(n=20000, scenario='sides', seed=0, n_soft=6, with_sharp=True):
    rng = np.random.default_rng(seed)
    if scenario == 'sides':
        p = expit(rng.normal(0, 1.0, n)).clip(0.08, 0.92)  # NFL-like range (about -1100 to +1100)
        sharp_sd, soft_sd, shared_sd = 0.04, 0.10, 0.06
        sharp_m, soft_m = 0.025, 0.048
        stale_rate, stale_sd = 0.04, 0.25
    else:  # props: lines set near 50/50, noisier, bigger margins
        p = expit(rng.normal(0, 0.35, n))
        sharp_sd, soft_sd, shared_sd = 0.10, 0.18, 0.10
        sharp_m, soft_m = 0.05, 0.085
        stale_rate, stale_sd = 0.06, 0.30
    shared = rng.normal(0, shared_sd, n)
    books = []
    if with_sharp:
        books.append(('sharp', sharp_sd, sharp_m, 0.0))
    for i in range(n_soft):
        books.append((f'soft{i}', soft_sd, soft_m, 1.0))
    quotes = {}
    for name, sd, m, share in books:
        z = logit(p) + share*shared + rng.normal(0, sd, n)
        if name != 'sharp':
            stale = rng.random(n) < stale_rate
            z = z + stale*rng.normal(0, stale_sd, n)
        q = expit(z)
        imp = power_vig(np.c_[q, 1-q], m*(1+rng.normal(0,0.15,n)).clip(0.3))
        imp = imp.clip(0.02, 0.97)
        quotes[name] = to_american_round(imp)  # (n,2) american
    return p, quotes

def devig(am, method):
    r = 1/dec_from_am(am)
    if method == 'multiplicative': return r/r.sum(-1, keepdims=True)
    if method == 'additive': return r - (r.sum(-1, keepdims=True)-1)/2
    if method == 'power':
        lo, hi = np.full(r.shape[:-1], 0.5), np.full(r.shape[:-1], 3.0)
        for _ in range(50):
            k=(lo+hi)/2; s=(r**k[...,None]).sum(-1); big=s>1
            lo=np.where(big,k,lo); hi=np.where(big,hi,k)
        return r**((lo+hi)/2)[...,None]

def estimate(quotes, target, method='multiplicative', agg='mean', sharp_w=1.0):
    others = [b for b in quotes if b != target]
    P = np.stack([devig(quotes[b], method)[:,0] for b in others])   # (B,n)
    if agg == 'mean':   return P.mean(0), len(others)
    if agg == 'median': return np.median(P, 0), len(others)
    if agg == 'weighted':
        w = np.array([sharp_w if b=='sharp' else 1.0 for b in others])[:,None]
        L = (w*logit(P)).sum(0)/w.sum()
        return expit(L), len(others)
    if agg == 'sharp_only':
        return devig(quotes['sharp'], method)[:,0], 1

def evaluate(p, quotes, est_kwargs, min_ev=0.02, label=''):
    rec=[]
    for b in quotes:
        if b == 'sharp': continue      # only bet soft books
        for side in (0,1):
            est,_ = estimate(quotes, b, **est_kwargs)
            est = est if side==0 else 1-est
            truep = p if side==0 else 1-p
            d = dec_from_am(quotes[b][:,side])
            ev_est = est*d - 1; ev_true = truep*d - 1
            flag = ev_est >= min_ev
            rec.append(pd.DataFrame({'ev_est':ev_est[flag],'ev_true':ev_true[flag]}))
    r = pd.concat(rec)
    slope = np.polyfit(r.ev_est, r.ev_true, 1)[0] if len(r)>10 else np.nan
    return dict(config=label, flagged=len(r), est_ev=r.ev_est.mean(), true_ev=r.ev_true.mean(),
                share_truly_pos=(r.ev_true>0).mean(), slope=slope)
