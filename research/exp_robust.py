import sim_market as sm, numpy as np, pandas as pd, sys
orig = sm.power_vig
def mult_vig(p2, m): return p2*(1+m)[:,None]
def add_vig(p2, m): return p2 + (m/2)[:,None]
configs = [
 ('A mean, multiplicative (current)', dict(method='multiplicative', agg='mean')),
 ('B mean, additive', dict(method='additive', agg='mean')),
 ('C mean, power', dict(method='power', agg='mean')),
 ('D median, additive', dict(method='additive', agg='median')),
 ('E sharp-weighted x4, additive', dict(method='additive', agg='weighted', sharp_w=4)),
 ('F sharp-weighted x8, additive', dict(method='additive', agg='weighted', sharp_w=8)),
]
out=[]
for vname, vf in [('power',orig),('multiplicative',mult_vig),('additive',add_vig)]:
    sm.power_vig = vf
    for scen in ('sides','props'):
        for seed in (1,2,3):
            p,q = sm.simulate(scenario=scen, seed=seed)
            for lab,kw in configs:
                r = sm.evaluate(p,q,kw,label=lab); r.update(vig=vname, scen=scen, seed=seed); out.append(r)
sm.power_vig = orig
df = pd.DataFrame(out); 
for scen in ('sides','props'):
    print(f"\n== {scen}: true EV of flagged bets by how books add margin (avg of 3 seeds)")
    print(df[df.scen==scen].pivot_table(index='config', columns='vig', values='true_ev').round(4).to_string())
    print(f"-- {scen}: share of flagged bets that are truly +EV")
    print(df[df.scen==scen].pivot_table(index='config', columns='vig', values='share_truly_pos').round(3).to_string())
    print(f"-- {scen}: displayed (estimated) EV")
    print(df[df.scen==scen].pivot_table(index='config', columns='vig', values='est_ev').round(4).to_string())
