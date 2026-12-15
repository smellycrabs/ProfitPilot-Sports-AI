"""Run the app's old and new screening code on the simulated market."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'old_engine'))
import betting as new
import betting_old as old
import sim_market as sm

def to_events(p, quotes, book_names):
    events=[]
    for i in range(len(p)):
        books=[{"key":book_names[b],"title":book_names[b],"markets":[{"key":"h2h","outcomes":[
            {"name":"A","price":int(q[i,0])},{"name":"B","price":int(q[i,1])}]}]} for b,q in quotes.items()]
        events.append({"id":f"e{i}","away_team":"A","home_team":"B","bookmakers":books})
    return events

rows=[]
for scen in ('sides','props'):
    for with_sharp in (True, False):
        for seed in (1,2):
            p,q = sm.simulate(n=4000, scenario=scen, seed=seed, with_sharp=with_sharp)
            names={b:('pinnacle' if b=='sharp' else b) for b in q}
            ev = to_events(p,q,names); truth={f"e{i}":p[i] for i in range(len(p))}
            for label, fn in (('old (multiplicative, equal weights)', lambda e: old.screen_prices(e, min_ev=0.02, min_reference_books=3)),
                              ('new (additive + sharp weights)', lambda e: new.screen_prices(e, min_ev=0.02, min_reference_books=3))):
                c=[x for x in fn(ev) if x['bookmaker_key']!='pinnacle']
                tp=np.array([truth[x['event_id']] if x['selection']=='A' else 1-truth[x['event_id']] for x in c])
                dec=np.array([new.decimal_odds(x['odds']) for x in c])
                true_ev=tp*dec-1; est=np.array([x['expected_value'] for x in c])
                rows.append(dict(scenario=scen, sharp_in_feed=with_sharp, engine=label, flagged=len(c),
                    shown_ev=est.mean(), true_ev=true_ev.mean(), truly_pos=(true_ev>0).mean()))
df=pd.DataFrame(rows).groupby(['scenario','sharp_in_feed','engine']).mean(numeric_only=True).round(4)
print(df.to_string())
