"""Measure the constants in dfs.py on nflverse 2023-25 weekly stats.

Download stats_player_week_YEAR.csv and stats_team_week_YEAR.csv (nflverse-data
releases stats_player / stats_team) as player_YEAR.csv and team_YEAR.csv, plus
nfldata games.csv, into one folder, then: python research/exp_dfs.py FOLDER/
"""
import sys
import pandas as pd,numpy as np
D=sys.argv[1].rstrip('/')+'/'
p=pd.concat([pd.read_csv(f'{D}player_{y}.csv',low_memory=False) for y in(2023,2024,2025)])
t=pd.concat([pd.read_csv(f'{D}team_{y}.csv',low_memory=False) for y in(2023,2024,2025)])
p=p[p.season_type=='REG'];t=t[t.season_type=='REG']
g=pd.read_csv(D+'games.csv',low_memory=False);g=g[g.season.isin([2023,2024,2025])&(g.game_type=='REG')]
print(g.groupby('season').size(), g[g.season==2026].shape)
# within-player-season CV and mean/median
for pos,col,lo in(('QB','passing_yards',150),('QB','rushing_yards',12),('RB','rushing_yards',25),('RB','receiving_yards',12),('WR','receiving_yards',25),('TE','receiving_yards',20)):
    a=p[p.position==pos]
    if col=='passing_yards': a=a[a.attempts>=15]
    if pos=='QB' and col!='passing_yards': a=a[a.attempts>=15]
    k=a.groupby(['player_id','season'])[col]
    s=k.agg(['mean','median','std','count']);s=s[(s['count']>=8)&(s['mean']>=lo)]
    print(pos,col,len(s),'CV',round((s['std']/s['mean']).median(),3),'mean/med',round(s['mean'].sum()/s['median'].sum(),3))
# rec dispersion
for pos in('RB','WR','TE'):
    s=p[p.position==pos].groupby(['player_id','season']).receptions.agg(['mean','var','count']);s=s[(s['count']>=8)&(s['mean']>=2)]
    print(pos,'rec var/mean',round((s['var']/s['mean']).median(),2))
# TD per yard
for pos in('RB','WR','TE','QB'):
    a=p[p.position==pos];print(pos,'rushTD/yd',a.rushing_tds.sum()/max(a.rushing_yards.sum(),1),'recTD/yd',a.receiving_tds.sum()/max(a.receiving_yards.sum(),1))
q=p[(p.position=='QB')&(p.attempts>=15)]
print('QB passTD/yd',q.passing_tds.sum()/q.passing_yards.sum(),'int/g',q.passing_interceptions.mean(),'rush/g',q.rushing_yards.mean(),'rushTD/g',q.rushing_tds.mean(),'fumlost/g',q.rushing_fumbles_lost.mean()+q.sack_fumbles_lost.mean())
# implied totals
r=[]
for _,x in g.dropna(subset=['home_score']).iterrows():
    r.append((x.season,x.week,x.home_team,x.away_team,(x.total_line+x.spread_line)/2,(x.total_line-x.spread_line)/2,x.home_score,x.away_score))
    r.append((x.season,x.week,x.away_team,x.home_team,(x.total_line-x.spread_line)/2,(x.total_line+x.spread_line)/2,x.away_score,x.home_score))
r=pd.DataFrame(r,columns='season week team opp it oit pf pa'.split())
m=t.merge(r,on=['season','week','team']);print(len(m),len(r))
def tier(x): return 10 if x<=0 else 7 if x<=6 else 4 if x<=13 else 1 if x<=20 else 0 if x<=27 else -1 if x<=34 else -4
o=m[['season','week','team','passing_interceptions','sacks_suffered','fumbles_lost_total']].rename(columns={'team':'opp','passing_interceptions':'oi','sacks_suffered':'os','fumbles_lost_total':'ofl'})
m=m.merge(o,on=['season','week','opp'])
blk=m[['def_punt_blocks','def_pat_blocks','def_fg_blocks']].fillna(0).sum(axis=1)
m['dst']=m.def_sacks+2*m.def_interceptions+2*m.fumble_recovery_opp+6*(m.def_tds+m.special_teams_tds+0*m.fumble_recovery_tds)+2*m.def_safeties.fillna(0)+2*blk+m.pa.map(tier)
m['k']=3*m[['fg_made_0_19','fg_made_20_29','fg_made_30_39']].fillna(0).sum(axis=1)+4*m.fg_made_40_49.fillna(0)+5*(m.fg_made_50_59.fillna(0)+m.fg_made_60_.fillna(0))+m.pat_made.fillna(0)
A=np.c_[np.ones(len(m)),m.oit,m.it]
print('dst mean',m.dst.mean(),m.dst.std(),'reg opp',np.polyfit(m.oit,m.dst,1),'2var',np.linalg.lstsq(A,m.dst,rcond=None)[0])
print('dst corr',np.corrcoef(m.oit,m.dst)[0,1])
print('k mean',m.k.mean(),m.k.std(),np.polyfit(m.it,m.k,1),np.corrcoef(m.it,m.k)[0,1])
# DK points
p=p.fillna({c:0 for c in p.select_dtypes('number').columns})
p['dk']=p.passing_yards*.04+4*p.passing_tds-p.passing_interceptions+3*(p.passing_yards>=300)+.1*p.rushing_yards+6*p.rushing_tds+3*(p.rushing_yards>=100)+p.receptions+.1*p.receiving_yards+6*p.receiving_tds+3*(p.receiving_yards>=100)+6*p.special_teams_tds-p.rushing_fumbles_lost-p.receiving_fumbles_lost-p.sack_fumbles_lost+2*(p.passing_2pt_conversions+p.rushing_2pt_conversions+p.receiving_2pt_conversions)
for pos,lo in(('QB',10),('RB',6),('WR',6),('TE',5)):
    s=p[p.position==pos].groupby(['player_id','season']).dk.agg(['mean','std','count']);s=s[(s['count']>=8)&(s['mean']>=lo)]
    b=np.polyfit(s['mean'],s['std'],1);print(pos,'sd=',b,'CV',(s['std']/s['mean']).median())
# correlations of residuals
p['res']=p.dk-p.groupby(['player_id','season']).dk.transform('mean')
def top(pos,n):
    a=p[p.position==pos].copy();a['avg']=a.groupby(['player_id','season']).dk.transform('mean')
    a['rk']=a.groupby(['season','week','team']).avg.rank(ascending=False,method='first') if 0 else a.groupby(['season','week','team'])['avg'].rank(ascending=False,method='first')
    return a[a.rk==n][['season','week','team','opponent_team','res']]
Q=top('QB',1);slots={'QB':Q,'RB1':top('RB',1),'WR1':top('WR',1),'WR2':top('WR',2),'TE1':top('TE',1)}
d=m[['season','week','team','opp','dst']].copy();d['res']=d.dst-d.dst.mean();slots['DST']=d.rename(columns={'opp':'opponent_team'})[['season','week','team','opponent_team','res']]
for a in slots:
  for b in slots:
    x=slots[a];y=slots[b]
    s=x.merge(y[['season','week','team','res']],on=['season','week','team']);s2=x.merge(y[['season','week','team','res']],left_on=['season','week','opponent_team'],right_on=['season','week','team'])
    print(a,b,'same',round(s.res_x.corr(s.res_y),2),'opp',round(s2.res_x.corr(s2.res_y),2))
