from collections import defaultdict, deque
import numpy as np
import pandas as pd
from elo import Elo
from stats_loader import box_features

class Builder:
    def __init__(self):
        self.elo = Elo()
        self.history = defaultdict(lambda:deque(maxlen=10))
        self.box = defaultdict(lambda:deque(maxlen=5))
        self.last = {}
        self.season = None
    def vector(self,m):
        self.elo.start(m.season)
        h,a = m.home_team,m.away_team
        out = {'elo_probability':self.elo.predict(h,a,m.neutral),'elo_diff':self.elo.rating(h)-self.elo.rating(a),'neutral':int(m.neutral)}
        for prefix,t in [('home',h),('away',a)]:
            games = list(self.history[t])
            for n in [5,10]:
                x = np.array(games[-n:] or [[.5,80,80]])
                for key,value in zip(['win','attack','defense'],x.mean(axis=0)):
                    out[f'{prefix}_{key}{n}'] = value
                out[f'{prefix}_margin{n}'] = (x[:,1]-x[:,2]).mean()
            out[prefix+'_rest'] = min(14,(m.date-self.last[t]).total_seconds()/86400) if t in self.last else 7
            b = self.box[t]
            out[prefix+'_coverage'] = len(b)
            for i,value in enumerate(np.mean(b,axis=0) if b else [0]*9):
                out[f'{prefix}_box{i}'] = value
        return out
    def update(self,m):
        h,a = m.home_team,m.away_team
        self.elo.start(m.season)
        self.elo.update(h, a, m.home_win, m.neutral, abs(m.home_points - m.away_points))
        self.history[h].append([m.home_win,m.home_points,m.away_points])
        self.history[a].append([1-m.home_win,m.away_points,m.home_points])
        self.last[h]=self.last[a]=m.date
        b = box_features(m)
        if h in b and a in b:
            self.box[h].append(b[h]+[b[a][0]])
            self.box[a].append(b[a]+[b[h][0]])
    def build(self,matches):
        rows=[]
        # признаки дня вычисляются до обновления результатов этого дня
        for _,group in matches.sort_values('date').groupby(matches.date.dt.normalize()):
            for m in group.itertuples(index=False):
                rows.append(dict(self.vector(m),date=m.date,home_win=m.home_win))
            for m in group.itertuples(index=False):
                self.update(m)
        return pd.DataFrame(rows)
