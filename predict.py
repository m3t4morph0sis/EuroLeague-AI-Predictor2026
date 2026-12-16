import pandas as pd
import numpy as np
from features import Builder
from model import train,predict

def forecast(history,upcoming,days=14,trained=None):
    builder=Builder()
    features=builder.build(history)
    if trained is None: trained=train(features)
    now=pd.Timestamp.now(tz='UTC').tz_localize(None)
    games=upcoming[(upcoming.date>now)&(upcoming.date<=now+pd.Timedelta(days=days))].copy()
    if games.empty: return games
    x=pd.DataFrame([builder.vector(m) for m in games.itertuples(index=False)])
    p=predict(trained,x)
    games['winner']=np.where(p>=.5,games.home_name,games.away_name)
    games['confidence']=np.maximum(p,1-p)
    return games.sort_values('confidence',ascending=False)
