import requests
import pandas as pd
from config import DATA

def load_data():
    # загружаем официальный календарь
    rows = []
    for year in range(2021, 2027):
        season = f'E{year}'
        url = f'https://api-live.euroleague.net/v2/competitions/E/seasons/{season}/games'
        r = requests.get(url, timeout=40)
        r.raise_for_status()
        payload = r.json()
        if len(payload['data']) != payload.get('total', len(payload['data'])):
            raise ValueError('неполный календарь')
        for g in payload['data']:
            if g['phaseType']['code'] != 'RS':
                continue
            h, a = g['local'], g['road']
            rows.append(dict(season=season, game_code=g['gameCode'], date=g.get('utcDate'),
                home_team=h['club']['code'], away_team=a['club']['code'],
                home_name=h['club']['name'], away_name=a['club']['name'],
                home_points=h.get('score'), away_points=a.get('score'),
                played=g['played'], neutral=g.get('isNeutralVenue', False)))
    df = pd.DataFrame(rows).drop_duplicates(['season','game_code'])
    df['date'] = pd.to_datetime(df.date, utc=True, errors='coerce').dt.tz_convert(None)
    df = df.dropna(subset=['date']).sort_values('date')
    now = pd.Timestamp.now(tz='UTC').tz_localize(None)
    h = df[df.played & (df.date <= now) & (df.home_points > 0) & (df.away_points > 0) & (df.home_points != df.away_points)].copy()
    h['home_win'] = (h.home_points > h.away_points).astype(int)
    u = df[~df.played & (df.date > now)].copy()
    for name, table in [('historical',h),('upcoming',u)]:
        table.to_csv(DATA / f'{name}.csv', index=False)
    print('история:',len(h),'расписание:',len(u))
    return h,u

def read_data():
    return tuple(pd.read_csv(DATA / f'{n}.csv', parse_dates=['date']) for n in ['historical','upcoming'])
