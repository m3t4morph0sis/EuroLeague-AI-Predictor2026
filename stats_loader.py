import json
import time
import requests
from config import DATA

FIELDS = ['Points','FieldGoalsMade2','FieldGoalsAttempted2','FieldGoalsMade3','FieldGoalsAttempted3','FreeThrowsMade','FreeThrowsAttempted','OffensiveRebounds','DefensiveRebounds','Assistances','Turnovers','Valuation']

def download_stats(matches):
    # сохраняем каждый ответ отдельно для возобновления загрузки
    folder = DATA / 'boxscores'
    folder.mkdir(exist_ok=True)
    session = requests.Session()
    failed = 0
    for i,m in enumerate(matches.itertuples(),1):
        path = folder / f'{m.season}_{m.game_code}.json'
        if path.exists():
            continue
        try:
            r = session.get('https://live.euroleague.net/api/Boxscore',params={'gamecode':m.game_code,'seasoncode':m.season},timeout=25)
            r.raise_for_status()
            payload = r.json()
            if len(payload.get('Stats',[])) != 2:
                raise ValueError('нет статистики')
            path.write_text(json.dumps(payload),encoding='utf-8')
        except (requests.RequestException, ValueError):
            failed += 1
            time.sleep(2)
        if i % 50 == 0:
            print(i,'/',len(matches),'ошибок:',failed,flush=True)
        time.sleep(.35)
    print('ошибок загрузки:',failed)

def box_features(m):
    path = DATA / 'boxscores' / f'{m.season}_{m.game_code}.json'
    if not path.exists():
        return {}
    result = {}
    try:
        for team in json.loads(path.read_text(encoding='utf-8'))['Stats']:
            players = team['PlayersStats']
            codes = {str(p.get('Team','')).strip() for p in players} - {''}
            if len(codes) != 1:
                continue
            s = {k:sum(float(p.get(k) or 0) for p in players) for k in FIELDS}
            fga = s['FieldGoalsAttempted2'] + s['FieldGoalsAttempted3']
            poss = max(1,fga+.44*s['FreeThrowsAttempted']-s['OffensiveRebounds']+s['Turnovers'])
            result[codes.pop()] = [100*s['Points']/poss,(s['FieldGoalsMade2']+1.5*s['FieldGoalsMade3'])/max(1,fga),s['Points']/max(1,2*(fga+.44*s['FreeThrowsAttempted'])),s['Turnovers']/poss,s['OffensiveRebounds'],s['Assistances']/max(1,s['Turnovers']),poss,s['Valuation']]
    except (ValueError, KeyError, TypeError):
        return {}
    return result
