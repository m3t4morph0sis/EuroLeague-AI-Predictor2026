import argparse
import asyncio
from datetime import timedelta
from data_loader import load_data,read_data
from stats_loader import download_stats
from evaluation import evaluate
from predict import forecast

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['load','stats','evaluate','predict','bot'],nargs='?',default='predict')
    args=parser.parse_args()
    if args.command=='load': load_data(); return
    if args.command=='bot':
        from bot import run
        try:
            asyncio.run(run())
        except KeyboardInterrupt:
            print("бот остановлен")
        return
    h,u=read_data()
    if args.command=='stats': download_stats(h)
    elif args.command=='evaluate': evaluate(h)
    else:
        df=forecast(h,u)
        if df.empty: print('нет предстоящих матчей')
        else:
            # переводим время только для отображения
            df = df.copy()
            df['date'] = (df['date'] + timedelta(hours=3)).dt.strftime('%d.%m.%Y %H:%M')
            df = df.rename(columns={'date': 'date (МСК)'})
            print(df[['date (МСК)','home_name','away_name','winner','confidence']].head(15).to_string(index=False))
if __name__=='__main__': main()

