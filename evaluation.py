import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss
from features import Builder
from model import train, predict


def metrics(y, p):
    # оцениваем точность и качество вероятностей
    correct = (p >= .5) == np.asarray(y)
    confidence = np.maximum(p, 1 - p)
    print(f'точность: {correct.mean():.2%}')
    print('log loss:', round(log_loss(y, p, labels=[0, 1]), 4))
    print('brier score:', round(brier_score_loss(y, p), 4))

    for threshold in [.70, .75, .80, .85, .90]:
        mask = confidence >= threshold
        if mask.any():
            print(f'от {threshold:.0%}: {correct[mask].mean():.2%} ({correct[mask].sum()}/{mask.sum()})')


def report(rows):
    if rows:
        top3, top1, random_rate = np.mean(rows, axis=0)
        print(f'окон: {len(rows)}, top-3: {top3:.2%}, top-1: {top1:.2%}')
        print(f'успешных окон: {sum(r[0] for r in rows)}/{len(rows)}')
        print(f'случайные 3: {random_rate:.2%}')


def evaluate(history):
    history = history.sort_values('date')
    features = Builder().build(history)
    totals = {'fixed': [], 'retrained': []}

    for year in [2024, 2025, 2026]:
        start, end = pd.Timestamp(year, 7, 1), pd.Timestamp(year + 1, 7, 1)
        past = features[features.date < start]
        test = features[(features.date >= start) & (features.date < end)]
        if test.empty or past.empty:
            continue

        print(f'\nсезон {year}/{year + 1}, матчей: {len(test)}')
        fixed = train(past)
        metrics(test.home_win, predict(fixed, test))
        print('точность elo:', round(((test.elo_probability >= .5) == test.home_win).mean(), 4))
        results = {'fixed': [], 'retrained': []}

        # проверяем прогнозы на двухнедельных окнах
        for cutoff in pd.date_range(test.date.min().normalize(), test.date.max(), freq='14D'):
            finish = cutoff + pd.Timedelta(days=14)
            games = history[(history.date >= cutoff) & (history.date < finish)]
            if len(games) < 3 or finish > min(history.date.max(), end):
                continue

            builder = Builder()
            builder.build(history[history.date < cutoff])
            x = pd.DataFrame([builder.vector(m) for m in games.itertuples(index=False)])
            updated = train(features[features.date < cutoff])

            for name, trained in [('fixed', fixed), ('retrained', updated)]:
                p = predict(trained, x)
                correct = (p >= .5) == games.home_win.to_numpy()
                top = np.argsort(-np.maximum(p, 1 - p))[:3]
                n, k = len(correct), int(correct.sum())
                random_rate = k * (k - 1) * (k - 2) / (n * (n - 1) * (n - 2))
                row = (correct[top].all(), correct[top[0]], random_rate)
                results[name].append(row)
                totals[name].append(row)

            print('проверено окно:', cutoff.date(), flush=True)

        for name, rows in results.items():
            print('\nрежим:', name)
            report(rows)

    print('\nитоговое сравнение:')
    for name, rows in totals.items():
        print('\nрежим:', name)
        report(rows)