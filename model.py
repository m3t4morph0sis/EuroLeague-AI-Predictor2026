import numpy as np
from itertools import product
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from catboost import CatBoostClassifier


def train(df):
    cols = [c for c in df if c not in ['date', 'home_win']]
    dates = sorted(df.date.dt.normalize().unique())
    cutoff = dates[int(len(dates) * .8)]
    a, b = df[df.date < cutoff], df[df.date >= cutoff]

    def candidates():
        return [
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000)
            ),
            CatBoostClassifier(
                iterations=250, depth=3, learning_rate=.03,
                verbose=False, allow_writing_files=False,
                thread_count=4, random_seed=42
            ),
            HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=7,
                random_state=42
            )
        ]

    # проверяем модели на валидационной выборке
    pred = [b.elo_probability.to_numpy()]

    for m in candidates():
        m.fit(a[cols], a.home_win)
        pred.append(m.predict_proba(b[cols])[:, 1])

    # подбираем оптимальные веса моделей
    weights = min(
        (np.array(w) / 4 for w in product(range(5), repeat=4)
         if sum(w) == 4),
        key=lambda w: log_loss(b.home_win, w @ np.array(pred))
    )

    # обучаем модели на всей доступной истории
    models = candidates()
    for m in models:
        m.fit(df[cols], df.home_win)

    return cols, models, weights


def predict(trained, df):
    cols, models, w = trained
    p = np.array(
        [df.elo_probability.to_numpy()] +
        [m.predict_proba(df[cols])[:, 1] for m in models]
    )
    return w @ p
