import math


class Elo:
    def __init__(self, k=20, advantage=60, retention=.85):
        self.ratings = {}
        self.k, self.advantage, self.retention = k, advantage, retention
        self.season = None

    def start(self, season):
        # частично сохраняем рейтинг предыдущего сезона
        if season != self.season:
            self.ratings = {
                t: 1500 + (r - 1500) * self.retention
                for t, r in self.ratings.items()
            }
            self.season = season

    def rating(self, t):
        return self.ratings.get(t, 1500)

    def predict(self, h, a, neutral=False):
        advantage = 0 if neutral else self.advantage
        diff = self.rating(h) - self.rating(a) + advantage
        return 1 / (1 + 10 ** (-diff / 400))

    def update(self, h, a, win, neutral=False, margin=1):
        # учитываем разницу очков и силу соперника
        diff = self.rating(h) - self.rating(a)
        winner_diff = diff if win else -diff
        multiplier = math.log1p(abs(margin)) * 2.2 / (
            max(-1000, winner_diff) * .001 + 2.2
        )

        delta = self.k * multiplier * (
            win - self.predict(h, a, neutral)
        )

        self.ratings[h] = self.rating(h) + delta
        self.ratings[a] = self.rating(a) - delta