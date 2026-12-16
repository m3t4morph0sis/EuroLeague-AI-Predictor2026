import unittest
from elo import Elo
class Tests(unittest.TestCase):
    def test_elo(self):
        e=Elo(); p=e.predict('A','B'); self.assertGreater(p,.5)
        e.update('A','B',1); self.assertGreater(e.predict('A','B'),p)
        self.assertAlmostEqual(e.rating('A')+e.rating('B'),3000)
    def test_neutral(self):
        self.assertEqual(Elo().predict('A','B',True),.5)
    def test_team_stats(self):
        import pandas as pd
        from agent import team_stats
        h = pd.DataFrame([dict(home_name='A', away_name='B', home_points=80, away_points=70, date=pd.Timestamp('2026-01-01'))])
        self.assertEqual(team_stats(h, 'A')['wins'], 1)
        self.assertEqual(team_stats(h, 'B')['avg_scored'], 70)
        self.assertEqual(team_stats(h, 'C')['games'], 0)

    def test_features_before_result(self):
        import pandas as pd
        from features import Builder
        from unittest.mock import patch
        h = pd.DataFrame([dict(home_team='A', away_team='B', season='E2026', game_code=1, home_points=80, away_points=70, home_win=1, neutral=False, date=pd.Timestamp('2026-10-01'))])
        with patch('features.box_features', return_value={}):
            b = Builder()
            x = b.build(h)
        self.assertEqual(x.iloc[0].home_win5, .5)
        self.assertEqual(len(b.history['A']), 1)

if __name__=='__main__': unittest.main()
