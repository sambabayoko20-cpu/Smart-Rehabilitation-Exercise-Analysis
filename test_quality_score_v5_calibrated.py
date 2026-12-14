"""QS6-C: deterministic unit tests for the calibrated score."""
import unittest
from dataclasses import FrozenInstanceError
from quality_score_v5_calibrated import calculate_quality_score as score, ScoreConfig, SCORE_VERSION

class QualityScoreTests(unittest.TestCase):
    def test_demo(self):
        self.assertEqual(score(174,2.3,1), dict(amplitude_score=9.6,duration_score=45.0,tracking_score=45.0,total_score=99.6,movement_quality_score=99.27,tracking_validity_percent=100.0,score_version=SCORE_VERSION))
    def test_angle_boundaries(self):
        for angle,expected in [(165,6),(170,8),(175,10),(180,10)]:
            with self.subTest(angle=angle): self.assertEqual(score(angle,3,1)['amplitude_score'],expected)
    def test_duration_boundaries(self):
        for t,expected in [(.1,0),(.5,0),(1.5,25.71),(2.25,45),(2.5,45),(3,45),(4,45),(5,30),(7,0),(8,0)]:
            with self.subTest(t=t): self.assertEqual(score(175,t,1)['duration_score'],expected)
    def test_tracking_boundaries(self):
        for r in [0,.5,1]: self.assertEqual(score(175,3,r)['tracking_score'],45*r)
    def test_mqs_independence(self):
        a,b=score(174,2.3,1),score(174,2.3,.7)
        self.assertEqual(a['movement_quality_score'],b['movement_quality_score'])
        self.assertAlmostEqual(a['total_score']-b['total_score'],13.5)
    def test_invalid_angles(self):
        for a in [-1,164.999,180.001]: self.assertIsNone(score(a,3,1))
    def test_invalid_duration(self):
        for t in [-1,0]: self.assertIsNone(score(175,t,1))
    def test_invalid_tracking(self):
        for r in [-.001,1.001]: self.assertIsNone(score(175,3,r))
    def test_missing_nonfinite(self):
        for i in range(3):
            for bad in [None,float('nan'),float('inf'),-float('inf')]:
                args=[175,3,1]; args[i]=bad
                with self.subTest(i=i,bad=bad): self.assertIsNone(score(*args))
    def test_custom_config(self):
        c=ScoreConfig(angle_low=145,angle_target=180,duration_ideal_start=2,duration_ideal_end=3)
        self.assertEqual(score(166,2,1,c)['amplitude_score'],6)
        self.assertEqual(score(166,2,1,c)['duration_score'],45)
        self.assertEqual(score(166,2,1)['duration_score'],38.57)
    def test_invalid_config(self):
        for kwargs in [dict(angle_low=-1),dict(angle_low=175),dict(angle_target=181),dict(duration_low=-1),dict(duration_low=2.5),dict(duration_ideal_end=2),dict(duration_high=4),dict(angle_target=float('nan'))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): ScoreConfig(**kwargs)
    def test_immutable_config(self):
        c=ScoreConfig()
        with self.assertRaises(FrozenInstanceError): c.angle_target=180
    def test_score_bounds(self):
        for a in range(165,181):
            for t in [.1,.5,1,2,2.5,3,4,5,7,10]:
                for r in [0,.25,.5,.75,1]:
                    s=score(a,t,r)
                    for k in ['total_score','movement_quality_score','tracking_validity_percent']: self.assertTrue(0<=s[k]<=100)
                    self.assertAlmostEqual(s['total_score'],s['amplitude_score']+s['duration_score']+s['tracking_score'],delta=.02)
    def test_maximum(self):
        s=score(175,3,1)
        self.assertEqual(s['total_score'],100)
        self.assertEqual(s['movement_quality_score'],100)

if __name__=='__main__': unittest.main(verbosity=2)
