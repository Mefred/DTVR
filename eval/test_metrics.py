import unittest
import random
from blind import schedule
from common import ENGINES, SPEC, trials
import numpy as np
from metrics import calibrate, compare


class Metrics(unittest.TestCase):
    def test_blind_design(self):
        blocks = schedule(random.Random(13))
        for block in blocks:
            self.assertEqual({x[2] for x in block}, set(SPEC["trials"]))
            self.assertEqual({x[3] for x in block}, set(ENGINES))
        self.assertCountEqual([x for block in blocks for x in block],
                              [(s, t, p, e) for s, t, p, _ in trials() for e in ENGINES])

    def test_m4_balanced_blocks(self):
        engines = (*ENGINES, "phonetic")
        blocks = schedule(random.Random(4), engines)
        self.assertEqual(len(blocks), 16)
        for block in blocks:
            self.assertEqual(len({x[3] for x in block}), 3)
            self.assertEqual(len({x[0] for x in block}), 3)
            self.assertEqual(len({x[2] for x in block}), 3)
        self.assertCountEqual([x for block in blocks for x in block],
                              [(s, t, p, e) for s, t, p, _ in trials() for e in engines])

    def test_paired_signal(self):
        t = np.arange(16000)/16000
        x = np.sin(2*np.pi*(140*t+50*t*t))
        match = compare(x, x)
        self.assertAlmostEqual(match["f0_corr"], 1)
        self.assertAlmostEqual(match["voiced_recall"], 1)
        self.assertEqual(match["rhythm_ms"], 0)
        delayed = compare(x, np.r_[np.zeros(1600), x])
        self.assertAlmostEqual(delayed["rhythm_ms"], 100)
        self.assertEqual(delayed["duration_ms"], 100)

    def test_calibration(self):
        cal = calibrate([.7,.9], [.5,.2])
        self.assertAlmostEqual(cal["threshold"], .6)
        self.assertEqual(cal["far"]+cal["frr"], 0)
        self.assertEqual(calibrate([.5], [.5])["far"], 0)

    def test_unvoiced(self):
        noise = np.random.default_rng(7).normal(size=16000)
        self.assertIsNone(compare(noise, noise)["f0_corr"])


if __name__ == "__main__":
    unittest.main()
