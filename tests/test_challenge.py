import json
import unittest
import numpy as np
from numpy.testing import assert_allclose

from lab.challenge import drift_challenge, paired_evidence
from lab.neural_control import D, GAIN, SCALE, Observer
from lab.physics import ROOT, load_source


class ChallengeTests(unittest.TestCase):
    def test_shock_release_and_causal_commands(self):
        base = load_source()
        events = []
        result = drift_challenge(base, 17, 427, Observer(base),
                                 lambda kind, row: events.append((kind, row["cycle"])))
        self.assertEqual(events, [("challenge_cycle", k) for k in range(1, 15)])
        previous = np.zeros(3)
        for r in result["rows"]:
            delta = np.array(result["step_rad_s"]) if 4 <= r["cycle"] <= 10 else np.zeros(3)
            assert_allclose(r["drift"], delta)
            assert_allclose(r["observed"], delta + previous, atol=1e-9)
            assert_allclose(r["command"], np.clip(previous - GAIN*np.array(r["estimate"]), -SCALE, SCALE))
            for drift, key in [(delta, "off_rmse"), (delta+previous, "before_rmse"),
                              (delta+r["command"], "post_rmse")]:
                self.assertAlmostEqual(np.sqrt(np.mean((drift @ D)**2)), r[key])
            previous = np.array(r["command"])

    def test_seed_intervals_and_reference(self):
        v = json.loads((ROOT/"results/phase3/demo/dashboard.json").read_text())
        n = v["neural"]
        self.assertEqual(paired_evidence(n["benchmark"]), n["paired_evidence"])
        for mode, row in n["paired_evidence"].items():
            baseline = n["benchmark"]["open_rms"] if mode == "Feedback off" else n["benchmark"]["aggregate"][mode]["rms"]
            self.assertAlmostEqual(row["gain"], 100*(1-n["benchmark"]["aggregate"]["Direct neural"]["rms"]/baseline))
        self.assertEqual(n["paired_evidence"]["Direct raw"]["wins"], 9)
        self.assertLess(n["paired_evidence"]["Direct random"]["ci"][0], 0)
        refreshed = drift_challenge(load_source(),42,1000,Observer(load_source()))["rows"]
        for fresh, saved in zip(refreshed, v["challenge"]["rows"], strict=True):
            for key in fresh:
                assert_allclose(fresh[key], saved[key], atol=1e-7)
