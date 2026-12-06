import unittest
import numpy as np
from experiment import ROOT, read_json
from run import rastrigin, simulate


class RastriginTests(unittest.TestCase):
    def test_reference_values(self):
        self.assertEqual(rastrigin(np.zeros(8)), 0)
        self.assertAlmostEqual(rastrigin(np.ones(8)), 8)
        self.assertAlmostEqual(rastrigin(np.array([.5])), 20.25)

    def test_evaluations_and_bounds(self):
        cfg = dict(read_json(ROOT/"config.json"), generations=4)
        for method in cfg["methods"]:
            result, history, solution = simulate(method, np.random.default_rng(42), cfg)
            self.assertEqual(result["evaluations"], 5*cfg["population"])
            self.assertTrue(np.all(np.abs(solution["x"]) <= cfg["bound"]))
            self.assertAlmostEqual(rastrigin(np.array(solution["x"])), result["score"])
            self.assertTrue(np.all(np.diff([r["score"] for r in history]) <= 0))
