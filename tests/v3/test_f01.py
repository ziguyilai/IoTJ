import json
import unittest
import numpy as np
from delivery.v3.f01_analysis import at_gate, interval
from delivery.v3.f01 import EXPECTED


class FormalGateTests(unittest.TestCase):
    def test_strict_gate_and_constant_difference(self):
        self.assertFalse(at_gate(-30.,-30.))
        self.assertFalse(at_gate(.010,.010))
        self.assertTrue(at_gate(-30.001,-30.))
        self.assertTrue(at_gate(.00999,.010))
        self.assertEqual(interval([-30.]*5),(-30.,-30.,-30.))

    def test_numpy_gate_serializes(self):
        checks=[at_gate(np.float64(-31.),-30.),at_gate(np.float64(.01),.01)]
        self.assertEqual(json.loads(json.dumps(dict(passed=sum(checks)))), {'passed':1})

    def test_approved_design(self):
        self.assertEqual((EXPECTED['minimum_saved_queries'],
                          EXPECTED['maximum_wait_increase_s_per_round'],
                          EXPECTED['history_repetitions_per_scenario'],EXPECTED['seed']),
                         (30,.010,250,28122028))
