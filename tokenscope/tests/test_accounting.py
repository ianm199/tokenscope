"""An observer can credit only independently observed exclusive device time."""

import itertools
import unittest

from scripts.accounting_trial import Interval, run, unaccounted


class AccountingTests(unittest.TestCase):
    def test_receipts_alone_receive_no_credit(self):
        self.assertEqual(unaccounted("A", 0, 10, [], {"req"}), 10)

    def test_interval_union(self):
        spans = [
            Interval("A", 1, 5, "x"),
            Interval("A", 4, 9, "y"),
            Interval("B", 0, 12, "x"),
            Interval("A", -2, 2, "x"),
            Interval("A", 9, 11, "unknown"),
            Interval("A", 1, 5, "x"),
        ]
        for perm in itertools.permutations(spans):
            self.assertEqual(unaccounted("A", 0, 10, perm, {"x", "y"}), 1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            unaccounted("A", 0, 10, [Interval("A", 5, 5, "x")], {"x"})

    def test_synthetic(self):
        results = run()["estimates"]
        self.assertEqual(results["capacity_only"], results["receipts_only"])
        for result in results.values():
            self.assertEqual(result["coverage"], 1)
        self.assertLess(results["independent_intervals"]["mean_excess_ticks"], 5)
