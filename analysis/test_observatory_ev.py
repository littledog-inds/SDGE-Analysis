"""Synthetic checks for the energy-observatory timing comparison."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import household
with patch.object(household, "_cache", {"household": {"has_ev": True}, "charger": {"kw": 11.5}}):
    import behavior_rebuild as br
    import battery_dispatch_policies as bd
    import observatory_ev as oe


def charge(start, end, kwh=3, source="list"):
    return dict(start="2026-01-07T" + start, end="2026-01-07T" + end, kwh=kwh, source=source)


def frame():
    times = pd.date_range("2026-01-07", periods=192, freq="15min")
    d = pd.DataFrame({"dt": times, "Consumption": .25, "Generation": 0.0})
    d["p"] = [br.R.period_at(t) for t in times]
    d["hour"] = times.hour + times.minute / 60
    d["seas"], d["ym"] = "W", times.to_period("M")
    # 4 on-peak quarters; also 2 occupied super-off-peak quarters at midnight.
    d.loc[[68, 69, 70, 71, 96, 97], "Consumption"] += 2.5
    return d


class TestReconciliation(unittest.TestCase):
    def test_matches_by_time_and_charges_each_quarter_once(self):
        d = frame()
        before = d.copy()
        charges = [charge("17:15", "17:22"), charge("17:22", "17:30", 1, "charger"),
                   charge("10:00", "10:10", 2, "battery")]
        result = oe.reconcile(d, charges)
        self.assertEqual(result["recorded_kwh"], 6)
        self.assertEqual(result["detector_sessions"], 2)
        self.assertEqual(result["detector_kwh"], 15)
        self.assertEqual(result["by_source"]["charger"], {"sessions": 1, "kwh": 1})
        cases = result["scenarios"]
        strict = cases["strict"]
        self.assertEqual(strict["unmatched_records"], 1)
        self.assertEqual(strict["unmatched_recorded_kwh"], 2)
        self.assertEqual(strict["unmatched_sessions"], 1)
        self.assertEqual(strict["unmatched_detector_kwh"], 12.5)
        self.assertEqual(strict["unmatched_movable_kwh"], 7.5)
        self.assertEqual(strict["moved_kwh"], 2.5)
        self.assertEqual(cases["plus_15m"]["moved_kwh"], 7.5)
        self.assertEqual(cases["all"]["moved_kwh"], 10)
        pd.testing.assert_frame_equal(d, before)
        self.assertNotIn("2026", json.dumps(result, allow_nan=False))

    def test_match_excludes_touching_endpoint_and_keeps_unmatched_destination_load(self):
        d = frame()
        with patch.object(bd, "run_batt", wraps=bd.run_batt) as run:
            result = oe.reconcile(d, [charge("16:45", "17:00")])
        cases = result["scenarios"]
        self.assertEqual(cases["strict"]["moved_kwh"], 0)
        self.assertEqual(cases["strict"]["saved_usd"], 0)
        self.assertEqual(cases["plus_15m"]["moved_kwh"], 2.5)
        self.assertEqual(run.call_count, 3)
        imp, exp = d.Consumption.to_numpy(), d.Generation.to_numpy()
        free, gen, _, _, _ = bd.free_fix_channels(d, imp, exp)
        pre = bd.billed(d, free, gen)
        post = bd.billed(d, *bd.run_batt(d, free, gen, br.BATT_KWH, bd.PUBLISHED_POLICY,
                                          charge_kw=bd.CHARGE_KW)[:2])
        self.assertEqual(cases["all"]["battery_marginal_usd"], round(pre - post, 2))
        self.assertEqual(cases["all"]["combined_usd"], round(bd.billed(d, imp, exp) - post, 2))
        for call in run.call_args_list:
            added = call.args[1] - imp
            self.assertTrue(np.all(added[96:98] <= br.CAP_KWH - 2.5 + 1e-9))
            self.assertAlmostEqual(added.sum(), 0)

    def test_rejects_invalid_records(self):
        d = frame()
        one = charge("17:00", "17:10")
        for bad in ([], [{}], [one, one], [charge("17:10", "17:00")],
                    [dict(one, source="other")], [dict(one, kwh=float("nan"))],
                    [dict(one, kwh=-1)], [dict(one, start="2020-01-01T00:00:00")]):
            with self.assertRaises(ValueError):
                oe.reconcile(d, bad)


if __name__ == "__main__":
    unittest.main()
