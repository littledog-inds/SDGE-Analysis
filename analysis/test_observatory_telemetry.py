"""Synthetic checks. No household files or credentials required."""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import model_window as mw
import observatory_telemetry as obs


def panels(day, *values):
    return [{"day": day.isoformat(), "panel": i, "wh": wh}
            for i, wh in enumerate(values, 1)]


def line(ts, volts, source="gateway"):
    return {"ts": ts, "volts": volts, "source": source}


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.day = mw.fall_back_day()
        self.prior = {
            "study": {"first_local_date": self.day.isoformat(),
                      "last_local_date": self.day.isoformat()},
            "measurement_chain": {"ambiguous_mirror_deployment_date": self.day.isoformat()},
            "coverage": {"combined_voltage": {"daily": [{"date": self.day.isoformat(),
                                                         "occupied_slots": 1}]}},
        }
        self.lines = [
            line(f"{self.day}T01:00:00-07:00", 228),
            line(f"{self.day}T01:00:00-08:00", 252),
            line(f"{self.day}T01:05:00-08:00", 300, "mirror"),
            line(f"{mw.END}T18:00:00-08:00", 227, "mirror"),
            line(f"{mw.END}T18:05:00-08:00", 253),
        ]

    def test_peer_screen_excludes_self_and_partial_days(self):
        rows = (panels(mw.START, 70, 100, 100) + panels(mw.END, 100, 100, 100)
                + panels(self.day, 0, 0, 0) + panels(self.day - dt.timedelta(days=1), 1, 2))
        result = obs._panels(rows, 3)
        self.assertEqual(result["comparison_days"], 2)
        self.assertEqual(result["missing_days"], mw.DAYS - 4)
        self.assertEqual(result["partial_days"], 1)
        self.assertEqual(result["complete_days"], 3)
        self.assertEqual(result["lowest_median_peer_pct"], 85)
        self.assertEqual(result["highest_median_peer_pct"], 108.82)
        self.assertEqual(result["panels_median_below_90pct"], 1)

    def test_reject_bad_panel_inputs(self):
        good = panels(mw.END, 0, 2, 2)
        self.assertEqual(obs._panels(good, 3)["lowest_median_peer_pct"], 0)
        for rows in ([], good + good[:1], panels(mw.END, -1, 2, 2),
                     panels(mw.END_EXCLUSIVE, 0, 2, 2), panels(mw.START, 0, 2, 2, 2)):
            with self.assertRaises(ValueError):
                obs._panels(rows, 3)
        with self.assertRaises(ValueError):
            obs._panels(good, 2)

    def test_voltage_repeat_hour_and_mirror_exclusion(self):
        v = obs._voltage(self.lines, self.prior)
        self.assertEqual(v["possible_slots"], (mw.days_in_window(self.day, mw.END) * 24 + 1) * 12)
        self.assertEqual(v["samples"], 4)
        self.assertEqual(v["excluded_mirror_samples"], 1)
        self.assertEqual(v["mirror_samples"], 1)
        self.assertEqual(v["median_v"], 240)
        self.assertEqual(v["outside_samples"], 2)
        self.assertEqual(v["shared_days"], 1)
        self.assertEqual(v["line_days"], 2)
        self.assertEqual(v["days_after_prior_window"], 1)

    def test_reject_bad_voltage_inputs(self):
        one = self.lines[0]
        for rows in ([], [one, line(f"{self.day}T08:00:00Z", 230)], [dict(one, volts=float("nan"))],
                     [dict(one, source="other")], [line(f"{self.day}T09:01:00Z", 240)],
                     [line(f"{self.day}T09:00:00", 240)]):
            with self.assertRaises(ValueError):
                obs._voltage(rows, self.prior)

    def test_output_is_aggregate_and_order_independent(self):
        rows = panels(mw.END, 5, 6, 7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "service_voltage.json").write_text(json.dumps(self.prior))
            (path / "marginal_capacity_value.json").write_text('{"array":{"module_count":3}}')
            first = json.dumps(obs.reconcile(rows, self.lines, path), allow_nan=False)
            self.assertNotIn(self.lines[0]["ts"], first)
            self.assertEqual(first, json.dumps(obs.reconcile(rows[::-1], self.lines[::-1], path)))


if __name__ == "__main__":
    unittest.main()
