"""Offline checks for the energy-observatory boundary."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import pandas as pd

import export_observatory as export
import model_window as mw
import observatory as study


class SnapshotTests(unittest.TestCase):
    def test_combine_only_for_meter_check(self):
        t = dt.datetime.combine(mw.fall_back_day(), dt.time(1))
        data = pd.DataFrame({"dt": [t, t], "Consumption": [.3, .4], "Generation": [.1, .2]})
        row = dict(ts=t.isoformat(), import_wh=700, export_wh=300)
        self.assertEqual(study.check_meter(data, [row])["combined_intervals"], 1)
        self.assertEqual(len(data), 2)
        for wrong in ([], [row, row], [dict(row, import_wh=800, export_wh=400)]):
            with self.assertRaises(ValueError):
                study.check_meter(data, wrong)

    def test_solar_sources_and_repeated_hour(self):
        t = dt.datetime.combine(mw.fall_back_day(), dt.time(1), study.ZONE)
        first = dict(ts=t.isoformat(), wh=10, source="sense")
        second = dict(ts=t.replace(fold=1).isoformat(), wh=100, source="worked-out")
        got = study.solar_intervals([first, second])
        self.assertEqual(got["sense"]["kwh"], .01)
        self.assertEqual(got["worked-out"]["intervals"], 1)
        for wrong in ([], [first, first], [dict(first, wh=-1)], [dict(first, source="unknown")],
                      [dict(first, ts=t.replace(tzinfo=None).isoformat())]):
            with self.assertRaises(ValueError):
                study.solar_intervals(wrong)

    def test_schema_and_window(self):
        base = dict(version=1, start=mw.START_ISO, end=mw.END_ISO, revision="a"*40)
        for changes in ({"version": True}, {"version": 2}, {"revision": "unknown"},
                        {"start": mw.END_ISO}):
            with self.assertRaises(ValueError):
                study.build(json.dumps(dict(base, **changes)).encode(), None, None, None)

    def test_report_matches_aggregate(self):
        root = Path(__file__).resolve().parents[1]
        page = (root / "index.html").read_text()
        block = page.split('<h3 id="observatory">')[1].split('<h3>The EV fleet')[0]
        result = json.loads((root / "data" / study.ARTIFACT).read_text())
        ev, solar = result["ev"], result["solar"]
        panels, voltage = result["panels"], result["voltage"]
        strict = ev["scenarios"]["strict"]
        self.assertEqual(strict["unmatched_sessions"], 0)
        for name, label in (("all", "All eligible meter detections"),
                            ("strict", "Recorded times only"),
                            ("plus_15m", "Recorded times ±15 minutes")):
            row = ev["scenarios"][name]
            cells = [f'{row["moved_kwh"]:,.0f} kWh']
            cells.extend(f"${row[key]:,.0f}" for key in
                         ("saved_usd", "battery_marginal_usd", "combined_usd"))
            self.assertIn(f'<th scope="row">{label}</th>' +
                          "".join(f"<td>{value}</td>" for value in cells), block)
            if name != "all":
                self.assertIn(f'<b>{cells[1]}/yr</b>', page.split('<h2 id="s7">')[0])
        self.assertTrue(solar["gross_recovery"]["every_case_reaches_gross_cost"])
        self.assertEqual(solar["gross_recovery"]["cases_compared"], 6)
        self.assertEqual(solar["model_year_corrections"], 2)
        for edge in ("earliest", "latest"):
            self.assertIn(solar["gross_recovery"]["crossing_date_" + edge][:4], block)
        for fact in (
            f'{ev["recorded_kwh"]:,.0f} kWh in {ev["recorded_sessions"]} home',
            f'{ev["detector_kwh"]:,.0f} kWh in {ev["detector_sessions"]} sessions',
            f'{strict["unmatched_records"]} records',
            f'{strict["unmatched_movable_kwh"]:,.0f} kWh',
            f'{solar["model_year_correction_kwh"]:.3f} kWh',
            f'${solar["published_cumulative_usd"]:,} to ${solar["corrected_cumulative_usd"]:,}',
            f'{panels["comparison_days"]} complete days',
            f'other {panels["panel_count"] - 1}',
            f'{panels["lowest_median_peer_pct"]:.1f}% to {panels["highest_median_peer_pct"]:.1f}%',
            f'{voltage["line_days"]} days', f'{voltage["days_after_prior_window"]} days',
            f'{voltage["samples"]:,} five-minute', f'{voltage["coverage_pct"]:.1f}%',
            f'{voltage["min_v"]} to {voltage["max_v"]} V',
        ):
            self.assertIn(fact, block)

    def test_export_is_private_and_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            with self.assertRaises(subprocess.CalledProcessError):
                export.freeze({}, root)
            (root / ".gitignore").write_text("private/\n")
            (root / "private").symlink_to(root)
            with self.assertRaises(ValueError):
                export.freeze({}, root)
            (root / "private").unlink()
            export.freeze({"version": 1}, root)
            path = root / export.RELATIVE
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                export.freeze({}, root)
            self.assertEqual(json.loads(path.read_text()), {"version": 1})


if __name__ == "__main__":
    unittest.main()
