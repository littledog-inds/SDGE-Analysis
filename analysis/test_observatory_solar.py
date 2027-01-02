"""Synthetic checks of the alternate production ledger. No private files needed."""
import csv
import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import model_window as MW
from observatory_solar import _history
import test_lifetime_payback as fixture


def reading(day, delta=0):
    return dict(day=str(day), raw_wh=30000, corrected_wh=30000 + delta,
                source="correction" if delta else "original")


class SolarLedger(unittest.TestCase):
    def test_rejects_bad_energy_and_labels(self):
        for bad in ({"raw_wh": True}, {"corrected_wh": -10}, {"raw_wh": 5.2},
                    {"source": "correction"}, {"corrected_wh": 20000}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _history([dict(reading(MW.END), **bad)], {MW.END.year: 1})

    def test_requires_distinct_consecutive_days_through_end(self):
        def check(*offsets):
            return _history([reading(MW.END - dt.timedelta(days=i)) for i in offsets],
                            {MW.END.year: 2})
        check(1, 0)
        for offsets in ((0,), (0, 0), (1, 2), (0, 2), (-1, 0)):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                check(*offsets)

    def test_reprice(self):
        # Reuse the synthetic household and meter year from the payback suite.
        # Write independent raw daily Wh, with a reduction outside the model
        # window and an increase on the last day. The original annual totals
        # also differ, so source differences cannot pass as correction kWh.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, _ = fixture._run_script(root, fixture._shape)
            shutil.copy(Path(__file__).with_name("observatory_solar.py"), root)
            with next((root / "data").glob("pvoutput_yearly_*.csv")).open() as fh:
                prior_days = sum(int(row["days"]) for row in csv.DictReader(fh))
            first = dt.date(MW.END.year, 1, 1) - dt.timedelta(days=prior_days)
            rows = [reading(first + dt.timedelta(days=i)) for i in range((MW.END - first).days + 1)]
            rows[0] = reading(first, -1000)
            rows[-1] = reading(MW.END, 2000)
            run = subprocess.run([sys.executable, "-c", """
import json, sys
from pathlib import Path
from observatory_solar import reconcile
print(json.dumps(reconcile(json.load(sys.stdin), Path('data'), Path('.')), allow_nan=False))
"""], input=json.dumps(rows), text=True, cwd=root, capture_output=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr[-500:])
            result = json.loads(run.stdout)
            self.assertEqual(result["published_cumulative_usd"], baseline["years"][-1]["cumulative_usd"])
            self.assertEqual(result["model_year_corrections"], 1)
            self.assertEqual(result["model_year_correction_kwh"], 2)
            self.assertEqual(result["years"][0]["correction_kwh"], -1)
            self.assertEqual(result["years"][-1]["corrected_kwh"], fixture.DAYS_2026 * 30 + 2)
            self.assertEqual(result["gross_recovery"]["cases_compared"], 6)
            self.assertLess(result["modeled_net_itc_date"], result["modeled_gross_date"])


if __name__ == "__main__":
    unittest.main()
