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
