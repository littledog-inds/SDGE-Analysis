"""Reconcile an offline energy-observatory snapshot against the meter-based report.

Run from private/verify. No network, credentials or database driver needed.
The utility's 15-minute import and export channels remain authoritative.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

import model_window as mw
import observatory_ev
import observatory_solar
import observatory_telemetry
from export_observatory import RELATIVE

ZONE = ZoneInfo("America/Los_Angeles")
ARTIFACT = "observatory.json"


def check_meter(frame, rows):
    # Only the corroborating file combines November's repeated local quarters.
    # Keep both observations, in original order, for dispatch and billing.
    expected = defaultdict(lambda: [0, 0])
    for t, a, b in zip(frame.dt, frame.Consumption, frame.Generation):
        for channel, kwh in enumerate((a, b)):
            expected[t][channel] += round(kwh * 1000)
    if len(rows) != len(expected):
        raise ValueError("meter coverage differs")
    for r in rows:
        stamp = datetime.fromisoformat(r["ts"])
        values = [r["import_wh"], r["export_wh"]]
        if (any(type(x) not in (int, float) or x < 0 for x in values)
                or expected.pop(stamp, None) != values):
            raise ValueError("meter channels or timestamp differ")
    return {"intervals": len(frame), "matched_local_slots": len(rows),
            "combined_intervals": len(frame) - len(rows)}


def solar_intervals(rows):
    """Count by evidence source, without filling gaps or inferring hourly shape."""
    groups = {"sense": [], "worked-out": []}
    seen = set()
    for row in rows:
        t = datetime.fromisoformat(row["ts"])
        wh = row["wh"]
        if (t.tzinfo is None or t.astimezone(ZONE).utcoffset() != t.utcoffset()
                or not mw.START <= t.date() <= mw.END or t.minute % 15 or t.second
                or t.microsecond or t in seen or row["source"] not in groups
                or type(wh) is not int or wh < 0):
            raise ValueError("invalid solar quarter or source")
        seen.add(t.astimezone(timezone.utc))
        groups[row["source"]].append((t.date(), wh))
    if not rows:
        raise ValueError("no supplemental solar intervals")
    return {source: {"intervals": len(items), "dates": len({d for d, _ in items}),
                     "kwh": sum(wh for _, wh in items) / 1000}
            for source, items in groups.items()}


def build(raw, frame, data, verify):
    snap = json.loads(raw)
    if (type(snap["version"]) is not int or snap["version"] != 1
            or (snap["start"], snap["end"]) != (mw.START_ISO, mw.END_ISO)
            or not re.fullmatch("[a-f0-9]{40}", snap["revision"])):
        raise ValueError("snapshot schema, revision or model year differs")
    meter = check_meter(frame, snap["meter"])
    quarters = solar_intervals(snap["quarters"])
    ev = observatory_ev.reconcile(frame, snap["charges"])
    base = ev["scenarios"]["all"]
    behavior = json.loads((data / "behavior_rebuild.json").read_text())
    dispatch = json.loads((data / "battery_dispatch_policies.json").read_text())
    mid = dispatch["post_behavior"]["mid"]
    if (base["saved_usd"] != behavior["scenarios"]["a"]["saved"]
            or ev["detector_sessions"] != behavior["detection"]["sessions"]
            or round(base["battery_marginal_usd"]) != mid["battery_marginal"]
            or round(base["combined_usd"]) != mid["combined_save"]):
        raise ValueError("EV or storage baseline disagrees with the model")
    solar = observatory_solar.reconcile(snap["solar"], data, verify)
    telemetry = observatory_telemetry.reconcile(snap["panels"], snap["voltage"], data)
    return {"schema": 1, "window": {"start": mw.START_ISO, "end": mw.END_ISO},
            "source_revision": snap["revision"], "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
            "meter": meter, "ev": ev, "solar": solar, "solar_intervals": quarters, **telemetry}


def main():
    import behavior_rebuild as br
    import lifetime_payback as lp

    root = lp._repo_root()
    verify = Path.cwd()
    data = root / "data"
    raw = (root / RELATIVE).read_bytes()
    result = build(raw, br.load(), data, verify)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=data, delete=False) as out:
        tmp = Path(out.name)
        out.write(payload)
    tmp.replace(data / ARTIFACT)
    print(f"Wrote {ARTIFACT}")


if __name__ == "__main__":
    main()
