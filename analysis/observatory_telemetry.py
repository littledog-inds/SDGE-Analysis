"""Panel yields and line voltage from the private energy-observatory snapshot.

Use the roof inventory and voltage study already published with this model.
No panel number, daily yield, or sample timestamp goes into the result.
"""
import datetime as dt
import json
import math
from statistics import median

import pandas as pd

import model_window as mw
import service_voltage as sv


def _panels(rows, count):
    """Compare each panel with the other panels on complete, productive days."""
    if type(count) is not int or count < 3:
        raise ValueError("panel comparison needs at least three modules")
    days = {}
    for row in rows:
        day = dt.date.fromisoformat(row["day"])
        panel, wh = row["panel"], row["wh"]
        if not mw.START <= day <= mw.END or type(panel) is not int or not 1 <= panel <= count:
            raise ValueError("panel record outside the model window or roof inventory")
        values = days.setdefault(day, {})
        if panel in values or type(wh) is not int or wh < 0:
            raise ValueError("duplicate panel day or invalid energy")
        values[panel] = wh

    ratios = [[] for _ in range(count)]
    complete = 0
    for values in days.values():
        if len(values) != count:
            continue
        complete += 1
        peers = {i: median(w for j, w in values.items() if j != i) for i in values}
        if min(peers.values()) <= 0:
            continue
        for i, wh in values.items():
            ratios[i - 1].append(wh / peers[i])
    if not ratios[0]:
        raise ValueError("no complete days with positive peer medians")
    typical = [median(series) for series in ratios]
    return {
        "panel_count": count, "panel_days": len(rows),
        "missing_days": mw.DAYS - len(days), "partial_days": len(days) - complete,
        "complete_days": complete, "comparison_days": len(ratios[0]),
        "lowest_median_peer_pct": round(100 * min(typical), 2),
        "highest_median_peer_pct": round(100 * max(typical), 2),
        "panels_median_below_90pct": sum(r < .9 for r in typical),
        "basis": ("Each panel's median daily yield as a percentage of the same-day median "
                  "of the other panels. Only complete days with positive peer medians count. "
                  "Daily energy alone cannot establish a fault, shading or inverter clipping."),
    }


def _voltage(rows, prior):
    """Compare dates with line samples to the original complete-channel dates."""
    study = prior["study"]
    first = dt.date.fromisoformat(study["first_local_date"])
    last = dt.date.fromisoformat(study["last_local_date"])
    if not mw.START <= first <= last <= mw.END:
        raise ValueError("the original voltage window must fit the model year")
    # Preserve the study's whole-day exclusion when mirror channel meanings changed.
    change = prior["measurement_chain"]["ambiguous_mirror_deployment_date"].split(";")[0]
    ambiguous = dt.date.fromisoformat(change)
    stamps = pd.DatetimeIndex([sv.aware_timestamp(row["ts"]) for row in rows], tz="UTC")
    if stamps.has_duplicates or not stamps.equals(stamps.floor("5min")):
        raise ValueError("duplicate or off-grid voltage sample")
    kept, excluded = [], 0
    low, high = sv.BOUNDS["line_v"]
    for row, stamp, day in zip(rows, stamps, stamps.tz_convert(sv.TZ).date):
        source, value = row["source"], row["volts"]
        if source not in ("mirror", "gateway") or not first <= day <= mw.END:
            raise ValueError("invalid voltage source or date")
        if source == "mirror" and day == ambiguous:
            excluded += 1
            continue
        if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError("invalid line voltage")
        kept.append((stamp, value, source))
    if not kept:
        raise ValueError("no usable line voltage samples")
    frame = pd.DataFrame(sorted(kept), columns=["ts", "line_v", "source"])
    start = pd.Timestamp(first, tz=sv.TZ)
    end = pd.Timestamp(mw.END_EXCLUSIVE, tz=sv.TZ)
    coverage = sv.coverage(frame, start, end, 300, ["line_v"])
    stats = sv.voltage_summary(frame, end)["line_v"]
    dates = set(frame.ts.dt.tz_convert(sv.TZ).dt.date)
    earlier = {dt.date.fromisoformat(r["date"]) for r in prior["coverage"]["combined_voltage"]["daily"]
               if r["occupied_slots"]}
    return {
        "first_local_date": first.isoformat(), "last_local_date": mw.END_ISO,
        "prior_complete_channel_days": len(earlier), "shared_days": len(dates & earlier),
        "line_days": len(dates), "days_after_prior_window": sum(day > last for day in dates),
        "excluded_mirror_samples": excluded, "mirror_samples": int((frame.source == "mirror").sum()),
        "samples": stats["samples"], "possible_slots": coverage["possible_slots"],
        "coverage_pct": round(coverage["coverage_pct"], 2),
        "min_v": round(stats["min"], 2), "median_v": round(stats["p50"], 2),
        "max_v": round(stats["max"], 2), "range_a_v": stats["range_a_v"],
        "outside_samples": stats["range_a_outside_samples"],
        "basis": ("Line voltage only. Gateway and mirror share a sensor. Filtered five-minute "
                  "samples cannot establish sustained voltage, compliance or solar losses."),
    }


def reconcile(panels, voltage, data_dir):
    inventory = json.loads((data_dir / "marginal_capacity_value.json").read_text())
    prior = json.loads((data_dir / "service_voltage.json").read_text())
    return {"panels": _panels(panels, inventory["array"]["module_count"]),
            "voltage": _voltage(voltage, prior)}
