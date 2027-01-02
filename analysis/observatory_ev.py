"""Compare whole-meter EV detection with independent charge windows.

The input list already nets out charges recorded by both the vehicle and the
charger. The list supplies timing evidence only. Its kWh never replace or add
to meter readings. "battery" marks any vehicle-side energy without a wall
reading. Sessions can split or merge, so unmatched counts use time overlap,
not a one-to-one pairing. Wall-clock evidence cannot distinguish the two
copies of an interval when clocks go back.

A timing test allows the entire detected quarter-hour if any part intersects
a charge window. In all cases destination occupancy remains the detector's
estimate, including unmatched super-off-peak charging. The records alone
cannot establish extra occupancy or availability during a particular quarter.
"""
import datetime as dt
import math

import numpy as np

QUARTER = dt.timedelta(minutes=15)
SOURCES = ("list", "charger", "battery")


def _records(d, charges):
    """Read clipped local time spans. Refuse duplicate records across sources."""
    first, stop = d.dt.iloc[0], d.dt.iloc[-1] + QUARTER
    seen = set()
    for row in charges:
        try:
            start, end = (dt.datetime.fromisoformat(row[key]) for key in ("start", "end"))
            energy, source = row["kwh"], row["source"]
        except (KeyError, TypeError, ValueError):
            raise ValueError("invalid EV charge fields") from None
        if (start.tzinfo or end.tzinfo or not first <= start < end <= stop
                or source not in SOURCES or type(energy) not in (int, float)
                or not math.isfinite(energy) or energy <= 0 or (start, end) in seen):
            raise ValueError("invalid or duplicate EV charge")
        seen.add((start, end))
        yield start, end, energy, source


def _overlap(d, records, ev, sessions, margin):
    """Union half-open intervals; a quarter that ends at the start does not count."""
    times = d.dt.to_numpy()
    match = np.zeros(len(d), dtype=bool)
    missed = []
    for start, end, kwh, _ in records:
        a = times.searchsorted(np.datetime64(start - margin - QUARTER), side="right")
        b = times.searchsorted(np.datetime64(end + margin), side="left")
        match[a:b] = True
        if not ev[a:b].any():
            missed.append(kwh)
    return match, {
        "unmatched_records": len(missed),
        "unmatched_recorded_kwh": round(math.fsum(missed), 2),
        "unmatched_sessions": sum(1 for i, j, _ in sessions if not match[i:j + 1].any()),
        "unmatched_detector_kwh": round(float(ev[~match].sum()), 2),
        "unmatched_movable_kwh": round(float(ev[~match & (d.p.to_numpy() != "sop")].sum()), 2),
    }


def reconcile(d, charges):
    """Rebill each shift and its own single Powerwall 3 run. Return aggregates only."""
    # The dispatch modules read the household at import time.
    import behavior_rebuild as br
    import battery_dispatch_policies as bd

    if not charges or not br.EV_ANALYSIS:
        raise ValueError("the EV comparison needs an EV and home charge records")
    records = list(_records(d, charges))
    ev, sessions = br.detect_sessions(d)
    imp, exp = d.Consumption.to_numpy(), d.Generation.to_numpy()
    base = bd.billed(d, imp, exp)
    sop_idx, sop_ts = br.build_sop_index(d)
    scenarios = {}
    for name, margin in (("all", None), ("strict", dt.timedelta(0)), ("plus_15m", QUARTER)):
        eligible, stats = ev, {}
        if margin is not None:
            match, stats = _overlap(d, records, ev, sessions, margin)
            # Only on/off-peak energy may move. Preserve all destination occupancy.
            match[sop_idx] = True
            eligible = np.where(match, ev, 0.)
        shifted, moved = br.shift_ev(d, eligible, sessions, [True] * len(sessions), sop_idx, sop_ts)
        imports, exports, _ = br.physical_channels(imp, exp, shifted)
        after = bd.billed(d, imports, exports)
        i, e, _, _ = bd.run_batt(d, imports, exports, br.BATT_KWH, bd.PUBLISHED_POLICY,
                                 power_kw=br.BATT_KW, charge_kw=bd.CHARGE_KW)
        with_battery = bd.billed(d, i, e)
        scenarios[name] = dict(stats, moved_kwh=round(float(moved), 2),
                               saved_usd=round(float(base - after), 2),
                               battery_marginal_usd=round(float(after - with_battery), 2),
                               combined_usd=round(float(base - with_battery), 2))
    by_source = {}
    for source in SOURCES:
        values = [k for _, _, k, label in records if label == source]
        by_source[source] = {"sessions": len(values), "kwh": round(math.fsum(values), 2)}
    return {
        "detector_sessions": len(sessions), "detector_kwh": round(float(ev.sum()), 2),
        "recorded_sessions": len(records),
        "recorded_kwh": round(math.fsum(k for _, _, k, _ in records), 2),
        "by_source": by_source, "policy": bd.PUBLISHED_POLICY, "scenarios": scenarios,
    }
