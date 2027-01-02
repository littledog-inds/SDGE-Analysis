"""Value the observatory's solar record under the report's existing assumptions.

The reading before a correction is the observatory's own. Its historical totals
can differ from the report even before corrections. Keep all three ledgers.
Only aggregate production and modeled crossings leave this module.
"""
import csv
import datetime as dt
import json
from collections import Counter

import model_window as MW


def _history(rows, expected_days):
    """Check a complete run of observed dates, including the partial first year."""
    raw, corrected = {}, {}
    for row in rows:
        day = dt.date.fromisoformat(row["day"])
        before, after = row["raw_wh"], row["corrected_wh"]
        if any(type(value) is not int or value < 0 for value in (before, after)):
            raise ValueError("Solar energy must be nonnegative whole Wh")
        if row["source"] != ("original" if before == after else "correction"):
            raise ValueError("Solar correction label disagrees with the energy change")
        if day in raw:
            raise ValueError("Duplicate observatory solar date")
        raw[day], corrected[day] = before, after
    if (Counter(day.year for day in raw) != expected_days or not raw
            or max(raw) != MW.END or (MW.END - min(raw)).days + 1 != len(raw)):
        raise ValueError("Solar dates do not cover the expected production history")
    return raw, corrected


def reconcile(solar, data_dir, verify_dir):
    """Reprice corrected daily Wh without changing the household's billed energy."""
    import lifetime_payback as lp  # Requires a staged household, even at import.

    published = json.loads((data_dir / "lifetime_payback.json").read_text())
    daily = lp.load_dated_production(data_dir / lp.DATED_PRODUCTION)
    baseline = lp.merge_dated_production(
        daily, lp.load_dated_production(data_dir / lp.PARTIAL_DATED_PRODUCTION))
    production = lp.production_table(data_dir, MW.END, baseline)
    with (data_dir / lp.YEARLY_PRODUCTION).open(newline="") as fh:
        days = {int(r["year"]): int(r["days"]) for r in csv.DictReader(fh)}
    days[MW.END.year] = MW.END.timetuple().tm_yday
    raw, fixed = _history(solar, days)
    window = [MW.START + dt.timedelta(days=i) for i in range(MW.DAYS)]
    if any(day not in daily or day not in raw for day in window):
        raise ValueError("Incomplete daily solar overlap in the model year")

    old, new, _, _, alternate = lp.derive_blended(
        verify_dir / "usage.csv", verify_dir / "samB.csv", verify_dir / "samA.csv")
    year, through = MW.END.year, MW.END_ISO
    original, _ = lp.cumulative_table(old, new, year, through, baseline, prod=production)
    if original != published["years"] or published["data_through"] != through:
        raise ValueError("Solar comparison cannot reproduce the published annual values")

    # Match lifetime_payback's whole-kWh table. Its daily pricing still uses
    # every unrounded day where the record covers the year from January 1.
    dated = {day: wh / 1000 for day, wh in sorted(fixed.items())}
    annual, comparison = {}, []
    for y, published_kwh in sorted(production.items()):
        before = sum(wh for day, wh in raw.items() if day.year == y)
        after = sum(wh for day, wh in fixed.items() if day.year == y)
        annual[y] = round(after / 1000)
        comparison.append(dict(year=y, published_kwh=published_kwh,
                               raw_kwh=round(before / 1000), corrected_kwh=annual[y],
                               delta_kwh=annual[y] - published_kwh,
                               correction_kwh=(after - before) / 1000))
    years, crossings = lp.cumulative_table(old, new, year, through, dated, prod=annual)

    audit = json.loads((data_dir / lp.AUDIT_SUMMARY).read_text())
    cases, margins = {}, {}
    for name, value, midday in (("main", old, True),
                                ("without_march_april_midday", alternate, False)):
        bounds = lp.unseparated_change_dates(audit, midday)
        margins[name] = []
        cases[name] = lp.change_date_cases(value, new, year, through, dated, *bounds,
                                           prod=annual, exact=margins[name])
    thin = new * sum(dated[MW.END - dt.timedelta(days=i)] for i in range(lp.THIN_MARGIN_DAYS))
    recovery = lp.gross_recovery(cases, round(thin),
                                 exact={"margins_usd": margins, "thin_margin_usd": thin})
    return {
        "model_year_corrections": sum(raw[d] != fixed[d] for d in window),
        "model_year_correction_kwh": sum(fixed[d] - raw[d] for d in window) / 1000,
        "model_year_delta_kwh": sum(fixed[d] - round(daily[d] * 1000) for d in window) / 1000,
        "years": comparison,
        "published_cumulative_usd": original[-1]["cumulative_usd"],
        "corrected_cumulative_usd": years[-1]["cumulative_usd"],
        "modeled_net_itc_date": crossings["net_itc"].get("date"),
        "modeled_gross_date": crossings["gross"].get("date"),
        "gross_recovery": recovery,
    }
