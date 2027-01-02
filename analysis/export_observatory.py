"""Freeze supplemental evidence from a trusted energy-observatory checkout.

Use its interpreter with psycopg and its existing configuration. Only this
explicit export command connects to the database. Never run it in CI.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import model_window as mw

ROOT = Path(__file__).resolve().parents[1]
RELATIVE = Path("private/1-raw-data/energy-observatory/v1.json")
ZONE = ZoneInfo("America/Los_Angeles")


def freeze(payload, root=ROOT):
    """Refuse a redirected, tracked, public or already occupied destination."""
    path = root / RELATIVE
    for folder in (root / "private", path.parent.parent, path.parent):
        if folder.is_symlink():
            raise ValueError("redirected private directory")
    subprocess.run(["git", "check-ignore", "-q", str(RELATIVE)], cwd=root, check=True)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        out.write(raw)
    return hashlib.sha256(raw).hexdigest()


def charging(reader, totals, start, stop):
    """Use the page's corrections, overlap rules and local day allocations."""
    charges = totals.counted(totals.read_charges(reader), totals.read_found(reader),
                             reader.query(totals.SQL_OLD_GAP_DAYS))
    rows = []
    for c, days in charges:
        energy = sum(e for day, e in days.items() if start <= day < stop)
        if not energy:
            continue
        if c.days or c.end is None or not c.end_read:
            raise ValueError("charge lacks measured time")
        a = max(c.start, dt.datetime.combine(start, dt.time()))
        b = min(c.end, dt.datetime.combine(stop, dt.time()))
        if a >= b:
            raise ValueError("ambiguous charge span")
        rows.append(dict(start=a.isoformat(), end=b.isoformat(), kwh=round(energy, 7),
                         source="battery" if c.by_battery else "charger" if c.worked else "list"))
    return sorted(rows, key=lambda row: (row["start"], row["end"], row["kwh"], row["source"]))


def extract(db, sid, revision, totals, reader):
    start, stop = mw.START, mw.END + dt.timedelta(days=1)
    bounds = (start, stop)
    def select(sql, params=bounds):
        return db.execute(sql, params).fetchall()

    meter = [dict(ts=t.isoformat(), import_wh=a, export_wh=b)
             for t, a, b in select("""SELECT ts::timestamp, import_wh, export_wh
                 FROM greenbutton_15min WHERE ts >= %s AND ts < %s ORDER BY ts""")]
    solar = [dict(day=d.isoformat(), raw_wh=a, corrected_wh=b,
                  source="original" if a == b else "correction")
             for d, a, b in select("""SELECT d.day, d.gen_wh, c.gen_wh FROM daily_outputs d
                 JOIN daily_outputs_corrected c USING (day, system_id)
                 WHERE d.system_id = %s AND d.day < %s ORDER BY d.day""", (sid, stop))]
    panels = [dict(day=d.isoformat(), panel=p, wh=wh)
              for d, p, wh in select("""WITH positions AS (
                  SELECT serial, row_number() OVER (ORDER BY array_label,y,x,serial) AS panel
                  FROM panel_positions)
                  SELECT day, panel, wh FROM panel_daily LEFT JOIN positions USING (serial)
                  WHERE day >= %s AND day < %s ORDER BY day, panel""")]
    voltage = [dict(ts=t.astimezone(ZONE).isoformat(), volts=v,
                    source="mirror" if copied else "gateway")
               for t, v, copied in select("""SELECT ts, line_v, 'line_v'=ANY(copied)
                   FROM meter_readings WHERE ts >= %s AND ts < %s AND line_v IS NOT NULL
                   ORDER BY ts""")]
    quarters = [dict(ts=t.astimezone(ZONE).isoformat(), wh=wh, source=source)
                for t, wh, source in select("""SELECT ts, wh, source FROM quarter_values
                     JOIN loads USING (load) WHERE kind='solar' AND ts >= %s AND ts < %s
                     ORDER BY ts""")]
    return dict(version=1, revision=revision, start=start.isoformat(), end=mw.END.isoformat(),
                meter=meter, charges=charging(reader, totals, start, stop), solar=solar,
                panels=panels, voltage=voltage, quarters=quarters)


def export(source, config):
    import psycopg
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "scripts", "ingest"],
                   cwd=source, check=True)
    sys.path.insert(0, str(source))
    from ingest import lib
    from scripts import onepage_server, onepage_totals
    lib.REPO = config
    env = lib.load_env()
    with psycopg.connect(lib.dsn(env), connect_timeout=6,
                         options="-c default_transaction_read_only=on -c statement_timeout=30000 "
                                 "-c timezone=America/Los_Angeles") as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")

        class Reader:
            def query(self, sql, params=None):
                return onepage_server._rows(db.execute(sql, params))

        return extract(db, int(env["PVOUTPUT_SID"]), revision, onepage_totals, Reader())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trusted energy-observatory checkout")
    parser.add_argument("--config-dir", type=Path, help="existing observatory configuration root")
    args = parser.parse_args()
    try:
        data = export(args.source.resolve(), (args.config_dir or args.source).resolve())
        print("Private snapshot SHA-256", freeze(data))
    except Exception as exc:
        # Database exceptions can contain connection strings and private values.
        raise SystemExit(f"Snapshot failed ({type(exc).__name__}). Check source, configuration "
                         "and private destination. Existing files are never replaced.") from None


if __name__ == "__main__":
    main()
