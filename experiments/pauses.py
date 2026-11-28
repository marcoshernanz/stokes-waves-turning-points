"""Time in which the machine was asleep while a task of experiments/recompute.py was running.

    python experiments/pauses.py <dir>

The field `seconds` of a bound file is the elapsed time of the task that wrote it, and it counts the time
in which the machine slept.  This script reads the power log of macOS (`pmset -g log`), takes the task to
have run from (time of the last change of the file) - seconds to that time, and writes to <dir>/pauses.json
the seconds of sleep inside this span for every file where they exceed one second.  paper/make_tables.py
subtracts them when it adds up the computing times.  The times enter no bound.

It has to be run on the machine of the computation while the log still holds the days of the run, and
before the files are copied in a way that changes their times.
"""
import datetime
import json
import os
import re
import subprocess
import sys


def sleep_spans():
    """Spans (start, end) between an entry Sleep and the next entry Wake or DarkWake of the power log."""
    log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, errors="replace").stdout
    events = []
    for line in log.splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ([+-]\d{4}) (Sleep|Wake|DarkWake)\s{2,}", line)
        if m:
            t = datetime.datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S %z").timestamp()
            events.append((t, m.group(3)))
    events.sort()
    spans, start = [], None
    for t, kind in events:
        if kind == "Sleep":
            if start is None:
                start = t
        elif start is not None:
            spans.append((start, t))
            start = None
    return spans


def main():
    out = sys.argv[1]
    spans = sleep_spans()
    pauses = {}
    for sub in sorted(os.listdir(out)):
        d = os.path.join(out, sub)
        if not (os.path.isdir(d) and sub.startswith(("bounds_", "graph_"))):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(d, fn)
            with open(path) as f:
                sec = json.load(f).get("seconds", 0)
            end = os.path.getmtime(path)
            asleep = sum(max(0.0, min(end, b) - max(end - sec, a)) for a, b in spans)
            if asleep > 1:
                assert asleep < sec
                pauses[f"{sub}/{fn}"] = round(asleep, 1)
    first = min(a for a, b in spans) if spans else None
    rec = dict(note="seconds of sleep of the machine inside the elapsed time of the task that wrote the file, "
                    "from the power log (pmset -g log); written by experiments/pauses.py",
               log_from=None if first is None else datetime.datetime.fromtimestamp(first).isoformat(" ", "seconds"),
               asleep_seconds=pauses)
    with open(os.path.join(out, "pauses.json"), "w") as f:
        json.dump(rec, f, indent=1)
    for k, v in pauses.items():
        print(f"{k}: {v} s asleep")
    print(f"{len(pauses)} files, {sum(pauses.values()) / 3600:.2f} hours of sleep inside tasks")


if __name__ == "__main__":
    main()
