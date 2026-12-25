"""Run nlrefute and z3 on a directory of .smt2 queries and write a CSV.

    python benchmarks/run_queries.py DIR --timeout 30 --jobs 8 --out results.csv

Engines:
  nlrefute-yx / nlrefute-xy  arctan2 read as atan2(y, x) or as atan2(x, y)
  z3-raw                     the file as it is
  z3-uf                      arctan2 and arccos declared as uninterpreted functions;
                             "unsat" is then valid for the original, "sat" is not
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENGINES = ("nlrefute-yx", "nlrefute-xy", "z3-raw", "z3-uf")


def worker(engine, path, timeout):
    text = Path(path).read_text()
    if engine.startswith("nlrefute"):
        from nlrefute import refute

        r = refute(text, timeout=timeout, atan2_order=engine[-2:])
        boxes = [b.stats.get("alphabb", {}).get("boxes") for b in (r.branches or [r])]
        return {"status": r.status, "confidence": r.confidence, "method": r.method, "note": f"boxes={boxes}"}
    import z3

    if engine == "z3-uf":
        text = re.sub(r"\(set-logic[^)]*\)", "", text)
        text = "(declare-fun arctan2 (Real Real) Real)(declare-fun arccos (Real) Real)\n" + text
    s = z3.Solver()
    s.set("timeout", int(timeout * 1000))
    try:
        s.from_string(text)
    except z3.Z3Exception as e:
        return {"status": "error", "note": str(e)[:80]}
    status = str(s.check())
    note = s.reason_unknown() if status == "unknown" else ""
    if engine == "z3-uf" and status == "sat" and re.search(r"\((arctan2|arccos) ", text.split("\n", 1)[1]):
        status, note = "unknown", "sat only for uninterpreted arctan2/arccos"
    return {"status": status, "note": note}


def launch(job):
    engine, path, timeout = job
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    cmd = [sys.executable, __file__, "--worker", engine, str(path), "--timeout", str(timeout)]
    t0 = time.monotonic()
    row = {"query": path.stem, "engine": engine, "status": "error", "confidence": "", "method": "", "note": ""}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 20, env=env)
        row.update(json.loads(p.stdout) if p.returncode == 0 else {"note": p.stderr.strip()[-80:]})
    except subprocess.TimeoutExpired:
        row.update(status="unknown", note="killed")
    row["seconds"] = round(time.monotonic() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?")
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker, args.timeout)))
        return
    files = sorted(Path(args.directory).glob("*.smt2"), key=lambda p: (len(p.stem), p.stem))
    jobs = [(e, f, args.timeout) for f in files for e in ENGINES]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(launch, jobs))
    with open(args.out, "w", newline="") as fh:
        out = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for e in ENGINES:
        mine = [r for r in rows if r["engine"] == e]
        count: dict = {}
        for r in mine:
            key = " ".join(filter(None, (r["status"], r["confidence"] if r["status"] != "unknown" else "")))
            count[key] = count.get(key, 0) + 1
        done = sorted(r["seconds"] for r in mine if r["status"] in ("sat", "unsat"))
        print(e, count, f"median decided {done[len(done) // 2]}s, total decided {sum(done):.1f}s" if done else "")


if __name__ == "__main__":
    main()
