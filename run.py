"""plant-rca stages.

  uv run python run.py baselines                       # conditions (4) and (5), no LLM
  uv run python run.py diagnose --condition twin --limit 7 --set dev
  uv run python run.py diagnose --condition twin --repeats 3
  uv run python run.py report

diagnose appends to results/diagnose.jsonl and skips (case, condition, model, repeat)
already done, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from plantrca import llm
from plantrca.agent import diagnose
from plantrca.baselines import rules_rank, supervised_sweep
from plantrca.dataset import dev_set, labeled_pool, test_set, twin
from plantrca.station import STATES

RESULTS = Path(__file__).resolve().parent / "results"
DIAG = RESULTS / "diagnose.jsonl"


def balanced(rows: list[dict], key: str) -> float:
    by = defaultdict(list)
    for r in rows:
        by[r["state"]].append(bool(r[key]))
    return float(np.mean([np.mean(v) for v in by.values()]))


def cmd_baselines(_):
    tw, test = twin(), test_set()
    rule_rows = []
    for c in test:
        rk = rules_rank(tw, c.window)
        rule_rows.append(dict(case=c.id, state=c.state, ranking=rk, top1=rk[0] == c.state, top2=c.state in rk[:2]))
    sup = supervised_sweep(labeled_pool(), test)
    out = dict(rules=rule_rows, supervised=sup)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baselines.json").write_text(json.dumps(out, indent=1))
    print(f"rules: top-1 {balanced(rule_rows, 'top1'):.1%}, top-2 {balanced(rule_rows, 'top2'):.1%}")
    for k, g in itertools.groupby(sup, key=lambda r: r["k"]):
        g = list(g)
        t1 = [r["top1"] for r in g]
        print(f"supervised k={k:>2}/state: top-1 {np.mean(t1):.1%} ± {np.std(t1):.1%}, top-2 {np.mean([r['top2'] for r in g]):.1%}")


def cmd_diagnose(a):
    tw = twin()
    cases = dev_set() if a.set == "dev" else test_set()
    if a.state:
        cases = [c for c in cases if c.state == a.state]
    if a.limit:
        # Spread the limit across states rather than taking the first state's windows.
        per = defaultdict(list)
        for c in cases:
            per[c.state].append(c)
        cases = [c for grp in itertools.zip_longest(*per.values()) for c in grp if c][: a.limit]
    done = set()
    if DIAG.exists():
        for line in DIAG.read_text().splitlines():
            r = json.loads(line)
            if r["error"] is None:
                done.add((r["case"], r["condition"], r["model"], r["repeat"]))
    jobs = [(c, rep) for rep in range(a.repeats) for c in cases if (c.id, a.condition, a.model, rep) not in done]
    print(f"{len(jobs)} diagnoses to run ({a.condition}, {a.model}, effort {a.effort})")
    usage = llm.Usage()
    RESULTS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex, DIAG.open("a") as f:
        futs = {ex.submit(diagnose, c, tw, a.condition, usage, a.model, rep, a.effort): c for c, rep in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            f.write(r.to_json() + "\n")
            f.flush()
            mark = "ERR " + r.error if r.error else ("ok " if r.top1 else ("top2" if r.top2 else "miss"))
            print(f"{r.case:28s} rep{r.repeat} {mark:5s} -> {r.ranking} p={r.confidence} calls={len(r.calls)} {r.seconds}s")
    print(usage.line())


def cmd_report(_):
    rows = [json.loads(line) for line in DIAG.read_text().splitlines()] if DIAG.exists() else []
    for r in rows:
        r["top1"] = bool(r["ranking"]) and r["ranking"][0] == r["state"]
        r["top2"] = r["state"] in r["ranking"][:2]
    groups = defaultdict(list)
    for r in rows:
        if r["case"].startswith("T-"):
            groups[(r["condition"], r["model"])].append(r)
    for (cond, model), g in sorted(groups.items()):
        reps = sorted({r["repeat"] for r in g})
        t1 = [balanced([r for r in g if r["repeat"] == k], "top1") for k in reps]
        t2 = [balanced([r for r in g if r["repeat"] == k], "top2") for k in reps]
        errs = sum(r["error"] is not None for r in g)
        print(f"{cond:11s} {model:18s} n={len(g):4d} runs={len(reps)} top-1 {np.mean(t1):.1%} ± {np.std(t1):.1%}  top-2 {np.mean(t2):.1%}  errors {errs}")
        per = {s: np.mean([r["top1"] for r in g if r["state"] == s]) for s in STATES}
        print("   per state top-1: " + ", ".join(f"{s} {v:.0%}" for s, v in per.items()))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baselines")
    d = sub.add_parser("diagnose")
    d.add_argument("--condition", choices=["raw", "stats", "twin", "twin+rules"], default="twin")
    d.add_argument("--model", default=llm.AGENT_MODEL)
    d.add_argument("--effort", default="medium")
    d.add_argument("--set", choices=["dev", "test"], default="test")
    d.add_argument("--state", choices=STATES)
    d.add_argument("--repeats", type=int, default=1)
    d.add_argument("--limit", type=int)
    d.add_argument("--workers", type=int, default=4)
    sub.add_parser("report")
    a = p.parse_args()
    {"baselines": cmd_baselines, "diagnose": cmd_diagnose, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
