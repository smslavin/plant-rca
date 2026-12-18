"""plant-rca stages.

  uv run python run.py baselines                       # conditions (4) and (5), no LLM
  uv run python run.py diagnose --condition twin --limit 7 --set dev
  uv run python run.py diagnose --condition twin --repeats 3
  uv run python run.py report
  uv run python run.py judge --judges opus,gemini --repeat 0      # grounding of justifications
  uv run python run.py judge-report
  uv run python run.py pronto --condition stats --repeats 3       # real data, needs data/pronto/
  uv run python run.py pronto-report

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
from plantrca.dataset import dev_set, fresh_set, labeled_pool, test_set, twin
from plantrca.station import STATES

RESULTS = Path(__file__).resolve().parent / "results"
DIAG = RESULTS / "diagnose.jsonl"
JUDGE = RESULTS / "judge.jsonl"
PRONTO = RESULTS / "pronto.jsonl"


def balanced(rows: list[dict], key: str) -> float:
    by = defaultdict(list)
    for r in rows:
        by[r["state"]].append(bool(r[key]))
    return float(np.mean([np.mean(v) for v in by.values()]))


SETS = {"dev": (dev_set, "D-"), "test": (test_set, "T-"), "fresh": (fresh_set, "F-")}


def _baselines_path(name: str) -> Path:
    return RESULTS / ("baselines.json" if name == "test" else f"baselines_{name}.json")


def cmd_baselines(a):
    tw, test = twin(), SETS[a.set][0]()
    rule_rows = []
    for c in test:
        rk = rules_rank(tw, c.window)
        rule_rows.append(dict(case=c.id, state=c.state, ranking=rk, top1=rk[0] == c.state, top2=c.state in rk[:2]))
    sup = supervised_sweep(labeled_pool(), test)
    out = dict(rules=rule_rows, supervised=sup)
    RESULTS.mkdir(exist_ok=True)
    _baselines_path(a.set).write_text(json.dumps(out, indent=1))
    print(f"rules: top-1 {balanced(rule_rows, 'top1'):.1%}, top-2 {balanced(rule_rows, 'top2'):.1%}")
    for k, g in itertools.groupby(sup, key=lambda r: r["k"]):
        g = list(g)
        t1 = [r["top1"] for r in g]
        print(f"supervised k={k:>2}/state: top-1 {np.mean(t1):.1%} ± {np.std(t1):.1%}, top-2 {np.mean([r['top2'] for r in g]):.1%}")


def cmd_diagnose(a):
    tw = twin()
    cases = SETS[a.set][0]()
    if a.state:
        cases = [c for c in cases if c.state == a.state]
    if a.limit:
        cases = _spread(cases, a.limit)
    _run_jobs(cases, DIAG, a, lambda c, usage, rep: diagnose(c, tw, a.condition, usage, a.model, rep, a.effort))


def _run_jobs(cases, path: Path, a, fn) -> None:
    """Run fn(case, usage, repeat) for every (case, repeat) not yet in path; append results as they finish."""
    done = {(r["case"], r["condition"], r["model"], r["repeat"]) for r in _rows(path) if r["error"] is None}
    jobs = [(c, rep) for rep in range(a.repeats) for c in cases if (c.id, a.condition, a.model, rep) not in done]
    print(f"{len(jobs)} diagnoses to run ({a.condition}, {a.model}, effort {a.effort})")
    usage = llm.Usage()
    RESULTS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex, path.open("a") as f:
        futs = {ex.submit(fn, c, usage, rep): c for c, rep in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            f.write(r.to_json() + "\n")
            f.flush()
            mark = "ERR " + r.error if r.error else ("ok " if r.top1 else ("top2" if r.top2 else "miss"))
            print(f"{r.case:28s} rep{r.repeat} {mark:5s} -> {r.ranking} p={r.confidence} calls={len(r.calls)} {r.seconds}s")
    print(usage.line())


def _spread(cases, limit):
    """The first `limit` cases, taken round-robin across states."""
    per = defaultdict(list)
    for c in cases:
        per[c.state].append(c)
    return [c for grp in itertools.zip_longest(*per.values()) for c in grp if c][:limit]


def cmd_report(a):
    _report([r for r in _rows(DIAG) if r["case"].startswith(SETS[a.set][1])], STATES)


def _report(rows: list[dict], states) -> None:
    for r in rows:
        r["top1"] = bool(r["ranking"]) and r["ranking"][0] == r["state"]
        r["top2"] = r["state"] in r["ranking"][:2]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["condition"], r["model"])].append(r)
    for (cond, model), g in sorted(groups.items()):
        reps = sorted({r["repeat"] for r in g})
        t1 = [balanced([r for r in g if r["repeat"] == k], "top1") for k in reps]
        t2 = [balanced([r for r in g if r["repeat"] == k], "top2") for k in reps]
        errs = sum(r["error"] is not None for r in g)
        print(f"{cond:11s} {model:18s} n={len(g):4d} runs={len(reps)} top-1 {np.mean(t1):.1%} ± {np.std(t1):.1%}  top-2 {np.mean(t2):.1%}  errors {errs}")
        per = {s: np.mean([r["top1"] for r in g if r["state"] == s]) for s in states}
        print("   per state top-1: " + ", ".join(f"{s} {v:.0%}" for s, v in per.items()))


def cmd_pronto(a):
    from plantrca import pronto as P

    train, test = P.split(P.load_windows())
    ref = P.Reference(train)
    cases = _spread(test, a.limit) if a.limit else test
    _run_jobs(cases, PRONTO, a, lambda c, usage, rep: P.diagnose(c, ref, a.condition, usage, a.model, rep, a.effort))


def cmd_pronto_report(_):
    from plantrca import pronto as P

    _report(_rows(PRONTO), P.STATES)


STATION_PAIRS = [("stats", "raw"), ("twin", "stats"), ("twin+rules", "twin"), ("twin+both", "twin"),
                 ("twin+both", "twin+rules"), ("twin", "rules"), ("twin+rules", "rules"), ("twin+both", "rules")]
PRONTO_PAIRS = [("stats", "raw"), ("stats+guide", "stats")]


def cmd_stats(a):
    """Uncertainty over windows, not only over repeats.

    Each window scores the mean of its top-1 hits over repeats. Balanced accuracy is resampled
    by drawing windows with replacement within each state (stratified bootstrap); paired
    differences reuse the same draw for both conditions. McNemar's exact test compares the
    per-window majority vote of two conditions on the windows where they disagree.
    """
    rng = np.random.default_rng(0)
    if a.set == "pronto":
        rows, pairs = _rows(PRONTO), PRONTO_PAIRS
    else:
        prefix = SETS[a.set][1]
        rows = [r for r in _rows(DIAG) if r["case"].startswith(prefix)]
        pairs = STATION_PAIRS
        bpath = _baselines_path(a.set)
        if bpath.exists():
            rows += [dict(r, condition="rules", model="-", repeat=0, error=None) for r in json.loads(bpath.read_text())["rules"]]
    score = defaultdict(lambda: defaultdict(list))  # (cond, model) -> case -> hits
    state_of = {}
    for r in rows:
        if r["error"] is not None:
            continue
        score[(r["condition"], r["model"])][r["case"]].append(bool(r["ranking"]) and r["ranking"][0] == r["state"])
        state_of[r["case"]] = r["state"]
    cases_by_state = defaultdict(list)
    for c, s in sorted(state_of.items()):
        cases_by_state[s].append(c)
    groups = {k: v for k, v in score.items() if len(v) == len(state_of)}
    skipped = sorted(set(score) - set(groups))
    draws = [[rng.choice(cs, size=len(cs)) for cs in cases_by_state.values()] for _ in range(a.boot)]

    def boot(key):
        m = {c: np.mean(h) for c, h in groups[key].items()}
        point = np.mean([np.mean([m[c] for c in cs]) for cs in cases_by_state.values()])
        dist = np.array([np.mean([np.mean([m[c] for c in d]) for d in draw]) for draw in draws])
        return point, dist

    n = len(state_of)
    print(f"{a.set}: {n} windows, {len(cases_by_state)} states, {a.boot} stratified bootstrap draws over windows\n")
    dists = {}
    for key in sorted(groups):
        point, dist = boot(key)
        dists[key] = (point, dist)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        reps = max(len(h) for h in groups[key].values())
        print(f"{key[0]:11s} {key[1]:18s} runs={reps} top-1 {point:.1%}  95% CI {lo:.1%} to {hi:.1%}")
    if skipped:
        print("not every window has a result, skipped: " + ", ".join(f"{c}/{m}" for c, m in skipped))

    def compare(ka, kb):
        (pa, da), (pb, db) = dists[ka], dists[kb]
        lo, hi = np.percentile(da - db, [2.5, 97.5])
        maj = lambda k, c: np.mean(groups[k][c]) > 0.5
        b = sum(maj(ka, c) and not maj(kb, c) for c in state_of)
        c_ = sum(maj(kb, c) and not maj(ka, c) for c in state_of)
        p = _mcnemar_exact(b, c_)
        name = lambda k: k[0] if k[1] in ("-", ka[1] if k is kb else kb[1]) else f"{k[0]} ({k[1].replace('claude-', '')})"
        print(f"{name(ka):>26s} - {name(kb):<26s} {pa - pb:+6.1%}  95% CI {lo:+.1%} to {hi:+.1%}  "
              f"windows only A right {b:2d}, only B right {c_:2d}, McNemar p={p:.3f}")

    models = sorted({m for _, m in groups if m != "-"})
    print("\npaired differences (A - B), same windows:")
    for m in models:
        print(f"  {m}")
        for ca, cb in pairs:
            ka, kb = (ca, m), (cb, "-" if cb == "rules" else m)
            if ka in groups and kb in groups:
                compare(ka, kb)
    if len(models) == 2:
        print("  between models")
        for cond in sorted({c for c, _ in groups}):
            ka, kb = (cond, models[1]), (cond, models[0])
            if ka in groups and kb in groups:
                compare(ka, kb)


SEV_BINS = [(0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.30), (0.30, 0.50)]


def cmd_severity(a):
    """Accuracy on fault windows by fault severity, pooled over the chosen test sets.

    top-1: the true fault ranked first. detected: anything but normal ranked first.
    A (condition, model) is shown only if it has a result for every fault window in the sets.
    """
    names = ["test", "fresh"] if a.set == "both" else [a.set]
    sev = {c.id: c.severity for n in names for c in SETS[n][0]() if c.state != "normal"}
    hits = defaultdict(lambda: defaultdict(list))  # (cond, model) -> case -> [(top1, detected)]
    for r in _rows(DIAG):
        if r["case"] in sev and r["error"] is None:
            first = r["ranking"][0] if r["ranking"] else None
            hits[(r["condition"], r["model"])][r["case"]].append((first == r["state"], first not in (None, "normal")))
    for n in names:
        bpath = _baselines_path(n)
        if bpath.exists():
            for r in json.loads(bpath.read_text())["rules"]:
                if r["case"] in sev:
                    hits[("rules", "-")][r["case"]].append((r["ranking"][0] == r["state"], r["ranking"][0] != "normal"))
    groups = {k: v for k, v in hits.items() if len(v) == len(sev)}
    in_bin = lambda lo, hi, x: lo <= x < hi or (hi == SEV_BINS[-1][1] and x == hi)
    counts = [sum(in_bin(lo, hi, x) for x in sev.values()) for lo, hi in SEV_BINS]
    head = "".join(f"{f'{lo:.2f}-{hi:.2f}':>13s}" for lo, hi in SEV_BINS)
    print(f"{'+'.join(names)}: {len(sev)} fault windows; windows per bin: " + ", ".join(map(str, counts)))
    for metric, idx in (("top-1 (right fault first)", 0), ("detected (not called normal)", 1)):
        print(f"\n{metric}\n{'':30s}{head}")
        for key in sorted(groups):
            cells = []
            for lo, hi in SEV_BINS:
                v = [np.mean([h[idx] for h in hs]) for c, hs in groups[key].items() if in_bin(lo, hi, sev[c])]
                cells.append(f"{np.mean(v):13.0%}")
            print(f"{key[0]:11s} {key[1].replace('claude-', ''):18s}" + "".join(cells))
    if a.misses:
        print("\nwrong first choices by state and severity:")
        for key in sorted(groups):
            miss = sorted((sev[c], c) for c, hs in groups[key].items() if np.mean([h[0] for h in hs]) < 1)
            print(f"  {key[0]} {key[1]}: " + ", ".join(f"{c}@{x:.2f}" for x, c in miss))


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test: binomial on the discordant windows."""
    from math import comb

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def cmd_judge(a):
    from plantrca import judge as J

    cases = {c.id: c for c in test_set()}
    rows = [
        r for r in _rows(DIAG)
        if r["error"] is None and r["case"] in cases and r["repeat"] in a.repeat
        and (not a.condition or r["condition"] in a.condition) and (not a.model or r["model"] in a.model)
    ]
    if a.limit:
        # Spread across (condition, model, state) so a small pilot covers every cell.
        per = defaultdict(list)
        for r in rows:
            per[(r["condition"], r["model"], r["state"])].append(r)
        rows = [r for grp in itertools.zip_longest(*per.values()) for r in grp if r][: a.limit]
    key = lambda r, j: (r["case"], r["condition"], r["model"], r["repeat"], j, a.grade_pass)
    done = {(g["case"], g["condition"], g["model"], g["repeat"], g["judge"], g["pass"]) for g in _rows(JUDGE)}
    jobs = [(r, j) for j in a.judges.split(",") for r in rows if key(r, j) not in done]
    if a.sample:  # a fixed, spread subset for the second judge: every k-th diagnosis
        k = round(1 / a.sample)
        keep = {id(r) for r in rows[::k]}
        jobs = [(r, j) for r, j in jobs if j == "opus" or id(r) in keep]
    print(f"{len(jobs)} gradings to run")
    usage = llm.Usage()

    def one(r, j):
        try:
            g = llm.judge(j, J.system_prompt(r["condition"]), J.user_message(r, cases[r["case"]]), J.Grading, usage)
            return dict(grading=g.model_dump(), **J.summarize(g), error=None)
        except Exception as e:  # recorded, the batch carries on
            return dict(error=f"{type(e).__name__}: {e}")

    RESULTS.mkdir(exist_ok=True)

    def record(f, r, j, res):
        out = dict(case=r["case"], state=r["state"], condition=r["condition"], model=r["model"], repeat=r["repeat"],
                   judge=j, **{"pass": a.grade_pass}, top1=r["ranking"][0] == r["state"], **res)
        f.write(json.dumps(out) + "\n")
        f.flush()
        return out

    if a.batch:  # Opus through Message Batches at half price; other judges run as usual
        bj = [(r, j) for r, j in jobs if j == "opus"]
        jobs = [(r, j) for r, j in jobs if j != "opus"]
        if bj:
            ids = {f"g{i}": r for i, (r, _) in enumerate(bj)}
            got = llm.batch_claude(llm.JUDGE_MODEL, [(cid, J.system_prompt(r["condition"]), J.user_message(r, cases[r["case"]]))
                                                     for cid, r in ids.items()], J.Grading, usage)
            with JUDGE.open("a") as f:
                for cid, r in ids.items():
                    g = got.get(cid, RuntimeError("missing from batch results"))
                    res = (dict(error=f"{type(g).__name__}: {g}") if isinstance(g, Exception)
                           else dict(grading=g.model_dump(), **J.summarize(g), error=None))
                    record(f, r, "opus", res)
            print(f"opus batch: {sum(isinstance(g, Exception) for g in got.values())} errors")

    with ThreadPoolExecutor(a.workers) as ex, JUDGE.open("a") as f:
        futs = {ex.submit(one, r, j): (r, j) for r, j in jobs}
        for fut in as_completed(futs):
            r, j = futs[fut]
            out = record(f, r, j, fut.result())
            if out["error"]:
                print(f"{r['case']:24s} {r['condition']:10s} {j:6s} ERR {out['error'][:80]}")
            else:
                print(f"{r['case']:24s} {r['condition']:10s} {j:6s} claims={out['n_claims']:2d} "
                      f"contra={out['contradicted']} nie={out['not_in_evidence']} follows={out['ranking_follows']}")
    print(usage.line())


def cmd_judge_report(_):
    rows = [g for g in _rows(JUDGE) if g["error"] is None]
    errs = sum(g["error"] is not None for g in _rows(JUDGE))
    groups = defaultdict(list)
    for g in rows:
        if g["pass"] == 0:
            groups[(g["condition"], g["model"], g["judge"])].append(g)
    print(f"{'condition':11s} {'model':18s} {'judge':6s}    n  grounded  contra/just  not-in-ev/just  follows  grounded|right  grounded|wrong")
    for (cond, model, j), g in sorted(groups.items()):
        right = [x for x in g if x["top1"]]
        wrong = [x for x in g if not x["top1"]]
        m = lambda xs, k: f"{np.mean([x[k] for x in xs]):.0%}" if xs else "  -"
        print(f"{cond:11s} {model:18s} {j:6s} {len(g):4d}  {m(g, 'grounded'):>8s}  {np.mean([x['contradicted'] for x in g]):11.2f}"
              f"  {np.mean([x['not_in_evidence'] for x in g]):14.2f}  {m(g, 'ranking_follows'):>7s}"
              f"  {m(right, 'grounded'):>14s}  {m(wrong, 'grounded'):>14s}")
    # Judge agreement: same diagnosis graded by both judges.
    by = defaultdict(dict)
    for g in rows:
        if g["pass"] == 0:
            by[(g["case"], g["condition"], g["model"], g["repeat"])][g["judge"]] = g
    both = [v for v in by.values() if len(v) == 2]
    if both:
        for k in ("grounded", "ranking_follows"):
            agree = np.mean([v["opus"][k] == v["gemini"][k] for v in both])
            print(f"judge agreement on {k}: {agree:.0%} of {len(both)} diagnoses")
    # Re-grade noise: same judge, same diagnosis, pass 0 vs pass 1.
    by = defaultdict(dict)
    for g in rows:
        by[(g["case"], g["condition"], g["model"], g["repeat"], g["judge"])][g["pass"]] = g
    for j in sorted({g["judge"] for g in rows}):
        pairs = [v for k, v in by.items() if k[4] == j and 0 in v and 1 in v]
        if pairs:
            agree = np.mean([v[0]["grounded"] == v[1]["grounded"] for v in pairs])
            print(f"{j} re-grade agreement on grounded: {agree:.0%} of {len(pairs)}")
    if errs:
        print(f"judge errors: {errs}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    bl = sub.add_parser("baselines")
    bl.add_argument("--set", choices=["test", "fresh"], default="test")
    d = sub.add_parser("diagnose")
    d.add_argument("--condition", choices=["raw", "stats", "twin", "twin+rules", "twin+guide", "twin+desc", "twin+both"], default="twin")
    d.add_argument("--model", default=llm.AGENT_MODEL)
    d.add_argument("--effort", default="medium")
    d.add_argument("--set", choices=list(SETS), default="test", help="fresh = second test set, drawn after the fixes")
    d.add_argument("--state", choices=STATES)
    d.add_argument("--repeats", type=int, default=1)
    d.add_argument("--limit", type=int)
    d.add_argument("--workers", type=int, default=4)
    rp = sub.add_parser("report")
    rp.add_argument("--set", choices=list(SETS), default="test")
    st = sub.add_parser("stats", help="bootstrap CIs over windows and paired McNemar tests")
    st.add_argument("--set", choices=["test", "fresh", "pronto"], default="test")
    st.add_argument("--boot", type=int, default=10000)
    sv = sub.add_parser("severity", help="accuracy on fault windows by fault severity")
    sv.add_argument("--set", choices=["test", "fresh", "both"], default="both")
    sv.add_argument("--misses", action="store_true", help="also list the windows with a wrong first choice")
    j = sub.add_parser("judge")
    j.add_argument("--judges", default="opus,gemini")
    j.add_argument("--condition", nargs="+", choices=["raw", "stats", "twin", "twin+rules", "twin+guide", "twin+desc", "twin+both"])
    j.add_argument("--model", nargs="+")
    j.add_argument("--repeat", type=int, nargs="+", default=[0])
    j.add_argument("--limit", type=int)
    j.add_argument("--pass", dest="grade_pass", type=int, default=0, help="1 = a second grading of the same diagnoses, for judge noise")
    j.add_argument("--workers", type=int, default=6)
    j.add_argument("--batch", action="store_true", help="grade with Opus through the Message Batches API, at half price")
    j.add_argument("--sample", type=float, help="grade only this share of diagnoses with judges other than Opus, for agreement")
    sub.add_parser("judge-report")
    pr = sub.add_parser("pronto", help="the real-data check on PRONTO (data in data/pronto/)")
    pr.add_argument("--condition", choices=["raw", "stats", "stats+guide"], default="stats")
    pr.add_argument("--model", default=llm.AGENT_MODEL)
    pr.add_argument("--effort", default="medium")
    pr.add_argument("--repeats", type=int, default=1)
    pr.add_argument("--limit", type=int)
    pr.add_argument("--workers", type=int, default=4)
    sub.add_parser("pronto-report")
    a = p.parse_args()
    {"baselines": cmd_baselines, "diagnose": cmd_diagnose, "report": cmd_report,
     "judge": cmd_judge, "judge-report": cmd_judge_report,
     "pronto": cmd_pronto, "pronto-report": cmd_pronto_report, "stats": cmd_stats, "severity": cmd_severity}[a.cmd](a)


if __name__ == "__main__":
    main()
