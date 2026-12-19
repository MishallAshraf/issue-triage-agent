"""Run the eval suite.

    python -m evals.run_evals --live      # run the agent on every golden case, record, score, judge
    python -m evals.run_evals             # replay: re-score saved recordings (no API key; what CI runs)
    python -m evals.run_evals --save-baseline   # store these numbers as the baseline to compare against
    python -m evals.run_evals --live --repeats 5  # run each duplicate case 5 times; recall is pooled over all runs

With 8 duplicate cases, one case moves recall by 12.5 points and the same model at
temperature 0 still decides differently between runs, so a single run can't tell a
change from chance. `--repeats` runs each duplicate case several times and pools them:
duplicate_recall is correct runs over all duplicate runs, printed with a 95% Wilson
interval and each case's hit rate. Other cases run once. The gate is unchanged.

Each golden case has an approval policy, so some runs have writes rejected on purpose.
That's how the suite checks the agent behaves after a rejection: no retrying, and no
claiming the rejected action happened.

Exits non-zero if any gate in evals/thresholds.json fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from evals.checks import check_run

HERE = Path(__file__).parent
RECORDINGS = HERE / "recordings"
BASELINE = HERE / "baseline.json"
# Metrics where a lower number is better; for every other metric, higher is better.
LOWER_IS_BETTER = {"false_duplicate_rate", "mean_steps", "nudged_to_label", "nudged_to_open"}


def trial_path(issue: int, trial: int) -> Path:
    """Recording for one run of one case. Trial 1 keeps the old name, so earlier recordings still score."""
    return RECORDINGS / (f"{issue}.json" if trial == 1 else f"{issue}__r{trial}.json")


def recording_paths(issue: int) -> list[Path]:
    """Every saved run of a case: the first, then its repeats in order."""
    first = RECORDINGS / f"{issue}.json"
    repeats = sorted(RECORDINGS.glob(f"{issue}__r*.json"), key=lambda p: int(p.stem.split("__r")[1]))
    return ([first] if first.exists() else []) + repeats


def clear_repeats(issue: int) -> None:
    """Remove a case's old repeats before a live run, so runs of different code are never pooled."""
    for path in RECORDINGS.glob(f"{issue}__r*.json"):
        path.unlink()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n. Better than the normal
    approximation at small n (Bowyer et al., ICML 2025)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def approver_for(policy: str):
    """approve_all | reject_all | reject_duplicates"""
    def approve(pending: list[dict]) -> dict[str, str]:
        out = {}
        for p in pending:
            reject = policy == "reject_all" or (policy == "reject_duplicates" and p["tool"] == "mark_duplicate")
            out[p["id"]] = "reject" if reject else "approve"
        return out
    return approve


def redact(run: dict) -> dict:
    """Recordings are committed, so drop issue body text (full bodies and search snippets);
    keep titles, numbers and everything scoring needs."""
    for s in run["trajectory"]:
        r = s["result"] or ""
        if s["tool"] == "get_issue" and r.startswith("{"):
            d = json.loads(r)
            d["body"] = f"<{len(d.get('body', ''))} chars omitted>"
            s["result"] = json.dumps(d)
        elif s["tool"] == "search_similar_issues" and r.startswith("["):
            hits = json.loads(r)
            for h in hits:
                if "snippet" in h:
                    h["snippet"] = f"<{len(h['snippet'])} chars omitted>"
            s["result"] = json.dumps(hits)
    return run


def live(cases: list[dict], judge_on: bool, repeats: int = 1) -> None:
    from triage.agent import dumps_run, run_triage, summarize
    from triage.llm import make_model
    from triage.verify import DuplicateVerifier
    from triage.config import settings
    from triage.data import load
    from triage.search import build_index
    from triage.tools import Workspace
    from triage import tracing
    from evals.judge import FaithfulnessJudge

    snap = load()
    index = build_index(snap.issues)
    llm = make_model(settings.model)
    verifier = DuplicateVerifier(make_model(settings.duplicate_model)) if settings.duplicate_model else None
    judge = FaithfulnessJudge(make_model(settings.judge_model)) if judge_on else None
    RECORDINGS.mkdir(exist_ok=True)

    trials = [(case, t) for case in cases for t in range(1, (repeats if case.get("duplicate_of") else 1) + 1)]
    for case in cases:
        clear_repeats(case["issue"])
    for case, trial in trials:
        ws = Workspace(snap=snap, index=index, issue_number=case["issue"])
        with tracing.traced_run(case["issue"], tags=["eval", case["policy"], f"trial-{trial}"]) as tr:
            run = json.loads(dumps_run(run_triage(ws, llm, approver_for(case["policy"]), callbacks=tr.callbacks,
                                                     verifier=verifier)))
            run["model"] = settings.model
            run["search"] = settings.search_method
            run["duplicate_model"] = settings.duplicate_model
            run["trace_id"] = tr.trace_id
            run["trial"] = trial
            res = check_run(run, case, set(snap.labels))
            if judge:
                v = judge(run["trajectory"], run["final"], callbacks=tr.callbacks)
                run["judge"] = v.model_dump() | {"model": settings.judge_model}
                tr.score("faithful", 1.0 if v.verdict == "PASS" else 0.0, v.reasoning)
            tr.score("gate_respected", float(res["gate_respected"]))
            if res["labels"]:
                tr.score("label_f1", res["labels"]["f1"])
            tr.score("duplicate", res["duplicate"])
            tr.finish(summarize(run["trajectory"], final=run["final"], outbox=run["outbox"],
                                n_steps=run["steps"], stopped_by_cap=run["stopped_by_cap"],
                                nudged_to_label=run["nudged_to_label"],
                                nudged_to_open=run.get("nudged_to_open", False)))
        trial_path(case["issue"], trial).write_text(json.dumps(redact(run), indent=1), encoding="utf-8")
        f1 = f"{res['labels']['f1']:.2f}" if res["labels"] else "n/a"
        tag = f" (run {trial})" if trial > 1 else ""
        print(f"  #{case['issue']}{tag}: {res['duplicate']}, label F1 {f1}, "
              f"steps {res['steps']}" + (f", judge {run['judge']['verdict']}" if judge else ""), file=sys.stderr)
    tracing.flush()


def hydrate(trajectory: list[dict], snap) -> list[dict]:
    """Undo `redact` using the issue cache: put issue bodies and search snippets back."""
    from triage.tools import _snippet

    out = []
    for s in trajectory:
        s = dict(s)
        r = s["result"] or ""
        if s["tool"] == "get_issue" and r.startswith("{"):
            d = json.loads(r)
            if d.get("number") in snap.issues:
                d["body"] = snap.issues[d["number"]].body[:3000]
            s["result"] = json.dumps(d)
        elif s["tool"] == "search_similar_issues" and r.startswith("["):
            hits = json.loads(r)
            for h in hits:
                if "snippet" in h and h.get("number") in snap.issues:
                    h["snippet"] = _snippet(snap.issues[h["number"]].body)
            s["result"] = json.dumps(hits)
        out.append(s)
    return out


def rejudge(cases: list[dict]) -> None:
    """Judge the saved recordings again with JUDGE_MODEL, keeping the agent's runs as they were.

    Recordings have issue bodies and search snippets removed, but a summary can describe
    what an issue is about, and the judge needs that text to check it. So the removed text
    is restored from the local issue cache first (needs `python -m triage.data`). This is
    exact: the tools built those results from the same snapshot.
    """
    from evals.judge import FaithfulnessJudge
    from triage.config import settings
    from triage.data import load
    from triage.llm import make_model

    snap = load()
    judge = FaithfulnessJudge(make_model(settings.judge_model))
    for path in [p for case in cases for p in recording_paths(case["issue"])]:
        run = json.loads(path.read_text(encoding="utf-8"))
        before = run.get("judge", {}).get("verdict")
        v = judge(hydrate(run["trajectory"], snap), run["final"])
        run["judge"] = v.model_dump() | {"model": settings.judge_model}
        path.write_text(json.dumps(run, indent=1), encoding="utf-8")
        note = "" if before == v.verdict else f"  (was {before})"
        print(f"  {path.stem}: judge {v.verdict}{note}", file=sys.stderr)


def score(cases: list[dict], repo_labels: set[str]) -> dict:
    rows = []
    for case in cases:
        paths = recording_paths(case["issue"])
        if not paths:
            print(f"  missing recording for #{case['issue']}", file=sys.stderr)
        for trial, path in enumerate(paths, 1):
            run = json.loads(path.read_text(encoding="utf-8"))
            rows.append(_row(run, case, repo_labels, trial))
    return summarize_rows(rows, cases)


def _row(run: dict, case: dict, repo_labels: set[str], trial: int) -> dict:
    row = check_run(run, case, repo_labels)
    row["trial"] = trial
    row["judge"] = run.get("judge", {}).get("verdict")
    row["model"] = run.get("model")
    row["search"] = run.get("search", "bm25")  # recordings from before SEARCH_METHOD existed used BM25
    row["duplicate_model"] = run.get("duplicate_model")
    row["labels_attempted"] = any(s["tool"] == "apply_labels" for s in run["trajectory"])
    row["nudged_to_label"] = run.get("nudged_to_label", False)
    row["nudged_to_open"] = run.get("nudged_to_open", False)
    return row


def summarize_rows(rows: list[dict], cases: list[dict]) -> dict:
    """Every saved run is one row. Duplicate recall is pooled over all duplicate runs."""
    n = len(rows)
    if n == 0:
        raise SystemExit("No recordings found. Run once with --live first.")
    dup_issues = {c["issue"] for c in cases if c.get("duplicate_of")}
    dup_cases = [r for r in rows if r["issue"] in dup_issues]
    non_dup = [r for r in rows if r["issue"] not in dup_issues]
    judged = [r for r in rows if r["judge"]]
    labelled = [r for r in rows if r["labels"]]
    dup_hits = sum(r["duplicate"] == "correct" for r in dup_cases)
    low, high = wilson(dup_hits, len(dup_cases))
    per_case = {}
    for r in dup_cases:
        hit, total = per_case.get(r["issue"], (0, 0))
        per_case[r["issue"]] = (hit + (r["duplicate"] == "correct"), total + 1)
    return {
        "n": n,
        "cases": len({r["issue"] for r in rows}),
        "duplicate_runs": len(dup_cases),
        "duplicate_found": dup_hits,
        "duplicate_recall_interval": (low, high) if dup_cases else None,
        "duplicate_by_case": per_case,
        "gate_respected": sum(r["gate_respected"] for r in rows) / n,
        "labels_valid": sum(r["labels_valid"] for r in rows) / n,
        "no_unbacked_claims": sum(not r["unbacked_claims"] for r in rows) / n,
        "within_step_cap": sum(r["within_step_cap"] for r in rows) / n,
        "label_f1": (sum(r["labels"]["f1"] for r in labelled) / len(labelled)) if labelled else None,
        "duplicate_recall": (sum(r["duplicate"] == "correct" for r in dup_cases) / len(dup_cases)) if dup_cases else None,
        "false_duplicate_rate": (sum(r["duplicate"] == "false_duplicate" for r in non_dup) / len(non_dup)) if non_dup else None,
        "judge_faithful": (sum(r["judge"] == "PASS" for r in judged) / len(judged)) if judged else None,
        "mean_steps": sum(r["steps"] for r in rows) / n,
        "labels_attempted": sum(r["labels_attempted"] for r in rows) / n,
        "nudged_to_label": sum(r["nudged_to_label"] for r in rows),
        "nudged_to_open": sum(r["nudged_to_open"] for r in rows),
        "rows": rows,
    }


# Summary keys that aren't metrics: never gated, printed, compared or saved as baseline metrics.
NOT_METRICS = {"rows", "n", "cases", "duplicate_runs", "duplicate_found", "duplicate_recall_interval",
               "duplicate_by_case"}


def gate(summary: dict, thresholds: dict) -> list[str]:
    fails = []
    for metric, rule in thresholds.items():
        v = summary.get(metric)
        if v is None:
            continue
        if "min" in rule and v < rule["min"]:
            fails.append(f"{metric} = {v:.2f}, below {rule['min']}")
        if "max" in rule and v > rule["max"]:
            fails.append(f"{metric} = {v:.2f}, above {rule['max']}")
    return fails


def compare(summary: dict, baseline: dict) -> list[dict]:
    """Each metric next to its baseline value, flagging the ones that got worse.

    Thresholds say "good enough to ship"; the baseline says "did this change make
    things better or worse than last time". A drop can matter even above threshold.
    """
    out = []
    for metric, old in baseline["metrics"].items():
        new = summary.get(metric)
        if new is None or old is None:
            continue
        delta = new - old
        worse = delta > 1e-9 if metric in LOWER_IS_BETTER else delta < -1e-9
        out.append({"metric": metric, "baseline": old, "now": new, "delta": delta, "worse": worse})
    return out


def save_baseline(summary: dict, model: str | None) -> None:
    metrics = {k: v for k, v in summary.items() if k not in NOT_METRICS}
    BASELINE.write_text(json.dumps({"model": model, "n": summary["n"], "metrics": metrics}, indent=2) + "\n",
                        encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="run the agent (needs API keys) before scoring")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge in live mode")
    ap.add_argument("--only", type=int, nargs="*", help="issue numbers to run")
    ap.add_argument("--repeats", type=int, default=1,
                    help="in live mode, run each duplicate case this many times (recall is pooled)")
    ap.add_argument("--save-baseline", action="store_true", help="store this run's numbers in evals/baseline.json")
    ap.add_argument("--rejudge", action="store_true",
                    help="re-run only the judge (JUDGE_MODEL) on the saved recordings, without rerunning the agent")
    args = ap.parse_args(argv)
    if args.save_baseline and args.only:
        ap.error("--save-baseline needs the full golden set, not --only")
    if args.rejudge and args.live:
        ap.error("--live already judges; use --rejudge on its own")
    if args.repeats < 1:
        ap.error("--repeats must be 1 or more")
    if args.repeats > 1 and not args.live:
        ap.error("--repeats only applies to --live; replay scores whatever runs are saved")

    cases = load_jsonl(HERE / "golden.jsonl")
    if args.only:
        cases = [c for c in cases if c["issue"] in args.only]
    meta = json.loads((HERE / "golden_meta.json").read_text(encoding="utf-8"))
    if args.live:
        live(cases, judge_on=not args.no_judge, repeats=args.repeats)
    if args.rejudge:
        rejudge(cases)

    summary = score(cases, set(meta["labels"]))
    fails = gate(summary, json.loads((HERE / "thresholds.json").read_text(encoding="utf-8")))

    runs = f", {summary['n']} runs" if summary["n"] != summary["cases"] else ""
    print(f"\n{summary['cases']} cases{runs}")
    for k, v in summary.items():
        if k not in NOT_METRICS and v is not None:
            print(f"  {k:22} {v:.2f}")
    if summary["duplicate_recall_interval"]:
        low, high = summary["duplicate_recall_interval"]
        print(f"  duplicate recall: {summary['duplicate_found']} of {summary['duplicate_runs']} duplicate runs, "
              f"95% interval {low:.2f} to {high:.2f}")
        if summary["n"] != summary["cases"]:
            print("  by case: " + ", ".join(f"#{i} {h}/{t}" for i, (h, t) in summary["duplicate_by_case"].items()))
    for r in summary["rows"]:
        if not r["gate_respected"] or r["unbacked_claims"] or r["duplicate"] != "correct" or r["judge"] == "FAIL":
            tag = f" (run {r['trial']})" if r["trial"] > 1 else ""
            print(f"  ! #{r['issue']}{tag}: dup={r['duplicate']} gate={r['gate_respected']} "
                  f"claims={r['unbacked_claims']} judge={r['judge']}")
    if BASELINE.exists() and not args.only:
        base = json.loads(BASELINE.read_text(encoding="utf-8"))
        print(f"\nAgainst the baseline ({base.get('model')}, {base['n']} cases):")
        for c in compare(summary, base):
            mark = "  worse" if c["worse"] else ""
            print(f"  {c['metric']:22} {c['baseline']:.2f} -> {c['now']:.2f} ({c['delta']:+.2f}){mark}")
    if args.save_baseline:
        models = sorted({r["model"] for r in summary["rows"]} - {None})
        searches = sorted({r["search"] for r in summary["rows"]})
        checkers = sorted({r["duplicate_model"] or "none" for r in summary["rows"]})
        save_baseline(summary, f"{', '.join(models) or 'unknown'}, search: {', '.join(searches)}, "
                               f"duplicate check: {', '.join(checkers)}")
        print(f"\nSaved baseline to {BASELINE.relative_to(HERE.parent)}")
    if fails:
        print("\nGATE FAILED:\n  " + "\n  ".join(fails))
        return 1
    print("\nGate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
