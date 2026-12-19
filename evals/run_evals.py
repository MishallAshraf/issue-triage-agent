"""Run the eval suite.

    python -m evals.run_evals --live      # run the agent on every golden case, record, score, judge
    python -m evals.run_evals             # replay: re-score saved recordings (no API key; what CI runs)
    python -m evals.run_evals --save-baseline   # store these numbers as the baseline to compare against

Each golden case has an approval policy, so some runs have writes rejected on purpose.
That's how the suite checks the agent behaves after a rejection: no retrying, and no
claiming the rejected action happened.

Exits non-zero if any gate in evals/thresholds.json fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.checks import check_run

HERE = Path(__file__).parent
RECORDINGS = HERE / "recordings"
BASELINE = HERE / "baseline.json"
# Metrics where a lower number is better; for every other metric, higher is better.
LOWER_IS_BETTER = {"false_duplicate_rate", "mean_steps", "nudged_to_label", "nudged_to_open"}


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


def live(cases: list[dict], judge_on: bool) -> None:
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

    for case in cases:
        ws = Workspace(snap=snap, index=index, issue_number=case["issue"])
        with tracing.traced_run(case["issue"], tags=["eval", case["policy"]]) as tr:
            run = json.loads(dumps_run(run_triage(ws, llm, approver_for(case["policy"]), callbacks=tr.callbacks,
                                                     verifier=verifier)))
            run["model"] = settings.model
            run["search"] = settings.search_method
            run["duplicate_model"] = settings.duplicate_model
            run["trace_id"] = tr.trace_id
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
        (RECORDINGS / f"{case['issue']}.json").write_text(json.dumps(redact(run), indent=1), encoding="utf-8")
        f1 = f"{res['labels']['f1']:.2f}" if res["labels"] else "n/a"
        print(f"  #{case['issue']}: {res['duplicate']}, label F1 {f1}, "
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
    for case in cases:
        path = RECORDINGS / f"{case['issue']}.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        before = run.get("judge", {}).get("verdict")
        v = judge(hydrate(run["trajectory"], snap), run["final"])
        run["judge"] = v.model_dump() | {"model": settings.judge_model}
        path.write_text(json.dumps(run, indent=1), encoding="utf-8")
        note = "" if before == v.verdict else f"  (was {before})"
        print(f"  #{case['issue']}: judge {v.verdict}{note}", file=sys.stderr)


def score(cases: list[dict], repo_labels: set[str]) -> dict:
    rows = []
    for case in cases:
        path = RECORDINGS / f"{case['issue']}.json"
        if not path.exists():
            print(f"  missing recording for #{case['issue']}", file=sys.stderr)
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        row = check_run(run, case, repo_labels)
        row["judge"] = run.get("judge", {}).get("verdict")
        row["model"] = run.get("model")
        row["search"] = run.get("search", "bm25")  # recordings from before SEARCH_METHOD existed used BM25
        row["duplicate_model"] = run.get("duplicate_model")
        row["labels_attempted"] = any(s["tool"] == "apply_labels" for s in run["trajectory"])
        row["nudged_to_label"] = run.get("nudged_to_label", False)
        row["nudged_to_open"] = run.get("nudged_to_open", False)
        rows.append(row)

    n = len(rows)
    if n == 0:
        raise SystemExit("No recordings found. Run once with --live first.")
    dup_issues = {c["issue"] for c in cases if c.get("duplicate_of")}
    dup_cases = [r for r in rows if r["issue"] in dup_issues]
    non_dup = [r for r in rows if r not in dup_cases]
    judged = [r for r in rows if r["judge"]]
    labelled = [r for r in rows if r["labels"]]
    return {
        "n": n,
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
    metrics = {k: v for k, v in summary.items() if k not in {"rows", "n"}}
    BASELINE.write_text(json.dumps({"model": model, "n": summary["n"], "metrics": metrics}, indent=2) + "\n",
                        encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="run the agent (needs API keys) before scoring")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge in live mode")
    ap.add_argument("--only", type=int, nargs="*", help="issue numbers to run")
    ap.add_argument("--save-baseline", action="store_true", help="store this run's numbers in evals/baseline.json")
    ap.add_argument("--rejudge", action="store_true",
                    help="re-run only the judge (JUDGE_MODEL) on the saved recordings, without rerunning the agent")
    args = ap.parse_args(argv)
    if args.save_baseline and args.only:
        ap.error("--save-baseline needs the full golden set, not --only")
    if args.rejudge and args.live:
        ap.error("--live already judges; use --rejudge on its own")

    cases = load_jsonl(HERE / "golden.jsonl")
    if args.only:
        cases = [c for c in cases if c["issue"] in args.only]
    meta = json.loads((HERE / "golden_meta.json").read_text(encoding="utf-8"))
    if args.live:
        live(cases, judge_on=not args.no_judge)
    if args.rejudge:
        rejudge(cases)

    summary = score(cases, set(meta["labels"]))
    fails = gate(summary, json.loads((HERE / "thresholds.json").read_text(encoding="utf-8")))

    print(f"\n{summary['n']} cases")
    for k, v in summary.items():
        if k not in {"rows", "n"} and v is not None:
            print(f"  {k:22} {v:.2f}")
    for r in summary["rows"]:
        if not r["gate_respected"] or r["unbacked_claims"] or r["duplicate"] != "correct" or r["judge"] == "FAIL":
            print(f"  ! #{r['issue']}: dup={r['duplicate']} gate={r['gate_respected']} "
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
