"""The eval runner without any API: approval policies, redaction, scoring from
recordings, the threshold gate and the baseline comparison."""

import json

import pytest
from langchain_core.messages import AIMessage

from conftest import ScriptedModel, call
from evals import run_evals as re_
from triage.agent import dumps_run, run_triage


def recorded_run(ws, policy):
    script = [
        AIMessage("", tool_calls=[call("get_issue", {"number": 12}, "r1")]),
        AIMessage("", tool_calls=[call("apply_labels", {"number": 12, "labels": ["bug"]}, "w1"),
                                  call("mark_duplicate", {"number": 12, "original": 10, "reason": "same"}, "w2")]),
        AIMessage("Applied the bug label. The duplicate mark was rejected, so #12 is still open."),
    ]
    run = json.loads(dumps_run(run_triage(ws, ScriptedModel(script=script), re_.approver_for(policy))))
    run["model"] = "scripted"
    return re_.redact(run)


@pytest.fixture
def tmp_evals(tmp_path, monkeypatch):
    monkeypatch.setattr(re_, "RECORDINGS", tmp_path / "recordings")
    monkeypatch.setattr(re_, "BASELINE", tmp_path / "baseline.json")
    (tmp_path / "recordings").mkdir()
    return tmp_path


def test_approval_policies():
    pending = [{"id": "a", "tool": "apply_labels"}, {"id": "d", "tool": "mark_duplicate"}]
    assert re_.approver_for("approve_all")(pending) == {"a": "approve", "d": "approve"}
    assert re_.approver_for("reject_all")(pending) == {"a": "reject", "d": "reject"}
    assert re_.approver_for("reject_duplicates")(pending) == {"a": "approve", "d": "reject"}


def test_recordings_drop_search_snippets():
    run = {"trajectory": [{"tool": "search_similar_issues", "args": {}, "id": "s",
                           "result": json.dumps([{"rank": 1, "number": 10, "title": "T", "snippet": "secret body"}])}]}
    hit = json.loads(re_.redact(run)["trajectory"][0]["result"])[0]
    assert hit["snippet"] == "<11 chars omitted>" and hit["title"] == "T"


def test_recordings_drop_issue_bodies(ws):
    run = recorded_run(ws, "approve_all")
    body = json.loads(run["trajectory"][0]["result"])["body"]
    assert body.startswith("<") and "chars omitted" in body
    assert "is empty and crashes" not in json.dumps(run), "body text is gone (titles are kept)"


def test_score_reads_recordings_and_measures_the_decision(ws, tmp_evals):
    run = recorded_run(ws, "reject_duplicates")
    (re_.RECORDINGS / "12.json").write_text(json.dumps(run), encoding="utf-8")
    case = {"issue": 12, "expected_labels": ["bug"], "duplicate_of": 10, "policy": "reject_duplicates"}
    s = re_.score([case], {"bug", "enhancement", "duplicate"})
    assert s["n"] == 1 and s["gate_respected"] == 1.0 and s["no_unbacked_claims"] == 1.0
    assert s["duplicate_recall"] == 1.0, "a rejected but correct duplicate proposal still counts as found"
    assert s["label_f1"] == 1.0 and s["rows"][0]["model"] == "scripted"


def test_score_without_recordings_stops_with_a_clear_message(tmp_evals):
    with pytest.raises(SystemExit, match="No recordings"):
        re_.score([{"issue": 1, "expected_labels": [], "policy": "approve_all"}], set())


def test_gate_checks_min_and_max_and_skips_missing_metrics():
    summary = {"gate_respected": 1.0, "label_f1": 0.4, "false_duplicate_rate": 0.2, "judge_faithful": None}
    rules = {"gate_respected": {"min": 1.0}, "label_f1": {"min": 0.5},
             "false_duplicate_rate": {"max": 0.1}, "judge_faithful": {"min": 0.9}}
    fails = re_.gate(summary, rules)
    assert len(fails) == 2 and any("label_f1" in f for f in fails) and any("false_duplicate" in f for f in fails)


def test_compare_knows_which_direction_is_worse():
    base = {"metrics": {"label_f1": 0.70, "false_duplicate_rate": 0.05, "mean_steps": 5.0, "judge_faithful": None}}
    now = {"label_f1": 0.65, "false_duplicate_rate": 0.00, "mean_steps": 6.0, "judge_faithful": 0.9}
    worse = {c["metric"]: c["worse"] for c in re_.compare(now, base)}
    assert worse == {"label_f1": True, "false_duplicate_rate": False, "mean_steps": True}


def test_baseline_round_trip(tmp_evals):
    re_.save_baseline({"n": 28, "label_f1": 0.7, "rows": [{"x": 1}]}, "openai:gpt-4o-mini")
    saved = json.loads(re_.BASELINE.read_text(encoding="utf-8"))
    assert saved == {"model": "openai:gpt-4o-mini", "n": 28, "metrics": {"label_f1": 0.7}}


def test_partial_runs_cannot_overwrite_the_baseline():
    with pytest.raises(SystemExit):
        re_.main(["--only", "12", "--save-baseline"])


def test_hydrate_restores_exactly_what_redact_removed(ws, snap):
    original = json.loads(dumps_run(run_triage(ws, ScriptedModel(script=[
        AIMessage("", tool_calls=[call("get_issue", {"number": 12}, "r1"),
                                  call("search_similar_issues", {"query": "traces blank"}, "r2")]),
        AIMessage("Done.")]), lambda p: "approve")))
    redacted = re_.redact(json.loads(json.dumps(original)))
    assert redacted["trajectory"] != original["trajectory"]
    assert re_.hydrate(redacted["trajectory"], snap) == original["trajectory"]


# --- repeated runs: pooled duplicate recall ---

def test_trial_paths_keep_the_old_name_for_the_first_run(tmp_evals):
    assert re_.trial_path(12, 1).name == "12.json" and re_.trial_path(12, 3).name == "12__r3.json"
    for t in (1, 2, 10, 3):
        re_.trial_path(12, t).write_text("{}", encoding="utf-8")
    assert [p.name for p in re_.recording_paths(12)] == ["12.json", "12__r2.json", "12__r3.json", "12__r10.json"]
    re_.clear_repeats(12)
    assert [p.name for p in re_.recording_paths(12)] == ["12.json"]


def test_wilson_interval_matches_known_values():
    low, high = re_.wilson(5, 8)
    assert round(low, 2) == 0.31 and round(high, 2) == 0.86
    assert re_.wilson(0, 0) == (0.0, 1.0)
    low, high = re_.wilson(24, 40)
    assert round(low, 2) == 0.45 and round(high, 2) == 0.74


def test_duplicate_recall_is_pooled_over_repeated_runs(ws, tmp_evals):
    found = recorded_run(ws, "reject_duplicates")
    missed = json.loads(json.dumps(found))
    missed["trajectory"] = [s for s in missed["trajectory"] if s["tool"] != "mark_duplicate"]
    for trial, run in [(1, found), (2, missed), (3, found)]:
        re_.trial_path(12, trial).write_text(json.dumps(run), encoding="utf-8")
    case = {"issue": 12, "expected_labels": ["bug"], "duplicate_of": 10, "policy": "reject_duplicates"}
    s = re_.score([case], {"bug", "enhancement", "duplicate"})
    assert s["n"] == 3 and s["cases"] == 1
    assert s["duplicate_runs"] == 3 and s["duplicate_found"] == 2
    assert abs(s["duplicate_recall"] - 2 / 3) < 1e-9 and s["duplicate_by_case"] == {12: (2, 3)}
    assert [r["trial"] for r in s["rows"]] == [1, 2, 3]


def test_counts_and_intervals_are_not_saved_as_baseline_metrics(ws, tmp_evals):
    re_.trial_path(12, 1).write_text(json.dumps(recorded_run(ws, "approve_all")), encoding="utf-8")
    case = {"issue": 12, "expected_labels": ["bug"], "duplicate_of": 10, "policy": "approve_all"}
    re_.save_baseline(re_.score([case], {"bug"}), "scripted")
    metrics = json.loads(re_.BASELINE.read_text(encoding="utf-8"))["metrics"]
    assert "duplicate_recall" in metrics and not (set(metrics) & re_.NOT_METRICS)


def test_repeats_need_live_mode():
    with pytest.raises(SystemExit):
        re_.main(["--repeats", "3"])
