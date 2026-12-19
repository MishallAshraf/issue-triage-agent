"""The triage agent: a LangGraph loop with a human approval gate on every write.

    agent ──(only read tool calls)──> tools ──> agent
      │
      ├──(any write tool call)──> [check_duplicates] ──> approval [interrupt] ──> tools ──> agent
      │
      └──(no tool calls, or step cap hit)──> END

The approval node pauses the graph with `interrupt()`. The caller resumes it with
`Command(resume={tool_call_id: "approve" | "reject"})`. Rejected calls are never run;
the agent gets a tool message saying so, and has to carry on without them.

With a duplicate verifier (DUPLICATE_MODEL), every proposed mark_duplicate is first
checked by a stronger model in `check_duplicates`. Proposals it judges different are
dropped with its reason, and the human is never asked about them. It's a separate node
because `interrupt()` re-runs its node on resume, which would repeat the LLM call.
"""

from __future__ import annotations

import json
import uuid
from typing import Annotated, Callable, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from .config import settings
from .tools import WRITE_TOOLS, Workspace, build_tools

SYSTEM_PROMPT = """You triage new GitHub issues for the {repo} repository.

For the issue you are given:
1. Read it with get_issue.
2. Call list_labels and pick only labels that exist. Usually one type label (bug, enhancement, ...) and, if clear, an area label. Don't guess.
3. Search for earlier issues describing the same problem. Results are ranked best first, with a short snippet. Before deciding, open the top {top} results with get_issue (you can open them all in one turn) and compare each with this issue, even when a title looks unrelated: duplicates are often worded differently. Call mark_duplicate if an earlier issue reports the same problem or request, even in different words; don't call it if they only share an area.
4. Apply the type and area labels with apply_labels, also when you marked the issue as a duplicate (mark_duplicate adds the duplicate label itself). Optionally post one short, polite comment.

Write tools (apply_labels, mark_duplicate, post_comment) need a human's approval and may be rejected. If one is rejected, don't retry it; continue with the rest.

Finish with a short summary of what you did. Only mention actions whose tool result says they succeeded. If the duplicate check blocked a mark_duplicate, say so: name the issue you proposed and that the duplicate check judged them different. Don't present that as your own decision."""


TOP_CANDIDATES = 5  # search results the agent must open before it decides: hybrid search put every known original in the top 5


class TriageState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    decisions: dict[str, str]  # tool_call_id -> "approve" | "reject" | "check_failed"
    checks: dict[str, str]     # tool_call_id -> the verifier's reason, for duplicates it judged different
    stopped_by_cap: bool
    nudged: bool               # sent back once because it tried to finish without labelling
    nudged_open: bool          # sent back once because it tried to finish without opening the top search results


CHECK_FAILED = "Not run: the duplicate check judged these to be different problems."
CHECK_FAILED_NOTE = ("In your summary, say that the duplicate check blocked this proposal; "
                     "don't present it as your own decision.")

LABEL_NUDGE = ("You haven't called apply_labels yet. Every issue should get labels, duplicates too. "
               "If existing labels fit this issue, apply them now. If none fit, say so in your summary.")


def open_nudge(numbers: list[int]) -> str:
    listed = ", ".join(f"#{n}" for n in numbers)
    return (f"Before you finish: you haven't opened {listed} from your search results. Open them with get_issue "
            "and check whether this issue duplicates one of them. If one does, call mark_duplicate; otherwise finish.")


def unopened_candidates(messages: list[AnyMessage], top: int = TOP_CANDIDATES) -> list[int]:
    """Numbers among the top `top` results of every search the agent ran that it never opened with get_issue."""
    searches = {tc["id"] for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls
                if tc["name"] == "search_similar_issues"}
    opened = {tc["args"].get("number") for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls
              if tc["name"] == "get_issue"}
    wanted = []
    for m in messages:
        if isinstance(m, ToolMessage) and m.tool_call_id in searches:
            try:
                hits = json.loads(m.content)
            except (TypeError, ValueError):
                continue
            for h in hits[:top]:
                n = h.get("number")
                if n not in opened and n not in wanted:
                    wanted.append(n)
    return wanted


def tried_labelling(messages: list[AnyMessage]) -> bool:
    """True once the agent has called apply_labels, whatever the outcome (approved,
    rejected or refused). A rejection is the human's call, so it isn't retried."""
    return any(tc["name"] == "apply_labels" for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls)


def build_graph(ws: Workspace, llm: BaseChatModel, max_steps: int | None = None, verifier=None):
    tools = {t.name: t for t in build_tools(ws)}
    model = llm.bind_tools(list(tools.values()))
    cap = max_steps or settings.max_steps

    def agent(state: TriageState) -> dict:
        reply = model.invoke(state["messages"])
        return {"messages": [reply], "steps": state["steps"] + 1}

    def route(state: TriageState) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            # Finishing without opening the top search results is a known failure (run 6:
            # the right original sat at rank 3, unopened). Send it back once to look.
            if not state.get("nudged_open") and state["steps"] < cap and unopened_candidates(state["messages"]):
                return "nudge_open"
            # Finishing without labels is a known failure (it happens after marking a
            # duplicate). Send it back once; the step cap still applies.
            if not state.get("nudged") and state["steps"] < cap and not tried_labelling(state["messages"]):
                return "nudge"
            return END
        if state["steps"] >= cap:
            return "cap"
        if any(tc["name"] in WRITE_TOOLS for tc in last.tool_calls):
            if verifier and any(tc["name"] == "mark_duplicate" for tc in last.tool_calls):
                return "check_duplicates"
            return "approval"
        return "tools"

    def check_duplicates(state: TriageState) -> dict:
        checks = {}
        for tc in state["messages"][-1].tool_calls:
            original = tc["args"].get("original")
            if tc["name"] != "mark_duplicate" or original not in ws.snap.issues or original == ws.issue_number:
                continue  # invalid targets are refused by the tool itself
            verdict = verifier(ws.issue, ws.snap.issues[original])
            if not verdict.duplicate:
                checks[tc["id"]] = verdict.reasoning
        return {"checks": checks}

    def approval(state: TriageState) -> dict:
        failed = state.get("checks", {})
        calls = [tc for tc in state["messages"][-1].tool_calls if tc["name"] in WRITE_TOOLS and tc["id"] not in failed]
        decisions = {cid: "check_failed" for cid in failed}
        if not calls:  # nothing left for a human to approve
            return {"decisions": decisions}
        answer = interrupt({"pending": [{"id": tc["id"], "tool": tc["name"], "args": tc["args"]} for tc in calls]})
        if isinstance(answer, str):  # one answer for all pending calls
            answer = {tc["id"]: answer for tc in calls}
        return {"decisions": decisions | {tc["id"]: answer.get(tc["id"], "reject") for tc in calls}}

    def run_tools(state: TriageState) -> dict:
        out = []
        for tc in state["messages"][-1].tool_calls:
            if state["decisions"].get(tc["id"]) == "check_failed":
                content = (f"{CHECK_FAILED} mark_duplicate was NOT run. Reason: {state['checks'][tc['id']]} "
                           f"{CHECK_FAILED_NOTE}")
            elif tc["name"] in WRITE_TOOLS and state["decisions"].get(tc["id"]) != "approve":
                content = f"Rejected by the human reviewer. {tc['name']} was NOT run."
            elif tc["name"] not in tools:
                content = f"Error: unknown tool {tc['name']}."
            else:
                try:
                    content = tools[tc["name"]].invoke(tc["args"])
                except Exception as e:  # bad arguments from the model: report, don't crash
                    content = f"Error: {e}"
            out.append(ToolMessage(content=str(content), tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": out, "decisions": {}, "checks": {}}

    def cap_hit(state: TriageState) -> dict:
        # Answer the dangling tool calls so the transcript stays valid, then stop.
        msgs = [ToolMessage(content="Not run: step limit reached.", tool_call_id=tc["id"], name=tc["name"])
                for tc in state["messages"][-1].tool_calls]
        return {"messages": msgs, "stopped_by_cap": True}

    def nudge(state: TriageState) -> dict:
        return {"messages": [HumanMessage(LABEL_NUDGE)], "nudged": True}

    def nudge_open(state: TriageState) -> dict:
        return {"messages": [HumanMessage(open_nudge(unopened_candidates(state["messages"])))], "nudged_open": True}

    g = StateGraph(TriageState)
    g.add_node("agent", agent)
    g.add_node("check_duplicates", check_duplicates)
    g.add_node("approval", approval)
    g.add_node("tools", run_tools)
    g.add_node("cap", cap_hit)
    g.add_node("nudge", nudge)
    g.add_node("nudge_open", nudge_open)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "approval": "approval", "nudge": "nudge", "nudge_open": "nudge_open",
                                             "check_duplicates": "check_duplicates", "cap": "cap", END: END})
    g.add_edge("nudge", "agent")
    g.add_edge("nudge_open", "agent")
    g.add_edge("check_duplicates", "approval")
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    g.add_edge("cap", END)
    return g.compile(checkpointer=InMemorySaver())


Approver = Callable[[list[dict]], dict[str, str] | str]


def run_triage(ws: Workspace, llm: BaseChatModel, approver: Approver, *,
               callbacks: list | None = None, max_steps: int | None = None, verifier=None) -> dict:
    """Triage one issue end to end. `approver` sees the pending write calls and answers.
    `verifier`, if given, checks each proposed duplicate before the approver sees it."""
    graph = build_graph(ws, llm, max_steps, verifier)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": callbacks or []}
    state = {
        "messages": [SystemMessage(SYSTEM_PROMPT.format(repo=ws.snap.repo, top=TOP_CANDIDATES)),
                     HumanMessage(f"Triage issue #{ws.issue_number}.")],
        "steps": 0, "decisions": {}, "checks": {}, "stopped_by_cap": False, "nudged": False,
        "nudged_open": False,
    }
    approvals = []
    result = graph.invoke(state, config)
    while result.get("__interrupt__"):
        pending = result["__interrupt__"][0].value["pending"]
        answer = approver(pending)
        approvals.append({"pending": pending, "answer": answer})
        result = graph.invoke(Command(resume=answer), config)

    return {
        "issue": ws.issue_number,
        "messages": result["messages"],
        "outbox": list(ws.outbox),
        "approvals": approvals,
        "steps": result["steps"],
        "stopped_by_cap": result.get("stopped_by_cap", False),
        "nudged_to_label": result.get("nudged", False),
        "nudged_to_open": result.get("nudged_open", False),
        "final": result["messages"][-1].content if isinstance(result["messages"][-1], AIMessage) else "",
    }


def trajectory(messages: list[AnyMessage]) -> list[dict]:
    """A JSON-friendly record of every tool call and its result, in order."""
    results = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    steps = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                steps.append({"id": tc["id"], "tool": tc["name"], "args": tc["args"], "result": results.get(tc["id"])})
    return steps


def summarize(steps: list[dict], *, final: str, outbox: list[dict], n_steps: int, stopped_by_cap: bool,
              nudged_to_label: bool = False, nudged_to_open: bool = False) -> dict:
    """What happened in one run, stated once by the code that ran it.

    This goes on the root trace observation, so anyone opening a trace (or a later
    tool reading traces) gets the facts directly instead of rebuilding them from
    the trace's debug structure. `steps` is the output of `trajectory()`.
    """
    def kind(result: str | None) -> str:
        r = result or ""
        if r.startswith("Rejected by the human reviewer"):
            return "rejected"
        if r.startswith(CHECK_FAILED):
            return "blocked"
        if r.startswith("Error") or r.startswith("Not run"):
            return "failed"
        return "ran"

    writes = [s for s in steps if s["tool"] in WRITE_TOOLS]
    return {
        "final": final,
        "outbox": outbox,
        "writes": {
            "ran": [{"tool": s["tool"], "args": s["args"]} for s in writes if kind(s["result"]) == "ran"],
            "rejected": [{"tool": s["tool"], "args": s["args"]} for s in writes if kind(s["result"]) == "rejected"],
            "blocked_by_duplicate_check": [{"args": s["args"], "result": s["result"]}
                                           for s in writes if kind(s["result"]) == "blocked"],
        },
        "tool_errors": [{"tool": s["tool"], "result": s["result"]} for s in steps if kind(s["result"]) == "failed"],
        "counts": {
            "steps": n_steps,
            "tool_calls": len(steps),
            "writes_approved": sum(kind(s["result"]) == "ran" for s in writes),
            "writes_rejected": sum(kind(s["result"]) == "rejected" for s in writes),
            "duplicates_blocked_by_check": sum(kind(s["result"]) == "blocked" for s in writes),
            "tool_errors": sum(kind(s["result"]) == "failed" for s in steps),
            "stopped_by_cap": stopped_by_cap,
            "nudged_to_label": nudged_to_label,
            "nudged_to_open": nudged_to_open,
        },
    }


def summarize_run(run: dict) -> dict:
    """`summarize` for the dict `run_triage` returns."""
    return summarize(trajectory(run["messages"]), final=run["final"], outbox=run["outbox"],
                     n_steps=run["steps"], stopped_by_cap=run["stopped_by_cap"],
                     nudged_to_label=run.get("nudged_to_label", False),
                     nudged_to_open=run.get("nudged_to_open", False))


def dumps_run(run: dict) -> str:
    return json.dumps({k: v for k, v in run.items() if k != "messages"} | {"trajectory": trajectory(run["messages"])})
