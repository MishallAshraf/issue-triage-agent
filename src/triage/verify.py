"""A second opinion on duplicates, from a stronger model.

The triage agent runs on a small, cheap model. In testing it swung between missing
clear duplicates and marking related-but-different issues as duplicates. Instead of
tuning its prompt on the 28 eval cases, every `mark_duplicate` it proposes is checked
by a stronger model that reads both full issues. A proposal it judges different is
dropped before a human is asked. Set DUPLICATE_MODEL to turn this on.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .data import Issue

RUBRIC = """You decide whether a new GitHub issue is a DUPLICATE of an earlier one.

DUPLICATE means maintainers would close the new issue and point to the earlier one, because the earlier issue already covers what the new one reports or asks for. The wording can differ completely. This includes:
- both report the same bug or ask for the same change
- the earlier issue is an umbrella or tracking issue (often titled with an umbrella, "tracking" or "epic") whose scope includes the new issue's problem, even if it also covers other things

NOT a duplicate:
- they touch the same area, component or feature, but describe different problems
- the new issue asks for more than the earlier one covers
- the same change for a different package, language, SDK or platform (for example Python and TypeScript), which needs its own fix
- one is a follow-up, regression or side effect of the other

An issue with an empty or very short body is judged from its title, labels and whatever text it has. A missing body is not by itself a reason to answer NOT a duplicate.

If you have read both and still can't tell, answer NOT a duplicate: a wrong duplicate close hides a real problem from maintainers.

Give one or two sentences of reasoning first, then the decision."""


class DuplicateVerdict(BaseModel):
    reasoning: str = Field(description="One or two sentences.")
    duplicate: bool


def _show(label: str, iss: Issue, limit: int = 3000, with_labels: bool = False) -> str:
    # Labels only for the earlier issue: the new issue's own labels (maintainers' answer,
    # "duplicate" included) are hidden, as they are from the agent.
    labels = f"\nLabels: {', '.join(iss.labels) or 'none'}" if with_labels else ""
    body = iss.body[:limit] if iss.body.strip() else "(no body)"
    return f"{label} #{iss.number} (opened {iss.created_at[:10]}): {iss.title}{labels}\n\n{body}"


class DuplicateVerifier:
    def __init__(self, llm, name: str = ""):
        self.name = name
        # JSON-schema mode: some providers (Claude Sonnet 5.5 via OpenRouter) refuse the forced
        # tool choice that function-calling mode relies on.
        self.llm = llm.with_structured_output(DuplicateVerdict, method="json_schema")

    def __call__(self, new: Issue, earlier: Issue) -> DuplicateVerdict:
        text = _show("NEW ISSUE", new) + "\n\n---\n\n" + _show("EARLIER ISSUE", earlier, with_labels=True)
        return self.llm.invoke([("system", RUBRIC), ("human", text)])
