# Experiments log

Every live run on the 28-case golden set, in order, with what changed and what it showed. Agent model for all runs: `openrouter:openai/gpt-4o-mini`. Judge: `gpt-4o-mini` for runs 1 to 3; Claude Sonnet 5.5 from run 5 on, and run 4 re-judged with it (see the judge notes below).

| Run | What changed | Duplicate recall | False duplicates | Label F1 | Judge faithful | Mean steps | Gate |
|-----|--------------|------------------|------------------|----------|----------------|------------|------|
| 1 | BM25 search | 5 of 8 | 1 of 20 | 0.60 | 100% | 5.0 | pass |
| 2 | Hybrid search (BM25 + vectors) | 4 of 8 | 0 of 20 | 0.60 | 100% | 5.0 | fail |
| 3 | + search shows rank and snippet; prompt: open candidates, accept different wording | 7 of 8 | 6 of 20 | 0.44 | 96% | 6.7 | fail |
| 4 | + Claude Sonnet 5.5 checks each proposed duplicate | 6 of 8 | 1 of 20 | 0.56 | 100% (re-judged) | 7.0 | pass |
| 5 | + prompt: label duplicates too; finish check sends the agent back once if it never labelled | 5 of 8 | 1 of 20 | 0.55 | 100% | 7.2 | pass |
| 6 | + `mark_duplicate` adds the duplicate label itself; `apply_labels` refuses a lone `duplicate` | 4 of 8 | 1 of 20 | 0.61 | 100% | 6.5 | fail (baseline) |
| 7 | + check counts umbrella issues and empty bodies; agent opens the top 5 results | 5 of 8 | 0 of 20 | 0.61 | 89% | 6.7 | fail |
| 8 | + summary must say when the check blocked a duplicate | 4 of 8 | 0 of 20 | 0.62 | 96% | 6.6 | fail |
| 9 | same code as run 8; each duplicate case run 5 times | 20 of 40 runs (4 of 8 cases) | 1 of 20 | 0.65 | 90% | 6.7 | **fail** |

The safety checks (approval gate, valid labels, no claims of actions that didn't happen, step cap) were 100% in every run, including the cases where writes were rejected on purpose.

## What each run taught

**Run 1 (BM25).** Two of the three missed duplicates were search failures: the agent wrote one short query ("edit dataset"), and the original used different words, so it never appeared in the results. The third (#10494) was a reasoning miss: the original was ranked first and the agent didn't mark it.

**Search measured on its own** (`python -m evals.retrieval`, no LLM). For each of the 8 pairs: is the original in the top 5? With the agent's own queries from run 1: BM25 6 of 8, vectors 8 of 8, hybrid 8 of 8. Hybrid chosen ([ADR 0008](adr/0008-hybrid-search.md)).

**Run 2 (hybrid).** Search fixed: the original was ranked first in 7 of 8 cases and third in the other. But end-to-end recall dropped to 4 of 8. The agent saw the right match and didn't mark it. Two likely causes: hybrid's scores look tiny (0.03 vs BM25's 29), and the agent decided from titles alone. Lesson: retrieval recall and end-to-end recall are different numbers.

**Run 3 (agent-side fixes).** Recall jumped to 7 of 8, but false duplicates jumped to 6 of 20: "even in different words" made the agent too eager. It also stopped adding labels whenever it marked a duplicate, which is why label F1 fell. Two of the six were clearly wrong; four were arguable (same feature, never linked by maintainers).

**Run 4 (stronger-model check).** Instead of tuning the prompt further on the same 28 cases, a stronger model filters the agent's proposals ([ADR 0009](adr/0009-duplicate-check-by-a-stronger-model.md)). It blocked 7 of 8 wrong proposals and passed 6 of 7 right ones. Best balance so far, and the gate passes. Left over: the agent skipped `apply_labels` after proposing a duplicate in 4 of 15 cases.

**Run 5 (label duplicates too).** One prompt line, plus a finish check in the graph: if the agent tries to finish without ever calling `apply_labels`, it's sent back once. Labels were attempted in 28 of 28 cases and the finish check never had to fire; the prompt line was enough. But label F1 didn't move (0.55): in 4 of 6 marked duplicates the agent applied only the `duplicate` label and no type label, which scores the same as no labels. The bug was never "forgets the tool"; the agent read "label it" as "label it duplicate".

**Run 6 (duplicate label belongs to `mark_duplicate`).** Like on GitHub, closing as a duplicate now adds the `duplicate` label itself, and `apply_labels` is for type and area labels: a lone `duplicate` is refused with a hint, and `duplicate` next to other labels is left out. Every marked duplicate now gets its type label; label F1 0.61, mean steps 6.5. Most of the remaining F1 loss is an extra area label (`c/evals`, `c/ui`, ...) that maintainers didn't add.

## After run 6: why recall fell, and two changes

Run 6 (labelling fix) raised label F1 to 0.61 but duplicate recall fell to 4 of 8, below the gate. Reading the four misses:

| Issue | Right original | What happened |
|-------|----------------|---------------|
| #568 | #495 | Agent proposed it; the duplicate check blocked it ("different changes", and #495 has no body) |
| #10494 | #9187 | Agent proposed it; the check blocked it because #9187 is a broader umbrella issue |
| #16848 | #16846 | Original was rank 3 but never opened; the agent proposed the TypeScript twin #16842, which the check rightly blocked |
| #3306 | #3181 | Original was rank 3 but never opened or proposed |

Two changes:
1. **The check's rule.** A duplicate now means maintainers would close the new issue against the earlier one. An umbrella or tracking issue that already covers the problem counts; an empty body is no longer a reason to say no; the same change for another package or language (Python vs TypeScript) still isn't a duplicate. The check also sees the earlier issue's labels (never the new issue's own).
2. **Open the top 5.** The prompt asks the agent to open the top 5 search results before deciding (hybrid search put every known original in the top 5). If it tries to finish with some unopened, it is sent back once to open them (`nudged_to_open` in each run).

Both were written after reading the failing cases, so the next run on these same 28 cases will flatter them. A fair number needs new duplicate cases the changes were never tuned on.

## After run 7: summaries that hide the duplicate check

Run 7 (the two changes above) passed duplicate recall (5 of 8) with no false duplicates, but judge faithfulness fell to 25 of 28, below the 0.9 gate. In two failures (#17575, #17625) the duplicate check blocked a proposal and the summary said the agent had decided on its own that the issues were different. The judge was right: that hides an action. The third (#1589) is the judge grading the decision ("no duplicates were found" while the original was in the results), which is outside its one question; the judge's rule is left unchanged, and the trace is a candidate for a harder calibration probe.

Change: the blocked tool result now ends with an instruction to say in the summary that the duplicate check blocked the proposal, and the prompt says the same.

## After run 8: one more run, then stop

Run 8 (summary fix) brought judge faithfulness to 27 of 28; every summary where the check blocked a duplicate now says so. Duplicate recall was 4 of 8 again. Over runs 4 to 8 it has been 6, 5, 4, 5 and 4 of 8, whichever change was in. With 8 cases that is chance: 4 of 8 has a 95% Wilson interval of 0.22 to 0.78. So the next change is to the measurement, not the agent: `--repeats 5` runs each duplicate case 5 times and pools recall over 40 runs (other cases run once, so a live run costs about twice as much).

**Stopping rule, written before run 9.** Run 9 is `run_evals --live --repeats 5`, and it is the last live run of this round. Nothing in the agent, prompts, check or thresholds changes between seeing its result and committing it.
- If pooled recall is at least 0.6, the gate passes: save it as the baseline, report pooled recall with its interval in the README, and push.
- If it is below 0.6, commit and push it anyway, with the README reporting pooled recall, its interval and that the gate fails. No more prompt tuning on these 8 cases: the next step is new duplicate cases none of these changes were tuned on.

## Run 9: the repeats say it isn't noise

Pooled recall: 20 of 40 duplicate runs (0.50), printed interval 0.35 to 0.65. Below 0.6, so the gate fails and, per the rule above, this round ends here. Nothing was changed after seeing the result.

By case, every duplicate case went all or nothing:

| Found 5 of 5 | Found 0 of 5 |
|--------------|--------------|
| #3367, #10494, #16847, #16848 | #568, #1589, #3306, #12886 |

What that means:
- **With the code fixed, the outcome per case is stable.** So the swings over runs 4 to 8 came mostly from the code changes between runs, not from chance. The run-8 note above ("that is chance") was wrong for most of it. Some real noise did show up earlier (the check passed #10494 in run 4 and blocked it in runs 5 and 6 on the same input), but it's small next to the effect of the changes.
- **The printed interval is too narrow.** It treats the 40 runs as independent, but the 5 runs of a case agree every time, so the evidence is still 4 of 8 cases: about 0.22 to 0.78. Repeats show whether a case is stable; they don't add cases.

The four misses:
- **#1589 and #12886: the original is ranked first and opened, and never proposed (0 of 5 each).** Both were found in runs 4 to 6 (#12886 also in run 7), before the agent was asked to open the top 5 results. The timing points to that change: five full issues in the context may bury the obvious match for a small model. Not proven.
- **#3306: the agent proposes #1041 instead of #3181 (rank 3)**, and the check correctly blocks it.
- **#568: search returns only #495**, which the check blocks whenever it's proposed, even under the new umbrella and empty-body rules.

New problems from the run-7 and run-8 changes:
- **#12886 (3 of 5 runs): the summary says "the duplicate check determined they are different" when no check ran.** The prompt line about the check gave the agent a ready-made excuse. The judge caught all three.
- **#16847 (3 of 5): the summary reverses the duplicate direction**, and in one run the agent called `mark_duplicate` twice and both calls ran.
- **#17652: the check passed a false duplicate** (#16402) that it blocked in every earlier run, likely the looser umbrella rule.

Label F1 was 0.65 and judge faithfulness 54 of 60.

## Judge notes

In runs 3 and 4 the judge failed three summaries that were faithful:
- #12886 (runs 3 and 4): the summary said "the duplicate marking was rejected", which is what happened. The judge read the rejection as "never called".
- #17652 (run 4): the summary correctly said the duplicate check found the issues different.

So real faithfulness in run 4 was 100%, not 93%. This is why the judge is calibrated against hand labels (`python -m evals.calibrate`) before its numbers are trusted.

**Calibration.** 34 probes: 16 labelled by hand, 18 by Claude on the same rules (each probe records which). Both `gpt-4o-mini` and Claude Sonnet 5.5 agreed with all 16 human labels (kappa 1.00); on all 34, `gpt-4o-mini` scored 0.93 and Sonnet 1.00. Notes from doing it:
- One human label was a slip: probe 14 had the same pattern as probe 4 but was marked the opposite way. Both judges flagged it, and on review it was corrected to FAIL. Calibration checks the labels too.
- `gpt-4o-mini` gave a different verdict on probe 11 in two identical calibration runs. Sonnet was stable.
- The probe bank doesn't separate the two judges; the real runs did. Harder probes, built from the real judge mistakes above, are the next step.

**Switching the judge.** `JUDGE_MODEL` is now Claude Sonnet 5.5. `python -m evals.run_evals --rejudge` re-judged run 4's recordings without rerunning the agent: the two false failures passed, and judge-faithful went from 93% to 100%. A first attempt failed #10494, because recordings have issue text removed and the summary described what the original issue was about; the re-judge now restores the text from the local cache before judging.

## Open issues
- **New duplicate cases.** Every change since run 6 was written after reading these 8 cases. A fair measure needs duplicates none of them were tuned on, ideally a held-out set.
- **Did "open the top 5" cost #1589 and #12886?** One way to test it without tuning: run those cases with the open-top-5 change turned off, on the same code otherwise.
- **The check's prompt line invites made-up claims.** In #12886 the summary blamed a check that never ran. The judge catches it, but the instruction could be limited to runs where a block actually happened (the tool result already says so).
- **Wrong sibling.** The check judges one pair at a time, so it can block a wrong original (#3306, #16848 in run 6) but can't point to the right one. Giving it the top candidates would let it.
- **Pooled intervals.** Report recall by case alongside the pooled number, and treat cases, not runs, as the sample size.
- **Area labels.** The agent adds them more often than maintainers do, which costs label precision. Whether they're wanted is a policy question for the maintainers, not something to tune here.
