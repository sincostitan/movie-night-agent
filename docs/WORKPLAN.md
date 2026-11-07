# Work plan

## Roles

The split follows the grading: report 50%, code + demo 30%, presentation 20%.
Evaluation feeds half the report, so it has a full owner from day one, not at the end.

### A. Agent engineer → code (30%), report "Agent design"

Owns `agent/`: extract, conflicts, filter, ratings, retrieve, choose, verify, relax, memory, orchestrator, prompts.

- Implement `ratings` + `filter.violations` first. Everyone depends on them.
- Then `llm.py` with the chosen provider + `FakeLLM`, then extract → choose → verify → orchestrator.
- Tune prompts using the eval runner, not by eye.
- Writes **Agent design** (the pipeline, schemas, retry policy, and why each design choice was made).

### B. Evaluation lead → report "Task description", "Evaluation metrics", "How well it works" (largest share of the 50%)

Owns `eval/`, `tests/` contract tests, and the frozen data snapshot.

- Run `data/fetch_tmdb.py` once and publish the snapshot. Report coverage (reviews, ratings, runtime).
- Write the 30-50 test cases with **gold** constraints, about 30% conflict/impossible/multi-turn.
  A second person checks every gold label.
- Build baseline, metrics, judge, runner. Hand-label ~20 picks for judge agreement.
- Run agent vs no-verifier vs baseline. Build the results tables and charts, and do an error analysis
  with 5-10 failure cases taken from traces.
- Writes the evaluation sections and the results discussion.

### C. Demo + integration → demo (part of 30%), presentation (20%), report editor

Owns `app/`, `data/build_index.py`, repo setup, README, and assembling the final PDF.

- Build the index from the snapshot. Write the Streamlit page: chat, cards, feedback buttons, trace panel.
- Integrate A's agent with the demo end to end. Keep `main` runnable.
- Prepare 2-3 scripted demo conversations (the running example, a conflict, an impossible request).
- Lead the 10-minute presentation. Edit the report into one voice and write
  "Members and contributions".

## Report sections → owner → source

| section | owner | built from |
|---|---|---|
| Members and contributions | C | this file + git history |
| Task description | B | README pitch, test-set categories |
| Evaluation metrics | B | `eval/metrics.py` docstring, ARCHITECTURE §8 |
| Agent design | A | ARCHITECTURE §1-7, diagrams |
| How well the system works | B (+A for error causes) | `eval/results/`, traces |

## Milestones

| when | milestone |
|---|---|
| Week 1 | Skeleton reviewed; open decisions in ARCHITECTURE §9 settled; LLM provider chosen; data snapshot fetched |
| Week 2 | filter/verify implemented with tests passing; baseline + first 15 test cases; index built; app shows dummy cards |
| Week 3 | Full agent loop runs end to end; eval runner produces `summary.md` for all 3 systems |
| Week 4 | Memory/feedback in demo; 30-50 test cases final; prompt tuning against eval |
| Week 5 | Final eval run (frozen); report draft; slides; demo rehearsal |
| Week 6 | Report final (PDF); presentation |

Adjust the weeks to the actual deadline.

## Interfaces between people

- A ↔ B: `agent/schemas.py`, `filter.violations()`, `Trace`. B's metrics read only these.
- A ↔ C: `MovieAgent.recommend()` / `handle_feedback()` returning `(AgentResult, Trace)`.
- B ↔ C: the data snapshot and `eval/results/<run>/summary.md` → README / slides.
