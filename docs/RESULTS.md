# Evaluation results

Run: `eval/results/20261107_195811/` (7 Nov 2026, about 1 h 25 min on a MacBook).

| setting | value |
|---|---|
| test set | `eval/testset.jsonl`, 30 cases: 10 standard, 7 conflict, 5 impossible, 4 vague, 4 multi-turn |
| systems | `baseline` (one LLM call, no catalogue), `agent_no_verifier` (full pipeline, verifier off), `agent` |
| agent LLM | `ollama/qwen3.5:9b`, seed 42, one run per case |
| judge LLM | `ollama/qwen3:4b-instruct` (a different model from the agent) |
| data | 3,000 TMDB movies, `movies_sha 9d2f013517315372`, `reviews_sha 9ad32726e15e9071` |
| raw files | `per_request.csv` (one row per system per case), `picks.csv` (one row per pick), `summary.md` |

To reproduce: set `LLM_MODE=local` in `.env` (agent `qwen3.5:9b`, judge `qwen3:4b-instruct`), then run `python -m eval.run_eval`.

## 1. Main table

| metric | baseline | agent, no verifier | agent |
|---|---|---|---|
| picks returned | 108 | 97 | 93 |
| rule violation rate ↓ | **46.3%** (50 picks) | 0% | 0% |
| made-up title rate ↓ | 3.7% (4 picks) | 0% | 0% |
| made-up quote rate ↓ | **100%** | 4.1% (4 picks) | **0%** |
| outcome accuracy ↑ | 86.7% | 100% | 100% |
| picks that rely on a loosened rule | – | – | 2.2% (2 picks, both disclosed) |
| conflict recall ↑ | – | 85.7% (6/7) | 85.7% (6/7) |
| extraction accuracy ↑ | – | 92.8% | 92.8% |
| follow-up handled ↑ | 4/4 | 4/4 | 4/4 |
| relevance, judge 1-5 ↑ | 3.82 | 4.15 | 4.01 |
| requests with a retry | 0% | 0% | 16.7% (5/30) |
| LLM calls per request | 1.2 | 2.3 | 2.4 |
| tokens per request | 643 | 5,887 | 5,942 |
| latency p50 / p95 | 19 s / 28 s | 36 s / 62 s | 59 s / 74 s |

**Metric definitions** (code in `eval/metrics.py`):

- **Rule violation:** the pick breaks a gold hard constraint (genre, runtime, year, rating),
  checked with the same `violations()` function the agent uses. A pick that only breaks a
  constraint the agent loosened *and told the user about* counts as "relaxation disclosed",
  not as a violation.
- **Made-up title:** the title is neither in the catalogue nor found by a TMDB search (±1 year).
- **Made-up quote:** the quote does not appear word for word in any TMDB review of that movie.
- **Outcome accuracy:** the system recommends when it should, and returns no results (or one
  honest pick) when the request is impossible.
- **Extraction accuracy:** share of the 6 hard-constraint fields the extract step got exactly
  equal to the hand-written gold.
- **Relevance:** the judge sees the request and the movie's facts (not the system's reason)
  and scores the fit from 1 to 5. The table shows the mean of the per-request means.

## 2. By category

Violating picks / all picks, and mean relevance.

| category | baseline | agent, no verifier | agent |
|---|---|---|---|
| standard (10) | 13/30 violate · 4.50 | 0/30 · 4.47 | 0/29 · 4.52 |
| conflict (7) | 14/21 violate · 3.43 | 0/21 · 3.24 | 0/18 · 3.33 |
| vague (4) | 0/12 violate · 5.00 | 0/12 · 5.00 | 0/12 · 5.00 |
| multi-turn (4) | 15/33 violate · 4.64 | 0/33 · 4.62 | 0/31 · 4.70 |
| impossible (5) | 8/12 violate · 1.43 | 0/1 · 2.00 | 0/3 · 1.67 |

- The baseline is worst exactly where the rules matter: **two thirds of its picks in conflict
  cases break a rule.** On vague requests (no rules to break) all three systems are equal.
- What the baseline breaks most: release year (27 times), runtime (19), age rating (13,
  including 2 unrated films for kids), and missing a required genre (8).
- On impossible requests the baseline still recommended movies in 4 of 5 cases. For example,
  for *"a G-rated horror movie released after 2023, under 60 minutes"* it suggested
  *The Boogeyman* (2023, 99 min, PG-13) and *No Good Deed* (not horror, 84 min, PG-13).

## 3. What each part of the agent contributes

**Code filtering removes rule violations.** `agent_no_verifier` already has 0% violations,
because the LLM only chooses from a shortlist that code has filtered. The verifier is a
second safety net for rules, not the main one.

**The verifier removes made-up quotes.** Without it, 4 of 97 quotes did not appear word for
word in any review of that movie (cases s007, s009, s013, s027). With the verifier, the
agent's 35 verify steps rejected 6 picks in 6 runs:

| reason | rejected picks |
|---|---|
| quote not found in the movie's reviews | 5 |
| movie id not in the shortlist (the LLM invented an id for *The Bourne Supremacy*) | 1 |

In all 6 runs at least 2 good picks remained, so the agent dropped the bad pick instead of
asking the LLM again. That is why the agent returns 93 picks against 97 for `agent_no_verifier`.

**The retry loop handles impossible requests.** All 5 retries happened on the 5 impossible
cases. The relax ladder lengthened the runtime limit (+15 min twice), moved the start year
back 5 years, or dropped the required genre, and **never loosened the age rating.** The
agent then stopped and said so: 2 cases with no results, and 3 with a single pick plus a
message about what was loosened.

**Relevance is about the same for all three systems.** Counting every pick equally, the
means are 4.31 (agent), 4.32 (no verifier) and 4.06 (baseline). Without the impossible cases
they are 4.40, 4.34 and 4.38. So the agent does not find "better taste" movies. It finds
equally relevant movies that also follow the rules and cite real reviews.

## 4. Where the agent still fails

**Missed or extra constraints in extraction (92.8% field accuracy).** Examples from the agent's traces:

| case | request | mistake | effect |
|---|---|---|---|
| s022 | "Something to watch with my kids tonight." | no age limit set (should be PG); used Animation/Family genres instead | picks happened to be family films, but **the rating guard was off**. This is the most serious miss. |
| s013, s025 | "like Deadpool…", "like Se7en…" | invented exclusions (Romance, Drama, Fantasy) | fewer candidates, no wrong picks |
| s006, s014 | "something like Harry Potter / Toy Story…" | invented "from 2000 on" | fewer candidates |
| s030 | "An action comedy under 2 hours" | did not require Action/Comedy | retrieval still found action comedies |
| s009, s026, s028 | "made after 2000" | read as 2001+ | arguably correct; the gold data uses 2000 |
| s020 | "my 5-year-old" | G instead of PG | stricter than needed, safe |

**One conflict not reported (s016).** For "between 2015 and 2005" the LLM swapped the years
itself, so code never saw a reversed range and the user was not told. The filter was correct.

**One extra conflict (s017).** The LLM flagged that *The Lord of the Rings* is far longer
than the requested 90 minutes. That is true, but the gold data didn't list it, so it counts
as a false conflict.

**Latency.** A full agent answer takes about 1 minute on a laptop. The time is in the two LLM
calls: choose (about 47 s) and extract (about 13 s). Filter, retrieve and verify together
take under 0.2 s.

## 5. Caveats (mention these in the report)

1. **The baseline cannot cite real reviews by design.** It never sees the review data, so a
   100% made-up quote rate is expected. The point is that a plain LLM *presents* invented quotes
   as real, with no warning.
2. **Baseline violations are a lower bound.** They can only be checked for titles found in the
   catalogue or on TMDB (87% of baseline picks were in the catalogue). For example, the
   baseline's documentary picks (s011) were not in the catalogue, so its 0 violations there
   mean little.
3. **Latency of agent vs. no-verifier is not a fair comparison.** For each case `agent` ran
   first and `agent_no_verifier` right after, with the same seed and often the same prompts,
   so Ollama could reuse its prompt cache. The verifier itself takes about 10 ms. Use
   the agent's numbers for the real cost.
4. **Small judge.** Relevance is scored by a 4B model. Its scores are coarse (most picks get
   5) and were not checked against human ratings. Treat differences under ~0.3 as noise.
5. **One run, 30 cases.** With a fixed seed and one repeat there is no variance estimate. Run
   `--repeats 3` if there is time before the report.
6. **Catalogue limits.** The catalogue only has movies with 500 or more TMDB votes. It has one
   documentary, so documentary requests are treated as impossible (s011).
7. **Gold data written by us.** The hard constraints for each case were written by hand. A
   few are debatable ("after 2000": 2000 or 2001).
