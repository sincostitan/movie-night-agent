# Architecture

Movie Night Agent turns a plain-language request into 2-3 movie picks that
satisfy every hard constraint. Each pick comes with a reason that quotes a real
review. The system is an agent loop: an LLM extracts constraints, code tools
filter and retrieve, a second LLM call chooses, and a code verifier accepts
the picks or sends the loop back for a retry. Session memory feeds user
feedback into the next run.

**Rule of thumb:** the LLM *proposes* and code *decides*. Hard constraints,
membership in the shortlist and quote authenticity are always checked in code.

---

## 1. Pipeline

```mermaid
flowchart TD
    U(["User prompt"]) --> E["1 Extract<br/>LLM call 1 → ExtractedRequest"]
    MEM[("Session memory<br/>seen · rejected · disliked")] -.-> E
    E --> C{"2 Conflicts?<br/>LLM-reported + code checks"}
    C -- yes --> CR["Resolve<br/>age limit wins, tell user"]
    C -- no --> F
    CR --> F["3 Hard filter<br/>pandas, exact rules"]
    DB[("movies.parquet")] --> F
    F --> R["4 Soft retrieval<br/>MiniLM over overview + review chunks"]
    IDX[("chunk index")] --> R
    R -- "≥ 2 candidates" --> CH["5 Choose and explain<br/>LLM call 2 → 2-3 picks + quotes"]
    R -- "< 2 candidates" --> RX
    CH --> V{"6 Verifier<br/>≥ 2 picks pass?"}
    V -- yes --> OUT(["Result cards + message"])
    V -- "no: picks invalid" --> RC["Re-choose with<br/>verifier feedback"]
    V -- "no: too few candidates" --> RX["Relax weakest constraint<br/>tell user"]
    RC -- "retry ≤ 2" --> CH
    RX -- "retry ≤ 2" --> F
    V -- "retries used up" --> OUT
    OUT --> FB["7 Feedback<br/>watch · seen it · not for me · free text"]
    FB --> MEM
    FB -- rerun --> E
```

| # | Step | Module | LLM? | Input → Output |
|---|------|--------|------|----------------|
| 1 | Extract | `agent/extract.py` | yes | prompt + memory → `ExtractedRequest` |
| 2 | Conflicts | `agent/conflicts.py` | no | `ExtractedRequest` + movie table → effective `HardConstraints`, `Conflict[]` |
| 3 | Hard filter | `agent/filter.py` | no | movie table + `HardConstraints` + excluded ids → filtered rows |
| 4 | Retrieve | `agent/retrieve.py` | no (local embeddings) | soft prefs + filtered rows → top-k `Candidate[]` with snippets |
| 5 | Choose | `agent/choose.py` | yes | prompt + request + candidates (+ verifier feedback) → `ChooseOutput` |
| 6 | Verify | `agent/verify.py` | no | `ChooseOutput` + candidates + constraints → `VerificationReport` |
| – | Retry policy | `agent/relax.py` | no | candidate count + report → `relax` / `rechoose` / `give_up` |
| 7 | Memory | `agent/memory.py` | no | `Feedback` → updated `SessionMemory` |
| – | Loop | `agent/orchestrator.py` | – | wires the steps, owns the retry counter |
| – | Trace | `agent/trace.py` | – | every step → `TraceEvent` |
| – | LLM client | `agent/llm.py` | – | single interface for all providers |

A normal request costs **2 LLM calls**. Each `rechoose` retry adds 1, a
`relax` retry adds 1 (choose runs again), and a JSON repair adds 1.

---

## 2. Data

Built once, offline, by `data/fetch_tmdb.py` and `data/build_index.py`.
TMDB is never called while the agent answers a request.

**`data/movies.parquet`** (one row per movie)

| column | type | notes |
|---|---|---|
| movie_id | int | TMDB id |
| title, original_title | str | |
| year | int \| null | from release_date |
| genres | list[str] | TMDB genre names |
| runtime_min | int \| null | |
| us_certification | str \| null | G / PG / PG-13 / R / NC-17; null = unrated |
| overview | str | |
| keywords | list[str] | TMDB keywords (used in retrieval text) |
| vote_average, vote_count, popularity | float/int | |
| original_language, poster_path | str | |
| n_reviews | int | |

**`data/reviews.parquet`**: review_id, movie_id, author, author_rating, content, url, created_at.

**`data/index/`**: `chunks.parquet` (chunk_id, movie_id, source = overview | review,
review_id, review_author, text) and `embeddings.npy` (float32, L2-normalised, same row order).
Chunk ids: `o_{movie_id}` and `r_{review_id}_{i}`. Reviews are split on sentence
boundaries into ~120-word chunks.

**Retrieval** runs only over chunks of movies that passed the hard filter. That is
at most a few thousand vectors, so an exact numpy dot product is enough. Movie
score = best chunk score. Only movies with at least one review chunk can be
shortlisted, because the verifier requires a review quote.

---

## 3. Step 1 schema: `ExtractedRequest` (LLM call 1 output)

Source of truth: `agent/schemas.py`. Full JSON Schema:
`python -c "from agent.schemas import ExtractedRequest as M; import json; print(json.dumps(M.model_json_schema(), indent=2))"`

```json
{
  "intent": "recommend",
  "reply": "",
  "seen_titles": [],
  "hard": {
    "include_genres": [],
    "exclude_genres": ["Fantasy"],
    "max_runtime_min": 130,
    "min_year": 2000,
    "max_year": null,
    "max_age_rating": null
  },
  "soft": {
    "mood": ["exciting", "not boring"],
    "similar_to": ["Mission: Impossible", "John Wick"],
    "description": "Fast-paced action/spy thriller to watch with a 12-year-old",
    "avoid": []
  },
  "audience": { "youngest_age": 12 },
  "conflicts": [
    {
      "kind": "rating_vs_audience",
      "message": "John Wick is rated R, but the youngest viewer is 12.",
      "resolution": "Keep the action style, only recommend PG-13 or lower.",
      "source": "llm"
    }
  ]
}
```

| field | rule |
|---|---|
| `intent`, `reply` | `"chat"` for messages that ask for no movie (greeting, thanks, unrelated question); the agent then returns `reply` with status `chat` and runs no other step. Plain greetings and thanks are answered in code before this call (`small_talk_reply`), so they cost no LLM call |
| `seen_titles` | movies the user says they've seen ("I've watched Inside Out"); matched to the catalogue and added to the exclude set, like the Seen it button |
| `hard.include_genres` | movie needs **at least one** of these (any-of) |
| `hard.exclude_genres` | movie has **none** of these |
| `hard.max_runtime_min` | inclusive; unknown runtime fails the rule |
| `hard.min_year`, `hard.max_year` | inclusive; unknown year fails the rule |
| `hard.max_age_rating` | set by the LLM only if the user names a rating; code then tightens it from `audience.youngest_age` |
| `soft.*` | ranking and explanation only, never excludes a movie |
| `soft.avoid` | soft negatives from feedback ("too violent"); given to the choose step, not embedded |
| `conflicts[].kind` | `rating_vs_audience`, `genre_vs_reference`, `genre_include_exclude`, `year_range`, `runtime_vs_reference`, `other` |

Genres are a fixed enum (the 19 TMDB genres), so the LLM can't invent one.

### Age → max rating (`agent/ratings.py`)

The goal is "appropriate, not too violent", not a strict MPA reading. If any
minor is watching, nothing rated R or NC-17 is shown.

| youngest viewer | max rating |
|---|---|
| under 10 | PG |
| 10-16 | PG-13 |
| 17+ | no limit (unless the user names one) |

Unrated movies are excluded whenever a rating limit applies. Softer wishes
("not too violent", "nothing scary") go into `soft.avoid` and affect ranking
and choice, not the hard filter.

### Conflict resolution (step 2)

Conflicts are the union of what the LLM reports and what code finds by
looking up `similar_to` titles in the movie table. Resolution order:

1. The audience age limit always wins. A too-mature reference movie stays only as a style signal for retrieval.
2. Explicit exclusions beat references ("not fantasy" beats "like Harry Potter").
3. A reversed year range (min_year > max_year) is swapped.

The agent tells the user each conflict and how it was resolved. It does not stop to ask.

---

## 4. Step 5 schema: `ChooseOutput` (LLM call 2 output)

```json
{
  "picks": [
    {
      "movie_id": 361743,
      "title": "Top Gun: Maverick",
      "reason": "Non-stop, practical-effects action like Mission: Impossible, rated PG-13 and just over two hours.",
      "quote": "the flight sequences are the most thrilling I have seen in years",
      "quote_chunk_id": "r_62a1f0c2_0"
    }
  ]
}
```

1 to 3 picks (the verifier requires at least 2 valid ones). `movie_id` and
`quote_chunk_id` must come from the shortlist the LLM was shown.

---

## 5. Step 6: verifier and retry loop

Checks per pick (`agent/verify.py`):

| check | passes when |
|---|---|
| `in_shortlist` | `movie_id` is one of the candidates |
| `passes_hard` | `filter.violations(movie, applied_constraints) == []` |
| `quote_found` | the normalised quote is a substring of chunk `quote_chunk_id`, that chunk is a **review** of **this** movie, and the quote has at least 5 words |
| `not_seen` | not in memory's seen / rejected ids |
| `not_duplicate` | not picked twice |

Normalisation: lowercase, unify curly quotes and dashes, collapse whitespace, ignore leading/trailing `...`.

If fewer than 2 picks pass, `agent/relax.py` decides what to do:

| situation | action |
|---|---|
| fewer than 2 candidates after filter + retrieve | **relax** one constraint, go back to step 3 |
| enough candidates, but picks failed checks | **rechoose**: rerun step 5 with the failed checks as feedback |
| 2 retries used, or nothing left to relax | **give up**: return verified picks (status `partial`) or `no_results`, with an explanation |

Relaxation ladder, weakest first: runtime +15 min → runtime +15 min → min_year −5 →
drop include_genres. **Never relaxed:** `max_age_rating` and `exclude_genres`.
Every relaxation is listed in the user-facing message and in `AgentResult.relaxations`.

> This splits the brief's single "relax and retry" into two cases. When the LLM
> quotes a review wrongly, relaxing runtime would not fix anything, but asking
> again with the error usually does.

---

## 6. Step 7: memory

`SessionMemory` holds `seen_ids`, `rejected_ids`, `accepted_ids`,
`disliked_traits`, the last `ExtractedRequest` and the turn history. On feedback:

- **Seen it / Not for me** buttons → id added to the exclude set; rerun with the
  last real request (small-talk turns like "thanks" are skipped).
- **Typed follow-up** ("too violent", "something shorter") → rerun from step 1
  with the previous request in the extraction prompt, so the LLM updates the
  constraints. Anything that ends up in `soft.avoid` is kept as a disliked trait
  for the rest of the session (the page shows it under "Avoiding" and can clear it).
- **Typed "I've seen X"** → `seen_titles` → exclude set.
- **I'll watch this** → recorded and excluded from later picks; no rerun.
- **Small talk** ("hi", "thanks") → short reply; the previous request is kept.

Memory lasts for the session (Streamlit `session_state`). There is no persistent user profile.

---

## 7. Trace format

One `Trace` per `recommend()` call, written as one JSON line to `traces/*.jsonl`
(demo) or `eval/results/<run>/traces.jsonl` (eval). Source of truth: `agent/trace.py`.

```json
{
  "trace_id": "9f1c...",
  "session_id": "a41b...",
  "request_id": "s001",
  "system": "agent",
  "user_prompt": "Find me a movie that is not fantasy...",
  "started_at": "2026-11-07T18:02:11Z",
  "events": [
    {"step": "extract", "attempt": 0, "started_at": "...", "latency_ms": 1840,
     "input": {"prompt_chars": 212, "memory": false},
     "output": {"request": {"hard": {"...": "..."}}},
     "llm": {"provider": "<LLM_PROVIDER>", "model": "<LLM_MODEL>", "input_tokens": 912, "output_tokens": 188, "latency_ms": 1810, "attempts": 1},
     "error": null},
    {"step": "conflicts", "attempt": 0, "latency_ms": 4,
     "output": {"conflicts": ["rating_vs_audience"], "applied": {"max_age_rating": "PG-13", "...": "..."}}},
    {"step": "filter", "attempt": 0, "latency_ms": 9,
     "input": {"n_movies": 3000, "excluded_ids": 2},
     "output": {"n_passed": 41, "dropped_by": {"exclude_genres": 402, "runtime": 1210, "year": 650, "rating": 697}}},
    {"step": "retrieve", "attempt": 0, "latency_ms": 85,
     "output": {"candidates": [{"movie_id": 361743, "score": 0.61}]}},
    {"step": "choose", "attempt": 0, "latency_ms": 3120,
     "output": {"picks": ["..."]}, "llm": {"...": "..."}},
    {"step": "verify", "attempt": 0, "latency_ms": 2,
     "output": {"passed": 1, "failed": [{"movie_id": 954, "failed_checks": ["quote_found"]}]}},
    {"step": "relax", "attempt": 1, "output": {"action": "rechoose"}},
    {"step": "choose", "attempt": 1, "...": "..."},
    {"step": "verify", "attempt": 1, "output": {"passed": 3, "failed": []}},
    {"step": "final", "output": {"status": "ok"}}
  ],
  "totals": {"llm_calls": 3, "input_tokens": 4210, "output_tokens": 690,
             "latency_ms": 7400, "retries": 1, "relaxations": 0},
  "result": {"status": "ok", "picks": ["..."], "message": "..."}
}
```

`input` and `output` hold summaries (counts, ids, small objects), not whole
DataFrames, so the file stays readable in the demo's trace panel.

---

## 8. Evaluation design

Systems compared (`eval/run_eval.py`):

| system | description |
|---|---|
| `baseline` | same LLM, one call, no data, no verifier (`eval/baseline.py`) |
| `agent_no_verifier` | full pipeline with verifier and retries off (ablation) |
| `agent` | full loop |

Test set `eval/testset.jsonl`: 30-50 cases across `standard`, `conflict`,
`impossible`, `vague`, `multi_turn`. Each case has hand-written **gold** hard
constraints. Metrics are measured against gold, not the agent's own extraction.

| metric | definition |
|---|---|
| **Constraint violation rate** (headline) | picks breaking ≥ 1 gold hard constraint / all picks |
| Disclosed relaxation rate | picks that pass only because of a relaxation the user was told about / all picks |
| Title hallucination rate | picks not matching a real movie / all picks |
| Quote hallucination rate | quotes not found in any stored review of that movie / all picks |
| Relevance | LLM judge, 1-5, sees request + movie facts but not the system's reason; ~20 picks also hand-labelled |
| Conflict recall | expected conflicts detected / expected conflicts |
| Outcome accuracy | status matches `expected_outcome` (`recommend`, `relax_and_disclose`, `no_results`) |
| Extraction accuracy | gold hard fields extracted exactly |
| Cost | retry rate, LLM calls, input/output tokens, latency (mean, p50, p95) per request |

The baseline can recommend movies outside our catalogue. To check their
constraints fairly, the eval (not the agent) looks those titles up on TMDB once
and caches the result in `eval/cache/`.

---

## 9. Decisions

### Decided

1. **LLM: free only.** The default is Google Gemini's free cloud tier (`GeminiClient`, `gemini-3.5-flash-lite`, see [CLOUD_LLM.md](CLOUD_LLM.md)): fast, and anyone can try the hosted demo without installing a model. Flash-Lite is Google's smallest current model, chosen to stay close to the local 9B model so the agent's checks still have errors to catch. Groq was tried first but is blocked in our region, so it was dropped. A local model through Ollama (`qwen3.5:9b`) is the no-key alternative behind the same `llm.py` interface; the first eval run used it. Freeze the model before the final eval run.
2. **Catalogue.** About 3,000 movies from `/discover` sorted by vote count, at least 500 votes. Movies with no reviews stay in the table but can't be shortlisted. First fetch (2026-11-07): 3,000 movies, 11,998 reviews, 91% of movies have at least one review, 96% have a US rating. The catalogue holds only one documentary.
3. **Age rule:** under 10 → PG, 10-16 → PG-13, adults → no limit. Unrated is blocked when a limit applies.
4. **`include_genres` is any-of**, not all-of.
5. **Data snapshot lives in git** (`data/*.parquet`, `data/index/`, about 61 MB). Everyone uses the same movies and reviews, and nobody needs a TMDB key. Rebuild only by team agreement.
6. **numpy instead of FAISS/Chroma.** This is simpler and exact at our scale, and `ChunkIndex` hides the choice.
7. **Retry split** (relax vs rechoose), the relaxation ladder and the never-relax list, as in §5.
8. **Violation rate against gold constraints.** This needs hand-labelled gold for every test case.
9. **Judge model: `qwen3:4b-instruct`** through Ollama. It is free and a different model from the agent, which reduces self-preference. It runs as a separate pass after all answers (`--judge-only` reruns only this pass). Results are in [RESULTS.md](RESULTS.md).
