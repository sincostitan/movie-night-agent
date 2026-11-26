# Movie Night Agent

Tell it what kind of movie night you want, in your own words, and it suggests 2-3 movies
that fit every rule you gave. Each suggestion comes with a reason and a quote from a real
TMDB review.

> *"Not fantasy, something exciting, around 2 hours, nothing from the 90s. I'm watching
> with my 12-year-old son. I like Mission: Impossible and John Wick."*
>
> The agent notices that John Wick is rated R while the youngest viewer is 12. It keeps
> the action style as a hint, allows PG-13 at most, and says so before showing its picks.

## **Live demo:** https://movie-night-agent.streamlit.app/

## Why an agent and not just a chatbot

A plain LLM asked the same thing often ignores the age limit or the runtime and makes up
review quotes. Here the LLM only does the language parts. Code enforces the rules:

1. **Extract** (LLM): turns the message into a fixed JSON schema of hard rules (genres,
   runtime, years, age rating) and soft preferences (mood, similar movies, things to avoid).
2. **Conflict check** (code): spots requests that clash, such as an R-rated favourite plus
   a 12-year-old, and decides what to do about it.
3. **Hard filter** (code): removes every movie in the 3,000-movie catalogue that breaks a rule.
4. **Review search** (embeddings): finds the best matches among plots and review passages.
5. **Pick and explain** (LLM): chooses 3 from that shortlist and quotes a review.
6. **Verify** (code): checks every pick against the rules and checks that each quote really
   appears in the review. If something fails, it asks again or loosens one limit (at most
   twice) and tells the user what it changed.
7. **Memory**: remembers the conversation until you start a new session.

```mermaid
flowchart LR
    U(["Message"]) --> E["Extract<br/>LLM"]
    E --> C["Conflicts<br/>code"]
    C --> F["Hard filter<br/>code"]
    F --> R["Review search<br/>embeddings"]
    R --> CH["Pick + explain<br/>LLM"]
    CH --> V{"Verify<br/>code"}
    V -- pass --> O(["2-3 picks"])
    V -- "fail (max 2 retries)" --> F
    O --> M[("Memory")]
    M -.-> E
```

Every step is logged (input, output, time, tokens), and the demo page shows it live in an
"Agent pipeline" panel. Details and schemas: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Talking to it

It is a conversation, not a search box. After an answer you can:

- click **Seen it**, **Not for me** or **I'll watch this** on a card. That movie is never
  suggested again in this session;
- type follow-ups like *too violent*, *something shorter* or *I've already seen Inside Out*.
  Things you ask it to avoid are kept for the rest of the session (shown under "Avoiding",
  with a button to forget them);
- say *hi* or *thanks*. Small talk gets a short reply instead of a recommendation.

**New session** clears everything.

## Running it yourself

Everything used here is free. There are two ways to run the LLM, chosen with one line in
`.env` (`LLM_MODE=cloud` or `LLM_MODE=local`):

- **cloud:** Google Gemini's free tier (`gemini-3.5-flash-lite`), about 5-20 s per answer,
  needs a free key;
- **local:** `qwen3.5:9b` on your own computer through [Ollama](https://ollama.com), no key,
  about 1-2 min per answer.

When both are set up, the page shows a **Cloud · Gemini / Local · qwen** switch in the top
right, so you can change models in the middle of a conversation.
The movie data is already in the repo, so no TMDB key is needed.

Run each command on its own from the project folder. You need Python 3.11 or newer.

```bash
git clone https://github.com/sincostitan/movie-night-agent.git
```

```bash
cd movie-night-agent
```

```bash
python3 -m venv .venv
```

Activate the environment. On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows: `.venv\Scripts\activate`

```bash
pip install -r requirements.txt
```

Create your settings file, only the first time; running it again overwrites your keys
(on Windows: `copy .env.example .env`):

```bash
cp .env.example .env
```

Get a free Gemini key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
and paste it after `LLM_API_KEY=` in `.env` (no spaces, no quotes). Never commit this file.

For the local model, install [Ollama](https://ollama.com) and download qwen (about 7.6 GB):

```bash
ollama pull qwen3.5:9b
```

To start in local mode, set `LLM_MODE=local` in `.env`. You can also just use the switch on
the page.

Start the demo and open the address it prints (usually http://localhost:8501):

```bash
streamlit run app/streamlit_app.py --server.address localhost
```

Or ask a single question in the terminal:

```bash
python -m agent "a funny movie under 2 hours for me and my 10 year old"
```

More guides:

- [docs/DEPLOY.md](docs/DEPLOY.md): host it for free on Streamlit Community Cloud
- [docs/SHARING.md](docs/SHARING.md): share a temporary link from your own computer
- [docs/CLOUD_LLM.md](docs/CLOUD_LLM.md): Gemini setup, free-tier limits, privacy

To refresh the movie data (optional, needs a free TMDB key in `.env`, about 10 minutes,
and it changes the data the results are based on): `python -m data.fetch_tmdb --n 3000`,
then `python -m data.build_index`.

## Tests and evaluation

Unit tests run offline in about a second and use no LLM:

```bash
pytest
```

The eval sends 30 test requests (standard, conflicting, impossible, vague and multi-turn)
to three systems: the full agent, the agent without the verifier, and a plain LLM baseline.
Start with a small run:

```bash
python -m eval.run_eval --ids s001,s005 --no-judge
```

Full run:

```bash
python -m eval.run_eval
```

Results go to `eval/results/<timestamp>/summary.md`. On a free cloud tier the full run can
exceed the daily limit. It then stops, keeps what is finished, and prints a `--resume`
command to continue the next day. See [docs/CLOUD_LLM.md](docs/CLOUD_LLM.md).

## Results

First full run (`20261107_195811`), local model `qwen3.5:9b`, judge `qwen3:4b-instruct`:

| system | rule violations ↓ | made-up titles ↓ | made-up quotes ↓ | wrong outcome ↓ | relevance (1-5) ↑ | LLM calls | tokens | latency p50 |
|---|---|---|---|---|---|---|---|---|
| baseline (LLM only) | 46.3% | 3.7% | 100% | 13.3% | 3.82 | 1.2 | 643 | 19 s |
| agent, no verifier | 0% | 0% | 4.1% | 0% | 4.15 | 2.3 | 5,887 | 36 s |
| **agent** | **0%** | **0%** | **0%** | **0%** | 4.01 | 2.4 | 5,942 | 59 s |

- Almost half of the plain LLM's picks broke a hard rule (an R-rated movie for a
  12-year-old, too long, too old). The agent's picks broke none, because code filters the
  catalogue before the LLM chooses.
- None of the plain LLM's review quotes were real. Without the verifier, 4 of the agent's
  97 quotes were not real either; with it, none.
- For impossible requests the plain LLM recommended movies anyway in 4 of 5 cases. The
  agent loosened what it could, said so, and otherwise returned nothing.
- Relevance is about the same for all three. The agent's gain is correctness, at the cost
  of about 2.4 LLM calls and 9 times the tokens per request.

Per-category numbers, failure cases and caveats: [docs/RESULTS.md](docs/RESULTS.md).

## Repository layout

```
agent/      the agent: schemas, LLM client, extract, conflicts, filter, retrieve,
            choose, verify, relax, memory, trace, orchestrator
  prompts/  prompt templates
app/        Streamlit demo page
data/       movie snapshot (parquet + embedding index) and the scripts that built it
eval/       test set, runner, baseline, metrics, LLM judge, results
tests/      offline unit tests
docs/       architecture, results, setup guides
```

Movie data from [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is
not endorsed or certified by TMDB.
