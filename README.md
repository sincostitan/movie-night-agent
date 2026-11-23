# Movie Night Agent

Describe the movie night you want in plain language. The agent returns 2-3
movies that satisfy every hard requirement, and explains each one with a
quote from a real review.

> *"Not fantasy, something exciting, around 2 hours, nothing from the 90s. I'm
> watching with my 12-year-old son. I like Mission: Impossible and John Wick."*
>
> → The agent notes that John Wick is rated R and the youngest viewer is 12. It keeps
> the action style, limits results to PG-13, and recommends 2-3 verified picks.

Most LLM recommenders break hard constraints and invent reviews. This system is an
agent loop where code, not the model, enforces the rules:

- An LLM **extracts** constraints into a fixed JSON schema.
- **Code** detects conflicts, filters the catalogue exactly, and retrieves candidates with local embeddings.
- An LLM **chooses and explains** from that shortlist.
- A **code verifier** rejects any pick that breaks a rule or misquotes a review, then
  retries (re-choose, or relax the weakest constraint and tell the user).
- **Session memory** applies "seen it" / "too violent" feedback on the next run.

## Architecture

```mermaid
flowchart LR
    U(["Prompt"]) --> E["Extract<br/>LLM"]
    E --> C["Conflicts<br/>code"]
    C --> F["Hard filter<br/>code"]
    F --> R["Retrieve<br/>embeddings"]
    R --> CH["Choose + explain<br/>LLM"]
    CH --> V{"Verify<br/>code"}
    V -- pass --> O(["2-3 picks"])
    V -- "fail (≤2 retries)" --> F
    O --> M[("Memory")]
    M -.-> E
```

Details, schemas and trace format: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```
agent/      the agent: schemas, llm client, extract, conflicts, filter,
            retrieve, choose, verify, relax, memory, trace, orchestrator
  prompts/  prompt templates (versioned with the code)
app/        Streamlit demo
data/       movie snapshot (parquet + embedding index) and the scripts that built it
eval/       test set, runner, baseline, metrics, LLM judge, results/
tests/      offline unit tests (no network, no LLM)
docs/       architecture, work plan, report material
```

## How to run

Everything is free. By default the LLM runs in the cloud on Google Gemini's free tier
(`gemini-3.5-flash-lite`): you need a free key, and one answer takes about 5-20 seconds. You can instead run it
on your own computer with [Ollama](https://ollama.com): no key, but about 30-90 seconds per
answer and a 7.6 GB download.

Run each command on its own, from the project folder. Don't paste several lines at once.

### 1. First-time setup (once per computer)

Get the code (or download the ZIP from GitHub and unzip it), then go into the folder:

```bash
git clone https://github.com/sincostitan/movie-night-agent.git
```

```bash
cd movie-night-agent
```

Create a Python environment (Python 3.11 or newer) and install the packages (about 1.5 GB):

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Create your settings file:

```bash
cp .env.example .env
```

Get a free Gemini key: sign in at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
with a Google account, click **Create API key**, and copy it. Open `.env` in a text editor and paste it after `LLM_API_KEY=`
(no spaces, no quotes). Never share or commit this key.

*Local alternative (no key):* install [Ollama](https://ollama.com), run
`ollama pull qwen3.5:9b`, and in `.env` use the "B) Ollama" lines instead of the Gemini ones.
Limits and details: [docs/CLOUD_LLM.md](docs/CLOUD_LLM.md).

That's it. **The movie data is already in the repo** (`data/movies.parquet`,
`data/reviews.parquet`, `data/index/`), so you need no TMDB key. The small
embedding model (about 90 MB) downloads automatically the first time you run the app.

### 2. Rebuilding the movie data (optional, only to refresh it)

Only do this if you want newer movies or reviews. You need a free
[TMDB API key](https://www.themoviedb.org/settings/api) in `.env` after `TMDB_API_KEY=`.
It takes about 10 minutes, and it changes the data everyone's eval results are based on,
so agree on it as a team first.

```bash
python -m data.fetch_tmdb --n 3000
```

```bash
python -m data.build_index
```

### 3. Run the demo (every time)

```bash
source .venv/bin/activate
```

```bash
streamlit run app/streamlit_app.py --server.address localhost
```

Open the URL it prints (usually http://localhost:8501; the port changes if 8501 is busy).
`--server.address localhost` keeps it reachable only from your own computer.
Type a request or click an example. Stop the server with Ctrl-C.

The page has clickable example requests, movie cards with feedback buttons
(I'll watch this / Seen it / Not for me), an **Agent pipeline** panel that lights up each
step live while the agent works, a reasoning log, and the full JSON trace of every step.

To host it permanently for free (a public link, laptop off), see
[docs/DEPLOY.md](docs/DEPLOY.md). For a quick temporary link from your own computer, see
[docs/SHARING.md](docs/SHARING.md).

To ask one question without the web page:

```bash
python -m agent "a funny movie under 2 hours for me and my 10 year old"
```

### 4. Test and evaluate

Unit tests (offline, about 1 second):

```bash
pytest
```

Quick eval on two requests:

```bash
python -m eval.run_eval --ids s001,s005 --no-judge
```

Full eval (30 requests x 3 systems plus the judge):

```bash
python -m eval.run_eval
```

Results go to `eval/results/<timestamp>/`. `summary.md` there is the results table.

On a free cloud tier the full eval needs a few hundred LLM calls, which can be more than
one model's daily allowance. When a daily limit runs out, the eval **stops by itself, keeps
everything finished so far,** and prints the command to continue, for example:

```bash
python -m eval.run_eval --resume eval/results/20261122_101500
```

Run that the next day (or when the printed wait is over), as many times as needed. If the
judge pass stops, continue it with `--judge-only` and the same folder. See
[docs/CLOUD_LLM.md](docs/CLOUD_LLM.md) for the limits and how to check your usage.

## Results

Run `20261107_195811`, 30 test requests, each answered by three systems. Lower is better
for the first four columns.

| system | rule violations ↓ | made-up titles ↓ | made-up quotes ↓ | wrong outcome ↓ | relevance (1-5) ↑ | LLM calls | tokens | latency p50 |
|---|---|---|---|---|---|---|---|---|
| baseline (LLM only) | 46.3% | 3.7% | 100% | 13.3% | 3.82 | 1.2 | 643 | 19 s |
| agent, no verifier | 0% | 0% | 4.1% | 0% | 4.15 | 2.3 | 5,887 | 36 s |
| **agent** | **0%** | **0%** | **0%** | **0%** | 4.01 | 2.4 | 5,942 | 59 s |

- **Rules:** almost half of the plain LLM's picks break a hard requirement, such as an R-rated
  movie for a 12-year-old or a film that is too long or too old. The agent's picks break none,
  because code filters the catalogue before the LLM chooses.
- **Quotes:** none of the plain LLM's "review quotes" exist. Without the verifier, 4 of the agent's 97
  quotes were not real either. With the verifier there were 0.
- **Impossible requests:** the plain LLM recommended movies anyway in 4 of 5 cases. The agent
  loosened what it could, told the user, and returned no picks or one honest pick.
- **Relevance** is about the same for all three, so the agent's gain is in correctness, not taste.
- **Cost:** the agent uses about 2.4 LLM calls and 9× the tokens per request.

Details, per-category numbers, failure cases and caveats: [docs/RESULTS.md](docs/RESULTS.md).

Test set: 30 cases (10 standard, 7 conflict, 5 impossible, 4 vague, 4 multi-turn). Model:
`qwen3.5:9b` via Ollama. Judge: `qwen3:4b-instruct`. Data snapshot: 3,000 TMDB movies
(`movies_sha 9d2f013517315372`).

Movie data from [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.
