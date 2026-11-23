# Free cloud LLM (Google Gemini)

The agent, the baseline and the judge run on Google Gemini's free API by default
(`GeminiClient` in `agent/llm.py`, chosen in `.env`). The agent uses
`gemini-3.5-flash-lite`; the eval's judge uses a different model,
`gemini-2.5-flash-lite`, so it isn't grading its own answers. The local Ollama model
is still available as a no-key alternative.

**Why a Flash-Lite model:** it is Google's smallest current model, so it is close to the
local `qwen3.5:9b` used in the first eval. A small model still makes the mistakes the
agent's checks are there to catch (invented quotes, ignored limits), so the eval can show
what each technique adds. Thinking is turned down to the minimum for the same reason, and
because it makes answers faster.

## Setup (Gemini)

1. Sign in at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) with a
   Google account and click **Create API key**. No card is needed for the free tier.
2. In `.env`:

   ```
   LLM_MODE=cloud
   LLM_API_KEY=<your key>
   ```

   The eval's judge then uses `gemini-2.5-flash-lite` with the same key. With
   `LLM_MODE=local` the agent uses `qwen3.5:9b` and the judge `qwen3:4b-instruct`, both
   through Ollama.
3. Check that it works:

   ```bash
   python -m agent "a funny movie under 2 hours for me and my 10 year old"
   ```

Never commit the key or paste it into chat. If it leaks, delete it on the API key page
and create a new one.

## Free-tier limits

Gemini limits each **model** separately, per minute and per day (requests and tokens).
Your exact numbers and today's usage are at
[aistudio.google.com/rate-limit](https://aistudio.google.com/rate-limit). Limits are per
Google Cloud project (all keys in a project share them), and the daily count resets at
midnight Pacific time. Google changes limits and model names from time to time, so check
there rather than trusting a number written down here.

### How waiting works

When Gemini answers "rate limit reached, retry in X", the client waits X and tries
again, as long as X is at most `LLM_MAX_WAIT_S` (default 60 s). When a **daily** limit runs
out, or the wait is longer:

- **Demo:** the page says "The free cloud model has reached its usage limit. Please try
  again in about N minutes." Nothing crashes.
- **Eval:** the run stops, keeps every finished request, and prints the command to continue.

It also sometimes answers "model is overloaded" (HTTP 503); the client retries that a
few times by itself.

## Running the eval within the limits

Rough token use per request (measured in the first eval):

| system | tokens per request | 30 requests + follow-ups |
|---|---|---|
| agent | about 6,000 | about 220K |
| agent, no verifier | about 6,000 | about 220K |
| baseline | about 700 | about 25K |
| judge (separate model) | about 450 per pick | about 135K |

The agent makes about 2-3 LLM calls per request, so one full run is roughly 250 requests
to the agent model plus about 300 to the judge model. If that is more than the daily
allowance, use one of these:

**Option 1: let it stop and resume.** Start the full eval. When it stops, run the printed
`--resume` command after the limit resets (usually the next day):

```bash
python -m eval.run_eval
```

```bash
python -m eval.run_eval --resume eval/results/<folder it printed>
```

**Option 2: skip the ablation.** The "no verifier" system doubles the cost:

```bash
python -m eval.run_eval --systems agent,baseline
```

**Option 3: test a few cases first:**

```bash
python -m eval.run_eval --ids s001,s005,s013 --no-judge
```

The judge pass can also stop and continue by itself:

```bash
python -m eval.run_eval --judge-only eval/results/<folder>
```

`--max-wait 300` lets the eval sit out pauses of up to 5 minutes instead of 60 s.

## Privacy

Prompts are sent to Google's servers. On the free tier Google may use them to improve
its products (see the Gemini API terms), so don't type personal information
into the demo. The earlier local results (Ollama, `qwen3.5:9b`) stay in
`eval/results/20261107_195811/` for comparison.
