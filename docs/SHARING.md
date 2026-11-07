# Sharing the demo with a temporary link

This gives your running demo a public `https://….trycloudflare.com` address, so
friends can try it in their browser with nothing to install. It uses
Cloudflare's free "quick tunnel": no account and no cost.

**How it works:** the app and the LLM keep running on **your** computer. The
link only forwards your friends' browsers to it. When you stop the tunnel or
close your laptop, the link stops working.

## One-time setup

```bash
brew install cloudflared
```

## Every time you want to share

Use two terminal tabs.

**Tab 1: start the demo** (from the project folder):

```bash
source .venv/bin/activate
```

```bash
streamlit run app/streamlit_app.py
```

Note the port it prints (usually `8501`).

**Tab 2: open the tunnel** (use the same port):

```bash
cloudflared tunnel --url http://localhost:8501
```

After a few seconds it prints a box with a link like
`https://random-words-here.trycloudflare.com`. Send that link to your friends.

**To stop sharing:** press Ctrl-C in tab 2. The link dies immediately. Ctrl-C in
tab 1 stops the demo.

## Things to know

- **Your laptop must stay on and awake** the whole time, with Ollama running.
  On macOS you can keep it awake with `caffeinate -d` in a third tab.
- **Speed:** each answer takes about 1 minute. Requests are handled one at a time, so
  if two friends ask at once, the second one waits longer.
- **Anyone with the link can use it** while the tunnel is open. Share it only
  with the people you mean to, and stop it when you're done. You get a new random
  link each time.
- **What gets saved, on your computer only:**
  - every request and answer in `traces/YYYY-MM-DD.jsonl`
  - comments from the sidebar form in `feedback/comments.jsonl`

  Neither folder goes into git. The page tells visitors that requests are saved.
- **Don't run the evaluation while friends are testing.** Both share the one
  local model, and everything gets slow.

## Reading your friends' comments

Show every comment:

```bash
cat feedback/comments.jsonl
```

Each line has the time, the rating (1-5), the comment, the friend's optional
name, and the last request and picks they saw. Their full conversations are in
`traces/`, matched by `session_id`.
