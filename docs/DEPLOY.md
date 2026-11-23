# Hosting the demo on Streamlit Community Cloud

Streamlit Community Cloud runs the app for free from the GitHub repo and gives it a
public link such as `https://movie-night-agent.streamlit.app`. Visitors need no code,
no install and no key. Your laptop can be off.

The app needs about 650 MB of memory (mostly the small search model), which fits
Community Cloud. It does not fit Render's free plan (512 MB).

## 1. Push the code

Community Cloud deploys from GitHub, so the branch you want to show must be pushed
(`data/movies.parquet`, `data/reviews.parquet` and `data/index/` are already in the repo).
Any branch works; you pick it in step 3.

## 2. Sign in

Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub. When it
asks, allow access to private repositories (only needed if the repo is private).

## 3. Create the app

Click **Create app** → **Deploy a public app from GitHub** and fill in:

| field | value |
|---|---|
| Repository | `sincostitan/movie-night-agent` |
| Branch | the branch you pushed |
| Main file path | `app/streamlit_app.py` |
| App URL | e.g. `movie-night-agent` |

Open **Advanced settings**:

- **Python version:** 3.12
- **Secrets:** paste this, with your Gemini key between the quotes:

  ```toml
  LLM_MODE = "cloud"
  LLM_API_KEY = "your-gemini-key"
  ```

  (An app set up earlier with `LLM_PROVIDER = "google"` and `LLM_MODEL = ...` keeps
  working; there is no need to change it.) The Cloud/Local switch never appears on the
  hosted app, because there is no Ollama on Streamlit's servers.

  Secrets stay on Streamlit's servers. They are never in the repo and visitors can't
  see them. The app reads them like the `.env` file.

Click **Deploy**. The first build takes about 5-10 minutes (it installs the packages
and downloads the 90 MB search model). Later restarts are faster.

## 4. Let people open it

- **App link:** if the repo is private, the app starts as private too. In the app's
  **Share** menu, choose to make it public, so your professor and friends can open it
  without a Streamlit account.
- **Code:** the app link shows the app, not the code. Give your professor the GitHub
  link too. For a private repo, invite him under GitHub → repo → **Settings** →
  **Collaborators**.

## Good to know

- **Sleeping:** an app with no visitors for a while goes to sleep. The next visitor
  sees a "wake up" button and waits about a minute.
- **Updates:** every push to the deployed branch redeploys the app automatically.
- **Limits:** every visitor's request counts toward your free Gemini daily limit
  (see [CLOUD_LLM.md](CLOUD_LLM.md)). When it runs out, the page says so politely.
- **Logs:** traces are written on Streamlit's server and are lost when the app
  restarts, so `scripts/show_conversations.py` only sees conversations from a demo
  hosted on your own computer.
- **Changing the key or model:** app menu → **Settings** → **Secrets**, then save. The
  app restarts by itself.
