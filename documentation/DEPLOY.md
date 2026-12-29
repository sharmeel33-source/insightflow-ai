# Deployment

## Mode A: local, with optional model
README quick start, then `LLM_INTEGRATION.md`.

## Mode B: Streamlit Community Cloud
Live at https://insightflow-sharmeel.streamlit.app. The steps used:

After a push, the hosted app can keep the old Python modules in memory and show errors. Restart it
with **Reboot app** in the Community Cloud dashboard; a change to `requirements.txt` also restarts it.

1. At https://share.streamlit.io choose **Create app**, then deploy from GitHub.
2. Repository `sharmeel33-source/insightflow-ai`, branch `main`, main file `app.py`.
3. Under **Advanced settings** choose **Python 3.12**. Changing it later means deleting the app
   and deploying again.
4. Optional, for online AI: paste into **Secrets** (same dialog) the two names below, with your
   own values. Without them the app runs in No AI mode.
   ```toml
   CLOUDFLARE_ACCOUNT_ID = ""
   CLOUDFLARE_API_TOKEN = ""
   ```
5. Keep the Cloudflare account on the **Workers Free** plan, so that use above the free
   allowance is refused and not charged.

Ollama is not available there, so the Local mode is not offered. Keep the CC BY credit for the
real sample.

## The daily AI limit after a restart
The count of today's requests is a file on the server. Hosting can wipe it. An app that finds
no saved count cannot know what was already used, so until the next 00:00 UTC it allows only
40 requests or 2,000 neurons, not 100 or 5,000. From then on it has counted the whole day and
the full limit applies.

This bounds each restart; it cannot add up usage across them. Several restarts in one day
could still use Cloudflare's whole free allowance (10,000 neurons). On the Free plan the
service then stops until 00:00 UTC, the app switches to No AI, and nothing is charged. Other
apps on the same account would be without it too.

## Which main file
Use `app.py`. `serve.py` wraps the same app in `st.App` to colour Streamlit's white loading
page. Streamlit's documentation describes starting such a file with `streamlit run`, but its
Community Cloud pages say nothing about it, and it has not been tried there. So the loading
page is white for a moment online. Nothing else differs.

## Memory
Measured on Linux with Python 3.12, two visitors: about 400 MB at peak with the real sample, and
about 460 MB with a 10 MB upload going through every step. Community Cloud guarantees 690 MB.
Uploads are limited to 10 MB for this reason: a 24 MB file alone reached about 650 MB. Several
large uploads at the same moment could still exceed the guarantee.

Community Cloud puts an app to sleep after 12 hours without visitors; the next visit wakes it.
