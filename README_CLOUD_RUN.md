# Tarjama AI — Stage 8: Google Cloud Run deployment

Status: a **deployment guide**, not a claim that a public site has already been deployed.
This deployment preserves the current Dockerfile, MarianMT model ID, FastAPI routes,
frontend, tests and model configuration. It adds a strict `.gcloudignore` file and
an online smoke-test script. Existing Docker Compose runs remain unchanged.

## Before starting: billing and risks

1. Google Cloud Run's request-based free tier is an **allowance, not a guarantee of zero charges**.
   A Google Cloud project linked to an active billing account is required. Cloud Build,
   Artifact Registry storage, requests, and network egress may incur charges, including
   costs outside the Cloud Run request allowance. Set a budget and alert in
   https://console.cloud.google.com/billing/budgets before deploying. **Budget alerts
   are notifications, not a hard spending cap.**
2. This guide deploys a **public, unauthenticated** translation API. Limit sharing to
   a small demo audience and monitor billing and traffic. One max instance helps limit
   scale but is not a financial spending cap, nor an access-control feature.
3. The selected original pretrained MarianMT model is downloaded on the **first
   translation per cold container instance**. Because Cloud Run may scale to zero,
   cold starts can take much longer than local warm inference. This is a demo
   deployment, not guaranteed always-on production hosting.
4. Render Free's 512 MB RAM is not recommended for the current PyTorch inference
   stack. Hugging Face's CPU Basic hardware has no hourly charge, but *creating*
   a new Docker Space requires a paid personal PRO plan (as of November 2026).

## Files to merge

Unzip these files into the **existing `tarjama-ai` root** (same directory as `Dockerfile`
 and `compose.yaml`):

- `.gcloudignore`: only send `Dockerfile`, `requirements-api.txt`, and `app/` to
  Google Cloud Build. Do not overwrite an existing `.gcloudignore` without reviewing.
- `cloud_smoke_test.py`: test the public URL using only the Python standard library.
- `README_CLOUD_RUN.md`: this guide.

Your original `.dockerignore` is kept in the Git repo, but `.gcloudignore` is the
source-upload safeguard. Verify the upload list locally before deploying.

## One-time Google Cloud account setup

1. Create or sign into a Google Cloud account: https://console.cloud.google.com/
2. Create a **new Google Cloud project** dedicated to Tarjama AI and associate it
   with a billing account. Note its **project ID** (not just its display name).
3. Set a modest budget and enable billing alerts at
   https://console.cloud.google.com/billing/budgets — alerts **do not cap spending**.
4. Install the **Google Cloud CLI for Windows** using:
   https://cloud.google.com/sdk/docs/install
5. Restart VS Code PowerShell if the installer changed your PATH.

## Deploy from VS Code PowerShell (run each command separately)

From the existing project root, with `.gcloudignore` installed:

```powershell
gcloud --version
```

```powershell
gcloud init
```

Sign in to your Google account and select your **Tarjama AI project**. Verify:

```powershell
gcloud config get-value project
```

Confirm that this is your intended billable project. Before uploading anything,
verify the source allowlist:

```powershell
gcloud meta list-files-for-upload
```

Expected: `Dockerfile`, `requirements-api.txt`, `app/` Python/web assets only.
If it lists `.env`, datasets, checkpoints, notebooks or `.venv`, **stop** and
correct `.gcloudignore` before continuing.

Enable required Google Cloud services (may require additional project permissions):

```powershell
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

### Public deployment command

**Confirm billing alerts are in place before running.** All flags below are on
one line so they work in Windows PowerShell. Region `europe-west1` is an example;
choose a supported region appropriate for your account and budget.

```powershell
gcloud run deploy tarjama-ai --source . --region europe-west1 --memory 2Gi --cpu 1 --port 8000 --concurrency 1 --max-instances 1 --min-instances 0 --timeout 300 --cpu-throttling --allow-unauthenticated
```

Cloud Run uses the existing root `Dockerfile`. We deliberately match the app's
fixed port 8000 with `--port 8000`, set 2 GiB RAM as a starting allocation, run
with one CPU and max one concurrent request per instance, and allow scaling to
zero. `--max-instances 1` reduces unbounded horizontal scaling but **does not
ensure zero costs**. On the first deploy you may be asked about creating an
Artifact Registry repo, build permissions or project configuration.

**Do not change the API, model or Dockerfile just to obtain a public URL.**

## Verify the deployment

The CLI should print a URL resembling `https://tarjama-ai-....run.app`.
That is an example only: your actual URL is assigned by Google Cloud.

Open `YOUR_URL/app` (not `/`, because `/` currently returns API information).
The API docs are at `YOUR_URL/docs` and health is `YOUR_URL/health`.

Run the production smoke test, replacing the placeholder with the **actual** URL:

```powershell
python cloud_smoke_test.py https://YOUR_ACTUAL_SERVICE_URL.run.app
```

It checks the health route, frontend, assets, and runs a **real MarianMT
translation**. The first request may take 60–180 seconds or longer if the model
is not cached in that container. If a smoke test fails, open your service's
**Logs** tab in Google Cloud Console and inspect the actual error message.

## Optional improvements after the first successful deployment

- **Cold-start optimization**: pre-download model weights at container build time,
  then measure new startup and first-inference latency. This avoids repeated
  Hugging Face downloads when instances scale to zero (at the cost of larger images).
- **Abuse controls**: add authentication or request-rate controls before broad sharing;
  request limits and max instances alone do not prevent abuse.
- **Observability**: record multiple warm translation latencies; monitor container
  memory, error responses and billable usage.
- **Automation**: only after the manual deploy succeeds, add a GitHub Actions
  deployment job using short-lived federated credentials rather than a hardcoded
  service-account key.

## Cost control and cleanup

Check https://console.cloud.google.com/billing and
https://console.cloud.google.com/run before and after tests. Cloud Run
request-based pricing has a free monthly usage allowance, but related storage,
network and build costs may still apply.

To delete the **running service** (this does **not** remove all images/storage or
billing resources):

```powershell
gcloud run services delete tarjama-ai --region europe-west1
```

Deleting the service does not automatically delete Artifact Registry images,
Cloud Build artifacts, or your billing account. Check those resources if you
want complete cleanup.

## Sources (official)

- Cloud Run deploy from source: https://cloud.google.com/run/docs/deploying-source-code
- Cloud Run CLI flags: https://cloud.google.com/sdk/gcloud/reference/run/deploy
- Cloud Run pricing: https://cloud.google.com/run/pricing
- Google Cloud Free Tier: https://cloud.google.com/free/docs/free-cloud-features
- `.gcloudignore` syntax: https://cloud.google.com/sdk/gcloud/reference/topic/gcloudignore
- Cloud CLI install: https://cloud.google.com/sdk/docs/install
