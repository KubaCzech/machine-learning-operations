# HW3: serverless deployment of the CIFAR-10 classifier (Part B)

Task: [`homeworks/HOMEWORK3.MD`](../homeworks/HOMEWORK3.MD)

The HW1 model served in HW2 runs as a container on **Azure Container Apps**, which scales to zero when idle and adds
instances under load. It is exported to ONNX, so the image contains ONNX Runtime instead of PyTorch.

| File | Purpose |
|---|---|
| [`export_onnx.py`](export_onnx.py) | TorchScript from HW2 → `models/lab3/model.onnx`, with an equality check |
| [`app.py`](app.py) | the handler; the model is loaded once per container, and each request logs its timings |
| [`Dockerfile`](Dockerfile) | image with the handler and the weights |
| [`deploy.sh`](deploy.sh), [`destroy.sh`](destroy.sh) | create / delete everything in Azure |
| [`client.py`](client.py) | sends test images, splits the latency into phases (experiment 1) |
| [`burst.py`](burst.py) | N simultaneous requests (experiment 2) |

## Run locally

Python 3.12, from this directory:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
pytest tests
uvicorn app:app --port 8080 --no-access-log
python client.py --url http://127.0.0.1:8080 -n 4        # in a second terminal
```

Or in the container, from the repository root:

```bash
docker build --platform linux/amd64 -f lab3/Dockerfile -t cifar-serverless .
docker run --rm -p 8080:8080 cifar-serverless
```

## Deploy

```bash
az login
./deploy.sh          # prints the URL; on a redeploy the old version answers until the new one is ready
```

## Demo

```bash
# terminal 1: live logs (needs a running instance, so send one request first)
az containerapp logs show -g mlops-hw3 -n cifar-classifier --follow

# terminal 2
python client.py --url https://<app-url> -n 4
python burst.py --url https://<app-url> -n 100
```

The client prints a request id; the same id is in the server's log line for that request.
The endpoint is public and has no authentication, so run `./destroy.sh` after the demo.

## Results

Measured on 19.12.2026 from a laptop against Poland Central; 0.5 vCPU and 1 GiB per instance, 0–5 instances,
target of 10 concurrent requests per instance. Raw outputs are in [`results/`](results/).

### Experiment 1: where does the time go?

One image per request, in ms:

| Phase | First request, new connection | Median of 50, connection reused |
|---|---|---|
| DNS + TCP + TLS | 54.7 | – |
| Network and platform proxy | 22.9 | 15.7 |
| Decoding the images | 0.05 | 0.05 |
| Model | 2.1 | 2.3 |
| **Total** | **79.8** | **19.1** |

The model is about a tenth of a warm request; the rest is the way there and back. "Network" is the client's latency minus
the time measured in the handler, so it also contains the platform's proxy and the HTTP and JSON handling in FastAPI.
Opening a connection costs more than the request itself, so reusing connections saves more than any faster model could.

### Experiment 2: burst of 100 simultaneous requests

| | Failed | Requests/s | p95 latency | Instances |
|---|---|---|---|---|
| Burst on 1 instance (3 runs) | 0 | 84–106 | 925–1120 ms | 1 |
| HW2 load test, 100 clients, 45 s after 15 s of warm-up | 0 | 346 | 605 ms | 1 → 5 |
| Burst right after it (1 run) | 0 | 148 | 666 ms | 5 |

* A burst is over in about a second, before a new instance can help: one instance answered all 100 requests and they
  queued (median wait 0.4–0.5 s). Nothing was throttled or rejected.
* Under sustained load the logs show **4 cold starts**, up to the limit of 5 instances.
* With 5 instances the queue disappears (median wait 0 ms), but the burst still takes 0.6 s. Its requests open 100 new
  TLS connections at once, and that time is spent outside the handler.

### Cold start vs. warm start

After the app had scaled to zero, the first request took **19.9 s**; the following ones 17 ms (a single measurement).

* Importing the libraries took 0.30 s and loading the model 0.014 s.
* The container was created only about 17 s after the request was sent. That time belongs to the platform (finding a
  machine, getting the image), and the remaining 2–3 s passed between the container start and the first answer.
* So a smaller model would not help here. `--min-replicas 1` would, at the price of paying for an idle instance.

## Problems worth knowing about

* **Quota of 0 on a new subscription.** Azure reports a limit of 0 Container Apps environments until the
  `Microsoft.App` provider is registered; afterwards it is 1. `deploy.sh` registers it.
* **Parallel `az` commands break the login.** Two at once failed with "User does not exist in MSAL token cache".
  `deploy.sh` runs them one by one and uses `--no-wait` to overlap the slow step with the image push.
* **No log storage by default.** The environment was created without a Log Analytics workspace, so it has to be passed
  explicitly, otherwise there are no stored logs to search.
* **The first request to a brand-new app hung** for 120 s; later ones were fine. `deploy.sh` now waits for `/healthz`.

## Finding a request in the stored logs

Portal → `cifar-classifier-logs` → Logs (new lines need a minute or two to appear):

```kusto
ContainerAppConsoleLogs_CL | where Log_s has "<request id>" | project TimeGenerated, Log_s
```
