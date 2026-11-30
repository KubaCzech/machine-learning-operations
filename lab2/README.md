# HW2: serving a model as an API and benchmarking dynamic batching

Task: [`homeworks/HOMEWORK2.MD`](../homeworks/HOMEWORK2.MD)

The CIFAR-10 classifier from HW1 (a small ResNet, 692k parameters, 90.73% test accuracy) is exported to TorchScript and
served as a REST API by two frameworks, **BentoML** (adaptive batching) and **Ray Serve** (dynamic batching). Each is
load-tested with and without batching on an Apple Silicon GPU (MPS).

**What came out:**

* Batching raised the throughput of one server **3.5× in BentoML** (425 → 1501 samples/s) and **1.9× in Ray Serve**
  (471 → 907), while *lowering* p95 latency under load.
* **The GPU was never the bottleneck.** With batching it is 36% busy; the limit is Python and HTTP around the model.
* **Batching and replicas multiply.** One BentoML replica with batching (1597 samples/s) beats four without (1392);
  four with batching reach about 4100. Ray Serve does not scale on one machine at all: its single HTTP proxy is the limit.
* **Under bursty traffic batching is what keeps the service up:** p95 during bursts is 77 ms with BentoML's adaptive
  batching, 222 ms with Ray Serve's fixed window and 1.7 s without batching.
* **No fixed batching window is right for every load:** the best Ray Serve window is 2 ms at 8 clients and 50 ms at 128.
  Adaptive batching needs no window, but it remembers past traffic and can collapse if its latency budget is set too tight.

## 1. What is batching?

A GPU model call has a large fixed cost and a tiny cost per extra input. Here one call takes **1.9 ms for 1 image and
6.4 ms for 64 images** (0.1 ms per image), so the bare model does 520 images/s one by one and 10,000 images/s in
batches of 64. Clients, however, send images one at a time. **Server-side batching** closes that gap: the server holds
incoming requests for a moment, runs them through the model as one batch, and splits the results back. The price is the
waiting time, so batching trades latency at low load for throughput at high load.

![batching concept](results/batching_concept.png)

*The same 12 requests served one by one (top) and with a 5 ms batching window (bottom); the numbers are batch sizes.
The burst of 10 is finished in 8 ms instead of 20 ms, but the two lonely requests on the right wait 5 ms for nothing.*

The two families differ in who decides how long to wait:

| | Dynamic batching (fixed window) | Adaptive batching |
|---|---|---|
| Rule | Send the batch when it has `max_batch_size` requests **or** a fixed time has passed since the first one | The server measures how long batches take and how fast requests arrive, and decides for every batch whether waiting is worth it |
| You set | max batch size + wait time | max batch size + a latency budget |
| Good | Simple, stateless, behaves the same at any time | Nothing to tune per load level; no waiting when traffic is low; large batches when it is high |
| Bad | The right window depends on the load: too short gives small batches, too long taxes every request at low load | Has internal state, so behaviour depends on past traffic; harder to reason about; rejects requests it predicts will miss the budget |
| Frameworks | NVIDIA Triton (`max_queue_delay_microseconds`), TorchServe (`max_batch_delay`), Ray Serve (`batch_wait_timeout_s`), LitServe (`batch_timeout`), TensorFlow Serving (`batch_timeout_micros`) | BentoML (`max_latency_ms`) |

## 2. The service

Both servers load the same TorchScript model through the same code ([`common.py`](common.py)); normalisation and softmax
are inside the exported model, so the API takes raw pixels. Turning batching on is one line in either framework:

```python
@bentoml.api(batchable=True, max_batch_size=64, max_latency_ms=1000)       # BentoML, service.py
@serve.batch(max_batch_size=64, batch_wait_timeout_s=0.005)                # Ray Serve, ray_app.py
```

In BentoML the method simply receives a longer list. In Ray Serve it receives a list of requests and has to split the
predictions back itself (8 more lines).

```bash
BATCHING=1 bentoml serve service:CifarClassifier --port 3111               # or: BATCHING=1 serve run ray_serve.yaml

curl -s -X POST http://127.0.0.1:3111/predict -H 'content-type: application/json' -d @sample_request.json
# [{"label": "cat", "class_id": 3, "confidence": 0.9572}]
```

<img src="sample_image.png" width="96" alt="the image in sample_request.json: a cat">

`sample_request.json` holds the first CIFAR-10 test image (a cat, above enlarged) as base64 of its 3,072 raw bytes.

## 3. How the load test works: requests, clients, concurrency, processes

```mermaid
flowchart LR
    subgraph LG["Load generator (up to 4 OS processes)"]
        C1["client 1"]
        C2["client 2"]
        CN["client N"]
    end
    subgraph S["Server process = 1 replica"]
        H["HTTP handling<br/>(Python)"] --> Q["batcher<br/>queue"] --> M["model on the GPU<br/>one call at a time"]
    end
    C1 & C2 & CN -- "POST /predict, 1 image" --> H
```

* **Request:** one HTTP POST with one image, answered with one prediction. So requests/s = samples/s.
* **Client:** one simulated user, a loop of *send a request → wait for the answer → send the next one*
  (a **closed loop**). A client is a lightweight coroutine, not a process.
* **Concurrency N:** the number of such clients running at once, so at most N requests are in flight. It is not a
  request rate: the rate follows from it as throughput ≈ N / latency. Only with N > 1 can the server find several
  requests waiting at the same moment, which is the only time batching can do anything.
* **Process:** an operating-system process with its own Python interpreter, which runs Python code on one core at a
  time (the GIL). The N clients are spread over up to 4 processes so that the load generator is never the limit
  (the busiest one uses under 25% of a core).
* **Replica** (a "worker" in BentoML): one server process with its own copy of the model and its own batcher.
  Everything uses 1 replica unless stated otherwise.

**Method:** throughput over a 60 s window after a 15 s warm-up, latency percentiles measured at the client, concurrency
1 to 128, 3 repeats (mean reported), client and server on the same laptop (11 CPU cores, 18 GB RAM, PyTorch 2.5.1),
always on AC power. Batching settings: `max_batch_size=64`, BentoML `max_latency_ms=1000`, Ray Serve window 5 ms.
The three extra experiments (sections 7 to 9) use 30 s windows after a 10 s warm-up.
Full tables: [`results/results.md`](results/results.md).

## 4. Result: batching on one replica

| Concurrency | BentoML, no batching | BentoML, adaptive batching | Ray Serve, no batching | Ray Serve, dynamic batching |
|---|---|---|---|---|
| 1 | **393 samples/s**, p95 3.5 ms | 237 samples/s, p95 20.0 ms | 219 samples/s, p95 5.9 ms | 70 samples/s, p95 16.9 ms |
| 8 | 423 samples/s, p95 26.0 ms | **994 samples/s**, p95 10.9 ms | 471 samples/s, p95 19.2 ms | 462 samples/s, p95 19.3 ms |
| 32 | 376 samples/s, p95 126 ms | **1501 samples/s**, p95 24.2 ms | 458 samples/s, p95 80.0 ms | 907 samples/s, p95 44.0 ms |
| 128 | 391 samples/s, p95 494 ms | **1473 samples/s**, p95 393 ms | 449 samples/s, p95 350 ms | 840 samples/s, p95 191 ms |

![knee](results/knee.png)

*Each point is one concurrency level. Moving right is more throughput, moving up is worse latency; the **knee** is where
a curve stops going right and only goes up.*

* **Without batching the knee is at 2 clients.** The model serves one request per call, so throughput stops at about
  450 samples/s and every extra client only makes the queue longer (the dashed lines go straight up).
* **With batching the knee moves to about 32 clients** in both tools. Up to there more clients mean bigger batches, so
  throughput grows while p95 stays under 45 ms. Past it only latency grows.
* **At 32 clients BentoML with batching has 4× the throughput and 5× lower p95** than without. Batching is not a
  latency-for-throughput trade once the server is busy: the alternative to waiting in a batch is waiting in a queue.
* **At 1 client batching only costs:** there is nobody to share a batch with. Ray Serve pays its window on every request
  (70 vs 219 samples/s).

## 5. Who is the bottleneck?

![bottleneck](results/bottleneck.png)

| 32 clients | Throughput | GPU busy | Time in model | Mean batch | Server CPU [cores] |
|---|---|---|---|---|---|
| BentoML, no batching | 451 samples/s | 61% | 84% | 1 | worker 0.94 |
| BentoML, batching | 1607 samples/s | 36% | 38% | 19.8 | worker 0.77 |
| Ray Serve, no batching | 465 samples/s | 59% | 98% | 1 | replica 1.48, proxy 0.78 |
| Ray Serve, batching | 899 samples/s | 41% | 53% | 9.1 | replica 1.62, **proxy 1.53** |

* **Without batching: the fixed cost of a model call.** A call takes about 2 ms whatever the batch size and calls run
  one after another, so the ceiling is 1 / 2.1 ms ≈ 470 samples/s. The GPU is only 60% busy while "saturated".
* **BentoML with batching: its single Python process.** The GPU is *less* busy than without batching (36%) at 3.5× the
  throughput. Nothing is saturated; HTTP handling (about 0.4 ms of Python per request) and model calls take turns
  inside one process. More throughput therefore needs more processes, not a bigger batch (section 8).
* **Ray Serve with batching: the HTTP proxy.** In Ray Serve the process that runs the model does not speak HTTP.
  A separate process, the **proxy**, accepts every HTTP request, picks a replica and forwards the request to it as an
  internal call, then relays the answer back: client → proxy → replica → proxy → client. That design lets replicas
  live on many machines, but each request pays for two extra hops in Python. In BentoML the process that accepts the
  HTTP request also runs the model, so there is no hop. Here the proxy burns 1.5 cores and feeds the replica too
  slowly to fill batches: the mean batch stalls near 10 even with 128 clients, where BentoML always sends a full 64
  (right plot). That is why Ray Serve gains 1.9× and BentoML 3.5×.
* **On CPU batching gives only 1.3×** (BentoML, 915 → 1183 samples/s at 32 clients): CPU time grows almost linearly with
  batch size, so there is no fixed cost to share. Batching pays off in proportion to how sub-linear the model is.

## 6. Dynamic vs adaptive in practice

BentoML's dispatcher fits a linear model `time = a·batch_size + b` to its last 50 batches and keeps a running average
of how long requests have waited. It holds the queue only while waiting is predicted to pay off. On a fresh server with
one client it learns not to wait at all, and under load it builds full batches by itself. Ray Serve always waits its
window. The flip side of learning is **memory**:

| One server, phases back to back | BentoML (adaptive) | Ray Serve (5 ms window) |
|---|---|---|
| 1 client, fresh server | 399 samples/s, p95 2.6 ms | 83 samples/s, p95 13.3 ms |
| 128 clients | 1745 samples/s | 790 samples/s |
| 1 client, right after | **23 samples/s**, p95 67 ms | 86 samples/s, p95 13.0 ms |
| 1 client, 30 s later | 158 samples/s, p95 19.5 ms | 84 samples/s, p95 13.1 ms |

After the heavy phase the dispatcher still believes requests usually wait tens of milliseconds, so it holds a lone
request hoping for company. That wait feeds the same average, so the state fades only slowly: a 17× drop that Ray
Serve, having no state, does not show.

## 7. Unpredictable traffic: quiet periods with random bursts

The closed-loop clients above are polite: when the server slows down, they slow down too. Real users are not. Here
requests arrive in an **open loop**, at moments drawn in advance whether or not earlier ones were answered: 50 requests/s
with five 2-second bursts of 800 requests/s at random moments (about twice what a server without batching can handle).
Latency counts from the moment a request was due to be sent.

![bursty](results/bursty.png)

| Mean of 3 traffic patterns | Quiet: p50 / p95 | During bursts: p50 / p95 | 2 s after a burst: p95 |
|---|---|---|---|
| BentoML, no batching | **6.4** / 14.0 ms | 1042 / 1692 ms | 1671 ms |
| BentoML, adaptive batching | 11.3 / 17.7 ms | **8 / 77 ms** | 18 ms |
| Ray Serve, no batching | 7.5 / 12.2 ms | 897 / 1452 ms | 1406 ms |
| Ray Serve, 5 ms window | 13.3 / 16.9 ms | 24 / 222 ms | 30 ms |
| Ray Serve, 2 ms window | 9.2 / **11.9** ms | 38 / 272 ms | **16 ms** |

* **Without batching a burst is an outage.** Requests arrive faster than they can be served, the queue grows for the
  whole burst, and latency reaches 1.7 s and stays there for seconds after the burst is over (dashed lines).
* **Batching absorbs the burst, and BentoML does it best:** p95 of 77 ms during bursts against 222 ms for Ray Serve.
  The adaptive dispatcher grows its batches the moment a queue appears, with no setting to get wrong.
* **The price is paid in the quiet periods.** BentoML with batching answers a typical quiet request in 11.3 ms instead
  of 6.4 ms, and shows isolated spikes up to 100 ms between bursts (solid blue line): the memory effect from section 6.
  It is far milder here than in the back-to-back test, and small next to the 20× gain during bursts.
* **For Ray Serve the window is a dial between the two phases:** 2 ms is better when quiet, 5 ms is better in a burst.
* **An idle machine is a slow machine.** Even without batching a quiet request takes 6.4 ms, against 2.4 ms for a
  single client sending back to back. Timed in-process, a model call takes 1.8 ms when calls follow each other and
  6.8 ms when they come 20 ms apart, as the CPU and GPU drop to low-power states in between. Latency measured under
  constant load therefore understates what a lightly used service delivers.

## 8. Scaling out: is batching still worth it with more replicas?

![replicas](results/replicas.png)

| 128 clients | 1 replica | 2 replicas | 4 replicas |
|---|---|---|---|
| BentoML, no batching | 403 samples/s | 830 | 1392 |
| BentoML, batching | 1597 samples/s | 3062 | 4086 |
| Ray Serve, no batching | 482 samples/s | 571 | 577 |
| Ray Serve, batching | 862 samples/s | 809 | 769 |

* **Batching and replicas are not alternatives, they multiply.** BentoML with batching is 4.0×, 3.7× and 2.9× faster
  than without at 1, 2 and 4 replicas. One replica with batching still beats four without, at a quarter of the memory.
* **BentoML scales, though not linearly** (1.9× with 2 replicas, 2.6× with 4): all replicas share one GPU and the
  laptop's cores with the load generator. The 4-replica result is also the noisiest (3600 to 4900 samples/s over the
  three runs). Latency improves too: p95 at 128 clients falls from 163 ms to 43 ms.
* **Ray Serve does not scale on one machine.** It runs one HTTP proxy per node, and that proxy already uses 1.6 cores,
  so extra replicas wait behind the same funnel. With batching, throughput even *falls* with more replicas: the same
  trickle of requests is split between more batchers, so each forms smaller batches (mean 12.9 → 9.8 → 5.3).
  This confirms the bottleneck found in section 5. On a real cluster Ray Serve would add proxies by adding nodes.

## 9. Tuning the batching window

![window](results/window.png)

**Ray Serve, `batch_wait_timeout_s`:**

* **0 ms is no batching at all** (mean batch 1.0): a window is needed for a batch to form.
* **The best window depends on the load:** 2 ms at 8 clients, 5 ms at 32, 50 ms at 128. A window that is right for a
  busy server is a disaster for a quiet one: 50 ms gives the highest throughput at 128 clients (1082 samples/s) and the
  lowest at 8 (115 vs 650).
* **Why long windows hurt at low load:** with fewer clients than `max_batch_size` a batch can never fill up, so every
  batch waits the whole window (right plot: the 8-client line is flat at 8). Throughput is then about
  clients / (window + service time).
* **Which window for a p95 ≤ 100 ms SLA?** **2 to 5 ms.** At 32 clients 5 ms gives the best throughput (921 samples/s)
  at p95 43 ms; 2 ms is within 8% of it and is the only setting that also helps at 8 clients. At 128 clients *no* window
  meets the SLA (best: 140 ms), so there the fix is capacity, not the window.

**BentoML, `max_latency_ms`:** this is not a window but a budget, and it changes nothing until it is too small.

| `max_latency_ms` | 32 clients | 128 clients |
|---|---|---|
| 1000 | 1591 samples/s, p95 23 ms, 0% rejected | 1614 samples/s, p95 68 ms, 0% rejected |
| 100 | 1592 samples/s, p95 23 ms, 0.2% rejected | 1574 samples/s, p95 66 ms, 2% rejected |
| 50 | 1631 samples/s on a fresh server; **0** after the 128-client run | **1 sample/s**, 100% rejected |
| 20 | 33 samples/s, 98% rejected | 7 samples/s, 100% rejected |

At 100 ms the server sheds 2% of the load at 128 clients and is otherwise unchanged. At 50 ms it worked until the first
overload, then rejected practically everything with 503 and did not recover even when the load went back to 32 clients.
My clients resend immediately after a rejection, which keeps the server overloaded, but a real client that retries
without backoff would do the same. So the budget must sit well above the real latency (here ≥ 100 ms, about 4× the p95
at the knee), and it should be load-tested past the knee before it goes to production.

## 10. So which is better: adaptive or dynamic batching?

Neither always. **Adaptive is the better default; dynamic is the choice when predictability matters most.**

| | Adaptive (BentoML) | Dynamic (Ray Serve) |
|---|---|---|
| Tuning | **None.** It follows the load by itself | The best window ranges from 2 ms (8 clients) to 50 ms (128); a wrong one costs over 5× in throughput (115 vs 650 samples/s) |
| Bursts | **p95 77 ms** | p95 222 ms with a 5 ms window |
| Low traffic, fresh server | **Free:** p95 2.6 ms, same as no batching | Pays the window on every request: p95 13 ms |
| Low traffic after a burst | Remembers the burst: 399 → 23 samples/s, recovers slowly | **Unchanged:** 83 → 86 samples/s |
| Failure mode | With a latency budget set too tight (50 ms) it rejected everything after one overload and did not recover | **None:** at worst it is slow |

**A caveat on the headline numbers.** This benchmark compares two *frameworks*, not two batching algorithms in
isolation. BentoML's higher throughput (1501 vs 907 samples/s on one replica) comes mostly from Ray Serve's HTTP proxy
(section 5), which caps it whichever window is used (at most 1082 samples/s, section 9) and however many replicas are
added (section 8). The rows above are the differences
that do come from the batching rule itself: they concern how each server reacts to changing load, not how fast it is
at its best. A clean comparison of the algorithms would need both of them inside the same server.

## 11. What I would run in production

**BentoML with adaptive batching, 2 to 4 replicas, `max_latency_ms` ≥ 100.** It has the highest throughput at every
load above 2 clients, the lowest latency up to the knee and in bursts, it scales with replicas, and it needs no
window tuning.
I would keep each replica below its knee (about 32 concurrent requests) and add replicas beyond that.

I would choose differently in two cases. If traffic is mostly quiet and p95 of single requests matters most, skip
batching (the fastest option up to 2 concurrent requests) or use Ray Serve with a 2 ms window, which is slower but
behaves the same at any time. And on a multi-node cluster Ray Serve's weakness measured here, one proxy on one machine,
would no longer apply.

## 12. Problems worth knowing about

* **TorchScript on MPS:** `torch.jit.load(..., map_location="mps")` fails on a float64 constant in the graph. Load on
  CPU, then `.to("mps")`.
* **NNPACK on Apple Silicon:** for CPU batches ≥ 16 PyTorch picks NNPACK convolutions, about 10× slower than the
  default. Disabled with `torch.backends.nnpack.set_flags(False)`.
* **The load generator can be the bottleneck:** a single-process `httpx` client delivered 2.5× fewer requests/s than
  `aiohttp` over several processes against the same server.
* **Power and background load ruin measurements:** the first full run was thrown away because the laptop was on
  battery and fell asleep, and the same configuration was 30% slower with 14 Docker containers idling in the background
  than with 3. The benchmark now records the power state, waits for AC power and repeats any window during which it changed.
* **The order of measurements matters** with adaptive batching (section 6): a 1-client run right after a 128-client run
  is several times slower than on a fresh server.

## Reproducing

```bash
cd lab2 && uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
python export_model.py                 # HW1 checkpoint -> models/lab2/model.pt
python benchmark/run_benchmark.py      # main sweep, about 2 h
python benchmark/hysteresis.py         # section 6
python benchmark/find_bottleneck.py    # section 5
benchmark/run_extras.sh                # sections 7 to 9, about 2.5 h
python benchmark/make_report.py        # results/results.md and all plots
```
