"""Unpredictable traffic: quiet periods interrupted by bursts, sent in an OPEN loop.

The main benchmark uses closed-loop clients (a client waits for its answer before sending the next
request), so the load politely slows down when the server does. Real traffic does not: requests arrive
when users send them. Here arrivals are a Poisson process whose rate jumps between a quiet level and
short bursts at random moments, and latency is counted from the moment a request was *supposed* to be
sent, so time spent queueing behind a slow server is not hidden.

    python benchmark/bursty.py                                  # both tools, with and without batching
    python benchmark/bursty.py --tools ray --batching 1 --batch-wait-ms 1 --label "Ray Serve, 1 ms window"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "benchmark"))
from loadtest import make_payload  # noqa: E402
from run_benchmark import (  # noqa: E402
    SERVERS,
    power_ok,
    power_state,
    server_window_stats,
    start_server,
    stats_by_process,
    stop_server,
    wait_for_power,
)

CLIENT_PROCESSES = 4
BIN_S = 0.5  # resolution of the latency-over-time series


def traffic_profile(seed: int, duration: float, quiet_rps: float, burst_rps: float, bursts: int, burst_s: float):
    """Arrival times [s] of a Poisson process with a piecewise-constant rate, and the burst intervals."""
    rng = np.random.default_rng(seed)
    # bursts start at random moments, at least 3 s apart and not in the first 3 s
    while True:
        starts = np.sort(rng.uniform(3.0, duration - burst_s - 1.0, bursts))
        if np.all(np.diff(starts) >= burst_s + 3.0):
            break
    intervals = [(float(s), float(s + burst_s)) for s in starts]
    arrivals = [np.sort(rng.uniform(0, duration, rng.poisson(quiet_rps * duration)))]
    for start, end in intervals:
        extra = rng.poisson((burst_rps - quiet_rps) * (end - start))
        arrivals.append(rng.uniform(start, end, extra))
    return np.sort(np.concatenate(arrivals)), intervals


async def _send_all(url: str, payload: bytes, arrivals: np.ndarray, t0: float) -> list:
    out: list = []
    headers = {"content-type": "application/json"}

    async def send(session: aiohttp.ClientSession, scheduled: float) -> None:
        sent = time.time() - t0
        try:
            async with session.post(url, data=payload, headers=headers) as response:
                await response.read()
                ok = response.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            ok = False
        # latency counts from the scheduled arrival; `sent - scheduled` is how late the client itself was
        out.append((scheduled, time.time() - t0 - scheduled, ok, sent - scheduled))

    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        tasks = []
        for scheduled in arrivals:
            delay = t0 + scheduled - time.time()
            if delay > 0.003:
                await asyncio.sleep(delay - 0.003)
            while time.time() < t0 + scheduled:  # spin for the last 3 ms: OS timers alone are several ms late
                await asyncio.sleep(0)
            tasks.append(asyncio.create_task(send(session, float(scheduled))))
        await asyncio.gather(*tasks)
    return out


def _worker(url: str, payload: bytes, arrivals: np.ndarray, t0: float, queue: mp.Queue) -> None:
    queue.put(np.array(asyncio.run(_send_all(url, payload, arrivals, t0)), dtype=np.float64).reshape(-1, 4))


def percentile(values: np.ndarray, q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


def run_bursty(url: str, replicas: int, arrivals: np.ndarray, intervals: list, duration: float, warmup: float) -> dict:
    """Send the traffic (arrival times are relative to the start of the measured window) and summarise it."""
    payload = make_payload()
    t0 = time.time() + 1.5 + warmup  # window start; requests with negative time are quiet warm-up traffic
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(f"{url}/predict", payload, arrivals[i::CLIENT_PROCESSES], t0, queue))
        for i in range(CLIENT_PROCESSES)
    ]
    for p in procs:
        p.start()
    time.sleep(max(0.0, t0 - time.time()))
    before = stats_by_process(url, replicas)
    time.sleep(max(0.0, t0 + duration - time.time()))
    after = stats_by_process(url, replicas)
    records = np.concatenate([queue.get(timeout=120) for _ in procs])
    for p in procs:
        p.join()

    records = records[records[:, 0] >= 0]  # drop the warm-up
    t, latency_ms, ok, lag_ms = records[:, 0], records[:, 1] * 1000, records[:, 2] == 1, records[:, 3] * 1000
    in_burst = np.zeros(len(t), dtype=bool)
    after_burst = np.zeros(len(t), dtype=bool)  # the 2 s right after a burst: does the server recover?
    for start, end in intervals:
        in_burst |= (t >= start) & (t < end)
        after_burst |= (t >= end) & (t < end + 2.0)
    quiet = ~in_burst & ~after_burst
    edges = np.arange(0, duration + BIN_S, BIN_S)
    bins = np.digitize(t, edges) - 1
    series = [latency_ms[ok & (bins == i)] for i in range(len(edges) - 1)]
    return {
        "requests_ok": int(ok.sum()),
        "requests_failed": int((~ok).sum()),
        "latency_p50_ms": percentile(latency_ms[ok], 50),
        "latency_p95_ms": percentile(latency_ms[ok], 95),
        "latency_p99_ms": percentile(latency_ms[ok], 99),
        "quiet_p50_ms": percentile(latency_ms[ok & quiet], 50),
        "quiet_p95_ms": percentile(latency_ms[ok & quiet], 95),
        "burst_p50_ms": percentile(latency_ms[ok & in_burst], 50),
        "burst_p95_ms": percentile(latency_ms[ok & in_burst], 95),
        "after_burst_p50_ms": percentile(latency_ms[ok & after_burst], 50),
        "after_burst_p95_ms": percentile(latency_ms[ok & after_burst], 95),
        "client_send_lag_p50_ms": percentile(lag_ms, 50),  # the load generator's own lateness
        "client_send_lag_p95_ms": percentile(lag_ms, 95),
        "series_bin_s": BIN_S,
        "series_requests": [int((bins == i).sum()) for i in range(len(edges) - 1)],
        "series_p50_ms": [percentile(s, 50) for s in series],
        "series_p95_ms": [percentile(s, 95) for s in series],
        **server_window_stats(before, after),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tools", nargs="+", default=["bentoml", "ray"], choices=list(SERVERS))
    parser.add_argument("--batching", nargs="+", type=int, default=[0, 1], choices=[0, 1])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="one traffic pattern per seed")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--warmup", type=float, default=10.0, help="quiet traffic before the window [s]")
    parser.add_argument("--quiet-rps", type=float, default=50.0)
    parser.add_argument("--burst-rps", type=float, default=800.0)
    parser.add_argument("--bursts", type=int, default=5)
    parser.add_argument("--burst-s", type=float, default=2.0)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--max-latency-ms", type=int, default=1000, help="BentoML latency budget")
    parser.add_argument("--batch-wait-ms", type=float, default=5, help="Ray Serve batch_wait_timeout")
    parser.add_argument("--label", help="name of the configuration in the report (default: tool + batching)")
    parser.add_argument("--out", default=str(LAB / "results" / "bursty.jsonl"))
    args = parser.parse_args()

    (LAB / "results" / "logs").mkdir(parents=True, exist_ok=True)
    for tool in args.tools:
        for batching in args.batching:
            env = {
                "BATCHING": str(batching),
                "DEVICE": "mps",
                "REPLICAS": str(args.replicas),
                "MAX_BATCH_SIZE": "64",
                "MAX_LATENCY_MS": str(args.max_latency_ms),
                "BATCH_WAIT_MS": str(args.batch_wait_ms),
            }
            proc = start_server(tool, env, LAB / "results" / "logs" / f"bursty_{tool}_batching{batching}.log")
            try:
                for seed in args.seeds:  # the server keeps running between seeds, as it would in production
                    while True:
                        wait_for_power()
                        arrivals, intervals = traffic_profile(
                            seed, args.duration, args.quiet_rps, args.burst_rps, args.bursts, args.burst_s
                        )
                        # quiet traffic before the window (negative times), so the server is warm when it starts
                        n_warmup = int(args.quiet_rps * args.warmup)
                        quiet_warmup = np.sort(-np.random.default_rng(seed).uniform(0, args.warmup, n_warmup))
                        result = run_bursty(
                            SERVERS[tool]["url"],
                            args.replicas,
                            np.concatenate([quiet_warmup, arrivals]),
                            intervals,
                            args.duration,
                            args.warmup,
                        )
                        if power_ok(power_state()):
                            break
                        print("power changed during the run, measuring again", flush=True)
                    record = {
                        "tool": tool,
                        "batching": bool(batching),
                        "label": args.label,
                        "seed": seed,
                        "replicas": args.replicas,
                        "max_latency_ms": args.max_latency_ms if tool == "bentoml" else None,
                        "batch_wait_ms": args.batch_wait_ms if tool == "ray" else None,
                        "duration_s": args.duration,
                        "quiet_rps": args.quiet_rps,
                        "burst_rps": args.burst_rps,
                        "burst_intervals_s": intervals,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        **result,
                    }
                    with open(args.out, "a") as f:
                        f.write(json.dumps(record) + "\n")
                    print(
                        f"{tool} batching={batching} seed={seed}: quiet p95 {record['quiet_p95_ms']:.1f} ms, "
                        f"burst p95 {record['burst_p95_ms']:.1f} ms, after burst p95 {record['after_burst_p95_ms']:.1f} ms, "
                        f"mean batch {record['server_mean_batch_size']}, failed {record['requests_failed']}",
                        flush=True,
                    )
            finally:
                stop_server(tool, proc)


if __name__ == "__main__":
    main()
