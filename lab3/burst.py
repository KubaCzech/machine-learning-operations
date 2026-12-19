"""Send N requests at the same moment and report what happened (obligatory experiment 2).

    python burst.py --url https://<app>.azurecontainerapps.io -n 100

HW2's benchmark/loadtest.py keeps N clients busy for a minute; here every request is sent exactly once,
each on its own connection, so this is the sudden spike that makes a serverless platform scale out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter

import aiohttp
import numpy as np

from client import load_samples


async def one(session: aiohttp.ClientSession, url: str, body: bytes) -> dict:
    start = time.perf_counter()
    try:
        async with session.post(f"{url}/predict", data=body, headers={"content-type": "application/json"}) as r:
            await r.read()
            result = {"status": str(r.status)}
            if r.status == 200:
                result |= json.loads(r.headers["X-Timing"])
                result |= {"instance": r.headers["X-Instance"], "first": r.headers["X-First-On-Instance"] == "1"}
    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
        result = {"status": type(error).__name__}
    return result | {"latency_ms": (time.perf_counter() - start) * 1e3}


async def run_burst(url: str, n: int, timeout: float) -> dict:
    body, _ = load_samples(1)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=timeout)) as session:
        start = time.perf_counter()
        results = await asyncio.gather(*[one(session, url, body) for _ in range(n)])
        wall = time.perf_counter() - start

    ok = [r for r in results if r["status"] == "200"]
    report = {
        "requests": n,
        "failed": n - len(ok),
        "statuses": dict(Counter(r["status"] for r in results)),
        "wall_time_s": round(wall, 3),
        "throughput_rps": round(len(ok) / wall, 1),
    }
    if ok:
        for key in ("latency_ms", "queue_ms", "inference_ms"):
            p50, p95 = np.percentile([r[key] for r in ok], [50, 95])
            report[key] = {"p50": round(p50, 1), "p95": round(p95, 1)}
        report["requests_per_instance"] = dict(Counter(r["instance"] for r in ok).most_common())
        report["new_instances"] = sum(r["first"] for r in ok)  # instances whose first ever request was in this burst
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="base URL of the service")
    parser.add_argument("-n", type=int, default=100, help="number of simultaneous requests")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_burst(args.url.rstrip("/"), args.n, args.timeout)), indent=2))


if __name__ == "__main__":
    main()
