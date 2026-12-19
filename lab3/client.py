"""Call the deployed model and show where the time goes (obligatory experiment 1).

    python client.py --url https://<app>.azurecontainerapps.io
    python client.py --url http://127.0.0.1:8080 -n 4 --repeat 20

Every phase of the HTTP call is timed separately. The first request opens the connection
(DNS + TCP + TLS); the following ones reuse it. "network" is the waiting time that the server does not account for.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import socket
import ssl
import statistics
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "models" / "lab2"


def load_samples(n: int) -> tuple[bytes, list[str]]:
    """Request body with the first n CIFAR-10 test images, and their true labels."""
    images = np.load(SAMPLES / "sample_images.npy")[:n]
    classes = json.loads((ROOT / "models" / "lab3" / "classes.json").read_text())
    labels = [classes[i] for i in np.load(SAMPLES / "sample_labels.npy")[:n]]
    return json.dumps({"images": [base64.b64encode(i.tobytes()).decode() for i in images]}).encode(), labels


def connect(url: str, timeout: float) -> tuple[http.client.HTTPConnection, dict[str, float]]:
    """Open the connection by hand, to time DNS, TCP and TLS one by one."""
    parts = urlsplit(url)
    https = parts.scheme == "https"
    port = parts.port or (443 if https else 80)
    t0 = time.perf_counter()
    family, _, _, _, address = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)[0]
    t1 = time.perf_counter()
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect(address)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t2 = time.perf_counter()
    if https:
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=parts.hostname)
    t3 = time.perf_counter()
    connection = http.client.HTTPConnection(parts.hostname, port, timeout=timeout)
    connection.sock = sock
    return connection, {"dns": (t1 - t0) * 1e3, "tcp": (t2 - t1) * 1e3, "tls": (t3 - t2) * 1e3}


def call(connection: http.client.HTTPConnection, body: bytes) -> tuple[list[dict], dict[str, float], dict]:
    t0 = time.perf_counter()
    connection.request("POST", "/predict", body, {"content-type": "application/json"})
    response = connection.getresponse()
    data = response.read()
    total = (time.perf_counter() - t0) * 1e3
    if response.status != 200:
        raise SystemExit(f"HTTP {response.status}: {data[:500]!r}")
    server = json.loads(response.headers["X-Timing"])
    times = {
        "network": total - server["server_ms"],
        "decode": server["decode_ms"],
        "queue": server["queue_ms"],
        "inference": server["inference_ms"],
        "total": total,
    }
    return json.loads(data), times, dict(response.headers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="base URL of the service")
    parser.add_argument("-n", type=int, default=1, help="images per request")
    parser.add_argument("--repeat", type=int, default=10, help="additional requests on the same connection")
    parser.add_argument("--timeout", type=float, default=120, help="seconds; must survive a cold start")
    args = parser.parse_args()

    body, labels = load_samples(args.n)
    connection, setup = connect(args.url, args.timeout)
    predictions, first, headers = call(connection, body)

    for prediction, label in zip(predictions, labels):
        mark = "ok " if prediction["label"] == label else "BAD"
        print(f"{mark} predicted {prediction['label']:<10} p={prediction['confidence']:.3f}   true: {label}")
    headers = {k.lower(): v for k, v in headers.items()}
    print(f"\nrequest id {headers['x-request-id']} (look for it in the server logs), instance {headers['x-instance']}")
    if headers["x-first-on-instance"] == "1":
        print("this was the first request on its instance, so the first total may include a cold start")

    warm = [call(connection, body)[1] for _ in range(args.repeat)]
    print(f"\n{'ms':<12}{'first':>10}{f'median of {args.repeat}':>16}")
    for phase in ("dns", "tcp", "tls"):
        print(f"{phase:<12}{setup[phase]:>10.2f}{'reused':>16}")
    for phase in ("network", "decode", "queue", "inference", "total"):
        median = f"{statistics.median(t[phase] for t in warm):.2f}" if warm else "-"
        print(f"{phase:<12}{first[phase]:>10.2f}{median:>16}")
    print(f"{'with setup':<12}{first['total'] + sum(setup.values()):>10.2f}")


if __name__ == "__main__":
    main()
