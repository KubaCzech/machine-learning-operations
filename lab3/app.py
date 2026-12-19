"""Serverless handler for the CIFAR-10 classifier: FastAPI + ONNX Runtime.

    POST /predict   {"images": ["<base64 of 3072 raw uint8 bytes, 32x32x3 RGB>", ...]}
                    -> [{"label", "class_id", "confidence"}, ...]      (same API as HW2)
    GET  /healthz

Every request writes one JSON line to stdout (which the cloud collects), splitting the server time into
decode / queue / inference. The same numbers go back in response headers, so the client can tell
how much of its latency was network.
"""

from __future__ import annotations

import time

STARTED = time.perf_counter()  # before the heavy imports: they are part of the cold start

import asyncio  # noqa: E402
import base64  # noqa: E402
import binascii  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from fastapi import FastAPI, HTTPException, Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

IMPORTED = time.perf_counter()

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "models" / "lab3"))
INSTANCE = os.environ.get("CONTAINER_APP_REPLICA_NAME") or socket.gethostname()
IMAGE_SHAPE = (32, 32, 3)
IMAGE_BYTES = 32 * 32 * 3
MAX_IMAGES = 64


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, "instance": INSTANCE, **fields}), flush=True)


def ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 3)


# Loaded at import, i.e. once per container and not once per request.
options = ort.SessionOptions()
options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))  # the container gets at most 1 vCPU
session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), options, providers=["CPUExecutionProvider"])
CLASSES: list[str] = json.loads((MODEL_DIR / "classes.json").read_text())
session.run(["probs"], {"images": np.zeros((1, *IMAGE_SHAPE), dtype=np.uint8)})  # the first run is slower
log("startup", import_ms=ms(STARTED, IMPORTED), model_load_ms=ms(IMPORTED, time.perf_counter()))

app = FastAPI(title="CIFAR-10 classifier")
inference_lock = asyncio.Lock()  # one inference at a time, so waiting is logged as queueing, not as a slow model
served = 0


class PredictRequest(BaseModel):
    images: list[str] = Field(min_length=1, max_length=MAX_IMAGES)


def decode_images(images: list[str]) -> np.ndarray:
    raw = [base64.b64decode(image, validate=True) for image in images]
    if any(len(r) != IMAGE_BYTES for r in raw):
        raise ValueError
    return np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, *IMAGE_SHAPE)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.post("/predict")
async def predict(request: PredictRequest, response: Response) -> list[dict]:
    global served
    start = time.perf_counter()
    request_id = uuid.uuid4().hex[:8]
    try:
        batch = decode_images(request.images)
    except (ValueError, binascii.Error):
        raise HTTPException(422, f"every image must be {IMAGE_BYTES} raw uint8 bytes (32x32x3 RGB), base64-encoded")
    decoded = time.perf_counter()

    async with inference_lock:
        acquired = time.perf_counter()
        # in a thread, so the event loop keeps accepting requests
        probs = (await asyncio.to_thread(session.run, ["probs"], {"images": batch}))[0]
        inferred = time.perf_counter()
        served += 1
        first = served == 1

    predictions = [
        {"label": CLASSES[i], "class_id": int(i), "confidence": round(float(p[i]), 4)}
        for i, p in zip(probs.argmax(axis=1), probs)
    ]
    timing = {
        "decode_ms": ms(start, decoded),
        "queue_ms": ms(decoded, acquired),
        "inference_ms": ms(acquired, inferred),
        "server_ms": ms(start, time.perf_counter()),
    }
    log("predict", request_id=request_id, images=len(batch), first_on_instance=first,
        labels=[p["label"] for p in predictions[:8]], **timing)
    response.headers["X-Request-Id"] = request_id
    response.headers["X-Instance"] = INSTANCE
    response.headers["X-First-On-Instance"] = str(int(first))
    response.headers["X-Timing"] = json.dumps(timing)
    return predictions
