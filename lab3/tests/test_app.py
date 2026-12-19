import base64
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app  # noqa: E402
from client import load_samples  # noqa: E402

client = TestClient(app)
JSON = {"content-type": "application/json"}


def test_predicts_real_images():
    body, labels = load_samples(64)
    response = client.post("/predict", content=body, headers=JSON)
    assert response.status_code == 200
    predicted = [p["label"] for p in response.json()]
    assert len(predicted) == 64
    assert sum(p == t for p, t in zip(predicted, labels)) / 64 > 0.8


def test_timing_header_and_log_line_match(capsys):
    response = client.post("/predict", content=load_samples(1)[0], headers=JSON)
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    timing = json.loads(response.headers["X-Timing"])
    assert line["request_id"] == response.headers["X-Request-Id"]
    assert {k: line[k] for k in timing} == timing
    assert timing["server_ms"] >= timing["inference_ms"] > 0


@pytest.mark.parametrize(
    "images", [[], ["not base64!"], [base64.b64encode(b"short").decode()], ["AAAA"] * 65], ids=["empty", "junk", "size", "many"]
)
def test_bad_input_is_rejected(images):
    assert client.post("/predict", json={"images": images}).status_code == 422


def test_healthz():
    assert client.get("/healthz").json() == {"ok": True}
