#!/usr/bin/env bash
# The experiments beyond the main sweep (about 2.5 h in total). Run from lab2/ with the venv active.
set -euo pipefail
cd "$(dirname "$0")/.."
SHORT="--duration 30 --warmup 10"   # 30 s windows: these sweeps have many more configurations

# 1. unpredictable traffic: quiet periods with random bursts, open loop
python benchmark/bursty.py

# 2. scaling out: 1, 2 and 4 server processes, with and without batching
python benchmark/run_benchmark.py --replicas 1 2 4 --concurrency 32 128 $SHORT --tag replicas --out results/raw_replicas.jsonl

# 3. tuning the batching window: Ray Serve's fixed wait, BentoML's latency budget
python benchmark/run_benchmark.py --tools ray --batching 1 --batch-wait-ms 0 2 5 10 20 50 --concurrency 8 32 128 $SHORT \
    --tag window --out results/raw_window.jsonl
python benchmark/run_benchmark.py --tools bentoml --batching 1 --max-latency-ms 20 50 100 1000 --concurrency 32 128 $SHORT \
    --tag window --out results/raw_window.jsonl

python benchmark/make_report.py
