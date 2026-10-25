#!/usr/bin/env python3
"""
load_test.py — Sub-stage 6.1: Multi-Client Concurrent Load Generator
Evaluates system throughput, latency distribution, and SLO violation rates across
concurrency levels C in [1, 5, 10, 20] under both Baseline and Proposed modes.

Usage:
  python load_test.py --mode baseline
  python load_test.py --mode proposed
"""

import argparse
import asyncio
import json
import os
import time
from typing import Dict, List, Tuple
import httpx
import numpy as np
import torch

from serialization import serialize_tensor


async def run_single_request(
    client: httpx.AsyncClient,
    url: str,
    payload: bytes,
    sem: asyncio.Semaphore,
) -> Tuple[float, bool]:
    """Sends a single inference request constrained by the concurrency semaphore."""
    async with sem:
        t0 = time.perf_counter()
        try:
            res = await client.post(
                url,
                content=payload,
                headers={"Content-Type": "application/octet-stream"},
                timeout=45.0,
            )
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            is_success = (res.status_code == 200)
            return rtt_ms, is_success
        except Exception:
            return 0.0, False


async def run_concurrency_level(
    gateway_url: str,
    mode: str,
    concurrency: int,
    num_requests: int,
    warmup_requests: int,
    link_mbps: float,
    slo_ms: float,
    payload: bytes,
) -> Dict:
    """Evaluates the pipeline under a specific client concurrency level C."""
    predict_endpoint = f"{gateway_url}/predict?mode={mode}&link_mbps={link_mbps}"
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=5.0),
        limits=httpx.Limits(max_keepalive_connections=50, max_connections=concurrency + 10),
    ) as client:
        # 1. Warm-up
        if warmup_requests > 0:
            warmup_tasks = [
                run_single_request(client, predict_endpoint, payload, sem)
                for _ in range(warmup_requests)
            ]
            await asyncio.gather(*warmup_tasks)

        # 2. Measurement Phase
        t_start = time.perf_counter()
        bench_tasks = [
            run_single_request(client, predict_endpoint, payload, sem)
            for _ in range(num_requests)
        ]
        results = await asyncio.gather(*bench_tasks)
        total_duration_sec = time.perf_counter() - t_start

    # Filter successful latencies
    latencies = [rtt for rtt, success in results if success and rtt > 0.0]
    completed_reqs = len(latencies)

    if completed_reqs == 0:
        raise RuntimeError(f"All requests failed at concurrency level C={concurrency}!")

    throughput_rps = completed_reqs / total_duration_sec
    mean_lat = float(np.mean(latencies))
    p50_lat = float(np.percentile(latencies, 50))
    p95_lat = float(np.percentile(latencies, 95))
    p99_lat = float(np.percentile(latencies, 99))

    violations = sum(1 for lat in latencies if lat > slo_ms)
    violation_rate = (violations / completed_reqs) * 100.0

    return {
        "concurrency": concurrency,
        "total_requests": num_requests,
        "completed_requests": completed_reqs,
        "duration_sec": round(total_duration_sec, 2),
        "throughput_rps": round(throughput_rps, 2),
        "mean_latency_ms": round(mean_lat, 2),
        "p50_ms": round(p50_lat, 2),
        "p95_ms": round(p95_lat, 2),
        "p99_ms": round(p99_lat, 2),
        "slo_target_ms": slo_ms,
        "slo_violations": violations,
        "slo_violation_rate_pct": round(violation_rate, 2),
        "raw_latencies": [round(l, 2) for l in latencies],
    }


def print_summary_table(mode: str, level_results: List[Dict]):
    """Formats and prints the concurrency evaluation table."""
    print("\n" + "=" * 105)
    print(f"CONCURRENCY STRESS EVALUATION: MODE = {mode.upper()}")
    print("=" * 105)
    print(f"{'Concurrency (C)':^15} | {'Throughput':^14} | {'Mean Latency':^14} | {'p50 (ms)':^12} | {'p95 (ms)':^12} | {'p99 (ms)':^12} | {'SLO Violation':^14}")
    print("-" * 105)
    for r in level_results:
        c_str = f"{r['concurrency']} clients"
        tp_str = f"{r['throughput_rps']:.2f} req/s"
        mean_str = f"{r['mean_latency_ms']:.1f} ms"
        p50_str = f"{r['p50_ms']:.1f}"
        p95_str = f"{r['p95_ms']:.1f}"
        p99_str = f"{r['p99_ms']:.1f}"
        viol_str = f"{r['slo_violation_rate_pct']:.1f}%"
        print(f"{c_str:^15} | {tp_str:^14} | {mean_str:^14} | {p50_str:^12} | {p95_str:^12} | {p99_str:^12} | {viol_str:^14}")
    print("=" * 105)


def save_experiment_results(mode: str, level_results: List[Dict], filepath: str = "experiment_results.json"):
    """Merges mode results into experiment_results.json."""
    data = {}
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}

    data[mode] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "concurrency_sweep": level_results,
    }

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[SUCCESS] Experiment data saved to '{filepath}'.")


async def main():
    parser = argparse.ArgumentParser(description="Multi-Client Concurrent Load Generator")
    parser.add_argument("--mode", type=str, choices=["baseline", "proposed"], default="proposed",
                        help="'baseline' (FP32, B=1) or 'proposed' (FP16, AIMD)")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 5, 10, 20],
                        help="List of concurrency levels to evaluate")
    parser.add_argument("--requests", type=int, default=25,
                        help="Number of requests per concurrency level")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Warm-up requests per level")
    parser.add_argument("--slo", type=float, default=60.0,
                        help="Target SLO deadline in ms")
    parser.add_argument("--link-mbps", type=float, default=20.0,
                        help="Emulated network link bandwidth in Mbps")
    parser.add_argument("--gateway-url", type=str, default="http://127.0.0.1:8000",
                        help="Gateway base URL")

    args = parser.parse_args()

    # Pre-generate synthetic image tensor
    torch.manual_seed(42)
    sample_image = torch.randn(3, 224, 224, dtype=torch.float32)
    payload_bytes = serialize_tensor(sample_image, compress_fp16=False)

    print("=" * 75)
    print(f"[LOAD TEST] Starting Concurrency Sweep: Mode={args.mode.upper()}")
    print(f"  - Target URL:        {args.gateway_url}")
    print(f"  - Concurrency Sweep: {args.concurrencies}")
    print(f"  - Requests / Level:  {args.requests} (+ {args.warmup} warmup)")
    print(f"  - Target SLO:        {args.slo} ms")
    print(f"  - Network Link:      {args.link_mbps} Mbps")
    print("=" * 75)

    level_results = []
    for c in args.concurrencies:
        print(f"\n>>> Running Concurrency C={c} clients ({args.requests} requests)...")
        res = await run_concurrency_level(
            gateway_url=args.gateway_url,
            mode=args.mode,
            concurrency=c,
            num_requests=args.requests,
            warmup_requests=args.warmup,
            link_mbps=args.link_mbps,
            slo_ms=args.slo,
            payload=payload_bytes,
        )
        level_results.append(res)
        print(f"    Throughput: {res['throughput_rps']:.2f} req/s | Mean Latency: {res['mean_latency_ms']:.1f} ms | p95: {res['p95_ms']:.1f} ms")

    print_summary_table(args.mode, level_results)
    save_experiment_results(args.mode, level_results)


if __name__ == "__main__":
    asyncio.run(main())
