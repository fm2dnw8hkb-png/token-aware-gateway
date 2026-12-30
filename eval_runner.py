"""
Minimal eval runner for Token-Aware Gateway MVP.

Run (gateway must be running):
    export GATEWAY_URL="http://localhost:8000/v1/chat/completions"
    export GATEWAY_METRICS_URL="http://localhost:8000/metrics"
    python eval_runner.py

It sends a few tasks through the gateway, checks expected substrings,
and reports success rate, cost per successful task, and p95 latency.
"""

import os
import time
from typing import Any, Dict, List

import httpx

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000/v1/chat/completions")
GATEWAY_METRICS_URL = os.getenv("GATEWAY_METRICS_URL", "http://localhost:8000/metrics")

TASKS: List[Dict[str, Any]] = [
    {
        "name": "short_greeting",
        "complexity": "simple",
        "budget": 2000,
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Say hello in one sentence."},
        ],
        "expected_substring": "hello",
    },
    {
        "name": "json_extract",
        "complexity": "simple",
        "budget": 2000,
        "messages": [
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": 'Extract name from: "Alice is 30". Return {"name": "..."}.'},
        ],
        "expected_substring": "Alice",
    },
]


def get_metrics() -> Dict[str, Any]:
    try:
        r = httpx.get(GATEWAY_METRICS_URL, timeout=10.0)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


def main() -> None:
    before = get_metrics()
    latencies_ms: List[float] = []
    successes = 0

    for task in TASKS:
        headers = {
            "Content-Type": "application/json",
            "X-Task-Complexity": task["complexity"],
            "X-Token-Budget": str(task["budget"]),
        }
        payload = {
            "model": "auto",
            "messages": task["messages"],
            "stream": False,
        }
        start = time.perf_counter()
        try:
            r = httpx.post(GATEWAY_URL, headers=headers, json=payload, timeout=180.0)
        except Exception as exc:
            print(f"[FAIL] {task['name']}: request error: {exc}")
            continue
        latency_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(latency_ms)

        ok = r.status_code == 200
        content = ""
        if ok:
            try:
                data = r.json()
                content = data["choices"][0]["message"].get("content", "") or ""
            except Exception:
                ok = False

        expected = task.get("expected_substring", "").lower()
        if ok and expected and expected not in content.lower():
            ok = False

        if ok:
            successes += 1
            print(f"[OK]   {task['name']} ({latency_ms:.1f} ms)")
        else:
            print(f"[FAIL] {task['name']} status={r.status_code} ({latency_ms:.1f} ms)")

    after = get_metrics()

    if latencies_ms:
        latencies_ms.sort()
        p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))]
    else:
        p95 = None

    cost_before = float((before.get("totals") or {}).get("estimated_cost_usd", 0.0) or 0.0)
    cost_after = float((after.get("totals") or {}).get("estimated_cost_usd", 0.0) or 0.0)
    cost_delta = max(0.0, cost_after - cost_before)

    total = len(TASKS)
    success_rate = successes / total if total else 0.0
    cost_per_success = (cost_delta / successes) if successes else None

    print("\n--- Eval summary ---")
    print(f"tasks: {total}")
    print(f"success_rate: {success_rate:.2%}")
    print(f"cost_delta_usd: ${cost_delta:.6f}")
    print(f"cost_per_successful_task_usd: {cost_per_success}")
    print(f"p95_latency_ms: {p95}")
    print(f"cache_hit_ratio_after: {after.get('cache_hit_ratio')}")


if __name__ == "__main__":
    main()
