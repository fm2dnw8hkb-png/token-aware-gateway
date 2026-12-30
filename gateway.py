"""
Token-Aware Gateway — minimal MVP prototype.

Run:
    pip install -r requirements.txt
    export DEEPSEEK_API_KEY="sk-..."
    uvicorn gateway:app --host 0.0.0.0 --port 8000

Notes:
- Non-streaming requests only (so usage/cache metrics are exact).
- Cost numbers are estimates; configure prices via env vars.
- Metrics are kept in memory (single-process MVP).
"""

import hashlib
import json
import logging
import os
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("token-aware-gateway")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = os.getenv(
    "DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions"
)
DEFAULT_TOKEN_BUDGET = int(os.getenv("DEFAULT_TOKEN_BUDGET", "32000"))

# Output caps: chat and reasoner differ (reasoner max_tokens includes CoT + answer).
MAX_OUTPUT_TOKENS_CHAT = int(os.getenv("MAX_OUTPUT_TOKENS_CHAT", "8192"))
MAX_OUTPUT_TOKENS_REASONER = int(os.getenv("MAX_OUTPUT_TOKENS_REASONER", "32768"))

DEFAULT_REASONING_EFFORT = os.getenv("DEFAULT_REASONING_EFFORT", "")  # "", "low", "high"

# Estimated prices per 1M tokens (override via env; example values).
PRICE_CACHE_HIT_PER_M = float(os.getenv("PRICE_CACHE_HIT_PER_M", "0.003"))
PRICE_CACHE_MISS_PER_M = float(os.getenv("PRICE_CACHE_MISS_PER_M", "0.15"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "0.30"))

HTTP_CLIENT: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HTTP_CLIENT
    HTTP_CLIENT = httpx.AsyncClient(timeout=180.0)
    try:
        yield
    finally:
        if HTTP_CLIENT is not None:
            await HTTP_CLIENT.aclose()
            HTTP_CLIENT = None


app = FastAPI(title="Token-Aware Gateway MVP", version="0.1.0", lifespan=lifespan)

TOTALS: Dict[str, float] = {
    "requests": 0,
    "errors": 0,
    "prompt_tokens": 0,
    "cache_hit_tokens": 0,
    "cache_miss_tokens": 0,
    "reasoning_tokens": 0,
    "completion_tokens": 0,
    "estimated_cost_usd": 0.0,
}

STATIC_PREFIX_STATS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
REQUEST_PREFIX_STATS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
LATENCIES_MS: Deque[float] = deque(maxlen=1000)

MAX_PREFIX_ENTRIES = 1000


def estimate_tokens(obj: Any) -> int:
    """Conservative token estimate using UTF-8 bytes (~3 bytes per token)."""
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, (len(text.encode("utf-8")) + 2) // 3)


def static_prefix_hash(body: Dict[str, Any]) -> Optional[str]:
    """
    Logical hash of the intended immutable prefix:
    model + system messages + tools + response_format.
    Dynamic tail (user/assistant turns) is excluded.
    Used to detect accidental mutation of the immutable prefix.
    """
    parts = [f"model:{body.get('model', '')}"]
    for msg in body.get("messages", []) or []:
        if isinstance(msg, dict) and msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.append(json.dumps(content, sort_keys=True, ensure_ascii=False))
    for key in ("tools", "response_format"):
        if key in body and body[key] is not None:
            parts.append(json.dumps(body[key], sort_keys=True, ensure_ascii=False))
    if len(parts) == 1:
        return None
    raw = "\n---\n".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def request_prefix_hash(body: Dict[str, Any]) -> str:
    """
    Logical hash of the actual input prefix of the request:
    model + all messages + tools + response_format.
    DeepSeek caches the full input prefix from token 0, including dialog history.
    Note: this is a proxy-side logical hash, not DeepSeek's internal tokenized cache key.
    """
    parts = [f"model:{body.get('model', '')}"]
    for msg in body.get("messages", []) or []:
        parts.append(json.dumps(msg, sort_keys=True, ensure_ascii=False))
    for key in ("tools", "response_format"):
        if key in body and body[key] is not None:
            parts.append(json.dumps(body[key], sort_keys=True, ensure_ascii=False))
    raw = "\n---\n".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def apply_router_policy(body: Dict[str, Any], complexity: Optional[str]) -> Dict[str, Any]:
    """
    Simple task policy via X-Task-Complexity header:
    - simple   -> deepseek-chat
    - complex  -> deepseek-reasoner, reasoning_effort=low (if not set)
    - critical -> deepseek-reasoner, reasoning_effort=high (if not set)
    If model is explicitly set and complexity header absent, respect the request.
    """
    if complexity:
        c = complexity.strip().lower()
        if c not in ("simple", "complex", "critical"):
            raise HTTPException(
                status_code=400,
                detail="X-Task-Complexity must be one of: simple, complex, critical",
            )
        model = body.get("model")
        if c == "simple":
            if model in (None, "", "auto"):
                body["model"] = "deepseek-chat"
        elif c in ("complex", "critical"):
            if model in (None, "", "auto"):
                body["model"] = "deepseek-reasoner"
            if body.get("model") == "deepseek-reasoner" and "reasoning_effort" not in body:
                body["reasoning_effort"] = "low" if c == "complex" else "high"
    elif DEFAULT_REASONING_EFFORT and body.get("model") == "deepseek-reasoner":
        body.setdefault("reasoning_effort", DEFAULT_REASONING_EFFORT)

    if body.get("model") in (None, "", "auto"):
        body["model"] = "deepseek-chat"

    # reasoning_effort is only valid for the reasoner model
    if body.get("model") != "deepseek-reasoner":
        body.pop("reasoning_effort", None)

    return body


def apply_token_budget(body: Dict[str, Any], budget_header: Optional[str]) -> Dict[str, Any]:
    """
    Enforce per-request token budget:
    - estimate input tokens (messages + tools + response_format)
    - reject if input estimate alone exceeds budget
    - cap max_tokens to remaining budget and model-specific MAX_OUTPUT_TOKENS
    """
    budget = DEFAULT_TOKEN_BUDGET
    if budget_header:
        try:
            budget = int(budget_header)
        except ValueError:
            raise HTTPException(status_code=400, detail="X-Token-Budget must be an integer")

    if budget <= 0:
        raise HTTPException(status_code=400, detail="Token budget must be positive")

    input_est = estimate_tokens(body.get("messages", []))
    if body.get("tools") is not None:
        input_est += estimate_tokens(body["tools"])
    if body.get("response_format") is not None:
        input_est += estimate_tokens(body["response_format"])

    if input_est >= budget:
        raise HTTPException(
            status_code=422,
            detail=f"Estimated input tokens ({input_est}) exceed budget ({budget})",
        )

    remaining = budget - input_est
    model = body.get("model")
    max_output_limit = (
        MAX_OUTPUT_TOKENS_REASONER
        if model == "deepseek-reasoner"
        else MAX_OUTPUT_TOKENS_CHAT
    )
    cap = min(remaining, max_output_limit)

    requested_max = body.get("max_tokens")
    if requested_max is not None:
        if (
            isinstance(requested_max, bool)
            or not isinstance(requested_max, int)
            or requested_max < 1
        ):
            raise HTTPException(
                status_code=400,
                detail="max_tokens must be a positive integer",
            )
        if requested_max > cap:
            body["max_tokens"] = cap
    else:
        body["max_tokens"] = cap

    return body


def percentile(values: Deque[float], p: float) -> Optional[float]:
    if not values:
        return None
    data = sorted(values)
    k = (len(data) - 1) * p
    f = int(k)
    c = min(f + 1, len(data) - 1)
    if f == c:
        return data[f]
    return data[f] + (data[c] - data[f]) * (k - f)


def update_prefix_stat(
    store: "OrderedDict[str, Dict[str, Any]]",
    key: Optional[str],
    hit: int,
    miss: int,
) -> None:
    if not key:
        return
    if key in store:
        st = store.pop(key)
        store[key] = st  # move to end (LRU)
    else:
        st = {"calls": 0, "cache_hit_tokens": 0, "cache_miss_tokens": 0}
        store[key] = st
    st["calls"] += 1
    st["cache_hit_tokens"] += hit
    st["cache_miss_tokens"] += miss
    if len(store) > MAX_PREFIX_ENTRIES:
        store.popitem(last=False)


def record_usage(
    static_hash: Optional[str],
    req_hash: str,
    usage: Dict[str, Any],
    latency_ms: float,
) -> None:
    if not isinstance(usage, dict):
        usage = {}

    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max(0, prompt - hit)
    miss = int(miss)

    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = {}
    reasoning = int(
        details.get("reasoning_tokens", usage.get("reasoning_tokens", 0)) or 0
    )

    cost = (
        hit / 1_000_000 * PRICE_CACHE_HIT_PER_M
        + miss / 1_000_000 * PRICE_CACHE_MISS_PER_M
        + completion / 1_000_000 * PRICE_OUTPUT_PER_M
    )

    TOTALS["requests"] += 1
    TOTALS["prompt_tokens"] += prompt
    TOTALS["cache_hit_tokens"] += hit
    TOTALS["cache_miss_tokens"] += miss
    TOTALS["reasoning_tokens"] += reasoning
    TOTALS["completion_tokens"] += completion
    TOTALS["estimated_cost_usd"] += cost
    LATENCIES_MS.append(latency_ms)

    update_prefix_stat(STATIC_PREFIX_STATS, static_hash, hit, miss)
    update_prefix_stat(REQUEST_PREFIX_STATS, req_hash, hit, miss)

    logger.info(
        "static=%s request=%s hit=%d miss=%d reasoning=%d completion=%d cost=$%.6f latency_ms=%.1f",
        static_hash, req_hash, hit, miss, reasoning, completion, cost, latency_ms,
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> JSONResponse:
    hit = TOTALS["cache_hit_tokens"]
    miss = TOTALS["cache_miss_tokens"]
    hit_ratio = hit / (hit + miss) if (hit + miss) > 0 else None
    return JSONResponse(
        {
            "totals": TOTALS,
            "cache_hit_ratio": hit_ratio,
            "p50_latency_ms": percentile(LATENCIES_MS, 0.50),
            "p95_latency_ms": percentile(LATENCIES_MS, 0.95),
            "static_prefixes": STATIC_PREFIX_STATS,
            "request_prefixes": REQUEST_PREFIX_STATS,
        }
    )


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    if not DEEPSEEK_API_KEY:
        raise HTTPException(status_code=500, detail="DEEPSEEK_API_KEY is not set")
    if HTTP_CLIENT is None:
        raise HTTPException(status_code=500, detail="HTTP client is not initialized")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")

    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise HTTPException(
            status_code=400,
            detail="messages must be a non-empty list",
        )

    if body.get("stream"):
        raise HTTPException(
            status_code=400,
            detail="MVP prototype supports non-streaming requests only (for exact usage metrics)",
        )

    complexity = request.headers.get("x-task-complexity")
    budget_header = request.headers.get("x-token-budget")

    body = apply_router_policy(body, complexity)
    body = apply_token_budget(body, budget_header)

    static_hash = static_prefix_hash(body)
    if static_hash:
        static_parts = [
            m for m in body.get("messages", [])
            if isinstance(m, dict) and m.get("role") == "system"
        ]
        if estimate_tokens(static_parts) < 64 and not body.get("tools"):
            logger.warning(
                "Static prefix may be < 64 tokens; DeepSeek prefix cache may not hit"
            )

    req_hash = request_prefix_hash(body)

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }

    start = time.perf_counter()
    try:
        resp = await HTTP_CLIENT.post(DEEPSEEK_API_URL, headers=headers, json=body)
    except httpx.RequestError as exc:
        TOTALS["errors"] += 1
        logger.exception("Upstream request failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}")

    latency_ms = (time.perf_counter() - start) * 1000.0

    if resp.status_code >= 400:
        TOTALS["errors"] += 1
        logger.error("Upstream error %s: %s", resp.status_code, resp.text[:500])
        try:
            err_content = resp.json()
        except ValueError:
            err_content = {
                "error": {
                    "message": resp.text[:1000],
                    "type": "upstream_error",
                    "code": resp.status_code,
                }
            }
        return JSONResponse(status_code=resp.status_code, content=err_content)

    try:
        data = resp.json()
    except ValueError:
        TOTALS["errors"] += 1
        logger.error("Upstream returned non-JSON 200 response: %s", resp.text[:500])
        raise HTTPException(status_code=502, detail="Upstream returned invalid JSON")

    usage = data.get("usage") if isinstance(data, dict) else {}
    record_usage(static_hash, req_hash, usage or {}, latency_ms)

    return JSONResponse(
        content=data,
        headers={
            "X-Static-Prefix-Id": static_hash or "none",
            "X-Request-Prefix-Id": req_hash,
            "X-Gateway-Latency-Ms": f"{latency_ms:.1f}",
        },
    )
