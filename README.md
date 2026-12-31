# [Proposal] An architectural layer for the DeepSeek API: lower cost without losing quality

---

### Summary

DeepSeek already has mechanisms that make API usage many times cheaper. But most users don't get this saving, because nothing on the client side manages tokens systematically. I propose a **small architectural layer (a gateway)** between an application and the DeepSeek API that applies these mechanisms automatically.

Goal: **same quality, several times lower cost.** No degradation, no "cheaper because dumber".

---

### The problem

DeepSeek API users overpay for two main reasons.

**1. The prompt cache doesn't hit.**
DeepSeek automatically caches the *beginning* of a prompt (system message, tool descriptions, long documents). If that beginning is unchanged, those tokens cost **30–50× less**. But the cache only hits on an **exact byte-for-byte match of the prefix starting from token 0**, and only if the prefix is long enough — the threshold is **64 tokens**. If anything at the start changes — a timestamp, a reordered instruction, a rewritten system prompt, a stray whitespace — the cache misses, and the user pays full price for tokens that could have cost almost nothing.

**2. Reasoning is spent on simple tasks and accumulates in agentic scenarios.**
Reasoning models spend many tokens "thinking" even where it isn't needed. By default, `reasoning_effort` is set to **`high`**. In multi-turn dialogs and especially with tool use (`tools`), the reasoning chain from previous steps is **forced back into context** and re-read on every subsequent step — so costs grow much faster than expected. Without `tools`, this accumulation does not happen.

Both are **orchestration** problems, not model problems. DeepSeek already exposes the primitives. What's missing is a thin layer that applies them automatically.

---

### Target architecture

A lightweight proxy between the application and the DeepSeek API. It **does not decide when** the user sends a request — that is the user's decision. It only guarantees that any request that is sent is assembled and routed so as to minimize cost at the same quality.

**1. Immutable prefix + append-only tail.**
Every prompt is split into two parts:

[PREFIX]  system prompt, tools, schemas, long documents — never changes
[TAIL]    the current question and new messages — the only part that changes

Dialogs are append-only: history is not rewritten, new turns are added to it. This is what makes the prefix cache hit. Cache requirements: exact byte-for-byte match from token 0 and prefix length of at least 64 tokens.

**2. Prefix Cache Registry.**
Stores per prefix: hash, TTL, and `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` statistics. Lets you see which prefixes hit the cache and which don't, and detect accidental cache invalidation.

**3. Token Budget Controller.**
Before a call, computes the budget: input + output + reasoning. If the budget is exceeded — it can compress context, downgrade the model, split the task, or reject the request. One request — one explicit budget. Accounts for the fact that with `tools`, reasoning tokens from previous steps become part of the context and must be included in the calculation.

**4. Task Router.**
Routes by task complexity, not by price:
- simple → cheap model, `reasoning_effort: low` or thinking disabled;
- complex → reasoning model with `reasoning_effort: low` or `high`;
- critical → strong model with verification.

Explicit control is mandatory: **`reasoning_effort` defaults to `high`**. Reasoning becomes a **policy**, not a default value.

**5. Output Shaper.**
JSON Schema, `max_tokens` (remembering that it includes thinking tokens), stop-sequences, no explanations in the prompt. Cuts expensive output tokens and stops the answer from sprawling.

**6. Eval gate.**
Every pipeline change is checked against a small task set. The metric is **cost × quality together**, never cost alone. An intervention is enabled only if quality is not below baseline.

---

### What we ask from the DeepSeek team

No rewrite — just a few small steps that open this approach to everyone:

1. **Document the "immutable prefix + append-only dialog" pattern** as an official best practice, with explicit cache requirements: exact match from token 0 and a minimum prefix length of 64 tokens.
2. **Expose per-prefix cache statistics** (hit/miss by prefix hash), so users can see which prefixes hit and which miss.
3. **Explicitly describe `reasoning_effort` and `reasoning_content` behavior** — including that with `tools`, the reasoning chain from previous steps is forced back into context and re-read, and without `tools` it is not. And that the default `reasoning_effort` is `high`.
4. **Publish a reference implementation** — a small SDK helper or open-source gateway.

---

### Minimal MVP (Rust implementation)

The prototype is written in **Rust** using **Axum + Tokio + Reqwest** (`rustls-tls`, no OpenSSL dependency).

Repository layout:
```text
token-aware-gateway/
├── Cargo.toml
├── README.md
└── src/
    ├── main.rs               # gateway binary (Axum proxy)
    └── bin/
        └── eval_runner.rs    # eval runner binary

What is actually implemented in the MVP:
• proxy for /chat/completions and /v1/chat/completions (non-streaming only, so usage and cache metrics are exact);
• immutable prefix builder guidance + two logical prefix hashes (static prefix hash and full request prefix hash);
• LRU-bounded prefix cache registry (PrefixStore, max 1000 entries);
• token budget controller via X-Token-Budget (accounts for reasoning accumulation under tools; caps max_tokens per model: chat vs reasoner; rejects oversized input with 422);
• router via X-Task-Complexity (simple / complex / critical) mapping to model and reasoning_effort policy;
• /health and /metrics endpoints exposing cache hit ratio, reasoning tokens, estimated cost, p50/p95 latency, and per-prefix stats;
• eval runner (src/bin/eval_runner.rs) measuring success rate, cost per successful task, and p95 latency on a small eval set. 
Not yet implemented in the Rust MVP (listed in the target architecture):
• automatic context compaction;
• downgrade-and-retry loops;
• external verifier for critical tasks (currently critical simply routes to deepseek-reasoner with reasoning_effort: high). 

Environment variables:
 
Gateway:
• DEEPSEEK_API_KEY (required)
• DEEPSEEK_API_URL (default: https://api.deepseek.com/chat/completions)
• DEFAULT_TOKEN_BUDGET (default: 32000)
• MAX_OUTPUT_TOKENS_CHAT (default: 8192)
• MAX_OUTPUT_TOKENS_REASONER (default: 32768)
• DEFAULT_REASONING_EFFORT ("", "low", "high")
• PRICE_CACHE_HIT_PER_M (default: 0.003)
• PRICE_CACHE_MISS_PER_M (default: 0.15)
• PRICE_OUTPUT_PER_M (default: 0.30) 
Eval runner:
• GATEWAY_URL (default: http://127.0.0.1:8000/v1/chat/completions)
• GATEWAY_METRICS_URL (default: http://127.0.0.1:8000/metrics) 
Honest MVP limitations:
• non-streaming only (for exact usage/cache metrics);
• metrics are kept in memory (single-process);
• no auth on the proxy itself — do not expose it publicly without protection;
• token counts are conservative UTF-8 byte estimates, not exact tokenizer counts. 
 
Why this matters
 
The industry often sells "efficiency" that is actually degradation: compress harder, cut reasoning, route to a simpler model — and hope nobody checks quality. The honest framing is:Efficiency = lower cost at quality not below baseline, verified by an eval. 
Everything else is degradation disguised as savings. A small architectural layer is the cheapest way to make efficiency honest — and DeepSeek already has everything needed to make it work.
