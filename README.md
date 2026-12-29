=# [Proposal] An architectural layer for the DeepSeek API: lower cost without losing quality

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

### Proposal: an architectural layer

A lightweight proxy between the application and the DeepSeek API with the following components. It **does not decide when** the user sends a request — that is the user's decision. It only guarantees that any request that is sent is assembled and routed so as to minimize cost at the same quality.

**1. Immutable prefix + append-only tail.**
Every prompt is split into two parts:
Dialogs are append-only: history is not rewritten, new turns are added to it. This is exactly what makes the prefix cache hit. Cache requirements: exact byte-for-byte match from token 0 and prefix length of at least 64 tokens.

**2. Prefix Cache Registry.**
Stores per prefix: hash, TTL, and `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` statistics. Lets you see which prefixes hit the cache and which don't, and detect accidental cache invalidation.

**3. Token Budget Controller.**
Before a call, computes the budget: input + output + reasoning. If the budget is exceeded — compresses context, downgrades the model, splits the task, or rejects the request. One request — one explicit budget. Accounts for the fact that with `tools`, reasoning tokens from previous steps become part of the context and must be included in the calculation.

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

1. **Document the "immutable prefix + append-only dialog" pattern** as an official best practice, with explicit cache requirements: exact match from token 0 and a minimum prefix length of 64 tokens. One page in the docs — a huge impact for API users.
2. **Expose per-prefix cache statistics** (hit/miss by prefix hash), so users can see which prefixes hit and which miss.
3. **Explicitly describe `reasoning_effort` and `reasoning_content` behavior** — including that with `tools`, the reasoning chain from previous steps is forced back into context and re-read, and without `tools` it is not. And that the default `reasoning_effort` is `high`.
4. **Publish a reference implementation** — a small SDK helper or open-source gateway. I'm happy to contribute a prototype.

---

### Minimal MVP

- A proxy that logs `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `reasoning_tokens`, and latency.
- A prompt builder: immutable prefix + append-only tail.
- A prefix cache registry.
- A token budget controller (accounting for reasoning accumulation under `tools`).
- A router: cheap model or reasoning model, with `reasoning_effort` as a policy.
- An eval gate: cost and quality measured together.

Planned open-source name: `token-aware-gateway`. Real numbers (cost before/after, quality on eval) will be published.

---

### Why this matters

The industry often sells "efficiency" that is actually degradation: compress harder, cut reasoning, route to a simpler model — and hope nobody checks quality. The honest framing is:

> **Efficiency = lower cost at quality not below baseline, verified by an eval.**

Everything else is degradation disguised as savings. A small architectural layer is the cheapest way to make efficiency honest — and DeepSeek already has everything needed to make it work.