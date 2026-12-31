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
