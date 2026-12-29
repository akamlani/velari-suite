# Plan: embedding service concurrency

**Status:** deferred, not implemented. PR #26 ships with this as a known risk.

## Problem

`/embed` and `/tokenize` run in parallel threads and share one tokenizer per local model, with different truncation settings. One request could change the setting before the other uses it. This has not been reproduced.

## Decision

Control concurrency in the service (`services/svc_embed.py`). Model wrappers such as `integrations/stf/client.py` stay unchanged, so providers added later don't inherit this rule.

## Step 1: one lock per model

- `ModelPool.inference_lock(name)` returns that model's `threading.Lock`, creating it on first use.
- `embed` and `tokenize` hold it while using the model. Model loading stays outside it.
- Requests to one model take turns; different models still run in parallel.
- Test: a fake model checks that the lock is held during both `embed` and `count_tokens`.
- Verify: `make lint`, `make typecheck`, `make test`, and a live call to both endpoints.

## Also in this change (other review comments)

- Annotate `_lifespan` with `-> AsyncIterator[None]`.
- Give the four test fake classes an explicit `object` base.
- Update the PR description and resolve the three review threads.

## Later, only when needed

- A second provider: give each provider its own limit (1 for local models, higher for remote APIs).
- Throughput becomes a problem: replace the lock with a queue per model that batches requests, or add replicas. The API stays the same.
