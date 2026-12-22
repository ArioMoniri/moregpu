# Plan: roadmap, definition of done, how we test

Written December 2026. The README's roadmap covers text sharding and the WebGPU runtime; this one covers serving, speech, world
models and deployment.

## What we looked at

| Project | Idea | Here |
|---|---|---|
| [NVIDIA Dynamo 1.8](https://docs.nvidia.com/dynamo/reference/releases/v1-8-0) | Route to the replica that already holds the prompt's prefix | **Done**: `placement.ts`, prefix cache |
| | Count prefixes that spilled to CPU memory | Next |
| | Separate pools for encoding, prefill and decode | Later; pays off only on fast links |
| | Replay recorded traffic to tune a live deployment | Later |
| [exo](https://github.com/exo-explore/exo/releases) | Pool unlike machines | **Done**: opt-in memory-weighted layer split |
| | Continuous batching | Request batching **done**; joining a running batch is next |
| | Prefer machines that already have the model | **Done** for replicas |
| [V-JEPA 2 / 2.1](https://github.com/facebookresearch/vjepa2) | Video world model | **Done** for V-JEPA 2 encoders; 2.1 and 2-AC next |
| [LeWorldModel](https://github.com/lucas-maes/le-wm) | Small action-conditioned JEPA (18M parameters), plans on one device | **Done** |

MoreGPU's difference from both is the network: workers dial out from ordinary machines, are not trusted with the hub, and can leave at
any time. Ideas that assume a datacentre fabric rank lower for that reason.

## Roadmap

**Now (this change).** STT, TTS and world-model serving; OpenAI-style audio endpoints; replicas with failover; prefix-aware
routing; memory-weighted sharding; tensor programs; any Transformers model; request batching; Kubernetes manifests; pods tested in CI; a self-cleaning AWS GPU test.

**Next.**

| Item | Done when |
|---|---|
| Continuous batching: let a new request join a batch that is already decoding (today it waits for the next one) | 8 concurrent requests give ≥ 3× the tokens/s of one, output identical to serial |
| Tensor programs that keep results on the worker between calls | a second program reuses an uploaded matrix without sending it again |
| Tensor programs split over several workers | a batched program over 2 workers gives ≥ 1.6× the throughput of one |
| Streaming speech: partial transcripts, chunked audio out | first partial < 500 ms on a T4; the final text equals the non-streaming text |
| V-JEPA 2-AC and V-JEPA 2.1 | rollout matches the reference repository to 1e-4 |
| A commercially usable TTS model ([Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) is Apache-2.0) | round-trip word error rate ≤ 10 % |
| Prefix cache that spills to CPU memory | a hit on a spilled prefix is faster than recomputing it, output identical |
| Report evicted shards to the coordinator | a forward to an evicted stage reloads it instead of failing |

**Later.** Separate encode/prefill/decode pools; autoscaling from queue length; traffic replay; a highly available coordinator
(today it is one process, and a restart loses the record of what is loaded).

## Definition of done

A change is done when all of these are true.

1. **A test failed before it and passes after it**, in the same pull request.
2. **Numbers are compared with a reference**: the upstream implementation or the un-pooled model, with the tolerance stated.
3. **The failure path is tested**: worker lost mid-request, bad input, wrong model for the endpoint.
4. **It went through a real pool**, not only a function call: coordinator, sealed connection, worker.
5. **Both transformers 4 and 5 pass** if it touches the worker (MoE is the documented exception).
6. **CI is green**, including lint. No test is skipped or loosened to get there.
7. **Defaults keep old behaviour**, or the changelog says what changed.
8. **Claims are measured.** Documentation says which checkpoint and which hardware; untested things are called untested.
9. **Anything billable is closed**, and that is verified rather than assumed.

## How we test

Write the failing test first, make it pass, then tidy.

| Layer | Where | Runs |
|---|---|---|
| Pure logic (routing, placement) | `tests/unit/*.test.ts` | every PR, under a second |
| Every tensor operation on PyTorch's own samples | `tests/op_sweep.py` | every PR on CPU; on CUDA in the GPU test |
| Worker logic, tiny random models vs. transformers | `tests/unit/test_*.py` | every PR, transformers 4 and 5 |
| Real pool on loopback | `tests/e2e`, `tests/fault`, `tests/security`, `tests/scale` | every PR |
| Pods with real checkpoints, a pod killed mid-service | `scripts/pod_tests.sh` in kind | every PR |
| The same pods on an NVIDIA GPU | `scripts/aws_gpu_test.sh` | by hand, before a release that touches the worker |
