"""Continuous batching: whatever joins or leaves, and whenever, every request gets the answer it would get alone."""
import random, threading, time

import pytest
import torch

import batching as B
import worker_torch as W
from test_worker_serving import clean, cold, tiny  # noqa: F401  (clean is an autouse fixture)

KINDS = ["gpt2", "llama", "mistral"]


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    W._CEIL[0] = 1.0; monkeypatch.setattr(W, "PREFIX_CACHE", 0); monkeypatch.setattr(W, "MAX_BATCH", 4)
    W.ENGINES.clear(); yield; W._CEIL[0] = 0.6


def drive(model, reqs, size=4, arrive=lambda step: 1, **kw):
    """Run an engine, handing it `arrive(step)` new requests before each step."""
    out, todo, step = {}, list(enumerate(reqs)), [0]

    def more(places):
        step[0] += 1; got = [todo.pop(0) for _ in range(min(places, arrive(step[0]), len(todo)))]
        return [B.Row(ids, n, lambda r, i=i: out.__setitem__(i, r), lambda e, i=i: out.__setitem__(i, e)) for i, (ids, n) in got]
    e = B.Engine(model, "cpu", size, **kw)
    while todo or e.rows: e.run(0, more)
    assert e.cache is None
    return [out[i] for i in range(len(reqs))]


@pytest.mark.parametrize("kind", KINDS)
def test_joining_and_leaving_changes_no_answer(kind):
    m, rnd = tiny(kind), random.Random(0)
    reqs = [([rnd.randrange(1, 250) for _ in range(rnd.choice([1, 3, 20, 60]))], rnd.choice([1, 2, 9, 25])) for _ in range(24)]
    want = [cold(m, ids, n) for ids, n in reqs]
    for arrive in (lambda s: 1, lambda s: 3 if s % 4 == 0 else 0, lambda s: 99):
        got = drive(m, reqs, arrive=arrive)
        assert [r.toks for r in got] == want and max(r.batched for r in got) == 4


def test_long_prompts_are_prefilled_alone(monkeypatch):
    monkeypatch.setattr(B, "GROUP_PREFILL", 10); m = tiny("llama")
    reqs = [(list(range(1, k)), 6) for k in (5, 100, 7, 80)]
    assert [r.toks for r in drive(m, reqs, arrive=lambda s: 9)] == [cold(m, i, n) for i, n in reqs]


def test_padding_is_dropped_when_the_long_request_leaves():
    m = tiny("llama"); widths = []; e = B.Engine(m, "cpu", 4); e.stops = set(); step = e._step
    e._step = lambda: (step(), widths.append(e.mask.shape[1] if e.mask is not None else 0))
    todo = [B.Row(list(range(1, 100)), 3, lambda r: None, None), B.Row([1, 2], 20, lambda r: None, None)]
    e.run(9, lambda n: [todo.pop() for _ in range(min(n, len(todo)))])
    assert max(widths) > 99 and max(widths[3:]) < 25


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_joiners_reuse_kept_prefixes_even_spilled_ones(kind, monkeypatch):
    m = W.MODELS["m"] = tiny(kind); system = list(range(1, 41)); monkeypatch.setattr(W, "PREFIX_CACHE", 1); monkeypatch.setattr(W, "PREFIX_CPU", 8)
    reqs = [(system + [100 + i, 7], 5) for i in range(6)]
    got = drive(m, reqs, prefix_take=lambda i: W._prefix_take("m", i), prefix_keep=lambda t, k: W._prefix_keep("m", t, k))
    assert [r.toks for r in got] == [cold(m, i, n) for i, n in reqs]
    assert got[0].reused == 0 and all(r.reused >= 40 for r in got[1:])
    assert 1 < len(W._PREFIX["m"]) <= 9


def test_the_worker_batches_requests_that_arrive_while_it_decodes():
    m = W.MODELS["m"] = tiny("llama"); want = {n: cold(m, [n, 2, 3], 150 if n == 1 else 5) for n in range(1, 6)}
    first = W.submit_generate({"id": "m", "input_ids": [1, 2, 3], "max_new_tokens": 150})
    while "m" not in W.ENGINES: time.sleep(0.001)
    late = [W.submit_generate({"id": "m", "input_ids": [n, 2, 3], "max_new_tokens": 5}) for n in range(2, 6)]
    assert [f.result(60)["tokens"] for f in late] == [want[n] for n in range(2, 6)] and not first.done()
    r = first.result(60); assert r["tokens"] == want[1] and r["batched"] == 4


def test_other_work_gets_a_turn_and_eviction_waits_for_the_answers(monkeypatch):
    monkeypatch.setattr(W, "BATCH_TURN_S", 0.01); m = W.MODELS["m"] = tiny("gpt2"); want = cold(m, [5, 6], 200)
    f = W.submit_generate({"id": "m", "input_ids": [5, 6], "max_new_tokens": 200})
    while "m" not in W.ENGINES: time.sleep(0.001)
    assert W.TORCH_POOL.submit(lambda: "x").result(30) == "x" and not f.done()
    W.TORCH_POOL.submit(W._drop_model, "m").result(60)
    assert f.done() and f.result()["tokens"] == want and not W.ENGINES
    with pytest.raises(RuntimeError, match="not loaded"): W.submit_generate({"id": "m", "input_ids": [5]}).result(60)


def test_a_bad_request_or_a_failing_step_is_reported_to_its_callers_only(monkeypatch):
    m = W.MODELS["m"] = tiny("llama"); ok = {"id": "m", "input_ids": [1, 2], "max_new_tokens": 4}
    fs = [W.submit_generate(p) for p in (ok, {**ok, "input_ids": [9999]}, {**ok, "input_ids": []}, {**ok, "input_ids": [1] * 300}, ok)]
    assert fs[0].result(60)["tokens"] == fs[4].result(60)["tokens"] == cold(m, [1, 2], 4)
    for f in fs[1:4]:
        with pytest.raises(ValueError): f.result(60)
    good = m.forward; monkeypatch.setattr(m, "forward", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"): W.submit_generate(ok).result(60)
    lost = []; e = B.Engine(m, "cpu", 2); monkeypatch.setattr(m, "forward", good); todo = [B.Row([1, 2], 50, None, lost.append)]; e.stops = set()
    e.run(0, lambda n: [todo.pop()] if todo else []); monkeypatch.setattr(m, "forward", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    e.finish(); assert str(lost[0]) == "boom" and not e.rows  # evicting a model whose decoding fails still answers the caller
    monkeypatch.setattr(m, "forward", good); assert W.submit_generate(ok).result(60)["ok"] and not W._WAITING


class Tok:
    """The least a tokenizer needs here: token ids are characters."""
    eos_token_id = 255; chat_template = None
    def __call__(self, text, **k): return {"input_ids": [ord(c) % 250 + 1 for c in text]}
    def decode(self, ids, **k): return "".join(chr(97 + i % 26) for i in (ids.tolist() if torch.is_tensor(ids) else ids))


@pytest.mark.parametrize("sample", [False, True])
def test_batched_chat_follows_the_checkpoints_settings(sample):
    m = W.MODELS["m"] = tiny("llama"); W._TOKS["m"] = Tok(); g = m.generation_config; g.repetition_penalty, g.top_k = 1.7, 5
    p = {"id": "m", "prompt": "hello there", "max_new_tokens": 30, "do_sample": sample, "temperature": 0.8}; assert B.plain_generation(m)
    torch.manual_seed(1); want = W.model_chat(p)
    seen = []; torch.manual_seed(1); got = W.submit_generate({**p, "_partial": seen.append}, "chat").result(60)
    assert got["text"] == want["text"] and got["n"] == 30 and seen and all(want["text"].startswith(s) for s in seen)
    if not sample:
        assert W.submit_generate({**p, "max_new_tokens": 5}, "chat").result(60)["text"] == want["text"][:5]
        g.no_repeat_ngram_size = 2; assert not B.plain_generation(m)
        assert W.submit_generate(p, "chat").result(60)["text"] == W.model_chat(p)["text"]


def test_partial_text_without_batching():
    m = W.MODELS["m"] = tiny("gpt2"); W._TOKS["m"] = Tok(); seen = []
    r = W.model_chat({"id": "m", "prompt": "hi", "max_new_tokens": 40, "_partial": seen.append})
    assert seen and all(r["text"].startswith(s) for s in seen)


def test_unsupported_models_still_queue():
    m = W.MODELS["m"] = tiny("mistral-sliding"); assert not B.supports(m); gate = threading.Event(); W.TORCH_POOL.submit(gate.wait)
    fs = [W.submit_generate({"id": "m", "input_ids": [3, 4 + i], "max_new_tokens": 4}) for i in range(3)]; gate.set()
    assert [f.result(60)["tokens"] for f in fs] == [cold(m, [3, 4 + i], 4) for i in range(3)]
