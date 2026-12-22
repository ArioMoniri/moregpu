"""Prefix-cache reuse and resident-model bookkeeping in worker_torch.py, on tiny random-init models."""
import pytest
import torch

import fixtures_modal as fx
import worker_torch as W


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(W, "PREFIX_CACHE", 2)
    monkeypatch.setattr(W, "MAX_RESIDENT_MODELS", 2)
    yield
    W.MODELS.clear(); W._PREFIX.clear(); W.MODAL.models.clear()


def tiny(kind):
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM
    torch.manual_seed(0)
    if kind == "gpt2": return GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=256, n_embd=32, n_layer=2, n_head=2)).eval()
    C, M = (LlamaConfig, LlamaForCausalLM) if kind == "llama" else (MistralConfig, MistralForCausalLM)
    kw = {"sliding_window": 8} if kind == "mistral-sliding" else {}
    return M(C(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, max_position_embeddings=256, **kw)).eval()


def gen(ids, n=8): return W.model_generate({"id": "m", "input_ids": ids, "max_new_tokens": n})


def cold(model, ids, n=8):
    with torch.no_grad(): return model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)), max_new_tokens=n, do_sample=False)[0, len(ids):].tolist()


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_prefix_reuse_is_exact(kind):
    m = W.MODELS["m"] = tiny(kind)
    sys_prompt = [int(x) for x in torch.randint(0, 256, (40,))]
    a, b = sys_prompt + [1, 2, 3], sys_prompt + [9, 8, 7, 6]
    ra = gen(a); assert ra["prefix_reused"] == 0 and ra["tokens"] == cold(m, a)
    rb = gen(b); assert rb["prefix_reused"] == 40 and rb["tokens"] == cold(m, b)          # shared system prompt
    turn2 = a + ra["tokens"] + [5, 5]
    r2 = gen(turn2); assert r2["prefix_reused"] >= len(a) + 7 and r2["tokens"] == cold(m, turn2)  # next chat turn; b did not evict a
    again = gen(a); assert again["prefix_reused"] == len(a) - 1 and again["tokens"] == ra["tokens"]
    assert len(W._PREFIX["m"]) <= 2


def test_prefix_cache_is_off_for_sliding_window_and_when_disabled(monkeypatch):
    m = W.MODELS["m"] = tiny("mistral-sliding"); ids = list(range(20))
    gen(ids); r = gen(ids)
    assert r["prefix_reused"] == 0 and r["tokens"] == cold(m, ids)
    W.MODELS["m"] = tiny("gpt2"); monkeypatch.setattr(W, "PREFIX_CACHE", 0)
    gen(ids); assert gen(ids)["prefix_reused"] == 0 and not W._PREFIX


def test_reloading_a_model_forgets_its_prefixes(tmp_path):
    tiny("gpt2").save_pretrained(tmp_path / "g"); q = {"id": "m", "model": str(tmp_path / "g")}
    W.model_load(q); gen([1, 2, 3, 4]); assert W._PREFIX["m"]
    W.model_load(q); assert "m" not in W._PREFIX


def test_one_cap_covers_text_and_modal_models_and_reports_evictions(tmp_path):
    tiny("gpt2").save_pretrained(tmp_path / "g"); fx.tiny_lewm(str(tmp_path))
    W.model_load({"id": "llm1", "model": str(tmp_path / "g")})
    assert W.model_load({"id": "w1", "model": str(tmp_path / "tiny-lewm"), "task": "world"})["evicted"] == []
    assert W.model_load({"id": "llm2", "model": str(tmp_path / "g")})["evicted"] == ["llm1"]
    assert W.model_load({"id": "w2", "model": str(tmp_path / "tiny-lewm"), "task": "world"})["evicted"] == ["llm2"]
    assert set(W.MODELS) | set(W.MODAL.models) == {"w1", "w2"}
    W.model_dispatch("unload", {"id": "w1"}); assert set(W.MODAL.models) == {"w2"}


def test_node_advertises_tasks_and_memory():
    assert {"kernel", "resident", "train", "stt", "tts", "world", "prefix"} <= set(W._caps())
    assert W._free_mem_mb() > 0


def test_error_text_names_the_root_cause():
    def load():
        try:
            try: raise ConnectionError("429 Client Error: Too Many Requests")
            except ConnectionError as e: raise OSError("check your connection") from e
        except OSError: raise ValueError("no readable config.json")
    with pytest.raises(ValueError) as e: load()
    assert W._err(e.value) == "no readable config.json [cause: ConnectionError: 429 Client Error: Too Many Requests]"
    assert W._err(ValueError("plain")) == "plain"


# ---- batching, dtype, sharding --------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_batched_requests_get_the_tokens_they_would_get_alone(kind, monkeypatch):
    monkeypatch.setattr(W, "PREFIX_CACHE", 0); monkeypatch.setattr(W, "MAX_BATCH", 8)
    m = tiny(kind); W.MODELS["m"] = m
    reqs = [{"id": "m", "input_ids": [(7 * i + j) % 250 + 1 for j in range(3 + 5 * i)], "max_new_tokens": 4 + 3 * i} for i in range(5)]
    want = [W.model_generate(r)["tokens"] for r in reqs]
    m.generation_config.eos_token_id = m.config.eos_token_id = want[4][6]           # one request also stops early, another may not
    want = [W.model_generate(r)["tokens"] for r in reqs]
    got = W.generate_batch(reqs)
    assert [g["tokens"] for g in got] == want and all(g["batched"] == 5 for g in got) and len(want[4]) < 16


def test_one_bad_request_does_not_spoil_its_batch():
    W.MODELS["m"] = tiny("llama"); ok = {"id": "m", "input_ids": [1, 2, 3], "max_new_tokens": 4}
    got = W.generate_batch([ok, {**ok, "input_ids": [9999]}, ok, {**ok, "input_ids": [1] * 300}])
    assert got[0]["tokens"] == got[2]["tokens"] == W.model_generate(ok)["tokens"] and isinstance(got[1], ValueError) and isinstance(got[3], ValueError)


def test_waiting_requests_are_batched_per_model(monkeypatch):
    import threading
    monkeypatch.setattr(W, "PREFIX_CACHE", 0); monkeypatch.setattr(W, "MAX_BATCH", 4); monkeypatch.setitem(W._CEIL, 0, 1.0) if isinstance(W._CEIL, dict) else W._CEIL.__setitem__(0, 1.0)
    W.MODELS["m"], W.MODELS["n"] = tiny("llama"), tiny("gpt2"); gate = threading.Event(); W.TORCH_POOL.submit(gate.wait)
    futs = [W.submit_generate({"id": "mn"[i % 2], "input_ids": [1, 2, 3 + i], "max_new_tokens": 4}) for i in range(10)]; gate.set()
    res = [f.result(60) for f in futs]
    assert [r["tokens"] for r in res] == [W.model_generate({"id": "mn"[i % 2], "input_ids": [1, 2, 3 + i], "max_new_tokens": 4})["tokens"] for i in range(10)]
    assert sorted(r.get("batched", 1) for r in res) == [1, 1] + [4] * 8 and not W._WAITING
    with pytest.raises(RuntimeError, match="not loaded"): W.submit_generate({"id": "gone", "input_ids": [1]}).result(60)


def test_only_this_stage_goes_to_the_device(tmp_path, monkeypatch):
    """The whole model used to be moved first, so a model too big for one GPU could not be sharded at all."""
    d = str(tmp_path / "m"); tiny("llama").save_pretrained(d); moved = []
    real = torch.nn.Module.to
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: (moved.append(sum(p.numel() for p in self.parameters())), real(self, *a, **k))[1])
    r = W.shard_load({"id": "s", "model": d, "start": 0, "end": 1, "first": True, "last": False})
    W.SHARDS.clear()
    assert moved and sum(moved) == r["params_held"]


def test_serving_dtype(monkeypatch):
    assert W._serve_dtype({"dtype": "bf16"}) == torch.float32  # CPU stays fp32
    monkeypatch.setattr(W, "DEV", "cuda")
    assert [W._serve_dtype(c) for c in ({}, {"fp16": True}, {"dtype": "bf16"})] == [torch.float32, torch.float16, torch.bfloat16]
    with pytest.raises(ValueError): W._serve_dtype({"dtype": "int3"})


def test_generate_is_the_plain_argmax_whatever_the_checkpoint_prefers():
    m = W.MODELS["m"] = tiny("llama"); ids = [[5, 6, 7], [9, 8, 7, 6]]; want = [cold(m, i) for i in ids]
    m.generation_config.repetition_penalty, m.generation_config.no_repeat_ngram_size = 50.0, 1
    assert [gen(i)["tokens"] for i in ids] == want
    assert [r["tokens"] for r in W.generate_batch([{"id": "m", "input_ids": i, "max_new_tokens": 8} for i in ids])] == want
