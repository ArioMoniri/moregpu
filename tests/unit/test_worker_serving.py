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
