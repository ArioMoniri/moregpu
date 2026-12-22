import base64, io, math, wave

import numpy as np
import pytest
import torch

import fixtures_modal as fx
import modalities as M

RNG = np.random.default_rng(0)


def b64(a): return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def f32(s): return np.frombuffer(base64.b64decode(s), dtype="<f4")
def sine(sr=16000, s=1.0, hz=440): return (0.3 * np.sin(2 * math.pi * hz * np.arange(int(sr * s)) / sr)).astype("<f4")
def clip(t, h=40, w=48): return RNG.integers(0, 256, (t, h, w, 3), dtype=np.uint8)
def vid(a): return {"frames": b64(a), "shape": list(a.shape)}


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    root = tmp_path_factory.mktemp("modal")
    h = M.ModalHost("cpu", max_models=8); h.root = str(root)
    for make, task in [(fx.tiny_whisper, "stt"), (fx.tiny_vits, "tts"), (fx.tiny_vjepa2, "world"), (fx.tiny_lewm, "world")]:
        name = make(h.root)
        info = h.load({"id": name, "model": name, "task": task}, src=f"{h.root}/{name}", local=True)
        assert info["task"] == task and info["n_params"] > 0
    return h


# ---- audio plumbing -------------------------------------------------------------------------------
@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_wav_decode_widths(width):
    x = sine(8000, 0.1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(width); w.setframerate(8000)
        full = 2 ** (8 * width - 1) - 1
        q = np.round(x.astype("f8") * full).astype("<i4")
        st = np.stack([q, q], 1).reshape(-1)
        raw = (st + 128).astype("u1").tobytes() if width == 1 else \
            b"".join(int(v).to_bytes(4, "little", signed=True)[:width] for v in st)
        w.writeframes(raw)
    y, sr = M.decode_wav(buf.getvalue())
    assert sr == 8000 and y.shape == x.shape
    assert np.abs(y - x).max() < 2 / full + 1e-6


def test_wav_float_and_roundtrip():
    x = sine(16000, 0.05)
    y, sr = M.decode_wav(M.encode_wav(x, 16000))
    assert sr == 16000 and np.abs(x - y).max() < 1e-4


def test_wav_ieee_float():
    import struct
    x = sine(16000, 0.02); raw = x.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    y, _ = M.decode_wav(b"RIFF" + struct.pack("<I", len(body)) + body)
    np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("bad", [b"", b"not audio", b"RIFF\x00\x00\x00\x00WAVE", b"ID3\x04mp3"])
def test_wav_garbage_is_a_clear_error(bad):
    with pytest.raises(ValueError, match="WAV"):
        M.decode_wav(bad)


def test_resample_preserves_tone():
    y = M.resample(sine(48000, 0.5), 48000, 16000)
    assert abs(len(y) - 8000) <= 1
    assert np.argmax(np.abs(np.fft.rfft(y))) == pytest.approx(440 * len(y) / 16000, abs=1)
    ref = sine(16000, 0.5)[: len(y)]
    assert np.abs(y[200:-200] - ref[200:-200]).max() < 0.01


def test_chunks_cover_everything_and_cut_in_silence():
    sr = 1000
    x = np.ones(70 * sr, "f4"); x[27 * sr: 28 * sr] = 0; x[55 * sr: 56 * sr] = 0
    ch = M.split_audio(x, sr, 30)
    assert ch[0][0] == 0 and ch[-1][1] == len(x)
    assert all(a[1] == b[0] for a, b in zip(ch, ch[1:]))
    assert all(e - s <= 30 * sr for s, e in ch)
    assert 27 * sr <= ch[0][1] <= 28 * sr and 55 * sr <= ch[1][1] <= 56 * sr


# ---- stt ------------------------------------------------------------------------------------------
def test_stt_matches_transformers(host):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    d = f"{host.root}/tiny-whisper"; x = sine(16000, 2)
    p = WhisperProcessor.from_pretrained(d); m = WhisperForConditionalGeneration.from_pretrained(d).eval()
    feats = p(x, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad(): ref = p.batch_decode(m.generate(feats, do_sample=False, num_beams=1), skip_special_tokens=True)[0]
    r = host.dispatch("stt", {"id": "tiny-whisper", "audio": base64.b64encode(M.encode_wav(x, 16000, "f4")).decode()})
    assert r["text"] == ref.strip() and r["duration_s"] == pytest.approx(2, abs=0.01)
    assert r["segments"][0]["start"] == 0


def test_stt_rejects_empty(host):
    with pytest.raises(ValueError):
        host.dispatch("stt", {"id": "tiny-whisper", "audio": base64.b64encode(M.encode_wav(np.zeros(0, "f4"), 16000)).decode()})


# ---- tts ------------------------------------------------------------------------------------------
def test_tts_matches_transformers_and_is_seeded(host):
    from transformers import VitsTokenizer
    VitsModel = M.import_vits()
    d = f"{host.root}/tiny-vits"
    m = VitsModel.from_pretrained(d).eval(); tk = VitsTokenizer.from_pretrained(d)
    torch.manual_seed(7)
    with torch.no_grad(): ref = m(**tk("hello pool", return_tensors="pt")).waveform[0].numpy()
    r = host.dispatch("tts", {"id": "tiny-vits", "text": "hello pool", "seed": 7})
    y, sr = M.decode_wav(base64.b64decode(r["audio"]))
    assert sr == 16000 and len(y) == len(ref)
    assert np.abs(y - np.clip(ref, -1, 1)).max() < 1e-4
    assert host.dispatch("tts", {"id": "tiny-vits", "text": "hello pool", "seed": 7})["audio"] == r["audio"]
    assert host.dispatch("tts", {"id": "tiny-vits", "text": "hello pool", "seed": 8})["audio"] != r["audio"]


@pytest.mark.parametrize("text", ["", "   ", "!!!", "x" * 100_000])
def test_tts_rejects_unspeakable(host, text):
    with pytest.raises(ValueError):
        host.dispatch("tts", {"id": "tiny-vits", "text": text})


def test_tts_does_not_disturb_global_rng(host):
    torch.manual_seed(1); a = torch.rand(1)
    torch.manual_seed(1); host.dispatch("tts", {"id": "tiny-vits", "text": "hi", "seed": 5})
    assert torch.equal(torch.rand(1), a)


# ---- world: V-JEPA 2 ------------------------------------------------------------------------------
def test_vjepa_encode_matches_transformers(host):
    from transformers import AutoVideoProcessor, VJEPA2Model
    d = f"{host.root}/tiny-vjepa2"; v = clip(8)
    m = VJEPA2Model.from_pretrained(d).eval(); p = AutoVideoProcessor.from_pretrained(d)
    px = p(torch.from_numpy(v).permute(0, 3, 1, 2), return_tensors="pt")["pixel_values_videos"]
    with torch.no_grad(): ref = m.get_vision_features(px)[0]
    r = host.dispatch("encode", {"id": "tiny-vjepa2", **vid(v), "return_latents": True})
    assert r["latents_shape"] == [4 * 2 * 2, 48]
    assert np.abs(f32(r["latents"]) - ref.numpy().reshape(-1)).max() < 1e-5
    assert np.abs(f32(r["embedding"]) - ref.mean(0).numpy()).max() < 1e-5


def test_vjepa_surprise_never_sees_the_future(host):
    """Changing only future frames must change the target, never the prediction made from the context."""
    a = clip(8); b = a.copy(); b[4:] = clip(4)
    ra = host.dispatch("surprise", {"id": "tiny-vjepa2", **vid(a), "context_frames": 4, "return_latents": True})
    rb = host.dispatch("surprise", {"id": "tiny-vjepa2", **vid(b), "context_frames": 4, "return_latents": True})
    assert ra["predicted"] == rb["predicted"]
    assert ra["surprise"] != rb["surprise"]
    assert len(ra["per_step"]) == 2 and ra["surprise"] == pytest.approx(np.mean(ra["per_step"]), rel=1e-5)


@pytest.mark.parametrize("ctx", [0, 1, 3, 8, 9])
def test_vjepa_surprise_validates_context(host, ctx):
    with pytest.raises(ValueError):
        host.dispatch("surprise", {"id": "tiny-vjepa2", **vid(clip(8)), "context_frames": ctx})


def test_vjepa_cannot_plan(host):
    with pytest.raises(ValueError, match="action-conditioned"):
        host.dispatch("plan", {"id": "tiny-vjepa2", **vid(clip(8)), "goal": vid(clip(1)), "horizon": 3})


# ---- world: LeWM ----------------------------------------------------------------------------------
def test_lewm_rollout_shape_and_action_sensitivity(host):
    v = clip(1); acts = RNG.normal(size=(5, 4)).tolist()
    r = host.dispatch("rollout", {"id": "tiny-lewm", **vid(v), "actions": acts, "return_latents": True})
    assert r["latents_shape"] == [6, 192]  # 1 observed + one prediction per action
    other = host.dispatch("rollout", {"id": "tiny-lewm", **vid(v), "actions": [[0] * 4] * 5, "return_latents": True})
    a, b = f32(r["latents"]).reshape(6, 192), f32(other["latents"]).reshape(6, 192)
    np.testing.assert_array_equal(a[0], b[0]); assert not np.allclose(a[1:], b[1:])


def test_lewm_plan_beats_doing_nothing(host):
    start = clip(1); m = host.models["tiny-lewm"]["model"]
    r = host.dispatch("plan", {"id": "tiny-lewm", **vid(start), "goal": vid(clip(1)), "horizon": 4, "samples": 64,
                               "iterations": 8, "elites": 8, "seed": 3, "action_low": -1.5, "action_high": 1.5})
    acts = np.array(r["actions"])
    assert acts.shape == (4, 4) and acts.min() >= -1.5 and acts.max() <= 1.5
    assert r["cost"] < r["baseline_cost"] and r["cost_history"][-1] <= r["cost_history"][0]
    assert m.training is False


def test_lewm_plan_is_reproducible(host):
    q = {"id": "tiny-lewm", **vid(clip(1)), "goal": vid(clip(1)), "horizon": 2, "samples": 16, "iterations": 2, "elites": 4, "seed": 1}
    assert host.dispatch("plan", dict(q))["actions"] == host.dispatch("plan", dict(q))["actions"]


def test_lewm_surprise(host):
    r = host.dispatch("surprise", {"id": "tiny-lewm", **vid(clip(5)), "actions": [[0.0] * 4] * 4})
    assert len(r["per_step"]) == 4 and r["surprise"] > 0


@pytest.mark.parametrize("bad", [{"actions": [[0, 0]]}, {"actions": []}, {"actions": [[float("nan")] * 4]}, {}])
def test_lewm_rejects_bad_actions(host, bad):
    with pytest.raises(ValueError):
        host.dispatch("rollout", {"id": "tiny-lewm", **vid(clip(1)), **bad})


def test_lewm_plan_bounds_work(host):
    with pytest.raises(ValueError, match="too large"):
        host.dispatch("plan", {"id": "tiny-lewm", **vid(clip(1)), "goal": vid(clip(1)), "horizon": 64, "samples": 10**6, "iterations": 100})


# ---- host -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape,n", [([1, 4, 4, 3], 47), ([1, 4, 4, 1], 16), ([0, 4, 4, 3], 0), ([1, -4, -4, 3], 48), ([10**6, 4, 4, 3], 48)])
def test_bad_frames(host, shape, n):
    with pytest.raises(ValueError):
        host.dispatch("encode", {"id": "tiny-lewm", "frames": b64(np.zeros(n, "u1")), "shape": shape})


def test_wrong_task_and_missing_model(host):
    with pytest.raises(ValueError, match="stt"): host.dispatch("stt", {"id": "tiny-vits", "audio": ""})
    with pytest.raises(RuntimeError, match="not loaded"): host.dispatch("tts", {"id": "nope", "text": "x"})


def test_unsupported_architecture_is_refused(host, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "bert"}')
    with pytest.raises(ValueError, match="bert"):
        host.load({"id": "b", "model": "b", "task": "tts"}, src=str(tmp_path), local=True)


def test_unload(tmp_path):
    h = M.ModalHost("cpu", max_models=2); n = fx.tiny_lewm(str(tmp_path))
    h.load({"id": "a", "model": n, "task": "world"}, src=f"{tmp_path}/{n}", local=True)
    assert h.unload("a") and not h.unload("a")


# ---- any Transformers model -----------------------------------------------------------------------
@pytest.fixture(scope="module")
def zoo(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("zoo")); h = M.ModalHost("cpu", max_models=8); h.root = root
    for n in (fx.tiny_bert(root), fx.tiny_bert(root, "BertForMaskedLM", "mlm"), fx.tiny_bert(root, "BertForTokenClassification", "ner"), fx.tiny_vit(root), fx.tiny_bart(root)):
        h.load({"id": n, "model": n, "task": "infer"}, src=f"{root}/{n}", local=True)
    h.load({"id": "emb", "model": "tiny-bert", "task": "infer", "arch": "BertModel"}, src=f"{root}/tiny-bert", local=True)
    return h


def out(r, k): import tensor_ops; return tensor_ops.decode(r["outputs"][k])


def test_infer_batches_text_like_transformers(zoo):
    from transformers import AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained(f"{zoo.root}/tiny-bert"), zoo.models["tiny-bert"]["model"]
    text = ["the cat sat", "a dog ran far ."]
    want = m(**tok(text, return_tensors="pt", padding=True)).logits
    r = zoo.dispatch("infer", {"id": "tiny-bert", "text": text, "return": ["logits"], "top_k": 2})
    assert torch.allclose(out(r, "logits"), want, atol=1e-6)
    assert [t[0]["label"] for t in r["top"]] == [["bad", "good"][i] for i in want.argmax(-1).tolist()]


def test_infer_mask_and_token_labels(zoo):
    r = zoo.dispatch("infer", {"id": "mlm", "text": "the [MASK] sat", "top_k": 3})
    assert len(r["top"]) == 1 and len(r["top"][0]) == 3 and all(x["label"] in fx.WORDS for x in r["top"][0])
    with pytest.raises(ValueError, match="MASK"): zoo.dispatch("infer", {"id": "mlm", "text": "the cat", "top_k": 3})
    r = zoo.dispatch("infer", {"id": "ner", "text": ["the cat", "a dog ran"], "top_k": 1})
    assert [[t["token"] for t in row] for row in r["top"]] == [["the", "cat"], ["a", "dog", "ran"]]


def test_infer_embeddings_ignore_padding(zoo):
    import tensor_ops
    e = lambda t, **k: tensor_ops.decode(zoo.dispatch("infer", {"id": "emb", "text": t, "pool": "mean", **k})["embeddings"])
    both = e(["the cat", "a dog ran far on the mat"])
    assert torch.allclose(both[0], e("the cat")[0], atol=1e-5) and torch.allclose(both.norm(dim=1), torch.ones(2), atol=1e-5)
    with pytest.raises(ValueError, match="last_hidden_state"): zoo.dispatch("infer", {"id": "tiny-bert", "text": "a", "pool": "mean"})


def test_infer_images_raw_and_encoded_agree(zoo):
    from PIL import Image
    a = clip(1, 40, 40)[0]; buf = io.BytesIO(); Image.fromarray(a).save(buf, "PNG")
    x, y = (zoo.dispatch("infer", {"id": "tiny-vit", "images": i}) for i in ({"frames": b64(a), "shape": list(a.shape)}, [{"data": base64.b64encode(buf.getvalue()).decode()}]))
    assert out(x, "logits").shape == (1, 3) and torch.equal(out(x, "logits"), out(y, "logits"))
    with pytest.raises(ValueError, match="unreadable image"): zoo.dispatch("infer", {"id": "tiny-vit", "images": {"data": "AAAA"}})


def test_infer_seq2seq_generates(zoo):
    m, r = zoo.models["tiny-bart"], zoo.dispatch("infer", {"id": "tiny-bart", "text": "the cat sat", "generate": {"max_new_tokens": 5}})
    enc = m["tok"](["the cat sat"], return_tensors="pt")
    assert r["tokens"] == m["model"].generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=5, do_sample=False, num_beams=1).tolist() and isinstance(r["text"][0], str)
    with pytest.raises(ValueError, match="does not generate"): zoo.dispatch("infer", {"id": "tiny-vit", "images": {"frames": b64(clip(1)[0]), "shape": [40, 48, 3]}, "generate": True})


def test_infer_tensors_in_and_bad_ids(zoo):
    import tensor_ops
    ids = torch.tensor([[2, 5, 6, 3]]); r = zoo.dispatch("infer", {"id": "tiny-bert", "tensors": {"input_ids": tensor_ops.encode(ids)}})
    assert torch.allclose(out(r, "logits"), zoo.models["tiny-bert"]["model"](input_ids=ids).logits)
    with pytest.raises(ValueError, match="input_ids must be"): zoo.dispatch("infer", {"id": "tiny-bert", "tensors": {"input_ids": tensor_ops.encode(ids + 1000)}})
    with pytest.raises(ValueError, match="this model takes 32"): zoo.dispatch("infer", {"id": "tiny-bert", "text": "cat " * 40})


@pytest.mark.parametrize("arch", ["os", "AutoModel", "PreTrainedModel.from_pretrained", "EvilModel", ""])
def test_infer_never_runs_foreign_code(tmp_path, arch):
    (tmp_path / "config.json").write_text('{"model_type": "x", "architectures": ["%s"], "auto_map": {"AutoModel": "evil.Evil"}}' % arch)
    with pytest.raises(ValueError, match="not part of transformers"): M.ModalHost("cpu").load({"id": "e", "model": "e", "task": "infer"}, src=str(tmp_path), local=True)
