#!/usr/bin/env python3
"""
wide_live.py — many kinds of REAL checkpoints, tensor maths, batching and sharding against a RUNNING pool.

  MOREGPU_BASE=… MOREGPU_ADMIN_TOKEN=… python3 tests/live/wide_live.py [--small | --large] [--only NAME…]

--small  three little models (about 0.4 GB); used in CI
default  every family up to about 1 GB each
--large  also a 7B text model, a large speech model and a 3B model sharded over every worker (needs a GPU with 24+ GB)
Each check asks whether the answer is RIGHT, not only whether one came back.
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modal_live import REPORT, RESULTS, SENTENCE, MoreGPU, check, wer  # noqa: E402

PHOTO = "https://huggingface.co/datasets/huggingface/cats-image/resolve/main/cats_image.jpeg"  # two cats on a sofa, two remotes


def photo():
    with urllib.request.urlopen(PHOTO, timeout=60) as r: return r.read()


def top(r, i=0): return r["top"][i][0]["label"].lower()


def tensors(pool, big):
    t = pool.torch(); rng = np.random.default_rng(0); n = 2048 if big else 512; near = lambda a, b, tol=1e-3: np.allclose(a, b, atol=tol * max(1, np.abs(b).max()))
    a, b = (rng.normal(size=(n, n)).astype("f4") for _ in range(2)); x = t(a)
    s = time.time(); got = (x @ b).numpy(); REPORT["matmul_roundtrip_s"] = round(time.time() - s, 2)
    check(near(got, a @ b), f"{n}x{n} matmul == numpy")
    m = a[:256, :200]; y = t(m)
    u, sv, vh = t.linalg.svd(y, n=3, full_matrices=False); us = (u * sv) @ vh; q, r = t.linalg.qr(y, n=2); w, v = t.linalg.eigh(y.T @ y, n=2)
    one, two, three, val = t.run(us, q @ r, (v * w) @ v.T, sv)
    check(near(one, m) and near(two, m) and near(three, m.T @ m) and near(val, np.linalg.svd(m, compute_uv=False)), "SVD, QR and eigh factors multiply back")
    check(near(t.fft.fft2(y).numpy(), np.fft.fft2(m)), "2-D FFT == numpy")
    check(near(t.linalg.solve(t(a[:300, :300].astype("f8")), t(b[:300, :5].astype("f8"))).numpy(), np.linalg.solve(a[:300, :300].astype("f8"), b[:300, :5].astype("f8")), 1e-8), "float64 linear solve == numpy")
    lab = rng.integers(0, 200, 256); val, (g,) = t.F.cross_entropy(y, lab).backward(y)
    p = np.exp(m - m.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); want = p.copy(); want[np.arange(256), lab] -= 1
    check(near(g, want / 256, 1e-5), "cross-entropy gradient == the closed form")
    for d in ("float16", "bfloat16"): check(near((y.to(getattr(t, d)) @ t(b[:200, :64]).to(getattr(t, d))).numpy(), m @ b[:200, :64], 0.02), f"{d} matmul is close to float32")
    st = x
    for _ in range(50): st = t.tanh(st @ x / n ** 0.5)
    s = time.time(); st.mean().item(); REPORT["chain50_s"] = round(time.time() - s, 2)
    pool.retries, keep = 1, getattr(pool, "retries", 4)
    try: t.gather(y, 1, np.full((1, 1), 10**6)).numpy(); check(False, "a bad index is refused")
    except urllib.request.HTTPError as e: check(e.code == 422, "a bad index is refused")
    pool.retries = keep
    check((t([1.0]) + 1).numpy()[0] == 2, "…and the worker's GPU still works")


def fill_mask(pool, _):
    r = pool.infer("m", text="The capital of France is [MASK].", top_k=5); check(top(r) == "paris", f"BERT fills the mask with {top(r)!r}")


CASES = {  # name: (checkpoint, class or None, check(pool, id))
    "sentiment": ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", None, lambda p, i: (
        lambda r: check([top(r, 0), top(r, 1)] == ["positive", "negative"], f"sentiment: {top(r, 0)}, {top(r, 1)}"))(p.infer(i, text=["A wonderful, moving film.", "Dull, and far too long."], top_k=1))),
    "embeddings": ("sentence-transformers/all-MiniLM-L6-v2", None, lambda p, i: (
        lambda e: check(e[0] @ e[1] > 0.6 > 0.3 > e[0] @ e[2], f"embeddings: paraphrase {e[0] @ e[1]:.2f}, unrelated {e[0] @ e[2]:.2f}"))(
        p.infer(i, text=["A man is playing a guitar.", "Someone plays guitar.", "The stock market fell sharply."], pool="mean")["embeddings"])),
    "detect": ("hustvl/yolos-tiny", None, lambda p, i: (
        lambda o: check(sum(x["label"] == "cat" for x in o) == 2, f"object detection: {sorted(x['label'] for x in o)}"))(p.infer(i, images=photo(), detect=0.9)["objects"][0])),
    "fill-mask": ("google-bert/bert-base-uncased", "BertForMaskedLM", fill_mask),
    "ner": ("dslim/bert-base-NER", None, lambda p, i: (
        lambda g: check(g.get("Angela") == "B-PER" and g.get("Berlin") == "B-LOC", f"named entities: {g}"))(
        {t["token"]: t["label"] for t in p.infer(i, text="Angela lives in Berlin", top_k=1)["top"][0]})),
    "translate": ("google/flan-t5-base", None, lambda p, i: (
        lambda s: check("haus" in s.lower(), f"translation: {s!r}"))(p.infer(i, text="Translate English to German: The house is wonderful.", generate={"max_new_tokens": 20})["text"][0])),
    "image": ("google/vit-base-patch16-224", None, lambda p, i: (lambda r: check("cat" in top(r), f"image classification: {top(r)}"))(p.infer(i, images=photo(), top_k=1))),
    "clip": ("openai/clip-vit-base-patch32", None, lambda p, i: (
        lambda s: check(int(s.argmax()) == 1, f"image+text matching picks 'two cats' (scores {np.round(s, 1).tolist()})"))(
        p.infer(i, images=photo(), text=["a photo of a car", "a photo of two cats", "a photo of a mountain"], **{"return": ["logits_per_image"]})["outputs"]["logits_per_image"][0])),
    "depth": ("depth-anything/Depth-Anything-V2-Small-hf", None, lambda p, i: (
        lambda d: check(d.ndim == 3 and d.std() > 0.1 and np.isfinite(d).all(), f"depth map {d.shape}, spread {d.std():.2f}"))(p.infer(i, images=photo())["outputs"]["predicted_depth"])),
    "protein": ("facebook/esm2_t12_35M_UR50D", None, lambda p, i: (
        lambda r: check("K" in [x["label"] for x in r["top"][0]], f"protein model, masked K in ubiquitin: top 3 {[x['label'] for x in r['top'][0]]}"))(
        p.infer(i, text="MQIFVKTLTG<mask>TITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG", top_k=3))),
    "vision-chat": ("HuggingFaceTB/SmolVLM-256M-Instruct", None, lambda p, i: (
        lambda s: check("cat" in s.lower(), f"image chat: {s!r}"))(p.infer(i, images=photo(), text="Which animals are in this picture?", generate={"max_new_tokens": 24})["text"][0])),
}
SMALL = ("sentiment", "embeddings", "detect")


def case(pool, name, dtype):
    model, arch, fn = CASES[name]; t = time.time()
    r = pool.model_load(model, id="m", task="infer", arch=arch, dtype=dtype)
    print(f"\n== {model} ({r['arch']}, {r['n_params'] / 1e6:.0f}M, {r['dtype']}) on {r['worker']} in {time.time() - t:.0f} s ==", flush=True)
    try: fn(pool, "m")
    finally: pool.model_unload("m")


def state_space(pool, _):
    pool.model_load("state-spaces/mamba-130m-hf", id="mamba"); r = pool._req("/model/chat", "POST", {"id": "mamba", "prompt": "The capital of France is", "max_new_tokens": 8})
    text = r.get("text") or r.get("reply") or json.dumps(r); check("Paris" in text, f"state-space model (Mamba): {text[:60]!r}"); pool.model_unload("mamba")


def ctc(pool, big):
    stt = [("facebook/wav2vec2-base-960h", None), *([("openai/whisper-large-v3-turbo", "f16")] if big else [])]
    pool.model_load("facebook/mms-tts-eng", id="tts", task="tts"); wav = pool.speech(SENTENCE, id="tts"); pool.model_unload("tts")
    for m, d in stt:
        pool.model_load(m, id="stt", task="stt", dtype=d); s = time.time(); txt = pool.transcribe(wav, id="stt")["text"]; s = time.time() - s; pool.model_unload("stt")
        check(wer(SENTENCE, txt) <= 0.25, f"{m}: word error rate {wer(SENTENCE, txt):.0%} in {s:.2f} s")


def batching(pool, big):
    model, dt = ("Qwen/Qwen2.5-7B-Instruct", "bf16") if big else ("Qwen/Qwen2.5-0.5B-Instruct", None)
    t = time.time(); r = pool.model_load(model, id="llm", dtype=dt); print(f"\n== {model} ({r['n_params'] / 1e9:.1f}B, {r['dtype']}) in {time.time() - t:.0f} s ==", flush=True)
    a = pool._req("/model/chat", "POST", {"id": "llm", "prompt": "What is 17 + 25? Reply with the number only.", "max_new_tokens": 8}); check("42" in json.dumps(a), f"chat: {a.get('text') or a}")
    rng = np.random.default_rng(0); ask = lambda i: pool._req("/model/generate", "POST", {"id": "llm", "input_ids": prompts[i], "max_new_tokens": n}); n = 64 if big else 16
    prompts = [[int(x) for x in rng.integers(1000, 20000, 40 + i)] for i in range(17)]; ask(16)
    s = time.time(); alone = [ask(i) for i in range(4)]; solo = sum(g["n"] for g in alone) / (time.time() - s)
    with ThreadPoolExecutor(16) as ex:
        s = time.time(); got = list(ex.map(ask, range(16))); many = sum(g["n"] for g in got) / (time.time() - s)
    same = sum(g["tokens"] == h["tokens"] for g, h in zip(alone, got)); biggest = max(g.get("batched", 1) for g in got)
    REPORT.update(tok_s_1=round(solo, 1), tok_s_16=round(many, 1), batch=biggest, batch_same_of_4=same)
    check(biggest == 1 or many > 2 * solo, f"16 at once: {many:.0f} tokens/s against {solo:.0f} one by one (batches up to {biggest}; {same}/4 answers identical to running alone)")
    pool.model_unload("llm")


def sharding(pool, big):
    model = "Qwen/Qwen2.5-3B-Instruct" if big else "HuggingFaceTB/SmolLM2-135M-Instruct"; ids = [785, 6722, 315, 9625, 374] if big else [504, 3575, 282, 4649, 314]
    free = {w["id"]: w.get("memMB") for w in pool.workers()}
    r = pool.shard_load(model, id="sh", fp16=big); print(f"\n== {model} sharded over {len(r['stages'])} workers ==", flush=True)
    held = [s.get("params_held", 0) for s in r["stages"]]; got = pool.shard_generate(ids, 12, id="sh"); pool._req("/model/shard_unload", "POST", {"id": "sh"})
    pool.model_load(model, id="whole", fp16=big); want = pool.generate(ids, 12, id="whole"); pool.model_unload("whole")
    check(len(r["stages"]) == len(free) and got == want, f"{len(held)} stages holding {min(held) / 1e6:.0f}-{max(held) / 1e6:.0f}M parameters each give the same tokens as the whole model")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--small", action="store_true"); ap.add_argument("--large", action="store_true"); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    pool = MoreGPU(os.environ["MOREGPU_BASE"], os.environ["MOREGPU_ADMIN_TOKEN"], timeout=1200); ws = pool.workers()
    gpu = all("cuda" in str(w.get("label")) for w in ws); print(f"== {len(ws)} workers, {'GPU' if gpu else 'CPU'} ==", flush=True)
    jobs = [("tensors", lambda: tensors(pool, gpu))] + [(n, lambda n=n: case(pool, n, None)) for n in (SMALL if a.small else CASES)]
    if not a.small: jobs += [(f.__name__, lambda f=f: f(pool, a.large)) for f in (state_space, ctc, batching, sharding)]
    for name, fn in jobs:
        if a.only and name not in a.only: continue
        s = time.time()
        try: fn()
        except Exception as e: check(False, f"{name}: {type(e).__name__}: {e} {e.read().decode()[:400] if hasattr(e, 'read') else ''}")
        for m in pool._req("/v1/models")["data"]: pool.model_unload(m["id"])  # a failed section must not starve the next
        REPORT[f"{name}_total_s"] = round(time.time() - s, 1)
    bad = sum(not ok for ok, _ in RESULTS); print("\nREPORT " + json.dumps(REPORT)); print(f"RESULT: {len(RESULTS) - bad}/{len(RESULTS)} checks passed")
    return 1 if bad or not RESULTS else 0


if __name__ == "__main__":
    sys.exit(main())
