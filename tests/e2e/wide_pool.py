#!/usr/bin/env python3
"""
wide_pool.py — tensor programs, any-Transformers-model serving, embeddings and request batching through a REAL pool
(coordinator + 2 CPU torch workers). Loopback, tiny random models, every number compared with PyTorch in this process.

Run:  python3 tests/e2e/wide_pool.py            # exits non-zero on any failure
"""
import base64, os, shutil, signal, sys, tempfile, threading, time, urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

os.environ["MOREGPU_BATCH"] = "8"  # inherited by the workers
from modal_pool import RESULTS, check, fx, pt, start  # noqa: E402  (also sets sys.path)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
from moregpu import MoreGPU  # noqa: E402


def refused(fn, code):
    try: fn(); return False
    except urllib.error.HTTPError as e: return e.code == code


def tensors(sdk):
    print("\n== tensor programs ==")
    rng = np.random.default_rng(0); near = lambda a, b, tol=1e-5: np.allclose(a, b.detach().numpy() if torch.is_tensor(b) else b, atol=tol, rtol=tol)
    x, w, y = rng.normal(size=(6, 4)).astype("f4"), rng.normal(size=(4, 5)).astype("f4"), rng.integers(0, 5, 6)
    tx, tw, ty = torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(y)
    t = sdk.torch(); a, b = t(x), t(w)
    check(near(t.F.softmax(a @ b, dim=-1).numpy(), F.softmax(tx @ tw, -1)), "softmax(x @ w)")
    check(near(((2 * a - 1) / 3)[1:, ::2].numpy(), ((2 * tx - 1) / 3)[1:, ::2]), "operators and slices")
    check(near((x.T @ t(x)).numpy(), tx.T @ tx), "numpy array on the left of @")
    u, s, vh = t.linalg.svd(a, n=3, full_matrices=False); check(near(((u * s) @ vh).numpy(), x), "SVD factors multiply back to x")
    img, k = rng.normal(size=(2, 3, 16, 16)).astype("f4"), rng.normal(size=(4, 3, 3, 3)).astype("f4")
    check(near(t.F.conv2d(img, k, padding=1, stride=2).numpy(), F.conv2d(torch.from_numpy(img), torch.from_numpy(k), padding=1, stride=2)), "conv2d")
    check(near(t.fft.rfft(a, dim=0).numpy(), torch.fft.rfft(tx, dim=0)), "complex result (FFT)")
    check(t.bitwise_and(y, 1).numpy().tolist() == (y & 1).tolist(), "integers")
    check(near(a.to(t.bfloat16).numpy(), tx.bfloat16().float()), "bfloat16 comes back as float32")
    val, (g,) = t.F.cross_entropy(a @ b, y).backward(b); tw.requires_grad_(); l = F.cross_entropy(tx @ tw, ty); l.backward()
    check(near(val, l) and near(g, tw.grad), "loss and gradient == autograd")
    r1, r2 = (sdk.torch(seed=3).randn([4]).numpy() for _ in range(2)); check((r1 == r2).all(), "seeded randomness repeats")
    h = a
    for _ in range(1500): h = h * 1.0
    check(near(h.numpy(), x), "a 1500-step program in one round trip")
    sdk.retries = 1
    check(refused(lambda: t._op("os.system", "id").numpy(), 422), "an unlisted operation is refused (422)")
    check(refused(lambda: t.ones([10**7, 10**7]).numpy(), 422), "a result over the memory cap is refused, worker unharmed")
    check(refused(lambda: (a @ a).numpy(), 422), "a shape mistake is the caller's error (422)")
    with ThreadPoolExecutor(8) as ex:
        big = rng.normal(size=(400, 400)).astype("f4")
        got = list(ex.map(lambda i: sdk._req("/tensor", "POST", {"inputs": {"x": __import__("moregpu.tensors", fromlist=["x"]).encode(big)}, "steps": [{"op": "matmul", "args": [{"$": "x"}, {"$": "x"}], "out": "y"}], "outputs": ["y"]})["worker"], range(16)))
    check(len(set(got)) == 2, "concurrent programs use both workers")


def models(sdk, root, admin, port):
    print("\n== any Transformers model ==")
    for n, extra in (("tiny-bert", {}), ("tiny-vit", {}), ("tiny-bart", {}), ("emb", {"model": "tiny-bert", "arch": "BertModel"})):
        r = sdk.model_load(extra.pop("model", n), id=n, task="infer", push=True, replicas=2, **extra)
        check(r.get("ok") and len(r["workers"]) == 2, f"{n}: {r['arch']} on 2 workers, download-free")
    tok = transformers.AutoTokenizer.from_pretrained(f"{root}/tiny-bert"); text = ["the cat sat", "a dog ran far ."]
    enc = tok(text, return_tensors="pt", padding=True); want = transformers.BertForSequenceClassification.from_pretrained(f"{root}/tiny-bert").eval()(**enc).logits
    r = sdk.infer("tiny-bert", text=text, top_k=1, **{"return": ["logits"]})
    check(np.allclose(r["outputs"]["logits"], want.detach().numpy(), atol=1e-5) and len(r["top"]) == 2, "classifier == Transformers")
    img = np.random.default_rng(1).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    check(sdk.infer("tiny-vit", images=[img, img])["outputs"]["logits"].shape == (2, 3), "image batch")
    check(isinstance(sdk.infer("tiny-bart", text="the cat", generate={"max_new_tokens": 4})["text"][0], str), "encoder-decoder generation")
    e = sdk.infer("emb", text=text, pool="mean")["embeddings"]
    o = sdk._req("/v1/embeddings", "POST", {"model": "emb", "input": text})
    check(np.allclose([d["embedding"] for d in o["data"]], e, atol=1e-6) and o["usage"]["prompt_tokens"] == int(enc["attention_mask"].sum()), "/v1/embeddings == infer(pool='mean'), with token usage")
    b64 = sdk._req("/v1/embeddings", "POST", {"model": "emb", "input": text[0], "encoding_format": "base64"})["data"][0]["embedding"]
    check(np.allclose(np.frombuffer(base64.b64decode(b64), "<f4"), e[0], atol=1e-5), "…also as base64")
    check(refused(lambda: sdk.infer("tiny-bert", text="cat " * 99), 422), "over-long text is refused (422)")
    check(refused(lambda: sdk.model_load("tiny-bert", id="x", task="infer", dtype="int3"), 400), "unknown dtype is refused (400)")
    check(refused(lambda: sdk.model_forward([1], id="tiny-bert"), 400), "text endpoint refuses an infer model")
    for n in ("tiny-bert", "tiny-vit", "tiny-bart", "emb"): sdk.model_unload(n)


def batching(sdk, root, procs):
    print("\n== batching ==")
    w = sdk.workers()[0]["id"]; sdk.model_load("tiny-llama", id="ll", push=True, worker=w)
    prompts = [[int(v) for v in np.random.default_rng(i).integers(1, 256, 4 + 3 * (i % 5))] for i in range(24)]
    ref = transformers.AutoModelForCausalLM.from_pretrained(f"{root}/tiny-llama", dtype=torch.float32).eval()
    want = [ref.generate(torch.tensor([p]), max_new_tokens=24, do_sample=False)[0, len(p):].tolist() for p in prompts]
    ask = lambda p: sdk._req("/model/generate", "POST", {"id": "ll", "input_ids": p, "max_new_tokens": 24})
    with ThreadPoolExecutor(24) as ex: got = list(ex.map(ask, prompts))
    check([g["tokens"] for g in got] == want, "24 concurrent requests: every answer equals running it alone")
    check(max(g.get("batched", 1) for g in got) > 1, f"…and they were batched (sizes {sorted({g.get('batched', 1) for g in got})})")


def main():
    root = tempfile.mkdtemp(prefix="moregpu-wide-")
    try:
        fx.tiny_bert(root); fx.tiny_vit(root); fx.tiny_bart(root); pt.gen_models(root)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (pt.RangeHandler,), {"root": root}))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        port, admin, procs, workers = start(root, httpd.server_address[1])
        sdk = MoreGPU(f"http://127.0.0.1:{port}", admin, timeout=90)
        tensors(sdk); models(sdk, root, admin, port); batching(sdk, root, procs)

        print("\n== a worker dies during a tensor program ==")
        ids = [w["id"] for w in sdk.workers()]; idle = next(p for n, p in procs.items() if n in ids[0]); idle.send_signal(signal.SIGSTOP)
        with ThreadPoolExecutor(2) as ex:
            t = sdk.torch(); futs = [ex.submit(lambda i=i: (t(np.full(3, i, "f4")) + 1).numpy().tolist()) for i in range(2)]; time.sleep(1); idle.kill()
            check([f.result() for f in futs] == [[1, 1, 1], [2, 2, 2]], "it finishes on another worker")
    except Exception as e:
        import traceback; traceback.print_exc(); check(False, f"{type(e).__name__}: {e} {e.read()[:300] if hasattr(e, 'read') else ''}")
    finally:
        for p in pt.PROCS: p.terminate()
        shutil.rmtree(root, ignore_errors=True)
    bad = [l for ok, l in RESULTS if not ok]
    print(f"\nRESULT: {len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed"); [print("  FAILED:", l) for l in bad]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
