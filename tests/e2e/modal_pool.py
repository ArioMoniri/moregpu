#!/usr/bin/env python3
"""
modal_pool.py — speech and world models through a REAL pool (coordinator + 2 CPU torch workers), plus replicas,
prefix-aware routing, failover, eviction reporting and memory-weighted sharding. Loopback, no model download.

Every numeric answer is compared with the same model run directly in this process, so the pool must add nothing.

Run:  python3 tests/e2e/modal_pool.py            # exits non-zero on any failure
"""
import base64, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(REPO, "apps", "worker"), os.path.join(REPO, "clients", "python")]
import numpy as np  # noqa: E402
import fixtures_modal as fx  # noqa: E402
import modalities as mo  # noqa: E402
import peer_transport as pt  # noqa: E402
from moregpu import MoreGPU  # noqa: E402

RESULTS = []


def check(ok, label):
    RESULTS.append((bool(ok), label))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}", flush=True)


def http(port, path, admin=None, body=None):
    """Raw request → (status, content-type, bytes)."""
    h = {"authorization": "Bearer " + admin} if admin else {}
    if body is not None: h["content-type"] = "application/json"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=h,
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=90) as r: return r.status, r.headers.get("content-type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("content-type"), e.read()


def start(root, hfport):
    port = pt.free_port(); cfg = os.path.join(root, "mg.json")
    env = dict(os.environ, PORT=str(port), MOREGPU_CONFIG=cfg, MOREGPU_BIND="127.0.0.1", MOREGPU_INSECURE="1",
               MOREGPU_HF_BASE=f"http://127.0.0.1:{hfport}")
    pt.PROCS.append(subprocess.Popen(
        ["deno", "run", "--allow-net", "--allow-env", "--allow-read", "--allow-write", "apps/coordinator/server.ts"],
        cwd=REPO, env=env, stdout=open(os.path.join(root, "coord.log"), "w"), stderr=subprocess.STDOUT))
    for _ in range(80):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
        except Exception: time.sleep(0.5)
    conf = json.load(open(cfg)); procs = {}
    for n in ("w1", "w2"):
        procs[n] = subprocess.Popen(
            [sys.executable, "apps/worker/worker_torch.py", "--server", f"ws://127.0.0.1:{port}/ws",
             "--token", conf["joinToken"], "--name", n, "--cpu"], cwd=REPO,
            env=dict(os.environ, MOREGPU_PREFIX_CACHE="4", MOREGPU_MAX_RESIDENT_MODELS="4"),
            stdout=open(os.path.join(root, f"{n}.log"), "w"), stderr=subprocess.STDOUT)
        pt.PROCS.append(procs[n])
    for _ in range(120):
        w = pt.api(port, "/workers", admin=conf["adminToken"])
        if isinstance(w, list) and len(w) == 2: break
        time.sleep(0.5)
    return port, conf["adminToken"], procs, w


def main():
    root = tempfile.mkdtemp(prefix="moregpu-modal-")
    try:
        names = {t: f(root) for t, f in (("stt", fx.tiny_whisper), ("tts", fx.tiny_vits), ("vjepa", fx.tiny_vjepa2), ("lewm", fx.tiny_lewm))}
        pt.gen_models(root)
        golden = mo.ModalHost("cpu", max_models=8)
        for k, m in names.items():
            golden.load({"id": k, "model": m, "task": k if k in ("stt", "tts") else "world"}, os.path.join(root, m), True)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (pt.RangeHandler,), {"root": root}))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        port, admin, procs, workers = start(root, httpd.server_address[1])
        by_name = {w["id"]: next((n for n in procs if n in (w.get("name") or w["id"])), None) for w in workers}
        post = lambda path, body: pt.api(port, path, "POST", body, admin=admin)
        ids = lambda: {m["id"] for m in json.loads(http(port, "/v1/models", admin)[2])["data"]}
        sdk = MoreGPU(f"http://127.0.0.1:{port}", admin)

        print("\n== speech ==")
        check(all((w.get("memMB") or 0) > 0 for w in workers), "workers report free memory")
        check(http(port, "/v1/models")[0] == 401, "/v1 refuses a request without the admin token")
        check(post("/model/load", {"model": names["tts"], "task": "music"}).get("httperror") == 400, "unknown task → 400")
        w1 = workers[0]["id"]
        for k in ("tts", "stt"):
            r = post("/model/load", {"model": names[k], "id": k, "task": k, "push": True, "worker": w1})
            check(r.get("ok") and r.get("task") == k, f"{k}: loaded download-free ({r if not r.get('ok') else r['worker']})")
        st, ct, wav = http(port, "/v1/audio/speech", admin, {"input": "hello pool", "seed": 3})
        want = base64.b64decode(golden.dispatch("tts", {"id": "tts", "text": "hello pool", "seed": 3})["audio"])
        check(st == 200 and ct == "audio/wav" and wav == want, "speech: WAV is byte-identical to running the model directly")
        check(http(port, "/v1/audio/speech", admin, {"input": "hello pool", "seed": 3, "response_format": "pcm"})[2] == want[44:], "speech: pcm is the same samples without the header")
        st, _, body = http(port, "/v1/audio/speech", admin, {"input": "x", "response_format": "mp3"})
        check(st == 400 and "error" in json.loads(body), "speech: mp3 is refused, not silently substituted")
        want = golden.dispatch("stt", {"id": "stt", "audio": base64.b64encode(wav).decode()})
        got = sdk.transcribe(wav, verbose=True)
        check(got["text"] == want["text"] and abs(got["duration"] - want["duration_s"]) < 1e-3, "transcription == running the model directly")
        pieces = []; streamed = sdk.transcribe(wav, on_text=pieces.append)["text"]
        check(streamed == want["text"] and want["text"].startswith("".join(pieces)), f"streamed transcription ({len(pieces)} pieces) ends in the same text")
        check(sdk.speech("hello pool", seed=3) == wav, "SDK speech() returns the same WAV")
        try: sdk.transcribe(b"not audio"); check(False, "bad audio is an error")
        except urllib.error.HTTPError as e: check(e.code == 502 and "error" in json.loads(e.read()), "bad audio is a clean error, worker stays up")
        check(post("/model/generate", {"id": "tts", "input_ids": [1]}).get("httperror") == 400, "text endpoint refuses a speech model")

        print("\n== world models ==")
        for k in ("vjepa", "lewm"):
            r = post("/model/load", {"model": names[k], "id": k, "task": "world", "push": True, "worker": w1})
            check(r.get("ok"), f"{k}: loaded download-free ({r if not r.get('ok') else r['worker']})")
        rng = np.random.default_rng(0)
        def clip(t, s): return {"frames": base64.b64encode(rng.integers(0, 256, (t, s, s, 3), dtype=np.uint8).tobytes()).decode(), "shape": [t, s, s, 3]}
        v, l, goal = clip(8, 32), clip(3, 28), clip(1, 28)
        one = {"frames": base64.b64encode(base64.b64decode(l["frames"])[:28 * 28 * 3]).decode(), "shape": [1, 28, 28, 3]}
        acts = rng.normal(size=(2, 4)).tolist()
        close = lambda a, b: np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=1e-5)
        for mid, op, p, key in (("vjepa", "encode", v, "embedding"), ("vjepa", "surprise", {**v, "context_frames": 4}, "surprise"),
                                ("lewm", "encode", l, "embedding"), ("lewm", "surprise", {**l, "actions": acts}, "surprise"),
                                ("lewm", "rollout", {**one, "actions": acts, "goal": goal}, "goal_distance"),
                                ("lewm", "plan", {**one, "goal": goal, "horizon": 3, "samples": 32, "iterations": 3, "seed": 1}, "cost")):
            r = sdk.world(op, id=mid, **p); g = golden.dispatch(op, {**p, "id": mid})
            a, b = r[key], g[key]
            if isinstance(a, str): a, b = (np.frombuffer(base64.b64decode(x), "<f4") for x in (a, b))
            check(close(a, b), f"{mid} {op}: {key} == running the model directly")
        check(post("/model/world/rollout", {**v, "id": "vjepa", "actions": acts}).get("httperror") == 502, "V-JEPA 2 encoder refuses action rollouts instead of inventing them")

        print("\n== eviction ==")
        post("/model/load", {"model": "tiny-gpt2", "id": "fifth", "push": True, "worker": w1})
        check(len(ids()) == 4 and "fifth" in ids(), f"cap 4: the 5th model evicts one and the coordinator knows ({sorted(ids())})")
        for m in ids(): post("/model/unload", {"id": m})
        check(ids() == set(), "unload frees every model")

        print("\n== replicas, prefix routing, failover ==")
        _, _, g_dec = pt.golden(root, "tiny-llama")
        r = post("/model/load", {"model": "tiny-llama", "id": "ll", "replicas": 3})
        check(r.get("httperror") == 409, "more replicas than workers → 409")
        r = post("/model/load", {"model": "tiny-llama", "id": "ll", "replicas": 2, "push": True})
        check(len(r.get("workers", [])) == 2, "2 replicas on 2 workers")
        check(post("/model/load", {"model": "tiny-gpt2", "id": "ll"}).get("httperror") == 409, "an id cannot be rebound to a different model")
        gen = lambda p, n=pt.NNEW: post("/model/generate", {"id": "ll", "input_ids": p, "max_new_tokens": n})
        check(gen(pt.INPUT_IDS).get("tokens") == g_dec, "generate == golden")
        base = [int(x) for x in rng.integers(1, 256, 32)]
        first = gen(base); again = [gen(base + [i]) for i in range(1, 4)]
        check({a["worker"] for a in again} == {first["worker"]}, "prompts sharing a prefix go to the replica that holds it")
        check(all(a.get("prefix_reused", 0) >= 32 for a in again), f"…and the prefix is reused ({[a.get('prefix_reused') for a in again]} tokens)")
        import torch
        from transformers import AutoModelForCausalLM
        ref = AutoModelForCausalLM.from_pretrained(os.path.join(root, "tiny-llama"), dtype=torch.float32).eval()
        ok = all(a["tokens"] == ref.generate(torch.tensor([base + [i]]), max_new_tokens=pt.NNEW, do_sample=False)[0, 33:].tolist() for i, a in enumerate(again, 1))
        check(ok, "…with output identical to an uncached run")
        with ThreadPoolExecutor(8) as ex:
            many = list(ex.map(lambda i: gen([int(x) for x in np.random.default_rng(i).integers(1, 256, 24)], 16), range(16)))
        check(len({m.get("worker") for m in many}) == 2, "unrelated concurrent prompts use both replicas")
        metrics = http(port, "/metrics", admin)[2].decode()
        check('moregpu_serve_requests{task="tts",outcome="ok"}' in metrics and "moregpu_prefix_tokens_reused" in metrics, "metrics expose per-task requests and prefix reuse")

        r = post("/model/shard", {"model": "tiny-llama", "id": "sh", "push": True, "placement": "memory"})
        layers = sum(s["end"] - s["start"] for s in r.get("stages", []))
        f = post("/model/shard_forward", {"id": "sh", "input_ids": pt.INPUT_IDS})
        check(layers == 4 and f.get("argmax") == pt.golden(root, "tiny-llama")[0], f"placement:memory shard covers all layers, forward == golden ({r if not layers else layers})")
        post("/model/shard_unload", {"id": "sh"})

        # freeze the replica that holds the prefix, so a request is truly in flight on it, then kill it
        gen(base + [7]); dead = gen(base + [8])["worker"]; victim = procs[by_name[dead]]
        victim.send_signal(signal.SIGSTOP)
        with ThreadPoolExecutor(1) as ex:
            inflight = ex.submit(gen, base + [9]); time.sleep(1); stuck = not inflight.done()
            victim.kill(); moved = inflight.result()
        check(stuck and moved.get("worker") not in (None, dead), "a request in flight on a killed replica finishes on the other")
        after = [gen(base + [9]) for _ in range(3)]
        check(all(a.get("tokens") and a["worker"] != dead for a in after), f"killing a replica: requests continue on the other ({[a.get('worker') or a for a in after]})")
        check(len(pt.api(port, "/model/status?id=ll", admin=admin)["workers"]) == 1, "status shows one replica left")
    finally:
        for p in pt.PROCS:
            try: p.terminate()
            except Exception: pass
        if any(not ok for ok, _ in RESULTS) or sys.exc_info()[0]:
            for n in ("coord", "w1", "w2"):
                try: print(f"--- {n}.log (tail)\n" + "".join(open(os.path.join(root, n + ".log")).readlines()[-15:]))
                except OSError: pass
        shutil.rmtree(root, ignore_errors=True)
    bad = [l for ok, l in RESULTS if not ok]
    print(f"\nRESULT: {len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed")
    for l in bad: print("  FAILED:", l)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
