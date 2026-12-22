#!/usr/bin/env python3
"""
modal_live.py — REAL speech and world-model checkpoints against a RUNNING pool (local, k8s pods, a cloud GPU…).

  MOREGPU_BASE=http://127.0.0.1:8787 MOREGPU_ADMIN_TOKEN=… python3 tests/live/modal_live.py [--push] [--skip vjepa] [--json out.json]

Downloads about 1.8 GB in total (--skip vjepa: about 0.4 GB), so it is not part of CI. It checks that answers MEAN
something, not only that shapes line up:
  speech   a sentence is synthesised (MMS-TTS) and transcribed back (Whisper) — word error rate ≤ 25 %
  lewm     planning toward a goal frame costs less than doing nothing, and beats random actions
  vjepa    a clip whose future is swapped for unrelated video is more surprising than the real future
It needs one worker with MOREGPU_MAX_RESIDENT_MODELS ≥ 2; each model is unloaded when its section ends.

facebook/mms-tts-eng is CC-BY-NC-4.0 (non-commercial). It is used here only as a test fixture.
"""
import argparse, base64, io, json, os, re, statistics, sys, time, wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "clients", "python"))
from moregpu import MoreGPU  # noqa: E402

SENTENCE = "The quick brown fox jumps over the lazy dog while the children watch from the window."
RESULTS, REPORT = [], {}


def check(ok, label):
    RESULTS.append((bool(ok), label))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}", flush=True)


def words(s): return re.sub(r"[^a-z ]", "", s.lower()).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(h, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1] / max(1, len(r))


def timed(fn, n=3):
    """Median wall-clock seconds over n calls after one warm-up call, and the last result."""
    fn(); ts = []
    for _ in range(n):
        t = time.time(); out = fn(); ts.append(time.time() - t)
    return statistics.median(ts), out


def clip(frames): return {"frames": base64.b64encode(np.asarray(frames, dtype=np.uint8).tobytes()).decode(), "shape": list(np.shape(frames))}


def moving_square(t, size, x0, y0, dx, dy, side, fg, bg):
    out = np.empty((t, size, size, 3), np.uint8); out[:] = bg
    for i in range(t):
        x, y = int(x0 + dx * i), int(y0 + dy * i)
        out[i, max(0, y):y + side, max(0, x):x + side] = fg
    return out


def load(pool, name, model, task, push):
    t = time.time(); r = pool.model_load(model, id=name, task=task, push=push)
    REPORT[f"{name}_load_s"] = round(time.time() - t, 1)
    print(f"\n== {model} on {r['worker']} · {r.get('n_params', 0) / 1e6:.0f}M params · loaded in {REPORT[f'{name}_load_s']} s ==", flush=True)


def speech(pool, push):
    load(pool, "tts", "facebook/mms-tts-eng", "tts", push)
    load(pool, "stt", "openai/whisper-tiny.en", "stt", push)
    s_tts, wav = timed(lambda: pool.speech(SENTENCE, id="tts"))
    with wave.open(io.BytesIO(wav)) as w: dur = w.getnframes() / w.getframerate()
    s_stt, got = timed(lambda: pool.transcribe(wav, id="stt"))
    err = wer(SENTENCE, got["text"])
    REPORT.update(audio_s=round(dur, 2), tts_s=round(s_tts, 3), stt_s=round(s_stt, 3), wer=round(err, 3),
                  tts_x_realtime=round(dur / s_tts, 1), stt_x_realtime=round(dur / s_stt, 1))
    check(2 < dur < 15, f"synthesised {dur:.1f} s of speech in {s_tts * 1000:.0f} ms")
    check(err <= 0.25, f"round trip word error rate {err:.0%} in {s_stt * 1000:.0f} ms: {got['text'].strip()!r}")
    long = io.BytesIO()
    with wave.open(io.BytesIO(wav)) as r, wave.open(long, "wb") as w:
        w.setparams(r.getparams()); pcm = r.readframes(r.getnframes()); n = int(40 // dur) + 1
        for _ in range(n): w.writeframes(pcm)
    err = wer(" ".join([SENTENCE] * n), pool.transcribe(long.getvalue(), id="stt")["text"])
    check(err <= 0.35, f"{n * dur:.0f} s recording (over Whisper's 30 s window) word error rate {err:.0%}")
    pool.model_unload("tts"); pool.model_unload("stt")


def lewm(pool, push):
    load(pool, "lewm", "quentinll/lewm-pusht", "world", push)
    # the T-block scene's rough layout is enough: start and goal differ by where the blob sits
    start = clip(moving_square(1, 224, 40, 40, 0, 0, 30, (60, 90, 200), (245, 245, 245)))
    goal = clip(moving_square(1, 224, 130, 130, 0, 0, 30, (60, 90, 200), (245, 245, 245)))
    s, p = timed(lambda: pool.world("plan", id="lewm", **start, goal=goal, horizon=5, samples=128, iterations=5, seed=0))
    rng = np.random.default_rng(0); dim = len(p["actions"][0])
    rand = [pool.world("rollout", id="lewm", **start, goal=goal, actions=rng.normal(size=(5, dim)).tolist())["goal_distance"] for _ in range(16)]
    REPORT.update(plan_s=round(s, 3), plan_cost=p["cost"], plan_baseline=p["baseline_cost"], plan_random_median=statistics.median(rand))
    check(p["cost"] < p["baseline_cost"], f"planned cost {p['cost']:.3f} < do-nothing cost {p['baseline_cost']:.3f} (128 samples × 5 iterations in {s * 1000:.0f} ms)")
    check(p["cost"] < min(rand), f"…and below all 16 random action sequences (best {min(rand):.3f})")
    pool.model_unload("lewm")


def vjepa(pool, push):
    load(pool, "vjepa", "facebook/vjepa2-vitl-fpc64-256", "world", push)
    real = moving_square(16, 256, 20, 100, 10, 0, 40, (220, 40, 40), (30, 90, 30))
    # same context, unrelated future: a different scene moving another way
    other = moving_square(16, 256, 200, 10, -8, 12, 70, (240, 240, 60), (120, 20, 130))
    swapped = np.concatenate([real[:8], other[8:]])
    s, a = timed(lambda: pool.world("surprise", id="vjepa", **clip(real), context_frames=8), n=2)
    b = pool.world("surprise", id="vjepa", **clip(swapped), context_frames=8)
    REPORT.update(vjepa_surprise_s=round(s, 3), surprise_real=a["surprise"], surprise_swapped=b["surprise"])
    check(b["surprise"] > a["surprise"], f"surprise: real future {a['surprise']:.3f} < swapped future {b['surprise']:.3f} ({s * 1000:.0f} ms)")
    pool.model_unload("vjepa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true", help="stream weights through the coordinator (workers need no hub access)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["speech", "lewm", "vjepa"])
    ap.add_argument("--json", help="write the measurements here")
    a = ap.parse_args()
    pool = MoreGPU(os.environ["MOREGPU_BASE"], os.environ["MOREGPU_ADMIN_TOKEN"], timeout=900)
    REPORT["workers"] = [{"label": w["label"], "memMB": w.get("memMB")} for w in pool.workers()]
    for name, fn in (("speech", speech), ("lewm", lewm), ("vjepa", vjepa)):
        if name in a.skip: continue
        try: fn(pool, a.push)
        except Exception as e:
            detail = e.read().decode()[:400] if hasattr(e, "read") else ""
            check(False, f"{name}: {type(e).__name__}: {e} {detail}")
    bad = sum(not ok for ok, _ in RESULTS)
    REPORT["passed"], REPORT["total"] = len(RESULTS) - bad, len(RESULTS)
    print("\nREPORT " + json.dumps(REPORT)); print(f"RESULT: {len(RESULTS) - bad}/{len(RESULTS)} checks passed")
    if a.json: json.dump(REPORT, open(a.json, "w"), indent=2)
    return 1 if bad or not RESULTS else 0


if __name__ == "__main__":
    sys.exit(main())
