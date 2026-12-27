# Speech and world models

The native torch worker (`apps/worker/worker_torch.py`) can hold speech and world models resident next to text models.
Load one with a `task`, then call it. Everything travels through the same sealed worker connection as text serving.

| Task | Models | What you can ask |
|---|---|---|
| `stt` | Whisper and other transformers speech models (seq2seq or CTC) | transcribe, translate to English |
| `tts` | VITS family: MMS-TTS (1,100+ languages) and compatible checkpoints | synthesise speech |
| `world` | [V-JEPA 2](https://github.com/facebookresearch/vjepa2) encoders | `encode`, `surprise` |
| `world` | [LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM) | `encode`, `surprise`, `rollout`, `plan` |

Tested with real weights: `openai/whisper-tiny.en`, `facebook/mms-tts-eng`, `quentinll/lewm-pusht`,
`facebook/vjepa2-vitl-fpc64-256`. Other checkpoints of these families should load, but were not run.

> **Licences.** Models carry their own. `facebook/mms-tts-*` is CC-BY-NC-4.0: **not for commercial use**.

The worker needs `modalities.py` beside `worker_torch.py` (a repository checkout has both). V-JEPA 2 also needs `torchvision`.
A worker says what it can do at `GET /workers` (`caps`), and a load is only placed on one that has the task.

## Loading

```bash
curl -X POST "$MOREGPU_BASE/model/load" -H "authorization: Bearer $MOREGPU_ADMIN_TOKEN" -H 'content-type: application/json' \
  -d '{"model":"openai/whisper-tiny.en","id":"stt","task":"stt","push":true}'
```

`push:true` streams the weights through the coordinator, so the worker never contacts the hub. `replicas:N` puts a copy on N
workers. `id` is the name you use afterwards; leave it out of a call when only one model of that task is loaded.

## Speech

The endpoints follow OpenAI's audio API. Existing clients work with `base_url="$MOREGPU_BASE/v1"` and the admin token as key.

```python
pool.model_load("facebook/mms-tts-eng", id="tts", task="tts")
pool.model_load("openai/whisper-tiny.en", id="stt", task="stt")
wav = pool.speech("Hello from the pool.")
pool.transcribe(wav)["text"]
```

| Endpoint | Accepts | Returns |
|---|---|---|
| `POST /v1/audio/transcriptions`, `/translations` | multipart `file` (WAV), `model`, `language`, `response_format` | `json`, `text`, `verbose_json` |
| `POST /v1/audio/speech` | `{input, model, speed, seed, response_format}` | `wav` (default) or `pcm` |
| `GET /v1/models` | | loaded models, their task and replica count |

Differences from OpenAI: audio in is **WAV only**; audio out defaults to WAV, and asking for `mp3` is an error, because there is
no encoder; there is no `voice` choice; speech is returned whole, not streamed. Long recordings are cut near quiet points into windows the model can take.

With the form field `stream=true` a transcription arrives as server-sent events, `transcript.text.delta` while the model works and
`transcript.text.done` with the whole text at the end (SDK: `pool.transcribe(wav, on_text=print)`). The recording itself is still sent
in one piece first. CTC models such as wav2vec 2.0 report once per window of audio, Whisper word by word.

## World models

A clip is raw 8-bit RGB: `{"frames": base64(bytes), "shape": [T, H, W, 3]}`.

| Call | Question it answers |
|---|---|
| `POST /model/world/encode` | What is in this clip, as one vector? (`return_latents` for the full grid) |
| `POST /model/world/surprise` | How far is what happened from what the model predicted? V-JEPA 2 takes `context_frames`; LeWM takes the `actions` between frames |
| `POST /model/world/rollout` | If I take these `actions`, where do I end up, and how far from `goal`? |
| `POST /model/world/plan` | Which actions bring me closest to `goal`? (cross-entropy method: `horizon`, `samples`, `iterations`) |

```python
plan = pool.world("plan", id="lewm", frames=now, shape=[1, 224, 224, 3], goal={"frames": goal, "shape": [1, 224, 224, 3]},
                  horizon=5, samples=128, iterations=5, seed=0)
plan["actions"], plan["cost"], plan["baseline_cost"]   # baseline = the cost of doing nothing
```

- **Surprise is relative.** Compare clips scored by the same model with the same settings; the number has no unit.
- **Actions are in the model's normalised units**, `action_dim` wide (returned by the load). For `lewm-pusht` one action packs five
  environment steps. Undo the training normalisation before sending actions to a robot.
- V-JEPA 2 encoders predict video but take no actions, so `rollout` and `plan` refuse them. The action-conditioned V-JEPA 2-AC
  is on the [plan](PLAN.md).

## Measured

Median of a few calls after one warm-up, through the whole pool (client, coordinator, sealed connection, worker), December 2026.
T4: an AWS `g4dn.xlarge` whose two worker pods share the GPU. CPU: a 4-core cloud container.

| | Tesla T4 | CPU |
|---|---|---|
| Synthesise 5.8 s of speech (MMS-TTS) | 0.17 s | 2.0 s |
| Transcribe it (Whisper tiny.en) | 0.21 s | 0.66 s |
| LeWM plan, 128 samples × 5 iterations | 0.31 s | 1.5 s |
| V-JEPA 2 ViT-L surprise, 16 frames | 1.5 s | 16 s |

LeWM planning cost and V-JEPA 2 surprise agree between the two to at least five decimals.

## Routing between replicas

With several replicas the coordinator sends each request where `overlap_weight × blocks still to compute + requests in flight` is
lowest: the shape of [Dynamo's KV-aware router](https://docs.nvidia.com/dynamo/v1.1.1/components/router/routing-concepts). If a
worker dies or has evicted the model, the request moves to another replica.

`MOREGPU_PREFIX_CACHE=N` on a worker keeps the attention state of the last N prompts, so a prompt that starts the same way skips
that part. It is off by default because it uses GPU memory. `MOREGPU_PREFIX_CACHE_CPU=M` moves up to M older ones to main memory
instead of dropping them. In fp32 the output is identical with it on or off; that is tested.

| Setting | Where | Default |
|---|---|---|
| `MOREGPU_MAX_RESIDENT_MODELS` | worker | 2, across all tasks; the oldest is evicted |
| `MOREGPU_PREFIX_CACHE` | worker | 0 (off) |
| `MOREGPU_PREFIX_CACHE_CPU` | worker | 0 (off); needs the one above |
| `MOREGPU_ROUTE_OVERLAP_WEIGHT` | coordinator | 1; 0 routes on load alone |
| `MOREGPU_MAX_AUDIO_BYTES` | coordinator | 256 MiB |

For a model split across machines, `POST /model/shard {"placement":"memory"}` gives each worker layers in proportion to its free
memory instead of an even split.
