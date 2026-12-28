"""Speech and world-model runtimes for the native torch worker: STT, TTS, V-JEPA 2 and LeWorldModel.

worker_torch.py owns the socket, sealing and the single compute thread; this module only turns a decrypted payload into
a result dict, so it can be tested without a pool. Audio travels as WAV, video as raw uint8 RGB [T,H,W,3], both base64.

  stt    any transformers speech-seq2seq (Whisper, Moonshine) or CTC (wav2vec2) checkpoint
  tts    the VITS family (MMS-TTS, VITS-LJS)
  infer  any other Transformers architecture: classifiers, embeddings, translation, vision, detection, image+text…
  world  V-JEPA 2: encode, surprise.  LeWorldModel (action-conditioned JEPA): encode, surprise, rollout, plan
"""
from __future__ import annotations
import base64, contextlib, io, json, math, os, struct, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TASKS = ("stt", "tts", "world", "infer")
MAX_AUDIO_S = float(os.environ.get("MOREGPU_MAX_AUDIO_S", "3600"))
MAX_TTS_CHARS = int(os.environ.get("MOREGPU_MAX_TTS_CHARS", "4096"))
MAX_INFER_ITEMS = int(os.environ.get("MOREGPU_MAX_INFER_ITEMS", "256"))
MAX_IMAGE_PIXELS = int(os.environ.get("MOREGPU_MAX_IMAGE_PIXELS", str(50_000_000)))
MAX_VIDEO_BYTES = int(os.environ.get("MOREGPU_MAX_VIDEO_BYTES", str(256 << 20)))
MAX_PLAN_STEPS = int(os.environ.get("MOREGPU_MAX_PLAN_STEPS", "2000000"))  # samples * horizon * iterations
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _b64(a) -> str:
    if torch.is_tensor(a): a = a.detach().to("cpu", torch.float32).numpy()
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


# ---- audio ----------------------------------------------------------------------------------------
def decode_wav(raw: bytes) -> tuple[np.ndarray, int]:
    """WAV bytes → (mono float32, sample rate). 8/16/24/32-bit PCM and 32/64-bit float, any channel count."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("audio must be a WAV file (convert first, e.g. `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`)")
    fmt = data = None
    pos = 12
    while pos + 8 <= len(raw):
        tag, size = raw[pos:pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + size]  # a streamed WAV may declare 0xFFFFFFFF; the slice clamps it
        if tag == b"fmt ": fmt = body
        elif tag == b"data": data = body; break
        pos += 8 + size + (size & 1)
    if fmt is None or len(fmt) < 16 or data is None:
        raise ValueError("malformed WAV: missing fmt or data chunk")
    code, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", fmt)
    if code == 0xFFFE and len(fmt) >= 26: code = struct.unpack_from("<H", fmt, 24)[0]  # WAVE_FORMAT_EXTENSIBLE
    if ch < 1 or not 1000 <= sr <= 384_000: raise ValueError(f"unsupported WAV: {ch} channels at {sr} Hz")
    width = bits // 8
    if width: data = data[: len(data) - len(data) % (width * ch)]
    if code == 3 and bits in (32, 64): x = np.frombuffer(data, f"<f{width}").astype("f4")
    elif code == 1 and bits == 8: x = (np.frombuffer(data, "u1").astype("f4") - 128) / 128
    elif code == 1 and bits == 16: x = np.frombuffer(data, "<i2").astype("f4") / 32768
    elif code == 1 and bits == 24:
        b = np.frombuffer(data, "u1").reshape(-1, 3).astype("i4")
        x = (((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8) / 8388608).astype("f4")
    elif code == 1 and bits == 32: x = (np.frombuffer(data, "<i4") / 2147483648).astype("f4")
    else: raise ValueError(f"unsupported WAV encoding (format {code}, {bits}-bit); use PCM or float")
    x = x.reshape(-1, ch).mean(1) if ch > 1 else x
    if not np.isfinite(x).all(): raise ValueError("WAV contains non-finite samples")
    return np.ascontiguousarray(x, "f4"), sr


def encode_wav(x: np.ndarray, sr: int, fmt: str = "i2") -> bytes:
    """Mono float → WAV: 16-bit PCM (clipped), or lossless 32-bit float with fmt='f4'."""
    x = np.asarray(x, "f4").reshape(-1)
    data = x.astype("<f4").tobytes() if fmt == "f4" else np.round(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    width, code = (4, 3) if fmt == "f4" else (2, 1)
    head = struct.pack("<HHIIHH", code, 1, sr, sr * width, width, width * 8)
    body = b"WAVEfmt " + struct.pack("<I", 16) + head + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Band-limited resampling in the frequency domain (exact below the lower Nyquist; no extra dependency)."""
    if src == dst or len(x) == 0: return x
    n = max(1, round(len(x) * dst / src))
    spec = np.fft.rfft(x)
    out = np.zeros(n // 2 + 1, spec.dtype)
    k = min(len(spec), len(out)); out[:k] = spec[:k]
    return (np.fft.irfft(out, n) * (n / len(x))).astype("f4")


def split_audio(x: np.ndarray, sr: int, window_s: float, search_s: float = 5.0) -> list[tuple[int, int]]:
    """Cut long audio into windows ≤ window_s, each cut placed at the quietest 100 ms of the last `search_s`."""
    win, look, hop = int(window_s * sr), int(search_s * sr), max(1, sr // 10)
    out, start = [], 0
    while len(x) - start > win:
        tail = x[start + win - look:start + win]
        frames = tail[: len(tail) // hop * hop].reshape(-1, hop)
        cut = start + win - look + int(np.argmin((frames ** 2).mean(1))) * hop + hop // 2
        out.append((start, cut)); start = cut
    out.append((start, len(x)))
    return out


# ---- LeWorldModel ---------------------------------------------------------------------------------
# Inference-only port of LeWM (Maes et al., arXiv:2603.19312; reference code in stable-worldmodel, MIT licence) with
# matching parameter names, so published `weights.pt` files load strictly. Ported rather than imported because the
# checkpoint config names Python classes to instantiate, which a worker must not do with a downloaded file, and
# because the reference package pulls in training/simulation dependencies.
def _mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.GELU(), nn.Linear(h, o))


class _Net(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net(x)


class _ViTLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.attention = nn.ModuleDict({
            "attention": nn.ModuleDict({k: nn.Linear(d, d) for k in ("query", "key", "value")}),
            "output": nn.ModuleDict({"dense": nn.Linear(d, d)})})
        self.intermediate = nn.ModuleDict({"dense": nn.Linear(d, 4 * d)})
        self.output = nn.ModuleDict({"dense": nn.Linear(4 * d, d)})
        self.layernorm_before = nn.LayerNorm(d, eps=1e-12)
        self.layernorm_after = nn.LayerNorm(d, eps=1e-12)

    def forward(self, x):
        b, n, d = x.shape; h = self.layernorm_before(x); a = self.attention["attention"]
        q, k, v = (a[t](h).view(b, n, self.heads, -1).transpose(1, 2) for t in ("query", "key", "value"))
        x = x + self.attention["output"]["dense"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.output["dense"](F.gelu(self.intermediate["dense"](self.layernorm_after(x))))


class _ViT(nn.Module):
    SIZES = {"tiny": (192, 12, 3), "small": (384, 12, 6), "base": (768, 12, 12), "large": (1024, 24, 16)}

    def __init__(self, size, patch, image):
        super().__init__()
        d, depth, heads = self.SIZES[size]
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, (image // patch) ** 2 + 1, d))
        self.embeddings.patch_embeddings = nn.ModuleDict({"projection": nn.Conv2d(3, d, patch, patch)})
        self.encoder = nn.ModuleDict({"layer": nn.ModuleList(_ViTLayer(d, heads) for _ in range(depth))})
        self.layernorm = nn.LayerNorm(d, eps=1e-12)

    def forward(self, px):
        x = self.embeddings.patch_embeddings["projection"](px).flatten(2).transpose(1, 2)
        x = torch.cat([self.embeddings.cls_token.expand(len(x), -1, -1), x], 1) + self.embeddings.position_embeddings
        for layer in self.encoder["layer"]: x = layer(x)
        return self.layernorm(x)[:, 0]


class _Attn(nn.Module):
    def __init__(self, d, heads, dim_head):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.to_qkv = nn.Linear(d, heads * dim_head * 3, bias=False)
        self.to_out = nn.Identity() if heads == 1 and dim_head == d else nn.Sequential(nn.Linear(heads * dim_head, d))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (y.view(b, t, self.heads, -1).transpose(1, 2) for y in self.to_qkv(self.norm(x)).chunk(3, -1))
        return self.to_out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, -1))


class _CondBlock(nn.Module):
    def __init__(self, d, heads, dim_head, mlp):
        super().__init__()
        self.attn = _Attn(d, heads, dim_head)
        # indices 0/1/4 as in the reference, whose 2/3/5 (GELU, Dropout, Dropout) carry no parameters
        self.mlp = _Net(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, mlp), nn.GELU(), nn.Identity(), nn.Linear(mlp, d)))
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def forward(self, x, c):
        s1, k1, g1, s2, k2, g2 = self.adaLN_modulation(c).chunk(6, -1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + k1) + s1)
        return x + g2 * self.mlp(self.norm2(x) * (1 + k2) + s2)


class _Transformer(nn.Module):
    def __init__(self, i, d, o, depth, heads, dim_head, mlp):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.layers = nn.ModuleList(_CondBlock(d, heads, dim_head, mlp) for _ in range(depth))
        self.input_proj = nn.Linear(i, d) if i != d else nn.Identity()
        self.cond_proj = nn.Linear(i, d) if i != d else nn.Identity()
        self.output_proj = nn.Linear(d, o) if d != o else nn.Identity()

    def forward(self, x, c):
        x, c = self.input_proj(x), self.cond_proj(c)
        for layer in self.layers: x = layer(x, c)
        return self.output_proj(self.norm(x))


class _Predictor(nn.Module):
    def __init__(self, c):
        super().__init__()
        i, o = c["input_dim"], c.get("output_dim") or c["input_dim"]
        self.pos_embedding = nn.Parameter(torch.zeros(1, c["num_frames"], i))
        self.transformer = _Transformer(i, c["hidden_dim"], o, c["depth"], c["heads"], c.get("dim_head", 64), c["mlp_dim"])

    def forward(self, x, c): return self.transformer(x + self.pos_embedding[:, : x.shape[1]], c)


class _ActionEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        i, s, e, k = c.get("input_dim", 10), c.get("smoothed_dim", 10), c.get("emb_dim", 10), c.get("mlp_scale", 4)
        self.patch_embed = nn.Conv1d(i, s, 1)
        self.embed = nn.Sequential(nn.Linear(s, k * e), nn.SiLU(), nn.Linear(k * e, e))

    def forward(self, a): return self.embed(self.patch_embed(a.transpose(1, 2)).transpose(1, 2))


class LeWM(nn.Module):
    """Frame + action → next-frame embedding. `history` past frames condition each prediction."""

    def __init__(self, cfg: dict):
        super().__init__()
        e, p = cfg["encoder"], cfg["predictor"]
        self.image_size, self.history = int(e["image_size"]), int(p["num_frames"])
        self.action_dim = int(cfg["action_encoder"].get("input_dim", 10))
        self.encoder = _ViT(e["size"], int(e["patch_size"]), self.image_size)
        self.predictor = _Predictor(p)
        self.action_encoder = _ActionEncoder(cfg["action_encoder"])
        for name in ("projector", "pred_proj"):
            c = cfg.get(name)
            setattr(self, name, _Net(_mlp(c["input_dim"], c["hidden_dim"], c.get("output_dim") or c["input_dim"])) if c else nn.Identity())

    def encode(self, px): return self.projector(self.encoder(px))  # [T,3,H,W] → [T,D]

    def predict(self, emb, act):  # [B,T,D], [B,T,A] → next embedding after the last frame [B,D]
        return self.pred_proj(self.predictor(emb, act)[:, -1])

    def rollout(self, emb, actions):
        """emb [B,H,D] observed, actions [B,N,A] with N ≥ H (one per observed frame, then the future) → [B,N+1,D]."""
        h, act = emb.shape[1], self.action_encoder(actions)
        for t in range(h, actions.shape[1] + 1):
            lo = max(0, t - self.history)
            emb = torch.cat([emb, self.predict(emb[:, lo:t], act[:, lo:t])[:, None]], 1)
        return emb


def import_vits():
    """transformers 4.x decorates one VITS helper with torch.jit.script, which torch ≥ 2.16 removed. Scripting only made
    that helper faster, so stand in a no-op for the duration of the import."""
    missing = not hasattr(torch.jit, "script")
    if missing: torch.jit.script = lambda fn, *a, **k: fn
    try:
        from transformers import VitsModel
        return VitsModel
    finally:
        if missing: del torch.jit.script


# ---- host -----------------------------------------------------------------------------------------
class ModalHost:
    """Holds resident speech/world models. Every method must be called from the worker's single compute thread."""

    def __init__(self, device: str, max_models: int = 2):
        self.dev, self.max_models = device, max_models
        self.models: dict[str, dict] = {}  # id → {task, family, model, ...}, most-recently-used last

    # -- residency
    def unload(self, mid) -> bool: return self.models.pop(mid, None) is not None

    def load(self, cfg: dict, src: str | None = None, local: bool = False) -> dict:
        """Load cfg['model'] (or a staged directory `src`) for cfg['task']."""
        task, src, mid = cfg.get("task"), src or cfg["model"], cfg.get("id") or cfg["model"]
        if task not in TASKS: raise ValueError(f"unknown task {task!r}; expected one of {', '.join(TASKS)}")
        conf = self._config(src, local)
        self.unload(mid)
        evicted = []
        while len(self.models) >= self.max_models: evicted.append(next(iter(self.models))); self.unload(evicted[-1])
        if task == "infer" and cfg.get("arch"): conf = {**conf, "architectures": [cfg["arch"]]}
        entry = {"task": task, **getattr(self, f"_load_{task}")(src, conf, local, self._dtype(cfg))}
        entry["model"].to(self.dev).eval().requires_grad_(False)
        self.models[mid] = entry
        return {"ok": True, "id": mid, "task": task, "family": entry["family"], "device": self.dev, "ops": entry["ops"],
                "n_params": sum(p.numel() for p in entry["model"].parameters()),
                "dtype": {torch.float16: "f16", torch.bfloat16: "bf16"}.get(next((p.dtype for p in entry["model"].parameters() if p.is_floating_point()), None), "f32"), "evicted": evicted,
                **entry.get("info", {})}

    def _dtype(self, cfg) -> torch.dtype:
        want = str(cfg.get("dtype") or ("f16" if cfg.get("fp16") else "f32"))
        if want not in ("f32", "f16", "bf16"): raise ValueError(f"dtype {want!r} is not one of f32, f16, bf16")
        return torch.float32 if self.dev == "cpu" else {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[want]

    @staticmethod
    def _file(src, name, local):
        if local or os.path.isdir(src): return os.path.join(src, name)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(src, name)

    def _config(self, src, local) -> dict:
        try:
            with open(self._file(src, "config.json", local)) as f: return json.load(f)
        except OSError as e: raise ValueError(f"{src}: no readable config.json ({e})")

    def _load_stt(self, src, conf, local, dtype):
        from transformers import AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor
        from transformers.models.auto.modeling_auto import MODEL_FOR_CTC_MAPPING_NAMES as CTC
        from transformers.models.auto.modeling_auto import MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES as S2S
        kind = conf.get("model_type"); arch = (conf.get("architectures") or [""])[0]
        if kind not in CTC and kind not in S2S: raise ValueError(f"model_type {kind!r} is not a supported speech-to-text model")
        ctc = kind in CTC and (kind not in S2S or arch.endswith("CTC"))
        proc = AutoProcessor.from_pretrained(src, local_files_only=local)
        model = (AutoModelForCTC if ctc else AutoModelForSpeechSeq2Seq).from_pretrained(src, dtype=dtype, local_files_only=local)
        sr = int(proc.feature_extractor.sampling_rate)
        return {"family": kind, "ctc": ctc, "model": model, "proc": proc, "sr": sr, "ops": ["stt"], "info": {"sample_rate": sr}}

    def _load_tts(self, src, conf, local, dtype):
        from transformers import AutoTokenizer
        if conf.get("model_type") != "vits": raise ValueError(f"model_type {conf.get('model_type')!r} is not a supported text-to-speech model (VITS family only)")
        # fp32 always: the flow's spline inverse loses its discriminant in half precision, and these models are ~36M params
        model = import_vits().from_pretrained(src, dtype=torch.float32, local_files_only=local)
        sr = int(model.config.sampling_rate)
        return {"family": "vits", "model": model, "tok": AutoTokenizer.from_pretrained(src, local_files_only=local), "sr": sr,
                "ops": ["tts"], "info": {"sample_rate": sr}}

    def _load_infer(self, src, conf, local, dtype):
        """The architecture the checkpoint names, as long as Transformers itself ships it: code from the hub never runs."""
        import transformers
        arch = str((conf.get("architectures") or [""])[0])
        cls = getattr(transformers, arch, None) if arch.isidentifier() else None
        if not (isinstance(cls, type) and issubclass(cls, transformers.PreTrainedModel)):
            raise ValueError(f"architecture {arch!r} is not part of transformers {transformers.__version__}" + ("" if arch else " (config.json names none; pass {arch})"))
        model = cls.from_pretrained(src, dtype=dtype, local_files_only=local)
        proc = tok = None
        for kind in ("AutoProcessor", "AutoTokenizer", "AutoImageProcessor", "AutoFeatureExtractor"):
            try: p = getattr(transformers, kind).from_pretrained(src, local_files_only=local)
            except Exception: continue  # not every model has every kind (some have none: tensors in, tensors out)
            if proc is None: proc = p
            if tok is None: tok = getattr(p, "tokenizer", None) or (p if isinstance(p, transformers.PreTrainedTokenizerBase) else None)
            if tok is not None: break
        if tok is not None and tok.pad_token is None and tok.eos_token is not None: tok.pad_token = tok.eos_token
        return {"family": conf.get("model_type"), "model": model, "proc": proc, "tok": tok, "ops": ["infer"],
                "info": {"arch": arch, "processor": type(proc).__name__ if proc is not None else None,
                         "generates": bool(getattr(model, "can_generate", lambda: False)())}}

    def _load_world(self, src, conf, local, dtype):
        if str(conf.get("_target_", "")).endswith(".LeWM"):
            model = LeWM(conf)
            model.load_state_dict(torch.load(self._file(src, "weights.pt", local), map_location="cpu", weights_only=True))
            return {"family": "lewm", "model": model, "ops": ["encode", "surprise", "rollout", "plan"],
                    "info": {"action_dim": model.action_dim, "history": model.history, "image_size": model.image_size}}
        if conf.get("model_type") != "vjepa2": raise ValueError(f"model_type {conf.get('model_type')!r} is not a supported world model (V-JEPA 2 or LeWM)")
        try: import torchvision  # noqa: F401
        except ImportError: raise RuntimeError("V-JEPA 2 needs torchvision on this worker: pip install torchvision")
        from transformers import AutoVideoProcessor, VJEPA2Model
        model = VJEPA2Model.from_pretrained(src, dtype=dtype, local_files_only=local); c = model.config
        return {"family": "vjepa2", "model": model, "proc": AutoVideoProcessor.from_pretrained(src, local_files_only=local),
                "ops": ["encode", "surprise"], "info": {"frames_per_clip": c.frames_per_clip, "tubelet_size": c.tubelet_size}}

    # -- requests
    def dispatch(self, op: str, p: dict) -> dict:
        mid = p.get("id"); m = self.models.get(mid)
        if m is None: raise RuntimeError(f"model {mid} not loaded — POST /model/load with a task first")
        if op not in ("stt", "tts", "infer", "encode", "surprise", "rollout", "plan"): raise ValueError(f"unknown op {op}")
        if op not in m["ops"]:
            need = " (it needs an action-conditioned model such as LeWM)" if op in ("rollout", "plan") else ""
            raise ValueError(f"{mid} is a {m['task']}/{m['family']} model and cannot run {op}{need}; it supports {', '.join(m['ops'])}")
        self.models[mid] = self.models.pop(mid)  # LRU order
        t0 = time.perf_counter()
        with torch.no_grad(): r = getattr(self, "_" + op)(m, p)
        return {"ok": True, **r, "ms": (time.perf_counter() - t0) * 1000}

    def _stt(self, m, p):
        try: raw = base64.b64decode(p["audio"], validate=True)
        except (KeyError, TypeError, ValueError): raise ValueError("stt needs base64 WAV audio")
        x, sr = decode_wav(raw); dur = len(x) / sr
        if not len(x): raise ValueError("audio is empty")
        if dur > MAX_AUDIO_S: raise ValueError(f"audio is {dur:.0f}s, over the {MAX_AUDIO_S:.0f}s cap (MOREGPU_MAX_AUDIO_S)")
        x, sr = resample(x, sr, m["sr"]), m["sr"]
        model, proc, segs = m["model"], m["proc"], []
        dtype = next(model.parameters()).dtype
        for s, e in split_audio(x, sr, 30.0):
            chunk = x[s:e]
            if len(chunk) < 400: chunk = np.pad(chunk, (0, 400 - len(chunk)))  # one 25 ms analysis frame
            enc = proc(chunk, sampling_rate=sr, return_tensors="pt")
            enc = {k: v.to(self.dev, dtype if v.is_floating_point() else None) for k, v in enc.items()}
            if m["ctc"]: ids = model(**enc).logits.argmax(-1)
            else:
                kw = {"do_sample": False, "num_beams": 1}
                if p.get("language") and getattr(model.generation_config, "is_multilingual", False): kw["language"] = str(p["language"])
                if p.get("translate"): kw["task"] = "translate"
                if p.get("_partial"):
                    before = " ".join(s["text"] for s in segs if s["text"])
                    kw["streamer"] = p["_streamer"](lambda t: proc.batch_decode([t], skip_special_tokens=True)[0].strip(),
                                                    lambda t: p["_partial"](f"{before} {t}".strip()))
                ids = model.generate(**enc, **kw)
            text = proc.batch_decode(ids, **({} if m["ctc"] else {"skip_special_tokens": True}))[0].strip()
            segs.append({"start": round(s / sr, 3), "end": round(e / sr, 3), "text": text})
            if p.get("_partial"): p["_partial"](" ".join(s["text"] for s in segs if s["text"]))
        return {"text": " ".join(s["text"] for s in segs if s["text"]), "segments": segs, "duration_s": dur}

    @contextlib.contextmanager
    def _seeded(self, seed):
        """VITS samples from the global RNG; fork it so a seeded request never perturbs other work (e.g. training)."""
        with torch.random.fork_rng(devices=[0] if self.dev == "cuda" else []):
            torch.manual_seed(seed); yield

    def _tts(self, m, p):
        text = str(p.get("text") or "").strip()
        if not text: raise ValueError("tts needs non-empty text")
        if len(text) > MAX_TTS_CHARS: raise ValueError(f"text is {len(text)} characters, over the {MAX_TTS_CHARS} cap (MOREGPU_MAX_TTS_CHARS)")
        speed = float(p.get("speed") or 1.0)
        if not 0.25 <= speed <= 4: raise ValueError("speed must be between 0.25 and 4")
        if not any(c.isalnum() for c in text): raise ValueError("text has nothing to pronounce")
        enc = m["tok"](text, return_tensors="pt").to(self.dev)
        if enc["input_ids"].shape[1] == 0: raise ValueError("text has no characters this voice can pronounce")
        model = m["model"]; base = model.speaking_rate
        try:
            model.speaking_rate = base * speed
            with self._seeded(int(p.get("seed") or 0)): wav = model(**enc).waveform[0].float().cpu().numpy()
        finally: model.speaking_rate = base
        return {"audio": base64.b64encode(encode_wav(wav, m["sr"])).decode(), "format": "wav", "sample_rate": m["sr"], "duration_s": len(wav) / m["sr"]}

    # -- any Transformers model
    @staticmethod
    def _images(items) -> list:
        """Each item is {data: base64 PNG/JPEG/…} or {frames: base64 uint8 RGB, shape: [H,W,3]} → PIL images."""
        from PIL import Image
        out = []
        for d in items if isinstance(items, list) else [items]:
            try:
                raw = base64.b64decode(d["data"] if "data" in d else d["frames"], validate=True)
                if "data" in d:
                    im = Image.open(io.BytesIO(raw))
                    if im.width * im.height > MAX_IMAGE_PIXELS: raise ValueError(f"image is over the {MAX_IMAGE_PIXELS}-pixel cap (MOREGPU_MAX_IMAGE_PIXELS)")
                    out.append(im.convert("RGB"))
                else:
                    h, w, c = d["shape"]
                    if c != 3 or h * w > MAX_IMAGE_PIXELS: raise ValueError("raw images need shape [H,W,3] under the pixel cap")
                    out.append(Image.fromarray(np.frombuffer(raw, "u1").reshape(h, w, 3)))
            except (KeyError, TypeError, OSError, Image.DecompressionBombError) as e: raise ValueError(f"unreadable image ({type(e).__name__}: {e})")
        return out

    def _infer(self, m, p):
        """Prepare text / images / audio / raw tensors with the model's own processor, run it, return tensors or text."""
        import inspect, tensor_ops
        model, proc, tok = m["model"], m["proc"], m["tok"]; dtype = next((x.dtype for x in model.parameters() if x.is_floating_point()), torch.float32)
        listed = lambda v: v if isinstance(v, list) else [v]
        text, pair, kw = p.get("text"), p.get("text_pair"), {}
        if text is not None:
            if not all(isinstance(t, str) for t in listed(text)): raise ValueError("text must be a string or a list of strings")
            if len(listed(text)) > MAX_INFER_ITEMS: raise ValueError(f"at most {MAX_INFER_ITEMS} items per request (MOREGPU_MAX_INFER_ITEMS)")
            kw["text"] = listed(text)
        if p.get("images") is not None:
            if len(listed(p["images"])) > MAX_INFER_ITEMS: raise ValueError(f"at most {MAX_INFER_ITEMS} items per request (MOREGPU_MAX_INFER_ITEMS)")
            kw["images"] = self._images(p["images"])
        if p.get("audio") is not None:
            x, sr = decode_wav(base64.b64decode(p["audio"], validate=True)); fe = getattr(proc, "feature_extractor", proc)
            want = int(getattr(fe, "sampling_rate", sr))
            if len(x) / sr > MAX_AUDIO_S: raise ValueError("audio is over MOREGPU_MAX_AUDIO_S")
            enc = dict(fe(resample(x, sr, want), sampling_rate=want, return_tensors="pt"))
        else: enc = {}
        sizes = [im.size[::-1] for im in kw.get("images", [])]; generate = p.get("generate")
        if kw:
            if proc is None: raise ValueError("this checkpoint has no processor or tokenizer; send `tensors`")
            if tok is not None: tok.padding_side = "left" if generate and not model.config.is_encoder_decoder else "right"
            if generate and "text" in kw and getattr(proc, "chat_template", None) and not p.get("raw_prompt"):
                imgs = kw.get("images", [])
                if imgs and len(kw["text"]) != 1: raise ValueError("a chat model takes one text per request when images are given")
                say = lambda t: [{"role": "user", "content": [*({"type": "image"} for _ in imgs), {"type": "text", "text": t}] if tok is not proc else t}]
                kw["text"] = [proc.apply_chat_template(say(t), add_generation_prompt=True, tokenize=False) for t in kw["text"]]
            if tok is not None and "images" not in kw:
                limit = min(int(getattr(tok, "model_max_length", None) or 1 << 30), int(getattr(model.config, "max_position_embeddings", None) or 1 << 30))
                enc.update(tok(kw["text"], *([listed(pair)] if pair is not None else []), return_tensors="pt", padding=len(kw["text"]) > 1))
                if enc["input_ids"].shape[1] > limit: raise ValueError(f"text is {enc['input_ids'].shape[1]} tokens; this model takes {limit}")
            else: enc.update(proc(**kw, return_tensors="pt", **({"padding": True} if "text" in kw else {})))
        for k, d in (p.get("tensors") or {}).items(): enc[k] = tensor_ops.decode(d)
        if not enc: raise ValueError("infer needs text, images, audio or tensors")
        known = inspect.signature(model.forward).parameters
        if not any(v.kind == v.VAR_KEYWORD for v in known.values()) and not generate: enc = {k: v for k, v in enc.items() if k in known}
        if "token_type_ids" in enc and "token_type_ids" not in known: del enc["token_type_ids"]  # tokenizers add it; generate() refuses it
        try: vocab = getattr(model.get_input_embeddings(), "num_embeddings", None)
        except (NotImplementedError, AttributeError): vocab = None
        for k in ("input_ids", "decoder_input_ids"):  # an id outside the table aborts the whole CUDA context
            if torch.is_tensor(enc.get(k)) and vocab and enc[k].numel() and not 0 <= int(enc[k].min()) <= int(enc[k].max()) < vocab: raise ValueError(f"{k} must be in [0,{vocab})")
        enc = {k: v.to(self.dev, dtype if v.is_floating_point() else None) if torch.is_tensor(v) else v for k, v in enc.items()}
        if generate:
            g = generate if isinstance(generate, dict) else {}
            if bad := g.keys() - {"max_new_tokens", "num_beams", "do_sample", "temperature", "top_p", "top_k", "seed", "forced_bos_token"}: raise ValueError(f"unknown generate options: {', '.join(sorted(bad))}")
            if not getattr(model, "can_generate", lambda: False)(): raise ValueError(f"{type(model).__name__} does not generate text")
            g = dict(g); seed = int(g.pop("seed", 0)); g["max_new_tokens"] = max(1, min(int(g.get("max_new_tokens", 64)), 1024)); g["num_beams"] = max(1, min(int(g.get("num_beams", 1)), 16)); g.setdefault("do_sample", False)
            if (lang := g.pop("forced_bos_token", None)) is not None: g["forced_bos_token_id"] = tok.convert_tokens_to_ids(lang)
            with self._seeded(seed): ids = model.generate(**enc, **g)
            if not model.config.is_encoder_decoder and "input_ids" in enc: ids = ids[:, enc["input_ids"].shape[1]:]
            return {"tokens": ids.tolist(), **({"text": [t.strip() for t in tok.batch_decode(ids, skip_special_tokens=True)]} if tok is not None else {})}
        out = model(**enc); fields = dict(out.items()) if hasattr(out, "items") else {f"output_{i}": v for i, v in enumerate(out)}
        r, labels = {}, getattr(model.config, "id2label", None) or {}
        logits = fields.get("logits"); kind = type(model).__name__
        if p.get("top_k") and torch.is_tensor(logits):
            k = max(1, min(int(p["top_k"]), logits.shape[-1])); masks = None
            if kind.endswith("MaskedLM") and tok is not None and tok.mask_token_id is not None:
                masks = enc["input_ids"] == tok.mask_token_id
                if not masks.any(): raise ValueError(f"no {tok.mask_token} in the text")
                logits = logits[masks]; name = lambda i: tok.decode([i]).strip()
            elif logits.ndim == 2: name = lambda i: str(labels.get(i, i))
            elif logits.ndim == 3 and kind.endswith("TokenClassification"): name = lambda i: str(labels.get(i, i))
            else: raise ValueError(f"top_k does not apply to {kind}; read `logits` instead")
            v, i = logits.float().softmax(-1).topk(k)
            zipped = lambda vs, js: [{"label": name(int(j)), "score": float(s)} for s, j in zip(vs, js)]
            if v.ndim == 2: r["top"] = [zipped(a, b) for a, b in zip(v.tolist(), i.tolist())]
            else:
                r["top"] = [[{"token": tok.convert_ids_to_tokens(int(t)), **zipped(a, b)[0]} for t, a, b, w in zip(ids, vs, js, mask) if w and int(t) not in tok.all_special_ids]
                            for ids, vs, js, mask in zip(enc["input_ids"], v.tolist(), i.tolist(), enc["attention_mask"])]
        if p.get("detect") is not None:
            post = getattr(proc, "post_process_object_detection", None)
            if post is None or not sizes: raise ValueError("this model does not detect objects in images")
            r["objects"] = [[{"label": str(labels.get(int(c), int(c))), "score": float(s), "box": [round(x, 1) for x in b]} for s, c, b in zip(d["scores"].tolist(), d["labels"].tolist(), d["boxes"].tolist())]
                            for d in post(out, threshold=float(p["detect"]), target_sizes=sizes)]
        if p.get("pool"):
            h = fields.get("last_hidden_state")
            if h is None: raise ValueError("pool needs a model that returns last_hidden_state; load it with an {arch} such as BertModel")
            w = enc.get("attention_mask"); w = torch.ones(h.shape[:2], device=h.device) if w is None or w.shape != h.shape[:2] else w
            h = h.float()
            if p["pool"] == "mean": h = (h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
            elif p["pool"] == "cls": h = h[:, 0]
            elif p["pool"] == "last": h = h[torch.arange(len(h), device=h.device), (w * torch.arange(1, w.shape[1] + 1, device=h.device)).argmax(1)]
            else: raise ValueError("pool must be mean, cls or last")
            r["embeddings"] = tensor_ops.encode(F.normalize(h, dim=-1) if p.get("normalize", True) else h)
            r["tokens_in"] = int(w.sum())
        want = p.get("return")
        if want is None: want = [] if r else [k for k, v in fields.items() if torch.is_tensor(v)]
        if miss := [k for k in want if not torch.is_tensor(fields.get(k))]: raise ValueError(f"no output named {', '.join(miss)}; this model returns {', '.join(k for k, v in fields.items() if torch.is_tensor(v))}")
        return {**r, "outputs": {k: tensor_ops.encode(fields[k]) for k in want}}

    # -- world models
    def _frames(self, m, p) -> torch.Tensor:
        """Decode + preprocess the clip exactly as the model's own pipeline does → [T,3,H,W] on device."""
        s = p.get("shape")
        if not (isinstance(s, list) and len(s) == 4 and all(isinstance(v, int) and v > 0 for v in s) and s[3] == 3):
            raise ValueError("frames need shape [T,H,W,3]")
        if math.prod(s) > MAX_VIDEO_BYTES: raise ValueError(f"clip is over the {MAX_VIDEO_BYTES}-byte cap (MOREGPU_MAX_VIDEO_BYTES)")
        try: raw = base64.b64decode(p["frames"], validate=True)
        except (KeyError, TypeError, ValueError): raise ValueError("frames must be base64 uint8 RGB")
        if len(raw) != math.prod(s): raise ValueError(f"frames hold {len(raw)} bytes but shape {s} needs {math.prod(s)}")
        v = torch.from_numpy(np.frombuffer(raw, "u1").copy()).view(*s).permute(0, 3, 1, 2)
        model = m["model"]; dtype = next(model.parameters()).dtype
        if m["family"] == "vjepa2":
            return m["proc"](v, return_tensors="pt")["pixel_values_videos"][0].to(self.dev, dtype)
        x = v.to(self.dev, torch.float32) / 255
        x = (x - x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        if x.shape[-2:] != (model.image_size,) * 2:
            x = F.interpolate(x, (model.image_size,) * 2, mode="bilinear", antialias=True, align_corners=False)
        return x

    @staticmethod
    def _latents(z, p, key="latents"):
        return {key: _b64(z), f"{key}_shape": list(z.shape)} if p.get("return_latents") else {}

    def _clip_vjepa(self, m, p):
        tub = m["model"].config.tubelet_size; x = self._frames(m, p)
        if len(x) < tub or len(x) % tub: raise ValueError(f"clip length must be a multiple of {tub} frames (got {len(x)})")
        return x, tub

    def _encode(self, m, p):
        if m["family"] == "lewm": z = m["model"].encode(self._frames(m, p))
        else: z = m["model"].get_vision_features(self._clip_vjepa(m, p)[0][None])[0]
        z = z.float()
        return {"embedding": _b64(z.mean(0)), "dim": z.shape[1], **self._latents(z, p)}

    def _actions(self, m, p, n=None) -> torch.Tensor:
        d = m["model"].action_dim
        try: a = torch.tensor(p.get("actions"), dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError): raise ValueError(f"actions must be a list of {d}-number lists")
        if a.ndim != 2 or a.shape[1] != d or len(a) < 1 or (n is not None and len(a) != n):
            raise ValueError(f"actions need shape [{n or 'N'},{d}], got {list(a.shape)}")
        if not torch.isfinite(a).all(): raise ValueError("actions must be finite")
        return a.to(self.dev)

    def _surprise(self, m, p):
        """How badly the model's prediction misses what actually happened, per future step (higher = less expected)."""
        model = m["model"]
        if m["family"] == "lewm":
            x = self._frames(m, p)
            if len(x) < 2: raise ValueError("surprise needs at least 2 frames")
            z, act = model.encode(x), model.action_encoder(self._actions(m, p, len(x) - 1)[None])[0]
            pred = torch.cat([model.predict(z[None, max(0, t - model.history):t], act[None, max(0, t - model.history):t]) for t in range(1, len(x))])
            step = F.mse_loss(pred, z[1:], reduction="none").mean(1)
            metric = "mse"
        else:
            x, tub = self._clip_vjepa(m, p); n = p.get("context_frames", len(x) // 2 // tub * tub)
            if not isinstance(n, int) or not tub <= n < len(x) or n % tub:
                raise ValueError(f"context_frames must be a multiple of {tub}, at least {tub} and below the clip length {len(x)}")
            # Encode the context ON ITS OWN. transformers' masked forward encodes the whole clip and then masks, so its
            # "context" features have already attended to the future being predicted.
            ctx = model.encoder(pixel_values_videos=x[None, :n]).last_hidden_state
            full = model.encoder(pixel_values_videos=x[None]).last_hidden_state
            c, t = (torch.arange(a, b, device=self.dev)[None] for a, b in ((0, ctx.shape[1]), (ctx.shape[1], full.shape[1])))
            pred = model.predictor(encoder_hidden_states=ctx, context_mask=[c], target_mask=[t]).last_hidden_state[0].float()
            # V-JEPA is trained with an L1 loss against layer-normalised target features
            target = F.layer_norm(full[0, ctx.shape[1]:].float(), (full.shape[-1],))
            step = (pred - target).abs().mean(1).view((len(x) - n) // tub, -1).mean(1)
            metric = "l1"
        return {"surprise": step.mean().item(), "per_step": step.tolist(), "metric": metric, **self._latents(pred, p, "predicted")}

    def _observed(self, m, p):
        """Encode the observed frames and lay `past_actions` out ahead of the future ones (one per frame but the last)."""
        model = m["model"]; x = self._frames(m, p)
        if len(x) > model.history: raise ValueError(f"at most {model.history} observed frames (got {len(x)})")
        past = self._actions(m, {"actions": p.get("past_actions")}, len(x) - 1) if len(x) > 1 else torch.zeros(0, model.action_dim, device=self.dev)
        return model.encode(x), past

    def _rollout(self, m, p):
        act = self._actions(m, p); z, past = self._observed(m, p)
        if len(act) > 512: raise ValueError("rollout is capped at 512 actions")
        out = m["model"].rollout(z[None], torch.cat([past, act])[None])[0]
        r = {"steps": len(act), "final": _b64(out[-1]), "dim": out.shape[1], **self._latents(out, p)}
        if p.get("goal"): r["goal_distance"] = F.mse_loss(out[-1], m["model"].encode(self._frames(m, p["goal"]))[-1]).item()
        return r

    def _plan(self, m, p):
        """Cross-entropy-method search for the actions whose predicted final embedding lands closest to the goal's."""
        def num(k, d, lo, hi):
            v = p.get(k, d)
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi: raise ValueError(f"{k} must be an integer in [{lo},{hi}]" + (" (too large)" if isinstance(v, int) and v > hi else ""))
            return v
        model = m["model"]
        H, N, it = num("horizon", 5, 1, 128), num("samples", 300, 2, 100_000_000), num("iterations", 10, 1, 1000)
        if H * N * it > MAX_PLAN_STEPS: raise ValueError(f"plan is too large: horizon*samples*iterations is {H * N * it}, over {MAX_PLAN_STEPS} (MOREGPU_MAX_PLAN_STEPS)")
        K = num("elites", max(2, N // 10), 2, N)
        if not p.get("goal"): raise ValueError("plan needs a goal frame")
        lo, hi = (float(p[k]) if p.get(k) is not None else s * math.inf for k, s in (("action_low", -1), ("action_high", 1)))
        if not lo < hi: raise ValueError("action_low must be below action_high")
        z, past = self._observed(m, p); goal = model.encode(self._frames(m, p["goal"]))[-1]

        def cost(a):  # [n,H,A] → [n]
            out = []
            for c in a.split(1024):
                n = len(c); full = torch.cat([past[None].expand(n, -1, -1), c], 1)
                out.append(((model.rollout(z[None].expand(n, -1, -1), full)[:, -1] - goal) ** 2).mean(1))
            return torch.cat(out)

        gen = torch.Generator("cpu").manual_seed(int(p.get("seed") or 0))  # CPU generator: same draws on every device
        mean = torch.zeros(H, model.action_dim, device=self.dev).clamp(lo, hi); std = torch.ones_like(mean) * float(p.get("std") or 1.0)
        best, best_cost, hist = mean, cost(mean[None])[0].item(), []
        base = best_cost
        for _ in range(it):
            c = (mean + std * torch.randn(N, H, model.action_dim, generator=gen).to(self.dev)).clamp(lo, hi)
            c[0] = mean; v = cost(c)
            top = v.topk(K, largest=False); elite = c[top.indices]
            if top.values[0].item() < best_cost: best, best_cost = elite[0], top.values[0].item()
            mean, std = elite.mean(0), elite.std(0); hist.append(top.values.mean().item())
        return {"actions": best.cpu().tolist(), "cost": best_cost, "baseline_cost": base, "cost_history": hist, "horizon": H}
