"""Tensor programs: run a graph of allow-listed PyTorch operations on this worker's device.

A program is plain data, never code:

  {"inputs":  {"x": {"dtype": "float32", "shape": [2, 3], "data": "<base64, little-endian>"}},
   "steps":   [{"op": "F.softmax", "args": [{"$": "x"}], "kw": {"dim": -1}, "out": "p"}],
   "outputs": ["p"],
   "grad":    {"of": "loss", "wrt": ["x"]},          # optional: also return d(loss)/d(x) as "grad:x"
   "seed":    0}                                      # optional: for random operations

Operation names: `matmul` is torch.matmul, `F.gelu` is torch.nn.functional.gelu, `T.view` is the Tensor method, `index` is
x[...]; `linalg.`, `fft.`, `special.` and `signal.windows.` are the torch submodules. `out` is a name, or a list of names
for an operation that returns several tensors. JSON has no slices, so arguments may also be {"slice": [a, b, step]},
{"ellipsis": true}, {"dtype": "float16"}, {"num": "inf"|"-inf"|"nan"} and {"complex": [re, im]}.
"""
from __future__ import annotations
import base64, math, os, re, secrets, time

import numpy as np
import torch
import torch.nn.functional as F

MAX_BYTES = int(os.environ.get("MOREGPU_TENSOR_MAX_BYTES", str(4 << 30)))  # live tensors of one program
MAX_STEPS = 4096
DTYPES = {n: getattr(torch, n) for n in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128",
                                         "int8", "int16", "int32", "int64", "uint8", "bool")}

_OPS = {"": """
abs acos acosh add addbmm addcdiv addcmul addmm addmv addr all allclose amax amin aminmax angle any arange argmax argmin argsort argwhere
asin asinh atan atan2 atanh atleast_1d atleast_2d atleast_3d baddbmm bartlett_window bernoulli bincount bitwise_and bitwise_left_shift
bitwise_not bitwise_or bitwise_right_shift bitwise_xor blackman_window block_diag bmm broadcast_tensors broadcast_to bucketize
cartesian_prod cat cdist ceil channel_shuffle cholesky_inverse cholesky_solve chunk clamp clamp_max clamp_min clone column_stack
combinations complex concat conj conj_physical copysign corrcoef cos cosh count_nonzero cov cross cummax cummin cumprod cumsum
cumulative_trapezoid deg2rad diag diag_embed diagflat diagonal diagonal_scatter diff digamma dist div dot dsplit dstack einsum
eq equal erf erfc erfinv exp exp2 expm1 eye fix flatten flip fliplr flipud float_power floor floor_divide fmax fmin fmod
frac frexp full full_like gather gcd ge geqrf gradient gt hamming_window hann_window heaviside histc histogram hsplit hstack hypot i0 igamma igammac
imag index_add index_copy index_fill index_put index_reduce index_select inner isclose isfinite isin isinf isnan isneginf isposinf
isreal istft kaiser_window kron kthvalue lcm ldexp le lerp lgamma linspace log log10 log1p log2 log_softmax logaddexp logaddexp2 logcumsumexp
logdet logical_and logical_not logical_or logical_xor logit logspace logsumexp lt lu_solve lu_unpack masked_fill masked_scatter
masked_select matmul matrix_exp max maximum mean median meshgrid min minimum mm mode moveaxis movedim msort mul multinomial mv mvlgamma
nan_to_num nanmean nanmedian nanquantile nansum narrow ne neg nextafter nonzero norm normal ones ones_like ormqr outer pca_lowrank permute
pinverse pixel_shuffle pixel_unshuffle polar polygamma positive pow prod put quantile rad2deg rand rand_like randint randint_like randn
randn_like randperm ravel real reciprocal relu remainder renorm repeat_interleave reshape resolve_conj resolve_neg roll rot90 round rsqrt
rsub scatter scatter_add scatter_reduce searchsorted select select_scatter sgn sigmoid sign signbit sin sinc sinh slice_scatter
softmax sort split sqrt square squeeze stack std std_mean stft sub sum svd svd_lowrank swapaxes swapdims t take take_along_dim tan tanh
tensor_split tensordot tile topk trace transpose trapezoid trapz triangular_solve tril tril_indices triu triu_indices true_divide trunc
unbind unflatten unique unique_consecutive unravel_index unsqueeze vander var var_mean vdot view_as_complex view_as_real vsplit vstack where xlogy
zeros zeros_like""",
"F": """
adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d affine_grid
alpha_dropout avg_pool1d avg_pool2d avg_pool3d batch_norm bilinear binary_cross_entropy binary_cross_entropy_with_logits celu conv1d conv2d
conv3d conv_transpose1d conv_transpose2d conv_transpose3d cosine_embedding_loss cosine_similarity cross_entropy ctc_loss dropout dropout2d
dropout3d elu embedding embedding_bag feature_alpha_dropout fold gaussian_nll_loss gelu glu grid_sample group_norm gumbel_softmax hardshrink
hardsigmoid hardswish hardtanh hinge_embedding_loss huber_loss instance_norm interpolate kl_div l1_loss layer_norm leaky_relu linear
local_response_norm logsigmoid log_softmax margin_ranking_loss max_pool1d max_pool2d max_pool3d max_unpool1d max_unpool2d max_unpool3d mish
mse_loss multi_margin_loss multilabel_margin_loss multilabel_soft_margin_loss nll_loss normalize one_hot pad pairwise_distance pdist
pixel_shuffle pixel_unshuffle poisson_nll_loss prelu relu relu6 rms_norm rrelu scaled_dot_product_attention selu sigmoid silu smooth_l1_loss
soft_margin_loss softmax softmin softplus softshrink softsign tanh tanhshrink threshold triplet_margin_loss unfold""",
"linalg": """
cholesky cholesky_ex cond cross det diagonal eig eigh eigvals eigvalsh householder_product inv inv_ex ldl_factor ldl_factor_ex ldl_solve
lstsq lu lu_factor lu_factor_ex lu_solve matrix_exp matrix_norm matrix_power matrix_rank multi_dot norm pinv qr slogdet solve solve_ex
solve_triangular svd svdvals tensorinv tensorsolve vander vecdot vector_norm""",
"fft": """
fft fft2 fftfreq fftn fftshift hfft hfft2 hfftn ifft ifft2 ifftn ifftshift ihfft ihfft2 ihfftn irfft irfft2 irfftn rfft rfft2 rfftfreq rfftn""",
"special": """
airy_ai bessel_j0 bessel_j1 bessel_y0 bessel_y1 entr erfcx expit gammainc gammaincc gammaln i0 i0e i1 i1e log_ndtr logsumexp
modified_bessel_i0 modified_bessel_i1 modified_bessel_k0 modified_bessel_k1 multigammaln ndtr ndtri polygamma psi
scaled_modified_bessel_k0 scaled_modified_bessel_k1 spherical_bessel_j0 xlog1py zeta""",
"signal.windows": """
bartlett blackman cosine exponential gaussian general_cosine general_hamming hamming hann kaiser nuttall""",
"T": """
as_strided bfloat16 bool byte cdouble cfloat char contiguous double expand expand_as float half int long mH mT new_full new_ones new_zeros
repeat reshape_as short sum_to_size to type_as unfold view view_as"""}
OPS = frozenset(f"{ns}.{n}".lstrip(".") for ns, names in _OPS.items() for n in names.split()) | {"index"}
_FACTORY = {"arange", "bartlett_window", "blackman_window", "eye", "full", "hamming_window", "hann_window", "kaiser_window", "linspace", "logspace",
            "ones", "rand", "randint", "randn", "randperm", "tril_indices", "triu_indices", "zeros", "fft.fftfreq", "fft.rfftfreq"}
_NO_KW = {"out", "device", "pin_memory", "generator", "layout", "names"}

# A bad index is an exception on the CPU, but on CUDA it aborts the device context and takes every loaded model with it.
# So indices are checked first; operations whose value checks are too varied for that run on the CPU instead.
_DIM_INDEXED = {n: ("dim", "index") for n in ("gather", "scatter", "scatter_add", "scatter_reduce", "index_select", "index_add", "index_copy",
                                              "index_fill", "index_reduce")}
_ON_CPU = {"bernoulli", "multinomial", "put", "index_put", "F.binary_cross_entropy", "F.ctc_loss", "F.embedding_bag", "F.max_unpool1d",
           "F.max_unpool2d", "F.max_unpool3d", "F.multi_margin_loss", "F.multilabel_margin_loss", "unravel_index", "F.one_hot", "bincount",
           "tensor_split", "linalg.lstsq"}  # tensor_split wants its indices there; CUDA's lstsq is wrong for rank-deficient input
_NO_KERNEL = re.compile(r"not implemented for|Could not run '|not supported for |not supported on CUDA")  # e.g. integer matmul on CUDA


def encode(t: torch.Tensor) -> dict:
    if t.layout != torch.strided: t = t.to_dense()
    t = t.detach().resolve_conj().resolve_neg().to("cpu").clone(memory_format=torch.contiguous_format)
    name = str(t.dtype).removeprefix("torch.")
    if name not in DTYPES: raise ValueError(f"cannot return a {name} tensor")
    flat = t.reshape(-1)
    if flat.is_complex(): flat = torch.view_as_real(flat).reshape(-1)
    raw = flat.view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return {"dtype": name, "shape": list(t.shape), "data": base64.b64encode(raw).decode()}


def decode(d: dict, dev: str = "cpu") -> torch.Tensor:
    try:
        dt, shape = DTYPES[d["dtype"]], [int(s) for s in d["shape"]]
        raw = base64.b64decode(d["data"], validate=True)
    except (KeyError, TypeError, ValueError): raise ValueError(f"a tensor needs dtype (one of {', '.join(DTYPES)}), shape and base64 data")
    n = math.prod(shape)
    if min(shape, default=0) < 0 or len(raw) != n * dt.itemsize: raise ValueError(f"tensor data holds {len(raw)} bytes but {d['dtype']} {shape} needs {max(n, 0) * dt.itemsize}")
    if dt == torch.bool: raw = (np.frombuffer(raw, "u1") != 0).tobytes()  # any other byte value is undefined behaviour in torch
    return (torch.frombuffer(bytearray(raw), dtype=dt) if n else torch.empty(0, dtype=dt)).reshape(shape).to(dev)


def _tensors(v):
    if torch.is_tensor(v): yield v
    elif isinstance(v, (list, tuple)):
        for x in v: yield from _tensors(x)
    elif isinstance(v, dict):
        for x in v.values(): yield from _tensors(x)


def _map(v, f):
    if torch.is_tensor(v): return f(v)
    if isinstance(v, (list, tuple)):
        out = [_map(x, f) for x in v]
        return type(v)(out) if type(v) in (list, tuple) else tuple(out)  # named results become plain tuples
    if isinstance(v, dict): return {k: _map(x, f) for k, x in v.items()}
    return v


def _bytes(v) -> int: return sum(t.numel() * t.element_size() for t in _tensors(v))


def _arg(v, env):
    if isinstance(v, list): return [_arg(x, env) for x in v]
    if not isinstance(v, dict): return v
    if "$" in v:
        if v["$"] not in env: raise ValueError(f"unknown tensor {v['$']!r}")
        return env[v["$"]]
    if "slice" in v: return slice(*(_arg(x, env) for x in v["slice"]))
    if "ellipsis" in v: return Ellipsis
    if "num" in v: return float(v["num"])
    if "complex" in v: return complex(*v["complex"])
    if "dtype" in v:
        if v["dtype"] not in DTYPES: raise ValueError(f"unknown dtype {v['dtype']!r}")
        return DTYPES[v["dtype"]]
    raise ValueError(f"unknown argument form {sorted(v)}")


def _resolve(op: str):
    if op not in OPS: raise ValueError(f"operation {op!r} is not one we offer (docs/TENSORS_AND_MODELS.md)")
    if op == "index": return lambda x, spec: x[tuple(spec) if isinstance(spec, list) else spec]
    ns, _, name = op.rpartition(".")
    if ns == "T" and name in ("mT", "mH"): return lambda x: getattr(x, name)
    home = {"": torch, "F": F, "T": torch.Tensor}.get(ns)
    for part in ns.split(".") if home is None else (): home = getattr(home or torch, part)
    if not hasattr(home, name): raise ValueError(f"this worker's torch {torch.__version__} has no {op}")
    return getattr(home, name)


def _check_range(op, idx, n, low=0):
    if torch.is_tensor(idx) and idx.numel() and idx.dtype != torch.bool:
        lo, hi = (int(v) for v in torch.aminmax(idx))
        if lo < low or hi >= n: raise ValueError(f"{op}: index out of range [{low},{n}) (got {lo}..{hi})")


def _guard_indices(op, args, kw):
    get = lambda i, k, d=None: args[i] if len(args) > i else kw.get(k, d)
    x = get(0, "input")
    if op in _DIM_INDEXED: _check_range(op, get(2, "index"), x.shape[int(get(1, "dim"))] if x.ndim else 1)
    elif op == "take": _check_range(op, get(1, "index"), x.numel(), -x.numel())
    elif op == "take_along_dim":
        d = get(2, "dim"); n = x.numel() if d is None else x.shape[int(d)]; _check_range(op, get(1, "indices"), n, -n)
    elif op == "F.embedding": _check_range(op, x, get(1, "weight").shape[0])
    elif op in ("F.cross_entropy", "F.nll_loss"):
        t = get(1, "target")
        if not t.is_floating_point():
            ignore = get(4, "ignore_index", -100); _check_range(op, t[t != ignore], x.shape[1 if x.ndim > 1 else 0])
    elif op == "index":
        dim = 0; spec = args[1] if isinstance(args[1], (list, tuple)) else [args[1]]
        used = sum(s.ndim if torch.is_tensor(s) and s.dtype == torch.bool else 1 for s in spec if s is not None and s is not Ellipsis)
        for s in spec:
            if s is None: continue
            if s is Ellipsis: dim += x.ndim - used; continue
            if torch.is_tensor(s) and s.dtype == torch.bool: dim += s.ndim; continue
            if isinstance(s, list): s = torch.tensor(s)
            if dim < x.ndim: _check_range(op, s, x.shape[dim], -x.shape[dim])
            dim += 1


def _guard_size(op, fn, args, kw, live):
    """Ask PyTorch for the result's shape (on the memory-less `meta` device) before allocating it."""
    need = 0
    if op in ("repeat_interleave", "bincount", "F.one_hot"):  # sizes that depend on the data, which meta cannot see
        t = [x for x in _tensors([args, kw]) if x.numel()]
        if t and op == "repeat_interleave" and len(t) > 1: need = int(t[1].sum()) * max(1, t[0].numel() // max(1, t[0].shape[int(kw.get("dim") or 0)] if t[0].ndim else 1)) * t[0].element_size()
        elif t and op != "repeat_interleave": need = (int(t[0].max()) + 1) * 8 * (t[0].numel() if op == "F.one_hot" else 1)
    if not need:
        try: need = _bytes(fn(*_map(args, lambda t: t.to("meta")), **{**_map(kw, lambda t: t.to("meta")), **({"device": "meta"} if op in _FACTORY or "device" in kw else {})}))
        except Exception: return  # not every operation has a shape rule; a genuine mistake is reported by the real call
    if live + need > MAX_BYTES: raise ValueError(f"{op}: the program would hold {(live + need) / 2**30:.1f} GiB, over the {MAX_BYTES / 2**30:.1f} GiB cap (MOREGPU_TENSOR_MAX_BYTES)")


# Tensors a program asked to keep for the next one: handle → tensor, least recently used first.
KEPT: dict = {}
MAX_KEPT = int(os.environ.get("MOREGPU_TENSOR_KEEP_BYTES", str(2 * 1024 ** 3)))


def _keep(t) -> str:
    if not torch.is_tensor(t): raise ValueError("only a tensor can be kept")
    t = t.detach().resolve_conj().resolve_neg().clone()
    if _bytes(t) > MAX_KEPT: raise ValueError(f"a tensor of {_bytes(t) / 2**30:.2f} GiB is over the {MAX_KEPT / 2**30:.2f} GiB a worker keeps (MOREGPU_TENSOR_KEEP_BYTES)")
    while KEPT and _bytes(KEPT) + _bytes(t) > MAX_KEPT: KEPT.pop(next(iter(KEPT)))
    h = secrets.token_hex(8); KEPT[h] = t
    return h


def _input(d: dict, dev: str):
    if "kept" not in d: return decode(d, dev)
    h = str(d["kept"])
    if h not in KEPT: raise LookupError(f"kept tensor {h} is not on this worker any more")
    KEPT[h] = KEPT.pop(h)
    return KEPT[h].detach()  # a new tensor object, so asking for its gradient leaves the kept one alone


def _call(fn, args, kw, dev):
    """Run one operation; if the GPU has no kernel for it (or for this dtype), run it on the CPU. Results end up on `dev`."""
    try: r = fn(*args, **kw)
    except (RuntimeError, NotImplementedError) as e:
        if dev == "cpu" or not _NO_KERNEL.search(str(e)): raise
        cpu = _map(kw, lambda t: t.cpu())
        r = fn(*_map(args, lambda t: t.cpu()), **{**cpu, **({"device": "cpu"} if "device" in cpu else {})})
    return _map(r, lambda t: t.to(dev))


def run(p: dict, dev: str) -> dict:
    """Run one program. Call only from the worker's compute thread."""
    # On Ampere and newer, PyTorch lets float32 convolutions use TF32, which reads 10 bits of each input. Maths gets all of them.
    c = torch.backends.cudnn
    with c.flags(enabled=c.enabled, benchmark=c.benchmark, benchmark_limit=c.benchmark_limit, deterministic=c.deterministic, allow_tf32=False):
        return _run(p, dev)


def _run(p: dict, dev: str) -> dict:
    steps, outputs, grad = p.get("steps"), p.get("outputs"), p.get("grad") or {}
    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps): raise ValueError("a program needs steps: [{op, args, out}]")
    if len(steps) > MAX_STEPS: raise ValueError(f"a program may have at most {MAX_STEPS} steps")
    keeps = p.get("keep") or []
    if not isinstance(outputs, list) or not isinstance(keeps, list) or not (outputs or grad or keeps or p.get("free")): raise ValueError("a program needs outputs: [names]")
    inputs = p.get("inputs") or {}
    if sum(len(str(d.get("data") or "")) if isinstance(d, dict) else 0 for d in inputs.values()) * 3 // 4 > MAX_BYTES: raise ValueError("inputs are over MOREGPU_TENSOR_MAX_BYTES")
    t0 = time.perf_counter()
    for h in p.get("free") or []: KEPT.pop(str(h), None)
    env = {k: _input(d, dev) for k, d in inputs.items()}
    wrt = list(grad.get("wrt") or [])
    for k in wrt:
        if k not in env: raise ValueError(f"grad.wrt names {k!r}, which is not an input")
        env[k].requires_grad_(True)
    leaves = {k: env[k] for k in wrt}
    keep = set(outputs) | set(keeps) | ({grad.get("of")} if grad else set())
    last: dict = {}  # name → last step that reads it, so memory is released as early as possible

    def refs(v):
        if isinstance(v, dict): return [v["$"]] if "$" in v else [r for x in v.values() for r in refs(x)]
        return [r for x in v for r in refs(x)] if isinstance(v, list) else []
    for i, s in enumerate(steps):
        for r in refs([s.get("args") or [], *(s.get("kw") or {}).values()]): last[r] = i
    with torch.random.fork_rng(devices=[0] if dev == "cuda" else [], enabled="seed" in p), torch.set_grad_enabled(bool(grad)):
        if "seed" in p: torch.manual_seed(int(p["seed"]))
        for i, s in enumerate(steps):
            op = str(s.get("op"))
            try:
                fn = _resolve(op)
                args, kw = [_arg(a, env) for a in s.get("args") or []], {k: _arg(v, env) for k, v in (s.get("kw") or {}).items()}
                if bad := _NO_KW & kw.keys(): raise ValueError(f"{op} may not be given {', '.join(sorted(bad))}")
                if op in _FACTORY or op.startswith("signal.") or op == "normal" and not any(True for _ in _tensors(args)): kw["device"] = dev
                _guard_size(op, fn, args, kw, _bytes(env))
                if dev != "cpu":
                    if op in _ON_CPU: args, kw = _map(args, lambda t: t.cpu()), _map(kw, lambda t: t.cpu())
                    else: _guard_indices(op, args, kw)
                r = _call(fn, args, kw, dev)
            except (ValueError, TypeError, RuntimeError, IndexError, AttributeError, NotImplementedError) as e:
                if "out of memory" in str(e).lower() or "device-side assert" in str(e): raise
                raise ValueError(f"step {i} ({op}): {str(e).splitlines()[0][:400] if str(e) else type(e).__name__}") from e
            out = s.get("out")
            if isinstance(out, list):
                if not isinstance(r, (tuple, list)) or len(r) < len(out): raise ValueError(f"step {i} ({op}) does not return {len(out)} tensors")
                env.update(zip(out, r))
            elif isinstance(out, str): env[out] = r
            else: raise ValueError(f"step {i} ({op}) needs `out`: a name or a list of names")
            del args, kw, r
            for k in [k for k, n in last.items() if n == i and k not in keep]: env.pop(k, None)
        res = {}
        for k in outputs:
            if k not in env: raise ValueError(f"output {k!r} was never computed")
            v = env[k]
            if isinstance(v, (tuple, list)): res[k] = [encode(torch.as_tensor(t)) for t in v]
            else: res[k] = encode(torch.as_tensor(v))
        if grad:
            of = env.get(grad.get("of"))
            if not torch.is_tensor(of) or of.numel() != 1: raise ValueError("grad.of must name a computed one-element tensor")
            if not of.requires_grad: raise ValueError("grad.of does not depend on any grad.wrt input through differentiable operations")
            for (k, x), g in zip(leaves.items(), torch.autograd.grad(of.sum(), list(leaves.values()), allow_unused=True)):
                res[f"grad:{k}"] = encode(torch.zeros_like(x) if g is None else g)
    kept = {}
    for k in keeps:
        if k not in env: raise ValueError(f"{k!r} was never computed, so it cannot be kept")
        kept[k] = _keep(env[k])
    return {"ok": True, "outputs": res, **({"kept": kept} if keeps else {}), "ms": (time.perf_counter() - t0) * 1000}
