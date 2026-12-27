"""Run every tensor operation we offer on PyTorch's own test samples and compare with calling PyTorch directly on the CPU.

  python tests/op_sweep.py [cpu|cuda]        needs: pip install expecttest hypothesis scipy
In a worker pod:  kubectl exec -i deploy/moregpu-worker -- python - cuda < tests/op_sweep.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
if "__file__" in globals(): sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apps", "worker"))
else: sys.path.insert(0, os.getcwd())
import torch
import tensor_ops as to

RANDOM = {"bernoulli", "multinomial", "normal", "rand", "rand_like", "randint", "randint_like", "randn", "randn_like", "randperm",
          "F.alpha_dropout", "F.dropout", "F.dropout2d", "F.dropout3d", "F.feature_alpha_dropout", "F.rrelu", "F.gumbel_softmax"}
# Right answers that are not unique (sign or basis of a decomposition, order of ties): on a GPU only shapes are compared here; tests/live/wide_live.py multiplies the factors back together.
MANY_ANSWERS = {"svd", "svd_lowrank", "pca_lowrank", "geqrf", "linalg.svd", "linalg.eig", "linalg.eigh", "linalg.qr", "linalg.lstsq", "mode", "median",
                "nanmedian", "kthvalue", "argsort", "sort", "topk", "msort", "linalg.eigvals", "lu_solve", "lu_unpack", "linalg.ldl_factor", "linalg.ldl_factor_ex", "cummax", "cummin",
                "max", "min", "argmax", "argmin", "linalg.pinv", "pinverse", "linalg.householder_product", "ormqr"}


def pack(v, inputs):
    """Python arguments → the wire form."""
    if torch.is_tensor(v):
        k = f"i{len(inputs)}"; inputs[k] = to.encode(v); return {"$": k}
    if isinstance(v, (list, tuple)): return [pack(x, inputs) for x in v]
    if isinstance(v, slice): return {"slice": [pack(x, inputs) for x in (v.start, v.stop, v.step)]}
    if v is Ellipsis: return {"ellipsis": True}
    if isinstance(v, torch.dtype): return {"dtype": str(v).removeprefix("torch.")}
    if isinstance(v, complex): return {"complex": [v.real, v.imag]}
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))): return {"num": str(v)}
    if v is None or isinstance(v, (bool, int, float, str)): return v
    raise TypeError(type(v).__name__)


def ours(name):
    for theirs, prefix in (("nn.functional.", "F."), ("", ""), ("", "T.")):
        if name.startswith(theirs) and prefix + name[len(theirs):] in to.OPS: return prefix + name[len(theirs):]
    return "index" if name == "__getitem__" else None


def close(a, b, tol):
    if a.shape != b.shape or a.dtype != b.dtype: return False
    if a.is_floating_point() or a.is_complex(): return torch.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)
    return torch.equal(a, b)


def gap(g, w):
    if g.shape != w.shape or g.dtype != w.dtype: return f"{tuple(g.shape)} {g.dtype} instead of {tuple(w.shape)} {w.dtype}"
    g, w = (t.to(torch.complex128 if t.is_complex() else torch.float64) for t in (g, w))
    return f"{tuple(w.shape)} off by {(g - w).abs().max().item():.2g}, largest value {w.abs().max().item():.2g}"


def sweep(dev, limit=6):
    from torch.testing._internal.common_methods_invocations import op_db
    ok, bad, seen = 0, [], set()
    for info in op_db:
        op = ours(info.name)
        if op is None: continue
        fn = to._resolve(op)
        for dt in (torch.float32, torch.complex64, torch.int64, torch.float64):
            if dt not in info.dtypes: continue
            samples = 0
            for s in info.sample_inputs("cpu", dt):
                if samples >= limit: break
                inputs = {}
                try: args, kw = pack([s.input, *s.args], inputs), {k: pack(v, inputs) for k, v in s.kwargs.items()}
                except (TypeError, ValueError): continue          # a callable, a generator, an unusual dtype
                if to._NO_KW & kw.keys() or sum(torch.is_tensor(t) and not t.numel() for t in to._tensors([s.input, *s.args])): continue
                if op == "T.as_strided" and s.input.storage_offset(): continue  # addresses memory outside the tensor that is sent
                if op == "index": s.args = (list(s.args[0]) if isinstance(s.args[0], tuple) else s.args[0],)
                torch.manual_seed(0)
                try: want = fn(s.input, *s.args, **s.kwargs)
                except Exception: continue                        # PyTorch itself refuses this sample when called plainly
                samples += 1; seen.add(op)
                try:
                    got = to.run({"inputs": inputs, "steps": [{"op": op, "args": args, "kw": kw, "out": "r"}], "outputs": ["r"], "seed": 0}, dev)["outputs"]["r"]
                    got = [to.decode(x) for x in (got if isinstance(got, list) else [got])]
                    want = [torch.as_tensor(x).to_dense() if torch.is_tensor(x) else torch.as_tensor(x) for x in (want if isinstance(want, (tuple, list)) else [want])]
                    loose = dev != "cpu" and (op in RANDOM or op in MANY_ANSWERS or bool(s.kwargs.get("dropout_p")))
                    same = len(got) == len(want) and all(g.shape == w.shape if loose else close(g, w.detach().resolve_conj(), 1e-5 if dev == "cpu" else 2e-3) for g, w in zip(got, want))
                    if same: ok += 1
                    else: bad.append((op, str(dt), "different result: " + ", ".join(gap(g, w) for g, w in zip(got, want))))
                except Exception as e:
                    bad.append((op, str(dt), f"{type(e).__name__}: {str(e)[:160]}"))
    for op, args, kw in extra_samples():
        fn = to._resolve(op)
        torch.manual_seed(0); want = fn(*args, **kw); seen.add(op); inputs = {}
        try:
            got = to.run({"inputs": inputs, "steps": [{"op": op, "args": pack(list(args), inputs), "kw": {k: pack(v, inputs) for k, v in kw.items()}, "out": "r"}], "outputs": ["r"], "seed": 0}, dev)["outputs"]["r"]
            got = [to.decode(x) for x in (got if isinstance(got, list) else [got])]; want = list(want) if isinstance(want, (tuple, list)) else [want]
            loose = op in MANY_ANSWERS_EXTRA or dev != "cpu" and op in RANDOM_EXTRA
            if len(got) == len(want) and all(g.shape == w.shape if loose else close(g, w, 1e-5 if dev == "cpu" else 2e-3) for g, w in zip(got, want)): ok += 1
            else: bad.append((op, "extra", "different result: " + ", ".join(gap(g, w) for g, w in zip(got, want))))
        except Exception as e: bad.append((op, "extra", f"{type(e).__name__}: {str(e)[:160]}"))
    return ok, bad, seen


RANDOM_EXTRA = {"rand", "randn", "randint", "randperm", "F.gumbel_softmax"}
MANY_ANSWERS_EXTRA = {"svd_lowrank", "pca_lowrank"}


def extra_samples():
    """Operations PyTorch's op_db has no sample for: aliases, factories, windows and a few others."""
    r = torch.Generator().manual_seed(0); x = torch.randn(4, 6, generator=r); p = x.abs() + 0.5; img = torch.randn(2, 8, 4, 6, generator=r); i = torch.tensor([[0, 2], [3, 1]])
    for op in ("F.sigmoid", "F.tanh", "relu", "special.expit", "special.gammaln", "special.i0", "special.psi"): yield op, (p,), {}
    for op in ("F.softmax", "F.log_softmax", "special.logsumexp"): yield op, (x,), {"dim": -1}
    yield "F.gumbel_softmax", (x,), {"dim": -1}
    yield "F.embedding", (i, x), {}
    yield "F.fold", (torch.randn(1, 12, 9, generator=r),), {"output_size": [4, 4], "kernel_size": 2}
    yield "F.affine_grid", (torch.randn(2, 2, 3, generator=r), [2, 3, 4, 5]), {"align_corners": False}
    yield "T.to", (x, torch.float64), {}
    yield "T.type_as", (x, torch.ones(1, dtype=torch.float64)), {}
    yield "concat", ([x, x],), {"dim": 1}
    yield "einsum", ("ij,kj->ik", x, x), {}
    yield "linalg.matrix_exp", (x[:, :4],), {}
    yield "channel_shuffle", (img, 4), {}
    yield "pixel_shuffle", (img, 2), {}
    yield "pixel_unshuffle", (img, 2), {}
    yield "moveaxis", (img, 1, -1), {}
    for op in ("swapaxes", "swapdims"): yield op, (img, 0, 2), {}
    yield "vander", (x[0],), {}
    yield "where", (x > 0, x, p), {}
    yield "fix", (x * 3,), {}
    for op in ("polygamma", "special.polygamma"): yield op, (1, p), {}
    yield "special.multigammaln", (p + 3, 2), {}
    for op in ("special.gammainc", "special.gammaincc"): yield op, (p, p.flip(0)), {}
    yield "svd_lowrank", (x,), {"q": 3}
    yield "pca_lowrank", (x,), {"q": 3}
    for op in ("eye", "randperm", "fft.fftfreq", "fft.rfftfreq", "bartlett_window", "blackman_window", "hamming_window", "hann_window", "kaiser_window"): yield op, (9,), {}
    for op in ("ones", "zeros", "rand", "randn"): yield op, ([3, 4],), {}
    yield "full", ([2, 3], 1.5), {}
    yield "randint", (0, 9, [3, 4]), {}
    for op in ("tril_indices", "triu_indices"): yield op, (4, 5), {}
    for w in ("bartlett", "blackman", "cosine", "exponential", "gaussian", "hamming", "hann", "kaiser", "nuttall", "general_hamming"): yield f"signal.windows.{w}", (8,), {}
    yield "signal.windows.general_cosine", (8,), {"a": [0.5, 0.3, 0.2]}


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    ok, bad, seen = sweep(dev)
    names = sorted({b[0] for b in bad})
    for b in {b[:2]: b for b in bad}.values(): print("  differs:", *b)
    print(f"[{'FAIL' if bad else 'PASS'}] op sweep on {dev}: {ok} calls over {len(seen)} operations match the CPU; {len(names)} operations do not")
    if to.OPS - seen: print("[FAIL] no sample for:", " ".join(sorted(to.OPS - seen)))
    sys.exit(1 if bad or to.OPS - seen else 0)
