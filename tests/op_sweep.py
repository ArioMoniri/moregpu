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
    return ok, bad, seen


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    ok, bad, seen = sweep(dev)
    names = sorted({b[0] for b in bad})
    for b in {b[:2]: b for b in bad}.values(): print("  differs:", *b)
    print(f"[{'FAIL' if bad else 'PASS'}] op sweep on {dev}: {ok} calls over {len(seen)} operations match the CPU; {len(names)} operations do not")
    print("  not in PyTorch's samples:", " ".join(sorted(to.OPS - seen)))
    sys.exit(1 if bad else 0)
