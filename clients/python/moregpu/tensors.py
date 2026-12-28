"""PyTorch-style tensor code that runs on the pool.

    t = pool.torch()
    x, w = t(x_numpy), t(w_numpy)              # upload numpy arrays
    y = t.F.softmax(x @ w, dim=-1)             # nothing runs yet: this records a program
    y.numpy()                                  # runs it on one worker, in one round trip

    loss = t.F.cross_entropy(x @ w, labels)
    value, (dw,) = loss.backward(w)            # gradients, computed on the worker

    w = t(w_numpy).keep()                      # stays on the worker after the first run, so it is sent once
    y = pool.torch().map(f, big_x)             # f(t, part) for parts of big_x, on all workers at once

Any operation listed in docs/TENSORS_AND_MODELS.md works: t.matmul, t.linalg.svd, t.fft.rfft, x.view(…), x[:, 1:].
Needs numpy, which the rest of the SDK does not.
"""
from __future__ import annotations
import base64, urllib.error
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

# methods whose name is not also a torch.* function
_METHODS = set("as_strided bfloat16 bool byte cdouble cfloat char contiguous double expand expand_as float half int long new_full new_ones new_zeros "
               "repeat reshape_as short sum_to_size to type_as unfold view view_as".split())


def encode(a: Any) -> dict:
    a = np.asarray(a)
    if a.dtype.byteorder == ">": a = a.astype(a.dtype.newbyteorder("<"))
    return {"dtype": a.dtype.name, "shape": list(a.shape), "data": base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()}


def decode(d: dict) -> np.ndarray:
    raw = base64.b64decode(d["data"])
    if d["dtype"] == "bfloat16":  # numpy has no bfloat16: it is the top half of a float32
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(d["shape"])
    return np.frombuffer(raw, np.dtype(d["dtype"])).reshape(d["shape"]).copy()


class dtype(str):
    """A torch dtype by name, e.g. t.float16."""


class Tensor:
    """A value inside a recorded program."""
    __array_priority__ = 1000  # numpy_array @ tensor defers to us
    __array_ufunc__ = None

    def __init__(self, t: "Torch", parents: tuple = (), step: dict | None = None, data: Any = None):
        self._t, self._parents, self._step, self._data = t, parents, step, data
        self._name = f"t{t._next()}"; self._keep = False; self._kept: str | None = None

    def __getattr__(self, name: str):
        if name.startswith("_"): raise AttributeError(name)
        if name in ("T", "mT", "mH"): return self._t._op("T.mT" if name != "mH" else "T.mH", self)
        return lambda *a, **k: self._t._op(f"T.{name}" if name in _METHODS else name, self, *a, **k)

    def __getitem__(self, i): return self._t._op("index", self, list(i) if isinstance(i, tuple) else i)
    def __iter__(self): raise TypeError("a recorded tensor cannot be iterated; use t.unbind(x, n=...) or .numpy()")
    def __bool__(self): raise TypeError("a recorded tensor has no value yet; call .numpy() first")
    def __neg__(self): return self._t._op("neg", self)
    def __invert__(self): return self._t._op("bitwise_not", self)
    def __abs__(self): return self._t._op("abs", self)

    def numpy(self) -> np.ndarray: return self._t.run(self)[0]
    def item(self): return self.numpy().item()

    def keep(self) -> "Tensor":
        """Leave this tensor on the worker once a program has computed it; later programs of the same pool.torch() use it there
        instead of sending or computing it again. If the worker is lost or needs the room, it is sent or computed again."""
        self._keep = True; return self

    def free(self) -> None:
        """Stop keeping it, and release it on the worker."""
        h, self._keep, self._kept = self._kept, False, None
        if h:
            try: self._t._pool._req("/tensor", "POST", {"steps": [], "outputs": [], "free": [h]})
            except urllib.error.HTTPError as e:
                if e.code != 410: raise  # 410: that worker is gone, and the tensor with it

    def backward(self, *wrt: "Tensor") -> tuple[np.ndarray, list[np.ndarray]]:
        """(this one-element tensor's value, its gradient for each given input tensor)."""
        return self._t._run([self], grad=(self, wrt))


def _binary(op, swap=False):
    def f(self, other): return self._t._op(op, *((other, self) if swap else (self, other)))
    return f


for _n, _op in {"add": "add", "sub": "sub", "mul": "mul", "truediv": "true_divide", "floordiv": "floor_divide", "mod": "remainder", "pow": "pow",
                "matmul": "matmul", "and": "bitwise_and", "or": "bitwise_or", "xor": "bitwise_xor"}.items():
    setattr(Tensor, f"__{_n}__", _binary(_op)); setattr(Tensor, f"__r{_n}__", _binary(_op, swap=True))
for _n in ("eq", "ne", "lt", "le", "gt", "ge"): setattr(Tensor, f"__{_n}__", _binary(_n))
Tensor.__hash__ = object.__hash__  # type: ignore[method-assign]


class _Space:
    def __init__(self, t: "Torch", prefix: str): self._t, self._prefix = t, prefix
    def __getattr__(self, name: str):
        if name.startswith("_"): raise AttributeError(name)
        if self._prefix + name == "signal.windows": return _Space(self._t, "signal.windows.")
        return lambda *a, **k: self._t._op(self._prefix + name, *a, **k)


class Torch:
    """Records operations; see the module docstring. Pass n=<count> to an operation that returns several tensors to get them
    as a list, e.g. u, s, vh = t.linalg.svd(x, n=3)."""

    def __init__(self, pool: Any, worker: str | None = None, seed: int | None = None):
        self._pool, self._worker, self._seed, self._count = pool, worker, seed, 0
        self._home: str | None = None  # the worker that holds this program's kept tensors
        for d in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128", "int8", "int16", "int32", "int64", "uint8", "bool"):
            setattr(self, d, dtype(d))
        self.F, self.linalg, self.fft, self.special, self.signal = (_Space(self, p + ".") for p in ("F", "linalg", "fft", "special", "signal"))

    def _next(self): self._count += 1; return self._count
    def __call__(self, a: Any) -> Tensor: return a if isinstance(a, Tensor) else Tensor(self, data=np.asarray(a))

    def __getattr__(self, name: str):
        if name.startswith("_"): raise AttributeError(name)
        return lambda *a, **k: self._op(name, *a, **k)

    def _op(self, op: str, *args: Any, n: int | None = None, **kw: Any):
        parents: list[Tensor] = []

        def pack(v):
            if isinstance(v, np.ndarray): v = self(v)
            if isinstance(v, Tensor):
                if v._t is not self: raise ValueError("these tensors belong to different programs (two pool.torch() objects)")
                parents.append(v); return {"$": v._name}
            if isinstance(v, dtype): return {"dtype": str(v)}
            if isinstance(v, slice): return {"slice": [pack(x) for x in (v.start, v.stop, v.step)]}
            if v is Ellipsis: return {"ellipsis": True}
            if isinstance(v, (list, tuple)): return [pack(x) for x in v]
            if isinstance(v, np.generic): v = v.item()
            if isinstance(v, complex): return {"complex": [v.real, v.imag]}
            if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))): return {"num": str(v)}
            if v is None or isinstance(v, (bool, int, float, str)): return v
            raise TypeError(f"{op}: cannot send a {type(v).__name__}")
        step = {"op": op, "args": [pack(a) for a in args], "kw": {k: pack(v) for k, v in kw.items()}}
        if n is None: return Tensor(self, tuple(parents), step)
        many = [Tensor(self, tuple(parents), step) for _ in range(n)]
        step["many"] = [m._name for m in many]
        return many

    def run(self, *tensors: Tensor) -> list[np.ndarray]:
        """Compute several tensors in one round trip."""
        return self._run(list(tensors))

    def map(self, fn, *arrays: Any, parts: int | None = None):
        """Split the arrays along their first dimension, run fn(t, *parts) for each piece as its own program, and join the results.
        The programs run at the same time, on different workers when there are several. fn returns a tensor or a tuple of tensors."""
        arrays = tuple(np.asarray(a) for a in arrays)
        if not arrays or len({len(a) for a in arrays}) != 1: raise ValueError("map needs arrays with the same first dimension")
        n = max(1, min(parts or len(self._pool.workers()), len(arrays[0])))

        def one(piece):
            t = Torch(self._pool, self._worker, self._seed); r = fn(t, *(t(a) for a in piece))
            return t.run(*r) if isinstance(r, (tuple, list)) else t.run(r)
        with ThreadPoolExecutor(n) as ex: out = list(ex.map(one, zip(*(np.array_split(a, n) for a in arrays))))
        joined = [np.concatenate(x) for x in zip(*out)]
        return joined[0] if len(joined) == 1 else joined

    def _run(self, want: list[Tensor], grad: tuple | None = None):
        used: list[Tensor] = []
        try: return self._send(want, grad, used)
        except urllib.error.HTTPError as e:
            if not used or e.code != 410: raise
        self._home = None  # what we kept is gone: send or compute it again, on whichever worker is there
        seen: set = set(); todo = list(used)
        while todo:  # …and what it was computed from may be gone as well
            x = todo.pop()
            if id(x) not in seen: seen.add(id(x)); x._kept = None; todo.extend(x._parents)
        return self._send(want, grad, [])

    def _send(self, want: list[Tensor], grad: tuple | None, used: list):
        inputs, steps, done, keep, stack = {}, [], set(), [], [(x, False) for x in reversed(want)]
        while stack:  # iterative, so a long program cannot hit the recursion limit
            x, ready = stack.pop()
            key = x._name if x._step is None else id(x._step)
            if x._keep and not any(u is x for u in used):  # "in" would record a comparison
                used.append(x)
                if x._kept is None: keep.append(x)
            if x._kept: inputs[x._name] = {"kept": x._kept}; continue
            if key in done: continue
            if x._step is None: inputs[x._name] = encode(x._data); done.add(key)
            elif ready:
                s = {k: v for k, v in x._step.items() if k != "many"}
                steps.append({**s, "out": x._step.get("many", x._name)}); done.add(key)
            else: stack.append((x, True)); stack.extend((p, False) for p in x._parents)
        body: dict[str, Any] = {"inputs": inputs, "steps": steps, "outputs": [w._name for w in want]}
        if self._seed is not None: body["seed"] = self._seed
        if keep: body["keep"] = [x._name for x in keep]
        if self._worker or keep and self._home: body["worker"] = self._worker or self._home
        if grad:
            of, wrt = grad
            for w in wrt:
                if w._step is not None or w._name not in inputs: raise ValueError("gradients are for uploaded tensors that this value depends on")
            body["grad"] = {"of": of._name, "wrt": [w._name for w in wrt]}
        r = self._pool._req("/tensor", "POST", body)
        for x in keep: x._kept = r["kept"][x._name]
        if keep: self._home = r["worker"]
        r = r["outputs"]
        out = [[decode(v) for v in r[w._name]] if isinstance(r[w._name], list) else decode(r[w._name]) for w in want]
        return (out[0], [decode(r[f"grad:{w._name}"]) for w in grad[1]]) if grad else out
