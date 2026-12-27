"""Tensor programs, on the CPU. tests/op_sweep.py checks every operation against PyTorch's own samples."""
import pytest
import torch

import tensor_ops as T


def run(inputs, steps, outputs, **kw):
    r = T.run({"inputs": {k: T.encode(v) for k, v in inputs.items()}, "steps": steps, "outputs": outputs, **kw}, "cpu")
    return {k: [T.decode(x) for x in v] if isinstance(v, list) else T.decode(v) for k, v in r["outputs"].items()}


R = lambda n: {"$": n}


@pytest.mark.parametrize("dt", list(T.DTYPES))
@pytest.mark.parametrize("shape", [(3, 4), (), (0, 2)])
def test_every_dtype_survives_the_wire(dt, shape):
    x = (torch.randn(shape) * 5).to(T.DTYPES[dt])
    y = T.decode(T.encode(x))
    assert y.dtype == x.dtype and y.shape == x.shape and torch.equal(x, y)


def test_strided_and_conjugate_views_are_sent_as_values():
    for x in (torch.randn(1, 1).expand(3, 1), torch.randn(4, 4).T, torch.randn(3, dtype=torch.complex64).conj()): assert torch.equal(T.decode(T.encode(x)), x)


def test_program_with_several_outputs_and_reuse():
    x = torch.randn(5, 3)
    r = run({"x": x}, [{"op": "linalg.svd", "args": [R("x")], "kw": {"full_matrices": False}, "out": ["u", "s", "v"]},
                       {"op": "mul", "args": [R("u"), R("s")], "out": "us"}, {"op": "matmul", "args": [R("us"), R("v")], "out": "back"}], ["back", "s"])
    assert torch.allclose(r["back"], x, atol=1e-5) and torch.allclose(r["s"], torch.linalg.svdvals(x))


def test_slices_masks_and_ellipsis():
    x = torch.arange(24.).reshape(2, 3, 4)
    r = run({"x": x}, [{"op": "index", "args": [R("x"), [{"ellipsis": True}, {"slice": [None, None, 2]}]], "out": "a"},
                       {"op": "gt", "args": [R("x"), 11], "out": "m"}, {"op": "index", "args": [R("x"), R("m")], "out": "b"}], ["a", "b"])
    assert torch.equal(r["a"], x[..., ::2]) and torch.equal(r["b"], x[x > 11])


def test_gradients_match_autograd():
    x, w, y = torch.randn(4, 3), torch.randn(3, 5), torch.tensor([0, 1, 4, 2])
    r = run({"x": x, "w": w, "y": y}, [{"op": "matmul", "args": [R("x"), R("w")], "out": "z"}, {"op": "F.cross_entropy", "args": [R("z"), R("y")], "out": "l"}],
            ["l"], grad={"of": "l", "wrt": ["w"]})
    w = w.requires_grad_(); l = torch.nn.functional.cross_entropy(x @ w, y); l.backward()
    assert torch.allclose(r["l"], l) and torch.allclose(r["grad:w"], w.grad)


def test_seed_is_reproducible_and_leaves_the_global_rng_alone():
    s = [{"op": "randn", "args": [[4]], "out": "a"}]
    torch.manual_seed(7); before = torch.get_rng_state()
    assert torch.equal(run({}, s, ["a"], seed=1)["a"], run({}, s, ["a"], seed=1)["a"])
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("op", ["load", "save", "compile", "hub.load", "os.system", "T.__class__", "T.numpy", "T.share_memory_", "add_", "_C", "empty", "empty_like", "F.F", "linalg.__init__", "from_file"])
def test_only_listed_operations_run(op):
    with pytest.raises(ValueError, match="not one we offer"): run({}, [{"op": op, "args": [], "out": "a"}], ["a"])


def test_huge_results_are_refused_before_they_are_allocated():
    for s in ({"op": "ones", "args": [[10**7, 10**7]], "out": "a"}, {"op": "T.repeat", "args": [R("x"), 10**6, 10**6], "out": "a"},
              {"op": "F.one_hot", "args": [R("i")], "out": "a"}, {"op": "repeat_interleave", "args": [R("x"), R("i")], "out": "a"}):
        with pytest.raises(ValueError, match="GiB cap"): run({"x": torch.ones(1), "i": torch.tensor([10**12])}, [s], ["a"])


@pytest.mark.parametrize("op,args", [("gather", [R("x"), 0, R("i")]), ("index_select", [R("x"), 0, R("i")]), ("F.embedding", [R("i"), R("m")]), ("take", [R("x"), R("i")]),
                                     ("F.cross_entropy", [R("m"), R("i")]), ("index", [R("x"), [R("i")]])])
def test_bad_indices_are_caught_before_a_gpu_would_abort(op, args):
    env = {"x": torch.randn(3), "m": torch.randn(1, 3), "i": torch.tensor([5])}
    with pytest.raises(ValueError, match="out of range"): T._guard_indices(op, [T._arg(a, env) for a in args], {})


def test_good_indices_pass_the_guard():
    x, m, i = torch.randn(4), torch.randn(4, 3), torch.tensor([-1, 0])
    T._guard_indices("index", [x, [i]], {}); T._guard_indices("index", [m, [Ellipsis, torch.tensor([2])]], {}); T._guard_indices("index", [m, [None, m > 0]], {})
    T._guard_indices("F.cross_entropy", [m, torch.tensor([0, 2, -100, 1])], {})


@pytest.mark.parametrize("p,msg", [({"steps": "x"}, "steps"), ({"steps": [], "outputs": ["a"]}, "never computed"), ({"steps": [{"op": "abs", "args": [R("q")], "out": "a"}], "outputs": ["a"]}, "unknown tensor"),
                                   ({"steps": [{"op": "ones", "args": [[2]], "kw": {"device": "cuda"}, "out": "a"}], "outputs": ["a"]}, "may not be given"),
                                   ({"steps": [], "outputs": ["x"], "inputs": {"x": {"dtype": "float32", "shape": [2], "data": "AAAA"}}}, "needs 8"),
                                   ({"steps": [{"op": "ones", "args": [[2]]}], "outputs": ["a"]}, "needs `out`")])
def test_mistakes_are_explained(p, msg):
    with pytest.raises(ValueError, match=msg): T.run(p, "cpu")


def test_an_operation_without_a_gpu_kernel_runs_on_the_cpu():
    seen = []
    def fn(x, device=None):
        seen.append(device)
        if device != "cpu": raise RuntimeError("\"addmm_cuda\" not implemented for 'Long'")
        return x + 1
    r = T._call(fn, [torch.zeros(2)], {"device": "cuda"}, "meta")
    assert seen == ["cuda", "cpu"] and r.device.type == "meta"
    def broken(x): raise RuntimeError("shapes do not match")
    with pytest.raises(RuntimeError, match="shapes"): T._call(broken, [torch.zeros(2)], {}, "meta")


def test_take_along_dim_accepts_negative_indices():
    T._guard_indices("take_along_dim", [torch.arange(5.0), torch.tensor([-5]), 0], {})
    with pytest.raises((ValueError, IndexError)): T._guard_indices("take_along_dim", [torch.arange(5.0), torch.tensor([5]), 0], {})


def test_programs_run_without_tf32_and_leave_the_setting_alone(monkeypatch):
    c = torch.backends.cudnn; seen = []
    state = lambda: (c.enabled, c.benchmark, c.benchmark_limit, c.deterministic, c.allow_tf32)
    monkeypatch.setattr(T, "_run", lambda p, dev: seen.append(state()) or 1 / p["x"])
    before = state()
    T.run({"x": 1}, "cpu")
    with pytest.raises(ZeroDivisionError): T.run({"x": 0}, "cpu")
    assert seen == [(*before[:-1], False)] * 2 and state() == before


def test_kept_tensors_are_reused_freed_and_capped(monkeypatch):
    T.KEPT.clear(); x = torch.arange(6.0).reshape(2, 3); base = {"steps": [], "outputs": []}
    h = T.run({**base, "inputs": {"x": T.encode(x)}, "steps": [{"op": "mul", "args": [R("x"), 2], "out": "y"}], "keep": ["x", "y"]}, "cpu")["kept"]
    r = T.run({"inputs": {"a": {"kept": h["y"]}, "x": {"kept": h["x"]}}, "steps": [{"op": "sum", "args": [R("a")], "out": "s"}, {"op": "mul", "args": [R("x"), R("x")], "out": "q"},
               {"op": "sum", "args": [R("q")], "out": "l"}], "outputs": ["s"], "grad": {"of": "l", "wrt": ["x"]}}, "cpu")["outputs"]
    assert T.decode(r["s"]) == 30 and torch.equal(T.decode(r["grad:x"]), 2 * x) and not T.KEPT[h["x"]].requires_grad
    T.run({**base, "free": [h["x"]]}, "cpu")
    with pytest.raises(LookupError, match="not on this worker"): T.run({**base, "inputs": {"x": {"kept": h["x"]}}, "outputs": ["x"]}, "cpu")
    monkeypatch.setattr(T, "MAX_KEPT", 48)
    new = T.run({**base, "inputs": {"x": T.encode(x)}, "keep": ["x"]}, "cpu")["kept"]["x"]; assert set(T.KEPT) == {h["y"], new}
    T.run({**base, "inputs": {"y": {"kept": h["y"]}, "x": T.encode(x)}, "keep": ["x"]}, "cpu"); assert new not in T.KEPT and h["y"] in T.KEPT  # least recently used goes
    with pytest.raises(ValueError, match="KEEP_BYTES"): T.run({**base, "inputs": {"x": T.encode(torch.zeros(99))}, "keep": ["x"]}, "cpu")
