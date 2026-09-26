from pathlib import Path

import numpy as np
import pytest
import torch

from moregpu_worker.vision import losses as L, sliding as SW

G = np.load(Path(__file__).parents[1] / "goldens" / "vision_goldens.npz")


@pytest.mark.parametrize("nd", ["2d", "3d"])
def test_dice_ce_matches_monai(nd):
    got = L.dice_ce(torch.from_numpy(G[f"dicece_{nd}_logits"]), torch.from_numpy(G[f"dicece_{nd}_tgt"]))
    assert abs(float(got) - float(G[f"dicece_{nd}_loss"])) < 1e-5


def test_batch_dice_pools_the_batch_like_monai_batch_true():
    # MONAI DiceLoss(batch=True): intersection / cardinality summed over the batch before the ratio (nnU-Net 2D default)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 3, 8, 8, generator=g)
    tgt = torch.randint(0, 3, (4, 1, 8, 8), generator=g)
    p = torch.softmax(logits, 1)
    y = torch.nn.functional.one_hot(tgt[:, 0], 3).movedim(-1, 1).float()
    inter, den = (p * y).sum((0, 2, 3)), p.sum((0, 2, 3)) + y.sum((0, 2, 3))
    want = (1 - (2 * inter + 1e-5) / (den + 1e-5)).mean()
    assert abs(float(L.dice_loss(logits, tgt, batch=True)) - float(want)) < 1e-6
    ce = torch.nn.functional.cross_entropy(logits, tgt[:, 0])
    assert abs(float(L.dice_ce(logits, tgt, batch=True)) - float(want + ce)) < 1e-6
    assert abs(float(L.dice_ce(logits, tgt)) - float(L.dice_ce(logits, tgt, batch=False))) == 0


def test_batch_dice_does_not_punish_a_lesion_class_absent_from_one_slice():
    # a slice without lesion + a slice with one: per-sample Dice charges ~1 for the lesion-free slice whatever the
    # prediction; batch Dice scores the lesion over the batch
    y = torch.zeros(2, 1, 8, 8, dtype=torch.long); y[:, 0, :, 4:] = 1; y[1, 0, 2:5, 5:7] = 2      # organ in both
    good = torch.nn.functional.one_hot(y[:, 0], 3).movedim(-1, 1).float() * 18.0 - 9.0             # perfect logits
    assert float(L.dice_loss(good, y, batch=True)) < 0.01 < float(L.dice_loss(good, y))


def test_segment_task_reads_batch_dice_from_its_config():
    from moregpu_worker.train import registry as Rg
    from moregpu_worker.train.task import TaskContext
    cfg = {"num_classes": 3, "synthetic": {"n": 8, "size": [32, 32], "channels": 3}, "encoder": {"model": "micro", "patch": 8}}
    for bd in (False, True):
        t = Rg.create("segment"); t.init({**cfg, "batch_dice": bd}, TaskContext(device="cpu", amp="fp32", seed=0))
        x, y = t._in(t.data.batch([0, 1, 2])), t._target([0, 1, 2])
        out = t.model(x)
        assert abs(float(t._criterion(out, y)) - float(L.dice_ce(out, y[:, None], batch=bd))) < 1e-6
        assert t.describe()["batch_dice"] is bd


def test_dice_metric_matches_monai():
    got = L.dice_per_class(torch.from_numpy(G["dice_pred"]), torch.from_numpy(G["dice_gt"]), 3, include_background=False)
    assert np.allclose(got.numpy(), G["dice_val"], atol=1e-6)


def test_dice_metric_empty_conventions():
    z = torch.zeros(1, 1, 4, 4, dtype=torch.long)
    d = L.dice_per_class(z, z, 2, include_background=False)
    assert torch.isnan(d).all()                     # MONAI convention: empty GT+pred → nan (ignored in means)
    assert L.nanmean(torch.tensor([[float("nan"), 0.5]])) == pytest.approx(0.5)


def _conv(nd):
    c = (torch.nn.Conv3d(1, 2, 3, padding=1) if nd == 3 else torch.nn.Conv2d(1, 2, 3, padding=1))
    with torch.no_grad():
        c.weight.copy_(torch.from_numpy(G[f"conv{nd}_w"])); c.bias.copy_(torch.from_numpy(G[f"conv{nd}_b"]))
    return c


@pytest.mark.parametrize("mode", ["gaussian", "constant"])
def test_sliding_window_matches_monai(mode):
    with torch.no_grad():
        y3 = SW.sliding_window(torch.from_numpy(G["sw3_x"]), (8, 8, 8), 3, _conv(3), overlap=0.5, mode=mode)
        y2 = SW.sliding_window(torch.from_numpy(G["sw2_x"]), (16, 16), 2, _conv(2), overlap=0.25, mode=mode)
    assert np.abs(y3.numpy() - G[f"sw3_{mode}"]).max() < 1e-5
    assert np.abs(y2.numpy() - G[f"sw2_{mode}"]).max() < 1e-5


def test_flip_tta_is_average_of_flipped_predictions():
    conv = _conv(2)
    x = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        y = SW.predict(x, conv, roi=None, tta="flip")
        ref = (conv(x) + torch.flip(conv(torch.flip(x, [-1])), [-1]) + torch.flip(conv(torch.flip(x, [-2])), [-2])) / 3
    assert torch.allclose(y, ref, atol=1e-6)
    with torch.no_grad():
        assert torch.allclose(SW.predict(x, conv, roi=(8, 8), overlap=0.5, mode="constant"), SW.sliding_window(x, (8, 8), 4, conv, 0.5), atol=1e-6)


@pytest.mark.parametrize("n_parts", [1, 2, 3, 5])
def test_tile_sharded_sliding_window_equals_single_node(n_parts):
    conv = _conv(3)
    x = torch.from_numpy(G["sw3_x"])
    with torch.no_grad():
        ref = SW.sliding_window(x, (8, 8, 8), 3, conv, overlap=0.5, mode="gaussian")
        parts = [SW.sliding_window_part(x, (8, 8, 8), 3, conv, 0.5, "gaussian", part=(k, n_parts)) for k in range(n_parts)]
        got = SW.merge_parts(parts, x.shape, (8, 8, 8))
    assert torch.allclose(got, ref, atol=1e-5)
    assert sum(p["n_tiles"] for p in parts) == SW.count_tiles(x.shape, (8, 8, 8), 0.5)


def test_tile_parts_with_padding_small_volume():
    conv = _conv(3)
    x = torch.randn(1, 1, 5, 20, 9)
    with torch.no_grad():
        ref = SW.sliding_window(x, (8, 8, 8), 2, conv, overlap=0.25, mode="constant")
        got = SW.merge_parts([SW.sliding_window_part(x, (8, 8, 8), 2, conv, 0.25, "constant", part=(k, 2)) for k in range(2)],
                             x.shape, (8, 8, 8))
    assert torch.allclose(got, ref, atol=1e-5)


def test_tta_can_average_probabilities():
    conv = _conv(2)
    x = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        y = SW.predict(x, conv, roi=None, tta="flip", average="probs")
        sm = lambda t: torch.softmax(t, 1)
        ref = (sm(conv(x)) + torch.flip(sm(conv(torch.flip(x, [-1]))), [-1]) + torch.flip(sm(conv(torch.flip(x, [-2]))), [-2])) / 3
    assert torch.allclose(y, ref, atol=1e-6) and torch.allclose(y.sum(1), torch.ones(1, 16, 16), atol=1e-5)
