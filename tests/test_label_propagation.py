"""Box label propagation (2026-12-30): each method recovers a known motion on synthetic features, the scores, the
launcher, and a stubbed end-to-end job on a tiny DSERT split."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from irwm.data.dsert_clips import build_clip_set
from irwm.eval.propagation import paired_iou, score_det, summarise_gt
from irwm.features.label_propagation import (
    METHODS, PropagationConfig, box_token_masks, normalise, propagate,
)
from test_wm_dsert_rollout import _meta, _tiny
from test_wm_kaist import PROJECT, REPO, _StubEncoder, _StubWM

H, W, P = 32, 40, 14


def _scene(box, seed=0, c=32):
    """Smooth random background with one object of its own smooth texture (fixed to the object) at ``box`` (xyxy px)."""
    g = torch.Generator().manual_seed(seed)

    def smooth(h, w):
        return F.interpolate(torch.randn(1, c, h, w, generator=g), size=(H, W), mode="bicubic", align_corners=False)

    bg, tex = smooth(11, 14), torch.randn(1, c, 5, 5, generator=g) * 2
    x0, y0, x1, y1 = box
    y, x = torch.meshgrid((torch.arange(H) + 0.5) * P, (torch.arange(W) + 0.5) * P, indexing="ij")
    grid = torch.stack([2 * (x - x0) / (x1 - x0) - 1, 2 * (y - y0) / (y1 - y0) - 1], -1)[None]
    obj = F.grid_sample(tex, grid, align_corners=False, padding_mode="border")
    a = box_token_masks(torch.tensor([box]).float(), H, W, P)[:, None]
    return normalise((bg * (1 - a) + obj * a)[0].permute(1, 2, 0))


BOX = (150.0, 160.0, 250.0, 230.0)


class TestMethods:
    @pytest.mark.parametrize("method", list(METHODS))
    def test_self_is_identity(self, method):
        f = _scene(BOX)
        boxes = torch.tensor([BOX, (300.0, 40.0, 320.0, 60.0)])  # an object and a small box on the background
        out, conf = propagate(method, f, f, boxes)
        assert conf[0] > 0.7  # mask_knn: the small box covers about half a token, so its mask peaks near 0.5
        assert paired_iou(out.numpy(), boxes.numpy())[0] > (0.8 if method == "mask_knn" else 0.95)
        if method != "mask_knn":
            assert torch.allclose(out, boxes, atol=1.0)

    @pytest.mark.parametrize("method", list(METHODS))
    @pytest.mark.parametrize("shift", [(42.0, 0.0), (-33.0, 25.0)])  # whole tokens, sub-token
    def test_translation(self, method, shift):
        dx, dy = shift
        moved = (BOX[0] + dx, BOX[1] + dy, BOX[2] + dx, BOX[3] + dy)
        out, _ = propagate(method, _scene(BOX), _scene(moved), torch.tensor([BOX]))
        got = paired_iou(out.numpy(), np.array([moved]))[0]
        assert got > 0.7 and got > paired_iou(np.array([BOX]), np.array([moved]))[0]

    @pytest.mark.parametrize("method", list(METHODS))
    def test_grows_with_the_object(self, method):
        big = (135.0, 149.5, 265.0, 240.5)  # x1.3 around the same centre
        out, _ = propagate(method, _scene(BOX), _scene(big), torch.tensor([BOX]))
        assert paired_iou(out.numpy(), np.array([big]))[0] > paired_iou(np.array([BOX]), np.array([big]))[0]

    @pytest.mark.parametrize("method", list(METHODS))
    def test_search_radius_edges_and_flat_features(self, method):
        far = (BOX[0] + 168, *BOX[1:2], BOX[2] + 168, BOX[3])
        out, _ = propagate(method, _scene(BOX), _scene(far), torch.tensor([BOX]))
        assert abs(float(out[0, [0, 2]].mean()) - 200) < 112 + 2 * P
        edge = torch.tensor([[0.0, 0.0, 30.0, 12.0], [540.0, 430.0, 560.0, 448.0], [100.0, 100.0, 102.0, 103.0]])
        flat = normalise(torch.ones(H, W, 8))
        for s, t in ((_scene(BOX), _scene(far)), (flat, flat)):
            out, conf = propagate(method, s, t, edge)
            assert torch.isfinite(out).all() and torch.isfinite(conf).all()
            assert (out[:, 2:] >= out[:, :2]).all() and out.min() >= 0 and out[:, 2].max() <= W * P

    def test_chunks_empty_and_errors(self):
        a, b = _scene(BOX), _scene((160.0, 160.0, 260.0, 230.0))
        boxes = torch.tensor([BOX] * 5) + torch.arange(5.0)[:, None]
        for m in METHODS:
            one = propagate(m, a, b, boxes)[0]
            assert torch.allclose(one, propagate(m, a, b, boxes, PropagationConfig(chunk=2))[0], atol=1e-3)
            assert propagate(m, a, b, torch.zeros(0, 4))[0].shape == (0, 4)
        with pytest.raises(ValueError, match="unknown method"):
            propagate("sam", a, b, boxes)
        with pytest.raises(ValueError, match="must both"):
            propagate("flow", a, b[:4], boxes)


def _table():
    gt = np.array([[0, 0, 10, 10], [100, 0, 110, 10], [np.nan] * 4, [np.nan] * 4], np.float32)
    src = np.array([[0, 0, 10, 10], [80, 0, 90, 10], [5, 5, 9, 9], [80, 0, 90, 10]], np.float32)
    return {"src_box": src, "gt_box": gt, "label": np.zeros(4, int), "seed": np.array(["gt", "gt", "gt", "det"]),
            "source": np.array(["last"] * 4), "horizon": np.ones(4, int), "image_id": np.full(4, 7),
            "score": np.ones(4), "box/flow/pred": np.array([[0, 0, 10, 10], [100, 0, 110, 10], [5, 5, 9, 9],
                                                          [100, 0, 110, 10]], np.float32)}


def test_scores():
    t = _table()
    s = {(r["subset"], r["boxes"]): r for r in summarise_gt(t, ("vehicle",), np.ones(4, bool), 15.0)}
    assert s["all", "identity"]["n"] == 2 and s["all", "identity"]["recall50"] == 0.5  # untracked row dropped
    assert s["all", "flow/pred"]["recall75"] == 1 and s["moved", "flow/pred"]["n"] == 1
    assert s["moved", "identity"]["recall50"] == 0 and s["moved", "identity"]["out_of_reach"] == 1
    gt = {"images": [{"id": 7, "width": 560, "height": 448}], "categories": [{"id": 1, "name": "vehicle"}],
          "annotations": [{"id": 1, "image_id": 7, "category_id": 1, "bbox": [100, 0, 10, 10], "area": 100,
                           "iscrowd": 0}]}
    ap = {r["boxes"]: r["AP50"] for r in score_det(t, gt, ("vehicle",), np.ones(4, bool))}
    assert ap["identity"] == 0 and ap["flow/pred"] == pytest.approx(1.0)


def test_launcher_dry_run():
    res = subprocess.run(["bash", "slurm/label_prop_dsert.sh", "ctcomp3", "--dry-run", "--", "max_clips=4"], cwd=REPO,
                         capture_output=True, text=True, env={**os.environ})
    assert res.returncode == 0, res.stderr
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[dry-run")]
    assert len(lines) == 2
    for line, cam in zip(lines, ("rgb", "thermal")):
        assert f"IRWM_STAGE_DSERT_MODALITIES={cam}" in line and f"cameras={cam} " in line and "max_clips=4" in line


def test_end_to_end_stubbed(irwm_env, monkeypatch, tmp_path):
    import irwm.data.dsert as ds
    import irwm.data.dsert_clips as dc
    import irwm.detection.frozen as fr
    import irwm.detection.inference as inf
    import irwm.features.encoder as enc
    import irwm.worldmodel.foresight as fs
    from irwm.data.dsert import DsertSplit
    from irwm.detection.inference import save_detections

    doc = _tiny(irwm_env["data"] / "dsert-roll", images=True)
    monkeypatch.setattr(ds, "load_split_set", lambda name=None: doc)
    build_clip_set(split_set=doc).save(tmp_path / "sets")
    monkeypatch.setattr(dc, "CLIP_SETS_DIR", tmp_path / "sets")
    monkeypatch.setattr(fr, "frozen_meta", lambda name: _meta())
    monkeypatch.setattr(inf, "frozen_meta", lambda name: _meta())
    monkeypatch.setattr(enc, "frozen_encoder_from_config", lambda e, device: _StubEncoder())
    monkeypatch.setattr(enc, "encoder_tag", lambda policy: "enc")  # short paths: Windows stops at 260 characters
    monkeypatch.setattr(fs, "wm_tag", lambda size: "wm")
    info = dict.fromkeys(("wm_tag", "ckpt", "ckpt_sha256", "pca_sha256"), "x")
    monkeypatch.setattr(fs, "load_foresight", lambda size, device: (_StubWM(H, W), info))
    spec = importlib.util.spec_from_file_location("label_prop_dsert", PROJECT / "label_prop_dsert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def run(*over):
        with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
            cfg = compose("label_prop_dsert", overrides=["device=cpu", "num_workers=0", "cluster.num_workers=0",
                                                         "cameras=rgb", "summary_exclude=[]", *over])
        mod.main.__wrapped__(cfg)

    with pytest.raises(SystemExit, match="roll-out job"):  # det seeds without the roll-out's files
        run()
    split = DsertSplit.load("rgb", "test", merge_bike=True).subset([1012, 2012])
    base = irwm_env["output"] / "worldmodel/dsert/dsert_test_s2_c4h3/wm/enc"
    box = [float(v) for v in split.by_image_id(1012).boxes[0]]
    lst = [{"image_id": 1012, "category_id": 1, "score": 0.9, "bbox": box},
           {"image_id": 1012, "category_id": 1, "score": 0.01, "bbox": box}]  # below det_min_score
    for h in (1, 2, 3):
        for v in ("real", "pred", "copy_last"):
            save_detections(base / f"h{h}/detections/dsert_dinopca_ft2_rgb/rgb_{v}.json.gz", lst,
                            head="dsert_dinopca_ft2_rgb", split=split)
    run()
    t = np.load(base / "label_prop" / "rgb_boxes.npz")
    # clip 0: 1 GT + 1 det box per source and horizon; clip 1: a GT box at T only (rgb sees nothing before)
    assert sorted(zip(t["clip_id"], t["source"], t["seed"])) == sorted(
        [(0, s, d) for s in ("last", "target") for d in ("det", "gt")] * 3 + [(1, "target", "gt")] * 3)
    last = (t["source"] == "last") & (t["seed"] == "gt")
    assert np.allclose(t["gt_box"][last], t["src_box"][last]) and np.isnan(t["gt_box"][t["seed"] == "det"]).all()
    assert np.allclose(t["box/template/pred"][last], t["src_box"][last], atol=0.1)  # flat features: no motion
    assert np.isnan(t["box/flow/copy_last"][last]).all() and np.isfinite(t["box/flow/real"][last]).all()
    assert (np.isfinite(t["box/flow/self"][:, 0]) == (t["horizon"] == 1)).all()
    res = json.loads((base / "label_prop" / "label_prop_rgb.json").read_text())
    assert {r["boxes"] for r in res["scores"]["gt"]} >= {"identity", "mask_knn/pred", "flow/self"}
    assert res["scores"]["head"][0]["AP50_vehicle"] == pytest.approx(0.5, abs=0.02)  # 1 of the 2 vehicles
    assert len(res["scores"]["head"]) == 9 and res["scores"]["det"]
    with pytest.raises(SystemExit, match="outputs exist"):
        run()
    run("max_clips=1", "seeds=[gt]", "methods=[flow]")  # smoke: own directory
