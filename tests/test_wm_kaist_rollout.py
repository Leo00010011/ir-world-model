"""Multi-step KAIST roll-outs (wm_kaist_rollout): back-extended clips, frame layout, roll-out maths, stubbed job."""

from __future__ import annotations

import importlib.util
import os
import subprocess

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from irwm.data.kaist_clips import KaistClip, KaistClipSet, build_clip_set
from test_wm_kaist import PROJECT, REPO, _StubEncoder, _StubHead, _StubWM, tiny_test  # noqa: F401 (fixture)


def _entry():
    spec = importlib.util.spec_from_file_location("detection_wm_kaist_rollout", PROJECT / "wm_kaist_rollout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFrames:
    def test_frames_back(self):
        c = KaistClip(0, "set06", "V000", (23, 27, 31, 35, 39), (0,) * 5, "day")
        assert c.frames_back(2, 4) == (15, 19, 23, 27, 31, 35, 39)
        assert c.frames_back(0, 4) == c.frames
        assert KaistClip(0, "set06", "V000", (3, 7, 11, 15, 19), (0,) * 5, "day").frames_back(1, 4) is None

    def test_committed_back2_list(self):
        cs = KaistClipSet.load()
        txt = (REPO / "lib/irwm/data/clip_sets" / f"{cs.name}_back2_frames.txt").read_text().split()
        assert txt == cs.frame_entries_back(2)
        assert sum(c.frames_back(2, cs.stride) is not None for c in cs) == 1389

    def test_layout(self):
        lay = _entry().frame_layout([2, 3])
        assert lay["ctx"] == {2: [5, 4, 3, 2], 3: [6, 5, 4, 3]}
        assert lay["encode"] == [6, 5, 4, 3, 2, 0] and lay["n_back"] == 2  # T-4 (offset 1) is never read


class TestRollout:
    def test_sliding_window(self):
        # stub forecast = mean of the 4 context frames; scalar features make the arithmetic exact
        wm = _StubWM(1, 1)
        ctx = torch.tensor([24.0, 20.0, 16.0, 12.0]).view(1, 4, 1, 1, 1).neg()  # frames T-24 .. T-12, T = 0
        target = torch.zeros(1, 1, 1, 1)
        rollout = _entry().rollout
        p1, _ = rollout(wm, ctx, 1, target, autocast=False)
        p3, _ = rollout(wm, ctx, 3, target, autocast=False)
        assert p1.item() == pytest.approx(-18.0)
        # [-24,-20,-16,-12] -> -18; [-20,-16,-12,-18] -> -16.5; [-16,-12,-18,-16.5] -> -15.625
        assert p3.item() == pytest.approx(-15.625)
        assert ctx.flatten().tolist() == [-24.0, -20.0, -16.0, -12.0]  # input untouched


class TestJob:
    def test_config(self, irwm_env):
        with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
            cfg = compose("wm_kaist_rollout")
        assert list(cfg.horizons) == [2, 3] and list(cfg.variants) == ["real", "pred", "copy_last"]
        assert cfg.clip_set == "kaist_test_D_s4_c4f1"
        assert list(cfg.heads.rgb) == ["kaist_dinopca_aug_rgb"] and list(cfg.heads.thermal) == ["kaist_dinopca_aug_ir"]

    def test_launcher_dry_run(self):
        out = subprocess.run(["bash", "slurm/wm_kaist_rollout.sh", "ctcomp3", "max_clips=4"], cwd=REPO,
                             capture_output=True, text=True, env={**os.environ, "IRWM_SUBMIT_DRY_RUN": "1"},
                             check=True).stdout
        (line,) = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert "kaist_test_D_s4_c4f1_back2_frames.txt" in line and "IRWM_STAGE_KAIST_ANN_LIST=test-all-20.txt" in line
        assert "projects/detection/wm_kaist_rollout.py" in line and "--time=90" in line


class TestMainStubbed:
    def test_end_to_end(self, tiny_test, monkeypatch, tmp_path):  # noqa: F811
        import irwm.data.kaist_clips as kc
        import irwm.detection.detrex_adapter as da
        import irwm.detection.frozen as fr
        import irwm.detection.inference as inf
        import irwm.features.encoder as enc
        import irwm.worldmodel.foresight as fs
        from hydra.core.hydra_config import HydraConfig
        from irwm.detection.inference import load_detections

        test_list = [f"set06/V000/I{f:05d}" for f in (10, 19, 21, 36, 39, 40)]
        (tiny_test["root"] / "imageSets").mkdir()
        (tiny_test["root"] / "imageSets" / "test-all-20.txt").write_text("\r\n".join(test_list) + "\r\n")
        build_clip_set(root=tiny_test["root"], paired_root=tiny_test["paired"]).save(tmp_path / "sets")
        monkeypatch.setattr(kc, "CLIP_SETS_DIR", tmp_path / "sets")
        meta = {"encoder": {"kind": "dinopca", "policy": "native", "attention": "sdpa"}, "image_size": [448, 560],
                "precision": "16-mixed", "detector": {"num_classes": 2}, "modality": "rgb", "head_sha256": "x",
                "dataset": "kaist", "epoch": 1, "source_ckpt": "s"}
        monkeypatch.setattr(fr, "frozen_meta", lambda name: meta)
        monkeypatch.setattr(inf, "frozen_meta", lambda name: meta)
        monkeypatch.setattr(inf, "check_same_dataset", lambda *a: None)
        monkeypatch.setattr(fr, "load_frozen_detector", lambda name, device: _StubHead().eval())
        monkeypatch.setattr(enc, "frozen_encoder_from_config", lambda e, device: _StubEncoder())
        monkeypatch.setattr(da, "select_msda", lambda m: "pytorch")
        info = {"wm_tag": "stub", "ckpt": "c", "ckpt_sha256": None, "pca_sha256": None, "grid": [32, 40],
                "beta_smoothl1": 0.1, "args_diff": {}, "missing_keys": [], "unexpected_keys": [], "hub_version": "h"}
        monkeypatch.setattr(fs, "load_foresight", lambda size, device: (_StubWM(32, 40), info))

        with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
            cfg = compose("wm_kaist_rollout", overrides=["device=cpu", "num_workers=0", "batch_size=1",
                                                         "msda=pytorch", "cluster.num_workers=0"])
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        monkeypatch.setattr(HydraConfig, "get", staticmethod(
            lambda: type("H", (), {"runtime": type("R", (), {"output_dir": str(run_dir)})})()))
        mod = _entry()
        mod.main.__wrapped__(cfg)

        out = next((tiny_test["root"].parents[1] / "output").glob("worldmodel/kaist/kaist_test_D_s4_c4f1/*/*/rollout"))
        # clip 0 (frames 3..19) cannot go back 2 steps; clip 1 (20..36) reads frames 12..28 and 36
        for h, first in ((2, 16), (3, 12)):
            maps = np.load(out / f"h{h}" / "thermal_l1maps.npz")
            assert list(maps["clip_id"]) == [1] and int(maps["horizon"]) == h
            assert maps["image_ids"].tolist() == [[60_000_000 + first + 4 * k for k in range(4)] + [60_000_036]]
            assert maps["l1map_pred"].shape == (1, 32, 40) and np.allclose(maps["l1_pred"], 0)  # black frames
            for cam, head in (("rgb", "kaist_dinopca_aug_rgb"), ("thermal", "kaist_dinopca_aug_ir")):
                for v in ("real", "pred", "copy_last"):
                    d = load_detections(out / f"h{h}" / "detections" / head / f"{cam}_{v}.json.gz")
                    assert d["n_images"] == 1 and [x["image_id"] for x in d["detections"]] == [60_000_036]
        res = (out / "wm_kaist_rollout.json").read_text()
        assert '"skipped_clip_ids": [\n    0\n  ]' in res and (run_dir / "wm_kaist_rollout.json").is_file()
        with pytest.raises(SystemExit, match="outputs exist"):
            mod.main.__wrapped__(cfg)
