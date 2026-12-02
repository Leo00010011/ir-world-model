"""KAIST world-model clips (condition D) and the wm_kaist job: selection rule, serialisation, metrics, config, launcher."""

from __future__ import annotations

import importlib.util
import os
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from irwm.data.kaist_clips import (
    DEFAULT_KAIST_CLIP_SET,
    KaistClipSet,
    build_clip_set,
    max_disjoint,
    valid_starts_d,
)
from irwm.utils.paths import repo_root
from PIL import Image

REPO = repo_root()
PROJECT = REPO / "projects" / "detection"
HEADER = "% bbGt version=3\n"
BOX = "person 10 20 30 60 0 0 0 0 0 0 0\n"
IGNORE = "people 300 200 50 40 0 0 0 0 0 0 0\n"


def _entry():
    spec = importlib.util.spec_from_file_location("detection_wm_kaist", PROJECT / "wm_kaist.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRule:
    def test_valid_starts(self):
        # span 16: a target before frame 16 or beyond the video cannot end a clip
        assert valid_starts_d(40, 4, 5, {10, 19, 39, 40}) == [3, 23]
        assert valid_starts_d(40, 3, 5, {19}) == [7]

    def test_max_disjoint(self):
        # [3..19] kept, [5..21] overlaps, [20..36] starts right after the first clip's last frame
        assert max_disjoint([3, 5, 20, 36], 4, 5) == [3, 20]
        assert max_disjoint([], 4, 5) == []


@pytest.fixture
def tiny_test(irwm_env):
    """set06/V000 with 41 frames per camera. Annotated frames and their (lwir, visible) contents."""
    root = irwm_env["data"] / "kaist-cvpr15"
    paired = irwm_env["data"] / "kaist-paired" / "annotations"
    ann = {10: (BOX, BOX),            # too early for a 16-frame span
           19: (BOX, BOX),            # clip 0: 3..19
           21: (BOX, BOX),            # overlaps clip 0 -> dropped
           36: (IGNORE, IGNORE),      # ignore-class lines count as boxes (notebook rule): clip 1: 20..36
           39: (BOX, ""),             # no box in visible -> not a target
           40: ("", "")}              # negative frame
    img = Image.fromarray(np.zeros((512, 640, 3), np.uint8))
    for cam in ("lwir", "visible"):
        d = root / "images" / "set06" / "V000" / cam
        d.mkdir(parents=True)
        for f in range(41):
            img.save(d / f"I{f:05d}.jpg")
        a = paired / "set06" / "V000" / cam
        a.mkdir(parents=True)
        for f, lines in ann.items():
            (a / f"I{f:05d}.txt").write_text(HEADER + lines[0 if cam == "lwir" else 1])
    for s in ("set07", "set08", "set09", "set10", "set11"):
        (root / "images" / s).mkdir(parents=True)
    return {"root": root, "paired": paired}


class TestClipSet:
    def test_build(self, tiny_test):
        cs = build_clip_set(root=tiny_test["root"], paired_root=tiny_test["paired"])
        assert cs.name == DEFAULT_KAIST_CLIP_SET and cs.condition == "D"
        assert [c.frames for c in cs] == [(3, 7, 11, 15, 19), (20, 24, 28, 32, 36)]
        assert [c.clip_id for c in cs] == [0, 1] and cs[0].time_of_day == "day"
        assert cs[0].target_image_id == 60_000_019 and cs.target_image_ids() == [60_000_019, 60_000_036]
        assert cs[1].file_name(0, "thermal") == "images/set06/V000/lwir/I00020.jpg"
        assert cs[1].file_name(4, "rgb") == "images/set06/V000/visible/I00036.jpg"

    def test_roundtrip(self, tiny_test, tmp_path):
        cs = build_clip_set(root=tiny_test["root"], paired_root=tiny_test["paired"])
        _, txt = cs.save(tmp_path)
        assert KaistClipSet.load(cs.name, tmp_path) == cs
        lines = txt.read_text().split()
        assert len(lines) == 10 and lines[0] == "set06/V000/I00003" and lines == sorted(lines)

    def test_committed_set(self):
        cs = KaistClipSet.load()
        assert len(cs) == 1400 and cs.stride == 4 and cs.clip_len == 5
        assert all(c.frames[-1] % 20 == 19 and np.all(np.diff(c.frames) == 4) for c in cs)
        assert len(set(cs.target_image_ids())) == len(cs)
        txt = (REPO / "lib/irwm/data/clip_sets" / f"{cs.name}_frames.txt").read_text().split()
        assert txt == cs.frame_entries() and len(txt) == 5 * len(cs)


class TestJob:
    def test_metrics(self):
        g = torch.Generator().manual_seed(0)
        x, real = torch.randn(3, 4, 5, 16, generator=g), torch.randn(3, 4, 5, 16, generator=g)
        m = _entry().per_clip_metrics(x, real, beta=0.5)
        assert m["map"].shape == (3, 4, 5)
        torch.testing.assert_close(m["map"], (x - real).abs().mean(-1))
        for b in range(3):
            torch.testing.assert_close(m["l1"][b], F.l1_loss(x[b], real[b]))
            torch.testing.assert_close(m["smoothl1"][b], F.smooth_l1_loss(x[b], real[b], beta=0.5))
            torch.testing.assert_close(m["cos"][b], F.cosine_similarity(x[b], real[b], dim=-1).mean())

    def test_config(self, irwm_env):
        with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
            cfg = compose("wm_kaist")
        assert cfg.clip_set == DEFAULT_KAIST_CLIP_SET and list(cfg.variants) == ["real", "pred", "copy_last"]
        assert list(cfg.heads.rgb) == ["kaist_dinopca_aug_rgb"] and list(cfg.heads.thermal) == ["kaist_dinopca_aug_ir"]
        with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
            bad = compose("wm_kaist", overrides=["variants=[real,future]"])
        with pytest.raises(ValueError, match="variants"):
            _entry().plan(bad)

    def test_launcher_dry_run(self):
        out = subprocess.run(["bash", "slurm/wm_kaist.sh", "ctcomp3", "max_clips=4"], cwd=REPO, capture_output=True,
                             text=True, env={**os.environ, "IRWM_SUBMIT_DRY_RUN": "1"}, check=True).stdout
        (line,) = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert "IRWM_STAGE_DATA=1" in line and "kaist_test_D_s4_c4f1_frames.txt" in line
        assert "IRWM_STAGE_KAIST_ANN_LIST=test-all-20.txt" in line and "projects/detection/wm_kaist.py" in line
        assert "max_clips=4" in line and "--time=60" in line


@pytest.mark.data
class TestRealData:
    def test_committed_set_matches_dataset(self):
        from irwm.data.kaist import KaistSplit
        from irwm.utils.paths import load_env

        load_env()
        cs = build_clip_set()
        assert cs == KaistClipSet.load()  # the committed file is the notebook's condition D, 5 Hz
        for cam in ("rgb", "thermal"):
            split = KaistSplit.load(cam, "test").subset(cs.target_image_ids())  # KeyError if a target is unlabeled
            assert all(len(r.boxes) + len(r.ignore_boxes) > 0 for r in split.records)

    def test_foresight_masks_the_target(self):
        """Gate on the real checkpoint (cluster): the target slot never changes the forecast; equals one_step."""
        from irwm.utils.paths import load_env
        from irwm.worldmodel.foresight import load_foresight, predict_next
        from irwm.worldmodel.reference import one_step

        load_env()
        model, info = load_foresight((448, 560))
        assert info["grid"] == [32, 40] and not [k for k in info["missing_keys"] if k.startswith("maskvit.")]
        win = torch.randn(1, 5, 32, 40, 1152, generator=torch.Generator().manual_seed(0))
        other = win.clone()
        other[:, -1] = torch.randn(1, 32, 40, 1152)
        a, _ = predict_next(model, win, autocast=False)
        b, _ = predict_next(model, other, autocast=False)
        ref, _ = one_step(model, win.clone())
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, ref.float(), rtol=0, atol=0)


class _StubWM:
    """Stands in for ``Dino_f``: forecast = mean of the 4 context frames; the masked target slot is ignored."""

    sequence_length = 5

    def __init__(self, h: int, w: int) -> None:
        self.shape = (5, h, w)

    def get_mask_tokens(self, x, mode, mask_frames):
        assert mode == "full_mask" and mask_frames == 1
        return x.clone(), torch.zeros(x.shape[:4], dtype=torch.bool)

    def forward(self, x, masked, mask):
        out = masked.clone()
        out[:, -1] = masked[:, :-1].mean(1)
        return torch.tensor(0.0), out


class _StubEncoder:
    """``[B, 3, 448, 560]`` → ``[B, 32, 40, 8]``: channel c = mean pixel of the image + c."""

    def encode_pca(self, x):
        base = x.mean((1, 2, 3)).view(-1, 1, 1, 1)
        return base + torch.arange(8.0).view(1, 1, 1, 8).expand(x.shape[0], 32, 40, 8)


class _StubHead(torch.nn.Module):
    def forward(self, x, image_size):
        assert x.shape[1:] == (8, 32, 40) and tuple(image_size) == (448, 560)
        return [{"boxes": torch.tensor([[0.0, 0.0, 56.0, 112.0]]), "scores": x[i, 0, :1, 0].sigmoid(),
                 "labels": torch.zeros(1, dtype=torch.long)} for i in range(x.shape[0])]


class TestMainStubbed:
    def test_end_to_end(self, tiny_test, monkeypatch, tmp_path):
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
            cfg = compose("wm_kaist", overrides=["device=cpu", "num_workers=0", "batch_size=1", "msda=pytorch",
                                                 "cluster.num_workers=0"])
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        monkeypatch.setattr(HydraConfig, "get", staticmethod(lambda: type("H", (), {"runtime": type("R", (), {"output_dir": str(run_dir)})})()))
        mod = _entry()
        mod.main.__wrapped__(cfg)

        out = next((tiny_test["root"].parents[1] / "output").glob("worldmodel/kaist/kaist_test_D_s4_c4f1/*/*"))
        maps = np.load(out / "thermal_l1maps.npz")
        assert maps["l1map_pred"].shape == (2, 32, 40) and list(maps["clip_id"]) == [0, 1]
        assert maps["image_ids"][:, -1].tolist() == [60_000_019, 60_000_036]
        # all-black frames: every frame encodes alike, so pred == copy_last == real
        assert np.allclose(maps["l1map_pred"], 0) and np.allclose(maps["l1_pred"], 0) and np.allclose(maps["cos_pred"], 1, atol=1e-5)
        for cam in ("rgb", "thermal"):
            for v in ("real", "pred", "copy_last"):
                head = "kaist_dinopca_aug_rgb" if cam == "rgb" else "kaist_dinopca_aug_ir"
                d = load_detections(out / "detections" / head / f"{cam}_{v}.json.gz")
                assert d["n_images"] == 2 and [x["image_id"] for x in d["detections"]] == [60_000_019, 60_000_036]
                assert d["detections"][0]["bbox"] == pytest.approx([0.0, 0.0, 64.0, 128.0])
        assert (out / "wm_kaist.json").is_file() and (run_dir / "wm_kaist.json").is_file()
        with pytest.raises(SystemExit, match="outputs exist"):
            mod.main.__wrapped__(cfg)
