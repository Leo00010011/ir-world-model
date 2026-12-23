"""DSERT-RoLL test inference (``projects/detection/infer_dsert.py``, 2026-12-14): synthetic CPU tests.

No real data, weights or GPU: frozen heads are fake ``meta.json`` files, the encoder and heads are stubs, the
dataset is ``test_dsert.make_dsert``'s synthetic release (test split = 1 sequence × 3 frames).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_dsert import SEQS, make_dsert

from irwm.utils.paths import repo_root

REPO = repo_root()
PROJECT = REPO / "projects" / "detection"
ENCODER = {"kind": "dinopca", "policy": "native", "attention": "sdpa", "precision": "fp16",
           "hub_version": "h", "encoder_tag": "dinopca_native"}


def _entry():
    spec = importlib.util.spec_from_file_location("detection_infer_dsert", PROJECT / "infer_dsert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_meta(ckpt: Path, name: str, *, num_classes: int = 2, dataset: str = "dsert",
               image_size: tuple[int, int] = (448, 560), policy: str = "native") -> None:
    from irwm.detection.frozen import FROZEN_MODALITY

    out = ckpt / "detection" / "frozen" / name
    out.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "modality": FROZEN_MODALITY[name], "dataset": dataset, "precision": "16-mixed",
            "source_ckpt": f"detection/slurm-1/{name}.ckpt", "epoch": 3, "global_step": 10, "val_metrics": None,
            "detector": {"num_classes": num_classes}, "encoder": {**ENCODER, "policy": policy},
            "image_size": list(image_size), "head_sha256": f"sha-{name}", "git": {"commit": "abc"},
            "created_at": "2026-12-14T00:00:00+00:00"}
    (out / "meta.json").write_text(json.dumps(meta))


FT2 = ["dsert_dinopca_ft2_rgb", "dsert_dinopca_ft2_ir"]


# ------------------------------------------------------------------------------------------------ planning
class TestPlan:
    def test_merge_bike_for(self):
        mod = _entry()
        assert mod.merge_bike_for({"a": 2, "b": 2}) is True
        assert mod.merge_bike_for({"a": 3}) is False
        with pytest.raises(ValueError, match="separate jobs"):
            mod.merge_bike_for({"a": 2, "b": 3})
        with pytest.raises(ValueError, match="separate jobs"):
            mod.merge_bike_for({"a": 1})

    def test_plan_ft2(self, irwm_env):
        for h in FT2:
            write_meta(irwm_env["ckpt"], h)
        p = _entry().plan(FT2)
        assert p["merge_bike"] is True and p["num_classes"] == 2 and p["encoder"]["policy"] == "native"
        assert tuple(p["image_size"]) == (448, 560)

    def test_plan_rejects(self, irwm_env):
        mod = _entry()
        write_meta(irwm_env["ckpt"], "dsert_dinopca_ft2_rgb")
        write_meta(irwm_env["ckpt"], "dsert_dinopca_aug_ir", num_classes=3)
        with pytest.raises(ValueError, match="separate jobs"):
            mod.plan(["dsert_dinopca_ft2_rgb", "dsert_dinopca_aug_ir"])
        with pytest.raises(ValueError, match="without repeats"):
            mod.plan(["dsert_dinopca_ft2_rgb"] * 2)
        with pytest.raises(ValueError, match="without repeats"):
            mod.plan([])
        write_meta(irwm_env["ckpt"], "kaist_dinopca_aug_rgb", dataset="kaist")
        with pytest.raises(ValueError, match="cross-dataset"):
            mod.plan(["kaist_dinopca_aug_rgb"])
        write_meta(irwm_env["ckpt"], "dsert_dinopca_aug2_rgb", policy="crop", image_size=(448, 448))
        with pytest.raises(ValueError, match="native"):
            mod.plan(["dsert_dinopca_aug2_rgb"])

    def test_camera_plan(self):
        cp = _entry().camera_plan
        assert cp(FT2) == {"rgb": ["dsert_dinopca_ft2_rgb"], "thermal": ["dsert_dinopca_ft2_ir"]}
        assert cp(["dsert_dinopca_ft2_ir"]) == {"thermal": ["dsert_dinopca_ft2_ir"]}
        assert cp(FT2, cross_modal=True) == {"rgb": FT2, "thermal": FT2}
        assert cp(["dsert_dinopca_ft2_rgb"], cross_modal=True) == {"rgb": ["dsert_dinopca_ft2_rgb"],
                                                                   "thermal": ["dsert_dinopca_ft2_rgb"]}
        assert cp(FT2, cross_modal=True, test_modalities=["thermal"]) == {"thermal": FT2}
        with pytest.raises(ValueError, match="test_modalities"):
            cp(FT2, test_modalities=["depth"])
        with pytest.raises(ValueError, match="unknown"):
            cp(["dsert_nope_rgb"])

    def test_config(self, irwm_env):
        with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
            cfg = compose("infer_dsert")
        assert list(cfg.heads) == FT2 and cfg.cross_modal is False and cfg.test_modalities is None
        assert cfg.split == "test" and cfg.overwrite is False and cfg.max_images is None


# ------------------------------------------------------------------------------- saved file and main
@pytest.fixture
def tiny(irwm_env, monkeypatch):
    import irwm.data.dsert as ds

    root = make_dsert(irwm_env["data"] / "dsert-roll")
    doc = ds.build_split_set_from_data(root)
    monkeypatch.setattr(ds, "load_split_set", lambda name=ds.SPLIT_SET: doc)
    for h in FT2:
        write_meta(irwm_env["ckpt"], h)
    return {"root": root, "doc": doc, **irwm_env}


def test_saved_file_carries_conditions(tiny, tmp_path):
    from irwm.data.dsert import DsertSplit
    from irwm.detection.inference import load_detections, save_detections

    split = DsertSplit.load("thermal", "test", merge_bike=True)
    (seq,) = [s for s, v in SEQS.items() if v[2] == "val"]  # dsert_v1 test = official val
    dets = [{"image_id": int(r.image_id), "category_id": 2, "bbox": [1.0, 2.0, 3.0, 4.0], "score": 0.5}
            for r in split.records]
    save_detections(tmp_path / "d.json.gz", dets, head="dsert_dinopca_ft2_ir", split=split)
    obj = load_detections(tmp_path / "d.json.gz")
    assert obj["dataset"] == "dsert" and obj["n_images"] == 3 and obj["detections"] == dets
    for im, r in zip(obj["images"], split.records):
        assert im["image_id"] == r.image_id and (im["width"], im["height"]) == (560, 448)
        assert (im["sequence"], im["weather"], im["light"]) == (seq, SEQS[seq][0], SEQS[seq][1])
        assert im["frame_idx"] == r.frame_idx and isinstance(im["frame_idx"], int)
        assert "video_id" not in im


class _StubEncoder:
    """``[B, 3, 448, 560]`` → ``[B, 8, 32, 40]``."""

    def encode(self, x):
        assert x.shape[1:] == (3, 448, 560)
        return x.mean((1, 2, 3)).view(-1, 1, 1, 1).expand(x.shape[0], 8, 32, 40).contiguous()


class _StubHead(torch.nn.Module):
    """One box per image: label 1 (pedestrian) at fixed encoder-frame px."""

    def forward(self, x, image_size):
        assert tuple(image_size) == (448, 560)
        return [{"boxes": torch.tensor([[10.0, 20.0, 66.0, 132.0]]), "scores": torch.tensor([0.7]),
                 "labels": torch.ones(1, dtype=torch.long)} for _ in range(x.shape[0])]


def test_main_end_to_end(tiny, monkeypatch, tmp_path):
    import irwm.detection.detrex_adapter as da
    import irwm.detection.frozen as fr
    import irwm.features.encoder as enc
    from hydra.core.hydra_config import HydraConfig
    from irwm.detection.inference import load_detections

    loaded = []
    monkeypatch.setattr(fr, "load_frozen_detector", lambda name, device: loaded.append(name) or _StubHead().eval())
    monkeypatch.setattr(enc, "frozen_encoder_from_config", lambda e, device: _StubEncoder())
    monkeypatch.setattr(da, "select_msda", lambda m: "pytorch")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
        cfg = compose("infer_dsert", overrides=["device=cpu", "num_workers=0", "batch_size=2", "msda=pytorch",
                                                "cluster.num_workers=0", "log_every=0"])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(HydraConfig, "get", staticmethod(
        lambda: type("H", (), {"runtime": type("R", (), {"output_dir": str(run_dir)})})()))
    mod = _entry()
    mod.main.__wrapped__(cfg)

    base = tiny["output"] / "detection" / "detections" / "dinopca_native"
    written = sorted(p.relative_to(base).as_posix() for p in base.rglob("*.json.gz"))
    assert written == ["dsert_dinopca_ft2_ir/thermal_test.json.gz", "dsert_dinopca_ft2_rgb/rgb_test.json.gz"]
    for h, cam in (("dsert_dinopca_ft2_rgb", "rgb"), ("dsert_dinopca_ft2_ir", "thermal")):
        d = load_detections(base / h / f"{cam}_test.json.gz")
        assert d["head"] == h and d["modality"] == cam and d["n_images"] == 3
        assert {x["category_id"] for x in d["detections"]} == {2}  # label 1 → pedestrian (merged map)
        # native policy is an identity on the 560x448 common-FOV frame: boxes stay in frame px
        assert d["detections"][0]["bbox"] == pytest.approx([10.0, 20.0, 56.0, 112.0])
        assert all(im["weather"] and im["light"] and im["sequence"] for im in d["images"])
    summary = json.loads((run_dir / "infer_dsert.json").read_text())
    assert summary["merge_bike"] is True and summary["device"]["slurm_job_id"] == "4242"
    assert summary["cameras"] == {"rgb": ["dsert_dinopca_ft2_rgb"], "thermal": ["dsert_dinopca_ft2_ir"]}
    assert set(summary["files"]["dsert_dinopca_ft2_rgb"]) == {"rgb"} and summary["files"]["dsert_dinopca_ft2_ir"]["thermal"]["sha256"]
    assert sum(summary["conditions"]["thermal"]["frames_per_condition"].values()) == 3
    with pytest.raises(FileExistsError):  # write-once
        mod.main.__wrapped__(cfg)


def test_launcher_dry_run():
    env = {**os.environ, "IRWM_OUTPUT_ROOT": os.environ.get("IRWM_OUTPUT_ROOT", "/tmp/irwm-test-out")}
    out = subprocess.run(["bash", "slurm/infer_dsert.sh", "ctcomp3", "--dry-run", "--", "max_images=8"], cwd=REPO,
                         capture_output=True, text=True, env=env, check=True).stdout
    lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
    assert len(lines) == 2
    rgb, ir = lines
    assert "IRWM_STAGE_DSERT_MODALITIES=rgb " in rgb and "heads=\\[dsert_dinopca_ft2_rgb\\]" in rgb
    assert "IRWM_STAGE_DSERT_MODALITIES=thermal " in ir and "heads=\\[dsert_dinopca_ft2_ir\\]" in ir
    for ln in (rgb, ir):
        assert "IRWM_STAGE_DATASETS=dsert-roll" in ln and "projects/detection/infer_dsert.py" in ln
        assert "max_images=8" in ln and "--time=90" in ln and "cross_modal" not in ln
    assert "dsert_dinopca_ft2_rgb (dry-run)" in out and "dsert_dinopca_ft2_ir (dry-run)" in out
