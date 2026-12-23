"""DSERT world-model roll-outs (2026-12-14): clip-set rule, frame layout incl. horizon 1, planning, output paths,
camera separation, launcher, and a stubbed end-to-end job on a tiny synthetic DSERT test split."""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from irwm.data.dsert_clips import (
    DEFAULT_DSERT_CLIP_SET,
    DsertClip,
    DsertClipSet,
    build_clip_set,
    candidate_targets,
    clip_set_name,
)
from PIL import Image
from test_dsert import _annos, _calibration
from test_wm_kaist import PROJECT, REPO, _StubEncoder, _StubHead, _StubWM

VEH = ("Vehicle", 1, [400, 300, 200, 100], [100, 100, 60, 30], [20.0, 0.0, 0.0])  # inside both common-FOV crops
RGB_ONLY = ("Pedestrian", 2, [600, 300, 50, 100], [0, 0, 0, 0], [8.0, 0.0, 0.0])    # hidden in thermal
TH_ONLY = ("Bike", 3, [0, 0, 0, 0], [200, 100, 20, 20], [5.0, 0.0, 0.0])            # hidden in rgb
SEQ_A, SEQ_B = "Clear/2025_04_01_16_03_50", "Fog/2025_04_16_06_45_43"


def _entry():
    spec = importlib.util.spec_from_file_location("detection_wm_dsert_rollout", PROJECT / "wm_dsert_rollout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_test_split(root: Path, objects: dict[str, list[list]], lights: dict[str, tuple[str, str]],
                    images: bool = False) -> dict:
    """A DSERT release with only test sequences; ``objects[seq][frame]`` = the frame's objects. Returns the split
    set document (``sequences`` / ``splits``) for ``DsertSplit.load(split_set=...)``."""
    for s, frames in objects.items():
        d = root / s
        (d / "rectified_crop_RGB_L").mkdir(parents=True)
        (d / "rectified_THERMAL_L").mkdir()
        info = []
        for i, objs in enumerate(frames):
            info.append({"time_stamp": 1_743_489_219_000_000_000 + i * 100_000_000, "sample_idx": i,
                         "frame_idx": f"{i:04d}", "sequence_name": s.split("/")[1],
                         "sensor": {"rgb_left_path": f"{s}/rectified_crop_RGB_L/{i:04d}.jpg",
                                    "thermal_left_path": f"{s}/rectified_THERMAL_L/{i:04d}.png"},
                         "pose": np.eye(4), "annos": _annos(objs)})
            if images:
                Image.fromarray(np.zeros((1200, 1920, 3), np.uint8)).save(d / "rectified_crop_RGB_L" / f"{i:04d}.jpg")
                Image.fromarray(np.zeros((384, 480, 3), np.uint8)).save(d / "rectified_THERMAL_L" / f"{i:04d}.png")
        weather, light = lights[s]
        with open(d / "label.pkl", "wb") as f:
            pickle.dump({"meta": {"weather": weather, "light": light, "sequence_len": len(frames),
                                  "calibration": _calibration()}, "info": info}, f)
    seqs = sorted(objects)
    return {"split_set": "dsert_v1", "sequences": seqs, "splits": {"train": [], "val": [], "test": seqs}}


def _tiny(root: Path, images: bool = False) -> dict:
    """SEQ_A: 20 frames, targets 12 (both cameras) and 17 (rgb only -> dropped). SEQ_B: 13 frames, target 12
    (thermal box only on the context frames, both on the target)."""
    a = [[VEH] for _ in range(20)]
    a[17] = [RGB_ONLY]
    b = [[TH_ONLY] for _ in range(13)]
    b[12] = [VEH, TH_ONLY]
    return make_test_split(root, {SEQ_A: a, SEQ_B: b},
                           {SEQ_A: ("Clear", "Normal"), SEQ_B: ("Fog", "Over_Expose")}, images)


class TestClipRule:
    def test_candidates(self):
        # span (3 + 4 - 1) * 2 = 12: targets 12, 17 of a 20-frame sequence; window T-12..T must be labelled
        assert candidate_targets(range(20), 2, 4, 3, 5) == [12, 17]
        assert candidate_targets(range(12), 2, 4, 3, 5) == []
        assert candidate_targets(range(3, 20), 2, 4, 3, 5) == [15]  # counted from the first labelled frame
        assert candidate_targets([f for f in range(20) if f != 7], 2, 4, 3, 5) == [12]  # 7 = 17 - 5*2 missing
        assert candidate_targets(range(20), 2, 4, 1, 3) == [8, 11, 14, 17]
        with pytest.raises(ValueError):
            candidate_targets(range(20), 0, 4, 3, 5)

    def test_name(self):
        assert clip_set_name() == DEFAULT_DSERT_CLIP_SET == "dsert_test_s2_c4h3"
        assert clip_set_name(target_every=3) == "dsert_test_s2_c4h3_e3"

    def test_build_and_roundtrip(self, tmp_path):
        root = tmp_path / "dsert-roll"
        doc = _tiny(root)
        cs = build_clip_set(root=root, split_set=doc)
        assert cs.name == DEFAULT_DSERT_CLIP_SET and cs.clip_len == 7 and cs.split_set == "dsert_v1"
        assert [(c.sequence, c.target_frame) for c in cs] == [(SEQ_A, 12), (SEQ_B, 12)]  # A/17 rgb-only: dropped
        a, b = cs
        assert a.frames == (0, 2, 4, 6, 8, 10, 12) and (a.weather, a.light) == ("Clear", "Normal")
        assert a.image_ids == tuple(1000 + f for f in a.frames) and b.target_image_id == 2012
        assert (b.weather, b.light) == ("Fog", "Over_Expose") and b.clip_id == 1
        assert a.image_id_at(0, 2) == 1012 and a.image_id_at(6, 2) == 1000
        with pytest.raises(ValueError):
            a.image_id_at(7, 2)
        assert cs.target_image_ids() == [1012, 2012]
        path = cs.save(tmp_path / "sets")
        assert DsertClipSet.load(cs.name, tmp_path / "sets") == cs
        assert json.loads(path.read_text())["n_clips"] == 2
        assert cs.head(1).clips == cs.clips[:1] and cs.head(1).name == cs.name

    def test_committed_set(self):
        cs = DsertClipSet.load()
        assert cs.name == DEFAULT_DSERT_CLIP_SET and (cs.stride, cs.n_context, cs.max_horizon) == (2, 4, 3)
        assert len(cs) == 936 and len({c.sequence for c in cs}) == 58
        assert len(set(cs.target_image_ids())) == len(cs)
        for c in cs:
            assert np.all(np.diff(c.frames) == 2) and len(c.frames) == 7 and c.frames[0] >= 0
            assert [i - c.image_ids[0] for i in c.image_ids] == [f - c.frames[0] for f in c.frames]


class TestLayout:
    def test_horizons_1_2_3(self):
        lay = _entry().frame_layout([1, 2, 3])  # wm_kaist_rollout's, reused unchanged
        assert lay["ctx"] == {1: [4, 3, 2, 1], 2: [5, 4, 3, 2], 3: [6, 5, 4, 3]}
        assert lay["encode"] == [6, 5, 4, 3, 2, 1, 0]  # T-12 .. T at stride 2: 7 frames per clip

    def test_check_horizons(self):
        mod = _entry()
        assert mod.check_horizons([3, 1, 2]) == [1, 2, 3]
        for bad in ([], [0, 1], [1, 1]):
            with pytest.raises(ValueError, match="horizons"):
                mod.check_horizons(bad)


def _meta(num_classes=2, policy="native", dataset="dsert"):
    return {"encoder": {"kind": "dinopca", "policy": policy, "attention": "sdpa"}, "image_size": [448, 560],
            "precision": "16-mixed", "detector": {"num_classes": num_classes}, "modality": "rgb", "head_sha256": "x",
            "dataset": dataset, "epoch": 1, "source_ckpt": "s"}


def _cfg(overrides=()):
    with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
        return compose("wm_dsert_rollout", overrides=list(overrides))


class TestPlan:
    def test_config(self, irwm_env):
        cfg = _cfg()
        assert cfg.clip_set == DEFAULT_DSERT_CLIP_SET and list(cfg.horizons) == [1, 2, 3]
        assert list(cfg.cameras) == ["rgb", "thermal"] and list(cfg.variants) == ["real", "pred", "copy_last"]
        assert list(cfg.heads.rgb) == ["dsert_dinopca_ft2clean_rgb"]
        assert list(cfg.heads.thermal) == ["dsert_dinopca_ft2clean_ir"]
        assert cfg.bike == "ignore" and cfg.tag == "ft2clean" and cfg.project == "worldmodel"
        assert cfg.zscore.max_frames is None and list(cfg.zscore.exclude_sequences) == []

    def test_cameras(self, irwm_env):
        mod = _entry()
        assert mod.selected_cameras(_cfg(["cameras=thermal"])) == ["thermal"]
        assert mod.selected_cameras(_cfg(["cameras=[rgb]"])) == ["rgb"]
        for bad in ("cameras=lwir", "cameras=[rgb,rgb]", "cameras=[]"):
            with pytest.raises(ValueError, match="cameras"):
                mod.selected_cameras(_cfg([bad]))

    def test_plan(self, irwm_env, monkeypatch):
        import irwm.detection.frozen as fr
        import irwm.detection.inference as inf

        metas = {}
        monkeypatch.setattr(fr, "frozen_meta", lambda name: metas[name])
        monkeypatch.setattr(inf, "frozen_meta", lambda name: metas[name])
        mod = _entry()
        metas.update(dsert_dinopca_ft2_rgb=_meta(), dsert_dinopca_ft2_ir=_meta())
        ft2 = ["heads.rgb=[dsert_dinopca_ft2_rgb]", "heads.thermal=[dsert_dinopca_ft2_ir]"]
        p = mod.plan(_cfg(["cameras=thermal", "bike=merge", *ft2]))
        assert p["heads"] == {"thermal": ["dsert_dinopca_ft2_ir"]} and p["merge_bike"] and p["num_classes"] == 2
        assert p["horizons"] == [1, 2, 3] and p["bike"] == "merge" and not p["ignore_bike"]
        p = mod.plan(_cfg(["cameras=thermal", *ft2]))  # default bike: ignore (ft2clean convention)
        assert p["ignore_bike"] and not p["merge_bike"]
        with pytest.raises(ValueError, match="bike"):
            mod.plan(_cfg(["cameras=thermal", "bike=null", *ft2]))
        metas["dsert_dinopca_ft2_ir"] = _meta(3)
        p = mod.plan(_cfg(["cameras=thermal", "bike=null", *ft2]))  # 3-class: bike is a class, bike setting unused
        assert p["bike"] == "class" and not p["merge_bike"] and not p["ignore_bike"]
        with pytest.raises(ValueError, match="2-class"):
            mod.plan(_cfg(ft2))  # 2-class rgb + 3-class thermal
        metas["dsert_dinopca_ft2_ir"] = _meta(dataset="kaist")
        with pytest.raises(ValueError, match="cannot be scored"):
            mod.plan(_cfg(["cameras=thermal", *ft2]))
        metas["dsert_dinopca_ft2_ir"] = _meta()
        with pytest.raises(ValueError, match="no heads"):
            mod.plan(_cfg(["cameras=thermal", "heads.thermal=[]"]))
        with pytest.raises(ValueError, match="variants"):
            mod.plan(_cfg(["variants=[real,future]", *ft2]))

    def test_output_paths_never_shared(self, tmp_path):
        mod = _entry()
        hs, vs = [1, 2, 3], ["real", "pred", "copy_last"]
        rgb = mod.output_paths(tmp_path, "rgb", ["dsert_dinopca_ft2_rgb"], hs, vs)
        th = mod.output_paths(tmp_path, "thermal", ["dsert_dinopca_ft2_ir"], hs, vs)
        files = {c: [*p["maps"].values(), *p["dets"].values(), p["json"]] for c, p in (("rgb", rgb), ("th", th))}
        assert not set(files["rgb"]) & set(files["th"])
        assert len(files["rgb"]) == 3 + 9 + 1
        assert rgb["stats"] == tmp_path / "feature_stats_rgb.npz" and th["stats"] != rgb["stats"]
        assert rgb["maps"][2] == tmp_path / "h2" / "rgb_l1maps.npz"
        assert th["dets"][3, "dsert_dinopca_ft2_ir", "copy_last"] == \
            tmp_path / "h3" / "detections" / "dsert_dinopca_ft2_ir" / "thermal_copy_last.json.gz"
        assert rgb["json"].name == "wm_dsert_rollout_rgb.json"
        # even the same head name on both cameras cannot collide (the camera is in every file name)
        same = mod.output_paths(tmp_path, "thermal", ["dsert_dinopca_ft2_rgb"], hs, vs)
        assert not set(rgb["dets"].values()) & set(same["dets"].values())
        assert mod.run_name("dsert_test_s2_c4h3", None) == "dsert_test_s2_c4h3"
        assert mod.run_name("dsert_test_s2_c4h3", 16) == "dsert_test_s2_c4h3-first16"

    def test_summarise(self):
        arrs = {"l1_pred": np.array([1.0, 2.0, 3.0]), "ref_loss": np.array([0.5, 0.5, 0.5]),
                "l1map_pred": np.zeros((3, 2, 2), np.float32)}
        s = _entry().summarise(arrs, np.array(["Clear", "Fog", "Clear"]), np.array(["Normal", "HDR", "HDR"]))
        assert s["all"] == {"l1_pred": 2.0, "ref_loss": 0.5, "n_clips": 3}
        assert s["weather=Clear"]["l1_pred"] == 2.0 and s["weather=Fog"]["n_clips"] == 1
        assert s["light=HDR"]["l1_pred"] == 2.5


class TestLauncher:
    def _run(self, *args):
        return subprocess.run(["bash", "slurm/wm_dsert_rollout.sh", "ctcomp3", *args], cwd=REPO, capture_output=True,
                              text=True, env={**os.environ})

    def test_dry_run_one_job_per_camera(self):
        res = self._run("--dry-run", "--", "max_clips=4")
        assert res.returncode == 0, res.stderr
        lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[dry-run")]
        assert len(lines) == 2
        for line, cam in zip(lines, ("rgb", "thermal")):
            assert line.startswith(f"[dry-run {cam}]") and f"IRWM_STAGE_DSERT_MODALITIES={cam}" in line
            assert "IRWM_STAGE_DATASETS=dsert-roll" in line and f"cameras={cam} " in line
            assert "projects/detection/wm_dsert_rollout.py" in line and "--time=150" in line and "max_clips=4" in line
            assert f"--job-name=irwm-wm_dsert_rollout-{cam}" in line
        assert res.stdout.rstrip().splitlines()[-2:] == ["rgb (dry-run)", "thermal (dry-run)"]

    def test_one_camera_and_errors(self):
        res = self._run("--cameras", "ir", "--dry-run")
        assert res.returncode == 0 and len([ln for ln in res.stdout.splitlines() if ln.startswith("[dry-run")]) == 1
        assert "IRWM_STAGE_DSERT_MODALITIES=thermal" in res.stdout
        assert self._run("--cameras", "lwir", "--dry-run").returncode == 2
        assert self._run("--dry-run", "--", "cameras=rgb").returncode == 2


class TestMainStubbed:
    def test_end_to_end_per_camera(self, irwm_env, monkeypatch, tmp_path):
        import irwm.data.dsert as ds
        import irwm.data.dsert_clips as dc
        import irwm.detection.detrex_adapter as da
        import irwm.detection.frozen as fr
        import irwm.detection.inference as inf
        import irwm.features.encoder as enc
        import irwm.worldmodel.foresight as fs
        from hydra.core.hydra_config import HydraConfig
        from irwm.detection.inference import load_detections

        doc = _tiny(irwm_env["data"] / "dsert-roll", images=True)
        monkeypatch.setattr(ds, "load_split_set", lambda name=None: doc)
        build_clip_set(split_set=doc).save(tmp_path / "sets")
        monkeypatch.setattr(dc, "CLIP_SETS_DIR", tmp_path / "sets")
        # frozen metas are stubbed; check_same_dataset / save_detections run for real on a DsertSplit
        monkeypatch.setattr(fr, "frozen_meta", lambda name: _meta())
        monkeypatch.setattr(inf, "frozen_meta", lambda name: _meta())
        monkeypatch.setattr(fr, "load_frozen_detector", lambda name, device: _StubHead().eval())
        monkeypatch.setattr(enc, "frozen_encoder_from_config", lambda e, device: _StubEncoder())
        monkeypatch.setattr(da, "select_msda", lambda m: "pytorch")
        info = {"wm_tag": "stub", "ckpt": "c", "ckpt_sha256": None, "pca_sha256": None, "grid": [32, 40],
                "beta_smoothl1": 0.1, "args_diff": {}, "missing_keys": [], "unexpected_keys": [], "hub_version": "h"}
        monkeypatch.setattr(fs, "load_foresight", lambda size, device: (_StubWM(32, 40), info))
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        monkeypatch.setattr(HydraConfig, "get", staticmethod(
            lambda: type("H", (), {"runtime": type("R", (), {"output_dir": str(run_dir)})})()))
        mod = _entry()
        base = ["device=cpu", "num_workers=0", "batch_size=1", "msda=pytorch", "cluster.num_workers=0"]

        mod.main.__wrapped__(_cfg([*base, "cameras=rgb"]))
        out = next((irwm_env["output"]).glob("worldmodel/dsert/dsert_test_s2_c4h3/*/*/ft2clean"))
        assert sorted(p.name for p in out.iterdir()) == ["feature_stats_rgb.npz", "h1", "h2", "h3",
                                                         "wm_dsert_rollout_rgb.json"]
        st = np.load(out / "feature_stats_rgb.npz")
        assert st["groups"].tolist() == [SEQ_A, SEQ_B] and st["group_frames"].tolist() == [20, 13]
        assert int(st["n_frames"]) == 33 and int(st["n_tokens"]) == 33 * 32 * 40 and st["group_used"].all()
        # stub features of identical black frames: channel c == (normalised pixel mean) + c -> std 0 (clamped)
        assert np.allclose(np.diff(st["mean"]), 1.0) and np.allclose(st["std"], 1e-6)
        assert str(st["camera"]) == "rgb" and str(st["split"]) == "test"
        assert not list(out.rglob("thermal_*"))  # the rgb job writes nothing of the thermal camera
        for h in (1, 2, 3):
            maps = np.load(out / f"h{h}" / "rgb_l1maps.npz")
            assert int(maps["horizon"]) == h and maps["clip_id"].tolist() == [0, 1]
            assert maps["image_ids"].tolist() == [[1012 - 2 * o for o in range(h + 3, h - 1, -1)] + [1012],
                                                  [2012 - 2 * o for o in range(h + 3, h - 1, -1)] + [2012]]
            assert maps["l1map_pred"].shape == (2, 32, 40) and np.allclose(maps["l1_pred"], 0)  # black frames
            assert maps["weather"].tolist() == ["Clear", "Fog"] and maps["light"].tolist() == ["Normal", "Over_Expose"]
            assert maps["sequence"].tolist() == [SEQ_A, SEQ_B] and "time_of_day" not in maps
            assert maps["l1zmap_pred"].shape == (2, 32, 40) and maps["l1ch_copy_last"].shape == (2, 8)
            for k in ("l1z_pred", "l1z_copy_last", "l1z_mean"):  # fp32 rounding / the clamped 1e-6 std of the stub
                assert np.allclose(maps[k], 0, atol=1e-2)
            assert maps["cosz_pred"].shape == (2,)
            for v in ("real", "pred", "copy_last"):
                d = load_detections(out / f"h{h}" / "detections" / "dsert_dinopca_ft2clean_rgb" / f"rgb_{v}.json.gz")
                assert d["dataset"] == "dsert" and d["modality"] == "rgb" and d["split"] == "test"
                assert d["head"] == "dsert_dinopca_ft2clean_rgb"
                assert [im["image_id"] for im in d["images"]] == [1012, 2012]
                assert [x["image_id"] for x in d["detections"]] == [1012, 2012]
                assert d["detections"][0]["bbox"] == pytest.approx([0.0, 0.0, 56.0, 112.0])  # native: identity
                assert d["detections"][0]["category_id"] == 1
        res = json.loads((out / "wm_dsert_rollout_rgb.json").read_text())
        assert res["camera"] == "rgb" and res["ignore_bike"] and not res["merge_bike"] and res["bike"] == "ignore"
        assert res["class_names"] == ["vehicle", "pedestrian"] and res["tag"] == "ft2clean"
        assert res["zscore"]["n_frames"] == 33 and res["zscore"]["n_sequences"] == 2
        assert res["zscore"]["stats"].endswith("ft2clean/feature_stats_rgb.npz")
        assert "l1z_pred" in res["summary"]["h1"]["all"] and "l1ch_pred" not in res["summary"]["h1"]["all"]
        assert res["horizons"] == [1, 2, 3] and res["encoded_offsets"] == [6, 5, 4, 3, 2, 1, 0]
        assert res["summary"]["h3"]["weather=Fog"]["n_clips"] == 1 and res["timing"]["n_forecasts"] == 12
        assert (run_dir / "wm_dsert_rollout_rgb.json").is_file()

        mod.main.__wrapped__(_cfg([*base, "cameras=thermal"]))  # the other camera: no conflict with rgb's files
        assert (out / "wm_dsert_rollout_thermal.json").is_file()
        d = load_detections(out / "h2" / "detections" / "dsert_dinopca_ft2clean_ir" / "thermal_pred.json.gz")
        assert d["modality"] == "thermal" and d["n_images"] == 2
        with pytest.raises(SystemExit, match="outputs exist"):
            mod.main.__wrapped__(_cfg([*base, "cameras=rgb"]))
        mod.main.__wrapped__(_cfg([*base, "cameras=rgb", "overwrite=true"]))

        mod.main.__wrapped__(_cfg([*base, "max_clips=1", "zscore.max_frames=5",  # smoke: both cameras, own dir
                                   f"zscore.exclude_sequences=[{SEQ_B}]"]))
        smoke = next((irwm_env["output"]).glob("worldmodel/dsert/dsert_test_s2_c4h3-first1/*/*/ft2clean"))
        st = np.load(smoke / "feature_stats_thermal.npz")
        assert st["group_frames"].tolist() == [5, 0] and st["group_used"].tolist() == [True, False]
        assert st["excluded_sequences"].tolist() == [SEQ_B]
        with pytest.raises(ValueError, match="exclude_sequences"):
            mod.main.__wrapped__(_cfg([*base, "max_clips=1", "overwrite=true", "zscore.exclude_sequences=[Fog/x]"]))
        assert np.load(smoke / "h1" / "thermal_l1maps.npz")["clip_id"].tolist() == [0]
        assert {p.name for p in smoke.glob("*.json")} == {"wm_dsert_rollout_rgb.json", "wm_dsert_rollout_thermal.json"}


@pytest.mark.data
def test_committed_set_matches_dataset():
    """The committed clip set is the rule applied to the real DSERT labels; every target has boxes in both cameras."""
    from irwm.data.dsert import DsertSplit
    from irwm.utils.paths import load_env

    load_env()
    cs = build_clip_set()
    assert cs == DsertClipSet.load()
    for cam in ("rgb", "thermal"):
        split = DsertSplit.load(cam, "test", merge_bike=True)  # every visible box counts (bike too)
        assert all(len(r.boxes) > 0 for r in split.subset(cs.target_image_ids()).records)
        known = set(split.image_ids().tolist())
        assert all(i in known for c in cs for i in c.image_ids)


def test_clip_is_frozen_dataclass():
    c = DsertClip(0, SEQ_A, "Clear", "Normal", (0, 2, 4, 6, 8, 10, 12), tuple(range(1000, 1013, 2)))
    assert c.target_frame == 12 and c.target_image_id == 1012


class TestChannelStats:
    def test_pooled_matches_numpy_and_regroups(self):
        import torch
        from irwm.features.channel_stats import ChannelStats, pool

        g = torch.Generator().manual_seed(0)
        a = torch.randn(3, 2, 4, 5, generator=g) * torch.tensor([1.0, 2, 3, 4, 5]) + 7
        b = torch.randn(2, 2, 4, 5, generator=g) * 0.5 - 1
        cs = ChannelStats(["A", "B", "C"], 5)
        cs.update(a, ["A"] * 3)
        cs.update(b, ["B", "B"])
        st = cs.arrays()
        ref = torch.cat([a, b]).reshape(-1, 5).double().numpy()
        assert np.allclose(st["mean"], ref.mean(0)) and np.allclose(st["std"], ref.std(0))
        assert st["group_frames"].tolist() == [3, 2, 0] and int(st["n_tokens"]) == 5 * 8
        m, sd = pool(st["group_tokens"], st["group_sum"], st["group_sumsq"], keep=[True, False, False])
        only_a = a.reshape(-1, 5).double().numpy()
        assert np.allclose(m, only_a.mean(0)) and np.allclose(sd, only_a.std(0))
        with pytest.raises(ValueError, match="no tokens"):
            pool(st["group_tokens"], st["group_sum"], st["group_sumsq"], keep=[False, False, True])
        with pytest.raises(ValueError):
            cs.update(a, ["A"])

    def test_zscore_metrics(self):
        import torch
        from irwm.features.channel_stats import zscore_metrics

        g = torch.Generator().manual_seed(1)
        x, r = torch.randn(2, 3, 4, 6, generator=g), torch.randn(2, 3, 4, 6, generator=g)
        mean, std = torch.randn(6, generator=g), torch.rand(6, generator=g) + 0.5
        z = zscore_metrics(x, r, mean, std)
        # the mean cancels in the L1: |z(x) - z(r)| = |x - r| / std; l1ch re-normalises to the same number offline
        assert torch.allclose(z["l1"], ((x - r).abs() / std).mean((1, 2, 3)), atol=1e-6)
        assert torch.allclose(z["l1"], (z["l1ch"] / std).mean(1), atol=1e-6)
        assert torch.allclose(z["map"].mean((1, 2)), z["l1"], atol=1e-6) and z["map"].shape == (2, 3, 4)
        assert torch.allclose(z["l1_mean"], ((r - mean) / std).abs().mean((1, 2, 3)), atol=1e-6)
        assert torch.allclose(zscore_metrics(r, r, mean, std)["cos"], torch.ones(2), atol=1e-6)
        # the cosine is not invariant to the mean shift, unlike the L1
        z0 = zscore_metrics(x, r, torch.zeros(6), std)
        assert torch.allclose(z0["l1"], z["l1"], atol=1e-6) and not torch.allclose(z0["cos"], z["cos"])
