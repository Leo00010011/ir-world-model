"""CMHT detector training (2026-12-07): train_cmht configs, frozen head names, the SLURM launcher and the
``cmht-frames`` staging entry. The data path itself (readers, data module, ignore regions) is in test_cmht.py.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess

import pytest
from hydra import compose, initialize_config_dir

from irwm.utils.paths import repo_root

REPO = repo_root()
PROJECT = REPO / "projects" / "detection"


def _compose(overrides: list[str]):
    with initialize_config_dir(config_dir=str(PROJECT / "conf"), version_base="1.3"):
        return compose("train_cmht", overrides=overrides)


def _entry():
    spec = importlib.util.spec_from_file_location("detection_train_cmht", PROJECT / "train_cmht.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestConfigs:
    @pytest.mark.parametrize("head,modality", [("cmht_dinopca_rgb", "rgb"), ("cmht_dinopca_ir", "thermal")])
    def test_heads(self, irwm_env, head, modality):
        cfg = _compose([f"cmht={head}"])
        _entry().check_config(cfg)
        assert cfg.name == head and cfg.modality == modality and cfg.dataset == "cmht"
        # KAIST baseline recipe (user, 2026-12-07)
        assert cfg.trainer.max_epochs == 20 and cfg.optim.lr_drop_epoch == 15 and cfg.optim.lr == 1e-4
        assert cfg.trainer.check_val_every_n_epoch == 2 and cfg.optim.weight_decay == 1e-4
        assert not cfg.data.augment.enabled and cfg.data.flip_p == 0.5 and cfg.data.empty_ratio == 0.25
        assert not cfg.detector.get("overrides")  # the full F7 head
        assert cfg.detector.num_classes == 3 and cfg.detector.in_channels == 1152
        assert cfg.encoder.kind == "dinopca" and cfg.encoder.policy == "native" and cfg.encoder.attention == "sdpa"
        assert cfg.cmht.val_stride == 1 and cfg.cmht.train_eval_stride == 10 and cfg.cmht.drives is None

    def test_bad_config(self, irwm_env):
        check = _entry().check_config
        with pytest.raises(ValueError, match="num_classes"):
            check(_compose(["cmht=cmht_dinopca_ir", "detector.num_classes=4"]))
        with pytest.raises(ValueError, match="modality"):
            check(_compose(["cmht=cmht_dinopca_ir", "modality=rgb"]))
        with pytest.raises(ValueError, match="empty_ratio"):
            check(_compose(["cmht=cmht_dinopca_ir", "data.empty_ratio=some"]))
        with pytest.raises(ValueError, match="not a CMHT head"):
            check(_compose(["cmht=cmht_dinopca_ir", "name=kaist_dinopca_ir"]))
        with pytest.raises(ValueError, match="cmht.drives"):
            check(_compose(["cmht=cmht_dinopca_ir", "cmht.drives=[dusk_clear_9]"]))
        with pytest.raises(ValueError, match="native"):
            check(_compose(["cmht=cmht_dinopca_ir", "encoder.policy=stretch"]))
        check(_compose(["cmht=cmht_dinopca_ir", "cmht.drives=[dusk_clear_0]"]))  # a valid subset

    def test_frozen_names(self, irwm_env):
        from irwm.detection.frozen import DATASETS, FROZEN_DATASET, FROZEN_MODALITY, frozen_dir

        assert FROZEN_DATASET["cmht_dinopca_ir"] == "cmht" and FROZEN_MODALITY["cmht_dinopca_ir"] == "thermal"
        assert FROZEN_DATASET["cmht_dinopca_rgb"] == "cmht" and FROZEN_MODALITY["cmht_dinopca_rgb"] == "rgb"
        assert "cmht" in DATASETS and FROZEN_DATASET["kaist_dinopca_ir"] == "kaist"
        assert frozen_dir("cmht_dinopca_rgb").name == "cmht_dinopca_rgb"


class TestLauncher:
    def test_dry_run(self):
        out = subprocess.run(["bash", "slurm/train_cmht.sh", "ctcomp3", "--dry-run"], cwd=REPO,
                             capture_output=True, text=True, env={**os.environ}, check=True).stdout
        lines = [ln for ln in out.splitlines() if ln.startswith("[dry-run")]
        assert len(lines) == 2
        rgb, ir = lines
        assert "cmht=cmht_dinopca_rgb" in rgb and "IRWM_STAGE_CMHT_MODALITIES=rgb" in rgb
        assert "cmht=cmht_dinopca_ir" in ir and "IRWM_STAGE_CMHT_MODALITIES=thermal" in ir
        for ln in lines:
            assert "IRWM_STAGE_DATA=1" in ln and "IRWM_STAGE_DATASETS=cmht-frames" in ln
            assert "projects/detection/train_cmht.py" in ln and "--time=240" in ln

    def test_unknown_head(self):
        res = subprocess.run(["bash", "slurm/train_cmht.sh", "ctcomp3", "--dry-run", "--heads", "cmht_mae_ir"],
                             cwd=REPO, capture_output=True, text=True, env={**os.environ})
        assert res.returncode == 2 and "unknown head" in res.stderr


class TestStaging:
    def _tree(self, tmp_path):
        frames = tmp_path / "cache" / "cmht" / "frames"
        for d in ("dusk_clear_0", "night_rain_0"):
            (frames / d).mkdir(parents=True)
            (frames / d / "index.json").write_text("{}")
            for m in ("rgb", "thermal"):
                (frames / d / m).mkdir()
                for k in range(3):
                    (frames / d / m / f"{k:06d}.png").write_bytes(b"x" * 10)
        (frames / "partial").mkdir()  # no index.json: not an extracted drive, never copied
        (tmp_path / "data").mkdir()
        (tmp_path / "scratch").mkdir()

    def _stage(self, tmp_path, modalities):
        env = {**os.environ, "IRWM_DATA_ROOT": str(tmp_path / "data"), "IRWM_CACHE_ROOT": str(tmp_path / "cache"),
               "LOCAL_SCRATCH": str(tmp_path / "scratch"), "IRWM_STAGE_DATASETS": "cmht-frames",
               "IRWM_STAGE_CMHT_MODALITIES": modalities}
        return subprocess.run(["bash", "-c", 'source slurm/stage_data.sh && echo "ROOT=${IRWM_CMHT_FRAMES_ROOT}"'],
                              cwd=REPO, capture_output=True, text=True, env=env)

    def test_stage_one_modality(self, tmp_path):
        self._tree(tmp_path)
        res = self._stage(tmp_path, "thermal")
        assert res.returncode == 0, res.stderr + res.stdout
        dst = tmp_path / "scratch" / "irwm_data" / "cmht-frames"
        assert f"ROOT={dst}" in res.stdout
        files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
        assert files == [f"{d}/{x}" for d in ("dusk_clear_0", "night_rain_0")
                         for x in ["index.json"] + [f"thermal/{k:06d}.png" for k in range(3)]]

    def test_bad_modality(self, tmp_path):
        self._tree(tmp_path)
        res = self._stage(tmp_path, "lwir")
        assert res.returncode != 0 and "bad CMHT modality" in res.stderr
