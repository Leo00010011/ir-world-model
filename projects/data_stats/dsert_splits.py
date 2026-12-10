"""DSERT-RoLL: build the split set ``dsert_v1`` and report counts per split, modality and class (2026-12-10).

CPU only, labels only (no image is decoded)::

    uv run python projects/data_stats/dsert_splits.py install=true   # also writes lib/irwm/data/dsert_splits/
    uv run python projects/data_stats/dsert_splits.py                # run dir only

Writes into the run dir ``dsert_v1.json`` and ``dsert_stats.json``: frames, empty frames, boxes per class,
hidden / outside-FOV boxes per (split, modality), and the fraction of frames whose visible object sets are
identical in both cameras (the paired-comparison check of DSERT_DATASET.md §6b, inside the common FOV).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from irwm.data.dsert import DSERT_CLASS_NAMES, DsertSplit, build_split_set_from_data, split_set_path, write_split_set
from irwm.utils.paths import load_env
from irwm.utils.tracking import git_info

# Must run before @hydra.main resolves hydra.run.dir, which reads ${oc.env:IRWM_OUTPUT_ROOT}.
load_env()


def split_stats(root: Path, doc: dict, fov: str) -> dict:
    """``{split: {modality: counts, "paired": agreement}}``."""
    out = {}
    for sp in ("train", "val", "test"):
        s = {m: DsertSplit.load(m, sp, root, fov=fov, split_set=doc) for m in ("rgb", "thermal")}
        entry = {}
        for m, split in s.items():
            c = Counter(int(lab) for r in split.records for lab in r.labels)
            entry[m] = {"frames": len(split), "empty_frames": sum(len(r.boxes) == 0 for r in split.records),
                        "boxes": {DSERT_CLASS_NAMES[k]: c.get(k, 0) for k in range(len(DSERT_CLASS_NAMES))},
                        "hidden": split.n_hidden, "outside_fov": split.n_outside_fov}
        same = sum(set(r.object_ids.tolist()) == set(t.object_ids.tolist())
                   for r, t in zip(s["rgb"].records, s["thermal"].records))
        entry["paired"] = {"identical_object_sets": same, "frac": same / max(1, len(s["rgb"]))}
        out[sp] = entry
    return out


@hydra.main(version_base="1.3", config_path="conf", config_name="dsert_splits")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    root = Path(cfg.root)
    doc = build_split_set_from_data(root)
    write_split_set(doc, run_dir / f"{doc['split_set']}.json")
    if cfg.install:
        wrote = write_split_set(doc)
        print(f"split set {'installed' if wrote else 'already installed (identical)'}: {split_set_path()}")
    stats = split_stats(root, doc, cfg.fov)
    report = {"stats": stats, "n_sequences": doc["n_sequences"], "n_frames": doc["n_frames"],
              "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info()}
    (run_dir / "dsert_stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["stats"], indent=1))
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
