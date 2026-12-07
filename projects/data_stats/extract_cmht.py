"""CMHT: extract every RGB / thermal frame of the 4 MCAP drives to PNG, build the split set, report counts.

CPU only. Run where the MCAPs are (ctdesk236); resumable (a finished drive is skipped):

    uv run python projects/data_stats/extract_cmht.py install=true   # also writes lib/irwm/data/cmht_splits/
    uv run python projects/data_stats/extract_cmht.py                # run dir only, e.g. to cmp with the committed file

Writes ``$IRWM_CACHE_ROOT/cmht/frames/<drive>/...`` (``irwm.data.cmht_extract``), and into the run dir
``cmht_v1.json`` (the split windows), ``cmht_stats.json`` and ``cmht_stats.md`` (frames / negatives / boxes
per class for every modality, split and drive).
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from irwm.data.cmht import DRIVES, build_split_set, split_set_path, write_split_set
from irwm.data.cmht_extract import drive_spans, extract_drive, render_stats, split_stats
from irwm.utils.paths import load_env
from irwm.utils.tracking import git_info

# Must run before @hydra.main resolves hydra.run.dir, which reads ${oc.env:IRWM_OUTPUT_ROOT}.
load_env()


@hydra.main(version_base="1.3", config_path="conf", config_name="extract_cmht")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    raw, out = Path(cfg.raw_root), Path(cfg.frames_root)
    for d in cfg.drives:
        res = extract_drive(raw / f"{d}.mcap", out, d, workers=cfg.workers, compress_level=cfg.compress_level)
        print(json.dumps(res), flush=True)
    if list(cfg.drives) != list(DRIVES):
        print("not every drive was extracted: no split set or stats")
        return

    doc = build_split_set(drive_spans(out))
    write_split_set(doc, run_dir / f"{doc['split_set']}.json")
    if cfg.install:
        wrote = write_split_set(doc)
        print(f"split set {'installed' if wrote else 'already installed (identical)'}: {split_set_path()}")
    stats = split_stats(out, split_set=doc)
    report = {"stats": stats, "split_set": doc, "config": OmegaConf.to_container(cfg, resolve=True), "git": git_info()}
    (run_dir / "cmht_stats.json").write_text(json.dumps(report, indent=2))
    md = render_stats(stats)
    (run_dir / "cmht_stats.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
