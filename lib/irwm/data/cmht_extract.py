"""One-off extraction of the CMHT MCAPs into lossless PNG frames + one ``index.json`` per drive.

Reads ``<raw_root>/<drive>.mcap`` (read-only) in one log-time-ordered pass over the two image topics and
the two 2D label topics, and writes ``<out_root>/<drive>/{rgb,thermal}/<frame:06d>.png`` for **every**
image plus ``<out_root>/<drive>/index.json`` (layout in ``irwm.data.cmht.load_index``). RGB ``bgr8`` is
stored as RGB, thermal ``mono8`` as ``L``; pixels are bit-exact with the MCAP.

- **Empty images are skipped** (``width == 0``): 28 thermal messages (24 in ``night_rain_0``, 4 in
  ``night_rain_1``, in bursts of 4 at the normal 0.2 s spacing, none labelled; likely camera dropouts or
  flat-field corrections). They take no ``frame`` number and are listed per camera in
  ``dropped_log_time_ns``, so clip builders see the hole in time.
- ``frame`` is the image's position among its camera's non-empty images, by log time. Log times must be strictly
  increasing per topic, and every label message must have the exact log time of an image of its camera
  (both checked; the extraction fails otherwise).
- Resumable: PNGs are written to a temporary name and renamed, an existing PNG is skipped, and
  ``index.json`` is written last, so a drive is complete iff its index exists.
- ``mcap`` / ``mcap-ros2-support`` are imported lazily: only extraction needs them.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from irwm.data.cmht import (
    CMHT_CLASS_NAMES,
    DRIVES,
    IMAGE_SIZE,
    IMAGE_TOPICS,
    INDEX_FORMAT,
    LABEL_TOPICS,
    CmhtSplit,
    frame_path,
)

_ENCODING = {"rgb": "bgr8", "thermal": "mono8"}


def _write_png(arr: np.ndarray, mode: str, path: Path, compress_level: int) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    Image.fromarray(arr, mode=mode).save(tmp, format="PNG", compress_level=compress_level)
    os.replace(tmp, path)


def _pixels(msg, modality: str) -> np.ndarray:
    W, H = IMAGE_SIZE[modality]
    if (msg.width, msg.height) != (W, H) or msg.encoding != _ENCODING[modality]:
        raise ValueError(f"{modality}: got {msg.width}x{msg.height} {msg.encoding}, expected {W}x{H} "
                         f"{_ENCODING[modality]}")
    ch = 3 if modality == "rgb" else 1
    if msg.step != W * ch:
        raise ValueError(f"{modality}: row step {msg.step} != {W * ch} (padded rows are not supported)")
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(H, W, ch)
    return np.ascontiguousarray(a[..., ::-1]) if modality == "rgb" else a[..., 0]


def extract_drive(mcap_path: Path, out_root: Path, drive: str, *, workers: int = 8, compress_level: int = 6,
                  log_every: int = 2000) -> dict:
    """Extract one drive. Returns ``{"drive", "frames": {mod: n}, "written", "skipped", "seconds"}``.

    Does nothing (returns the existing counts) if ``<out_root>/<drive>/index.json`` already exists.
    """
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    mcap_path, out_root = Path(mcap_path), Path(out_root)
    index_path = out_root / drive / "index.json"
    if index_path.is_file():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        return {"drive": drive, "frames": {m: len(c["log_time_ns"]) for m, c in doc["cameras"].items()},
                "written": 0, "skipped": "complete", "seconds": 0.0}
    for m in IMAGE_TOPICS:
        (out_root / drive / m).mkdir(parents=True, exist_ok=True)

    t_wall = time.time()
    st = mcap_path.stat()
    with open(mcap_path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        summary = reader.get_summary()
        topics = {ch.topic for ch in summary.channels.values()}
        image_topic = {}
        for m, cands in IMAGE_TOPICS.items():
            found = [t for t in cands if t in topics]
            if len(found) != 1:
                raise ValueError(f"{mcap_path}: expected one of {cands}, found {found}")
            image_topic[m] = found[0]
        missing = [t for t in LABEL_TOPICS.values() if t not in topics]
        if missing:
            raise ValueError(f"{mcap_path}: missing label topics {missing}")
        mod_of = {**{t: m for m, t in image_topic.items()}, **{t: m for m, t in LABEL_TOPICS.items()}}

        times: dict[str, list[int]] = {m: [] for m in IMAGE_TOPICS}
        dropped: dict[str, list[int]] = {m: [] for m in IMAGE_TOPICS}
        last: dict[str, int] = {}
        labels: dict[str, dict[int, list]] = {m: {} for m in IMAGE_TOPICS}
        written = skipped = 0
        pending: list[Future] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _, channel, message, decoded in reader.iter_decoded_messages(
                    topics=list(mod_of), log_time_order=True):
                m, t = mod_of[channel.topic], int(message.log_time)
                if channel.topic in LABEL_TOPICS.values():
                    if t in labels[m]:
                        raise ValueError(f"{drive}: two {channel.topic} messages at {t}")
                    labels[m][t] = [[d.results[0].hypothesis.class_id, int(d.id),  # numeric tracklet ids
                                     float(d.bbox.center.x), float(d.bbox.center.y),
                                     float(d.bbox.size_x), float(d.bbox.size_y)] for d in decoded.detections]
                    continue
                if m in last and t <= last[m]:
                    raise ValueError(f"{drive}: {channel.topic} log times not strictly increasing at {t}")
                last[m] = t
                if decoded.width == 0 or decoded.height == 0 or len(decoded.data) == 0:
                    dropped[m].append(t)
                    continue
                frame = len(times[m])
                times[m].append(t)
                path = frame_path(out_root, drive, m, frame)
                if path.is_file():
                    skipped += 1
                    continue
                arr = _pixels(decoded, m)
                pending.append(pool.submit(_write_png, arr, "RGB" if m == "rgb" else "L", path, compress_level))
                written += 1
                if len(pending) >= 4 * workers:
                    pending.pop(0).result()
                n = sum(len(v) for v in times.values())
                if log_every and n % log_every == 0:
                    print(f"  {drive}: {n} frames ({time.time() - t_wall:.0f} s)", flush=True)
            for fut in pending:
                fut.result()

    cameras = {}
    for m in IMAGE_TOPICS:
        frame_of = {t: k for k, t in enumerate(times[m])}
        orphans = [t for t in labels[m] if t not in frame_of]
        if orphans:
            raise ValueError(f"{drive}/{m}: {len(orphans)} label messages without an image at the same log time")
        W, H = IMAGE_SIZE[m]
        cameras[m] = {"topic": image_topic[m], "label_topic": LABEL_TOPICS[m], "width": W, "height": H,
                      "encoding": _ENCODING[m], "log_time_ns": times[m], "dropped_log_time_ns": dropped[m],
                      "labels": {str(frame_of[t]): dets for t, dets in sorted(labels[m].items())}}
    doc = {"format": INDEX_FORMAT, "drive": drive,
           "t_start_ns": int(summary.statistics.message_start_time),
           "t_end_ns": int(summary.statistics.message_end_time),
           "source": {"file": mcap_path.name, "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                      "message_count": int(summary.statistics.message_count)},
           "png_compress_level": compress_level, "cameras": cameras}
    tmp = index_path.with_name(".index.json.tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, index_path)
    return {"drive": drive, "frames": {m: len(times[m]) for m in times},
            "dropped": {m: len(dropped[m]) for m in dropped}, "written": written, "skipped": skipped,
            "seconds": round(time.time() - t_wall, 1)}


def drive_spans(out_root: Path, drives: Iterable[str] = DRIVES) -> dict[str, tuple[int, int]]:
    """``{drive: (t_start_ns, t_end_ns)}`` read from the extracted indices."""
    out = {}
    for d in drives:
        doc = json.loads((Path(out_root) / d / "index.json").read_text(encoding="utf-8"))
        out[d] = (int(doc["t_start_ns"]), int(doc["t_end_ns"]))
    return out


def split_stats(root: Path, split_set: dict | None = None) -> dict:
    """Frames / negative frames / boxes per class for every (modality, split, drive). Metadata only."""
    stats = {}
    for m in IMAGE_TOPICS:
        for s in ("train", "val", "test"):
            sp = CmhtSplit.load(m, s, root, split_set=split_set)  # type: ignore[arg-type]
            for d in sp.drives() + ["all"]:
                recs = [r for r in sp.records if d in ("all", r.drive)]
                c = Counter(int(x) for r in recs for x in r.labels)
                stats[f"{m}/{s}/{d}"] = {
                    "frames": len(recs),
                    "negatives": sum(1 for r in recs if not len(r.boxes) and not len(r.ignore_boxes)),
                    "boxes": sum(c.values()), **{n: c[k] for k, n in enumerate(CMHT_CLASS_NAMES)},
                    "ignore": sum(len(r.ignore_boxes) for r in recs),
                    **({"degenerate": sp.n_degenerate, "dropped": sp.n_dropped} if d == "all" else {}),
                }
    return stats


def render_stats(stats: dict) -> str:
    """A markdown table of ``split_stats``."""
    cols = ["frames", "negatives", "boxes", *CMHT_CLASS_NAMES, "ignore"]
    lines = ["| modality / split / drive | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for k, v in stats.items():
        lines.append(f"| {k} | " + " | ".join(str(v[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"
