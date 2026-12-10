"""DSERT-RoLL: one short overlay video per sequence (thermal left, RGB right, boxes + metadata drawn on top).

CPU only, exploration tool (DSERT is not in the constitution yet). Reads the raw subset under
``$IRWM_DATA_ROOT/dsert-roll`` and writes ``$IRWM_OUTPUT_ROOT/dsert/sequence_videos/``:

- ``<Weather>__<sequence>.webm``: every labelled frame at 10 fps (real time), VP9, both panels scaled to 288 px
  high (thermal 360x288). OpenCV's pip wheel has no H.264 encoder and ignores VP9 quality settings, so the size
  is kept down by the resolution; VP9 / WebM plays in VS Code and in browsers.
- ``index.md`` / ``index.csv``: one row per sequence (recording session, weather, light, split, frames, KST start).

Overlay: boxes in each camera's own pixels (``[x, y, w, h]`` read as corner + size; zero-size = not in view,
dropped), labelled ``class track-id distance``; header with sequence, weather / light, split, recording session;
footer with frame, time, ego speed and visible boxes per camera.

    uv run python projects/data_stats/dsert_sequence_videos.py            # all 190 sequences
    uv run python projects/data_stats/dsert_sequence_videos.py --limit 3  # a quick look
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from irwm.utils.paths import load_env

# label.pkl is a pickle from the internet: allow numpy reconstruction only, so it cannot run code.
_ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype")} | {
    (p + m, n)
    for p in ("numpy.core.", "numpy._core.")
    for m, n in (("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer"))
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_label(path: Path) -> dict:
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


CLASS_BGR = {"Vehicle": (158, 111, 46), "Pedestrian": (61, 163, 232), "Bike": (91, 154, 58)}  # notebook colours
PANEL_H = 288  # both panels are scaled to this height (thermal native 480x384, RGB 1920x1200)
HEAD_H, FOOT_H = 26, 24
SESSION_GAP_S = 1800  # a gap above 30 min between sequences starts a new recording session


def sessions(labels: dict[str, dict]) -> dict[str, str]:
    """Sequence key -> 'S01'.. by start time; consecutive sequences less than 30 min apart share a session."""
    spans = sorted((d["info"][0]["time_stamp"] / 1e9, d["info"][-1]["time_stamp"] / 1e9, k) for k, d in labels.items())
    out, n, prev_end = {}, 0, None
    for t0, t1, k in spans:
        if prev_end is None or t0 - prev_end > SESSION_GAP_S:
            n += 1
        out[k], prev_end = f"S{n:02d}", t1
    return out


def draw_boxes(img: np.ndarray, annos: dict, mod: str, scale: float) -> int:
    n = 0
    for name, oid, b, loc in zip(annos["name"], annos["obj_ids"], annos[f"gt_boxes_{mod}"], annos["location"]):
        x, y, w, h = (float(v) * scale for v in b)
        if w <= 1 * scale or h <= 1 * scale:
            continue
        n += 1
        col = CLASS_BGR.get(str(name), (255, 255, 255))
        p0, p1 = (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(img, p0, p1, col, 2, cv2.LINE_AA)
        txt = f"{str(name)[:3]} {int(oid)} {np.hypot(loc[0], loc[1]):.0f}m"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        tx, ty = max(p0[0], 0), max(p0[1], th + 4)
        cv2.rectangle(img, (tx, ty - th - 4), (tx + tw + 4, ty), col, -1)
        cv2.putText(img, txt, (tx + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return n


def render(job: tuple[str, str, str, str, str]) -> str:
    root, key, split, session, out = job
    root = Path(root)
    d = load_label(root / key / "label.pkl")
    meta, info = d["meta"], d["info"]
    ts = np.array([f["time_stamp"] for f in info], dtype=np.int64)
    xyz = np.stack([np.asarray(f["pose"], dtype=np.float64)[:3, 3] for f in info])
    speed = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1) / (np.diff(ts) / 1e9) * 3.6]
    th_w, rgb_w = int(round(480 * PANEL_H / 384)), int(round(1920 * PANEL_H / 1200))
    W = th_w + rgb_w + (th_w + rgb_w) % 2
    H = HEAD_H + PANEL_H + FOOT_H
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"VP90"), 10, (W, H))
    if not vw.isOpened():
        raise RuntimeError(f"cannot open VP9 writer for {out}")
    head = f"thermal | RGB    {key}   {meta['weather']} / {meta['light']}   {split}   session {session}"
    for i, f in enumerate(info):
        canvas = np.zeros((H, W, 3), np.uint8)
        th = cv2.resize(cv2.imread(str(root / f["sensor"]["thermal_left_path"])), (th_w, PANEL_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(cv2.imread(str(root / f["sensor"]["rgb_left_path"])), (rgb_w, PANEL_H), interpolation=cv2.INTER_AREA)
        n_t = draw_boxes(th, f["annos"], "thermal", PANEL_H / 384)
        n_r = draw_boxes(rgb, f["annos"], "rgb", PANEL_H / 1200)
        canvas[HEAD_H:HEAD_H + PANEL_H, :th_w] = th
        canvas[HEAD_H:HEAD_H + PANEL_H, th_w:th_w + rgb_w] = rgb
        cv2.putText(canvas, head, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        foot = (f"frame {i:3d}/{len(info) - 1}   t {(ts[i] - ts[0]) / 1e9:5.1f} s   ego {speed[i]:5.1f} km/h   "
                f"boxes thermal {n_t}  RGB {n_r}")
        cv2.putText(canvas, foot, (6, H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        vw.write(canvas)
    vw.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None, help="only the first N sequences (by start time)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    load_env()
    root = Path(os.environ["IRWM_DATA_ROOT"]) / "dsert-roll"
    out_dir = Path(os.path.expanduser(os.environ["IRWM_OUTPUT_ROOT"])) / "dsert" / "sequence_videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = {f"{p.parent.parent.name}/{p.parent.name}": load_label(p) for p in sorted(root.glob("*/*/label.pkl"))}
    split = {}
    for f in sorted((root / "split").glob("*.txt")):
        for line in f.read_text().split():
            split[line.strip().strip("/")] = f.stem
    sess = sessions(labels)
    keys = sorted(labels, key=lambda k: labels[k]["info"][0]["time_stamp"])

    rows = []
    for k in keys:
        d = labels[k]
        t0, t1 = d["info"][0]["time_stamp"] / 1e9, d["info"][-1]["time_stamp"] / 1e9
        kst = dt.datetime.fromtimestamp(t0, dt.timezone(dt.timedelta(hours=9)))
        rows.append({"video": k.replace("/", "__") + ".webm", "sequence": k, "session": sess[k],
                     "weather": d["meta"]["weather"], "light": d["meta"]["light"], "split": split.get(k, "-"),
                     "frames": len(d["info"]), "seconds": round(t1 - t0, 1), "start_kst": kst.strftime("%Y-%m-%d %H:%M:%S")})
    with open(out_dir / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    with open(out_dir / "index.md", "w") as f:
        f.write("# DSERT-RoLL sequence videos\n\nOne row per sequence, by start time. Session = consecutive sequences "
                "less than 30 min apart. Start time in KST (UTC+9).\n\n| " + " | ".join(rows[0]) + " |\n|"
                + "---|" * len(rows[0]) + "\n")
        for r in rows:
            r = dict(r, video=f"[{r['video']}]({r['video']})")
            f.write("| " + " | ".join(str(v) for v in r.values()) + " |\n")

    jobs = [(str(root), r["sequence"], r["split"], r["session"], str(out_dir / r["video"])) for r in rows[: args.limit]]
    jobs = [j for j in jobs if args.overwrite or not Path(j[4]).exists()]
    print(f"{len(jobs)} videos to render into {out_dir} with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for n, out in enumerate(ex.map(render, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {Path(out).name}", flush=True)


if __name__ == "__main__":
    main()
