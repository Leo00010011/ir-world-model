"""DSERT-RoLL: RGB <-> thermal synchronisation check videos (2026-12-14). CPU only, exploration tool.

Both cameras share one ``time_stamp`` per frame in ``label.pkl``, and the thermal camera natively runs at 30 Hz,
so whether the paired frames are the same instant is unproven (``notebooks/dsert/DSERT_DATASET.md``). This draws,
for every labelled frame of a sequence, the frames the world model reads (``irwm.data.dsert`` reader, common field
of view, 560x448 both) side by side::

    [ RGB + boxes | thermal + boxes | overlay: RGB gray in green, thermal in magenta ]

- **Boxes** are the same 3D LiDAR objects projected into each camera at the LiDAR time stamp. If one camera's image
  is offset in time, its objects slide relative to their boxes during motion while the other camera's stay put.
- **Overlay**: where the two images are aligned in space and time, edges coincide (gray/white); a time offset shows
  as green/magenta double edges on everything that moves in the image: the whole scene while the ego car turns,
  roadside objects while it drives fast, other road users always. Some static parallax remains (the cameras are
  nearly but not exactly coaxial; a near object has a small constant offset that does not change with motion).
- Header: sequence, weather / light, frame, ``time_stamp`` (UTC, ms) and Δt to the previous frame; footer: ego speed
  and yaw rate from ``pose`` (offsets show most when they are high).

Output: ``$IRWM_OUTPUT_ROOT/dsert/sync_videos/<Weather>__<sequence>.webm`` (VP9; OpenCV's wheel has no H.264) and
``index.md`` with why each sequence was picked. Default ``--fps 10`` = real time; use ``--fps 3`` for slow motion.

    uv run python projects/data_stats/dsert_sync_videos.py                    # auto-pick 8 test sequences
    uv run python projects/data_stats/dsert_sync_videos.py --sequences Clear/2025_04_01_15_47_26 --fps 3
"""

from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from irwm.utils.paths import load_env

load_env()

CLASS_BGR = {0: (158, 111, 46), 1: (61, 163, 232), 2: (91, 154, 58)}  # vehicle, pedestrian, bike (notebook colours)
CLASS_NAME = {0: "veh", 1: "ped", 2: "bike"}
HEAD_H, FOOT_H = 28, 26


def ego_motion(recs: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame ego speed (km/h) and absolute yaw rate (deg/s) from ``label.pkl`` poses."""
    from irwm.data.dsert import dsert_root, sequence_label

    info = {int(f["frame_idx"]): f for f in sequence_label(dsert_root(), recs[0].sequence)["info"]}
    poses = np.stack([np.asarray(info[r.frame_idx]["pose"], dtype=np.float64) for r in recs])
    ts = np.array([r.time_stamp_ns for r in recs], dtype=np.float64) / 1e9
    dt_s = np.maximum(np.diff(ts), 1e-3)
    speed = np.r_[0.0, np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / dt_s * 3.6]
    yaw = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
    yaw_rate = np.r_[0.0, np.abs(np.degrees(np.diff(yaw))) / dt_s]
    return speed, yaw_rate


def draw_boxes(img: np.ndarray, rec) -> np.ndarray:
    for (x, y, w, h), lab, oid in zip(rec.boxes, rec.labels, rec.object_ids):
        c = CLASS_BGR[int(lab)]
        p0, p1 = (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(img, p0, p1, c, 1, cv2.LINE_AA)
        cv2.putText(img, f"{CLASS_NAME[int(lab)]}{int(oid)}", (p0[0], max(p0[1] - 3, 9)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
    return img


def render(sequence: str, out_dir: str, fps: float) -> str:
    from irwm.data.dsert import DsertSplit

    split_name = None
    splits = {}
    for s in ("test", "val", "train"):
        sp = {m: DsertSplit.load(m, s) for m in ("rgb", "thermal")}
        if sequence in sp["rgb"].sequences():
            split_name, splits = s, sp
            break
    if split_name is None:
        raise ValueError(f"unknown sequence {sequence}")
    recs = {m: sorted((r for r in sp.records if r.sequence == sequence), key=lambda r: r.frame_idx)
            for m, sp in splits.items()}
    if [r.image_id for r in recs["rgb"]] != [r.image_id for r in recs["thermal"]]:
        raise RuntimeError(f"{sequence}: cameras list different frames")
    ds = {m: splits[m].subset([r.image_id for r in recs[m]]).image_dataset() for m in recs}
    speed, yaw_rate = ego_motion(recs["rgb"])
    W, H = splits["rgb"].frame_size
    out = Path(out_dir) / f"{sequence.replace('/', '__')}.webm"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"VP90"), fps, (3 * W, H + HEAD_H + FOOT_H))
    t_prev = None
    for i, (rr, rt) in enumerate(zip(recs["rgb"], recs["thermal"])):
        rgb = cv2.cvtColor(ds["rgb"][i]["image"], cv2.COLOR_RGB2BGR)
        th = ds["thermal"][i]["image"]
        assert ds["rgb"][i]["image_id"] == rr.image_id == ds["thermal"][i]["image_id"] == rt.image_id
        assert rr.time_stamp_ns == rt.time_stamp_ns
        g = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
        t = cv2.equalizeHist(th)
        overlay = np.dstack([t, g, t])  # B, G, R: thermal magenta, RGB green
        canvas = np.zeros((H + HEAD_H + FOOT_H, 3 * W, 3), np.uint8)
        canvas[HEAD_H:HEAD_H + H, :W] = draw_boxes(rgb.copy(), rr)
        canvas[HEAD_H:HEAD_H + H, W:2 * W] = draw_boxes(cv2.cvtColor(th, cv2.COLOR_GRAY2BGR), rt)
        canvas[HEAD_H:HEAD_H + H, 2 * W:] = overlay
        ts = rr.time_stamp_ns
        dts = "" if t_prev is None else f"  dt {(ts - t_prev) / 1e6:6.1f} ms"
        t_prev = ts
        utc = dt.datetime.fromtimestamp(ts / 1e9, dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        head = (f"{sequence}  [{rr.weather} / {rr.light}, {split_name}]   frame {rr.frame_idx:04d}   "
                f"time_stamp {ts} ({utc} UTC){dts}")
        cv2.putText(canvas, head, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for k, lab in enumerate(("RGB (common FOV)", "thermal (common FOV)", "overlay: RGB green, thermal magenta")):
            cv2.putText(canvas, lab, (k * W + 6, HEAD_H + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1,
                        cv2.LINE_AA)
        foot = (f"ego {speed[i]:5.1f} km/h   yaw rate {yaw_rate[i]:5.1f} deg/s   boxes rgb {len(rr.boxes)} / "
                f"thermal {len(rt.boxes)}   playback {fps:g} fps ({fps / 10:g}x real time)")
        cv2.putText(canvas, foot, (6, H + HEAD_H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        vw.write(canvas)
    vw.release()
    return f"| `{sequence}` | {split_name} | {rr.weather} / {rr.light} | {len(recs['rgb'])} | " \
           f"{speed.max():.0f} | {yaw_rate.max():.0f} | [{out.name}]({out.name}) |"


def pick_sequences(n: int) -> list[tuple[str, str]]:
    """Test sequences with the most image motion: top by peak yaw rate, then by peak speed, then one per light."""
    from irwm.data.dsert import DsertSplit

    sp = DsertSplit.load("rgb", "test")
    stats = {}
    for seq in sp.sequences():
        recs = sorted((r for r in sp.records if r.sequence == seq), key=lambda r: r.frame_idx)
        s, y = ego_motion(recs)
        stats[seq] = (float(np.percentile(y, 95)), float(np.percentile(s, 95)), recs[0].light,
                      sum(int((r.labels == 1).sum()) for r in recs))
    picked: dict[str, str] = {}
    for seq in sorted(stats, key=lambda q: -stats[q][0])[: n // 2]:
        picked.setdefault(seq, f"turning (p95 yaw rate {stats[seq][0]:.0f} deg/s)")
    for seq in sorted(stats, key=lambda q: -stats[q][1]):
        if len(picked) >= n // 2 + 2:
            break
        picked.setdefault(seq, f"fast (p95 speed {stats[seq][1]:.0f} km/h)")
    for seq in sorted(stats, key=lambda q: -stats[q][3]):
        if len(picked) >= n:
            break
        if stats[seq][3] and seq not in picked:
            picked[seq] = f"pedestrians ({stats[seq][3]} boxes)"
    lights = {stats[q][2] for q in picked}
    for seq in sorted(stats, key=lambda q: -stats[q][0]):  # make sure every light condition appears once
        if stats[seq][2] not in lights:
            picked[seq] = f"{stats[seq][2]} coverage (p95 yaw rate {stats[seq][0]:.0f} deg/s)"
            lights.add(stats[seq][2])
    return list(picked.items())


def main() -> None:
    from irwm.utils.paths import output_root

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sequences", nargs="*", help="Weather/sequence names (default: auto-pick from test)")
    ap.add_argument("-n", type=int, default=8, help="number of sequences to auto-pick")
    ap.add_argument("--fps", type=float, default=10.0, help="playback fps (10 = real time)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    picks = [(s, "requested") for s in a.sequences] if a.sequences else pick_sequences(a.n)
    out_dir = output_root() / "dsert" / "sync_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(render, [s for s, _ in picks], [str(out_dir)] * len(picks), [a.fps] * len(picks)))
    lines = ["# DSERT RGB <-> thermal sync videos", "",
             "| sequence | split | weather / light | frames | max km/h | max yaw deg/s | video | why |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"{r} {why} |" for r, (_, why) in zip(rows, picks)]
    (out_dir / "index.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
