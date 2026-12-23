"""Render one review video per CMHT drive: IR | RGB with the 2D boxes, a status bar and a label timeline.

Purpose: look through each drive to decide how to split it (train / val / test). Every IR frame of the drive is
shown (≈ 10 Hz, real time at the default speed), paired with the nearest RGB frame. Boxes come from
/Labels_2D_ir and /Labels_2D_front at the exact log time of each image.

    header   drive · time in drive · frame k/N · UTC recording time · status
             status = LABELLED run #r (green) | no labels (gray) | IR id not in RGB (red, thick boxes)
    panels   IR 640×512 | RGB resized to 910×512
    timeline the whole drive: labelled runs in green, IR/RGB disagreements in red, minute ticks, cursor

Also writes runs.json: the labelled runs per drive (start/end s, frames, frames with boxes, disagreements).

Needs an ffmpeg with libx264 (OpenCV's bundled FFmpeg cannot write H.264). Without adding a dependency:

    uv run --with imageio-ffmpeg python notebooks/cmht/make_review_videos.py
    uv run --with imageio-ffmpeg python notebooks/cmht/make_review_videos.py --drives night_rain_2 --limit-s 20
    uv run --with imageio-ffmpeg python notebooks/cmht/make_review_videos.py --per-run   # one clip per labelled run

Output: $IRWM_OUTPUT_ROOT/cmht/review_videos/<drive>.mp4 (or <drive>/run_XX_<start>s-<end>s.mp4 with --per-run)
and runs.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from irwm.utils.paths import get_root, load_env

DRIVES = ("dusk_clear_0", "night_rain_0", "night_rain_1", "night_rain_2")
LABEL_TOPIC = {"ir": "/Labels_2D_ir", "rgb": "/Labels_2D_front"}
IMAGE_TOPICS = {"ir": ("/IR_Image",), "rgb": ("/Camera", "/Cam_Image")}
RUN_GAP_NS = 300_000_000  # label frames further apart than this start a new run (labels are at ≈ 10 Hz)
PAIR_MAX_NS = 50_000_000

# Same class colours as cmht_explore.ipynb (reference categorical palette, slots 1-8 + gray).
CLASS_HEX = {"Car": "#257de0", "Truck": "#f47230", "Van": "#00b894", "Pedestrian": "#f2a600", "Bus": "#ee7fac",
             "LongVehicle": "#008a17", "BicycleRider": "#6a4ce2", "BabyCart": "#ec4647", "FireHydrant": "#8a8984"}
DARK_TEXT = {"Van", "Pedestrian"}

IR_W, IR_H = 640, 512
RGB_W, RGB_H = 910, 512  # 1280×720 scaled to the IR height
HEAD_H, TL_H = 34, 44
W, H = IR_W + RGB_W, HEAD_H + IR_H + TL_H  # 1550 × 590, both even (yuv420p)

C_BG, C_INK, C_MUTED = (24, 24, 24), (239, 239, 239), (156, 156, 156)
C_GOOD, C_BAD, C_NONE = (23, 138, 0), (71, 70, 236), (90, 90, 90)  # BGR: green, red, gray


def bgr(hex_):
    h = hex_.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


CLASS_BGR = {k: bgr(v) for k, v in CLASS_HEX.items()}


def ffmpeg_exe():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise SystemExit("No ffmpeg found. Run with: uv run --with imageio-ffmpeg python " + __file__)
        return exe


# ---------------------------------------------------------------- labels and runs


def load_labels(path):
    labels = {"ir": {}, "rgb": {}}
    mod_of = {v: k for k, v in LABEL_TOPIC.items()}
    with open(path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        summ = r.get_summary()
        topics = {ch.topic for ch in summ.channels.values()}
        image_topic = {m: next(t for t in IMAGE_TOPICS[m] if t in topics) for m in IMAGE_TOPICS}
        for _, ch, msg, dec in r.iter_decoded_messages(topics=list(LABEL_TOPIC.values())):
            boxes = []
            for d in dec.detections:
                c, s = d.bbox.center, d.bbox
                boxes.append((d.results[0].hypothesis.class_id, d.id,
                              (c.x - s.size_x / 2, c.y - s.size_y / 2, c.x + s.size_x / 2, c.y + s.size_y / 2)))
            labels[mod_of[ch.topic]][msg.log_time] = boxes
        t0, t1 = summ.statistics.message_start_time, summ.statistics.message_end_time
        n_ir = summ.statistics.channel_message_counts[
            next(cid for cid, ch in summ.channels.items() if ch.topic == image_topic["ir"])]
    return labels, image_topic, t0, t1, n_ir


def find_runs(times):
    """Contiguous runs of label frames: list of (first_t, last_t, n)."""
    runs = []
    for t in sorted(times):
        if runs and t - runs[-1][1] <= RUN_GAP_NS:
            runs[-1][1], runs[-1][2] = t, runs[-1][2] + 1
        else:
            runs.append([t, t, 1])
    return runs


# ---------------------------------------------------------------- drawing


def put(img, text, org, color=C_INK, scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def chip(img, text, x, color, text_color=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x, 7), (x + tw + 14, HEAD_H - 7), color, -1)
    put(img, text, (x + 7, HEAD_H - 12), text_color)
    return x + tw + 24


def draw_boxes(panel, boxes, sx, sy, thick_ids=()):
    for cls, oid, (x0, y0, x1, y1) in boxes:
        col = CLASS_BGR.get(cls, (255, 255, 255))
        p0, p1 = (int(round(x0 * sx)), int(round(y0 * sy))), (int(round(x1 * sx)), int(round(y1 * sy)))
        cv2.rectangle(panel, p0, p1, col, 4 if oid in thick_ids else 2, cv2.LINE_AA)
        text = f"{cls} {oid}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tx = min(max(p0[0], 0), panel.shape[1] - tw - 4)
        ty = p0[1] - 3 if p0[1] > th + 6 else p1[1] + th + 5
        ty = min(max(ty, th + 3), panel.shape[0] - 3)
        cv2.rectangle(panel, (tx, ty - th - 3), (tx + tw + 4, ty + 3), col, -1)
        put(panel, text, (tx + 2, ty), (11, 11, 11) if cls in DARK_TEXT else (255, 255, 255), 0.42)


def timeline_base(t0, t1, runs, bad_times):
    """Static timeline image (drawn once); the cursor is added per frame."""
    tl = np.full((TL_H, W, 3), C_BG, np.uint8)
    x_end = W - 190  # the legend sits right of the bar
    x_of = lambda t: int(10 + (t - t0) / (t1 - t0) * (x_end - 10))  # noqa: E731
    y0, y1 = 8, 22
    cv2.rectangle(tl, (10, y0), (x_end, y1), C_NONE, -1)
    for a, b, _ in runs:
        cv2.rectangle(tl, (x_of(a), y0), (max(x_of(b), x_of(a) + 1), y1), C_GOOD, -1)
    for t in bad_times:
        x = x_of(t)
        cv2.line(tl, (x, y0 - 4), (x, y1 + 4), C_BAD, 1)
    dur = (t1 - t0) / 1e9
    step = 60 if dur > 150 else 10
    for s in range(0, int(dur) + 1, step):
        x = x_of(t0 + s * 1e9)
        cv2.line(tl, (x, y1 + 1), (x, y1 + 5), C_MUTED, 1)
        put(tl, f"{s // 60}:{s % 60:02d}", (x - 12, TL_H - 4), C_MUTED, 0.38)
    put(tl, "labelled run", (x_end + 20, 19), C_GOOD, 0.42)
    put(tl, "IR id not in RGB", (x_end + 20, 37), C_BAD, 0.42)
    return tl, x_of


# ---------------------------------------------------------------- one drive


def render(drive, mcap_dir, out_dir, speed=1.0, limit_s=None, per_run=False):
    t_start = time.time()
    path = mcap_dir / f"{drive}.mcap"
    labels, image_topic, t0, t1, n_ir = load_labels(path)
    if limit_s is not None:
        t1 = min(t1, t0 + int(limit_s * 1e9))
    runs = find_runs(labels["ir"])

    def run_id(t):
        for k, (a, b, _) in enumerate(runs, 1):
            if a <= t <= b:
                return k
        return None

    def open_encoder(path):
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
               "-r", f"{10 * speed:g}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def close_encoder(enc):
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {drive}")

    # Whole drive: one encoder for every frame. Per run: one clip per labelled run, frames outside runs dropped.
    if per_run:
        out = out_dir / drive
        out.mkdir(parents=True, exist_ok=True)
        state = {"enc": None, "run": None}
    else:
        out = out_dir / f"{drive}.mp4"
        state = {"enc": open_encoder(out), "run": None}
    clips = []

    # The timeline needs the disagreement times before the first frame, so compute them from the label times:
    # an IR label frame disagrees when one of its ids is missing from the nearest RGB label frame (< 50 ms).
    t_rgb_lab = np.array(sorted(labels["rgb"]))
    bad_times = []
    for t, boxes in labels["ir"].items():
        if not boxes or len(t_rgb_lab) == 0:
            continue
        j = int(np.argmin(np.abs(t_rgb_lab - t)))
        if abs(int(t_rgb_lab[j]) - t) < PAIR_MAX_NS:
            ir_ids = {b[1] for b in boxes}
            rgb_ids = {b[1] for b in labels["rgb"][int(t_rgb_lab[j])]}
            if not ir_ids <= rgb_ids:
                bad_times.append(t)
    tl_base, x_of = timeline_base(t0, t1, runs, bad_times)
    bad_set = set(bad_times)

    stats = {"frames": 0, "labelled": 0, "with_boxes": 0, "bad": 0, "empty_ir": 0, "empty_rgb": 0}

    def emit(t_ir, ir_img, rgb):
        stats["frames"] += 1
        if per_run:
            k = run_id(t_ir)
            if k != state["run"]:
                if state["enc"] is not None:
                    close_encoder(state["enc"])
                    state["enc"] = None
                if k is not None:
                    a, b, _ = runs[k - 1]
                    clip = out / f"run_{k:02d}_{(a - t0) / 1e9:06.1f}s-{(b - t0) / 1e9:06.1f}s.mp4"
                    state["enc"] = open_encoder(clip)
                    clips.append(str(clip))
                state["run"] = k
            if k is None:
                return
        frame = np.empty((H, W, 3), np.uint8)
        # header
        head = frame[:HEAD_H]
        head[:] = C_BG
        s = (t_ir - t0) / 1e9
        utc = datetime.fromtimestamp(t_ir / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        put(head, f"{drive}   t = {s:7.2f} s ({int(s) // 60}:{s % 60:05.2f})   frame {stats['frames']}/{n_ir}   {utc}",
            (10, HEAD_H - 12), C_INK, 0.52)
        ir_boxes = labels["ir"].get(t_ir)
        x = W - 420
        missing = set()
        if ir_boxes is not None:
            stats["labelled"] += 1
            stats["with_boxes"] += bool(ir_boxes)
            x = chip(head, f"LABELLED run #{run_id(t_ir)}", x, C_GOOD)
        else:
            x = chip(head, "no labels", x, C_NONE)
        rgb_boxes = None
        if rgb is not None:
            t_rgb, rgb_img = rgb
            rgb_boxes = labels["rgb"].get(t_rgb)
            if t_ir in bad_set and ir_boxes and rgb_boxes is not None:
                missing = {b[1] for b in ir_boxes} - {b[1] for b in rgb_boxes}
            put(head, f"RGB {(t_rgb - t_ir) / 1e6:+.0f} ms", (x, HEAD_H - 12), C_MUTED, 0.45)
            x += 100
        if missing:
            stats["bad"] += 1
            chip(head, "IR id not in RGB", x, C_BAD)
        # panels
        frame[HEAD_H:HEAD_H + IR_H, :IR_W] = cv2.cvtColor(ir_img, cv2.COLOR_GRAY2BGR)
        if ir_boxes:
            draw_boxes(frame[HEAD_H:HEAD_H + IR_H, :IR_W], ir_boxes, 1.0, 1.0, missing)
        rp = frame[HEAD_H:HEAD_H + IR_H, IR_W:]
        if rgb is not None:
            rp[:] = cv2.resize(rgb_img, (RGB_W, RGB_H), interpolation=cv2.INTER_AREA)
            if rgb_boxes:
                draw_boxes(rp, rgb_boxes, RGB_W / 1280, RGB_H / 720)
        else:
            rp[:] = C_BG
        cv2.line(frame, (IR_W, HEAD_H), (IR_W, HEAD_H + IR_H), C_BG, 2)
        put(frame, "IR", (8, HEAD_H + 20), (255, 255, 255), 0.55, 2)
        put(frame, "RGB", (IR_W + 8, HEAD_H + 20), (255, 255, 255), 0.55, 2)
        # timeline + cursor
        tl = tl_base.copy()
        cx = x_of(t_ir)
        cv2.line(tl, (cx, 2), (cx, 28), (255, 255, 255), 2)
        frame[HEAD_H + IR_H:] = tl
        state["enc"].stdin.write(frame.tobytes())

    # Stream the images in log-time order; each IR frame waits for the next RGB frame, then takes the nearer of
    # the previous and next RGB frames.
    prev_rgb, pending = None, []
    with open(path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, ch, msg, im in r.iter_decoded_messages(topics=[image_topic["ir"], image_topic["rgb"]],
                                                       end_time=t1 + 1):
            is_ir = ch.topic == image_topic["ir"]
            if not im.height or not im.width or not len(im.data):  # a few raw messages are empty (0×0)
                stats["empty_ir" if is_ir else "empty_rgb"] += 1
                continue
            a = np.frombuffer(im.data, np.uint8).reshape(im.height, im.width, -1)
            if is_ir:
                pending.append((msg.log_time, np.ascontiguousarray(a[..., 0])))
                continue
            cur = (msg.log_time, a if im.encoding == "bgr8" else cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
            for t_ir, ir_img in pending:
                best = cur if prev_rgb is None or abs(cur[0] - t_ir) < abs(t_ir - prev_rgb[0]) else prev_rgb
                emit(t_ir, ir_img, best)
            pending, prev_rgb = [], cur
        for t_ir, ir_img in pending:
            emit(t_ir, ir_img, prev_rgb)
    if state["enc"] is not None:
        close_encoder(state["enc"])

    run_rows = []
    for k, (a, b, n) in enumerate(runs, 1):
        if a > t1:
            break
        ts = [t for t in labels["ir"] if a <= t <= b]
        run_rows.append({"run": k, "start_s": round((a - t0) / 1e9, 2), "end_s": round((b - t0) / 1e9, 2),
                         "dur_s": round((b - a) / 1e9, 2), "ir_label_frames": n,
                         "ir_frames_with_boxes": sum(1 for t in ts if labels["ir"][t]),
                         "ir_rgb_disagreements": sum(1 for t in ts if t in bad_set)})
    return {"drive": drive, "video": str(out), "clips": clips, "duration_s": round((t1 - t0) / 1e9, 2), **stats,
            "runs": run_rows, "render_s": round(time.time() - t_start, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drives", nargs="+", default=list(DRIVES), choices=DRIVES)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time at 10 fps)")
    ap.add_argument("--limit-s", type=float, default=None, help="only the first N seconds (for a quick test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-run", action="store_true",
                    help="one clip per labelled run in <drive>/run_XX_<start>s-<end>s.mp4 instead of one video per drive")
    args = ap.parse_args()

    load_env()
    mcap_dir = get_root("data") / "cmht-autonomous-driving" / "data"
    out_dir = get_root("output") / "cmht" / "review_videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(min(args.workers, len(args.drives))) as ex:
        futs = {d: ex.submit(render, d, mcap_dir, out_dir, args.speed, args.limit_s, args.per_run) for d in args.drives}
        results = {d: f.result() for d, f in futs.items()}

    for d, res in results.items():
        print(f"{d:14s} {res['frames']:5d} frames, {res['labelled']:5d} labelled, {res['bad']:4d} IR≠RGB, "
              f"{res['empty_ir']}/{res['empty_rgb']} empty IR/RGB msgs, {len(res['runs'])} runs"
              + (f", {len(res['clips'])} clips" if args.per_run else "") + f", {res['render_s']:.0f}s -> {res['video']}")
    runs_path = out_dir / "runs.json"
    old = json.loads(runs_path.read_text()) if runs_path.is_file() else {}
    for d, res in results.items():  # keep the other mode's output paths when re-running one mode
        prev = old.get(d, {})
        if args.per_run:
            res["video"] = prev.get("video", res["video"])
        else:
            res["clips"] = prev.get("clips", [])
        old[d] = res
    runs_path.write_text(json.dumps(old, indent=1) + "\n")
    print("runs ->", runs_path)


if __name__ == "__main__":
    main()
