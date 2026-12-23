"""Videos of the RGB copy-last L1 outlier groups of kaist_l1_outliers.ipynb, with the L1 heat maps of §3 of
kaist_wm_results.ipynb.

Groups (by RGB copy-last per-clip L1, as in the outliers notebook): high (> 1.1) and low (< 0.4). Clips sit one per
second of video, so a group's clips form *runs* of consecutive seconds. For each group the script picks `--n` random
runs (seeded; distinct videos first) and renders each run plus `--pad` seconds on both sides.

Layout of a frame: rows RGB and thermal; columns
  1. the live video frame (20 Hz), GT of that frame's clip target not drawn;
  2. pred L1 heat map, 3. copy-last L1 heat map, both drawn over the grey *target* frame of the clip whose 1-s window
     (target - 19 .. target) contains the live frame. They change once per second; the heat belongs to the target
     frame, so it is not drawn over the moving frames.
Heat = the §3 technique: Gaussian smoothing (sigma = 1 cell), cells above the camera's global mean + K_SD sd
(pooled over every clip and both variants) shown, one colour scale per camera (threshold .. p99.5 of the pool),
shared by every video. With --thr, both cameras use that threshold and one colour scale (thr .. p99.5 of the
cells of both cameras), so RGB and thermal compare directly. A red "OUTLIER" tag marks seconds whose clip is in the group.

    uv run --with imageio-ffmpeg python notebooks/kaist/l1_heat_video.py --group both --n 4
"""
import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

from irwm.data.kaist import kaist_root
from irwm.data.kaist_clips import KaistClipSet
from irwm.utils.paths import load_env

ROOT = Path(__file__).resolve().parents[2]
RUN = (ROOT / "outputs/worldmodel/kaist/kaist_test_D_s4_c4f1/dinof_highres_9174a31e_448x560/"
       "dinov2_vitb14reg_448x560_l3-6-9-12_pca1152")
CAMS, VARS = ("rgb", "thermal"), ("pred", "copy_last")
SUB = {"rgb": "visible", "thermal": "lwir"}
FPS, W, H = 20, 640, 512
SCALE = 0.75                      # each panel is drawn at 480 x 384
PW, PH, BAR, ROWBAR = int(W * SCALE), int(H * SCALE), 70, 30
SIGMA, K_SD, P_MAX = 1.0, 1.0, 99.5
HEAT = LinearSegmentedColormap.from_list("heat", plt.cm.inferno(np.linspace(0.45, 1.0, 256)))
ALPHA_MIN, ALPHA_MAX = 0.6, 0.85
THR_HIGH, THR_LOW = 1.1, 0.4
WHITE, RED, MUTED = (255, 255, 255), (235, 60, 50), (170, 170, 170)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load(fixed_thr=None):
    clips = KaistClipSet.load("kaist_test_D_s4_c4f1")
    maps = {cam: np.load(RUN / f"{cam}_l1maps.npz") for cam in CAMS}
    sm = {(cam, v): gaussian_filter(maps[cam][f"l1map_{v}"].astype(np.float32), (0, SIGMA, SIGMA), mode="nearest")
          for cam in CAMS for v in VARS}
    scale = {}
    if fixed_thr is not None:
        # one threshold and one colour scale for both cameras: thr .. p99.5 of every cell of both cameras
        pool = np.concatenate([sm[k].ravel() for k in sm])
        scale = {cam: (fixed_thr, float(np.percentile(pool, P_MAX))) for cam in CAMS}
        return clips, maps, sm, scale
    for cam in CAMS:
        pool = np.concatenate([sm[cam, v].ravel() for v in VARS])
        thr = float(pool.mean() + K_SD * pool.std())
        scale[cam] = (thr, float(np.percentile(pool, P_MAX)))
    return clips, maps, sm, scale


def runs(clips, sel):
    # consecutive seconds of the same video whose clips are all in sel -> list of (set, video, s0, s1)
    keys = sorted((c.set_name, c.video, c.target_frame // FPS) for c in clips if sel[c.clip_id])
    out = []
    for s, v, t in keys:
        if out and out[-1][:2] == (s, v) and out[-1][3] == t - 1:
            out[-1] = (s, v, out[-1][2], t)
        else:
            out.append((s, v, t, t))
    return out


def pick(rs, n, rng):
    # random runs, one per video first, then more runs from videos already used
    order = [rs[i] for i in rng.permutation(len(rs))]
    first, seen = [], set()
    for r in order:
        if r[:2] not in seen:
            first.append(r); seen.add(r[:2])
    return (first + [r for r in order if r not in first])[:n]


def heat_panel(gray, m, thr, vmax):
    # grey target frame dimmed as in the notebook (alpha 0.7 over white), heat above thr
    base = 0.7 * gray.astype(np.float32)[..., None] + 0.3 * 255
    up = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    t = np.clip((up - thr) / (vmax - thr), 0, 1)
    rgba = HEAT(t)
    a = np.where(up > thr, ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * t, 0.0)[..., None]
    out = base * (1 - a) + rgba[..., :3] * 255 * a
    return out.clip(0, 255).astype(np.uint8)


def colorbar(thr, vmax, w=220, h=12):
    bar = (HEAT(np.linspace(0, 1, w))[None, :, :3] * 255).astype(np.uint8).repeat(h, 0)
    return bar, f"{thr:.2f}", f"{vmax:.2f}"


def text(img, s, org, size=0.55, color=WHITE, th=1):
    cv2.putText(img, s, org, FONT, size, color, th, cv2.LINE_AA)


def render(run, group, clips, maps, sm, scale, sel, out_dir, pad):
    set_name, video, s0, s1 = run
    img_dir = kaist_root() / "images" / set_name / video
    by_slot = {c.target_frame // FPS: c for c in clips if c.set_name == set_name and c.video == video}
    f0, f1 = max(0, (s0 - pad) * FPS), (s1 + pad + 1) * FPS - 1
    out = out_dir / f"{set_name}_{video}_s{s0}-{s1}_f{f0}-{f1}_heat.mp4"
    width, height = 3 * PW, BAR + 2 * (PH + ROWBAR)
    writer = imageio_ffmpeg.write_frames(str(out), (width, height), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
                                         quality=7, macro_block_size=2)
    writer.send(None)
    cache = {}  # slot -> {cam: [pred panel, copy panel]}
    for f in range(f0, f1 + 1):
        if not (img_dir / "visible" / f"I{f:05d}.jpg").exists():
            break
        slot = f // FPS
        clip = by_slot.get(slot)
        if clip is not None and slot not in cache:
            cache[slot] = {}
            for cam in CAMS:
                g = cv2.imread(str(kaist_root() / clip.file_name(4, cam)), cv2.IMREAD_GRAYSCALE)
                thr, vmax = scale[cam]
                cache[slot][cam] = [cv2.resize(heat_panel(g, sm[cam, v][clip.clip_id], thr, vmax), (PW, PH),
                                               interpolation=cv2.INTER_AREA) for v in VARS]
        frame = np.zeros((height, width, 3), np.uint8)
        # header
        text(frame, f"{set_name}/{video}  frame {f}  t={f / FPS:.1f}s   group: RGB copy-last L1 "
                    f"{'> ' + str(THR_HIGH) if group == 'high' else '< ' + str(THR_LOW)}", (10, 24), 0.6)
        if clip is not None and sel[clip.clip_id]:
            text(frame, "OUTLIER", (width - 130, 24), 0.7, RED, 2)
        text(frame, "live frame", (10, BAR - 10), 0.55, MUTED)
        for k, v in enumerate(VARS):
            lab = "pred (DINO-Foresight)" if v == "pred" else "copy-last"
            text(frame, f"{lab} L1 heat on target frame", ((k + 1) * PW + 10, BAR - 10), 0.55, MUTED)
        for r, cam in enumerate(CAMS):
            y = BAR + r * (PH + ROWBAR)
            thr, vmax = scale[cam]
            # row bar: camera, per-clip L1, colour scale
            text(frame, "RGB" if cam == "rgb" else "Thermal", (10, y + 21), 0.65, WHITE, 2)
            bar, lo, hi = colorbar(thr, vmax)
            bx = width - bar.shape[1] - 60
            frame[y + 9:y + 9 + bar.shape[0], bx:bx + bar.shape[1]] = bar
            text(frame, lo, (bx - 45, y + 20), 0.45, MUTED)
            text(frame, hi, (bx + bar.shape[1] + 6, y + 20), 0.45, MUTED)
            if clip is not None:
                vals = "   ".join(f"{'pred' if v == 'pred' else 'copy-last'} L1 {maps[cam][f'l1_{v}'][clip.clip_id]:.3f}"
                                   for v in VARS)
                text(frame, f"target f{clip.target_frame}:  {vals}", (120, y + 21), 0.5)
            im = cv2.cvtColor(cv2.imread(str(img_dir / SUB[cam] / f"I{f:05d}.jpg")), cv2.COLOR_BGR2RGB)
            frame[y + ROWBAR:y + ROWBAR + PH, :PW] = cv2.resize(im, (PW, PH), interpolation=cv2.INTER_AREA)
            for k in range(2):
                x = (k + 1) * PW
                if clip is not None:
                    frame[y + ROWBAR:y + ROWBAR + PH, x:x + PW] = cache[slot][cam][k]
                else:
                    text(frame, "no clip at this second", (x + 130, y + ROWBAR + PH // 2), 0.55, MUTED)
        for r in range(2):  # column dividers over the images only, not across the row text
            y = BAR + r * (PH + ROWBAR) + ROWBAR
            for k in (1, 2):
                cv2.line(frame, (k * PW, y), (k * PW, y + PH), (40, 40, 40), 2)
        writer.send(np.ascontiguousarray(frame))
    writer.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("high", "low", "both"), default="both")
    ap.add_argument("--n", type=int, default=4, help="runs per group")
    ap.add_argument("--pad", type=int, default=2, help="seconds of video before and after each run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr", type=float, default=None,
                    help="one fixed threshold and one colour scale for both cameras (default: per-camera global)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/worldmodel/kaist/videos")
    args = ap.parse_args()
    load_env()
    clips, maps, sm, scale = load(args.thr)
    l1 = maps["rgb"]["l1_copy_last"]
    print("global scale (thr, p99.5):", {c: tuple(round(x, 3) for x in s) for c, s in scale.items()})
    for group in (("high", "low") if args.group == "both" else (args.group,)):
        sel = l1 > THR_HIGH if group == "high" else l1 < THR_LOW
        rs = runs(clips, sel)
        chosen = pick(rs, args.n, np.random.default_rng(args.seed))
        out_dir = args.out / (f"heat_rgb_copylast_{group}" + ("" if args.thr is None else f"_thr{args.thr:g}"))
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"{group}: {sel.sum()} clips in {len(rs)} runs; chosen {chosen}")
        for r in chosen:
            print("  ", render(r, group, clips, maps, sm, scale, sel, out_dir, args.pad))


if __name__ == "__main__":
    main()
