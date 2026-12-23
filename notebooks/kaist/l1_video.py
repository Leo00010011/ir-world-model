"""Render a KAIST test sequence (RGB | thermal side by side) with the per-clip feature L1 written on top.

The L1 values come from the DINO-Foresight run on kaist_test_D_s4_c4f1 (see kaist_wm_results.ipynb). There is one
clip per second of video, each clip's target on frames 19, 39, ... Every video frame shows the L1 of the clip whose
1-s window (target - 19 .. target) contains it. Text is white, green when L1 < --thr, red when L1 > --hi (if
given), and "--" where the second has no clip.

    uv run --with imageio-ffmpeg python notebooks/kaist/l1_video.py --seq set08/V001 --start 1600 --end 2500
"""
import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from irwm.data.kaist import kaist_root
from irwm.data.kaist_clips import KaistClipSet
from irwm.utils.paths import load_env

ROOT = Path(__file__).resolve().parents[2]
RUN = (ROOT / "outputs/worldmodel/kaist/kaist_test_D_s4_c4f1/dinof_highres_9174a31e_448x560/"
       "dinov2_vitb14reg_448x560_l3-6-9-12_pca1152")
FPS, W, H, BAR = 20, 640, 512, 96
WHITE, GREEN, RED = (255, 255, 255), (60, 220, 60), (255, 70, 60)  # RGB order; frames are built in RGB
FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="set08/V001")
    ap.add_argument("--start", type=int, default=1600)
    ap.add_argument("--end", type=int, default=2500)
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--hi", type=float, default=None, help="draw L1 above this in red")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    load_env()
    set_name, video = args.seq.split("/")
    clips = KaistClipSet.load("kaist_test_D_s4_c4f1")
    maps = {cam: np.load(RUN / f"{cam}_l1maps.npz") for cam in ("rgb", "thermal")}
    # second slot -> {(cam, variant): L1}
    l1 = {}
    for i, c in enumerate(clips):
        if c.set_name == set_name and c.video == video:
            l1[c.target_frame // FPS] = {(cam, v): float(maps[cam][f"l1_{v}"][i])
                                         for cam in maps for v in ("copy_last", "pred")}
    out = args.out or ROOT / f"outputs/worldmodel/kaist/videos/{set_name}_{video}_{args.start}-{args.end}_l1.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(out), (2 * W, H + BAR), fps=FPS, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
    writer.send(None)
    img_dir = kaist_root() / "images" / set_name / video
    for f in range(args.start, args.end + 1):
        if not (img_dir / "visible" / f"I{f:05d}.jpg").exists():  # past the end of the video
            break
        frame = np.zeros((H + BAR, 2 * W, 3), np.uint8)
        vals = l1.get(f // FPS)
        for k, (cam, sub) in enumerate((("rgb", "visible"), ("thermal", "lwir"))):
            im = cv2.cvtColor(cv2.imread(str(img_dir / sub / f"I{f:05d}.jpg")), cv2.COLOR_BGR2RGB)
            frame[BAR:, k * W:(k + 1) * W] = im
            x0 = k * W + 14
            cv2.putText(frame, "RGB" if cam == "rgb" else "Thermal", (x0, 28), FONT, 0.7, WHITE, 2, cv2.LINE_AA)
            for j, (v, lab) in enumerate((("copy_last", "copy-last"), ("pred", "pred"))):
                y = 58 + 28 * j
                val = None if vals is None else vals[cam, v]
                txt = f"L1 {lab}: " + ("--" if val is None else f"{val:.3f}")
                color = WHITE if val is None else GREEN if val < args.thr else \
                    RED if args.hi is not None and val > args.hi else WHITE
                cv2.putText(frame, txt, (x0, y), FONT, 0.75, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"{set_name}/{video}  frame {f}  t={f / FPS:.1f}s", (2 * W - 360, 28), FONT, 0.6,
                    WHITE, 1, cv2.LINE_AA)
        cv2.line(frame, (W, 0), (W, H + BAR), (40, 40, 40), 2)
        writer.send(np.ascontiguousarray(frame))
    writer.close()
    print(out)


if __name__ == "__main__":
    main()
