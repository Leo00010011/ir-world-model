# DSERT-RoLL dataset: working notes

What we know about DSERT-RoLL, where it lives, its format, and the traps.
Written 2026-12-10 after downloading the left RGB + left thermal subset and running
`notebooks/dsert/dsert_explore.ipynb` on all of it. Counts per sequence / condition / class / split and the RGB↔IR
object agreement are in `notebooks/dsert/dsert_counts.ipynb` (summarised in §4, §6 and §6b here). Every number below was **measured on the data**, unless it is
marked *(paper)* or *(README)*. Notebook §1–8 is the first pass. §9–12 are a second pass, added the same day:
box projection, track interpolation, recording sessions, and RGB↔thermal registration and sync.

**Why we looked at it:** it may suit the world-model part of the project (H2/H3) better than CMHT. It has consecutive
10 Hz video and paired RGB/thermal cameras with a 2D box in **each** camera for the same 3D objects. Its scenes cover
weather (fog, rain, snow) and lighting (low light, overexposed) where thermal should help.
**Status (2026-12-10, second update):** a reader (`irwm.data.dsert`), a data module, committed splits `dsert_v1` and a
training pipeline (`projects/detection/train_dsert.py`, `slurm/train_dsert.sh`) exist and are registered in TechStack
(§4.1, Component Registry). There is no roadmap feature or spec yet. §13 lists the RGB-vs-IR comparison problems
found before training and what the pipeline does about each. Its defaults stand in for the open decisions of §9,
and each is a config switch.

## 1. Where things are

| What | Path |
|---|---|
| Raw data (read-only, 14 GB, the subset below) | `$IRWM_DATA_ROOT/dsert-roll/` (`IRWM_DATA_ROOT=/home/leonardo.ulloa/projects/data`) |
| Exploration notebook (run, outputs saved) | `notebooks/dsert/dsert_explore.ipynb` |
| One overlay video per sequence (thermal + RGB, boxes, metadata) + `index.md` / `index.csv` | `$IRWM_OUTPUT_ROOT/dsert/sequence_videos/`, made by `projects/data_stats/dsert_sequence_videos.py` |
| Source | Hugging Face `jeongyh98/DSERT-RoLL` (public, **not gated**, CC-BY-4.0) |
| Project page / paper | https://jeongyh98.github.io/dsert-roll/ · CVPR 2026, Cho, Kang, Jeong et al., KAIST VILAB (`cho2026dsertroll`) |
| GitHub | `jeongyh98/DSERT-RoLL-Dataset` (README + `viz.py`, no devkit) · 3D OD code `Chohoonhee/DSERT-RoLL-3DOD` · stereo OD `mickeykang16/LIGA-DSERT-RoLL` |

### What was downloaded (and how to redo it)

Only the left RGB camera, the left thermal camera, the labels and the split files. The full repo is
≈ 270–286 GB (README and Hugging Face disagree). Most of the rest is event data (≈ 1 GB per sequence) and LiDAR.

```bash
cd $IRWM_DATA_ROOT
.venv/bin/hf download jeongyh98/DSERT-RoLL --repo-type dataset \
  --include "split/*" --include "README.md" --include "*/*/label.pkl" \
  --include "*/*/rectified_crop_RGB_L/*" --include "*/*/rectified_THERMAL_L/*" \
  --local-dir $IRWM_DATA_ROOT/dsert-roll --max-workers 16
```

- **Trap:** give **one `--include` per pattern**. `--include a b c` makes the CLI read `b c` as file names and
  ignore `--include` altogether (`hf` 2.1.1).
- Without `HF_TOKEN` it is rate-limited: ≈ 14 GB took a few hours. It resumes where it stopped if rerun.
- Not downloaded: right cameras (stereo), event cameras, Livox / Ouster LiDAR, 4D radar.

## 2. The raw dataset

**Rig** *(paper)*, all cameras stereo:

| Sensor | Model | Native resolution / rate |
|---|---|---|
| RGB | 2 × FLIR BFS-U3-51S5C | 2448×2048, 10 FPS |
| Thermal | 2 × FLIR A65 (same camera as CMHT) | 640×512, 30 FPS |
| Event | 2 × Prophesee EVK4 | 1280×720 |
| 4D radar | RETINA-4FN | 20 FPS |
| LiDAR long range | Livox HAP | 10 FPS |
| LiDAR short range | Ouster OS0-128 | 20 FPS |
| GPS/IMU | Microstrain 3DM-GX5-45 | |

Korean roads (highway, urban, suburban, alleys) *(paper)*. Recordings from **2025-02 to 2025-07**, on 11 days
(UTC). All snow is from 2025-02-11, all fog from 2025-04-14/15, all rain from 2025-07-16 (§4b).

**What the paper does and does not say.** The 3D boxes are annotated on the long-range LiDAR ("The long-range LiDAR
is used to obtain reliable object annotations over extended distances"), and evaluation is cut to 0–70 m. The paper
claims "3D and 2D manual annotations", which the data contradicts (§3). It says nothing about the annotation tool,
annotators, keyframes, QC, sensor triggering / synchronisation, the calibration method, or how the sequences were cut
from the drives.

**Layout on disk:**

```
dsert-roll/
├── README.md, split/{train,val}.txt
└── {weather}/{YYYY_MM_DD_hh_mm_ss}/          weather ∈ Clear, Fog, Light_Rain, Heavy_Rain, Light_Snow, Heavy_Snow
    ├── label.pkl
    ├── rectified_crop_RGB_L/NNNN.jpg         1920×1200 RGB, rectified + cropped
    └── rectified_THERMAL_L/NNNN.png          480×384, 8-bit grey stored as 3 identical channels
```

- **Thermal is not raw.** It is rectified and already tone-mapped to 8 bits (min 8, max 255 in a sample) at
  480×384, not the A65's native 640×512 at 14 bits. The README says thermal is `.npz`, but the files are actually
  **`.png`**. The tone mapping and the resampling make it a very different image from FLIR v2's 8-bit thermal (§7b).
- RGB and thermal are **not pixel-aligned, but close to it** (notebook §12). The two left cameras are almost
  coaxial: `Thermal_L.extrinsic` is a 0.47° rotation and a (2.5, −7.8, −1.4) cm translation (≈ 8 cm, mostly
  vertical). It maps RGB_L coordinates to thermal as `inv(extrinsic)`. **Trap (found in `dsert_counts.ipynb` §4):**
  that holds to ≤ 0.06° on most dates, but **not on 2025-07-04 / 07-06 (48 sequences)**. On those dates the stored
  `Thermal_L.extrinsic` is a copy of the previous calibration and is 0.195° (≈ 1.5 thermal px) away from the
  transforms the boxes were projected with. Always derive RGB→thermal as `Livox.Thermal_L @ inv(Livox.RGB_L)`.
  The infinite homography `K_t · R · K_rgb⁻¹` (R from the Livox transforms above) registers RGB onto thermal. The residual
  parallax is f_t · b / Z ≈ 7 px at 5 m, 3.6 px at 10 m and 1.2 px at 30 m (thermal pixels). The warped RGB covers
  almost the whole thermal frame except a thin strip at the top. Each camera has its own boxes, so registration is
  only needed for pixel-level fusion or comparison.
- **The calibration is not constant.** There are 4 distinct sets across the recording dates (99 / 43 / 47 / 1
  sequences). RGB→thermal changes only slightly (rotation 0.47° in the first set, 0.25° in the others); most of the
  difference is in Livox→RGB_L. Always use the sequence's own `meta.calibration`.
- Sizes on disk: RGB_L ≈ 0.69 MB per frame, THERMAL_L ≈ 0.23 MB per frame.

## 3. `label.pkl` format

One pickle per sequence: `{"meta": ..., "info": [one dict per frame]}`.

**Load it safely.** It is a pickle from the internet, so never call `pickle.load` on it directly. Use an allow-list
unpickler that admits only numpy reconstruction (see the notebook's `SafeUnpickler`):
`numpy.ndarray`, `numpy.dtype`, `numpy.core.multiarray._reconstruct`, `numpy.core.multiarray.scalar`,
`numpy.core.numeric._frombuffer`, plus the `numpy._core.*` spellings. **Trap:** at least one file uses `_frombuffer`
(a newer numpy pickle). An allow-list without it fails on that file.

**`meta`:**
- `weather`: same as the folder name.
- `light` ∈ `Normal`, `Low_Light`, `HDR`, `Over_Expose`.
- `sequence_len`: equals `len(info)` in all 190 sequences.
- `calibration`:
  - `RGB_L`, `RGB_R`, `Thermal_L/R`, `Event_L/R`: `intrinsic` (3×3), `extrinsic` (4×4, not on `RGB_L`, which is
    the reference), `shape` ([W, H]).
  - `Livox`, `Ouster`, `Radar`: one transform per camera.
  - `IMU`: transform to `RGB_L`.
  - Example: `Thermal_L` has f = 439.0 and cx, cy = 215.6, 197.9.

**`info[i]` (one frame):**
- `time_stamp`: int, nanoseconds (epoch).
- `sample_idx` (int), `frame_idx` (`"0000"` string), `sequence_name`.
- `sensor`: relative paths for every modality (`rgb_left_path`, `thermal_left_path`, `event_*`, `livox_path`,
  `ouster_path`, `radar_path`, ...). Paths are relative to the dataset root.
- `pose`: 4×4 ego pose, **identity at frame 0 of each sequence** (relative to the sequence start, metres).
- `annos`, all arrays in the same object order:
  - `name`: `Vehicle` / `Pedestrian` / `Bike`.
  - `obj_ids`: track id, stable across frames of a sequence. Ids are **local to the sequence** (1–20). They do
    not link objects across sequences.
  - `dimensions`, `location`, `heading_angles`: 3D box in the Livox frame.
  - `gt_boxes_livox` (N×9).
  - `gt_boxes_rgb`, `gt_boxes_thermal`, `gt_boxes_event` (N×4).

**2D boxes are `[x, y, w, h]`** (top-left corner, then size), in the pixels of that camera's image, **not `xyxy`**.
This was checked visually in notebook §4: only that reading sits on the objects.
- Objects outside a camera's view get a **zero-size box** in that camera. Count a box as visible only when w > 1 and
  h > 1, and drop the others.
- **The 2D boxes are the 3D cuboids projected into each camera** (notebook §9), not manual 2D boxes, despite
  the paper. Project the 8 corners of (`location`, `dimensions`, `heading_angles`) with the sequence's
  `calibration.Livox.<cam>` and `<cam>.intrinsic`, take the min/max and clip to the image: this reproduces
  `gt_boxes_*`. On every 10th frame of all sequences: RGB median IoU 1.000 (98.5 % > 0.99, n = 3,831), thermal median
  IoU 1.000 (96.5 % > 0.99, n = 3,732), corner error 0 px at the median and 1 px at p95. Consequences:
  - The boxes enclose the whole cuboid, so they are **looser than hand-drawn 2D boxes**. AP on DSERT is not directly
    comparable with FLIR / CMHT AP.
  - **Occlusion is ignored.** An object the LiDAR annotators saw gets a box in a camera even when it is hidden behind
    another object there. Anything not annotated in LiDAR has no box.
  - A camera's box says nothing about what that camera shows. The thermal and RGB boxes differ by geometry only. A car
    that is invisible in foggy RGB still has an RGB box.
- **3D tracks look keyframed + linearly interpolated** *(inference, notebook §10)*. On moving tracks, the
  world-frame position (`pose @ location`) is piecewise linear: about 19 % of frames show a velocity change, at
  irregular spacing of mostly 1–10 frames. Box size is exactly constant along 88 % of tracks.
- Annotations reach ≈ 70 m.

## 4. Size, conditions and splits

**All 190 sequences and 21,679 labelled frames are present**, and every labelled frame has both its RGB and thermal
image. 7 sequences carry **177 extra images after their last labelled frame** (137 RGB, 40 thermal, e.g.
`Heavy_Rain/2025_07_16_15_04_01` frames 0108+). They have no labels: index frames from `label.pkl`, never from a
directory listing.

| Weather | Sequences | Frames | Minutes | HDR | Low_Light | Normal | Over_Expose | train | val |
|---|---|---|---|---|---|---|---|---|---|
| Clear | 102 | 11,877 | 19.6 | 20 | 29 | 44 | 9 | 72 | 30 |
| Fog | 32 | 3,282 | 5.4 | 0 | 0 | 12 | 20 | 23 | 9 |
| Light_Rain | 17 | 2,214 | 3.7 | 0 | 7 | 10 | 0 | 12 | 5 |
| Heavy_Rain | 18 | 1,898 | 3.1 | 0 | 12 | 6 | 0 | 12 | 6 |
| Light_Snow | 14 | 1,428 | 2.4 | 0 | 13 | 0 | 1 | 8 | 6 |
| Heavy_Snow | 7 | 980 | 1.6 | 0 | 1 | 5 | 1 | 5 | 2 |
| **Total** | **190** | **21,679** | **35.8** | 20 | 62 | 77 | 31 | 132 | 58 |

- **Weather and lighting are confounded:** fog is mostly overexposed, and rain and snow are mostly low light. A
  per-weather result is partly a per-lighting result.
- **No separate "night" tag.** The authors merged Night into Clear (Hugging Face changelog, 2026-05-28). Computed
  from the sun's elevation at the first frame (`dsert_counts.ipynb` §0, location assumed Daejeon): **day 123 sequences
  / 13,444 frames, night (sun < −6°) 65 / 8,014, civil twilight 2 / 221 (train only).** `Low_Light` is almost all
  night: 7,298 of 7,644 frames; the rest are 3 rainy daytime clips from 2025-07-16. Night also contains HDR (624) and
  `Normal` (92). Fog and Over_Expose are daytime only. Light snow is night, heavy snow is mostly daytime.
  **Checked visually** (`dsert_counts.ipynb` §1.1, one random RGB frame per class): the night frame is clearly night
  (streetlights, headlights), and the day frame is daylight even though it is a dark storm clip tagged `Low_Light`
  (`Heavy_Rain/2025_07_16_15_41_00`, 15:41 KST, sun 47°). The twilight frame (sun −0.2°, just before sunrise) is
  snow-washed and cannot confirm or refute its class. The per-sequence class is in the notebook's §1 table.
- **Official split** (`split/train.txt`, `split/val.txt`): sequence-level, written `Weather/sequence`. It has
  **132 train and 58 val** sequences, which matches the README and covers all 190 sequences. The Hugging Face viewer
  shows 136/60. Ignore that, and also ignore raw `wc -l` counts of the files, which give 136/60. The paper calls it
  train/test 7:3. There is **no separate val set**, so one has to be carved out of train if checkpoints are selected.

### 4b. Recording sessions (notebook §11)

- **No sequence continues another.** The smallest gap from one sequence's last frame to the next sequence's first
  frame is 11.6 s (42 gaps are under 1 min). Each sequence is a separate clip of ≤ 14.7 s (median 12 s).
- The folder name (KST) is 3–22 s (median 5.4 s) **before** the first labelled frame. Each clip looks trimmed from a
  slightly longer recording. Folder-name starts inside a session are 24 s to 15 min apart (median 3 min).
- Grouped by gaps < 30 min, the 190 clips come from **23 recording sessions** on 11 days, 1–32 clips each. The sessions
  span ≈ 15.6 h of wall-clock time in total, against 35.8 min released. The longer raw drives are not released.
  Largest session: 2025-04-15 21:00–22:24 UTC, 32 Clear + Fog clips. The session id of every sequence is in
  `sequence_videos/index.csv`.
- **Almost every session puts clips in both train and val** in the official split. There is no frame overlap, but the
  same roads, scenes and probably parked cars appear on both sides. A validation set carved out of train should split
  **by session (or day)**, not by sequence.

## 5. Timing (for world-model clips)

- Frames inside a sequence are **consecutive at ≈ 10 Hz**: Δt median 98.4 ms, p1–p99 98.2–102.5 ms, max 102.7 ms.
  There are **no gaps** and no out-of-order timestamps in any sequence. (The thermal camera natively runs at 30 Hz; the
  release keeps one thermal frame per LiDAR / RGB frame.)
- **RGB ↔ thermal sync is plausible but unproven** (notebook §12). There is one `time_stamp` per frame, no
  per-sensor stamps, and the paper says nothing about triggering. Test: RGB frames t−3…t+3 warped into thermal with
  the homography (§2), with gradient-magnitude NCC against thermal frame t, on the fastest frame (speed / yaw rate) of
  70 sequences. Lag 0 scores best on average (0.138, against 0.132 at −1 and 0.116 at +1), but per frame it wins only
  22 / 70. So the streams line up to within about one frame (≈ 100 ms), with no CMHT-style shift. Sub-frame offsets
  are not excluded. A hint, not significant: earlier RGB frames match better than later ones (−1: 0.132, +1: 0.115,
  s.e. ≈ 0.013), which would fit thermal lagging RGB by a fraction of a frame.
- **Visual check (user, 2026-12-14): RGB and thermal are in sync.** Side-by-side and green/magenta overlay videos
  of the common-FOV frames, with the shared LiDAR boxes drawn in both cameras, on 8 test sequences chosen for motion
  (the 4 with the highest yaw rate, 2 at ≈ 80 km/h, 2 with the most pedestrians; `projects/data_stats/dsert_sync_videos.py`,
  output `$IRWM_OUTPUT_ROOT/dsert/sync_videos/`). The user saw no time offset between the cameras, so paired RGB/thermal
  frames are treated as the same instant. The world-model clips (`dsert_test_s2_c4h3`) step 200 ms between frames:
  measured from `time_stamp` on all 936 clips, 196.4–201.5 ms per step (median 200.7).
- Sequences are short: ≈ 114 frames ≈ 11 s on average, 35.8 min in total.
- DINO-Foresight step ≈ 0.17 s ⇒ **stride 2 = 0.197 s** is the closest. Clip counts (4 context frames + K future
  steps, no window crossing a sequence boundary):

| Stride (step) | K = 1 | K = 3 | K = 6 |
|---|---|---|---|
| 1 (0.10 s) | 15,514 / 5,405 | 15,250 / 5,289 | 14,854 / 5,115 |
| **2 (0.20 s)** | 14,986 / 5,173 | 14,458 / 4,941 | **13,670 / 4,593** |
| 3 (0.30 s) | 14,458 / 4,941 | 13,670 / 4,593 | 12,497 / 4,071 |

(train / val, sliding windows, so neighbouring clips overlap heavily.)

- **Every frame is labelled**, so the clips can be scored at any horizon directly. FLIR v2 needs its separate video
  test split for this.
- **Ego motion:** median 34.5 km/h, p95 74.8. **8.8 % of frames are below 1 km/h**, and 11 sequences are mostly
  stationary (median < 1 km/h, e.g. `Clear/2025_04_01_15_48_30`, waiting at an intersection). On those, copy-last is
  nearly perfect. Consider reporting them apart, or excluding them.

## 6. Classes and boxes

**Per split** (visible boxes thermal / RGB · distinct tracks `(sequence, obj_id)`), from `dsert_counts.ipynb` §3:

| Split | Vehicle | Pedestrian | Bike |
|---|---|---|---|
| train | 21,516 / 22,077 · 417 tracks | 3,836 / 4,022 · 78 | 547 / 664 · 16 |
| val | 9,003 / 9,115 · 172 tracks | 1,033 / 1,086 · 20 | 196 / 204 · **5** |

Val pedestrian and bike AP rest on very few physical objects (20 and 5).

Counts are over all frames, so every object is counted once per frame it appears in.

| Class | 3D objects | Thermal visible | Thermal hidden | RGB visible | RGB hidden |
|---|---|---|---|---|---|
| Vehicle | 31,952 | 30,519 | 4.5 % | 31,192 | 2.4 % |
| Pedestrian | 5,688 | 4,869 | 14.4 % | 5,108 | 10.2 % |
| Bike | 918 | 743 | 19.1 % | 868 | 5.4 % |

- 3 classes only *(paper: vehicle, pedestrian, bike)*. **Bike is small** (< 900 boxes), so its AP will be noisy.
- 36,131 objects are visible in both cameras, **1,037 in RGB only and 0 in thermal only**. The thermal view does not
  cover all of the RGB view: it is **not** wider in practice, even though the paper gives thermal a wider FOV.
- Boxes touching the border: thermal 13.5 % (vehicle), RGB 11.9 %. Some vehicle boxes fill the whole image height
  (very close objects).
- Box heights as a fraction of image height have similar distributions in both cameras. Size buckets would need
  re-normalising: thermal is 480×384, not 640×512.
- **Unlike FLIR v2 (Roadmap R10), both cameras label the same objects.** The boxes are projections of the same 3D
  annotation (§3), so an RGB-vs-IR gap comes from image content, as on aligned FLIR v1, but here with video. The flip
  side: neither camera's labels reflect what that camera can actually see.

### 6b. Do RGB and thermal show the same objects? (`dsert_counts.ipynb` §4)

- **95.5 % of frames have identical visible object sets** in both cameras (train 94.9 %, val 97.1 %). In the other
  977 frames, RGB has extra objects. Thermal never has an object RGB lacks.
- The extras lie in **two vertical strips at the left and right edges of RGB**: the thermal footprint covers
  x ≈ 250–1860 of 1920 RGB px (and a bit more than the RGB height). They are 1,037 boxes, 2.8 % of RGB boxes
  (Vehicle 2.2 %, Pedestrian 4.7 %, Bike 14.4 %).
- For shared objects, with RGB boxes mapped into thermal by the homography: **sizes agree to < 0.5 px** (median size
  ratio 0.998). The only offset is vertical parallax, matching f_t · t_y / Z (≈ 0.65 px at 40–80 m, ≈ 4 px at
  5–10 m). Median IoU is 0.90; 96.4 % of shared objects have IoU ≥ 0.5. Every object with IoU < 0.5 (1,318) touches
  the thermal border, i.e. it is truncated in thermal only.
- Frame categories: **matched 90.5 %, same ids but truncated in thermal 5.0 %, different objects 4.5 %.** 51
  sequences are clean throughout. The mismatches cluster in a few clips with a parked car or cyclist at the edge,
  e.g. `Light_Snow/2025_02_12_04_45_00`, which has no clean frame.
- **Detection implication:** no image alignment is needed. For a fair RGB-vs-thermal comparison, make RGB-only
  boxes ignore regions in the RGB evaluation, or crop/mask RGB to the thermal footprint.

## 7. Image statistics (why it fits the IR thesis)

Mean grey level (± within-frame std), 3 frames per sequence (notebook §7):
- **Low_Light**: RGB ≈ 28, thermal ≈ 132. RGB is nearly black and thermal is unaffected.
- **Over_Expose**: RGB ≈ 222, washed out (fog). Thermal ≈ 113.
- **Heavy rain**: RGB ≈ 38, thermal ≈ 120.
- Thermal stays at ≈ 100–135 in every condition. That is the result of the adaptive tone mapping (§7b), not scene
  temperature. What the encoder sees is the contrast after tone mapping.
- Visual: in fog the RGB vehicle is barely visible until it is very close, while thermal shows it clearly
  (notebook §6, `Fog/2025_04_16_06_45_43`).

## 7b. DSERT thermal is not the same image as FLIR v2 thermal (measured 2026-12-15)

The detectors read FLIR v2's **8-bit JPEG** thermal, not its 16-bit `analyticsData` TIFFs (TechStack §4.1). Both
datasets are therefore 8-bit, and the bit depth is not the difference. The difference is how each camera system maps
the 14-bit radiometric counts to 8-bit grey, and how the frame is resampled.

**Texture and contrast at the encoder input.** Each frame was cropped like the pipeline does (FLIR centre 5:4, DSERT
common FOV, KAIST whole frame), resized to 560×448 with bicubic interpolation, and measured. 120 random frames per
dataset (FLIR v2 thermal train, all of DSERT, KAIST lwir test sets 06–09). Medians:

| Thermal | Noise (1.48·MAD of 3×3 high-pass) | Mean Sobel gradient | Local contrast (std in 15×15 px) | Global std |
|---|---|---|---|---|
| FLIR v2 train | 3.95 | 39.7 | 7.2 | 64 |
| **DSERT** | **0.82** | **17.3** | **2.8** | **35** |
| KAIST lwir | 0.66 | 14.8 | 2.6 | 26 |

At native resolution (150–300 frames): FLIR v2 uses all 256 grey levels in the median frame (p99 − p1 = 225), with
almost no clipping. DSERT uses 225 levels in the median frame (p99 − p1 = 163), and only 73 at the 5th percentile
(p99 − p1 = 39, per-frame std 9–74 across the 5–95 % range).

- **FLIR v2** uses FLIR's AGC with detail enhancement: crisp edges, visible sensor grain, and every frame stretched to
  roughly 20–220.
- **DSERT** is smooth and low in contrast, with about 2.3× less gradient and 2.5× less local contrast than FLIR v2, and
  almost no grain. In texture it resembles KAIST lwir, not FLIR v2. Likely causes are the rectification resampling
  (plus possible denoising) and a tone mapping with limited gain. They have not been separated.
- **The tone mapping is an adaptive global mapping, not a per-frame full-range stretch.** In 10 random sequences, p1
  and p99 drift by a median of 1 grey level per frame. In clear weather a sequence spans ≈ 15–250; in rain, fog and
  snow it spans only ≈ 60–170, so the gain is limited when the scene's temperature span is small. A few clips show
  adaptation jumps: the median grey level changes by up to 39 levels within a sequence (sampled every 2nd frame), while
  in 5 FLIR video-test sequences it changes by ≤ 5.
- **Resolution:** the DSERT common-FOV crop (467×354) is **upsampled** 1.2× to the encoder input, while FLIR's
  640×512 is **downsampled** 0.875×. A DSERT token carries less sensor detail.
- **Raw data:** DSERT releases no 16-bit thermal. FLIR v2 ships the 16-bit TIFF for every thermal frame (train 10,742,
  val 1,144, video test 3,749).

**Consequences.**
1. Within DSERT, nothing changes: heads train and test on DSERT thermal, and RGB vs IR is a paired comparison.
2. **"Thermal" is not one modality across datasets**; it is the sensor plus its processing. Differences in H1/H2 effect
   sizes between FLIR v2 and DSERT can come from the tone mapping as well as from scenes and weather.
3. **H5 confound:** H5 says DINO-Foresight forecasts low-texture thermal less well. DSERT thermal is much lower in
   texture than FLIR v2, so a larger IR penalty on DSERT than on FLIR would be partly an image-processing effect.
4. **R4 was checked on FLIR only.** FLIR thermal has std 0.236 (normalised std ≈ 1.04). DSERT has std ≈ 0.14, which is
   ≈ 0.6 after ImageNet normalisation. DINOv2 gets a flatter input than the one R4 validated, and the Cityscapes PCA
   (H3) may lose more on it.
5. Heads cannot be transferred across datasets (the label spaces differ as well).
6. **In bad weather the thermal problem is partly limited gain, not physics.** The narrow grey range in fog, rain and
   snow lowers IR AP in exactly the conditions where thermal should help. Without raw data, sensor limits and tone
   mapping cannot be separated.
7. **Adaptation jumps** look like scene change to the world model and inflate the feature error of copy-last and of
   the forecast in those clips.

**Workarounds, cheapest first.**
1. Compare cameras only within a dataset, with paired contrasts (already the protocol). Quote this table next to any
   cross-dataset statement.
2. **Use the difference to test H5:** FLIR v2 is the high-texture case, and KAIST and DSERT are the low-texture ones.
   The clean version renders FLIR v2's 16-bit TIFFs twice, once with FLIR-like local enhancement and once with a
   DSERT-like global mapping. The scenes are then identical and only the processing changes.
3. Ablation: a DSERT thermal preprocessing switch (`none` vs CLAHE / local contrast enhancement tuned to FLIR's local
   contrast), then retrain the IR head and rerun the rollouts. It restores contrast but not the lost detail, and it
   amplifies artefacts.
4. Per-dataset normalisation statistics for thermal (an R4 follow-up; departs from DINO-Foresight fidelity, so it needs
   a spec entry).
5. Ask the authors for raw or unrectified 14-bit thermal (outward contact; user decision).
6. Flag clips whose median grey level jumps by more than ≈ 15 levels, and report world-model results with and without
   them.

## 8. Fit with the project

| Need (Mission) | DSERT-RoLL |
|---|---|
| Video for zero-shot DINO-Foresight (4 context, 1/3/6 steps) | ✅ 10 Hz, gap-free, ≈ 18k clips at stride 2 |
| Paired RGB + IR of the same scenes | ✅ same rig, nearly coaxial cameras, per-sequence calibration; sync within ≈ 1 frame (not proven finer) |
| Same objects labelled in both modalities | ✅ boxes come from one 3D annotation, so there is no R10 asymmetry |
| Conditions where IR should help | ✅ 62 low-light, 31 overexposed and 32 fog sequences |
| Label space comparable with FLIR / CMHT | ⚠️ only Vehicle / Pedestrian / Bike, and loose projected boxes |
| Pixel-aligned pairs | ⚠️ not pixel-aligned, but registrable by a homography to a few px beyond ≈ 10 m (§2); not needed for detection |

Compared with CMHT (4 drives, IR label time shift, 1280×720 Logitech RGB):
- more and more varied scenes (23 recording sessions on 11 days, 190 short clips; weather is tied to the day);
- no label time-shift problem found so far: per-camera boxes with shared ids, and no lag visible in notebook §6;
- a high-quality RGB camera.

## 9. Open questions / decisions (user)

1. Does DSERT-RoLL replace CMHT or join it, and does it become a world-model test set next to FLIR v2 video? It needs
   a constitution change log entry and a roadmap feature (`/create_specs`).
2. Label space: all 3 classes, or vehicle + pedestrian (bike is small)? Hidden boxes (zero-size) are dropped, but
   what about boxes clipped at the border? *Default: all 3 classes; boxes clipped to the common FOV are kept if
   > 1 native px wide and high (§13).*
3. Validation split: carve a held-out set from the 132 train sequences, and keep the official 58 as test. Split
   **by recording session or day** (§4b), keeping a weather / lighting mix. Note that the official train/test split
   already shares sessions. *Default chosen in `dsert_v1`: by sequence, stratified; see §13.4 for why.*
4. Stationary sequences: keep, exclude, or report separately for the world-model evaluation?
5. Is the 8-bit tone-mapped thermal acceptable as the IR input? FLIR v2's input is also 8-bit, but DSERT's is
   ≈ 2.5× lower in local contrast, smoother, adaptively tone-mapped and upsampled (§7b). No raw 16-bit thermal is in
   the release. *Suggested: accept it, compare cameras within a dataset only, and use the FLIR-vs-DSERT texture gap as
   an H5 test (§7b, workaround 2).*
6. ~~Confirm the 2D boxes are projected 3D boxes.~~ Confirmed (§3). Still open: are loose, occlusion-blind boxes
   acceptable for detection AP, and should occluded objects become ignore regions?
7. ~~Confirm which `Low_Light` sequences are actual night.~~ Done from sun elevation and checked visually (§4). The folder name is
   **local time (KST, UTC+9)**, while `time_stamp` is UTC epoch. For example, `Clear/2025_04_01_15_33_39` has `time_stamp` 1.7434892e18 = 06:33 UTC.
   So the time of day can be read straight from the folder name, which is 3–22 s before the first frame (§4b).

## 13. Comparing the RGB and IR heads: problems found, and what the pipeline does (2026-12-10)

Measured on all 21,679 frames before training (ad-hoc scripts, now reproduced by `projects/data_stats/dsert_splits.py` and the
`data` tests in `tests/test_dsert.py`).

1. **The `native` crop is not neutral on DSERT (the largest problem).** `native` centre-crops to 5:4. That is an
   identity for thermal (480×384), but it keeps x 210–1710 of RGB (1920×1200), while thermal sees RGB x ≈ 238–1874.
   Under `native`, 12.8 % of train vehicles are truncated in RGB but not in thermal, and 1.4 % disappear from RGB
   while visible in thermal. Pixels and GT both differ by modality, which is not a modality effect.
   **Pipeline:** `fov=common` (default) crops both cameras to the region both see under all 3 calibration sets
   (`derive_common_fov_crops`: RGB x 259–1850, thermal x 7–474 / y 15–369) and resamples both to 560×448. Inside
   it, **99.6 % of frames have identical visible object sets** (train 99.59 %, val 99.64 %, test 99.66 %; it was
   95.5 % uncropped and 90.5 % "matched" in §6b), and per-class box counts differ by ≤ 0.3 %. Objects outside the
   common FOV are dropped from targets **and** GT (RGB 826 / thermal 91 train boxes), so neither head is scored on
   objects the other cannot see.
2. **Object scale differs by modality.** Under `native`, thermal boxes are ≈ 7 % smaller than RGB boxes in
   encoder pixels (median height ratio 0.932), because thermal has a wider vertical FOV. With the common-FOV crop
   the ratio is **1.010** (p5–p95 1.005–1.019). Both crops have aspect ≈ 1.32, so resampling to 5:4 squeezes both
   by the same ≈ 6 %. Size buckets (APS/M/L) are normalised from the common-FOV frame, so they hold the same objects
   in both modalities.
3. **Calibration trap (§2) is harmless for detection.** Each camera uses its own boxes. `calibration_homography`
   uses the Livox transforms, not the stale `Thermal_L.extrinsic`. One subtlety: my first FOV estimate rounded the
   homography and zeroed its projective terms (≈ 1e-6), which moved the edges by up to 20 px. The committed crops
   come from the unrounded homography, and a `data` test checks them against every sequence's calibration.
4. **No validation split.** The official split is train/test only. `dsert_v1` carves val **by sequence**,
   stratified by (weather, light): 15 % of each stratum with ≥ 3 sequences (20 sequences, 2,508 frames). Train is
   112 sequences / 13,534 frames, and test = official val (58 / 5,637). §9.3 suggested splitting by session, but
   fog (2 sessions, almost all in one) and snow (2 sessions) would then leave train. The official test already shares
   sessions with train, so a sequence-level val relates to train the way test does, and is the better predictor of
   test AP for checkpoint selection. **Both val and test AP are optimistic** (same roads and probably the same
   parked cars as train), equally for both modalities.
5. **Small classes on few objects.** In test, bike has 196 boxes and pedestrian ≈ 1,030, from 5 and 20 physical
   tracks. Per-class AP for bike says little; compare modalities on vehicle (+ pedestrian) and treat bike as
   anecdotal. All 3 classes are trained.
6. **Frames are not independent.** At 10 Hz, consecutive frames are near-duplicates, and 11 sequences are almost
   stationary. A per-frame CI would be far too narrow, so any CI must bootstrap **by sequence**. `dsert.train_stride`
   (default 1) can subsample train frames to halve the epoch.
7. **Labels are modality-blind, by design.** Boxes come from LiDAR, so a car invisible in foggy or night RGB still has
   an RGB box. This is the right GT for "which camera detects the objects that are there", which is the IR thesis.
   It also means RGB heads are trained on targets they cannot see, and RGB AP in fog / low light will be low partly
   for that reason. The boxes are loose and occlusion-blind, equally in both cameras (same 3D boxes). Objects
   beyond the ≈ 70 m annotation range or missed by the LiDAR are unlabelled. Detections on them count as FPs for
   both heads, slightly more for RGB if it resolves far objects better.
8. **Condition breakdowns are confounded and thin.** Weather goes with lighting (§4), and test has 1–2 sequences
   of each snow / heavy-rain combination. Report per time of day (day/night), not per weather cell, and only with
   sequence-bootstrap CIs.
9. **Residual timing.** Each camera's boxes are projected at the LiDAR time stamp. The RGB-vs-thermal check (§5)
   rules out a lag of ≥ 1 frame, but a sub-frame lag of one camera to the LiDAR would shift that camera's boxes on
   fast turns. It is not measured, and probably small next to the loose cuboid boxes.
10. **Thermal input is 8-bit, adaptively tone-mapped, low in contrast, and upsampled** (467×354 native → 560×448;
    §7b), while RGB is downsampled ≈ 2.8×. That difference is part of the modality, not an artefact to remove, but it should be stated
    alongside any RGB-vs-IR result.
11. **Some sequences have blank cameras (checked 2026-12-14 over all 190 sequences: byte-identical consecutive
    frames, per-frame contrast, frame-to-frame change, then by eye).** The LiDAR boxes are still there, so blank
    frames count as misses for the head on that camera. "Test" below is the official val split (= `dsert_v1` test).

    | Sequence | Split | RGB | Thermal | Boxes |
    |---|---|---|---|---|
    | `Heavy_Snow/2025_02_12_07_54_14` | test | **frozen pure white**: 147 of 148 JPEGs byte-identical, 255 everywhere | **featureless** (fixed-pattern noise only, even contrast-stretched) | 246 vehicle |
    | `Heavy_Snow/2025_02_12_05_29_33` | test | near-black (mean 5); stretched shows only snow glare and a few lights | **featureless** | 89 vehicle |
    | `Light_Snow/2025_02_12_08_15_05` | test | **saturated pure white**, all 36 frames (not frozen, but 255 everywhere) | fine, pedestrian clearly visible | 36 pedestrian |
    | `Heavy_Snow/2025_02_12_07_32_26`, `_07_34_05`, `_05_26_58` | train | snow on the lens, scene barely visible | **featureless** | |
    | `Heavy_Snow/2025_02_12_07_26_35`, `_07_31_46` | train | snow on the lens, washed out | 07_26_35 shows hot cars; 07_31_46 featureless | |

    - **Heavy snow is a sensor-obstruction condition, not a "thermal sees through snow" one.** The thermal lens seems
      covered in 6 of 7 heavy-snow sequences (per-frame std 6–11 vs a dataset median of 39), and RGB is covered or
      washed out in all 7. Do not read heavy-snow AP as a modality comparison.
    - **The two test snow sequences carry no signal in either camera** (335 vehicle boxes). They lower both heads
      equally and cannot be detected by any image model. Report test AP with and without them.
      `Light_Snow/08_15_05` is different: RGB fails, thermal works. That is the real domain-shift case and should stay.
    - **Overexposed RGB** in `Clear/2025_07_06_*` (18_29_59, 18_30_50, 17_38_51 train; 16_16_34, 17_36_45 test) is
      near-saturated but keeps some structure, with thermal normal. This matches their `Over_Expose` label and stays.
    - **Not defects:** frames with no change from the previous frame in both cameras (e.g. `Clear/2025_04_14_03_10_04`)
      are the ego car standing still, and dark RGB in `Low_Light` sequences is the expected condition.
    - The two analysis notebooks disagree here: `dsert_wm_rollout.ipynb` drops only `Heavy_Snow/07_54_14` (and wrongly
      calls its thermal normal and `Light_Snow/08_15_05` "2 duplicates"). `dsert_test_eval.ipynb` (2026-12-15, user
      decision) drops all 3 test sequences above, including `Light_Snow/08_15_05`: RGB cannot work there at all, so
      the cameras are not comparable on it. Its §0 scores them separately (heavy snow: vehicle AP50 ≈ 0 for both
      cameras; light snow over-exposed: pedestrian AP50 RGB 0.000, thermal 0.738), and the rest uses 55 sequences.

**Training defaults** (`conf/train_dsert.yaml`): heads `dsert_dinopca_{rgb,ir}`, the CMHT / KAIST baseline recipe
(20 epochs, lr 1e-4 → ×0.1 at 15, flip only, val every 2 epochs, best `val/AP` exported), negatives sampled at
`empty_ratio` 0.25. That asks for more empty frames than the ≈ 1.9k there are, so all of them are used. L4 estimate:
≈ 21.5 min per epoch, ≈ 7.5 h per head (720 min limit, auto-requeue). Each job stages only its own camera.
