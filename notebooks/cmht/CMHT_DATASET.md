# CMHT dataset — working notes

What we know about the CMHT data, how it's loaded in this repo, and the traps.
Written 2026-12-07 after building the dataloader (commit `d7801de`).
**Updated 2026-12-09: the night IR labels are attached to the wrong IR images (time shift up to ≈ 1.25 s).
Cause, evidence and the exact fix are in §8. Read it before training or evaluating anything on IR.**
**Updated 2026-12-10: the `/Labels_3D` time offset is a LiDAR clock offset, not wrong labels; RGB labels are confirmed
as the time reference; the LiDAR→RGB projection is recovered exactly from the labels (§9).**
**Updated 2026-12-10 (later): the 13 / 4 missing IR label messages on `night_rain_0` / `night_rain_1` all sit on bursts
of empty IR frames, so source label N of every IR message follows from a rule, with no estimation (§8.5).**
Goal of using it: repeat the KAIST experiments — train an RGB and an IR detector,
then check whether the world model's predicted frames hurt IR detection more than RGB.

## 1. Where things are

| What | Path |
|---|---|
| Raw data (read-only, 58 GB) | `$IRWM_DATA_ROOT/cmht-autonomous-driving/data/<drive>.mcap` (+ `README.md` dataset card) |
| Extracted frames (11 GB, done) | `$IRWM_CACHE_ROOT/cmht/frames/<drive>/{rgb,thermal}/<frame:06d>.png` + `<drive>/index.json` |
| Split windows (committed) | `lib/irwm/data/cmht_splits/cmht_v1.json` (SHA-256 `f041903f…cacaa`, checked by a test) |
| Reader | `lib/irwm/data/cmht.py` (`CmhtSplit`, `CmhtImageDataset`, constants) |
| Extractor | `lib/irwm/data/cmht_extract.py`, run with `uv run python projects/data_stats/extract_cmht.py install=true` |
| Data module | `CmhtDetectionDataModule` in `lib/irwm/data/detection.py` |
| Tests | `tests/test_cmht.py` (real-data tests are behind the `data` marker) |
| RGB↔IR alignment analysis | `notebooks/cmht/rgb_ir_alignment.ipynb` + helper `rgb_ir_align.py` (FOV, windowed lag; §8) |
| Label-sync check (2026-12-09) | `notebooks/cmht/label_sync/*.py`; label messages cached in `$IRWM_CACHE_ROOT/cmht/label_sync/labels_<drive>.pkl` (§8.5) |
| 3D-label time check (2026-12-10) | `notebooks/cmht/label_sync/labels3d_time_check.ipynb`: LiDAR→RGB projection fit, 3D boxes and LiDAR scans drawn on the RGB images (§9) |

`IRWM_DATA_ROOT=/home/leonardo.ulloa/projects/data`, `IRWM_CACHE_ROOT=~/irwm/cache`.
Re-running the extractor is safe: it skips existing PNGs and writes `index.json` last.

## 2. The raw dataset

- McMaster CMHT, downtown Hamilton (Ontario). Rig: Velodyne HDL-32E LiDAR, Logitech Brio RGB,
  FLIR A65 thermal, Retina-4fn radar, GPS/IMU. Licence CC0.
- Voxel51/FiftyOne repackaging: **one MCAP (ROS2) file per drive**, 4 drives:

| Drive | Length | Lighting | RGB topic | Notes |
|---|---|---|---|---|
| `dusk_clear_0` | 533.7 s | dusk | `/Camera` | LiDAR topic `/Lidar` |
| `night_rain_0` | 472.6 s | night, rain | `/Cam_Image` | LiDAR `/PCL`; 24 empty IR frames |
| `night_rain_1` | 208.2 s | night, rain | `/Cam_Image` | 4 empty IR frames |
| `night_rain_2` | 67.1 s | night, rain | `/Cam_Image` | too short to split → train only |

- **Thermal:** `/IR_Image`, 640×512, `mono8`. **RGB:** 1280×720, `bgr8` (we convert to RGB on extraction).
- Topic names differ between drives (see table); `IMAGE_TOPICS` / `LABEL_TOPICS` in `cmht.py` handle it.
- Both cameras are triggered by the LiDAR (per the dataset card): ≈10 Hz, the two cameras fire ≈25 ms apart.
  They are **not pixel-aligned** (different lenses, positions, fields of view) — there is no
  registered RGB/IR pair like KAIST. Radar/GPS/IMU are only approximately synchronised (unused).
  **But at night the IR stream does not keep pace:** median frame spacing IR 100.3 ms vs RGB 99.7 ms, so IR falls
  ≈ 1 frame behind every 10–12 s (night_rain_0 ends 38 messages behind RGB). At dusk both are 100.0 ms (§8).
- `header.stamp` was broken in the raw bags (LiDAR and cameras: placeholder `sec=0` plus a `nanosec` counter that is
  not a clock), so there is **no capture time**. The repackager replaced it with the log time = the time the recorder
  *received* the message. **Use MCAP log time as the timestamp everywhere**, but know what it is: RGB and IR log
  times agree with each other (images at the same log time show the same scene), while the LiDAR log times drift
  away from the camera log times on night_rain_0 (up to ≈ 3.3 s after 150 s) and night_rain_1 (≈ 0.25 s at the end).
  Never use LiDAR / `/Labels_3D` log time as the reference for camera timing. Checked visually on 2026-12-10 (§9):
  a LiDAR scan shows the scene of the camera images logged up to 3.3 s *after* it. Log time is never earlier than
  capture, so the camera side most likely had a growing receive backlog at night (inference, not shown).
- No `/tf`; calibration isn't in the MCAP.

## 3. Labels

- Topics `/Labels_2D_front` (RGB) and `/Labels_2D_ir` (thermal), `vision_msgs/Detection2DArray`.
  Also `/Labels_3D` (LiDAR 3D boxes, unused for training; stored at the LiDAR scan's log time).
- **The 2D boxes are not hand-labelled.** They are the hand-labelled 3D LiDAR boxes projected into each
  camera by the repackager (pinhole projection with the per-drive calibration JSON, which is not in the MCAP).
  Source label N is projected into both cameras, so RGB label N and IR label N are the same objects at the
  same instant. The repackager stored label N at the log time of camera image N of the original authors'
  "extracted" frame set (matched to the bag by pixel content), **not** at the image nearest in time (§8).
  **Confirmed for RGB (§9):** RGB label k is exactly the projection of 3D label k (0.00 px median, one calibration
  for all drives). Consequences: an object the LiDAR didn't see has no box (even if it's visible),
  occluded objects can still get a box, and box tightness varies.
- The dataset card says "normalized" boxes, but **they are in pixels** (centre x, centre y, w, h).
  We clip them to the image and drop degenerate ones.
- Each label message has exactly the same log time as its image → join on log time (the extractor raises
  on a label without an image). Object ids are numeric strings in the MCAP (ints in `index.json`), **shared across the two cameras** and across
  time (tracks), so they could support cross-camera matching or tracking.
- Labelled ≠ every frame: ~64–96% of frames have a label message, depending on drive. A label message with
  zero detections is a **negative** (image checked, nothing there); a frame with no label message is
  **unlabelled** and is never used for training/eval.
- **Night IR labels are shifted in time (superseded 2026-12-09).** The earlier note said "≈ 10 % of `night_rain_0`
  IR frames have visibly shifted boxes; keep all labels". That was wrong in scale: on every night drive the IR
  label stored with an IR image describes the scene up to ≈ 1.25 s *earlier*, for most of the drive. The boxes
  themselves are correct projections; they sit on the wrong image. RGB labels are fine. See §8. The
  "keep all labels" decision needs revisiting (§8.6).

Raw source-class counts per drive (from `index.json`; neg = labelled frames with no boxes):

| Drive / camera | Car | Van | Truck | LongVeh | Bus | Ped | BicycleRider | BabyCart | FireHydrant | neg |
|---|---|---|---|---|---|---|---|---|---|---|
| dusk rgb | 1541 | 29 | 506 | – | – | 15 | – | – | – | 1720 |
| dusk thermal | 1211 | 28 | 411 | – | – | 7 | – | – | – | 2003 |
| nr0 rgb | 2404 | 682 | 50 | 59 | 53 | 109 | 2 | – | 8 | 1100 |
| nr0 thermal | 2074 | 635 | 32 | 42 | 41 | 35 | – | – | – | 1309 |
| nr1 rgb | 2104 | 311 | 268 | – | – | 76 | 37 | 63 | 1 | 408 |
| nr1 thermal | 1233 | 229 | 139 | – | – | – | 22 | 55 | – | 771 |
| nr2 rgb | 463 | 170 | 117 | – | – | – | – | – | – | 225 |
| nr2 thermal | 306 | 131 | 85 | – | – | – | – | – | – | 291 |

Thermal has fewer boxes than RGB for the same scene (narrower field of view, different projection).

### Class mapping (user decision)

> **Superseded 2026-12-07:** the label space is now **car / van / truck** (one class per source class; LongVehicle,
> Bus, Pedestrian, BicycleRider, BabyCart are ignore regions). See `CMHT_CLASS_NAMES` / `IGNORE_CLASSES` in
> `cmht.py` and `spec/constitution/TechStack.md`. The table below and the box counts in §4 are from the old mapping.

| Label | Name | Source classes | COCO category id |
|---|---|---|---|
| 0 | car | Car, Van, LongVehicle | 1 |
| 1 | truck | Truck | 2 |
| 2 | bus | Bus | 3 |
| 3 | pedestrian | Pedestrian, BicycleRider, BabyCart | 4 |

FireHydrant is dropped (treated as background). An unknown class raises an error.

## 4. Splits (`cmht_v1`, user decision)

Per drive, by **time** (log time): trim 15 s at each end (vehicle starting/stopping), then
70% train | 30 s gap | 10% val | 30 s gap | 20% test. `night_rain_2` after trimming → all train.
Gaps keep near-duplicate consecutive frames from leaking across splits.
`split_of(drive, t)` / `load_split_set()` in `cmht.py`; the windows file is write-once.

Boxes after class mapping:

| Split | RGB frames (neg) | RGB boxes | Thermal frames | Thermal boxes |
|---|---|---|---|---|
| train | 4882 (1684) | car 4917, truck 328, bus 53, ped 192 | 4854 | car 3976, truck 187, bus 41, ped 40 |
| val | 835 | car 394, truck 266, ped 6 | 820 | car 306, truck 252, ped 3 |
| test | 1294 | car 773, truck 17 | 1303 | car 518 only |

**⚠ Test is practically car-only.** Thermal test has only cars; no bus or pedestrian in val/test; val trucks come
mostly from one dusk stretch. So test mAP is effectively car AP, and other classes can't be scored on test.
Rare classes appear only in a few short stretches, so re-cutting the fractions doesn't fix it. Options:
report car AP (recommended for the RGB-vs-IR comparison), or train car-only. Not decided yet.

## 5. Loading in code

```python
from irwm.utils.paths import load_env
load_env()
from irwm.data.detection import CmhtDetectionDataModule
from irwm.data.cmht import CmhtSplit, CMHT_CLASS_NAMES

dm = CmhtDetectionDataModule(modality="thermal",  # or "rgb"
                             batch_size=16, num_workers=8,
                             empty_ratio=0.25, train_eval_stride=10)
dm.setup()                      # ~1 s
batch = next(iter(dm.train_dataloader()))   # batch["images"], batch["targets"][i]["boxes"]
dm.val_gt                       # COCO-format GT dict for val

split = CmhtSplit.load("rgb", "test")       # records with boxes (xywh px), labels, object_ids, log_time_ns, drive…
```

- `CmhtSplit` has the same interface as the KAIST/FLIR splits, so `FlirDetectionDataset` and the
  existing training code work unchanged. `image_id = drive_no·10⁶ + frame` (drive_no 1..4).
- Preprocessing policy `native`: centre-crop to 5:4, resize to 448×560 (32×40 DINO tokens). Thermal 640×512 is
  already 5:4. **RGB keeps only the centre 900×720 of 1280×720**: boxes near the left/right edges are cut away.
  This also makes the RGB field of view closer to IR's.
- COCO GT areas are normalised to 640×512 so small/medium/large buckets mean the same in both modalities.
- Negatives come from `EmptyMixSampler` (`empty_ratio` of the epoch), same as KAIST.
  Epoch size: RGB 3014 positives → 3768 frames; thermal 2780 → 3475.
- Throughput (8 workers): 223 img/s RGB, 408 img/s thermal — far above training speed.

## 6. For world-model clips (next step)

- Frames are ≈10 Hz (~100 ms apart, jitter of a few ms). KAIST clips used stride 2 ≈ 0.2 s horizon per step.
- **Step by log time, not frame index.** 28 thermal frames were 0×0 (bursts of 4) and are skipped; their times
  are in `index.json` → `cameras.thermal.dropped_log_time_ns`. Frame numbers are contiguous indices of the
  frames that *were* kept, so a gap in time is not visible in the index. Check `Δt` when building clips.
- RGB and thermal frame counts differ per drive (e.g. dusk 5299 vs 5269), so frame *k* in RGB is not frame *k*
  in thermal. Pair cameras by nearest log time (~25 ms offset) if ever needed.
- Unlabelled frames are in the cache too (all frames were extracted) and can serve as context frames;
  only the predicted target frame needs labels.
- Keep the clip windows inside one split window so no context frame leaks across the train/val/test gaps.
- **Night IR target labels must be the corrected ones (§8).** With the stored labels, an IR target frame carries
  boxes from up to ≈ 1.25 s earlier, far more than the 0.2 s prediction horizon: any "IR degrades more"
  result would be label timing, not the world model.

## 7. `index.json` format (format 1)

```
{format, drive, t_start_ns, t_end_ns, source{file,size_bytes,mtime_ns,message_count}, png_compress_level,
 cameras: {rgb|thermal: {topic, label_topic, width, height, encoding,
                         log_time_ns: [per kept frame],
                         dropped_log_time_ns: [...],
                         labels: {"<frame>": [[source_class, object_id, cx, cy, w, h], ...]}}}}
```
A frame missing from `labels` is unlabelled; a key with `[]` is a negative.

## 8. RGB↔IR label time shift (found 2026-12-09)

### 8.1 Finding

On the three night drives, **each IR label is stored on an IR image that comes up to ≈ 1.25 s after the scene the
label describes.** The IR boxes are correct projections with the right calibration; only the image they are attached
to is wrong. RGB labels sit on the right RGB images. Dusk is unaffected. The sensors themselves are fine: RGB and IR
images at the same log time show the same scene.

Stored-time offset between IR label N and RGB label N (same source label), `night_rain_0` sampled in 25 s bins:

| Drive | Offset IR(N) − RGB(N) |
|---|---|
| `dusk_clear_0` | −2 ms throughout (the cameras' normal ≈ 0–25 ms phase) |
| `night_rain_0` | ≈ 0 to 50 s → ≈ 710–850 ms (75–125 s) → ≈ 1240 ms (150–200 s) → ≈ 810–1070 ms (225–450 s) |
| `night_rain_1` | ≈ 0 (0–25 s) → ≈ 810–1090 ms (50–125 s) → ≈ 1140–1160 ms (150–200 s) |
| `night_rain_2` | 95 → 182 → 270 ms (0, 25, 50 s) |

### 8.2 Cause (from the dataset card + our checks)

1. The original authors built a "frame-by-frame extracted" release from the bags with ROS2
   `ApproximateTimeSynchronizer` (50 ns tolerance). It numbers frame sets N: LiDAR N, RGB image N, IR image N.
   They hand-labelled the 3D boxes on LiDAR N.
2. `header.stamp` was a non-clock counter in every bag (§2). *Our inference:* synchronising on those stamps is in
   effect pairing by sequence, not by time. It holds only while the streams tick together. At dusk they do. At night
   IR runs ≈ 0.6 % slower and drops frames, so IR image N drifts later than LiDAR N / RGB N.
3. The repackager kept the authors' sets: label N, projected into each camera, was stored at the log time of that
   camera's image N (found in the bag by pixel equality). So the drift of the IR sets went straight into the labels.
4. The empty (0×0) IR frames still count in the IR sequence: each one takes a set index N. RGB image N of those sets
   is normal, so RGB label N exists, but IR label N "falls on" an empty image and the repackager stored no message
   for it. That is the whole IR message deficit (§8.5). Both the time shift (1–3) and the missing messages (4) are
   side effects of pairing by sequence two streams that don't tick at the same rate.

Layers, to keep apart: the authors paired sensors **by index** (set N); the repackager encoded that pairing as
**log-time equality** (label N gets the log time of image N); our extractor reads it back by exact log time. Matching
by log time therefore reproduces the authors' index pairing, which is wrong for IR at night.

### 8.3 Evidence

- **Same-source twins (`label_sync/twin.py`, `twinfit.py`).** RGB label N vs IR label N, far border-free boxes
  (RGB box height 10–90 px): the RGB→IR similarity fitted on them is the same on dusk, `night_rain_0` and
  `night_rain_2` (scale ≈ 1.03, translation ≈ (−329, −100) px), with median error 1.1–1.3 px. So IR label N is the
  same instant as RGB label N, and the night calibration matches dusk. (`night_rain_1`: 4.6 px, its index
  alignment is loose in places.) Using all boxes (near objects with parallax, part out of frame) the median is
  21–37 px at night: that number reflects box selection, not calibration.
- **Their stored times differ** by the offsets of §8.1.
- **Images are in sync** (edge NCC of warped RGB vs IR peaks at lag 0, notebook §6b). **RGB labels sit on their
  own images** (box/ring edge contrast peaks at frame offset 0); IR labels peak at −8 to −10 frames at night
  (notebook §6c).
- **Frame cadence:** IR falls behind RGB at night (§2); the accumulated deficit × 100 ms roughly tracks the shift
  over the first ≈ 200 s (it does not explain the later `night_rain_0` plateau exactly).
- **`/Labels_3D` log times are not a usable reference:** RGB label k vs 3D label k is 1–7 ms at dusk, but on
  `night_rain_0` it drifts from ≈ 26 ms to ≈ 2.9 s after 150 s (`night_rain_1`: up to ≈ 0.2 s). Since RGB labels fit
  RGB images, it is the LiDAR log times that disagree with the cameras. Confirmed by direct projection of the 3D
  boxes and LiDAR scans into the RGB images (§9).

Label message counts (`label_sync/indexcheck.py`):

| Drive | `/Labels_3D` | `/Labels_2D_front` | `/Labels_2D_ir` |
|---|---|---|---|
| `dusk_clear_0` | 3377 | 3377 | 3377 |
| `night_rain_0` | 3121 | 3121 | 3108 (13 missing, on empty IR frames, §8.5) |
| `night_rain_1` | 1868 | 1868 | 1864 (4 missing, on empty IR frames, §8.5) |
| `night_rain_2` | 497 (fewer, cause unknown) | 647 | 647 |

### 8.4 The windowed lag estimate is superseded

`rgb_ir_alignment.ipynb` §6–§13 *estimated* the shift by matching RGB and IR labels in 20 s windows (lag(t) curve).
It agrees with the exact offsets where it had evidence, but is wrong where it interpolated or extrapolated:
`night_rain_0` 150–200 s (estimate ≈ 700–850 ms, true ≈ 1240 ms); start of `night_rain_1` (estimate ≈ 680 ms,
true ≈ 0, an edge artefact of the running median); the held-flat ends (e.g. `night_rain_1` 150–200 s: 950 vs
≈ 1150 ms). **Do not train with the lag(t) curve.** The notebook still describes the windowed estimate; it needs a
§14 with this finding.

Also from that notebook: one RGB→IR similarity holds for all drives (dusk RANSAC fit `A`: scale 1.025, rot 0.17°,
translation (−327, −100) under the car/van/truck label space). IR sees only the centre ≈ 626 × 501 px of the RGB
image. A drive's own RANSAC fit on nearest-time pairs absorbs part of its lag (`night_rain_2`: scale 0.98,
tx −294), so use the dusk fit or the same-source-twin fit, never per-drive nearest-time fits at night.

### 8.5 The exact fix (to implement)

**Attach IR label N to the IR image nearest in log time to RGB label N's image** (the RGB image of the same source
label; its time is correct). Per frame, no estimation.

The fix has two steps: **(1) find source label N of each IR message**, **(2) attach IR label N to the IR image
nearest RGB image N** (≤ 50 ms). Step 2 is what corrects the time; step 1 is needed before it, because pairing
IR message k with RGB label k is wrong after the first missing message (it would pair labels 4–13 apart, ≈ 0.4–1.3 s,
on 81 % of `night_rain_0` and 69 % of `night_rain_1` IR messages).

- Dusk and `night_rain_2`: counts are equal, so label N = k-th message of each topic. Direct.
- `night_rain_0` / `night_rain_1`: IR has 13 / 4 fewer messages. **N = k + (number of IR messages missing before k)**,
  with the missing messages located exactly (2026-12-10, `missing_ir.py`):

  | Drive | IR message k from | Shift (N = k + shift) | Cause: empty IR burst at |
  |---|---|---|---|
  | `night_rain_1` | 575 | 4 | 57.8–58.4 s |
  | `night_rain_0` | 600 | 4 | 63.3–63.9 s |
  | | 1273 | 8 | 152.0–152.6 s |
  | | 2378 | 12 | 324.0–324.6 s |
  | | 3088 | 13 | 456.7–457.3 s (only 1 lost: the burst overlaps the end of a labelled run) |

  `night_rain_0`'s other bursts (380, 423 s) fall in unlabelled stretches and lose nothing.

  **How the losses are found (gap pattern).** Each label message is put on its camera's frame number, counting
  the full frame sequence with the empty IR frames (`dropped_log_time_ns`). Labelled frames come in long runs of
  consecutive frames separated by gaps (unlabelled stretches). A source label N that wasn't annotated is missing in
  both cameras, so RGB and IR have the same gaps at the same label numbers (dusk 99.7 %, `night_rain_2` 100 % of
  steps equal). At night the IR list has an extra 4-frame gap exactly on each empty burst, where RGB has none, and
  every later matching gap appears with an IR label number lower by 4. Gaps are matched by size and order, not by
  time: the IR times sit later by the label shift (e.g. the same gap at RGB 69.0 s and IR 69.6 s). This gap
  offset is itself a direct view of the §8.1 shift. The 13th `night_rain_0` loss doesn't show as a separate
  gap; it is placed by the count plus the box check (labels at 446–457 s fit shift 12, e.g. 0.7 vs 9.7 px under 13).

  **Box check** (median px, far border-free boxes, RGB→IR dusk similarity `A`), per constant-shift segment:

  | Drive, IR messages | n boxes | N | N−1 | N+1 | plain k |
  |---|---|---|---|---|---|
  | `night_rain_0` 0–599 (0–63 s) | 409 | 2.42 | 2.42 | 2.44 | 2.42 |
  | `night_rain_0` 600–1272 (64–152 s) | 61 | **1.67** | 1.76 | 3.27 | 5.42 |
  | `night_rain_0` 1273–2377 (153–324 s) | 121 | **3.10** | 3.37 | 4.15 | 7.10 |
  | `night_rain_0` 2378–3087 (325–457 s) | 19 | **2.34** | 6.53 | 6.18 | – |
  | `night_rain_0` 3088–3107 (460–462 s) | 0 | – | – | – | – |
  | `night_rain_1` 0–574 (0–58 s) | 31 | 1.35 | 1.93 | 1.21 | 1.35 |
  | `night_rain_1` 575–1863 (59–206 s) | 123 | **1.87** | 4.09 | 3.90 | 13.45 |

  Weak points: `night_rain_0` before 64 s doesn't discriminate shifts (flat cost; shift 0 is consistent but not
  confirmed by boxes); its last 20 messages have no usable boxes, so shift 13 follows from the count alone;
  `night_rain_1` before 58 s has N+1 marginally lower (1.21 vs 1.35 px, 31 labels, within noise).

  The rule also covers **negatives** (≈ 42 % of night IR messages: 1309 / 771), which have no boxes and couldn't
  be placed by content matching at all.

  *Superseded:* `twin.py` estimated N with a monotone DP on box mismatch. It gave implausible results (`night_rain_0`:
  8 with offset > 2 s, 24 below −60 ms; `night_rain_1`: 3 and 38), because negatives carry no information and
  neighbouring N differ by < 1 px for most labels. The 3D-box route (fit LiDAR→IR as in §9.2, match projected 3D boxes
  to IR boxes) is no longer needed for N; it remains an independent check if wanted.
- Unexplained, harmless for N: RGB has some single-frame gaps that IR doesn't (4 at 151.1–151.6 s and 4 at
  323.0–323.6 s on `night_rain_0`, each just before an IR burst). They are RGB frames the authors' sets skipped; they
  don't change the label count.
- Safeguards: each IR label used once; require the target IR image within ≈ 50 ms of the RGB image time,
  otherwise leave it unlabelled. An IR image that receives no label becomes unlabelled. Negatives (empty label
  messages) move the same way as positive labels.
- Freeze the result as a committed, write-once data file with a SHA-256 checked by a test (like `cmht_v1.json`):
  one row per IR label with drive, source index N, RGB frame, stored IR frame, corrected IR frame, and a drop flag.
- After the fix: recompute the per-split box counts (§4) and the `EmptyMixSampler` epoch sizes, then retrain the
  IR detector. Any IR result trained or scored on the stored night labels (`cmht_dinopca_ir` so far) is affected.

Scripts (run from `notebooks/cmht/label_sync/`):
- `extract_labels.py <drives…>`: reads the three label topics from the MCAPs (≈ 10 min for all 4 drives, I/O bound)
  and writes `labels_<drive>.pkl` to the cache.
- `indexcheck.py`: message counts and k-th vs k-th offsets.
- `missing_ir.py`: gap lists per camera, empty IR bursts, the shift table above and the box check (≈ 1 min).
  The shifts are hard-coded in `SHIFTS`, read off the gap lists; the script asserts they add up to the deficit.
- `twin.py`: content alignment of IR label N to RGB label N, offsets vs the windowed lag; writes `twin.pkl`
  (superseded for recovering N by `missing_ir.py`; `twin.pkl` is not in the cache any more).
- `twinfit.py`: RGB→IR similarity fitted on the twins (needs `twin.pkl`).

### 8.6 Open decisions (user)

1. Adopt the exact fix for the night IR labels? (Recommended. It replaces the earlier "keep all labels" decision.)
2. ~~How to treat the `night_rain_0` / `night_rain_1` labels whose source index N is uncertain.~~ Mostly resolved
   2026-12-10: N follows from the empty-frame rule (§8.5). What's left: keep or drop the stretches the box check can't
   confirm (`night_rain_0` 0–63 s, last 20 messages)? Recommended: keep (the rule is exact by count, and nothing
   contradicts it there).
3. Retrain the IR detector on corrected labels, and keep the stored-label run only as an ablation?
4. Report the problem upstream (dataset authors / repackager)?

## 9. `/Labels_3D` vs RGB time: the LiDAR clock is offset, the labels are right (found 2026-12-10)

Notebook: `notebooks/cmht/label_sync/labels3d_time_check.ipynb` (run from `label_sync/`, ≈ 1 min).

### 9.1 Question

3D label k and RGB label k (the same source label) are stored at different log times (§8.3). On 2026-12-09 we
*assumed* the RGB time is the right one, because the RGB boxes looked right on their images. This section checks it.

Offset `t_3d − t_rgb` (3D label k vs RGB label k, by message order; RGB label k's ids ⊆ 3D label k's ids in 100 % of pairs):

| Drive | Offset |
|---|---|
| `dusk_clear_0` | median −3 ms, max \|.\| 47 ms |
| `night_rain_0` | 0 until ≈ 150 s, then steps down to ≈ −3.3 s (max \|.\| 3347 ms; 1812 labels beyond 500 ms) |
| `night_rain_1` | ≈ 0 except ≈ 165–190 s, down to ≈ −0.25 s (max \|.\| 259 ms) |
| `night_rain_2` | not checked: 497 3D vs 647 RGB messages, so order doesn't pair them |

### 9.2 LiDAR→RGB projection, recovered from the labels

The calibration isn't in the MCAP (§2), but each RGB box is the axis-aligned box of the 8 projected corners of its 3D
box (pinhole, `K (R p + t)`, no distortion, per the dataset card). So the 10 parameters (fx, fy, cx, cy, Rodrigues
rotation, translation) are fitted by least squares on (3D box, RGB box) pairs, matched by object id within label k:

- Data: `night_rain_0`, boxes ≥ 5 px inside every border (clipped boxes don't show the projected corners), every
  second one (≈ 1270 boxes).
- Initial guess: forward-looking camera (LiDAR x forward / y left / z up → camera z / −x / −y), f = 600 px,
  principal point at the image centre, t = 0. Soft-L1 loss, 2 px scale. Larger initial f (900, 1300) ends in wrong
  minima; a DLT on box centres is ill-conditioned (centres lie near one ground plane), which is why `match3d.py` fails.
- Result: **fx 738.3, fy 737.8, cx 619.2, cy 371.1 px; t ≈ (−0.22, −0.12, −0.16) m.**
- Residual |projected 3D box − RGB box|, median / p99: `night_rain_0` 0.00 / 0.01 px, `dusk_clear_0` 0.00 / 6.84 px,
  `night_rain_1` 0.00 / 2.73 px. One calibration fits all drives, and these are the parameters the repackager used
  (not necessarily the true lens: no distortion). The few-px tail is unexplained (rounding/clipping, not checked).

### 9.3 Evidence

For a random label k with a large offset, the 3D boxes of label k are drawn on **A**, the RGB image at `t_rgb` (where
RGB label k is stored), and on **B**, the RGB image nearest `t_3d`:

- **The 3D boxes fit A, not B**, in all 6 examples looked at (`night_rain_0` −0.7 to −2.8 s, `night_rain_1` −0.2 to
  −0.25 s). In the −2.8 s example B has no car where the box is.
- **LiDAR scans share the 3D labels' clock:** in a bird's-eye view, the 3D box sits on the scan logged at `t_3d`.
- **LiDAR scans fit the camera images at `t_rgb`:** the scan logged at `t_3d`, projected with the §9.2 calibration,
  lands on image A (road rings, car outline, overpass), not on B. This check does not use the labels.

### 9.4 Conclusion and consequences

- The 3D labels are consistent with their own LiDAR scans. The whole LiDAR stream (scans and `/Labels_3D`) is logged
  at times offset from the cameras' log times for the same instant. RGB labels sit on the right RGB images.
- **RGB label time is the reference** for which camera image a label belongs to. This is what the IR fix (§8.5)
  relies on.
- Never use LiDAR / `/Labels_3D` log times to pick camera frames (§2).
- Which clock is "true" in absolute terms isn't known (likely camera receive delay, §2). It matters only when
  comparing with GPS/IMU.
- Limits: visual check on 6 random labels, not all of them; `night_rain_2` not checked.
