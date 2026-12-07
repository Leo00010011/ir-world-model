# CMHT dataset — working notes

What we know about the CMHT data, how it's loaded in this repo, and the traps.
Written 2026-12-07 after building the dataloader (commit `d7801de`).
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
- Both cameras are triggered by the LiDAR: ≈10 Hz, the two cameras fire ≈25 ms apart.
  They are **not pixel-aligned** (different lenses, positions, fields of view) — there is no
  registered RGB/IR pair like KAIST. Radar/GPS/IMU are only approximately synchronised (unused).
- `header.stamp` was broken in the raw bags; the repackager replaced it with the log time.
  **Use MCAP log time as the timestamp everywhere.**
- No `/tf`; calibration isn't in the MCAP.

## 3. Labels

- Topics `/Labels_2D_front` (RGB) and `/Labels_2D_ir` (thermal), `vision_msgs/Detection2DArray`.
  Also `/Labels_3D` (LiDAR 3D boxes, unused).
- **The 2D boxes are not hand-labelled.** They are the hand-labelled 3D LiDAR boxes projected into each
  camera by the repackager. Consequences: an object the LiDAR didn't see has no box (even if it's visible),
  occluded objects can still get a box, and box tightness varies.
- The dataset card says "normalized" boxes, but **they are in pixels** (centre x, centre y, w, h).
  We clip them to the image and drop degenerate ones.
- Each label message has exactly the same log time as its image → join on log time (the extractor raises
  on a label without an image). Object ids are numeric strings in the MCAP (ints in `index.json`), **shared across the two cameras** and across
  time (tracks), so they could support cross-camera matching or tracking.
- Labelled ≠ every frame: ~64–96% of frames have a label message, depending on drive. A label message with
  zero detections is a **negative** (image checked, nothing there); a frame with no label message is
  **unlabelled** and is never used for training/eval.
- **Night IR misalignment:** in ~10% of `night_rain_0` IR frames the boxes are visibly shifted.
  Decision: keep all labels (no filtering).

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

## 7. `index.json` format (format 1)

```
{format, drive, t_start_ns, t_end_ns, source{file,size_bytes,mtime_ns,message_count}, png_compress_level,
 cameras: {rgb|thermal: {topic, label_topic, width, height, encoding,
                         log_time_ns: [per kept frame],
                         dropped_log_time_ns: [...],
                         labels: {"<frame>": [[source_class, object_id, cx, cy, w, h], ...]}}}}
```
A frame missing from `labels` is unlabelled; a key with `[]` is a negative.
