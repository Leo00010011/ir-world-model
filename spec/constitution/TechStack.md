# Tech Stack

This file lists every technology choice, where code lives, and the rules all features must follow. When a feature adds a class, cache layout or config group, it updates the **Component Registry** at the bottom.

## 1. Runtime environment

| Item | Choice | Notes |
|---|---|---|
| Language | Python 3.11 | Pinned in `.python-version`; DINO-Foresight is tested on 3.11 |
| Env / packaging | **uv** (workspace) | Root `pyproject.toml` + `uv.lock`. `uv sync` on the laptop and on the cluster gives identical envs. See §1.1 |
| Deep learning | PyTorch (CUDA build on the cluster, CPU build is fine locally) | DINO-Foresight pins torch 2.2.0 / torchvision 0.17.0 (cu121); we start from that and only move if needed |
| Detection framework | **detrex** @ `e244e6c` + **detectron2** @ `70f4543` (pinned submodule, editable, no build isolation) | *F7.* Core dependencies with compiled ops: CPU everywhere, CUDA where `nvcc` is on `PATH` (`slurm/setup_env.sh` sets `FORCE_CUDA=1`, `TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9+PTX"`). Toolchain: CUDA 12.x `nvcc` + host `gcc` ≤ 12 (ctcomp3: nvcc 12.4 + gcc 8.5.0, build 801 s). Needs `setuptools<81` (detrex imports `pkg_resources`) and `opencv-python-headless` (nodes lack `libGL`). The Windows laptop needs MSVC Build Tools |
| Training loop | **PyTorch Lightning** (`lightning`) | Every trainable model is a `LightningModule`; data comes from `LightningDataModule`s |
| Configuration | **Hydra** (`hydra-core`, OmegaConf) | Every entry point is a `@hydra.main` script; no argparse |
| Logging | **Weights & Biases** (`wandb`) through Lightning's `WandbLogger` | Project `ir-world-model`; W&B group = project folder name |
| HPO | **Optuna** through `hydra-optuna-sweeper` | Only when a spec asks for it |
| Cluster | **SLURM** through `hydra-submitit-launcher` plus plain `sbatch` templates in `slurm/` | See §5 |
| Feature storage | **HDF5** (`h5py`) | See §4 |
| Detection metrics | `pycocotools` (COCO eval; installed with detectron2 since F7), with our own wrapper for the 6-class label space with ignore regions (F2), per-horizon breakdown and bootstrap CIs | |
| Testing | `pytest` | Run locally with `py -m pytest tests/...` (Windows) or `uv run pytest`. `-m data` tests are **slow on the cluster**; `-m gpu` tests need CUDA ops and run on ctcomp3 (§7) |
| Local OS | Windows 11 (development) | Code must be path-agnostic (`pathlib`) and must not assume POSIX-only tools |
| Cluster OS | Linux + SLURM | |
| Worst-case GPU | **NVIDIA L4 (24 GB)** (ctcomp3 node hpc-gpu5) | Batch sizes, epochs and memory must fit it (user decision, F4). F4 measured the encoder at 17 frames/s (448×896) and 36 frames/s (448×560) in fp16; a 448×896 batch of 64 does not fit. F7: with SDPA 90 frames/s at 448×560; the DINO head trains at ≈ 13 img/s (32×40, fp16, compiled MSDA) |

### 1.1 Installing on the external server
- uv needs no admin rights. Install it in user space with `pip install --user uv` (or the official standalone installer, which writes to `~/.local/bin`).
- Build the env on a node with internet (usually the login node). If compute nodes are offline, they then only use the existing `.venv`.
- PyTorch's CUDA build (cu121, matching DINO-Foresight) is selected through a `[tool.uv.sources]` / index entry in `pyproject.toml`, so `uv sync` installs the CUDA wheels on Linux and the CPU wheels on the Windows laptop.

## 2. Repository layout (monorepo)

```
ir-world-model/
├── pyproject.toml              # uv workspace root (members: lib, projects/*)
├── uv.lock
├── spec/
│   ├── constitution/           # Mission.md, TechStack.md, Roadmap.md (this folder)
│   └── YYYY-MM-DD-<feature>/   # one folder per feature: requirements.md, plan.md, validation.md
├── lib/                        # shared code, installed editable as package `irwm`
│   ├── pyproject.toml
│   └── irwm/
│       ├── data/               # FLIR readers, clip builders, class mappings, transforms
│       ├── features/           # DINOv2 encoder wrapper + PCA, HDF5 feature cache read/write
│       ├── detection/          # DINO-DETR head (nn.Module), losses, matcher, box utils
│       ├── worldmodel/         # DINO-Foresight adapter (load ckpt, rollout API), prediction cache
│       ├── eval/               # COCO eval wrapper, per-horizon metrics, bootstrap CIs
│       └── utils/              # paths/env resolution, seeding, logging, SLURM helpers
├── projects/                   # one folder per research project; entry points + configs only
│   ├── smoke/                  # permanent env/cluster health check (toy Lightning run)
│   ├── data_stats/             # F2: FLIR dataset statistics / class-imbalance report
│   ├── clip_index/             # F3: build the committed video clip set + count report
│   ├── dinof_audit/            # F1: download/pin DINO-Foresight artefacts, audit the reference code
│   ├── feature_extraction/     # F4: R5 probe + encoder throughput; F5 cache if built
│   │   ├── conf/               # Hydra configs
│   │   └── *.py                # @hydra.main entry points
│   ├── detection/              # F7: head benchmark; F8: train/eval DINO-DETR heads
│   ├── detector_kit/           # train.sh / inference.sh: the F8 detector for collaborators, no compiled ops needed
│   ├── wm_eval/                # DINO-Foresight zero-shot rollouts + evaluation
│   └── wm_adaptation/          # Phase 4 unsupervised adaptation experiments
├── third_party/
│   ├── DINO-Foresight/         # git submodule (Sta8is/DINO-Foresight), pinned commit, NOT modified in place
│   └── detrex/                 # git submodule (IDEA-Research/detrex @ e244e6c, nested detectron2 @ 70f4543), NOT modified; installed editable (F7)
├── slurm/                      # sbatch templates shared by all projects
├── notebooks/                  # analysis only; never imported by code; one subfolder per Roadmap phase
│   ├── phase1_data_features/   # F2 dataset stats, F4 encoder
│   ├── phase2_flir_v2_detection/  # F7 benchmarks, F8 training, F15 transfer + test-set follow-ups
│   └── phase2b_aligned_flir/   # F16–F19 aligned FLIR v1 and backbone ablation
└── tests/                      # pytest, one file per feature: tests/test_<feature>.py
```

Rules:
- **Reusable logic goes in `lib/irwm`.** Project folders hold only Hydra entry points, configs and project-specific glue. If two projects need the same function, it moves to `lib/`.
- A project folder may later get its own `spec/`-style constitution once it grows large enough.
- **Hydra wiring:** shared config groups live in `lib/irwm/conf/`. A project's primary config uses `defaults: [irwm_base, _self_]` and `hydra.searchpath: ["pkg://irwm.conf"]`, and sets `project: <folder name>`. Every entry point calls `irwm.utils.paths.load_env()` at import time, before `@hydra.main`. `run_name` comes from the cluster group (a timestamp locally, `slurm-<job id>` on SLURM, which is stable across requeues). Checkpoints go to `${paths.ckpt_root}/<project>/${run_name}/`, with the trainer's `default_root_dir` set to that dir, and training resumes with `resume_ckpt_path()`.
- **Reference-only deps:** `pytorch_lightning`, `timm`, `einops` and `scikit-learn==1.5.2` are needed only to run DINO-Foresight's own code. They live in the optional extra `irwm[reference]` (used by `projects/dinof_audit`) and are imported lazily, so `lib/irwm` imports without them. A test enforces that there are no module-level imports.
- **Notebooks** (`notebooks/<phase>/`, a new phase gets a new subfolder, e.g. `phase3_world_model/`) need the root dependency group `notebook` (`ipykernel`, `matplotlib`): `uv sync --group notebook`. A plain `uv sync` removes it again. Notebooks read results from `$IRWM_OUTPUT_ROOT` through `irwm.utils.paths`, never from hard-coded paths.
- **Dependencies:** deps shared by all projects (torch, lightning, hydra, wandb, …) are declared in `lib/pyproject.toml`. Each feature adds its own deps there, or to its project's `pyproject.toml` if only that project needs them.
- `lib/irwm` must never import from `projects/`.
- Third-party code is used only through an adapter: DINO-Foresight in `irwm/worldmodel/`, detrex in `irwm/detection/detrex_adapter.py` (configs loaded with `LazyConfig` from the submodule, never copied). We do not patch the submodule. If a change is unavoidable, it is kept as a patch file with its reason recorded in the spec.

## 3. Models and fixed hyperparameters

### 3.1 Encoder: DINOv2 (frozen)
Fixed to match DINO-Foresight. Items marked *(F1)* are confirmed by the F1 audit (`spec/2026-10-02-dino-foresight-audit/audit.md`).
- Backbone **DINOv2-Reg ViT-B/14** (`vitb14_reg`), frozen, `eval()`, no grad. Weights are the official `dinov2_vitb14_reg4_pretrain.pth`, bit-identical to the copy inside the DINO-Foresight checkpoint *(F1)*. The model is built from the DINOv2 hub code **pinned to `dinof_release` (`85a24602`)**, because the reference loads the unpinned `main` at runtime *(F1)*. Paths come from `irwm.worldmodel.assets` and env vars (§6).
- Input **448×896** (32×64 patch tokens), the size of the high-res checkpoint. ImageNet mean/std normalisation. How FLIR's 5:4 frames are mapped to the model input: **`native`, decided 2026-10-25** (Roadmap R5; `encoder.policy` default). F4 implements three policies, chosen by `encoder.policy` (`irwm.features.preprocess`): `stretch` (whole frame → 448×896, exactly the reference transform), `crop` (centre 2:1 band → 448×896) and `native` (centre 5:4 crop → 448×560, 32×40 tokens; thermal is never cropped). Only deterministic centre crops; training augmentation belongs to F8. The F4 FLIR probe numbers are in R5. Below, the token grid is written `H'×W'` (32×64 at the reference size, **32×40 under `native`**).
- **Features = channel concatenation of the patch-token outputs of blocks 3, 6, 9, 12** (1-indexed; `d_layers 2,5,8,11` in the reference code) → **3072-d**. The CLS token and the 4 register tokens are dropped (2053 → 2048 tokens). **The final LayerNorm is applied to every one of the four blocks** (DINOv2 `get_intermediate_layers` default `norm=True`) *(F1)*.
- **PCA:** DINO-Foresight's released PCA (`dinov2_pca_448_l[2_5_8_11]_1152.pth`, fit on Cityscapes train) reduces 3072 → **1152-d**. Applied as: standardise each dim by the stored `mean`/`std`, subtract `pca_mean`, then project on `components`. **No whitening** *(F1)*. Implemented in pure torch by `irwm.features.pca.PCABasis` (equal to the reference, |Δ| = 0). This is the space the world model reads and writes. The PCA is part of the frozen encoder and is never re-fit outside Phase 4.
- **Thermal frames** are single-channel and get **replicated to 3 channels** before normalisation. This choice is written down because it affects every IR result. ImageNet normalisation is kept for thermal (F4 measured it to be no further from DINOv2's input distribution than FLIR RGB; Roadmap R4).
- **Implementation *(F4)*:** `irwm.features.encoder.DinoV2RegEncoder` equals the reference extraction with |Δ| = 0 in fp32 and in fp16 autocast. Default precision is fp16 autocast over backbone **and** PCA (as `16-mixed`); outputs are cast to fp32. Encoding runs under `torch.no_grad()` (not `inference_mode`), and the module stays in eval even when Lightning calls `.train()`. The pinned hub code runs plain attention (no xFormers): this is what the reference runs, so it is kept for exactness, but it is also why encoding is slow and memory-hungry (F4: ≈ 10 min of encoding per epoch per modality on an L4 at 448×896).
- **Fused attention *(F7)*:** `irwm.features.encoder.set_attention(backbone, "sdpa")` swaps the hub attention for `F.scaled_dot_product_attention` (FlashAttention-2 / memory-efficient backends), same weights; `"plain"` restores it bit-exactly. L4, 448×560: fp16 37.0 → 90.4 frames/s (2.44×, B = 64), peak memory −65 %; fp32 1.32×. Not bit-exact: SDPA vs plain in fp16 has mean token cosine 0.9999982, below the plain encoder's own fp16-vs-fp32 drift (0.999995). Equivalence tests stay on `plain`; whether training uses SDPA is a per-spec decision. In the thesis, the baseline is "the pinned DINOv2 code's unfused attention fallback (no xFormers)", not DINOv2's intended xFormers setup.

### 3.1b Backbone variants for the ablation (aligned FLIR v1 only) *(planned, F17; 2026-11-13)*
These backbones feed detectors only, never the world model. §3.1 stays the world model's encoder.
- **`dinopca`:** §3.1 unchanged (1152-d, `native`, SDPA). Identical to the encoder of `det_rgb`/`det_ir`.
- **`dino3072`:** §3.1 without the PCA step (`encode_full`, 3072-d), `native`, SDPA. A **learned `Linear(3072 → 1152)`** replaces the PCA. It is trained with the head (the backbone stays frozen) and feeds the unchanged `FeatureStem` with `in_channels: 1152`.
- **`mae` (user, 2026-11-13):** detrex's **stock `dino_vitdet`** (its ViT-B/16 backbone with window/global attention and relative positions, then a simple feature pyramid and the DINO head), initialised from the official MAE pre-trained ViT-B (`mae_pretrain_vit_base.pth`, detrex's `init_checkpoint`; SHA-256-pinned under `$IRWM_CKPT_ROOT`) and **fine-tuned end to end**. Input is 512×640 (32×40 tokens), with ImageNet normalisation and thermal 1→3. The optimizer uses **layer-wise lr decay 0.7** (detectron2's `get_vit_lr_decay_rate`, 12 layers, as in ViTDet's own configs; user decision). detrex's DINO-ViTDet config uses a flat ×0.1 on the backbone instead, which is kept as a config alternative. and **activation checkpointing** (`use_act_checkpoint=True`). Jobs request the largest GPU the cluster offers (a `cluster.gres` override). Checkpoints and frozen exports **include the ViT weights**, unlike the frozen-encoder heads. This partly reverses F8's deviation E4 for this variant only.
- **Learned projection (user, 2026-11-13):** both DINO variants hand a 1152-d map to the identical head. The only difference is how the 3072-d concat becomes 1152-d: a fixed Cityscapes-RGB PCA (`dinopca`) or a supervised linear map. The projection belongs to the trainable detector (it is saved in `head.pt` and counted in its parameters, ≈ 3.5 M), not to the frozen encoder. The stem's LayerNorm sits between it and the stem's own Linear, so the two linear maps do not collapse into one.
- Every variant sits behind one encoder interface and the `encoder` Hydra group, and each has its own `encoder_tag`, so the saved detections and frozen heads of different backbones never collide.

### 3.2 Detector: DINO-DETR head (ported)
- DINO-DETR (Zhang et al., 2022) is **detrex's own `dino_vitdet`**, run from the pinned, unmodified detrex submodule (§1, §2), as FlowWM does. **detrex and detectron2 are runtime dependencies** (user decision 2026-10-23, F7). The ViT backbone is replaced by `FeatureStem` (LayerNorm + Linear C → 768), so everything from the simple feature pyramid on keeps ViTDet-B's shapes; every hyperparameter is read from detrex's config file. `DINODetector` wraps it: tensors in, losses (train) or xyxy boxes in encoder-input pixels (eval) out. Training needs CUDA (detrex hard-codes `.cuda()` in denoising). MSDA uses detrex's compiled CUDA op (1.5–2.8× faster than its PyTorch fallback, F7). Where the op is missing (built without `nvcc`, or no `_C`), `detrex_adapter.select_msda("auto")` switches to the fallback at runtime; `projects/detector_kit` does this, `projects/detection` still requires the compiled op. (DINO-Foresight reports instance segmentation with Mask2Former, but FLIR has boxes only, so we use a box detector.)
- Input is PCA features `[B, 1152, H', W']` (PCA coefficients, single scale), encoded on the fly by the frozen F4 encoder during training (2026-10-15: the F5 cache is deferred) or read from a cache if one is built. The PCA inverse is a fixed linear map, so a learned input projection on the coefficients is equivalent to one on reconstructed features, and we skip reconstruction. The backbone is not part of the module.
- Trained with Lightning + Hydra. **One head per modality**: `det_rgb` and `det_ir`.
- The head is trained on `train` and selected on `val`. It is then **frozen** and reused, unchanged, for oracle and world-model evaluation.
- The port is validated by a **structure match** against stock detrex (identical `state_dict` keys and shapes outside the stem; deviations D1–D8 in the F7 spec) and a GPU overfit test, not by AP on a small run *(F7)*.
- **Training recipe:** `spec/2026-10-26-detector-training-pipeline/` (F8), detrex's DINO 50ep schedule with deviations E1–E6 (`projects/detection/conf/train.yaml` header): backbone lr factor 1.0, `16-mixed`, epoch-interval `MultiStepLR` (×0.1 at 40), validation every 5 epochs, best `val/AP` checkpoint. The frozen encoder runs with `encoder.attention: sdpa` (not bit-exact with `plain`; the heads were trained on SDPA features) *(F8)*.
- **Frozen heads:** `$IRWM_CKPT_ROOT/detection/frozen/<name>/` (`det_rgb`, `det_ir`), loaded only with `irwm.detection.frozen.load_frozen_detector(name)`, which checks `head_sha256` and returns the detector in `eval()` with no grad. Inputs must come from the encoder named in `meta.json` (`encoder_tag`, `attention`, `policy`, `image_size`) *(F8)*.

### 3.3 World model: DINO-Foresight (frozen, zero-shot)
- Official code from `Sta8is/DINO-Foresight` (MIT), as a submodule. The checkpoint is `dinof_highres.ckpt` from Hugging Face `Sta8is/DINO-Foresight`. **Used zero-shot: never retrained in Phases 0–3.**
- A masked feature transformer (12 layers, hidden 1152, 8 heads, separable space–time attention) that predicts **1 future frame from 4 context frames** in PCA space. It is **deterministic** (SmoothL1 regression).
- Temporal protocol: training sampled a random step of 2–4 frames at 17 Hz (0.118–0.235 s); evaluation uses a fixed step of 3 (≈ **0.176 s**) *(F1)*. For FLIR at 30 FPS we use **stride 5 (0.167 s)**, inside the training range *(F1)*. The 30 FPS comes from the FLIR README and cannot be verified, because the test split has no per-frame timestamps *(F3)*. Longer horizons come from an **autoregressive rollout in PCA space**: the prediction overwrites the masked last slot, then the window shifts by one *(F1)*. Short-term = 1 step, mid-term = 3 steps; we evaluate up to 6 steps.
- Inference precision: **fp16 autocast**, as in the reference `16-mixed` (SmoothL1 changes by 0.01 %). Equivalence tests run in fp32, where the reference is reproduced exactly *(F1)*.
- Positional embeddings are factorised tables (time, height, width). A token grid other than 32×64 is supported by loading with `high_res_adapt=True`, which bilinearly interpolates the height/width tables *(F1)*.
- The adapter exposes `rollout(context_feats[4, H', W', 1152], n_steps) -> [n_steps, H', W', 1152]` (planned, F10). **Built so far** *(K4, 2026-12-02)*: `irwm.worldmodel.foresight.predict_next`, one step on a `[B, 5, H', W', 1152]` window whose last slot is fully masked, equal to `reference.one_step`. The KAIST rollout job chains it autoregressively.
- **KAIST temporal protocol** *(K3)*: 20 Hz video, **stride 4 (0.20 s)**, inside the 0.118–0.235 s training range; 4 context frames + 1 target.
- **Licences:** DINO-Foresight code is MIT and DINOv2 is Apache-2.0. The released weights are MIT (HF model card) *(F1)*. Research use only; do not redistribute weights.

### 3.4 Canonical label space *(F2)*
One label space in `irwm/data/classes.py`; every project imports it and nobody redefines it.
- **6 classes:** `CLASS_NAMES = ("person", "bike", "car", "motor", "light", "sign")`, labels `0..5` by ascending FLIR category id (`CATEGORY_ID_TO_LABEL = {1: 0, 2: 1, 3: 2, 4: 3, 10: 4, 12: 5}`). FLIR ids and names are always read from `coco.json` (the README's id list is wrong for `scooter`).
- **Ignore regions:** `label_of(id) is None` for every other FLIR class. They are not targets and not background. In COCO GT (`FlirSplit.to_coco_gt`) each ignore box is emitted once per kept category with `iscrowd: 1`, because `COCOeval` matches crowd regions only within a category.
- **No coarse mapping** (vehicle/pedestrian/cyclist) exists anywhere.
- **Size buckets:** `normalised_area = w·h·(640·512)/(W·H)`, then COCO thresholds 32² / 96² (`size_bucket`). Thermal (640×512) is unchanged; RGB frames are larger, so native buckets would compare different objects.

## 4. Data and cache layout

### 4.1 Raw data
FLIR ADAS v2 as downloaded, under `$IRWM_DATA_ROOT/teledyne_flir_adas_v2/` (*F2*; the zip's misspelt folder name was corrected by the user). It is read-only; code never writes there. Only `irwm.data.flir` (`FLIR_DIRNAME`) and `conf/flir/default.yaml` (`flir.root`, in `irwm_base`) name the folder.
```
teledyne_flir_adas_v2/
├── rgb_to_thermal_vid_map.json          # RGB test basename → thermal test basename (3749 entries)
└── FLIR_ADAS_v2/<split_dir>/            # images_{rgb,thermal}_{train,val}, video_{rgb,thermal}_test
    ├── coco.json                        # the annotation source (index.json only for test videos[].tags)
    ├── index.json
    └── data/video-<video_id>-frame-<6 digits>-<uid>.jpg
```
`image_id` is unique only within one (modality, split); lookups go through `FlirSplit`. The 16-bit `analyticsData` TIFFs are not used.

**Aligned FLIR v1** (*2026-11-13*, read by F16), under `$IRWM_DATA_ROOT/aligned/align/`, read-only:
```
align/
├── align_train.txt / align_validation.txt   # 4129 / 1013 ids "FLIR_<id>_PreviewData", disjoint
├── JPEGImages/FLIR_<id>_PreviewData.jpeg    # thermal, 640×512, mode L
├── JPEGImages/FLIR_<id>_RGB.jpg             # RGB aligned to thermal, 640×512
├── Annotations/FLIR_<id>_PreviewData.xml    # VOC boxes, one file per pair (car, person, bicycle, dog)
├── Annotations/FLIR_<id>_mask.jpg           # not used
└── AnnotatedImages/                         # boxes drawn on the images; not used
```

**KAIST-Paired** (*2026-11-25*, read by K1; images: KAIST multispectral, Hwang et al., CVPR 2015; labels: KAIST-Paired, Zhang et al., ICCV 2019), under `$IRWM_DATA_ROOT`, read-only. 41 videos, 20 Hz, aligned visible + LWIR cameras, 640×512 (5:4, so `native` keeps the whole frame):
```
kaist-cvpr15/images/setXX/VYYY/{visible,lwir}/I#####.jpg   # lwir stored as 3 channels, read as L
kaist-cvpr15/imageSets/{train-all-04,test-all-20}.txt      # "setXX/VYYY/I#####" per line
kaist-paired/annotations/setXX/VYYY/{visible,lwir}/I#####.txt   # bbGt v3, one file per camera
```
Label space person / cyclist (COCO ids 1 / 2; `merge_cyclist=True` gives person only). `people`, `person?` and `unpaired` are ignore regions (crowd GT, F2 rule). Paired test labels exist only on frames ≡ 19 (mod 20). Splits by whole set (`irwm.data.kaist.SPLIT_SETS`): train set00/01/03/04, val set02/05, test set06–11. `image_id = set·10⁷ + video·10⁵ + frame`, identical for both cameras. World-model clip sets live in `lib/irwm/data/clip_sets/kaist_test_*.json` with a `_frames.txt` list that `slurm/stage_data.sh` reads to stage only the frames needed (`IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired"`). Details in `irwm.data.kaist` and `irwm.data.kaist_clips`.

**CMHT Autonomous Dataset** (*2026-12-07*; Zhang et al., Data in Brief 2025; Voxel51 MCAP repackaging), raw under `$IRWM_DATA_ROOT/cmht-autonomous-driving/data/<drive>.mcap` (read-only, 58 GB, 4 drives: `dusk_clear_0`, `night_rain_{0,1,2}`). Thermal FLIR A65 640×512 `mono8` and RGB Logitech Brio 1280×720 `bgr8`, both ≈ 10 Hz (LiDAR-triggered), with 2D boxes projected from the 3D LiDAR labels (`/Labels_2D_ir`, `/Labels_2D_front`). Frames are extracted once (`projects/data_stats/extract_cmht.py`) to the cache, lossless:
```
$IRWM_CACHE_ROOT/cmht/frames/<drive>/
├── index.json                      # every frame's log time, empty-image log times, every 2D label
└── {rgb,thermal}/<frame:06d>.png   # every non-empty image, labelled or not (≈ 12 GB in total)
```
Label space car / van / truck (*revised 2026-12-07, user*: one class per source class, to study how the heads separate the three vehicle types). LongVehicle, Bus, Pedestrian, BicycleRider and BabyCart are ignore regions (crowd in scoring, not loss targets; train frames with only those are dropped), FireHydrant is background. Test has almost no trucks (RGB 17, thermal 0), so truck AP is read on val. The first mapping (car = Car+Van+LongVehicle, truck, bus, pedestrian) was replaced before any head was trained. The cluster reads a node-local copy staged by `slurm/stage_data.sh` (`cmht-frames`, exports `IRWM_CMHT_FRAMES_ROOT`). Splits are time windows per drive (15 s trims, 70/10/20 with 30 s gaps; `night_rain_2` train only), committed in `lib/irwm/data/cmht_splits/cmht_v1.json`. Details in `irwm.data.cmht`.

**DSERT-RoLL** (*2026-12-10*; Cho, Kang, Jeong et al., CVPR 2026; HF `jeongyh98/DSERT-RoLL`, CC-BY-4.0), under `$IRWM_DATA_ROOT/dsert-roll/` (read-only, 14 GB: left RGB + left thermal + labels; notes in `notebooks/dsert/DSERT_DATASET.md`). 190 clips at 10 Hz, every frame labelled; RGB 1920×1200, thermal 480×384 8-bit tone-mapped (3 identical channels). Boxes are the 3D LiDAR cuboids projected into each camera, so both cameras label the same objects (same track ids). Read straight from `label.pkl` with an allow-list unpickler (no extraction step).
```
dsert-roll/
├── split/{train,val}.txt                                # official, sequence level
└── <Weather>/<YYYY_MM_DD_hh_mm_ss>/
    ├── label.pkl                                        # {"meta", "info": [per frame]}, 2D boxes [x, y, w, h]
    ├── rectified_crop_RGB_L/NNNN.jpg
    └── rectified_THERMAL_L/NNNN.png
```
Label space vehicle / pedestrian / bike (no ignore regions). **Common field of view** (default `fov=common`): the reader crops RGB to x 259..1850 and thermal to x 7..474, y 15..369 (the region both cameras see under all 3 calibration sets, `derive_common_fov_crops`) and resamples both to 560×448, so the `native` policy is an identity and both heads see the same scene at the same object scale (identical visible objects in 99.6 % of frames; uncropped 95.5 %). Splits `dsert_v1` (`lib/irwm/data/dsert_splits/`): test = official val (58 sequences), val = 20 sequences carved from official train by sequence, stratified by weather × light, train = 112. `image_id = seq_no·1000 + frame_idx`, the same instant in both cameras. The cluster reads a node-local copy staged by `slurm/stage_data.sh` (`dsert-roll`, `IRWM_STAGE_DSERT_MODALITIES`). Details in `irwm.data.dsert`.

### 4.2 Feature cache (HDF5)
Location: `$IRWM_CACHE_ROOT/features/<encoder_tag>/<modality>/<split>.h5`, where `encoder_tag = dinov2_vitb14reg_448x896_l3-6-9-12_pca1152` (`irwm.features.encoder.encoder_tag(policy)`: `…_448x896crop_…` for `crop`, `…_448x560_…` for `native`).

Size check: 32·64·1152 fp16 ≈ 4.7 MB per frame. With 30,787 frames (23,289 annotated image frames plus 7,498 video frames, F2), the total is about **145 GB**. Full 3072-d features would be about 390 GB, so they are **not** cached by default. They are encoded on the fly for the PCA-loss analysis on a subset (Roadmap R7).

Minimal layout (the feature spec fixes the details):
```
/feats        float16  [N, H', W', 1152]  chunks=(1, H', W', 1152)   # PCA coefficients
/image_id     int64    [N]                COCO image id, same order as /feats
/file_name    str      [N]
attrs: encoder_tag, layers, resolution, resize_policy, dinov2_weights_sha, pca_sha, git_commit, created_at
```
Invariants: rows are in a deterministic order (sorted by `image_id`). Every row matches exactly one COCO image. Readers look up by `image_id` and never by position alone.

### 4.3 Prediction cache (HDF5)
Location: `$IRWM_CACHE_ROOT/predictions/<wm_tag>/<modality>/<clip_set>.h5`, with `<clip_set>` a committed clip set read through `irwm.data.clips.ClipIndex.load()` (default `flir_test_fs5_c4f6_cs10`, F3). Rows follow `clip_id`. It stores predicted future features `[n_clips, n_steps, H', W', 1152]` fp16 (deterministic, so there is no sample axis), plus per-clip context and target frame ids so every predicted frame can be matched to its ground-truth annotations. The WM-eval spec defines the exact layout.

### 4.4 Checkpoints and outputs
- Checkpoints go in `$IRWM_CKPT_ROOT/<project>/<run_name>/`. Lightning `last.ckpt` is always saved so SLURM requeues can resume.
- Frozen detector exports: `$IRWM_CKPT_ROOT/detection/frozen/<name>/{head.pt, meta.json}`. `head.pt` holds only the `detr.*` state dict (no encoder); `meta.json` records `modality`, `precision`, `source_ckpt` (relative to `$IRWM_CKPT_ROOT`), `epoch`, `global_step`, `val_metrics`, `detector`, `encoder` (incl. `attention`, `encoder_tag`), `image_size`, `head_sha256`, `git`, `created_at`. Exports are write-once (`overwrite=True` to replace). Training checkpoints in `$IRWM_CKPT_ROOT/detection/slurm-<job>/` (`best-eNNN.ckpt`, `last.ckpt`) never contain `encoder.*` keys *(F8)*.
- Hydra run dirs go in `$IRWM_OUTPUT_ROOT/<project>/${now:%Y-%m-%d}/${now:%H-%M-%S}`, and multirun sweeps under `.../multirun/`.
- **Saved detections of the frozen heads** *(F15)*: `$IRWM_OUTPUT_ROOT/detection/detections/<encoder_tag>/<head>/<modality>_<split>.json.gz`. Every frame holds exactly 300 boxes (DINO top-k), ≈ 15–19 MB per file.
  - Contents: gzipped JSON with the COCO results list (all ≤ 300 boxes per frame, FLIR px), the head and encoder provenance, and per-image `video_id`/`frame_index` plus the split's `video_tags`.
  - Write-once: an existing file is replaced only with `overwrite=true`.
  - DSERT-RoLL test files *(2026-12-14, `infer_dsert.py` / `slurm/infer_dsert.sh`, one job per head)*: boxes in the common-FOV 560×448 frame px, and every `images` entry also carries `sequence`, `weather`, `light`, `frame_idx` (`DsertSplit.detection_image_fields`) for per-condition scoring offline.
  - Written and read only through `irwm.detection.inference` (`save_detections` / `load_detections`). Consumers re-score with `coco_map` instead of running inference again.
- **KAIST world-model outputs** *(K4, K5)*: `$IRWM_OUTPUT_ROOT/worldmodel/kaist/<clip_set>/<wm_tag>/<encoder_tag>/`, with `<camera>_l1maps.npz` (per-clip L1 / SmoothL1 / cosine and 32×40 L1 maps of pred and copy-last against real), `detections/<head>/<camera>_<variant>.json.gz` (variant `real` / `pred` / `copy_last`, same format as above) and `wm_kaist.json` (provenance, GPU, timing). Multi-step runs go under `rollout/h<h>/` with the same keys. Write-once. Predicted features are not cached (§4.3 is still the plan for FLIR); detections and L1 maps are enough to re-score.

## 5. SLURM rules
- Every entry point runs headless, takes no interactive input, and is fully described by its Hydra config.
- Launch through `slurm/submit.sh <site> <entry.py>` (single jobs) or `-m cluster=<site>` (submitit sweeps). Partition, account, GPU type and time come from **one Hydra file per cluster**, `lib/irwm/conf/cluster/<site>.yaml`, which inherits `cluster/slurm.yaml`. `submit.sh` turns it into sbatch flags, so resources are never duplicated in `#SBATCH` lines or code.
- New cluster: add a site file, then run `bash slurm/setup_env.sh` on its login node (installs uv in user space, syncs, verifies).
- Jobs must **resume after preemption**: Lightning `ckpt_path="last"`, requeue signal handling (`SLURMEnvironment(auto_requeue=True)`), and idempotent cache writers that skip or append finished rows.
- Data loading must be efficient on shared filesystems: open HDF5 lazily per worker (not in `__init__`), and use large chunked reads.
- Multi-GPU goes through Lightning DDP only. Code must not assume a single GPU or rank 0.

## 6. Environment variables (only these may hold paths)
| Variable | Meaning |
|---|---|
| `IRWM_DATA_ROOT` | Raw datasets (read-only) |
| `IRWM_CACHE_ROOT` | Feature and prediction caches |
| `IRWM_CKPT_ROOT` | Model checkpoints (ours + downloaded DINOv2 / DINO-Foresight weights and PCA) |
| `IRWM_OUTPUT_ROOT` | Hydra run dirs, eval JSONs, figures |
| `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_MODE` | W&B; `WANDB_MODE=offline` is supported for compute nodes without internet |
| `WANDB_API_KEY_FILE` | File holding the W&B key (default `~/.wandb_api_key`); `slurm/env.sh` exports `WANDB_API_KEY` from it when unset |

Hydra configs read these through `${oc.env:IRWM_CACHE_ROOT}`. A local `.env` (git-ignored) sets them on the laptop. **Put `.env` comments on their own line, never after a value**: VS Code's Python extension injects `.env` into Jupyter kernels with a parser that keeps inline comments as part of the value, and `load_env()` does not override variables that are already set.

## 7. Coding constraints
- Type hints on public functions. Document shapes as `[B, C, H, W]` in docstrings.
- Feature tensors are channels-last `[..., H', W', 1152]` on disk and in caches. They are converted to `[B, 1152, H', W']` only at the detector input.
- Storage is fp16. Compute is fp32 unless a spec says otherwise. DINO-Foresight was trained in 16-mixed precision, and the adapter follows whatever F1 finds the reference inference uses.
- Seeds come from Hydra config and are set through `lightning.seed_everything`. World-model inference is deterministic. The adapter sets `torch.backends.cudnn.deterministic` where it matters.
- Every eval writes a machine-readable JSON (metrics + config + git commit) next to its W&B log.
- Tests use tiny synthetic data, run on CPU in under a minute, and do not need the real dataset, cached weights or GPUs. Tests that need real data are marked `@pytest.mark.data` and skipped by default. Tests that need CUDA and detrex's CUDA ops are marked `@pytest.mark.gpu` *(F7)*, also skipped by default (`addopts = -m 'not data and not gpu'`), and run on ctcomp3 inside a GPU allocation with `-m gpu`.
- **`data` tests are slow on the cluster, so budget for it** *(F4, Roadmap R11)*. On ctcomp3 the read-only FLIR tests take **≈ 3 min** (174 s, against 9 s on ctdesk236 with the same code and data) and the encoder equivalence tests **≈ 1.5 min** (92 s), almost all of it loading from the shared filesystem (JSON parsing, the full DINO-Foresight checkpoint, backbone builds). Run them once per change inside a GPU allocation (`srun --gres=gpu:1 …`), not in a loop, and do not take a slow run as a hang. The same startup cost hits every cluster job once per process (not per epoch).

## 8. Component Registry
Updated by every feature when it is marked done. Status: ☐ planned · ◐ in progress · ✓ done.

| Component | Location | Feature | Status |
|---|---|---|---|
| uv workspace, `irwm` package skeleton, env-var path resolution | `pyproject.toml`, `lib/irwm/utils/paths.py` | F0 | ✓ |
| Git provenance + W&B logger factory (`git_info`, `make_wandb_logger`) | `lib/irwm/utils/tracking.py` | F0 | ✓ |
| SLURM helpers (`on_slurm`, `cluster_plugins`, `resume_ckpt_path`, `sbatch_args`; CLI `python -m irwm.utils.slurm <site>`) | `lib/irwm/utils/slurm.py` | F0 | ✓ |
| Shared Hydra groups (`irwm_base`, `paths`, `cluster/{local,slurm}`, `wandb`) | `lib/irwm/conf/` (`pkg://irwm.conf`) | F0 | ✓ |
| Smoke project (Hydra + Lightning + W&B + requeue health check) | `projects/smoke/` | F0 | ✓ |
| Cluster scripts: `setup_env.sh` (per-cluster env bootstrap), `submit.sh` (site config → sbatch), `job.sbatch`, `env.sh` (.env + W&B key file), `stage_data.sh` (copy FLIR to `$LOCAL_SCRATCH`, repoint `IRWM_DATA_ROOT`; R11; sourced by `job.sbatch` when `IRWM_STAGE_DATA=1`, F7) | `slurm/` | F0 | ✓ |
| Per-cluster site configs (template `example_site.yaml`; sites: `ctcomp3`) | `lib/irwm/conf/cluster/<site>.yaml` | F0 | ✓ |
| DINO-Foresight submodule @ `d98f765` | `third_party/DINO-Foresight` | F0 | ✓ |
| FLIR ADAS v2 readers: `FlirSplit`, `FlirRecord`, `FlirImageDataset`, `to_coco_gt` (ignore regions as crowd GT), `load_rgb_thermal_map`, `video_tags` | `lib/irwm/data/flir.py` | F2 | ✓ |
| Canonical label space (6 classes, ignore rule, 640×512-normalised size buckets) | `lib/irwm/data/classes.py` | F2 | ✓ |
| Shared Hydra group `flir` (`flir.root`) | `lib/irwm/conf/flir/default.yaml` | F2 | ✓ |
| Dataset statistics (`compute_stats`, `render_markdown`, `COCO80_NAME`) + entry point | `lib/irwm/data/stats.py`, `projects/data_stats/` | F2 | ✓ (ctdesk236) |
| Stats notebook | `notebooks/phase1_data_features/flir_stats.ipynb` | F2 | ✓ |
| Video clip index: `ClipIndex`, `Clip`, `check_pairing`, `find_segments`, `build_clip_index`, `dump_clip_index`/`write_clip_index` (never overwrites a differing file), `summarise` | `lib/irwm/data/clips.py` | F3 | ✓ |
| Committed clip set `flir_test_fs5_c4f6_cs10` (330 clips, 304 evaluable; shared RGB/thermal rows) + builder entry point | `lib/irwm/data/clip_sets/`, `projects/clip_index/` | F3 | ✓ (ctdesk236) |
| Preprocessing: `Preprocess`, `ResizeGeometry`, `POLICY_SIZE` (stretch/crop/native centre crops, thermal 1→3, ImageNet norm, box mapping) | `lib/irwm/features/preprocess.py` | F4 | ✓ |
| `DinoV2RegEncoder` (DINOv2-Reg + PCA, frozen, fp16 autocast; `encode_full`/`encode_pca`/`pca_inverse`), `encoder_tag`; `set_attention` (plain/SDPA, F7) | `lib/irwm/features/encoder.py` | F4, F7 | ✓ (equals the reference, \|Δ\| = 0, L4; SDPA 2.44×) |
| Shared Hydra group `encoder` (`policy` default `native` since 2026-10-25, `precision`, `hub_version`, `attention` default `plain`, F8; detection training sets `sdpa`) | `lib/irwm/conf/encoder/default.yaml` | F4, F8 | ✓ |
| Shared reference helpers `one_step`, `pca_metrics` (moved from the audit) | `lib/irwm/worldmodel/reference.py` | F4 | ✓ |
| Feature-extraction project: `r5_probe.py` (R5 FLIR probe), `throughput.py` (GPU-only, fidelity, end-to-end and loader-only; `attentions` plain/SDPA, F7) | `projects/feature_extraction/` | F4, F7 | ✓ (hpc-gpu5, L4) |
| Encoder/R5 results notebook | `notebooks/phase1_data_features/encoder_r5_results.ipynb` | F4 | ✓ |
| HDF5 feature cache | `lib/irwm/features/cache.py` | F5 | ☐ |
| detrex submodule @ `e244e6c` (+ detectron2 @ `70f4543`), editable, compiled CUDA ops | `third_party/detrex` | F7 | ✓ (ctcomp3 CUDA build) |
| DINO-DETR head: `detrex_adapter` (`detrex_root`, `ensure_detrex_projects`, `load_dino_vitdet_config`, `cuda_ops_available`), `FeatureStem`, `FeatureDINO`, `build_dino_config`, `DINODetector` | `lib/irwm/detection/` | F7 | ✓ (6/6 GPU tests, overfit, L4) |
| Shared Hydra group `detector` (`in_channels`, `stem_dim`, `num_classes`, `overrides`) | `lib/irwm/conf/detector/default.yaml` | F7 | ✓ |
| Detection project: `head_bench.py` (train/infer cost; `msda` = `cuda` or `pytorch`) | `projects/detection/` | F7 | ✓ (hpc-gpu6, L4) |
| Performance benchmarks notebook (SDPA, staging, MSDA) | `notebooks/phase2_flir_v2_detection/bench_short_runs.ipynb` | F7 | ✓ |
| Detection data: `FlirDetectionDataset` (encoder-frame boxes, hflip, empty filter), `collate_detection`, `first_nonempty_ids`, `FlirDetectionDataModule` (`val_gt`); `Preprocess.geometry` | `lib/irwm/data/detection.py`, `lib/irwm/features/preprocess.py` | F8 | ✓ |
| Val mAP: `to_flir_detections` (encoder frame → FLIR pixels, COCO ids), `coco_map` (pycocotools, ignore regions as crowd, per-class AP/AP50) | `lib/irwm/detection/coco_val.py` | F8 | ✓ |
| `DetectorModule` (frozen on-the-fly encoder, AdamW + `MultiStepLR`, encoder stripped from checkpoints, non-finite guard, `perf/*` timing) | `lib/irwm/detection/lightning.py` | F8 | ✓ (L4, 2 × 50 epochs) |
| Frozen heads: `frozen_dir`, `export_frozen`, `frozen_meta`, `load_frozen_detector` | `lib/irwm/detection/frozen.py` | F8 | ✓ |
| Detection project: `train.py` (50-epoch runs + overfit mode, `experiment=det_rgb/det_ir`), `export.py` (best `val/AP` checkpoint → frozen head) | `projects/detection/` | F8 | ✓ (hpc-gpu5/6, L4) |
| Frozen detectors `det_rgb` (AP 0.302, SHA `96db5065…`) and `det_ir` (AP 0.330, SHA `2ff38732…`) | `$IRWM_CKPT_ROOT/detection/frozen/` | F8 | ✓ |
| Multi-head inference on a `FlirSplit` (encode once, N frozen heads), shared-encoder check, person + car AP, detections file (`save_detections`/`load_detections`/`detections_path`) | `lib/irwm/detection/inference.py` | F15 | ✓ (V100S, re-score \|Δ\| = 0) |
| Cross-modal 2×2 entry point (`transfer.py`, `conf/transfer.yaml`) | `projects/detection/` | F15 | ✓ (hpc-gpu1) |
| MSDA selection without compiled ops: `select_msda` (auto/cuda/pytorch), `use_pytorch_msda` (moved from `head_bench.py`), `detrex._C` stand-in when it cannot load; `cuda_ops_available` probes the compiled op directly | `lib/irwm/detection/detrex_adapter.py` | kit | ✓ (GTX 1050 Ti, PyTorch MSDA) |
| Detector kit for collaborators: `train.sh` / `inference.sh` (+ `_common.sh` first-run setup), `train.py` (F8 recipe, CSV + optional W&B), `inference.py` (image folder or FLIR split + mAP, frozen head or own checkpoint), README | `projects/detector_kit/` | kit | ✓ (GTX 1050 Ti, PyTorch MSDA) |
| Saved test detections of `det_rgb`/`det_ir` on both modalities | `$IRWM_OUTPUT_ROOT/detection/detections/` | F15 | ✓ (4 files, SHA-256 in results.md) |
| Aligned FLIR v1 readers: `AlignedSplit`/`AlignedRecord`/`AlignedImageDataset` (VOC, person + car 2-way, bicycle/dog background, `subset`, `to_coco_gt` ids {1 person, 2 car}, `image_dataset()` hook); committed val ids (413, purge band 20) | `lib/irwm/data/aligned.py`, `lib/irwm/data/aligned_splits/` | F16 | ✓ (real data, 2026-11-13) |
| Staging of several datasets (`IRWM_STAGE_DATASETS`, default FLIR v2 only; `aligned/align`) | `slurm/stage_data.sh`, `slurm/stage_data_test.sbatch` | F16 | ✓ (local fake scratch) |
| Frozen-encoder kinds `dinopca`/`dino3072` (`build_frozen_encoder`, `frozen_encoder_from_config`, `encode`, `out_channels`, `tag`; `native640` rejected) + optional learned `FeatureStem.in_proj` (3072→1152) | `lib/irwm/features/encoder.py`, `lib/irwm/detection/{stem,detector}.py` | F17 | ✓ (dinopca heads load strictly) |
| MAE ViTDet: `ViTDetDINO`, `vitdet_from_config`, `load_mae_weights`, `vitdet_param_groups` (layer decay 0.7 / flat ×0.1), pinned MAE weights, `native640` policy, `conf/detector/vitdet_mae.yaml` | `lib/irwm/detection/{vitdet,mae_assets}.py`, `lib/irwm/features/preprocess.py` | F17 | ✓ (GPU step, 1050 Ti) |
| Label-space-aware scoring (`to_flir_detections(label_to_category_id)`, `coco_map(class_names)`), `AlignedDetectionDataModule`, `DetectorModule` (frozen-encoder or ViTDet mode, GPU recorded), `frozen_vitdet` export/load, frozen names `aligned_*` + `dataset` in meta | `lib/irwm/detection/{coco_val,lightning,frozen,frozen_vitdet}.py`, `lib/irwm/data/detection.py` | F18 | ✓ |
| Aligned training: `train_aligned.py` (20 ep, drop at 14, val every epoch, smoke mode, auto-export), `conf/aligned/*`, `export.py`; launcher `slurm/train_aligned.sh` (one job per head, `MAE_GRES`, `--dry-run`); `submit.sh` `IRWM_SUBMIT_DRY_RUN` | `projects/detection/`, `slurm/` | F18 | ✓ (SLURM 5531172–5531177, 2026-11-16) |
| Aligned evaluation: `predict_heads`/`HeadGroup` (encode once per encoder kind), R12 dataset checks, `evaluate_aligned`/`merge_aligned`, Table B renderer; `eval_aligned.py` (`mode=run|merge`), `slurm/eval_aligned.sh` | `lib/irwm/detection/inference.py`, `lib/irwm/eval/aligned_{eval,table}.py`, `projects/detection/` | F19 | ✓ (SLURM 5532481–5532482, L4, 2026-11-16) |
| Phase 2b integration tests (head names, encoder↔head, GT round trip AP = 1 for both policies, train→export→eval chain on GPU) | `tests/test_aligned_integration.py` | F16–F19 | ✓ |
| KAIST-Paired readers: `KaistSplit`/`KaistRecord` (person / cyclist + ignore regions, `merge_cyclist`, occlusion GT `to_coco_gt(occlusion=...)`, `train_eval_ids`, `subset`, `time_of_day`) | `lib/irwm/data/kaist.py`, `tests/test_kaist.py` | K1 | ✓ |
| `KaistDetectionDataModule` (empty-frame negative sampling `empty_ratio`, train-eval subset, occlusion and empty-frame metrics) + training augmentation (`irwm.data.augment`) | `lib/irwm/data/detection.py`, `lib/irwm/data/augment.py` | K2 | ✓ |
| KAIST training: `train_kaist.py` (20 ep, ×0.1 from epoch 15, val every 2), `conf/train_kaist.yaml`, `conf/kaist/*`, `conf/kaist_regime/augreg.yaml`; frozen heads `kaist_dinopca[_aug|_augpt|_aug100|_augpt100]_{rgb,ir}` (dataset `kaist`; reference heads `kaist_dinopca_aug_{rgb,ir}`); launchers `slurm/train_kaist.sh`, `slurm/train_kaist_augreg.sh` | `projects/detection/`, `lib/irwm/detection/frozen.py`, `slurm/` | K2 | ✓ (L4 / V100S, 2026-11-27 to 11-30) |
| KAIST test inference (`infer_kaist.py`, `conf/infer_kaist.yaml`, `slurm/infer_kaist.sh`; detections only, scored locally) | `projects/detection/` | K2 | ✓ |
| KAIST clip sets: `KaistClipSet`/`KaistClip` (condition D, max-disjoint packing), committed `kaist_test_D_s4_c4f1` (1,400 clips) + `_frames.txt` / `_back2_frames.txt` staging lists | `lib/irwm/data/kaist_clips.py`, `lib/irwm/data/clip_sets/` | K3 | ✓ |
| One-step DINO-Foresight adapter `predict_next` (zero-shot `dinof_highres`, 32×40 interpolated positions, fp16) | `lib/irwm/worldmodel/foresight.py` | K4 (part of F10) | ✓ |
| KAIST world-model jobs: `wm_kaist.py` (real / pred / copy-last, L1 maps, detections), `wm_kaist_rollout.py` (h = 2, 3), configs, `slurm/wm_kaist{,_rollout}.sh` | `projects/detection/`, `tests/test_wm_kaist{,_rollout}.py`, `slurm/` | K4, K5 | ✓ K4 (job 5541135, V100S); ✓ K5 (job 5542479, analysed in `kaist_wm_rollout_results.ipynb`) |
| TIDE error analysis (`tide`, `_evaluate`, per-class ΔAP50, matches `coco_map`) | `lib/irwm/eval/tide.py`, `tests/test_tide.py` | F19, K4 | ✓ |
| Video-level bootstrap for paired contrasts (difference in differences, fraction of AP kept); exists only inside notebooks so far | `lib/irwm/eval/` | K6, D6 | ☐ |
| CMHT readers: `CmhtSplit`/`CmhtRecord`/`CmhtImageDataset` (car / van / truck + ignore regions, revised 2026-12-07; time-window splits, `to_coco_gt`, `train_eval_ids`, `load_index`/`frame_times`); committed split set `cmht_v1` | `lib/irwm/data/cmht.py`, `lib/irwm/data/cmht_splits/` | CMHT | ✓ (ctdesk236, 2026-12-07) |
| CMHT extraction (MCAP → PNG + `index.json`, resumable, empty images skipped) + entry point; needs `mcap`, `mcap-ros2-support` | `lib/irwm/data/cmht_extract.py`, `projects/data_stats/extract_cmht.py` | CMHT | ✓ (ctdesk236) |
| `CmhtDetectionDataModule` (KAIST negative sampling, `drives`, `split_set`) | `lib/irwm/data/detection.py` | CMHT | ✓ |
| CMHT training: `train_cmht.py` (KAIST baseline recipe: 20 ep, drop at 15, val every 2, flip only; smoke mode, auto-export), `conf/train_cmht.yaml`, `conf/cmht/cmht_dinopca_{rgb,ir}.yaml`; frozen names `cmht_dinopca_{rgb,ir}` (dataset `cmht`); launcher `slurm/train_cmht.sh`; staging entry `cmht-frames` | `projects/detection/`, `lib/irwm/detection/frozen.py`, `slurm/` | CMHT | ◐ (CPU tests + local fake staging ✓; cluster runs pending) |
| DSERT-RoLL readers: `DsertSplit`/`DsertRecord`/`DsertImageDataset` (safe `label.pkl` loading, common-FOV crop + resample, `fov=common|full`, `to_coco_gt`, `train_eval_ids`), `common_fov`/`derive_common_fov_crops`, committed split set `dsert_v1` + builder `projects/data_stats/dsert_splits.py` | `lib/irwm/data/dsert.py`, `lib/irwm/data/dsert_splits/`, `projects/data_stats/` | DSERT | ✓ (ctdesk236, 2026-12-10; 4 `data` tests on the real download) |
| `DsertDetectionDataModule` (KAIST negative sampling, `fov`, `train_stride`, `sequences`) | `lib/irwm/data/detection.py` | DSERT | ✓ |
| DSERT training: `train_dsert.py` (KAIST baseline recipe: 20 ep, drop at 15, val every 2, flip only; smoke mode, auto-export), `conf/train_dsert.yaml`, `conf/dsert/dsert_dinopca[_aug|_aug2|_augpt2]_{rgb,ir}.yaml`, `conf/dsert_regime/{baseline,augreg}.yaml` (augreg = KAIST's, 2026-12-11, against the baseline heads' early overfitting); `dsert.merge_bike` (2026-12-11: bike → pedestrian, 2-class head; `DsertSplit.load(merge_bike=True)`) and `pretrained.*` (FLIR v2 init, class_map `[2, 0]`: car → vehicle, person → pedestrian); world-model reader candidates `dsert_dinopca_aug2_{rgb,ir}` (scratch), `dsert_dinopca_augpt2_{rgb,ir}` (from `det_rgb` / `det_ir`, augreg) and `dsert_dinopca_ft2_{rgb,ir}` (conservative fine-tune of `det_rgb` / `det_ir`, FLIR architecture unchanged, `conf/dsert_regime/finetune.yaml`: lr 2e-5, wd 1e-4); *2026-12-15:* `dsert_dinopca_ft2clean_{rgb,ir}` = ft2 with `dsert.exclude_conditions` (every Heavy_Snow sequence and Light_Snow + Over_Expose dropped from train / val: 108 train / 19 val sequences; test unchanged) and `dsert.ignore_bike` (bike boxes are ignore regions, `iscrowd` in GT, instead of pedestrians); frozen names `dsert_dinopca[_aug|_aug2|_augpt2|_ft2|_ft2clean]_{rgb,ir}` (dataset `dsert`); launchers `slurm/train_dsert.sh` (`--heads aug|aug2|augpt2|ft2|ft2clean|merged`), `slurm/train_dsert_ft2clean.sh`, `slurm/train_dsert_augreg.sh` (`--merged [--init scratch|pretrained|finetune]`); staging entry `dsert-roll` | `projects/detection/`, `lib/irwm/detection/frozen.py`, `slurm/` | DSERT | ✓ (heads trained on the cluster 2026-12-10 to 12-15; `ft2` selected, `dsert_detector_selection.ipynb`) |
| DSERT test inference (`infer_dsert.py`, `slurm/infer_dsert.sh`; detections only, scored locally) | `projects/detection/`, `tests/test_infer_dsert.py` | D3 | ✓ (jobs 5550845 / 5550846, V100S, 2026-12-14) |
| DSERT range filter: ground-plane distance of a box (`irwm.data.dsert_range`), ignore masks reproducing `coco_map` (`irwm.eval.ignore.MatchTable`), TIDE on masked lists | `lib/irwm/data/dsert_range.py`, `lib/irwm/eval/{ignore,tide}.py`, `tests/test_dsert_range.py` | D3 | ✓ |
| DSERT clip sets: `irwm.data.dsert_clips`, committed `dsert_test_s2_c4h3` (936 clips, stride 2 at 10 Hz, h = 1–3 on the same target) | `lib/irwm/data/dsert_clips.py`, `lib/irwm/data/clip_sets/` | D4 | ✓ |
| DSERT world-model job: `wm_dsert_rollout.py` (real / pred / copy-last for h = 1–3, L1 maps, per-channel feature statistics for z-scored L1 via `irwm.features.channel_stats`, detections), `conf/wm_dsert_rollout.yaml`, `slurm/wm_dsert_rollout.sh` | `projects/detection/`, `lib/irwm/features/channel_stats.py`, `tests/test_wm_dsert_rollout.py` | D4 | ✓ (jobs 5550847 / 5550848, A100, 2026-12-14; ft2clean re-run 2026-12-16) |
| Box label propagation without a detector: `propagate` (`mask_knn`, `template`, `flow`; `PropagationConfig`), scores `summarise_gt` / `score_det`, job `label_prop_dsert.py` + `conf/label_prop_dsert.yaml` + `slurm/label_prop_dsert.sh` (outputs in `<roll-out run dir>/label_prop/`) | `lib/irwm/features/label_propagation.py`, `lib/irwm/eval/propagation.py`, `projects/detection/`, `tests/test_label_propagation.py` | D8 | ◐ (synthetic CPU tests ✓; cluster run pending) |
| COCO evaluator (6-class AP/AP50 with ignore regions, per-horizon, CIs) | `lib/irwm/eval/` | F6 | ☐ |
| DINO-Foresight adapter + prediction cache | `lib/irwm/worldmodel/` | F10–F11 | ☐ |
| Pinned artefacts (HF rev `9174a31e`, DINOv2 hub commits, SHA-256 manifests, `$IRWM_CKPT_ROOT/{dino_foresight,torch_hub}` layout) | `lib/irwm/worldmodel/assets.py` | F1 | ✓ (manifests verified on ctcomp3) |
| `PCABasis`: DINO-Foresight PCA in pure torch (`transform`/`inverse`, 3072↔1152), loaded from the exported `pca_1152.pt` | `lib/irwm/features/pca.py` | F1 | ✓ (equals the reference, \|Δ\| = 0, ctcomp3) |
| Reference loader: unmodified `Dino_f` with the checkpoint's args, DINOv2 routed to the pinned local copy, `train_py_defaults` for missing args, demo-frame loader | `lib/irwm/worldmodel/reference.py` | F1 | ✓ |
| Audit project (`download.py`, `pca_export.py`, `audit.py`) | `projects/dinof_audit/` | F1 | ✓ (`hub`, `segm` sections implemented but not run) |
