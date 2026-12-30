# Roadmap

Features are numbered **F0, F1, …**. Each one should fit in a single session through `/create-spec` → `/build-spec`, and each lists its dependencies. The roadmap is updated as we go: split, merge or reorder features whenever reality disagrees with the plan. When a feature is done, mark it ✓ DONE here and update the Component Registry in `TechStack.md`.

Status legend: ☐ todo · ◐ in progress · ✓ DONE · ⛔ blocked · ⏸ deferred

> **2026-10-01 pivot:** the world model is now **DINO-Foresight** (DINOv2), replacing FlowWM (DINOv3), which has no public weights. No feature had been started, so the change only touches the plan. See `Mission.md` → Change log.

> **2026-10-15 re-scope (current milestone):** the next goal is a **working DINO-DETR detector trained on DINOv2-Reg features**, for RGB and IR, as fast as possible. The critical path is **F4 → F7 → F8**:
> - **F5 (feature cache) is deferred.** F8 encodes features on the fly with the frozen F4 encoder. The cache is built later only if it turns out to be needed (see F5).
> - **F6 (evaluator) and F9 (oracle evaluation) are deferred.** They come back after the detector exists, before H1 is claimed. F8 selects checkpoints with an off-the-shelf val mAP instead.
> - Feature numbers are kept stable, so the execution order is no longer the numeric order.
> - R5 (aspect-ratio policy) must now be decided **before F8**, because it fixes the token grid the detectors are trained on.

> **2026-10-25 pipeline efficiency (user):** the goal is unchanged: measure the effect of domain shift on world models (Mission). Compute is limited, so an efficient pipeline is a means to that end. Three optimisations were measured on the worst-case GPU (L4) under F7: fused SDPA attention in the encoder, data staged on node-local scratch, and detrex's compiled CUDA MSDA (`spec/2026-10-23-dino-detr-head-port/results.md` §4, §6). They feed F8's budget, and the thesis can report them as supporting engineering results.

> **2026-11-13 aligned FLIR v1 + backbone ablation (user):** new **Phase 2b (F16–F19)**. Detectors are trained and tested on aligned FLIR v1 (person + car), on three frozen backbones (DINOv2+PCA, DINOv2 3072-d, MAE ViT-B/16) × two modalities = **6 heads, each in its own SLURM job** so they run in parallel and get scheduled sooner. Aligned heads are never scored on FLIR v2, and v2 heads never on aligned (different annotation conventions, R12). The Phase 4 draft range moves from "F16+" to "F20+" (no Phase 4 feature had been started). See Mission → Change log.

> **2026-12-10 KAIST track recorded (retroactive):** between 2026-11-25 and 2026-12-10, H1 and H2 were tested on **KAIST-Paired** outside the spec workflow (no spec folders). That work is recorded here as **Phase 3K (K1–K7)**. K-numbers keep the F-numbering untouched. The first world-model result exists (K4): **H2 holds in its paired form, not its strict form** (Mission → H2 → Status). It gave rise to **H5** and **H6**, which K6 and K7 test. CMHT and DSERT-RoLL readers and training code exist (TechStack Component Registry), but they have no roadmap feature yet. F18 and F19 had in fact run on 2026-11-16 and are now marked done. **Next on the critical path:** K6 (CIs in the committed analysis) → K7 (decoupling on KAIST) → a second paired dataset for H2 (DSERT-RoLL). The FLIR v2 path F9–F13 stays as planned and is no longer the only route to H2.

> **2026-12-16 DSERT track recorded (retroactive):** between 2026-12-10 and 2026-12-16, DSERT-RoLL became the **second paired world-model test set**, again outside the spec workflow. That work is recorded as **Phase 3D (D1–D5)**. K5 (KAIST h = 2–3) has also been analysed.
> - **Result:** the paired H2 form at h = 1, its growth at night with lead time, and the divergence between L1 and AP **repeat on DSERT**. The strict form is still not observed. H6 no longer fits the multi-step results. See Mission → Change log 2026-12-16.
> - **Next on the critical path:** K6 and its DSERT counterpart (D6: the bootstrap as a library function, and a seed check on both datasets) → K7 (decoupling: stride-1 test, box offsets) on KAIST and DSERT → D7 (re-score the DSERT roll-out with the `ft2clean` heads and one exclusion set).

---

## Phase 0: Foundations and gates

### F0 · Repository scaffold ✓ DONE (2026-10-02)
> Spec: `spec/2026-10-01-repository-scaffold/`. 36 tests pass on the laptop and on ctcomp3. The env is built with `slurm/setup_env.sh`, and the GPU smoke job was run on ctcomp3 through `slurm/submit.sh`. Includes multi-cluster support (`cluster/<site>.yaml`), with the W&B key read from `~/.wandb_api_key`.

The uv workspace (`pyproject.toml`, `lib/irwm` editable package, `projects/*` members) with `git init` and `.gitignore`. It also covers:
- env-var path resolution (`irwm.utils.paths`)
- base Hydra configs (`paths`, `cluster`, `wandb` groups)
- one `slurm/` sbatch template and a submitit launcher config
- pytest setup (with a `data` marker)
- DINO-Foresight (`Sta8is/DINO-Foresight`) added as a pinned git submodule under `third_party/`

**Done when:** `uv sync` works locally and on the server (uv installed there with `pip install --user uv`), `py -m pytest` passes, and a dummy Hydra entry point runs locally and through SLURM with W&B logging.
**Depends on:** none.

### F1 · DINO-Foresight audit (GATE) ✓ DONE (2026-10-07)
> Spec and audit note: `spec/2026-10-02-dino-foresight-audit/` (`audit.md`). Run on ctcomp3 (V100S) at commit `3783f8f`.
> - **Gate passed.** Loading, weights, recipe and rollout match the reference:
>   - The checkpoint loads with 0 missing/unexpected keys. Its DINOv2 and PCA tensors are identical to the official files.
>   - Blocks 2,5,8,11 + final norm, CLS and 4 registers dropped, standardise-then-PCA with no whitening.
>   - 1-step on real frames beats copy-last: SmoothL1 0.508 vs 0.837, cosine 0.864 vs 0.658.
>   - The 3-step rollout equals a manual PCA-space loop, and the model is deterministic (|Δ| = 0).
>   - Weights licence: MIT.
> - **Decisions:**
>   - DINOv2 hub code pinned to `dinof_release` (`85a24602`).
>   - Inference in fp16 autocast (reference `16-mixed`).
>   - FLIR stride 5 confirmed.
>   - R7: cache PCA features only.
>   - R5 stays open until before F5.
> - **Deferred (user decision):** the hub-version comparison and the qualitative segmentation check (`audit.py 'sections=[hub,segm]'`). Run them only if F4 or F10 shows an issue.

Read the released code and check it against the paper before building anything on top of it. The output is an audit note in the spec folder that corrects `TechStack.md §3.1/§3.3` wherever the code disagrees with the paper. Questions to answer:
- **(a) Checkpoints.** Download `dinof_highres.ckpt`, `dinof_lowres.ckpt` and the PCA file from Hugging Face, and confirm that they load. Note the licence of the weights.
- **(b) Feature recipe, exactly:**
  - how DINOv2 is loaded (torch.hub or a vendored copy, the weights source)
  - block indices (`d_layers 2,5,8,11` is 0-indexed)
  - whether the final LayerNorm is applied to intermediate blocks
  - CLS and register handling, normalisation and resize
  - how PCA is applied (centring, whitening, component order)
- **(c) Temporal protocol in their Cityscapes loader:** frame stride, context length, and how the autoregressive rollout feeds predictions back (in PCA space or full space).
- **(d) Spatial flexibility.** Do the positional embeddings and separable attention accept a token grid other than 32×64? This decides the FLIR resolution policy (R5).
- **(e) Detection support.** Is there any detection or instance head we could reuse, such as the Mask2Former head from the paper?
- **(f) Smoke test.** Run one forward pass and a 3-step rollout on dummy features on a GPU.

**Done when:** the audit note answers (a)–(f), the feature-cache contents are decided (R7), and TechStack is updated. *(2026-10-02: R5 was taken out of F1's gate. The probe data is recorded in R5, and the decision is made at training time, before F5.)*
**Depends on:** F0. **Blocks:** F4, F10.

---

## Phase 1: Data and features

### F2 · FLIR ADAS v2 readers and class mapping ✓ DONE (2026-10-09)
> Spec and stats note: `spec/2026-10-08-flir-readers-class-mapping/` (`stats.md`), visual summary in `notebooks/phase1_data_features/flir_stats.ipynb`. Stats and real-data tests run on ctdesk236 (CPU) at commit `a4d65ef`; 96 default tests + 8 `data` tests pass.
> - **Label space:** 6 FLIR classes (person, bike, car, motor, light, sign), labels `0..5` by ascending FLIR id, no coarse mapping. All 10 other classes with boxes are ignore regions; `FlirSplit.to_coco_gt` emits each ignore box once per kept class with `iscrowd: 1`. Size buckets use areas normalised to 640×512.
> - **API:** `FlirSplit` (metadata only, per (modality, split); `image_id` is unique only within a split), `FlirImageDataset` (native-resolution `uint8`, thermal `[H, W]` mode `L`, RGB `[H, W, 3]`), `load_rgb_thermal_map`, `video_tags`. Data root `$IRWM_DATA_ROOT/teledyne_flir_adas_v2/` (folder renamed by the user from the misspelt download name).
> - **Data facts:** 30,787 frames (RGB 10318 / 1085 / 3749, thermal 10742 / 1144 / 3749), all JPEGs match `coco.json` size and mode, 1 orphan RGB train JPEG. Kept test boxes: RGB 81,221, thermal 58,685. Test = 8 time-synced sequences per modality (208–1033 frames), **no per-frame timestamps**; frame-index gaps of 271 + 178 in one sequence and 1253 in another. Thermal frames are all 640×512; RGB test frames are 1224×1024 (2151) or 1024×768 (1598).
> - **Findings that affect later features:** ~86–89 % of kept test boxes are small (R3); thermal test has far fewer sign/light/bike boxes than RGB on the same frames (R10); bike has only 113 thermal test boxes (R2).
> - **Deferred:** copying the dataset to ctcomp3 (needed before F5). *Done during F4 (2026-10-19): 8/8 `data` tests pass on ctcomp3, but take 174 s there vs 9 s on ctdesk236 (R11).*

Read-only readers for the `train`/`val` image splits and the `video_*_test` split for both modalities, returning image + COCO annotations. Includes the canonical class mapping (`irwm/data/classes.py`; planned as 15 FLIR classes → 3 coarse classes, decided as 6 FLIR classes + ignore regions, see the note above) and a dataset-statistics script giving counts per split, modality and class, the size distribution (S/M/L), and image sizes.
**Depends on:** F0, and the user having downloaded the dataset to `$IRWM_DATA_ROOT`.

### F3 · Video clip index ✓ DONE (2026-10-14)
> Spec and results note: `spec/2026-10-14-video-clip-index/` (`clips.md`). Built on ctdesk236 (CPU); 145 default tests + 4 `data` tests pass.
> - **Clip set `flir_test_fs5_c4f6_cs10`** (frame stride 5, 4 context + 6 future, clip stride 10), committed at `lib/irwm/data/clip_sets/` (SHA-256 pinned in tests; `.gitattributes` `-text` keeps its bytes exact): 8 pairs, 11 gap-free segments, **330 clips, 304 evaluable** (kept future boxes ≥ 1 in both modalities; 7 clips empty in RGB, 19 in thermal, 0 in both). Two builds are byte-identical.
> - **One index shared by both modalities:** one row = one time window with the RGB and the thermal `image_id`s of the same time-synced frames, so `clip_id` 15 is the same window in both. Ids follow RGB `video_id` order (paired videos sort differently), anchored at each segment start, and are assigned before the evaluable flag, so they never depend on labels. References only: no pixels or annotations are copied.
> - **API:** `ClipIndex.load()` (needs no data or env var), `Clip.context_ids/future_ids(modality)`, `ClipIndex.evaluable()`. Builder: `projects/clip_index/build.py install=true`; a differing clip set is never overwritten, so new parameters mean a new `clip_set` name.
> - **Data facts:** the RGB↔thermal map is verified (bijection over 3749 frames, equal `frame_index`, 8↔8 videos). 30 FPS comes from the README and cannot be verified from the data. Clips overlap (stride 10 < span 46 frames), so F6 must resample by `rgb_video_id`/`segment_index`, not by clip.

Parse the video test split into sequences and recover frame order from `FlirRecord.video_id`/`frame_index` (F2). Subsample with the **frame stride chosen to match DINO-Foresight's step**: **stride 5 at 30 FPS (0.167 s)**, confirmed by F1 (evaluation step 0.176 s, training range 0.118–0.235 s). The test split has **no per-frame timestamps** (F2), so 30 FPS cannot be verified from the data: take it from the README and record that. **Clips must not span a `frame_index` gap** (F2 found gaps of 271 + 178 in one sequence per modality and 1253 in another). Build every valid clip of **4 context + 6 future steps** (stride between clips is configurable) per modality. The index is stored as a small file (JSON/Parquet). The feature also reports how many clips and sequences each modality has, and checks the RGB↔thermal map for consistency.
**Done when:** the clip index exists for both modalities and the clip counts are recorded in the spec.
**Depends on:** F2 (and F1 for the stride).

### F4 · DINOv2 encoder wrapper ✓ DONE (2026-10-19)
> Spec, results note and notebook: `spec/2026-10-16-dinov2-reg-encoder-wrapper/` (`results.md`), `notebooks/phase1_data_features/encoder_r5_results.ipynb`. GPU runs on ctcomp3 node hpc-gpu5 (**NVIDIA L4, 24 GB**) at commit `4a577ae`; 179 default tests + 7 `data` encoder tests pass. W&B `ei06fokp` (throughput), `xpo3w3xh` (R5 probe).
> - **Equivalence:** our encoder equals `Dino_f.extract_features` + `pca_transform` with |Δ| = 0 in fp32 **and** in fp16 autocast (same 5-frame batch); deterministic. fp16 vs fp32 drift: mean token cosine 0.999995.
> - **API:** `Preprocess(policy, modality)` → (`float32 [3, H, W]`, `ResizeGeometry` with `apply_boxes`/`invert_boxes` on COCO xywh); `DinoV2RegEncoder.from_assets()` with `encode_full`/`encode_pca`/`pca_inverse`, always eval, `no_grad` (not inference mode), fp16 autocast default; `encoder_tag(policy)`; shared Hydra group `encoder` (`policy: stretch` provisional). Policies: `stretch` (= reference), `crop` (centre 2:1), `native` (centre 5:4 → 448×560; never crops thermal). `one_step`/`pca_metrics` moved to `irwm.worldmodel.reference`.
> - **Encoding is slow, and it is the training bottleneck.** L4, fp16: **17 frames/s at 448×896, 36 at 448×560** (fp32 ≈ half). End to end with real JPEGs and only 2 workers, encoding is 100 % of wall time, so data loading is not the limit: **≈ 10 min of encoding per epoch per modality** under `stretch`/`crop` (603 s RGB, 628 s thermal), ≈ 5 min under `native`. Batch 64 at 448×896 does not fit in 24 GB (failed validation item, kept open by user decision: the **L4 is the worst-case GPU** to plan for).
> - **Tests are slow on the cluster (R11).** The `data` tests that only read files take minutes there: FLIR readers **174 s** (9 s on ctdesk236, same code and data) and encoder equivalence **92 s**, almost all of it loading (`coco.json` parsing, the full `dinof_highres.ckpt`, two backbone builds). These are one-off startup costs per process, not per epoch.
> - **R5 FLIR probe** (330 clips × 2 modalities × 3 policies, 1 step): see R5. Native is 2.1× faster for a 0.5–1.9 % higher forecast ratio. **Decision still open (user).**
> - **Also measured:** ImageNet normalisation on thermal is fine (R4). The FLIR dataset is now on ctcomp3 (deferred from F2).
`irwm.features.encoder`: a frozen DINOv2-Reg ViT-B/14 that follows the recipe confirmed in F1 (blocks 3/6/9/12 concatenated → 3072-d, then DINO-Foresight's PCA → 1152-d), with the resolution policy as a config option (R5 is still open: implement (a) stretch, (b) crop and (c) native; (d) two windows only if R5 picks it), with 1→3 channel replication for thermal. Exposes both `encode_full` (3072-d) and `encode_pca` (1152-d), plus `pca_inverse`. Uses the DINOv2 hub code pinned in `irwm.worldmodel.assets` (`dinof_release`) and `irwm.features.pca.PCABasis`. Must produce **numerically identical** features to DINO-Foresight's own extraction (`Dino_f.extract_features` + `pca_transform`) on the demo clip, in fp32 (F1 reached |Δ| = 0). The recipe is in `audit.md` (b): final norm on every block, drop 1 + 4 tokens, standardise before PCA.
Because F8 now encodes on the fly, the wrapper must also be usable **inside a training step**: batched GPU input, fp16 autocast, frozen (`eval()`, `requires_grad_(False)`, no grad), and a throughput figure (frames/s on ctcomp3) recorded in the spec so F8 can budget epochs.
**Depends on:** F0, F1.

### F5 · Feature cache builder ⏸ deferred (2026-10-15)
> **Deferred:** not needed for the current milestone. F8 encodes on the fly. Revisit if (a) on-the-fly encoding dominates F8 training time *(F4: likely; encoding alone is ≈ 10 min per epoch per modality on an L4 at 448×896, ≈ 5 min at 448×560, i.e. ≈ 8.5 GPU-hours per 50-epoch detector)*, (b) Phase 3 (F10–F13) needs the same features many times, or (c) R7 asks for full-feature analyses at scale. *(F7, 2026-10-26: (a) no longer holds. With SDPA the encoder runs at ≈ 89 frames/s and is ≈ 13 % of a native training step; the head dominates.)* *(F8, 2026-10-28: confirmed on the real runs. Median encode share 0.120 (RGB) / 0.122 (IR) of a 1.52 s step; (a) does not hold.)* The design below is kept as the starting point.

A SLURM-friendly, resumable job that encodes every frame (train, val, video test; RGB and IR) into the HDF5 layout in TechStack §4.2. It includes a reader API (lookup by `image_id`, a Lightning-compatible dataset) and a storage/throughput report. At 32×64 tokens the PCA cache is about 4.7 MB per frame, so about **145 GB** for the 30,787 frames counted in F2 (see R7). Frames come from `irwm.data.flir.FlirImageDataset`. The dataset is on ctcomp3 (copied during F4).
**Depends on:** F2, F4.

---

## Phase 2: Detection on real features (H1)

**Current focus: F6** (F15 ✓ 2026-10-28; F8 ✓ 2026-10-28; F7 ✓ 2026-10-26). The goal of this phase in the current milestone is a DINO-DETR detector that takes DINOv2-Reg features as input and is trained on FLIR, one per modality. Rigorous evaluation (F6) and the H1 comparison (F9) come after it. Execution order: F7 ✓ → F8 ✓, F15 ✓, then **F6 → F9**.

> **2026-10-28 cross-modal transfer (user):** F15 added. It scores both frozen heads on both modalities' test sets (a 2×2 matrix) right away with F8's off-the-shelf mAP, measuring domain shift at the detector level before the world model is involved. Phase 4's draft range moves from "F15+" to "F16+" (no feature had been started).

### F7 · DINO-DETR head port ✓ DONE (2026-10-26)
> Spec, results note and notebook: `spec/2026-10-23-dino-detr-head-port/` (`results.md`), `notebooks/phase2_flir_v2_detection/bench_short_runs.ipynb`. detrex @ `e244e6c` (+ detectron2 @ `70f4543`) is an unmodified, editable submodule with compiled CUDA ops (nvcc 12.4 + gcc 8.5.0, 801 s on the ctcomp3 login node). GPU runs on L4 (hpc-gpu5/6) at commit `9b5a7ff` (+ changes later committed in `ca02d8e`); 213 default tests + 6 `gpu` tests pass. W&B `4c11kfnm` (head bench, CUDA MSDA), `64y1udph` (PyTorch MSDA), `6o47ocr3` / `xlop65eg` (encoder, BeeGFS / staged).
> - **Model:** detrex's own `dino_vitdet`, with the ViT replaced by `FeatureStem` (LN + Linear 1152→768); 23,001,286 params. **detrex and detectron2 are runtime dependencies** (user decision 2026-10-23, superseding "no runtime dependency" below). Equivalence = `state_dict` structure match against stock detrex; deviations D1–D8 only.
> - **Overfit:** passes at 200 iterations (loss ratio 0.086, min IoU 0.951, min score 0.704; 32×64, fp32, B = 4, 0.7 s/step, 7.6 GiB).
> - **Head cost (32×40, L4):** train ≈ 8 img/s fp32 / **13 img/s fp16** (B = 8 fp16: 9.1 GiB), infer 29 / 50 img/s at B = 8. Compiled MSDA is 1.5–1.9× faster in training and 1.9–2.8× in inference than detrex's PyTorch fallback, at ≈ 0.6× the memory. **The head, not the encoder, bounds F8's step.**
> - **Pipeline efficiency (limited compute):** fused SDPA (`set_attention(backbone, "sdpa")`) gives **2.44×** (37.0 → 90.4 fps, fp16, B = 64) at −65 % memory, with drift below fp16-vs-fp32 (mean token cosine 0.9999982). Staging FLIR on scratch (283 s copy) speeds up the loader but not end to end: the GPU stays the limit. Full detector inference (thermal): **79.6 → 31.2 ms per frame (2.55×)**.
> - **Amendments:** head bench at 32×40 only, with infer mode and an MSDA switch; `.gitignore` anchored to `/feature_extraction/`; `opencv-python-headless`; analytic GIoU test expectation.
> **2026-10-23: the reference is FlowWM's detector.** FlowWM ([`facebookresearch/Flow-World-Models`](https://github.com/facebookresearch/Flow-World-Models) @ `c150625`, arXiv:2606.29059 §5.1) runs DINO-DETR from **detrex** (`projects/dino`, Apache-2.0) on frozen DINOv3 features. Its trainer loads a detectron2 `LazyConfig` (`detrex/projects/dino/configs/models/dino_vitdet_dinov3_multi_layer_pooler_512_w_layer_norm.py`) and calls `detector(batch, inference_from_backbone=True)`, so the world-model latents `[D, H, W]` go straight into the detector's neck and skip the image backbone. That config, the backbone modification and the detector checkpoints are **not released**: the repo only imports detectron2/detrex lazily. The name and the paper ("average pool token features from layers 3, 6, 9, 12") suggest a multi-layer pooling stem with LayerNorm in front of detrex's stock **`dino_vitdet`** model. We have no source for that stem, so this reading is our inference. **We follow the same route.** We reuse detrex's DINO + ViTDet code as closely as we can. Our frozen F4 features take the place of the ViT backbone output, and we keep the rest of the model and its hyperparameters as they are.

**Goal:** port detrex's `dino_vitdet` model (`projects/dino/configs/models/dino_vitdet.py` on top of `dino_r50.py`, detrex @ `e244e6c`) into `irwm/detection/` as a plain `nn.Module` that takes our features `[B, C, H', W']` in place of the ViT `last_feat`. C = 1152 PCA channels by default. It is configurable, so 3072-d full features can be tried (TechStack §3.2). Default grid 32×64. The port keeps these parts of detrex:
- **ViTDet simple feature pyramid** on the single map: scale factors (2, 1, ½) plus a max-pool top level, so 4 levels of 256 channels with LayerNorm. This settles the multi-scale question.
- **`ChannelMapper` neck**, sine position embedding, and the **DINO transformer**: deformable encoder and decoder, 6 + 6 layers, 256-d, 8 heads, FFN 2048, 4 feature levels, two-stage query selection, 900 queries.
- **Contrastive denoising**: 100 dn queries, label noise 0.5, box noise 1.0.
- **Hungarian matcher and `DINOCriterion`**: focal loss (α 0.25, γ 2), costs and weights class 2 / L1 5 / GIoU 2 (loss class weight 1), with auxiliary and encoder losses.
- **Inference post-processing**: top-k over sigmoid scores, giving `(boxes, scores, labels)` in encoder-input pixels. F8 maps them back to FLIR pixels with `ResizeGeometry.invert_boxes`.

The training schedule comes from `dino_vitdet_base_4scale_{12,50}ep.py` and belongs to F8. There is **no detectron2/detrex runtime dependency**: we vendor or rewrite the code, keep detrex's module structure and parameter names, and pin the commit. **Decided in the spec:**
- the input stem in front of the pyramid (FlowWM's "pooler with LayerNorm" is unreleased; ours could be LayerNorm + a linear projection from C)
- the multi-scale deformable attention implementation (detrex's CUDA op or its pure-PyTorch fallback)
- how to replace detrex's `square_pad=1024`, since our grid is not square
- whether to check numerical equivalence against a detrex install with shared weights, or only match the config line by line

**Done when:**
- unit tests cover shapes, matcher and loss on CPU
- the head overfits a tiny synthetic set (loss → ~0, predicted boxes match GT)
- every hyperparameter is listed next to the detrex config line it comes from, and every deviation from detrex or FlowWM is written down with its reason

**Depends on:** F0.

### F8 · Detector training pipeline ✓ DONE (2026-10-28)
> Spec and results note: `spec/2026-10-26-detector-training-pipeline/` (`results.md`). Full runs at commit `b81ef6c` (clean) on NVIDIA L4: `det_rgb` SLURM 5526115 (hpc-gpu5, W&B `6xlqcqo3`), `det_ir` 5526116 (hpc-gpu6, W&B `cdkr1ggq`); overfits 5526084 (L4) / 5526085 (V100S) at `6425d4c`. 265 default tests pass.
> - **Recipe:** detrex's DINO 50ep schedule on frozen SDPA-encoded features (`native` 448×560, 32×40 tokens): AdamW 1e-4, wd 1e-4 (0 on norms), lr ×0.1 from epoch 40, batch 16, `16-mixed`, clip 0.1, hflip 0.5, validation every 5 epochs, best `val/AP` (pycocotools on `to_coco_gt`, ignore regions as crowd) kept. Deviations E1–E6.
> - **Result (best `val/AP` checkpoint):** `det_rgb` AP **0.302** / AP50 0.573 (person 0.641, car 0.764) at epoch 14; `det_ir` AP **0.330** / AP50 0.626 (person 0.731, car 0.813) at epoch 34. Done bar (AP50 ≥ 0.30 on person and car) met for both. RGB peaks at epoch 14 and declines to 0.275 by epoch 49 (overfitting); thermal plateaus at 0.32–0.33 from epoch 14.
> - **Cost:** ≈ 13.5 / 14.0 L4 GPU-hours per 50-epoch detector; 1.52 s per step at B = 16 (≈ 10.5 img/s), ≈ 16 min per epoch. Encoder share of the step **0.12**, so encoding is not the bottleneck. GPU memory ≈ 20.9 GiB in use (W&B; allocator peak 18.1–18.2 GiB in the overfits). fp16: 0 non-finite steps.
> - **Frozen heads:** `$IRWM_CKPT_ROOT/detection/frozen/{det_rgb,det_ir}/{head.pt,meta.json}`, loaded with `irwm.detection.frozen.load_frozen_detector(name)` (SHA-256-checked, `eval()`, no grad); encode with `encoder.attention: sdpa`.
> - **Amendments:** constant lr / unbounded epochs in overfit mode; no sanity-check metrics; per-epoch `perf/*` and `train/grad_scale` logging; overfit memory on V100S accepted, no GPU pinning; Group 8 item 4 accepted from the full runs; peak memory from W&B system metrics.
> - **Deferred:** the forced SLURM requeue was not run, so the USR1 → `hpc_ckpt_*` → resume path is untested on the cluster (only the `last.ckpt` resume is). Revisit at the first run that needs a requeue.

A `LightningModule` and a `LightningDataModule` that train the F7 head on **features encoded on the fly** by the frozen F4 encoder (no cache): FLIR images from `FlirImageDataset` (F2) → resolution policy (R5) → frozen DINOv2-Reg + PCA → F7 head. Box targets are mapped to the encoder input frame with the same transform as the image, and ignore regions are handled as decided in the spec (e.g. dropped from targets; matched predictions not penalised). Hydra configs for `det_rgb` and `det_ir`. Trained on `train` and selected on `val` with W&B logging, using an **off-the-shelf val mAP** (e.g. torchmetrics `MeanAveragePrecision`, or `pycocotools` on `FlirSplit.to_coco_gt`; choice in the spec). The rigorous evaluator (F6) is not required. SLURM-ready with auto-requeue (TechStack §5). Whether to use image augmentation (possible now that features are not cached; must be identical for both modalities) is decided in the spec. An optional Optuna sweep config can be added.
Steps: (1) overfit a few hundred real `train` frames end-to-end to prove the pipeline; (2) full RGB and IR runs on ctcomp3 (user step); (3) record val AP/AP50, per-class AP, training time and encoder share of step time in a results note.
**Done when:** two frozen checkpoints `det_rgb` and `det_ir` exist with their val AP/AP50 logged in W&B and in the spec, and both are clearly above zero on person and car (R3, R10). If encoding is the bottleneck, the note says so and F5 is revisited.
**Depends on:** F2, F4 ✓, F7 ✓, and R5 ✓ (`native`). *(Before 2026-10-15: F5, F6, F7.)* The dataset is on ctcomp3 (copied during F4).
**Budget (F4, updated by F7 2026-10-26):** plan for an **NVIDIA L4 (24 GB) as the worst case**. At `native` (448×560, 32×40 tokens), fp16, SDPA encoder + compiled MSDA: the encoder runs at ≈ 89 frames/s end to end on real FLIR with 8 DataLoader workers (loader not the limit), the head trains at ≈ 13 img/s (B = 8, 9.1 GiB). A sequential estimate is **≈ 15 min per epoch per modality, ≈ 87 % of it head** (F7 bench used 5 boxes per image; real FLIR has more). With plain attention the encoder alone is ≈ 5 min per epoch. Use SDPA (decide in the spec, since it is not bit-exact) and compiled MSDA. Expect a few minutes of startup per job on the cluster (R11).

### F15 · Cross-modal detector transfer (2×2) ✓ DONE (2026-10-28)
> Spec: `spec/2026-10-28-cross-modal-detector-transfer/` (2026-10-28). **Decisions (user):**
> - Test 2×2 only, with no `val` cells.
> - The diagonal-vs-val check is reported, not gated.
> - All ≤ 300 detections per frame are saved: pycocotools applies `maxDets` per (image, class), so any per-image cut would change AP.
> - Detections are gzipped JSON at a stable, write-once path (TechStack §4.4), with per-image `video_id`/`frame_index` and the `video_tags` map.
> - Tag and day/night breakdowns are out of scope until the outputs exist.
> - The inference path lives in `irwm.detection.inference` so that F9/F12 can reuse it.
> Results note: `spec/2026-10-28-cross-modal-detector-transfer/results.md`. Run at commit `1179143` (clean), SLURM 5526475 on hpc-gpu1 (**Tesla V100S**), W&B `j3apbc75`; 287 default + 3 `gpu`/`data` tests pass.
> - **2×2 AP (AP50) on video test:** `det_rgb` RGB 0.157 (0.331) / IR 0.102 (0.205); `det_ir` RGB 0.089 (0.201) / IR 0.167 (0.334). Person + car AP: `det_rgb` 0.278 / 0.251, `det_ir` 0.157 / 0.385. Transfer ratio (cross ÷ in-domain on the same test split): RGB→IR 0.615, IR→RGB 0.569 (AP).
> - **Diagonal vs F8 val:** test AP ≈ ½ of val AP (0.518 RGB, 0.505 IR; not gated, inside [0.5, 1.5]). Preliminary: no CIs until F6.
> - **Detections:** 4 files × 1,124,700 boxes (exactly 300 per frame), 15–19 MB gzipped; re-scoring them reproduces every metric with |Δ| = 0, so F6/F9/F12 re-score instead of re-running inference.
> - **Cost:** 752 s wall, of which encode 52 s (≈ 145 frames/s) + 4 head passes 162 s (≈ 11 ms/frame/head); peak 2.3 GiB.
> - **Open:** two integrity checks on ctcomp3 (frozen `head.pt` SHA-256 / `meta.json` mtimes after the run, clean tree) are pending in validation.md.

Score the two frozen F8 heads on both modalities' `video_*_test` splits. That gives a **2×2 detector × test-modality matrix**:

| | RGB test | IR test |
|---|---|---|
| `det_rgb` | in-domain | cross-modal |
| `det_ir` | cross-modal | in-domain |

This measures **domain shift at the detector level**: how much of what a head learned on one modality's DINOv2-Reg features carries over to the other's. It is the encoder-level counterpart of the world-model shift studied in Phase 3, and it puts a number on the RGB↔IR gap before any prediction is involved.
- **Heads and features:** `det_rgb` and `det_ir` are loaded unchanged with `load_frozen_detector`. The input frames always go through the **test modality's** preprocessing (`Preprocess(policy, modality)`: thermal replicated 1→3, the RGB centre crop) and the encoder named in each head's `meta.json` (`native`, `sdpa`). Both heads share that encoder setup, so each test split is encoded once and both heads run on the same features.
- **Scoring:** each cell is scored against the **test modality's own annotations** (`FlirSplit.to_coco_gt` on `video_{rgb,thermal}_test`, ignore regions as crowd, 640×512-normalised areas), with F8's `to_flir_detections` + `coco_map`. Metrics: AP, AP50, APS/M/L, per-class AP/AP50, plus AP/AP50 on **person + car only** (R10: the cross-modal cells also compare different labelling densities for sign/light/bike).
- **Not F6 or F9:** no bootstrap CIs or per-horizon breakdown. The diagonal cells are **preliminary numbers for F9's Result Table 1**, and F9 re-scores them with F6. Small differences between cells are reported as preliminary until CIs exist.
- **Output:** one JSON per run (metrics + config + git commit, TechStack §7) under `$IRWM_OUTPUT_ROOT`, a W&B run, and a results note in the spec with the 2×2 tables. The per-image detections are saved too, so F6/F9 can re-score them without re-running inference. Record the GPU each run used.
- **Cost:** 2 × 3749 frames encoded once each, plus 4 head passes. At F7's ≈ 31 ms per frame for full inference (L4), that is minutes, not hours.

**Done when:** all four cells (AP, AP50, person + car AP/AP50, per-class AP) are in the results note and in W&B with their JSON, and each diagonal cell's ratio to that head's F8 val AP is reported (no gate, user decision 2026-10-28; a ratio outside [0.5, 1.5] gets a one-sentence note). The four detection files exist, and re-scoring them reproduces the reported metrics exactly.
**Depends on:** F2 ✓, F8 ✓ (frozen heads, `coco_val`). Not F6.

### F6 · Detection evaluator ⏸ deferred (2026-10-15)
> **Deferred:** not needed to get a working detector (F8 uses an off-the-shelf val mAP). Needed before F9.

`irwm.eval`, built as pure functions with tests on synthetic boxes:
- COCO-eval wrapper (AP, AP50, APS/M/L, per-class AP) over the 6 F2 classes, on the GT from `FlirSplit.to_coco_gt` (ignore regions as crowd GT, APS/M/L on 640×512-normalised areas). Adds `pycocotools`.
- per-horizon breakdown
- bootstrap CIs over clips (R2)

Results are written as JSON.
**Depends on:** F0 (independent of the data).

### F9 · Oracle evaluation → H1 ⏸ deferred (2026-10-15)
> **Deferred:** comes after F8 and F6. Video-test features are encoded on the fly unless F5 has been built by then.

Evaluate `det_rgb` on RGB video-test features and `det_ir` on IR video-test features, on the primary (AP, AP50) and secondary metrics, and also per static `val` split. Produces **Result Table 1: does IR beat RGB on real DINOv2 features?** It also includes a check on a `val` subset using full 3072-d features (encoded on the fly) to show how much the Cityscapes PCA costs each modality (R7).
F15 gives preliminary diagonal numbers and saved detections; F9 reuses its inference path rather than adding a second one.
**Depends on:** F6, F8 (F15 if it is done by then).

---

## Phase 2b: Aligned FLIR v1 and backbone ablation (H1 paired check, B)

Added 2026-11-13 (user). This phase is a side branch at the detector level and does not block Phase 3. F16 and F17 are independent of each other, F18 needs both, and F19 needs F18. Its order relative to F6 → F9 is the user's call. The aligned dataset is a second dataset, so nothing here changes the FLIR v2 readers, heads or clip set.

> **2026-11-13 build (one session, no spec workflow, user decision):** F16–F19 were built by parallel agents from agreed signatures and checked by `tests/test_aligned_integration.py`. Splits on real data: train 3710 / val 413 / test 1013 (6 ids purged at the cut). Local evidence (GTX 1050 Ti, PyTorch MSDA): 451 default tests + 23 `data`/`gpu` tests pass; the reader's own boxes score AP = 1 through training and eval scoring for both policies; all 6 heads train → auto-export → F19 eval → re-score in one chain; a dinopca overfit (16 frames, batch 1) reaches AP 0.186 at step 400 and rising. **Cluster smoke (SLURM 5531157–5531162, git `e66d526`, 32 frames, 300 steps, batch 16):** every head learns; AP at step 300 is dinopca 0.856 / 0.878 (rgb / ir, V100S, 0.73 s/step, 18.1 GiB), dino3072_rgb 0.597 (A100-40GB, 0.49 s/step, 18.7 GiB), mae 0.855 / 0.785 (A100-40GB, 0.86 s/step, **19.7 GiB peak with act checkpointing**, so it fits a 24 GB L4), with 0 non-finite steps. The dino3072_ir result was lost because both dino3072 jobs started in the same second and shared a timestamp run dir, which is now fixed (`hydra.run.dir` ends in `_${run_name}`). **Not verified locally:** MAE learning (out of memory on the 4 GB card at batch 1 with the PyTorch MSDA fallback; one full train step fits at 2.5 GiB) and compiled MSDA: the first cluster smoke run checks both. Note: car = category id 2 does **not** guard against label-map mix-ups (2-way labels under the v2 map also give ids 1/2); R12 is enforced by the `meta["dataset"]` checks in eval.

### F16 · Aligned FLIR v1 readers and splits ✓ DONE (2026-11-13)
Read-only readers for aligned FLIR v1 at `$IRWM_DATA_ROOT/aligned/align/` (`JPEGImages/FLIR_<id>_PreviewData.jpeg` thermal `L`, `FLIR_<id>_RGB.jpg` RGB, both 640×512; `Annotations/FLIR_<id>_PreviewData.xml` VOC, one file per pair shared by both modalities; the `*_mask.jpg` and `AnnotatedImages/` (boxes drawn on) are not used). Data facts found on 2026-11-13: 5,142 pairs, 4,129 in train and 1,013 in validation, no overlap between them, no empty frames, `difficult` always 0, and 24,732 car, 13,094 person, 2,926 bicycle and 108 dog boxes.
- **Label space (user, 2026-11-13):** **person and car only**, with its own 2-class label space (person = 0, car = 1) and a **2-way head**. **Bicycle and dog are background**: dropped from targets and GT, with no crowd regions.
- **Splits:** *aligned val* is a **contiguous block of ids at the end of `align_train.txt`** (≈ 10 %, so neighbouring frames don't leak into it), and the rest is *aligned train*. The aligned test set is `align_validation.txt` (ids 08864–10227). The carve is deterministic, and its ids are committed (like F3's clip set).
- **API:** the same interface the F8 data module and F15's inference already use (a `FlirSplit`-like object with `to_coco_gt`, and a dataset returning native `uint8` images), so F18/F19 reuse F8/F15 code instead of forking it. Since both modalities share the same boxes, one annotation set serves both. A stats report (counts per split and class, S/M/L on 640×512) goes in the spec.
- Check the pairing (every id has both JPEGs and the XML) and that the boxes lie inside the frame.

**Done when:** both modalities load for all three splits, the carved val ids are committed and SHA-pinned, the stats are recorded, and `to_coco_gt` passes a pycocotools round-trip test.
**Depends on:** F2 ✓ (label space, ignore rule).

### F17 · Backbone variants: DINOv2 3072-d and MAE ViT-B/16 ✓ DONE (2026-11-13)
Add two frozen encoders behind the F4 encoder interface (`encode(...) → [B, H', W', C]`, frozen, fp16 autocast, `no_grad`, its own `encoder_tag`), selected by the `encoder` Hydra group:
- **DINOv2-Reg, no PCA:** the F4 recipe up to the 3072-d concat (`encode_full`, which exists already), at `native` 448×560 → 32×40 tokens, with SDPA. A **learned `Linear(3072 → 1152)`** (user, 2026-11-13) takes the place of the PCA. It is trained with the head, so the detector keeps `in_channels: 1152` and an identical head (TechStack §3.1b).
- **MAE ViT-B/16, fine-tuned (user, 2026-11-13):** detrex's stock `dino_vitdet` (ViT-B backbone + simple feature pyramid + DINO head), initialised from MAE (`mae_pretrain_vit_base.pth`) and **trained end to end**, with layer-wise lr decay 0.7 and activation checkpointing. Input is **512×640 → 32×40 tokens** of 16 px. Jobs request the largest available GPU. The ViT is part of the trained model, so checkpoints and exports keep it. (TechStack §3.1b.)
- The learned projection is part of the trainable detector (saved in `head.pt`), not of the frozen encoder. The spec decides whether it lives in `FeatureStem` (an optional pre-projection) or in a separate module, keeping the `dinopca` heads' `state_dict` unchanged.
- Thermal is replicated 1→3 with ImageNet normalisation for every backbone, as in F4.
- A throughput figure (frames/s on the GPU used, with the GPU recorded) for each backbone, so F18 can budget its jobs.

**Done when:** both encoders pass shape, determinism and frozen-weight tests, their weights are pinned by SHA-256 like `irwm.worldmodel.assets`, and throughput is recorded.
**Depends on:** F4 ✓.

### F18 · Aligned detector training (3 backbones × 2 modalities) ✓ DONE (2026-11-16)
**Ran:** SLURM 5531172–5531177, git `e66d526`, 20 epochs each. Results in `notebooks/phase2b_aligned_flir/aligned_backbone_results.ipynb`. A Hydra run-dir collision overwrote the run-dir files of `aligned_dinopca_ir`, so its metrics are read from its own W&B log. The frozen exports are unaffected.

Train the F7 head with the F8 recipe (`DetectorModule`, `FlirDetectionDataModule`, same augmentation and schedule unless the spec changes them for the smaller dataset) on aligned train, selecting the best aligned-val AP over person + car. **Six heads:** `{dinopca, dino3072, mae}` × `{rgb, ir}`. **Each head runs in its own SLURM job** (one `experiment=` config per head, submitted together), so the six train in parallel and each small request is scheduled faster. No job may assume another has finished. Each job records its GPU (any GPU at least as fast as an L4).
- The DINO+PCA heads use exactly the encoder of the frozen `det_rgb`/`det_ir` heads (`native`, `sdpa`, 1152-d), so the aligned and v2 results share one feature space.
- **Schedule (user, 2026-11-13):** **20 epochs, lr 1e-4 for epochs 0–13, then ×0.1 for epochs 14–19.** Both F8 heads peaked around epoch 14 (RGB then overfit, IR plateaued). Validation runs every epoch, keeping the best aligned-val AP.
- **Budget (estimate, not measured):** F8 took ≈ 14 L4 GPU-hours for 50 epochs over ≈ 10.5k frames, so 20 epochs over ≈ 3.7k frames is ≈ 2 L4 GPU-hours per head if the cost per step holds. The real cost per backbone is measured (MAE at 512×640 encodes more pixels).
- Frozen exports go under `$IRWM_CKPT_ROOT/detection/frozen/aligned_<backbone>_<modality>/`, with the dataset recorded in `meta.json`.

**Done when:** six frozen heads exist, each with its val AP/AP50 (person + car, per class), GPU and GPU-hours in W&B and in the results note.
**Depends on:** F7 ✓, F8 ✓, F16, F17.

### F19 · Aligned evaluation: paired H1 and backbone table ✓ DONE (2026-11-16)
**Ran:** SLURM 5532481 (test) / 5532482 (val), git `11ccb4d`, L4. **In-domain test AP50 (person + car), RGB / thermal:** DINOv2+PCA 0.703 / 0.802, DINOv2 3072 → Linear 0.714 / 0.811, MAE ViT-B fine-tuned 0.675 / 0.783. Paired H1 holds on all three backbones. The learned projection gains only ≈ 1 point over the Cityscapes PCA on either modality (R7 is small for detection). Frozen DINOv2 beats fine-tuned MAE. In TIDE, most of RGB's extra error is localisation (Loc 8.6 vs 5.0), which fits the open R12 question of whether the shared boxes were drawn on the thermal frame. No bootstrap CIs (F6 not built).

Score every F18 head on **both modalities** of the aligned test set (`align_validation`). Since the frames and boxes are identical, every head gets a fair 2×2 (in-domain and cross-modal). This reuses `irwm.detection.inference` (F15) and saves detections the same way.
- **Result Table B:** AP/AP50 (person + car, per class) by backbone × train modality × test modality, plus the transfer ratios. It answers (i) whether IR beats RGB on paired frames (paired H1), (ii) what the fixed Cityscapes PCA costs each modality against a learned projection to the same 1152 dimensions (dinopca vs dino3072, R7), and (iii) whether DINOv2 beats MAE.
- No cross-dataset cells (R12). Bootstrap CIs come from F6 if it exists by then; otherwise the numbers are preliminary, as in F15.

**Done when:** the six-head × two-modality table is in the results note and W&B with its JSON, and re-scoring the saved detections reproduces it exactly.
**Depends on:** F18 (F6 optional).

---

## Phase 3: Zero-shot world model (H2, H3)

### F10 · DINO-Foresight adapter ◐ one step built for KAIST (K4)
*2026-12-10:* `irwm.worldmodel.foresight.predict_next` (one step, equal to `reference.one_step`, positional tables interpolated to 32×40) and the KAIST rollout job (K5, autoregressive 2–3 steps) cover part of this feature. Still to do: the general `rollout(context, n_steps)` API with its `sample_unroll` equivalence test, and the FLIR sanity check.
`irwm.worldmodel`: load the checkpoint, and `rollout(context_feats, n_steps)` → `[n_steps, H', W', 1152]`, autoregressive exactly as in the reference code (the prediction overwrites the masked last slot, then the window shifts, all in PCA space) and deterministic. Collect each step's prediction directly rather than slicing the `sample_unroll` window, whose last slot is a duplicate. Equivalence test: equal to `sample_unroll` in fp32 (F1: |Δ| = 0). Inference in fp16 autocast. As a **sanity check**, run it on a handful of FLIR RGB clips: error should be lowest at step 1, grow with the horizon, and beat copy-last.
**Depends on:** F1 (gate passed), F4 (F5 if it has been built by then).

### F11 · Rollout job and prediction cache ☐
A resumable SLURM job that rolls out every clip from F3 for both modalities for 6 steps, stored in the HDF5 layout in TechStack §4.3. It reports the storage size and GPU-hours.
**Depends on:** F3, F10.

### F12 · Prediction evaluation → H2 ☐
Apply the frozen `det_rgb` and `det_ir` heads to the predicted features. Report AP and AP50 for each modality at short-term (1 step), mid-term (3 steps) and every step up to 6, alongside these baselines on the same frames:
- **oracle**: real features
- **copy-last-context-frame**: real features, so representation is perfect but the forecast is naive

Produces **Result Table 2: does the IR advantage survive prediction?**
**Depends on:** F9, F11.

### F13 · Decoupling analysis → H3 ☐
Separate forecasting error from representation error. Candidate analyses, to be finalised in the spec:
- PCA truncation loss per modality: reconstruction error of the Cityscapes PCA on RGB vs IR, and its effect on AP
- oracle-minus-prediction gap as a function of horizon, extrapolated to t→0
- autoregressive drift: the gap at step k under teacher-forced vs fully autoregressive context
- feature-space distance between predictions and ground truth (cosine, SmoothL1 in PCA space)
- distance of predictions to the real-feature manifold (kNN distance to a bank of real features, or a density estimate)
- feature statistics: norms, per-channel moments, spectrum, spatial high-frequency energy (blur)
- detector confidence calibration on real vs predicted features

Each is compared across RGB and IR. Produces the figures and tables for the first thesis claim.
**Depends on:** F12.

---

## Phase 3K: KAIST track (H1 per time of day, H2, H5, H6). Recorded 2026-12-10

KAIST-Paired pairs the cameras (same frames, ids and motion, with boxes per camera), so it gives H2 the paired comparison FLIR v2 cannot (R10). K1–K5 were built without spec folders; their evidence lives in the code docstrings, tests and `notebooks/kaist/`. K6 and K7 are new and go through `/create_specs`.

### K1 · KAIST-Paired readers and splits ✓ DONE (2026-11-27)
`irwm.data.kaist` (`KaistSplit`, person + cyclist with ignore regions, `merge_cyclist`, occlusion GT, `train_eval_ids`). Whole sets per split: train set00/01/03/04, val set02/05, test set06–11 (`test-all-20`). Staged with `IRWM_STAGE_DATASETS="kaist-cvpr15 kaist-paired"`. Tests: `tests/test_kaist.py`.

### K2 · KAIST detector heads ✓ DONE (2026-11-30)
`train_kaist.py`, frozen DINOv2-Reg + PCA (`native`, 1152-d), one head per camera, 20 epochs, lr ×0.1 from epoch 15, empty frames sampled at 0.25 × positives. The **augreg** heads `kaist_dinopca_aug_{rgb,ir}` (scale + photometric augmentation, wd 0.05, dropout 0.1, 3 encoder layers, 300 queries, from scratch) are the reference heads: best val AP 0.242 / 0.238, which cut the train − val gap on person from ≈ 0.43 to ≈ 0.24 (`kaist_train_curves.ipynb`). **Test (oracle), person AP, own camera:** RGB 0.376 day / 0.263 night, IR 0.368 day / 0.414 night. IR's lead comes from night and from fewer background false positives (TIDE Bkg 4.9 vs 7.5) (`kaist_test_ap.ipynb`). The variants `augpt` (initialised from FLIR v2 heads) and `aug100` / `augpt100` (100 epochs) have configs; they are not the reference.

### K3 · World-model clip set (condition D) ✓ DONE (2026-12-02)
`irwm.data.kaist_clips`, committed set `kaist_test_D_s4_c4f1`: 1,400 non-overlapping clips over the 16 test videos (911 day, 489 night). Each clip is 4 context frames + 1 target at stride 4 (5 Hz, 0.2 s), and the target is labelled with ≥ 1 box in both cameras (ignore classes count when picking targets, so 171 targets have no person box, only ignore regions or cyclists).

### K4 · One-step world-model evaluation on KAIST ✓ DONE (2026-12-02)
`projects/detection/wm_kaist.py` + `slurm/wm_kaist.sh`: per camera, each clip's 5 frames are encoded once. The same window gives **real** (oracle), **pred** (`dinof_highres`, zero-shot, 32×40) and **copy-last**; L1 maps and detections are saved (TechStack §4.4). Run: job 5541135, git `3d8e09b`, V100S, 570 s. Analysis: `notebooks/kaist/kaist_wm_results.ipynb` (AP, L1, L1 maps, per-frame L1 vs AP, TIDE), `kaist_l1_daynight.ipynb`, `kaist_l1_outliers.ipynb`.
**Results (person AP, RGB / IR):** real 0.348 / 0.386; pred 0.251 / 0.252; copy-last 0.065 / 0.063. The forecast removes 23.6 % / 17.1 % of copy-last's L1. On high-motion clips (turns, bumps; 71 clips) the fraction of AP kept falls to 24 % / 17 %; on a stopped car (46 clips) it is 96 % / 96 %. **Verdict:** Mission → H2 → Status (paired form holds; strict form not observed).

### K5 · Multi-step rollouts on KAIST ✓ DONE (2026-12-10, analysed by 2026-12-16)
`projects/detection/wm_kaist_rollout.py` + `slurm/wm_kaist_rollout.sh` (2026-12-03): horizons 2 and 3 (0.4 s, 0.6 s), autoregressive in PCA space. The target stays the labelled frame and the context starts earlier, so every horizon is scored on the same frames and GT (1,389 clips; the 11 whose context would start before frame 0 are skipped). Tests: `tests/test_wm_kaist_rollout.py`. Run: job 5542479. Analysis: `notebooks/kaist/kaist_wm_rollout_results.ipynb` (2,000 video resamples).
**Results (person):** IR keeps 65 / 30 / 13 % of oracle AP and RGB 72 / 38 / 18 % at h = 1 / 2 / 3. The DiD is +0.037 / +0.054 / +0.051, and every CI excludes 0. At night it grows (+0.047 → +0.142); by day it shrinks (+0.035 → +0.013, n.s.). Normalised L1 drifts equally in both cameras. **Verdict:** Mission → H2 / H3 status (2026-12-16).

### K6 · Statistics for the KAIST results ☐
Turn the 2026-12-10 checks into committed analysis, so every KAIST claim carries an interval (Mission → Statistics rules):
- **Video-level bootstrap** (resample the 16 videos; day and night separately) of: the IR − RGB gap on real and on pred, the difference in differences, the fraction of AP kept and the fraction of the gap above copy-last recovered, for AP and AP50. A preliminary run (2,000 resamples, sort detections once and reweight by how often each video is drawn; script not committed) gave the numbers in Mission → H2 → Status, and they reproduce the notebook's AP exactly.
- **Per-video table** of the AP lost per camera, and the sign test (IR loses more AP50 in 13 / 16 videos).
- **L1 normalised per camera** (relative gain over copy-last) in place of raw L1 wherever cameras are compared; fix the notebook paragraph that reads raw L1 across cameras.
- **Seed check:** retrain `kaist_dinopca_aug_{rgb,ir}` with a second seed and recompute the real-feature gap and the difference in differences. The design is paired, so this mainly tests whether the oracle IR–RGB gap is stable.

**Done when:** the bootstrap is a function in `irwm.eval` with a test, the results notebook shows the CI table, and the seed replicate is reported.
**Depends on:** K4 (K5 for the multi-step rows).

### K7 · Decoupling on KAIST: forecasting vs representation error (H3, H5, H6) ☐
Decide whether IR's extra loss is a modality-dependent forecasting error (H5) or a representation error. Candidate analyses, to be fixed in the spec:
- **Short horizon:** a clip set at stride 1 (0.05 s, outside the training range: report it as such), same targets, plus the h = 1–3 curve from K5. If the extra IR loss persists as the horizon goes to 0, it is representation error; if it vanishes, it is forecasting error.
- **Motion transport:** cos / L1 of pred to copy-last vs pred to real, per camera, normalised. Also the offset between predicted boxes and matched oracle boxes, against ego-motion: do IR forecasts lag behind the motion?
- **Tightness:** AP at each IoU threshold, and TIDE Loc on pred minus oracle, per camera. On the 1-step run IR's deficit is larger at strict IoU.
- **H6 margin:** AP lost per frame against the oracle detections' scores and IoU, per camera and time of day.
- **Feature statistics** from F13 (high-frequency energy, per-channel moments, distance to the real-feature manifold), computed on KAIST.

**Done when:** each analysis reports IR vs RGB with K6's bootstrap, and H5 / H6 each get a verdict in Mission.
**Depends on:** K4, K5, K6.
**Scope added 2026-12-16:** run the same analyses on DSERT (vehicle class), so that each H5 verdict rests on two datasets. On DSERT the strict-IoU analyses must be read against R17.

---

## Phase 3D: DSERT-RoLL track (second paired world-model dataset). Recorded 2026-12-16

DSERT-RoLL pairs the cameras like KAIST: the same 3D objects are projected into each camera. It has 55 usable test sequences instead of 16 videos, and more night and weather variety. It is the remedy for R14. D1–D5 were built without spec folders; their evidence is in the code docstrings, tests, `notebooks/dsert/` and `notebooks/kaist-dsert/`. D6 and D7 are new and go through `/create_specs`.

### D1 · DSERT-RoLL readers, splits and data audit ✓ DONE (2026-12-10)
- **Code:** `irwm.data.dsert` (safe `label.pkl` loading, common-FOV crop to 560×448, `merge_bike` / `ignore_bike`, `exclude_conditions`) and split set `dsert_v1`.
- **Data audit:** `DSERT_DATASET.md`, `dsert_explore.ipynb`, `dsert_counts.ipynb`. The boxes are projected LiDAR cuboids, and the annotation range is a hard 70 m.
- **Blank sequences:** `Heavy_Snow/2025_02_12_07_54_14` has frozen RGB (148 identical frames). The two `Heavy_Snow` test sequences show no scene in either camera, and `Light_Snow/2025_02_12_08_15_05` has saturated RGB. These 3 test sequences are excluded from camera comparisons.

### D2 · DSERT detector heads ✓ DONE (2026-12-14; ft2clean 2026-12-15)
- **Recipes:** `train_dsert.py` trained five: baseline, aug, augpt2, ft2 and ft2clean.
- **Selection (`dsert_detector_selection.ipynb`):** **ft2** (FLIR v2 head, conservative fine-tune) is selected for both cameras. The FLIR initialisation is what helps. Training on DSERT mostly teaches the loose cuboid box style (AP75 rises while AP50 falls) and overfits from about epoch 1–5. The RGB head is kept at epoch 1 and the thermal head at epoch 5.
- **ft2clean** (blank sequences removed, bike as an ignore region) is not shown to be better on val: every gain fits the change of val set.
- **Missing reference:** the FLIR head with only its class layer remapped (epoch 0) has never been scored.

### D3 · DSERT test evaluation (oracle, H1) ✓ DONE (2026-12-15)
- **Code:** `infer_dsert.py` + `slurm/infer_dsert.sh` (jobs 5550845 / 5550846).
- **Results (55 sequences, `dsert_test_eval.ipynb`):** mAP50 0.696 RGB vs 0.692 thermal, a tie. RGB is better by day and thermal at night.
- **Background false positives (`dsert_bkg_errors.ipynb`, `dsert_bkg_range.ipynb`, `irwm.data.dsert_range`, `irwm.eval.ignore`):** thermal has more than RGB. About 40 % of the excess is far vehicles beyond the 70 m annotation range. About 60 % is within range and mostly pedestrian: a mix of unlabelled people and warm vertical structures.
- **70 m filter:** it changes mAP50 by +0.004 (RGB) and +0.008 (thermal). Report it as a sensitivity only.

### D4 · DSERT world-model roll-outs, h = 1–3 ✓ DONE (2026-12-14; ft2clean + z-scored L1 re-run 2026-12-16)
- **Code:** `irwm.data.dsert_clips` (set `dsert_test_s2_c4h3`, 936 clips), `wm_dsert_rollout.py` + `slurm/wm_dsert_rollout.sh` (jobs 5550847 / 5550848, A100, ≈ 7.7 min each).
- **Analysis:** `dsert_wm_rollout.ipynb`, plus `dsert_wm_l1_videos.ipynb` and `dsert_ir_rgb_rank.ipynb` on the 2026-12-16 ft2clean run (L1, z-scored L1 via `irwm.features.channel_stats`, error videos, RGB-vs-thermal clip ranking).
- **Results (vehicle):** RGB keeps 85 / 69 / 53 % of oracle AP and thermal 81 / 58 / 43 % at h = 1 / 2 / 3. The night DiD grows +0.06 → +0.11. Thermal's gain over copy-last is lower (18.8 vs 24.1 % at h = 1). Thermal's lower forecast skill is spread over the whole image, not concentrated on the objects.
- **ft2clean:** its AP on the roll-out has not been analysed yet (D7).

### D5 · KAIST vs DSERT comparison ✓ DONE (2026-12-15)
- **Notebook:** `notebooks/kaist-dsert/kaist_dsert_compare.ipynb`. It uses one code path for both datasets: matching once, AP by reweighting (checked against `coco_map` on all 42 lists), and 1,000 group resamples.
- **Repeats:** the paired H2 effect at h = 1 (DiD +0.037 vs +0.038), thermal's lower L1 gain (overall and at night), the night DiD growing with horizon (KAIST; DSERT vehicle), DiD ≈ 0 by day at h = 3, and the opposite trends of L1 and AP.
- **Does not repeat:** the extra IR loss at AP50 at h = 1.
- **New observation:** at equal normalised L1, predicted features detect worse than copy-last features (DSERT vehicle).
- **Verdicts:** Mission → Change log 2026-12-16.

### D6 · Statistics for the DSERT results, together with K6 ☐
- **Bootstrap as a library function:** move the paired group bootstrap and the reweighted AP, now duplicated across `kaist_wm_rollout_results`, `dsert_wm_rollout` and `kaist_dsert_compare`, into `irwm.eval`, with a test.
- **Seed check:** train a second seed of `dsert_dinopca_ft2_{rgb,ir}` (or of the head D7 picks) and recompute the oracle gap and the DiD per horizon.
- **CIs for §4.2:** give the "pred vs copy-last at equal L1" comparison its CIs.

**Done when:** every DSERT claim in Mission carries an interval from the library function, and the seed replicate is reported.
**Depends on:** D4, D5, K6.

### D7 · One DSERT reader and one exclusion set ☐
- **One exclusion set:** the notebooks disagree. `dsert_wm_rollout` excludes 1 sequence; the comparison, test-eval and L1 notebooks exclude 3. Fix the 3-sequence set in the data module.
- **Re-score the roll-out with ft2clean:** the AP analysis of the 2026-12-16 roll-out with the `ft2clean` heads has not been done. Re-score it and decide which heads read the world model. ft2clean matches the KAIST bike rule by construction.
- **Reference heads:** score the epoch-0 FLIR heads (D2) as a reference.

**Done when:** one set of DSERT world-model numbers exists, with the chosen heads and exclusions, and Mission is updated if any verdict moves.
**Depends on:** D4.

### D8 · Box label propagation, a detector-free reading of the forecast ◐ coded 2026-12-30, not run
- **Why:** detector quality affects the world-model evaluation (`dsert_wm_paired_quality.ipynb`). Here known boxes are moved to the target by feature matching, and no head reads the forecast.
- **Methods, training-free:** top-k mask propagation (CRW / DINO protocol), template matching, median flow; baseline = the box not moved.
- **Directions:** last real frame → real(T) (ceiling) and pred(T); real(T) → pred(T) and copy-last. Seeds: GT boxes and the head's saved detections.
- **Limit:** objects that appear after the source frame are never found, so GT-seeded recall is not a detection rate.

**Done when:** the job has run for both cameras, a method is shown to beat the unmoved box on real features, and the IR − RGB contrast is read with it.
**Depends on:** D4.

---

## Phase 4: Unsupervised adaptation (H4). Draft, to be refined after Phase 3

### F14 · Adaptation protocol ☐
Set up adaptation without leaking the test set:
- split the video sequences into disjoint *adapt* and *test* subsets, or find more unlabeled thermal video
- fix the evaluation harness
- reproduce the Phase 3 numbers on the new test subset

**Depends on:** F12.

### F20+ · Adaptation techniques ☐
One feature per technique, each evaluated with the F14 harness. Candidates:
- **PCA re-fit on target-domain (unlabeled) features.** This needs either a mapping into the old basis or an adapted model.
- **Feature-manifold projection:** map predicted features onto the real-feature manifold with a denoiser or autoencoder trained only on real (unlabeled) features.
- **Statistics alignment:** match the per-channel moments of predicted features to real IR features (AdaBN-style).
- **Unsupervised fine-tuning of DINO-Foresight on unlabeled IR video:** its own masked-feature SmoothL1 loss, with no labels.
- **Test-time adaptation** of the world model on context frames.

Generalisation check: apply the best technique to RGB and, if feasible, to another domain.

---

## Open questions and risks
| # | Item | Resolved in |
|---|---|---|
| R1 | ~~FlowWM checkpoint not public~~. **Closed (F1):** DINO-Foresight checkpoints load cleanly, and the weights are MIT. | F1 ✓ |
| R2 | The FLIR video test split is small (3749 frames per modality in 8 sequences, F2), so there may be few clips and wide confidence intervals. **F3:** 330 clips (304 evaluable) in 8 sequences / 11 segments; clips overlap, so bootstrap by sequence or segment, not by clip. Bike is the weakest class: 113 thermal / 446 RGB test boxes. **F15:** thermal bike AP ≈ 0 for both heads (≤ 7e-5). | F3, F6 |
| R3 | FLIR has few *large* objects. The primary metric is now AP/AP50 over all sizes, but small objects on a 14-px patch grid may give low absolute AP. **F2:** 89 % (RGB) and 86 % (thermal) of kept test boxes are S (< 32² on the 640×512-normalised area); light and sign are ≥ 93 % S in every split. | F2 stats, F9 |
| R4 | 1→3 channel replication for thermal is a design choice that may itself hurt DINOv2 IR features. **F4:** ImageNet normalisation is kept. FLIR thermal pixels (150 train frames) have mean 0.516, std 0.236 → normalised channel means 0.13/0.27/0.49, std ≈ 1.04, no further from DINOv2's input distribution than FLIR RGB (0.35/0.48/0.61). The remaining risk is content (no colour, thermal contrast), which H1 measures. | F4 ✓ / F9 |
| R5 | **Aspect ratio. DECIDED 2026-10-25 (user): (c) native** (centre crop to 5:4, then resize to 448×560, 32×40 tokens), for the 2.1× faster encoding at a 0.5–1.9 % higher forecast ratio (F4 probe below). `encoder.policy` defaults to `native`; benchmark configs default to the 448×560 / 32×40 grid. TechStack §3.1 amended 2026-10-26. Original text: (it fixes the token grid of both detectors, and of the cache if F5 is built, so changing it later means retraining and re-encoding). DINO-Foresight was trained at 448×896 (2:1 → 32×64 tokens of 14 px). FLIR thermal is 640×512 (5:4) and RGB varies. Options, with px of the original FLIR frame per token: **(a)** stretch to 448×896: full frame, trained size, ~1.6× distortion, 10×16 px/token. **(b)** crop the central 2:1 band, then resize to 448×896: no distortion, trained size, but drops 96 rows top and 96 bottom (37.5 % of the frame; boxes lost or truncated there), 10×10 px/token. **(c)** native: centre crop to 5:4, then 448×560 (32×40 tokens; F4): no distortion, thermal never cropped, RGB loses 4–17 % at the edges (4.4 %/6.25 % on test), untrained 32×40 grid (37.5 % fewer tokens, positional embeddings interpolated 64→40), 16×16 px/token, **2.1× faster encoding**. **(d)** two overlapping 2:1 windows (top and bottom) merged: full frame, no distortion, trained grid, but 2× cache and compute (reference `sliding_window_inference` code exists). Not tested. **F1 probe** (one Cityscapes demo clip center-cropped to 5:4; 1-step; ratio = model SmoothL1 ÷ copy-last SmoothL1 in PCA space, lower is better): uncropped 2:1 reference 0.607; (a) 0.662; (b) 0.551; (c) 0.648. **Reading:** every policy beats copy-last by 34–45 %, so neither the stretch nor the 32×40 grid breaks the model. (a) and (c) are tied within noise (one clip). (b)'s win is likely because the central band is easier: it even beats the uncropped reference, and it pays with the lost field of view. The metric measures forecasting only, not small-object detection (R3). **Before deciding:** repeat the probe on a few FLIR RGB/IR clips (no labels needed), and weigh field of view and px/token against detection needs. Provisional preference: (a). **F4 FLIR probe** (all 330 clips of `flir_test_fs5_c4f6_cs10`, 8 sequences, L4; mean ratio, lower is better): RGB crop 0.728 / stretch 0.740 / native 0.754; thermal crop 0.799 / stretch 0.808 / native 0.812. Every policy beats copy-last on every clip (worst 0.958). Policy differences are **1–3 %**, not the 17 % of F1's single clip, and smaller than the spread between sequences. By sequence: crop beats stretch in 6/8 RGB and 4/8 thermal; stretch beats native in 8/8 RGB and 6/8 thermal. Per clip, native − stretch has median +0.014 (RGB) and +0.003 (thermal). **Trade-off for the decision:** native encodes 2.1× faster (≈ 5 vs 10 min per epoch, F8 budget) for a 0.5–1.9 % higher ratio; crop is marginally best but drops 37.5 % of every thermal frame and is no faster. The probe measures forecasting, not small-object detection (R3). | before F8 |
| R6 | Phase 4 needs unlabeled IR video that is disjoint from test. | F14 |
| R7 | **PCA basis fit on Cityscapes RGB.** It may truncate IR features more than RGB, which would confound H1 and H2. Caching full 3072-d features would cost about 390 GB, against about 145 GB for the PCA cache (30,787 frames, F2). **Decided (F1):** cache PCA features only, and measure the PCA loss per modality on a subset with full features encoded on the fly. In-domain baseline: 3.1 % relative reconstruction error, 90.5 % explained variance on Cityscapes. | F9, F13 |
| R8 | DINO-Foresight is **deterministic** (SmoothL1 regression), so predictions may be blurred toward the mean. That is part of what H3 measures, but it also means no sampling and no best-of-N. | F13 |
| R10 | **Annotation asymmetry between modalities (F2).** On the time-synced test frames, thermal has far fewer boxes than RGB for sign (ratio 0.33), light (0.38) and bike (0.25), while person and car are ≈ 1. Train/val ratios are much closer to 1. So per-class AP for sign/light/bike compares different labelling densities, not just modalities, and an RGB detector is credited for objects the thermal GT never labels. H1/H2 conclusions should be checked on person + car alone, and per-class results reported. **F15:** the cross-modal cells show it. `det_rgb` on IR scores sign AP 0.023 vs 0.070 for `det_ir`, while person + car transfers better (ratio 0.65) than all-class AP (0.61). | F6, F9, F12 |
| R11 | **Slow tests and startup on the cluster (F4). Cause: BeeGFS. Mitigation ready.** Read-only `data` tests take minutes on ctcomp3: FLIR readers 174 s vs 9 s on ctdesk236 (same code and data), encoder equivalence 92 s. **Staging test** (job 5525147, hpc-node8, 8 CPUs, commit `3a0916d`, `slurm/stage_data_test.sbatch`): the readers' `FlirSplit.load` (6 × `coco.json`, ≈ 260 MB) took **176 s from BeeGFS vs 5.7 s from node-local `$LOCAL_SCRATCH`** (whole run 201 s → 29 s), so the shared filesystem is the cause, not the CPU count. Copying all of FLIR (12 GB, 46 450 files, 6 parallel `tar` streams) to scratch takes **276 s (44 MB/s)**. That is longer than the slow load, so staging does not pay off for a one-off metadata read. It does pay off for anything that reads images every epoch (F8: full read from BeeGFS at that rate is ≥ 4.6 min per pass, and probably much slower with random access). Separate cost: a cold `import torch` from the BeeGFS `.venv` takes **40 s**, and about 20 s of the 29 s scratch run is still imports. That cost is per process and stays even with staged data. **Use:** `source slurm/stage_data.sh` after `slurm/env.sh` at job start. It copies to `$LOCAL_SCRATCH/irwm_data/` (wiped when the job ends), checks the file count and sets `IRWM_DATA_ROOT`. Each requeue pays the copy again. **F8 (2026-10-28): every F8 job stages by default** (`IRWM_STAGE_DATA=1`, user decision 2026-10-26). Measured copies of 46,450 files: 317 s and 312 s (overfits, hpc-gpu5 / hpc-gpu1), 218 s (hpc-gpu5) and 57 s (hpc-gpu6) for the full runs, i.e. 1–5 min against a ≈ 14 h run. **Still open:** copying only the annotation JSONs for metadata-only jobs, and moving the `.venv` (or `$IRWM_CKPT_ROOT` weights) to scratch. **Encoder benchmark (F7, jobs 5525665/5525666, hpc-gpu5, 2026-10-25):** staging via `IRWM_STAGE_DATA=1` copied 46,450 files (12.2 GB) in **283 s (42 MB/s)**. Loader-only with 8 workers: RGB 349 → 478 fps, thermal 952 → 1537 fps (BeeGFS → staged, page cache). End to end with the SDPA encoder: ≈ 89 fps on both, encode share ≥ 0.998. **On an L4, 8 workers on BeeGFS already outpace the encoder 4–11×, so staging gives no end-to-end gain**; it pays only for faster GPUs, fewer workers, or the metadata load at job start (276–283 s copy vs ≈ 170 s saved). | F8 |
| R12 | **Aligned FLIR v1 and FLIR v2 annotate differently** (2026-11-13). Their class sets, labelling conventions and resolutions differ, and v1's single annotation per pair is shared by both modalities. Scoring an aligned head on v2 (or the reverse) would mostly measure the label mismatch, with many spurious false positives. **Rule:** no cross-dataset scoring. Compare across datasets only through each one's own person + car AP, and with caution. Still open: whether the shared v1 boxes were drawn on the thermal frame, which could favour IR on objects visible only in thermal (check in F16). | F16, F19 |
| R13 | **Backbone ablation is encoder-level only.** MAE and the 3072-d DINO features cannot feed DINO-Foresight, so B qualifies H1/H3 (how much detection power the world model's feature space has) but cannot test H2. MAE uses patch 16 at 512×640 to match the 32×40 grid, so its input resolution differs from DINO's 448×560. MAE is also **fine-tuned with detrex's stock ViTDet** while DINO is frozen behind our stem, so DINO-vs-MAE compares two recipes, not just two pretrainings. | F17, F19 |
| R9 | Double domain gap: the model was trained on Cityscapes (German cities, daytime RGB). FLIR RGB is already out of domain, so the RGB sanity check matters before any IR conclusion is drawn. **K4 (2026-12-10):** on KAIST RGB the forecast passes the check. It beats copy-last (person AP 0.251 vs 0.065; L1 0.661 vs 0.873) and stays below the oracle (0.348). Night RGB, the furthest from Cityscapes, keeps 78 % of its AP, more than day (70 %). | F10, K4 |
| R14 | **KAIST has little statistical power for comparisons between cameras** (2026-12-10). The test set is 16 videos (11 day, 5 night), and clips within a video are correlated. The real-feature IR − RGB gap overall is +0.038 person AP with a 95 % CI of [−0.002, +0.088]: the ranking between cameras depends on which videos are drawn (by day, real IR ranges from far below RGB in set06 to above it in set07). The paired difference in differences is tight ([+0.021, +0.052]). **Rule:** claims rest on paired contrasts with video-level CIs; night-only claims (5 videos) are stated as such. A second paired video dataset (DSERT-RoLL) is the remedy. **2026-12-16:** DSERT (55 sequences) reproduces the h = 1 DiD and the growth of the night DiD on vehicle. Its pedestrian class is weaker than KAIST's: ≈ 20 tracks in 10 sequences, with mixed per-sequence signs. | K6, D6 |
| R15 | **Raw feature error is not comparable across cameras** (2026-12-10). Thermal features change less between frames (copy-last cosine 0.72 vs 0.65), so raw L1 in PCA space is lower for thermal even where its forecast is relatively worse. Compare relative gain over copy-last, or normalise per camera. **2026-12-16:** on DSERT, raw L1 ranks the cameras the other way (thermal 0.684 > RGB 0.617 median at h = 1). Thermal copy-last L1 is about RGB's there. The rule holds on both datasets, while the normalised gain ranks thermal lower on both. Per-channel z-scoring (`irwm.features.channel_stats`) hardly changes the camera comparison on DSERT, because the per-channel stds of the two cameras correlate at 0.993. | K6, F13 |
| R16 | **One head checkpoint per camera** (2026-12-10). Every KAIST and FLIR result uses a single training seed per head. The paired design cancels most of this for the difference in differences, but not for the real-feature IR − RGB gap. **2026-12-16:** the same holds on DSERT, where the RGB and thermal `ft2` heads were also kept at different epochs (1 vs 5). | K6, D6 |
| R17 | **DSERT boxes are projected LiDAR cuboids** (2026-12-16). They are looser than hand-drawn boxes, blind to occlusion, identical in both cameras by construction, and annotated only up to 70 m. Strict-IoU AP (AP75, AP .50:.95) partly measures agreement with the projection. On DSERT, a world-model loss seen only at strict IoU cannot be read as blur (representation error) without this caveat. Correct far detections count as background false positives. **Rule:** report AP50 next to AP. Report the 70 m filter (`irwm.eval.ignore`) as a sensitivity only. | D3, K7 |
| R18 | **DSERT pedestrian is thin** (2026-12-16). The test targets hold ≈ 18 pedestrian and 5 bike physical tracks in about 10 sequences. The pedestrian "kept" shares exceed 100 % and their CIs are very wide. **Rule:** vehicle is the DSERT class to read for power, and pedestrian is read only as a direction next to KAIST person. | D5, D6 |
| R19 | **DSERT test shares recording sessions with train** (2026-12-16). The roads and parked cars recur, so test AP is optimistic. Thermal also scores much higher on test than on val (mAP50 0.692 vs 0.553), so margins chosen on val do not carry over. The effect is the same for both cameras, so paired contrasts are less affected than absolute AP. | D2, D3 |
