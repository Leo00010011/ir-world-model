# Mission

## One-line summary

Show that the features predicted by a latent-space world model don't keep all the representational power of the real encoder features. If they don't, future-prediction error and representation quality are two separate things that can be measured separately. Then find unsupervised ways to close that gap.

## Change log

- **2026-12-10: KAIST is where H1 and H2 were first tested; H2 holds in a paired form; new hypotheses H5 and H6; CMHT and DSERT-RoLL added as candidate datasets.** These record work done between 2026-11-25 and 2026-12-10 outside the spec workflow (Roadmap → "KAIST track").
  - **KAIST-Paired** (Hwang et al., CVPR 2015; paired labels from Zhang et al., ICCV 2019) is a third detection dataset and the **first world-model test set** actually run. Its cameras are aligned, it has 20 Hz video, and each camera has its own boxes. Label space: person + cyclist, with `people` / `person?` / `unpaired` as ignore regions. The world model is scored on 1,400 clips of 4 context frames + 1 target at 5 Hz (`kaist_test_D_s4_c4f1`), with the frozen in-domain heads `kaist_dinopca_aug_{rgb,ir}`. This replaces "FLIR v2 video test stays the only world-model test set" (2026-11-13 entry). FLIR v2 rollouts (F11/F12) have not been run.
  - **H1 on KAIST holds only at night.** Person AP on real features: thermal 0.386 vs RGB 0.348 overall; by day the cameras are level (0.377 vs 0.382), and at night thermal leads (0.419 vs 0.274). Over the 16 test videos, the overall IR lead is not significant (+0.038, 95 % CI [−0.002, +0.088], bootstrap over videos).
  - **H2: the strict form is not observed, a paired form holds.** Predicted IR never detects worse than predicted RGB while real IR detects better: the cameras tie overall on predicted features (0.252 vs 0.251) and IR still leads at night. But **IR loses more AP than RGB when its features are predicted**, overall (difference in differences +0.037 [+0.021, +0.052]), by day (+0.036) and at night (+0.046). It also holds as a fraction of the oracle (IR keeps 65 % of its person AP, RGB 72 %, difference −6.9 points [−10.3, −2.1]) and in 13 of 16 videos. Because KAIST pairs the cameras (same frames, same boxes, same motion; copy-last AP is equal, 0.063 vs 0.065), this loss is specific to the modality, not to a harder forecasting task. See H2 → Status.
  - **Feature error must be normalised per camera.** Raw L1 in PCA space ranks the cameras the wrong way (thermal 0.625 < RGB 0.661) because thermal features change less between frames. Relative to copy-last, the forecast removes 23.6 % of the L1 on RGB and only 17.1 % on thermal, and thermal comes out ahead in only 9 % of clips. That agrees with AP.
  - **New hypotheses H5 and H6** (below), and a protocol rule: compare cameras with paired statistics and a bootstrap over videos (Evaluation protocol → KAIST).
  - **CMHT** (2026-12-07) and **DSERT-RoLL** (2026-12-10) have readers, splits and detector training code. Both have paired RGB/thermal video with boxes in each camera. DSERT-RoLL is the candidate second world-model dataset, because H2 needs more than KAIST's 16 test videos (5 at night). No hypothesis has been tested on either yet.
- **2026-11-13: aligned FLIR v1 and a backbone ablation added (user).** Two detector-level additions, both outside the world-model path:
  - **Aligned FLIR v1** (5,142 pixel-aligned RGB/thermal pairs, one shared annotation per pair) is a second detection dataset. Heads are trained, selected and tested on it, with person + car as the only classes. Because both modalities share the same frames and the same boxes, it tests H1 without the annotation asymmetry of FLIR v2 (R10). Aligned heads are **never scored on FLIR v2** (or v2 heads on aligned): the two datasets label objects differently, so cross-dataset scores would count many spurious false positives. FLIR v2 video test stays the only world-model test set.
  - **Backbone ablation (B)** on aligned v1: DINOv2-Reg + PCA (the current pipeline), DINOv2-Reg without PCA (3072-d) and MAE ViT-B/16. It asks how good the DINO+PCA features the world model reads are for detection.
  - See Roadmap Phase 2b (F16–F19).
- **2026-10-09: label space fixed to 6 FLIR classes (F2).** Mission originally planned 3 coarse classes (vehicle, pedestrian, cyclist). After a class-imbalance study of the as-downloaded annotations, the label space is the 6 most frequent FLIR classes: person, bike, car, motor, light, sign. There is no coarse mapping. Boxes of every other class (truck, bus, other vehicle, …) are ignore regions: neither targets nor background. Size buckets (APS/M/L) use areas normalised to a 640×512 frame, so RGB and thermal buckets cover the same objects. See `spec/2026-10-08-flir-readers-class-mapping/`.
- **2026-10-01: world model switched from FlowWM to DINO-Foresight.** FlowWM ([Porcher et al., 2026, arXiv:2606.29059](https://arxiv.org/abs/2606.29059)) has not released its weights, and we cannot retrain it. DINO-Foresight ([Karypidis et al., NeurIPS 2025, arXiv:2412.11673](https://arxiv.org/abs/2412.11673)) follows the same recipe: forecast in the feature space of a frozen DINO encoder, then decode with frozen task heads. Its checkpoints are public. The research questions are unchanged. What changes is the encoder (DINOv2 instead of DINOv3), the feature space (PCA-reduced), the temporal protocol, and the fact that the model is deterministic. If FlowWM weights appear later, it can be added as a second world model behind the same adapter API.

## The problem

Latent world models such as DINO-Foresight forecast future frames in the feature space of a frozen vision foundation model (DINOv2). They are judged by running frozen downstream heads on the predicted features and comparing against an *oracle*: the same heads on the real future features. The benchmarks report a single number, and that number mixes two kinds of error:

1. **Forecasting error**: the model predicts the wrong future (objects in the wrong place, missing, or hallucinated).
2. **Representation error**: the predicted features are off the encoder's feature manifold. They are blurrier, noisier and less useful to the heads than real features, even where the predicted future is "right". DINO-Foresight is a deterministic regressor trained with SmoothL1, so its predictions tend toward the conditional mean, which makes this error especially likely.

The hypothesis is that (2) is large and has been overlooked. A **domain shift** makes it visible: infrared (IR) imagery. DINO-Foresight was trained only on Cityscapes RGB, and its PCA basis was fit on Cityscapes RGB too.

## Core hypothesis and how we test it

**H1 (encoder level): DINOv2 features of IR images are better for detection than DINOv2 features of RGB images on FLIR ADAS.**
We train one DINO-DETR head on frozen DINOv2 features for each modality and evaluate each on its own modality. We expect the IR detector to match or beat the RGB detector, because thermal imaging helps at night, in glare and in bad weather.
*Paired check (aligned FLIR v1):* on FLIR v2 the modalities have different annotation densities (Roadmap R10). We therefore repeat H1 on aligned FLIR v1, where RGB and IR are the same frames with the same boxes. There, any IR–RGB gap comes from the image content alone.
*Status (2026-12-10):* **FLIR v2**: `det_ir` beats `det_rgb` on val (AP 0.330 vs 0.302, F8); the oracle test evaluation (F9) is deferred. **Aligned FLIR v1** (F19 test, DINOv2+PCA, person + car AP50): thermal 0.802 vs RGB 0.703. RGB's extra error is mostly localisation, so the shared boxes may fit the thermal frame better (R12). **KAIST** (own boxes per camera, on the 1,400 world-model targets): thermal leads only at night (person AP 0.419 vs 0.274); by day the cameras are level (0.377 vs 0.382); overall +0.038, 95 % CI [−0.002, +0.088] over 16 videos. So H1 holds where thermal has a physical advantage (night), not everywhere.

**B (backbone control, aligned FLIR v1): how good is the world model's feature space for detection?**
The world model reads and writes DINOv2-Reg features reduced by a Cityscapes-RGB PCA. We train the same DINO-DETR head per modality on three frozen backbones:
- **DINOv2-Reg + PCA** (1152-d): the feature space of the world model
- **DINOv2-Reg without PCA**: the 3072-d concat goes through a learned linear layer to 1152-d. It measures what the fixed Cityscapes PCA costs each modality, compared with a learned projection of the same size (R7)
- **MAE ViT-B/16, fine-tuned** (user, 2026-11-13): detrex's **stock DINO-ViTDet** (`dino_vitdet`, ViT-B backbone with window + global attention and a simple feature pyramid), initialised from MAE and **trained end to end** with ViTDet's layer-wise lr decay 0.7. It follows the published recipe and is a supervised reference that measures how far the frozen DINOv2 features are from a backbone adapted to the target data.

Both DINOv2 variants stay frozen and hand the same 1152-d input to an identical head. The MAE variant differs in both architecture and training (fine-tuned), so it reads as a reference point rather than a controlled frozen-feature comparison.

Only DINOv2 + PCA can feed the world model, so B is an encoder-level result. It qualifies H1–H3 and does not replace them.

**H2 (world-model level): the world model does not carry that advantage over.**
DINO-Foresight runs **zero-shot** (no retraining) on FLIR video. We feed it 4 context frames, roll out future features, and apply the frozen per-modality detectors to the predictions. Two outcomes are possible:

- *Null outcome*: the IR ≥ RGB ordering from H1 survives in the predicted features. The world model keeps representation quality.
- *Hypothesised outcome*: the predicted IR features detect **worse than predicted RGB**, even though real IR features detect better. The IR benefit is lost at prediction time. So the predictions are not only wrong about the future; their representations are also degraded.

*Paired form (added 2026-12-10):* on a dataset whose cameras are paired (same frames, boxes and motion), **IR loses more detection AP than RGB when its features are predicted** (oracle − pred, IR minus RGB, > 0). This is weaker than the hypothesised outcome, since it does not need the IR–RGB ordering to flip. But it is the comparison that pairing makes precise, because the difficulty of the forecasting task is the same in both cameras.

*Status (2026-12-10, KAIST, 1-step at 5 Hz = 0.2 s, 1,400 clips, 16 videos; CIs from 2,000 bootstrap resamples over videos):*
- **The strict form is not observed.** On predicted features the cameras tie overall (person AP 0.252 IR vs 0.251 RGB, CI of the difference [−0.035, +0.048]). By day RGB leads on predicted features (−0.041 [−0.066, −0.014]) where the cameras were level on real features; at night IR still leads (+0.098 [+0.049, +0.179]).
- **The paired form holds.** IR's extra loss: +0.037 AP [+0.021, +0.052] overall, +0.036 by day, +0.046 at night; AP50 +0.030 [+0.009, +0.047]. As a fraction of the oracle: IR keeps 65 % of its person AP, RGB 72 % (−6.9 points [−10.3, −2.1]); as a fraction of the gap between copy-last and the oracle, −7.3 points. IR loses more AP50 than RGB in 13 of 16 videos. At night the fraction kept is not significantly different (−3.4 points [−8.4, +4.6]); the deficit in fraction kept is a daytime effect.
- **Forecasting error dominates the total.** Copy-last keeps only 16–19 % of the oracle's person AP, and the forecast recovers 58 % (IR) to 66 % (RGB) of the gap. On a stopped car (46 clips, set08/V001) both cameras keep 96 %, with no IR penalty.
- **Not yet ruled out:** a single head checkpoint per camera, one dataset, 1 step only (the 2- and 3-step rollouts are coded but not analysed), and only 5 night videos.

**H3 (decoupling):** representation error can be measured on its own, separately from forecasting error. DINO-Foresight's pipeline has three places where it can enter, and each can be measured:

- *PCA truncation*: real features projected to 1152 dimensions and back. The Cityscapes-RGB basis may lose more on IR.
- *Single-step prediction*: one step ahead (≈0.17 s), where the future is almost determined.
- *Autoregressive drift*: the gap growing over rollout steps.

Other measures include distance of predicted features to the real-feature manifold. The exact analyses are defined in Phase 3 of the Roadmap.

**H5 (added 2026-12-10): the extra IR loss is a modality-dependent forecasting error.** DINO-Foresight learned motion from textured Cityscapes RGB, so on low-texture thermal features it may move objects less well. That would leave the prediction closer to copying or averaging the last frame. Evidence for: the forecast removes less of copy-last's error on thermal (17.1 % vs 23.6 % of L1), and the penalty disappears when the car is stopped. Evidence it may instead be a representation error (blur): IR's extra loss is larger at strict IoU (AP .50:.95: −6.9 points of AP kept; AP50: −3.1), i.e. box tightness. **Tests:** (i) the H3 single-step test at stride 1 (0.05 s), where the future is almost fixed: if the extra IR loss persists, it is representation error; if it vanishes, it is forecasting error; (ii) cos(pred, copy-last) per camera, normalised as above; (iii) the offset between predicted boxes and the oracle's boxes, to see whether IR forecasts lag behind the motion.

**H6 (added 2026-12-10): prediction hurts most where the real features are only just good enough.** Daytime thermal, with low thermal contrast, is where KAIST's IR penalty is largest (IR keeps 60 % of its person AP, RGB 70 %, at equal oracle AP), while at night, where IR features are strongest, the fraction kept matches RGB. **Test:** relate the AP lost per frame to the margin of the oracle detections (score, IoU), per camera and time of day.

**H4 (adaptation, later phase):** unsupervised techniques can reduce the representation error without labels in the target domain, and the gains should carry over to other domains. Candidates include test-time adaptation, feature-manifold projection, re-fitting PCA on the target domain, and self-supervised fine-tuning of DINO-Foresight on unlabeled IR video. Its own masked-feature loss needs no labels.

## Dataset

**FLIR ADAS v2** (Teledyne), with paired thermal and RGB cameras and COCO-format annotations (80 COCO-style categories declared, 16 with boxes; we use 6, see Evaluation protocol). The user obtains the data; the repo only reads it.

| Split | Temporal? | Role in this project |
|---|---|---|
| `images_{thermal,rgb}_train` | No (sparse frames) | Train the DINO-DETR heads |
| `images_{thermal,rgb}_val` | No (sparse frames) | Choose detector checkpoints and hyperparameters |
| `video_{thermal,rgb}_test` | Yes (30 FPS sequences) | Oracle detection and world-model evaluation on FLIR (planned; KAIST is the world-model test set actually run, 2026-12-10) |

The oracle (detector on real features) and the world model (detector on predicted features) are scored on the **same video frames**. That makes the "oracle minus prediction" gap a direct comparison.

**Aligned FLIR v1** (Zhang et al., 2020; added 2026-11-13) is a second, detection-only dataset under `$IRWM_DATA_ROOT/aligned/align/`. It holds 5,142 RGB/thermal pairs at 640×512 that are pixel-aligned, with **one VOC annotation per pair** shared by both modalities. Its classes are car, person, bicycle and dog. It has no video, so it cannot be used for the world model.

| Split | Size | Role in this project |
|---|---|---|
| `align_train.txt` minus a held-out block | ≈ 3.7k pairs | Train the aligned heads |
| held-out block of `align_train.txt` (contiguous ids at its end, ≈ 10 %) | ≈ 0.4k pairs | Choose checkpoints (aligned val) |
| `align_validation.txt` (ids 08864–10227, disjoint in time from train) | 1,013 pairs | **Aligned test set** (the literature's convention) |

**KAIST-Paired** (added 2026-11-25; images: KAIST multispectral, Hwang et al., CVPR 2015; labels: KAIST-Paired, Zhang et al., ICCV 2019) under `$IRWM_DATA_ROOT/kaist-cvpr15/` and `kaist-paired/`. Its 41 videos come from aligned visible + LWIR cameras at 20 Hz, 640×512. **Each camera has its own boxes**, so each head trains and scores on its own camera's labels, while the frames, ids and object motion are shared. Label space person + cyclist; `people`, `person?` and `unpaired` are ignore regions (F2 rule). Every set is all-day or all-night. It is the **world-model test set used so far** (H2).

| Split | Sets | Frames | Role in this project |
|---|---|---|---|
| train | set00, set01 (day), set03, set04 (night) | `train-all-04` | Train the KAIST heads |
| val | set02 (day), set05 (night) | `train-all-04` (2,695) | Choose checkpoints |
| test | set06–08 (day), set09–11 (night) | `test-all-20` (2,252 labelled: 1,455 day, 797 night) | Oracle detection |
| world-model clips | test videos (16) | `kaist_test_D_s4_c4f1`: 1,400 clips (911 day, 489 night), 4 context + 1 target at 5 Hz, target labelled with ≥ 1 box in both cameras | World-model evaluation (H2) |

**CMHT** (2026-12-07; 4 drives, ≈ 10 Hz, car / van / truck) and **DSERT-RoLL** (2026-12-10; 190 clips at 10 Hz, vehicle / pedestrian / bike, weather and lighting conditions) are candidate datasets with paired RGB/thermal video and LiDAR-projected boxes in each camera. Readers and splits exist (TechStack §4.1); no hypothesis has been tested on them.

## Overall pipeline

```
FLIR ADAS v2 (raw, user-provided)
        │
        ▼
[1] Data modules ── read images/videos + COCO labels, build clips
        │                (4 context frames + K future steps, step ≈ 0.17 s)
        ▼
[2] Feature cache ─ frozen DINOv2-Reg ViT-B/14, blocks 3/6/9/12 concatenated (3072-d)
        │                → DINO-Foresight's PCA (1152-d), fp16
        │                (computed once, reused by every downstream stage)
        ├──────────────────────────────┐
        ▼                              ▼
[3] DINO-DETR heads            [5] DINO-Foresight zero-shot rollouts
    (train on cached features,     (4 context features → K autoregressive steps,
     one per modality)              cached as predicted features)
        │                              │
        ▼                              ▼
[4] Oracle eval (real features) ── [6] Prediction eval (predicted features)
        │                              │
        └──────────────┬───────────────┘
                       ▼
          [7] Analysis: H1, H2, H3 tables and figures
                       │
                       ▼
          [8] Unsupervised adaptation experiments (H4)

Aligned FLIR v1 (side branch, detector level only: H1 paired check + B)
  readers ─► {DINOv2+PCA, DINOv2 3072-d, MAE} × {RGB, IR} heads ─► aligned test 2×2 per backbone

KAIST-Paired (world-model test set run so far: H1 per time of day, H2)
  readers ─► DINOv2+PCA heads per camera ─► condition-D clips (4 + 1 at 5 Hz)
          ─► encode on the fly ─► {real, pred, copy-last} × {RGB, IR} ─► AP, L1 maps, TIDE
```

## Evaluation protocol

- **Primary metric:** COCO **AP** and **AP50** over the **6 FLIR classes person, bike, car, motor, light, sign** (`irwm.data.classes`, fixed by F2). Boxes of every other FLIR class are **ignore regions** (exported as crowd GT, so detections on them are neither TP nor FP). This mirrors DINO-Foresight's instance-level metrics (AP, AP50).
- **Secondary metrics:** APS/M/L with areas **normalised to a 640×512 frame** (APL was the FlowWM paper's metric, so we keep it for comparison), plus per-class AP. Per-class comparisons across modalities must account for the annotation asymmetry in the test split (Roadmap R10).
- **Horizons:** **short-term = 1 step** (≈0.17 s) and **mid-term = 3 autoregressive steps** (≈0.5 s), as in DINO-Foresight. For the horizon curve we extend to 6 steps (≈1.0 s).
- **Determinism:** DINO-Foresight is deterministic, so there is a single prediction per clip and no best-of-N.
- **Baselines, all scored on the same frames:**
  - oracle: real future features
  - **PCA round-trip oracle**: real features passed through PCA and back
  - **copy-last**: the last context frame's real features
- **Comparison:** each detector is scored on its own modality's full test split with that modality's own annotations. RGB and IR frames are not paired one-to-one.
- **Aligned FLIR v1 protocol (2026-11-13):** the label space is **person and car only**, with a **2-way head** (person = 0, car = 1; user decision 2026-11-13). **Bicycle and dog are background**: they are dropped from targets and GT, so a detection on them is a false positive (user decision 2026-11-13; this departs from the F2 ignore rule). The metric is AP/AP50 over person + car on `align_validation`, plus per-class AP. Every head is scored on both modalities of the aligned test set (one 2×2 per backbone; the boxes are identical, so cross-modal cells are fair). Aligned and v2 heads are never scored across datasets, because the annotation conventions differ. Comparisons with v2 use v2's person + car AP and are made with caution, because the datasets, test sets and splits all differ.
- **KAIST protocol (2026-11-27 to 2026-12-10):** person + cyclist AP/AP50, with ignore regions as crowd GT. Cyclist has only 90 test boxes on the world-model targets, so **H1/H2 are read on person**. Each camera is scored against its own boxes. Day and night are always reported separately as well as pooled. World model: 1 step = stride 4 at 20 Hz (0.2 s, inside DINO-Foresight's 0.118–0.235 s training range); 2 and 3 steps keep the same target frame and start the context earlier. Baselines on the same frames: oracle and copy-last. The heads read PCA features, so the oracle already includes PCA truncation; a PCA round trip is not a separate baseline here.
- **Statistics rules (2026-12-10, from KAIST):**
  - **Bootstrap over videos, not clips:** clips from one video are correlated, and every confidence interval resamples whole videos.
  - **On paired data, test the paired contrast:** the difference in differences (oracle − pred, IR minus RGB), and the fraction of AP kept. Report the ranking between cameras too, but it is much noisier because it carries the variance between videos.
  - **Normalise feature error per camera before comparing cameras:** use L1 relative to copy-last, not raw L1 in PCA space. The cameras' feature scales differ.
  - **A result counts only with its interval:** single-run point estimates are labelled preliminary.
- **Sanity check:** on FLIR **RGB**, the model must beat copy-last (in feature distance at least, ideally in AP), stay below the oracle, and degrade with horizon. We do not reproduce the Cityscapes results.

## Desired behaviours (applies to all code)

- **Compute once, reuse forever.** Anything expensive and deterministic (encoder features, world-model rollouts) is cached to disk with a documented layout, and is regenerated only when its config changes.
- **Frozen means frozen.** DINOv2 and DINO-Foresight weights (including the PCA) are never updated outside Phase 4. Code must make this explicit (`requires_grad_(False)`, `eval()`).
- **Paper fidelity first.** Where DINO-Foresight's code or paper fixes a choice (encoder, layers, PCA, resolution, context length, step size, rollout scheme), we copy it. Any deviation is written into the spec that introduces it. Where the code and the paper disagree, **the code wins**, because the checkpoint was trained with the code.
- **Every number is reproducible.** Every result traces back to a Hydra config, a git commit and a W&B run.
- **Cluster-first.** Everything runs non-interactively under SLURM, survives preemption through checkpoints and resume, and never hard-codes a filesystem path.
- **Features are small and independent.** Each Roadmap feature can be built and validated in one session.
