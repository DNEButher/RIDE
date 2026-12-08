# RIDE — A Two-Stage Data Engine for Nighttime Object Detection

English | [简体中文](README.zh-CN.md)

Official code for the paper *"RIDE: A Two-Stage Data Engine for Nighttime Object Detection"* (under review).

The engine has two stages plus a deployment gate:

- **Stage I — FSDA** (frequency-swapped diffusion augmentation, `generation/`) renders annotated daytime images into nighttime training views without touching a single annotation.
- **Stage II — SPIN** (scale-crossed paste injection, `spin/`) injects rare-class nighttime objects into the rendered hosts.
- **Deployment gate** (`gate/`) decides from three cheap signals whether the engine is worth running on a new domain.

For each daytime image, FSDA generates two "parents" with identical random draws, then recomposes them in the frequency domain:

```
daytime image --+- photometric degradation chain (gamma / color gain / noise / flare)
                |          +----------------->  Direct Parent     (realistic appearance)
                +- same chain + 4-step conditional DDIM (SDEdit warm start)
                           +----------------->  Diffusion Parent  (faithful structure)

Unified swap operator:  FSDA(x) = RGB_diff * exp( w(x) * (H_dir - H_diff) )   (Eqs. 4-7)
                  w(x) = 1                       -> full swap (FSDA-uniform)
                  w(x) = 1 - smoothstep(LP_diff;  -> adaptive form (paper default):
                        tau1 = -1.40, tau2 = -0.60)  dark regions take direct-parent HF,
                                                     luminous regions keep diffusion LF
```

Because both parents share exactly the same geometry, every ground-truth box remains valid on the recomposed image — the augmentation injects nighttime appearance diversity while preserving the supervision signal. With a fixed YOLO11n recipe on BDD100K, adding 7k FSDA views to a 7k daytime-only baseline raises nighttime mAP50 (three-seed mean) from **0.4234 to 0.4666 (per-seed paired gains +4.7 / +3.3 / +5.1 pp)**.

| Parent chain (daytime / direct / diffusion / FSDA) | Frequency recomposition |
|---|---|
| ![](examples/fsda_fig2_parents.png) | ![](examples/example_freqmix_panel_1.png) |

Activation maps of the adaptive weight (viridis; dark -> w=1 full swap, bright -> w=0 keep diffusion parent; each row = diffusion parent / w map / adaptive output / full-swap output, fixed indices, no cherry-picking):

![](examples/activation_wmap.png)

## Repository structure

```
configs/
  fsda_adaptive.yaml      main recipe (adaptive form, paper default)
  fsda_sigma8.yaml        full-swap ablation recipe (FSDA-uniform, w==1)
  reverse_arm.yaml        reverse frequency-swap ablation arm
  yolo11n.yaml            detection training recipe (fixed across all arms)
  degradation_stats.json  calibrated degradation constants (gamma quantile grid,
                          color gain, noise model sigma(L) = a + bL)
generation/
  direct_parent.py        photometric degradation chain + flare injection   (Eqs. 1-2)
  diffusion_parent.py     SDEdit warm start + 4-step DDIM                  (Eq. 3)
  fsda_recompose.py       frequency recomposition (incl. adaptive weight)
                          + training-set assembly                          (Eqs. 4-7)
  train_renderer.py       train the day-night renderer from scratch
  d2n_dataset.py          DarkDriving paired day-night dataset
  _sr3/                   vendored minimal SR3-style diffusion subset
                          (attribution in its __init__.py)
training/
  train_yolo.py           YOLO11n fine-tuning (fairness protocol)
evaluation/
  evaluate.py             pooled mAP50 / mAP50-95 on the BDD night test set
spin/                     Stage II - SPIN: rare-class paste injection (see spin/README.md)
gate/                     deployment gate: three-signal fire/decline probe (see gate/README.md)
splits/
  bdd_day_train.txt       6,999 daytime training stems (the 7k pool of the paper)
  bdd_night_test.txt      3,877 nighttime test stems (held-out set)
examples/                 qualitative figures / activation maps used in the paper
```

## Installation

```bash
pip install -r requirements.txt   # torch >= 2.0, ultralytics, numpy, scipy, ...
```

`diffusion_parent.py` and `train_renderer.py` require a CUDA GPU; all other scripts run on CPU.

## Data preparation

| Item | Used by | Notes |
|---|---|---|
| BDD100K 100k images + detection labels | parent generation, training, test | Daytime training images from the 100k split (stems in `splits/bdd_day_train.txt`); night test set = the 3,877 images in `splits/bdd_night_test.txt`; labels must be converted to YOLO txt format (any standard BDD converter) |
| Flare7K++ | flare library (Eq. 2) | point `flare_dirs` to the three compound/reflective flare directories |
| DarkDriving (paired day-night) | renderer training | only needed when training the renderer from scratch; 9,530 same-scene pairs |
| Renderer weights | `diffusion_parent.py` | pretrained EMA weights (150k iters) — download from [Releases](../../releases) and set `renderer_ckpt` |

Then replace the placeholder paths in `configs/fsda_sigma8.yaml`:

```yaml
flare_dirs:  [/data/Flare7Kpp/...]
day_dir:     /data/bdd100k_day_images
labels_dir:  /data/bdd_day_labels        # YOLO-format txt, same stems
renderer_ckpt: /data/Ema_I150000.pth
```

## Quick start (full pipeline)

Run all commands from the repository root.

```bash
# 1) Direct parent - photometric degradation + flare (CPU, shard-parallel)
python generation/direct_parent.py --config configs/fsda_sigma8.yaml

# 2) Diffusion parent - same seed => identical gamma/noise/flare draws per image,
#    plus 4-step conditional DDIM (GPU)
python generation/diffusion_parent.py --config configs/fsda_sigma8.yaml

# 3) FSDA frequency recomposition (adaptive form, paper default) + YOLO
#    training-set assembly (CPU)
python generation/fsda_recompose.py --config configs/fsda_adaptive.yaml

# 4) Train the detector (recipe fixed; the only variable across arms is the data yaml)
python training/train_yolo.py --data outputs/fsda_adaptive/fsda_train.yaml --name fsda

# 5) Evaluate on the held-out BDD night test set
python evaluation/evaluate.py --weights runs/ft_fsda/weights/best.pt \
    --img-dir /data/bdd100k_night/images/test \
    --labels-dir /data/bdd100k_night/labels/test
```

Ablation arms reuse the same pair of parents — only the config changes:

```bash
# Full swap, FSDA-uniform (w == 1)
python generation/fsda_recompose.py --config configs/fsda_sigma8.yaml
python training/train_yolo.py --data outputs/fsda/fsda_train.yaml --name fsda_uniform

# Reverse frequency swap (low frequencies from the direct parent)
python generation/fsda_recompose.py --config configs/reverse_arm.yaml
python training/train_yolo.py --data outputs/fsda_reverse/fsda_train.yaml --name fsda_reverse
```

Large-scale generation can be sharded across machines / GPUs:

```bash
python generation/diffusion_parent.py --config configs/fsda_sigma8.yaml --shard 0 --nshards 4
python generation/diffusion_parent.py --config configs/fsda_sigma8.yaml --shard 1 --nshards 4
# ... (direct_parent.py must use exactly the same shard topology so that the
#      gamma/noise/flare draws stay paired for every image)
```

## Stage II — SPIN and the deployment gate

SPIN addresses what FSDA cannot: rare classes stay rare when every augmented view
comes from a daytime image that already contains them. In short — collect a
rare-class day pool (bicycle / bus / truck, 20–64 px), generate each pasted
object on a 2×-scaled crop canvas with a layout-conditioned diffusion model,
re-tone it to the host's night statistics (μσ alignment + per-class luminance
delta measured from the FSDA night domain, no per-run tuning), then paste it back
into the original host **at its true scale** with feathered blending (r = 12 px)
and mirror the labels. Everything happens before training — the detector keeps
zero extra inference cost. Seed-42 numbers: FSDA 0.4664 → RIDE **0.4789** mAP50,
bicycle +5.18 pp (three-seed replication +5.18/+4.12/+1.82), bicycle
small-object AP 4.05 → 8.16. Scripts and details: [`spin/README.md`](spin/README.md).

Before running the engine on a new night domain, the deployment gate measures
three signals from ~400 unlabeled calibration images (label overlap q, baseline
headroom h, night-budget scarcity s) and fires only when all three pass —
validated retrospectively on five domains (8 calls: 7 correct, 1 conservative,
zero wrong fires) and prospectively, pre-registered on ONCE-night
(fired truck ×1000 → truck AP50 doubled). Scripts: [`gate/README.md`](gate/README.md).

## Main results (BDD100K night test set, 3,877 images, YOLO11n)

| Training set (7k daytime + 7k augmented) | mAP50 (3-seed mean ± std) | mAP50-95† |
|---|---|---|
| Daytime-only baseline (no augmentation) | 0.4234 ± 0.0096 | — |
| + ODGEN (strongest external baseline)  | 0.4505 | — |
| + Direct Parent (ours)                 | 0.4432 ± 0.0052 | 0.2607 |
| + Diffusion Parent (ours)              | 0.4615 ± 0.0095 | 0.2638 |
| + FSDA-uniform (w ≡ 1)                | 0.4631 ± 0.0044 | 0.2691 |
| **+ FSDA (adaptive, default)**         | **0.4666 ± 0.0014** | **0.2692** |
| + FSDA + SPIN (full RIDE engine)‡      | 0.4789 | — |

† mAP50-95 is a single seed-42 evaluation (same frozen evaluation protocol as mAP50).
‡ The RIDE row is a seed-42 run; the three-seed replication of its rare-class
gain (+5.18/+4.12/+1.82 pp on bicycle, 3/3 positive) is reported in the paper.
Per-seed paired gains of the adaptive form over the daytime-only baseline are
+4.7 / +3.3 / +5.1 pp (3/3 positive), above the +3.97 pp mean of the full-swap
form — both families of ablations (parents, swap direction, weight form) and the
factorial attribution are detailed in the paper.

Zero-shot transfer (same checkpoints, no target-domain training, relative to the
daytime-only baseline, positive for 3/3 seeds): ACDC-night **+1.35**,
NightCity **+0.85**, Dark Zurich +0.36 AP50 (adaptive form, 3-seed means;
both weight forms × 3 domains × 3 seeds give 18/18 positive pairs).
Full comparison tables and the real-night-data budget study are in the paper.

## Training the renderer from scratch

The released renderer weights are produced by:

```bash
python generation/train_renderer.py --dd-dir /data/DarkDriving_720p \
    --iters 150000 --batch 16 --crop 128 --out outputs/renderer
# use outputs/renderer/Ema_I150000.pth as `renderer_ckpt`
```

## Reproducibility notes

- **RNG discipline** — `np.random` (seed + shard) is consumed only by the gamma
  and noise draws; flare draws use an independent `default_rng` stream; DDIM
  warm-start noise uses `torch.manual_seed(seed + shard)`. As a result, the two
  parent scripts produce *identical* photometric draws for every image — this is
  exactly why the paired construction keeps annotations valid.
- **Bit-exactness** — all generation-side math (degradation constants, flare
  affine canvases, the DDIM loop, band swap, adaptive weight) is identical to
  the code used for the paper's experiments; with `w ≡ 0` the output is
  bit-identical to the diffusion parent, with `w ≡ 1` to the full-swap arm
  (the two endpoints of the swap family).
- **Frozen thresholds** — tau1/tau2 of the adaptive weight are constants frozen
  from whole-pool statistics before rendering; code and paper use the same
  values and they should not be tuned per run.
- **Validation set** — for convenience, the assembled data yaml sets `val` to
  the training set itself; the paper's runs selected `best.pt` on an internal
  validation split. All reported metrics are computed by
  `evaluation/evaluate.py` on the held-out night test set; this difference only
  affects intermediate checkpoint selection.

## License and citation

Code is released under the MIT License (see `LICENSE`). The datasets and the
vendored `_sr3` subset retain their original licenses / attribution.

The paper is under review; a citation entry will be added upon acceptance.

## Acknowledgments

- [ReDDiT](https://arxiv.org/abs/2410.12346) (CVPR 2025) and SR3 — the
  diffusion architecture vendored in `generation/_sr3`.
- Flare7K++ — the lens-flare source library.
- DarkDriving — paired day-night driving images for renderer training.
- BDD100K — daytime training images and the nighttime test protocol.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).