# Gravitational Lens Finding — HSC-SSP Survey Data

Solution to ML4SCI DeepLense GSoC 2026 Test Task V, built independently as a self-directed
learning project (not an official GSoC submission).

## Problem

Strong gravitational lensing occurs when a massive foreground galaxy bends light from a
background source into arcs or rings. Finding these systems in survey imaging is scientifically
valuable — they let us map dark matter distributions and study distant, otherwise-too-faint
galaxies. The challenge: real lenses are rare, and rarity, not visual subtlety, is the central
obstacle here.

**Task:** binary classification — lens vs. non-lens — on real HSC-SSP 3-filter (g, r, i) image
cutouts, 64×64 pixels.

**Why accuracy is the wrong metric:** with a ~1:17 to 1:100 class imbalance (see below), a model
that predicts "non-lens" for everything scores 94–99% accuracy while catching zero real lenses.
ROC-AUC and per-class recall/precision are used instead throughout.

## Data

- Source: HSC-SSP survey cutouts, pre-split into train/test, lens/non-lens folders
  (`.npy` files, shape `(3, 64, 64)`, values normalized to `[0, 1]` per-image)
- Download: [dataset link] — dataset is large; recommend loading directly into a
  Colab/Kaggle session rather than local disk (see `notebooks/exploration.ipynb`)

**Measured class balance (not assumed from documentation — verified directly):**

| Split | Non-lens | Lens | Ratio |
|---|---|---|---|
| Train | ~28,700 | ~1,700 | 1:17 |
| Test | 19,455 | 195 | 1:100 |

The train/test ratio mismatch is deliberate: training on the true 1:100 rarity would starve the
model of positive examples, so training data is enriched to 1:17 while the test set retains
realistic deployment-level rarity for honest evaluation.

**Verified before modeling:**
- No corrupted/blank images (0 found in 30,405 training files)
- Pixel values pre-normalized per-image to `[0, 1]` (max exactly 1.0 across sampled images) —
  meaning absolute brightness differences between objects are not preserved, only internal
  structure/shape
- Visually distinct classes on inspection: lenses tend toward a single bright, often diffuse
  central source; non-lenses more often show multiple discrete point sources on a noisier field

## Approach

### 1. Baseline CNN (unweighted)
A small 3-block CNN trained with plain `CrossEntropyLoss`, no imbalance handling — deliberately,
to observe the failure mode directly rather than assume it.

**Result:** accuracy (0.961) and AUC (0.968) both looked strong, masking a real problem —
**lens recall was only 0.48**, missing over half of all real lenses in validation. High
aggregate metrics completely hid the failure that mattered most for this task.

### 2. Weighted loss + pretrained ResNet18
Switched to a ResNet18 backbone (ImageNet-pretrained, fine-tuned) with class-weighted
`CrossEntropyLoss` (weight ∝ inverse class frequency), plus flip/rotation augmentation
(no color jitter — relative channel brightness is physically meaningful in this data, so
random color distortion would remove real signal).

Best checkpoint selected by validation AUC across 8 epochs (not simply the last epoch, which
showed mild overfitting past epoch 6).

### 3. Threshold selection
F1-optimal threshold (0.869) gave the best balance (precision 0.88, recall 0.85), but was not
used as the final threshold. Lens-finding here is a first-pass filter feeding into further
analysis — a false positive gets caught downstream, but a missed lens is gone for good. This
argues for prioritizing recall, so the default 0.5 threshold (recall 0.95 on validation) was
kept instead. This trade-off is a judgment call, not a fixed rule — noted here explicitly rather
than left implicit.

### 4. Test-time augmentation (TTA)
Final predictions averaged over 6 augmented views (original, horizontal/vertical flip, 90/180/270°
rotation) of each test image, rather than a single forward pass.

## Results (held-out test set, evaluated once)

| Model | AUC | Recall (lens) | Precision (lens) | Missed lenses |
|---|---|---|---|---|
| Baseline CNN (unweighted) | 0.968 (val) | 0.48 (val) | 0.75 (val) | 136/260 (val) |
| Weighted ResNet18 | 0.9837 | 0.89 | 0.22 | 21/195 |
| Weighted ResNet18 + TTA | **0.9853** | **0.92** | 0.23 | **16/195** |

Test-set precision is much lower than validation precision (0.22–0.23 vs 0.62–0.64) despite a
comparable underlying false-positive rate — expected, since the same false-positive rate spreads
across ~6x more non-lenses per lens at the test set's true 1:100 ratio. Recall transfers far more
consistently across the imbalance shift than precision does.

Test AUC (0.9837, pre-TTA) closely matches externally reported results for this same task
(0.9835), which is a useful independent sanity check that the pipeline — preprocessing, training,
evaluation — is sound.

## What I'd try next

- Compute dataset-specific normalization stats instead of reusing ImageNet mean/std, which were
  derived from natural photographs, not astronomical cutouts
- A detection head that localizes the arc within the cutout, rather than whole-image
  classification only
- Ensembling multiple backbones/seeds
- Incorporating photometric redshift where available, to reduce false positives from unrelated
  foreground structures

## Repo structure

```
notebooks/exploration.ipynb   data exploration: class balance, pixel distributions, sample grids


## Setup

```bash
pip install -r requirements.txt
```

Dataset is not included in this repo (see Data section for download instructions).

## 📚 References
 
- Original dataset & task: [ML4SCI DeepLense — GSoC 2026](https://ml4sci.org/gsoc/projects/2026/project_DEEPLENSE.html)
- Foundational paper: *Deep Learning the Morphology of Dark Matter Substructure* — [arXiv:1909.07346](https://arxiv.org/abs/1909.07346)
---

## Acknowledgments

Built as independent practice based on the ML4SCI DeepLense GSoC 2026 project description.
Not an official GSoC submission.