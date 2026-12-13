# Detector Training

> **Notebook:** [`notebooks/detector_finetune.ipynb`](../notebooks/detector_finetune.ipynb) · **Full run with outputs:** [`main.ipynb`](../main.ipynb), section 10
> **Owner:** Reuben Zachary Susanto

This stage trains three **discriminative models** (detectors) that look at an image and answer one question: *is this image real or AI-generated?* All three are trained on images from **one** generator (Stable Diffusion V1.4). They are then tested on a generator they have never seen: our own Stable Diffusion 1.5 + LoRA from the generator stage.

Every number on this page comes from the full run in `main.ipynb`.

---

## Contents

1. [Summary](#1-summary)
2. [Data](#2-data)
3. [Image preprocessing](#3-image-preprocessing)
4. [The three detectors](#4-the-three-detectors)
5. [Training setup](#5-training-setup)
6. [Training results](#6-training-results)
7. [Test results](#7-test-results)
8. [Choosing the best detector](#8-choosing-the-best-detector)
9. [Inference on new images](#9-inference-on-new-images)
10. [Discussion](#10-discussion)
11. [Output files](#11-output-files)
12. [Reproducing](#12-reproducing)

---

## 1. Summary

| | |
|---|---|
| **Task** | Binary classification: real (0) vs. fake (1) |
| **Training data** | GenImage, Stable Diffusion V1.4 subset: 18,000 real + 18,000 fake |
| **Test sets** | *Seen:* GenImage SD V1.4 · *Unseen:* our SD 1.5 + LoRA generator |
| **Detectors** | CLIP ViT-L/14 + LoRA · ResNet-50 + BiLSTM · UnivFD (CLIP linear probe) |
| **Best detector** | **CLIP ViT-L/14 + LoRA**: AUC 0.9963 on the unseen generator |

**Key result:** on the seen generator, all three detectors are almost perfect (AUC ≥ 0.996). On the unseen generator they separate clearly: CLIP + LoRA keeps an AUC of 0.996, ResNet-50 + BiLSTM falls to 0.952 and UnivFD falls to 0.849.

## 2. Data

### 2.1 Training, validation and test splits

All detector data comes from the **GenImage SD V1.4** subset. Its `nature` folder holds real photos and its `ai` folder holds fakes.

| Split | Source | Real | Fake | Purpose |
|---|---|---:|---:|---|
| `det_train` | GenImage `train` folder (90%) | 18,000 | 18,000 | Training |
| `det_val` | GenImage `train` folder (10%, stratified) | 2,000 | 2,000 | Early stopping and choice of the best epoch |
| `det_test` (`sd14`) | GenImage `val` folder | 1,000 | 1,000 | Test on the **seen** generator |

The 40,000 train/val images are a random sample (seed 42) of 20,000 real and 20,000 fake images. The test images come from a separate GenImage folder, so no test image was seen during training.

### 2.2 Unseen-generator sets

The generator stage chose **SD 1.5 + LoRA** as the most realistic generator. We shuffle its 2,000 generated images once (seed 42) and split them into two parts that never overlap:

| Set | Real images | Fake images | Purpose |
|---|---|---|---|
| **Test** (`sd15_lora`) | 1,000 real from `det_test` | First 1,000 generated | Test on the **unseen** generator |
| **Selection** | 1,000 real from `det_val` | Next 1,000 generated (held out) | Choose the best detector *without touching the test set* |

Both unseen sets reuse real images the detectors were never trained on. Because the `sd14` and `sd15_lora` test sets share the same 1,000 real images, any change in score between them comes from the fake images alone.

## 3. Image preprocessing

### 3.1 Removing the format shortcut

In GenImage, real photos are JPEGs of many sizes and fakes are fixed-size PNGs. A detector could learn *"PNG means fake"* and never look at the picture. To remove this shortcut, every image (real, fake, generated, or a new image at inference time) goes through the same two steps:

1. **Standardize:** fix the EXIF rotation, convert to RGB and **center-crop** to 256 × 256. We crop instead of stretching, so that non-square real photos are not distorted, which would be another clue.
2. **Debias:** re-encode as **JPEG at quality 95** (no chroma subsampling), so that every image has the same compression.

### 3.2 Transforms during training

| | Training | Validation / test |
|---|---|---|
| Crop | Random 224 × 224 crop | Center 224 × 224 crop |
| Flip | Random horizontal flip | None |
| Normalization | CLIP mean/std (CLIP models) or ImageNet mean/std (ResNet) | Same |

We **crop without resizing**, because resizing smooths away the fine, high-frequency patterns that generators leave in their images, and those patterns are exactly what the detectors need to see.

## 4. The three detectors

All detectors share one interface: they output **one logit per image**, `sigmoid(logit)` is P(fake), and the loss is binary cross-entropy.

### 4.1 CLIP ViT-L/14 + LoRA (main model)

```
Image (224×224) ─► CLIP ViT-L/14 vision encoder ─► CLS token (1024) ─► MLP head ─► logit
                   (frozen + LoRA on q_proj, v_proj)
```

- **Backbone:** OpenAI CLIP ViT-L/14 vision encoder, pretrained and **frozen**.
- **LoRA adapters** on the query and value projections of every attention layer: rank 16, alpha 32, dropout 0.1. Only the LoRA matrices of the encoder are trained.
- **Head:** `LayerNorm → 1024→512 → 128 → 32 → 1`, with GELU activations and dropout 0.2 / 0.1 / 0.05.
- **Trainable parameters:** 2,169,537 of 305,349,313 (**0.71%**).

*Why:* LoRA lets the attention layers adapt to generation artifacts while CLIP's general visual knowledge stays intact.

### 4.2 ResNet-50 + BiLSTM (CNN–RNN hybrid)

```
Image ─► ResNet-50 (no pool / fc) ─► 7×7×2048 map ─► 49 tokens ─► BiLSTM (256×2) ─► mean ─► head ─► logit
```

- **Backbone:** ResNet-50 with ImageNet weights (`IMAGENET1K_V2`), without its pooling and classification layers.
- The 7 × 7 feature grid is read as a **sequence of 49 patch tokens** by a bidirectional LSTM (hidden size 256 in each direction). Its outputs are averaged.
- **Head:** dropout 0.25 → `512 → 128 → 32 → 1`, with dropout 0.1.
- **Trainable parameters:** 28,300,545 (**100%**; the whole network is fine-tuned).

### 4.3 UnivFD: CLIP linear probe (baseline)

```
Image ─► CLIP ViT-L/14 (fully frozen) ─► image embedding (768) ─► small head ─► logit
```

- Based on UnivFD (Ojha et al., CVPR 2023): the CLIP encoder is **completely frozen** and its features are computed without gradients.
- **Head:** `768 → 512 → 128 → 32 → 1`, with one ReLU and dropout 0.2 / 0.1 / 0.05. The original UnivFD uses a single linear layer. We use a small MLP head, but the backbone stays frozen just as in the paper.
- **Trainable parameters:** 463,553 of 304,429,761 (**0.15%**).

## 5. Training setup

### 5.1 Shared settings

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy with logits |
| Optimizer | AdamW, weight decay 0.01 (only trainable parameters) |
| Learning-rate schedule | Linear warm-up over the first 5% of steps, then linear decay to 0 |
| Gradient clipping | Max norm 1.0 |
| Precision | bfloat16 autocast on CUDA |
| Model selection | Keep the epoch with the **highest validation AUC** |
| Early stopping | Stop after 2 epochs without an improvement in validation AUC |
| Decision threshold | 0.5 |
| Seed | 42 |

### 5.2 Per-detector settings

| Detector | Learning rate | Max epochs | Batch size | Normalization |
|---|---:|---:|---:|---|
| CLIP ViT-L/14 + LoRA | 1e-4 | 5 | 32 | CLIP |
| ResNet-50 + BiLSTM | 1e-4 | 10 | 64 | ImageNet |
| UnivFD | 1e-3 | 5 | 64 | CLIP |

UnivFD uses a 10× higher learning rate because it trains only a small head on frozen features.

## 6. Training results

| Detector | Epochs run | Best epoch | Best val AUC | Val accuracy (best epoch) | Time per epoch |
|---|---:|---:|---:|---:|---:|
| CLIP ViT-L/14 + LoRA | 4 (early stop) | 2 | 1.0000 | 0.9978 | ~9.7 min |
| ResNet-50 + BiLSTM | 10 | 8 | 0.9998 | 0.9932 | ~1.5 min |
| UnivFD | 5 | 5 | 0.9968 | 0.9768 | ~3.9 min |

<details>
<summary><b>Per-epoch logs</b></summary>

**CLIP ViT-L/14 + LoRA**

| Epoch | Train loss | Val loss | Val acc | Val AUC |
|---:|---:|---:|---:|---:|
| 1 | 0.1012 | 0.0155 | 0.9968 | 0.9999 |
| **2** | 0.0079 | 0.0084 | 0.9978 | **1.0000** |
| 3 | 0.0031 | 0.0033 | 0.9992 | 1.0000 |
| 4 | 0.0021 | 0.0018 | 0.9995 | 1.0000 |

*Validation AUC hit 1.0000 at epoch 2 and could not rise higher, so early stopping ended training at epoch 4. Epoch 2 is the saved checkpoint.*

**ResNet-50 + BiLSTM**

| Epoch | Train loss | Val loss | Val acc | Val AUC |
|---:|---:|---:|---:|---:|
| 1 | 0.2523 | 0.0879 | 0.9653 | 0.9976 |
| 2 | 0.0425 | 0.0500 | 0.9842 | 0.9987 |
| 3 | 0.0238 | 0.0354 | 0.9882 | 0.9994 |
| 4 | 0.0129 | 0.0438 | 0.9880 | 0.9994 |
| 5 | 0.0074 | 0.0646 | 0.9858 | 0.9995 |
| 6 | 0.0060 | 0.0260 | 0.9940 | 0.9997 |
| 7 | 0.0042 | 0.0384 | 0.9908 | 0.9997 |
| **8** | 0.0022 | 0.0327 | 0.9932 | **0.9998** |
| 9 | 0.0016 | 0.0319 | 0.9932 | 0.9998 |
| 10 | 0.0009 | 0.0325 | 0.9932 | 0.9998 |

**UnivFD**

| Epoch | Train loss | Val loss | Val acc | Val AUC |
|---:|---:|---:|---:|---:|
| 1 | 0.1747 | 0.1011 | 0.9605 | 0.9936 |
| 2 | 0.1040 | 0.0874 | 0.9653 | 0.9953 |
| 3 | 0.0900 | 0.0825 | 0.9680 | 0.9957 |
| 4 | 0.0775 | 0.0727 | 0.9738 | 0.9964 |
| **5** | 0.0637 | 0.0682 | 0.9768 | **0.9968** |

</details>

**What the curves show**

- **CLIP + LoRA** learns quickly. Train and validation loss fall together, with no sign of over-fitting.
- **ResNet-50 + BiLSTM** over-fits the training generator: train loss falls to 0.001, but validation loss stays at 0.03–0.06.
- **UnivFD** is still improving slowly at epoch 5, which is the expected behavior of a small head on frozen features.

## 7. Test results

Each test set has 1,000 real and 1,000 fake images. Fake is the positive class. The 95% confidence intervals come from 1,000 bootstrap resamples, with real and fake images resampled separately.

### 7.1 Overview

| Detector | Test set | ROC-AUC [95% CI] | Avg. precision | F1 [95% CI] | Accuracy |
|---|---|---|---:|---|---:|
| CLIP ViT-L/14 + LoRA | sd14 (seen) | 1.0000 [1.0000, 1.0000] | 1.0000 | 0.9970 [0.9945, 0.9990] | 0.9970 |
| | sd15_lora (unseen) | **0.9963** [0.9941, 0.9982] | 0.9963 | **0.9235** [0.9105, 0.9369] | 0.9285 |
| ResNet-50 + BiLSTM | sd14 (seen) | 0.9998 [0.9994, 1.0000] | 0.9997 | 0.9950 [0.9915, 0.9975] | 0.9950 |
| | sd15_lora (unseen) | 0.9524 [0.9438, 0.9607] | 0.9627 | 0.8430 [0.8244, 0.8619] | 0.8635 |
| UnivFD | sd14 (seen) | 0.9960 [0.9944, 0.9974] | 0.9960 | 0.9681 [0.9596, 0.9755] | 0.9680 |
| | sd15_lora (unseen) | 0.8486 [0.8318, 0.8649] | 0.8507 | 0.5277 [0.4945, 0.5591] | 0.6680 |

### 7.2 Where the errors come from

| Detector | Test set | Reals correct (TN) | Reals flagged fake (FP) | Fakes missed (FN) | Fakes caught (TP) | Recall (fake) | Specificity (real) |
|---|---|---:|---:|---:|---:|---:|---:|
| CLIP + LoRA | sd14 | 994 | 6 | 0 | 1,000 | 1.000 | 0.994 |
| | sd15_lora | 994 | 6 | **137** | 863 | 0.863 | 0.994 |
| ResNet + BiLSTM | sd14 | 994 | 6 | 4 | 996 | 0.996 | 0.994 |
| | sd15_lora | 994 | 6 | **267** | 733 | 0.733 | 0.994 |
| UnivFD | sd14 | 965 | 35 | 29 | 971 | 0.971 | 0.965 |
| | sd15_lora | 965 | 35 | **629** | 371 | 0.371 | 0.965 |

Both test sets share the same real images, so specificity does not change. **The whole drop on the unseen generator comes from fakes being called real.**

### 7.3 Seen vs. unseen

| Detector | AUC drop | F1 drop | Fakes missed |
|---|---:|---:|---|
| CLIP ViT-L/14 + LoRA | −0.004 | 0.997 → 0.924 | 0 → 137 |
| ResNet-50 + BiLSTM | −0.047 | 0.995 → 0.843 | 4 → 267 |
| UnivFD | −0.147 | 0.968 → 0.528 | 29 → 629 |

## 8. Choosing the best detector

The best detector is chosen on the **selection set** (Section 2.2), **never on the test set**, so the test scores in Section 7 stay unbiased. The highest selection AUC wins, and ties are broken by accuracy.

| Rank | Detector | Selection loss | Selection accuracy | Selection AUC |
|---:|---|---:|---:|---:|
| 1 | **CLIP ViT-L/14 + LoRA** | 0.2462 | 0.9280 | **0.9972** |
| 2 | ResNet-50 + BiLSTM | 1.5411 | 0.8495 | 0.9608 |
| 3 | UnivFD | 1.7068 | 0.6575 | 0.8543 |

The selection set ranks the detectors in the same order as the test set, so the choice was not tuned to the test data. **CLIP ViT-L/14 + LoRA** is saved as the best detector (`results/best_detector.json`).

## 9. Inference on new images

As a small real-world check, the best detector classified 5 hand-picked images placed in `data/inference/`. Every image first went through the same standardize-and-debias step as the training data. The true label is read from the file name.

| Image | True | P(fake) | Prediction | Correct |
|---|---|---:|---|:---:|
| `Eiffel_tower_real.jpg` | real | 0.9970 | fake | ✗ |
| `Margaret Bourke-White.jpg` | real | 0.0001 | real | ✓ |
| `PC_rack_fake.png` | fake | 0.9372 | fake | ✓ |
| `computer_vision_class_fake.png` | fake | 0.0002 | real | ✗ |
| `fox_jumping_real.jpeg` | real | 0.0000 | real | ✓ |

**Accuracy: 3 of 5 (60%).** Both errors are confident ones (P(fake) close to 0 or 1). Images from the internet come from unknown cameras, editing tools and generators, far from the SD V1.4 training data. Five images are too few to draw conclusions, but they show that generalizing outside the lab is still the open problem.

## 10. Discussion

**H1: supported.** *The ViT detector with LoRA outperforms ResNet-50 and the linear probe on unseen generators.* CLIP + LoRA has the highest unseen AUC (0.9963), and its 95% CI does not overlap with those of ResNet-50 + BiLSTM or UnivFD.

**RQ1: Can a discriminative model reliably detect generated images?** Yes, on the generator it was trained on: all three detectors reach AUC ≥ 0.996 and F1 ≥ 0.968. But this test cannot tell them apart. Only the unseen generator does.

**RQ2: Can a fine-tuned generator fool the detector?** Partly. Our SD 1.5 + LoRA images got past UnivFD **63%** of the time, ResNet-50 + BiLSTM 27% of the time and CLIP + LoRA 14% of the time.

**Why the detectors behave differently**

- **CLIP + LoRA:** the low-rank adapters let the attention layers pick up generation artifacts while the large pretrained representation stays intact. This is enough flexibility to learn the task without memorizing one generator.
- **ResNet-50 + BiLSTM:** every weight is trained, so the network fits SD V1.4 very closely (train loss 0.001 vs. val loss 0.03–0.06). It transfers worse to a new generator.
- **UnivFD:** frozen general-purpose features with a small head have too little capacity to pick up the subtle traces of SD 1.5 + LoRA.

**Calibration vs. ranking.** For CLIP + LoRA, AUC barely moves (−0.004) but F1 drops by 0.07. The detector still **ranks** fakes above reals, but many unseen fakes fall just below the 0.5 threshold. A threshold tuned on the selection set would likely recover many of the 137 missed fakes, without retraining.

**Limitation.** SD 1.5 shares its VAE and UNet design with SD V1.4, so this is a shift *within* one model family. A different architecture (for example a GAN) would be a harder test of generalization.

## 11. Output files

| Path | Content |
|---|---|
| `models/finetuned/{clip_lora,resnet_lstm,clip_univfd}.pt` | Best checkpoint of each detector |
| `results/history_{detector}.csv` | Per-epoch training history |
| `results/detector_test_{detector}.csv` | Loss, accuracy and AUC per test set |
| `results/detector_predictions_{detector}.csv` | Per-image P(fake) on every test set |
| `results/detector_select.csv` | Scores on the selection set |
| `results/detector_metrics.csv` | Full metric table with bootstrap CIs |
| `results/best_detector.json` | Name of the chosen detector and the ranking |
| `results/figures/detector_*.png` | Training curves, ROC curves, confusion matrices, score distributions, AUC bar chart |

## 12. Reproducing

1. Run `main.ipynb` sections 1–9 first. The detectors need the formatted splits (`data/formatted/metadata/det_*.csv` and the images in `data/formatted/detector/`) and the generated images of the best generator.
2. Run section 10 of `main.ipynb`, or the standalone [`notebooks/detector_finetune.ipynb`](../notebooks/detector_finetune.ipynb) from the repository root.
3. To classify your own images, put them in `data/inference/` and run section 10.5.

> **Note:** the numbers on this page come from `main.ipynb` section 10. The standalone notebook follows the same pipeline but still uses the earlier detector heads and epoch limits, and it has no selection set. Its results will therefore differ slightly.
