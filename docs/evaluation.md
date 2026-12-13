# Model Evaluation

> **Notebook:** [`notebooks/evaluation.ipynb`](../notebooks/evaluation.ipynb) · **Full run with outputs:** [`main.ipynb`](../main.ipynb), sections 9.3 and 10.4
> **Owner:** Brigitta Nathania Lauren

This stage measures both sides of the project. For the **generators**, it asks how close their images are to real Imagenette photos and how well they follow their prompt. For the **detectors**, it asks how well they separate real from fake, first on the generator they were trained on (SD V1.4) and then on a generator they have never seen (our SD 1.5 + LoRA).

The evaluation trains nothing. It reads the images, checkpoints and predictions written by the other stages. Every number on this page comes from the full run in `main.ipynb`.

---

## Contents

1. [Summary](#1-summary)
2. [Inputs](#2-inputs)
3. [Generator metrics](#3-generator-metrics)
4. [Generator results](#4-generator-results)
5. [Choosing the best generator](#5-choosing-the-best-generator)
6. [Detector metrics](#6-detector-metrics)
7. [Detector results](#7-detector-results)
8. [Choosing the best detector](#8-choosing-the-best-detector)
9. [Discussion](#9-discussion)
10. [Output files](#10-output-files)
11. [Reproducing](#11-reproducing)

---

## 1. Summary

| | |
|---|---|
| **Generators evaluated** | SD 1.5 and BigGAN-deep-256, each base and + LoRA |
| **Generator metrics** | FID, KID (realism), CLIP Score (prompt following), against a real-vs-real floor |
| **Best generator** | **SD 1.5 + LoRA**: FID 40.68 vs. 55.42 for SD 1.5 base (same seeds) |
| **Detectors evaluated** | CLIP ViT-L/14 + LoRA · ResNet-50 + BiLSTM · UnivFD |
| **Detector metrics** | ROC-AUC (main), average precision, precision, recall, specificity, F1, bootstrap 95% CI |
| **Best detector** | **CLIP ViT-L/14 + LoRA**: AUC 0.9963 on the unseen generator |

**Key result:** LoRA makes SD 1.5 clearly more realistic but makes BigGAN less realistic. Every detector loses performance on SD 1.5 + LoRA, and CLIP + LoRA loses the least.

## 2. Inputs

All paths are relative to the repository root.

| Input | Used for | Written by |
|---|---|---|
| `data/formatted/generated/<generator>/` or `data/formatted/metadata/generated_<generator>.csv` | Generated images of `sd15_base`, `sd15_lora`, `biggan_base`, `biggan_lora` | `main.ipynb` 9.1 / 9.2 |
| `outputs/baseline_png`, `outputs/generated_png`, `outputs/metadata.csv` | Fallback for the SD 1.5 base / LoRA images | `generator_diffusion_lora.ipynb` |
| `data/formatted/metadata/gen_val.csv` or `data/raw/imagenette2/val` | Real reference for FID / KID (3,925 images, never used for training) | `main.ipynb` 4.1 |
| `data/formatted/metadata/det_test.csv` + `data/formatted/detector/` | Real and SD V1.4 test images | `main.ipynb` 4.2 / 5 |
| `models/finetuned/{clip_lora,resnet_lstm,clip_univfd}.pt` | Detector checkpoints | `main.ipynb` 10 |
| `results/history_*.csv`, `results/generator_metrics.csv`, `results/detector_test_*.csv` | Training curves and cross-check with `main.ipynb` | `main.ipynb` |

If an input is missing, the notebook skips the stage that needs it and the preflight cell says which one.

## 3. Generator metrics

Every image (real or generated) is resized and center-cropped to **256 × 256** before it is measured.

| Metric | What it measures | Better |
|---|---|---|
| **FID** | Fréchet distance between the Inception-v3 features (2048-d) of the generated and the real images. It captures quality and diversity together, but grows when fewer images are used. | Lower |
| **KID** | Unbiased MMD² with a polynomial kernel on the same features, averaged over 100 subsets of 100 images. Fairer when sets differ in size. | Lower |
| **CLIP Score** | 100 · max(cos(image, prompt), 0) with CLIP ViT-L/14. How well an image matches its prompt, e.g. *"a photo of a tench fish"*. | Higher |

The Inception network is the one inside `torchmetrics.FrechetInceptionDistance`, so FID matches torchmetrics and `main.ipynb`.

Two controls make the numbers interpretable:

- **Real floor:** one half of the real images against the other half. This is the best FID / KID any generator can reach in this setup.
- **Same seeds:** base and LoRA are compared with the same prompts, the same seeds and the same number of images (1,000), so the difference comes from LoRA alone.

## 4. Generator results

### 4.1 Same prompts and seeds

| Model (1,000 images) | FID ↓ | KID ↓ | CLIP Score ↑ |
|---|---:|---:|---:|
| real (half vs. half): floor | 20.93 | 0.00004 | 25.22 |
| SD 1.5 base | 55.42 | 0.00557 | 26.39 |
| **SD 1.5 + LoRA** | **40.68** | **0.00528** | 27.27 |
| BigGAN base | 56.94 | 0.00715 | 26.80 |
| BigGAN + LoRA | 63.80 | 0.00871 | **27.67** |

### 4.2 Full generated sets (2,000 images)

| Model | FID ↓ | KID ↓ | CLIP Score ↑ |
|---|---:|---:|---:|
| **SD 1.5 + LoRA** | **32.62** | **0.00544** | 27.22 |
| BigGAN + LoRA | 58.53 | 0.00930 | **27.67** |

FID on 2,000 images is lower than on 1,000 images for the same model, so only rows with the same N are compared.

### 4.3 What the results show

- **LoRA helps SD 1.5.** FID drops from 55.42 to 40.68 (−27%), CLIP Score rises from 26.39 to 27.27, and per-class KID improves in all 10 classes. The overall KID barely moves (0.00557 → 0.00528), which is inside its standard deviation.
- **LoRA hurts BigGAN's realism.** FID rises from 56.94 to 63.80 and KID from 0.00715 to 0.00871, while CLIP Score rises from 26.80 to 27.67. The images follow the class more clearly but look less like Imagenette. The parachute class collapsed (KID 0.022 → 0.154).
- **Distance to the floor.** The best generator is still about 20 FID points above the real floor (40.68 vs. 20.93), so its images are still statistically distinguishable from real photos.
- **CLIP Score of real photos is the lowest (25.22).** Real Imagenette photos are cluttered, while generated images show one centered object that matches *"a photo of a X"*. CLIP Score measures prompt following, not realism.

## 5. Choosing the best generator

Each candidate (`sd15_lora`, `biggan_lora`) is ranked on FID, KID (lower is better) and CLIP Score (higher is better). The lowest mean rank wins.

| Rank | Generator | FID | KID | CLIP Score | Mean rank |
|---:|---|---:|---:|---:|---:|
| 1 | **SD 1.5 + LoRA** | 32.62 | 0.00544 | 27.22 | **1.33** |
| 2 | BigGAN + LoRA | 58.53 | 0.00930 | 27.67 | 1.67 |

The detectors play no part in this choice. **SD 1.5 + LoRA** becomes the unseen-generator test set of the detectors.

## 6. Detector metrics

Fake is the positive class (1), real is 0, and an image is called fake when P(fake) > 0.5.

| Metric | Question it answers |
|---|---|
| **ROC-AUC** (main) | How likely is a random fake to get a higher score than a random real? It does not depend on the 0.5 threshold. |
| Average precision | Area under the precision–recall curve |
| Precision | Of the images called fake, how many are fake? |
| Recall | Of the fake images, how many are caught? |
| Specificity | Of the real images, how many are called real? |
| F1, balanced accuracy, accuracy | Summaries of the above |
| **95% CI** | 1,000 bootstrap resamples (real and fake resampled separately) of AUC and F1. Non-overlapping intervals mean a real difference. |

## 7. Detector results

Each test set has 1,000 real and 1,000 fake images. Both share the same real images, so any change between them comes from the fake images alone.

### 7.1 Overview

| Detector | AUC sd14 (seen) | AUC sd15_lora (unseen) [95% CI] | F1 sd14 → sd15_lora | Recall sd15_lora | Specificity |
|---|---:|---|---|---:|---:|
| **CLIP ViT-L/14 + LoRA** | 1.0000 | **0.9963** [0.9941, 0.9982] | 0.997 → 0.924 | 0.863 | 0.994 |
| ResNet-50 + BiLSTM | 0.9998 | 0.9524 [0.9438, 0.9607] | 0.995 → 0.843 | 0.733 | 0.994 |
| UnivFD | 0.9960 | 0.8486 [0.8318, 0.8649] | 0.968 → 0.528 | 0.371 | 0.965 |

### 7.2 Where the errors come from (sd15_lora)

| Detector | TN | FP | FN (fakes missed) | TP |
|---|---:|---:|---:|---:|
| CLIP ViT-L/14 + LoRA | 994 | 6 | **137** | 863 |
| ResNet-50 + BiLSTM | 994 | 6 | **267** | 733 |
| UnivFD | 965 | 35 | **629** | 371 |

Specificity is the same on both test sets. **The whole drop comes from fakes being called real.**

The full table, including precision, average precision, balanced accuracy and the sd14 confusion matrices, is in `main.ipynb` section 10.4 and in [`docs/detector_finetune.md`](detector_finetune.md), section 7.

## 8. Choosing the best detector

The best detector is chosen on the **selection set** (`det_val` reals + 1,000 held-out SD 1.5 + LoRA fakes that are not in the test set), never on the test set.

| Rank | Detector | Selection accuracy | Selection AUC |
|---:|---|---:|---:|
| 1 | **CLIP ViT-L/14 + LoRA** | 0.9280 | **0.9972** |
| 2 | ResNet-50 + BiLSTM | 0.8495 | 0.9608 |
| 3 | UnivFD | 0.6575 | 0.8543 |

The selection set ranks the detectors in the same order as the test set.

## 9. Discussion

**H1: supported.** CLIP + LoRA keeps the highest AUC on the unseen generator (0.9963), and its 95% CI does not overlap with those of ResNet-50 + BiLSTM or UnivFD.

**RQ1: seen vs. unseen.** On SD V1.4 all detectors are near-perfect (AUC ≥ 0.996), so the seen generator cannot tell them apart. Only the unseen generator separates them.

**RQ2: how well our generator fools the detectors.** SD 1.5 + LoRA images got past UnivFD 63% of the time, ResNet-50 + BiLSTM 27% and CLIP + LoRA 14%.

**AUC vs. F1.** For CLIP + LoRA, AUC barely moves (−0.004) but F1 drops by 0.07. It still ranks fakes above reals, but many unseen fakes fall just below the 0.5 threshold. A threshold tuned on the selection set would likely recover many of them.

**Limitations**

- Only one unseen generator was tested for the detectors, and SD 1.5 shares its design with SD V1.4. The planned cross-generator matrix (ADM, Midjourney, BigGAN from GenImage) and the JPEG / blur robustness test were not run, so H2 and H3 are not tested.
- The threshold is fixed at 0.5.
- FID depends on sample size, so only rows with the same N are compared.

## 10. Output files

The standalone notebook writes to `results/evaluation/`:

| Path | Content |
|---|---|
| `generator_metrics.csv`, `generator_per_class.csv` | FID, KID, CLIP Score per generator and per class |
| `detector_predictions.csv`, `detector_metrics.csv` | P(fake) per image; metrics with CIs per detector and test set |
| `evaluation_summary.json` | All metrics, library versions and the device used |
| `figures/*.png` | Metric bar charts, per-class plots, sample grid, training curves, ROC curves, confusion matrices, score distributions |
| `cache/` | Inception features, CLIP Scores and predictions (safe to delete) |

`main.ipynb` writes the same tables to `results/` (`generator_metrics.csv`, `best_generator.json`, `detector_metrics.csv`, `best_detector.json`, `evaluation_summary.json`).

## 11. Reproducing

1. Run `main.ipynb` up to section 10 first, or have its outputs (generated images, `det_test.csv`, detector checkpoints) in place.
2. **Google Colab:** put the project folder in Drive at `MyDrive/UAS COMPUTER VISION/Generate-to-detect` (or change `PROJECT_ROOT`), choose a T4 GPU and run all. Only missing packages are installed, and images are copied once from Drive to local disk.
3. **Local (Windows / Mac / Linux):** run [`notebooks/evaluation.ipynb`](../notebooks/evaluation.ipynb) from `notebooks/` or the repository root. `NUM_WORKERS` is 0 on Windows and Mac, and Mac uses MPS with the FID statistics computed on the CPU. CSV paths written on another laptop (e.g. `C:\Users\...\data\...`) are re-rooted automatically.
4. Expensive steps are cached in `results/evaluation/cache`, so a second run only reads the cache.

> **Note:** the standalone notebook has been tested end to end on CPU with small test fixtures. It has not yet been run on a Colab GPU or on Apple MPS.
