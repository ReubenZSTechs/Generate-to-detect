<div align="center">

# Generate-to-Detect

**Can an AI detector still catch fake images made by a generator it has never seen?**

*Fine-tuning a diffusion model to stress-test Vision-Transformer-based AI-image detectors*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-transformers%20%7C%20diffusers%20%7C%20peft-FFD21E)
![License](https://img.shields.io/badge/License-MIT-green)

*CDS4111 Computer Vision: course project*

</div>

---

## Contents

- [The idea in plain words](#the-idea-in-plain-words)
- [Why this matters](#why-this-matters)
- [How the project works](#how-the-project-works)
- [What we found](#what-we-found)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Running the project](#running-the-project)
- [Glossary](#glossary)
- [Team](#team)
- [License](#license)

---

## The idea in plain words

Think of a bank teller trained to spot counterfeit notes. They have seen thousands of fakes from **one** counterfeiting press, and they catch those almost every time. But what happens when somebody builds a **new** press, one the teller has never seen?

AI-generated images work the same way. Most "AI image detectors" are trained and tested on pictures from well-known public generators. But anyone can take a public generator and **fine-tune** it, nudging it with a few thousand photos until it becomes a slightly different, new generator. A detector that looks perfect on paper may be much weaker against that new source.

This project tests that weakness directly:

1. **We build new generators.** We fine-tune two image generators (Stable Diffusion 1.5 and BigGAN) on real photos, so they produce images no detector has seen before.
2. **We build detectors.** We train three different AI-image detectors on one public set of real and fake images.
3. **We pit them against each other.** We check how well each detector still catches fakes from our new generator.

## Why this matters

- **Trust in images.** Fake photos spread misinformation. Detectors are only useful if they work on generators they have never seen.
- **Honest testing.** A detector that scores 99.9% on familiar fakes can still miss many fakes from an unfamiliar source. Measuring that gap tells us how far a detector can really be trusted.
- **Fair comparison.** Real photos are usually JPEGs of many sizes, while AI images are often PNGs of a fixed size. A lazy detector can "cheat" by learning the file format instead of the picture. We remove that shortcut by giving every image the same size and the same JPEG format, so the detectors have to judge the picture itself.

## How the project works

```mermaid
flowchart LR
    A["Real photos<br/>(Imagenette)"] --> B["Fine-tune generators<br/>SD 1.5 + LoRA, BigGAN + LoRA"]
    B --> C["Pick the most realistic<br/>generator"]
    D["Public real & fake images<br/>(GenImage, SD V1.4)"] --> E["Train 3 detectors"]
    C --> F{"Test: can the detectors<br/>catch the new fakes?"}
    E --> F
    F --> G["Compare & choose<br/>the best detector"]
```

| Stage | What happens | Data used |
|---|---|---|
| **1. Prepare the data** | Explore the datasets, split them, and give every image the same size and JPEG format | Imagenette (10 everyday categories), GenImage SD V1.4 |
| **2. Make new generators** | Fine-tune Stable Diffusion 1.5 and BigGAN with LoRA, then score how realistic their images are | 3,000 Imagenette photos |
| **3. Train detectors** | Train three detectors to tell real images from fake ones | 36,000 training images (half real, half fake) |
| **4. Stress-test** | Test the detectors on familiar fakes (SD V1.4) and on fakes from our new generator | 2,000 images per test set |

The three detectors range from heavy to light:

| Detector | In plain words |
|---|---|
| **CLIP ViT-L/14 + LoRA** *(our main model)* | A large pretrained vision model. We change only a small set of extra weights (LoRA, about 0.7% of the model), so it learns the new task and keeps what it already knows. |
| **ResNet-50 + BiLSTM** | A classic image network that reads the picture as a grid of 49 patches, plus a sequence model that reads the patches in order. Every weight is retrained. |
| **UnivFD (CLIP linear probe)** | A well-known baseline. The same large vision model is fully frozen, and only a small classifier on top is trained. |

## What we found

### Generators: fine-tuning made Stable Diffusion more realistic

FID measures how far generated images are from real photos (**lower is better**).

| Generator | FID ↓ | What it means |
|---|---|---|
| Real photos vs. real photos (the best score possible) | 20.93 | The floor |
| **Stable Diffusion 1.5 + LoRA (ours)** | **40.68** | Most realistic. Chosen as the "new, unseen" generator |
| Stable Diffusion 1.5 (original) | 55.42 | Fine-tuning made it **27% more realistic** |
| BigGAN (original) | 56.94 | |
| BigGAN + LoRA | 63.80 | Fine-tuning made BigGAN *less* realistic |

### Detectors: all are near-perfect on familiar fakes, but they differ on new ones

Each test set has 1,000 real and 1,000 fake images.

| Detector | Score on familiar fakes (AUC) | Score on **new** fakes (AUC) | New fakes missed (of 1,000) |
|---|---|---|---|
| **CLIP ViT-L/14 + LoRA** | 1.000 | **0.996** | **137** |
| ResNet-50 + BiLSTM | 1.000 | 0.952 | 267 |
| UnivFD (CLIP linear probe) | 0.996 | 0.849 | 629 |

> **AUC** runs from 0.5 (guessing) to 1.0 (perfect). See the [Glossary](#glossary).

### The takeaways

1. **Familiar fakes say little.** On fakes from the generator they were trained on, all three detectors score almost perfectly. Only the new generator shows which detector is really better.
2. **Our main detector held up best.** CLIP + LoRA barely lost any ranking ability (AUC 1.000 → 0.996). It missed 137 of 1,000 new fakes, against 267 for ResNet and 629 for UnivFD.
3. **The failures all go in one direction.** The detectors almost never mistake a real photo for a fake. Their mistakes are fakes that pass as real. Our fine-tuned generator fooled the UnivFD baseline **63% of the time**.
4. **Light fine-tuning beats both extremes.** Retraining every weight (ResNet) over-fits to the training generator. Training only a small classifier on a frozen model (UnivFD) is too limited. Adjusting a small part of a large model (LoRA) worked best.

Our hypothesis **H1** was supported: *the ViT detector with LoRA outperforms ResNet-50 and the linear probe on unseen generators.*

## Limitations

- **The "new" generator is a close relative.** Stable Diffusion 1.5 shares most of its design with the SD V1.4 used for training. So this tests a shift *within* one model family. A completely different kind of generator would be a harder test.
- **Ten object categories.** The generators were fine-tuned only on Imagenette's 10 classes (dogs, churches, golf balls and so on), not on every kind of photo.
- **A fixed decision threshold.** Every image with a fake probability above 50% is called fake. A threshold tuned for new generators would likely catch many of the missed fakes.
- **A small real-world check.** On 5 hand-picked images from the internet, the best detector was right on 3. This is too few to draw conclusions, but it shows that detection outside the lab is still hard.

## Documentation

Each stage has its own write-up in [`docs/`](docs/), matching the notebooks in [`notebooks/`](notebooks/):

| Stage | Notebook | Documentation |
|---|---|---|
| Data exploration & preprocessing | [`preprocess.ipynb`](notebooks/preprocess.ipynb) | [`docs/preprocess.md`](docs/preprocess.md) |
| Generator fine-tuning | [`generator_diffusion_lora.ipynb`](notebooks/generator_diffusion_lora.ipynb) | [`docs/generator_diffusion_lora.md`](docs/generator_diffusion_lora.md) |
| Detector training | [`detector_finetune.ipynb`](notebooks/detector_finetune.ipynb) | [`docs/detector_finetune.md`](docs/detector_finetune.md) |
| Evaluation | [`evaluation.ipynb`](notebooks/evaluation.ipynb) | [`docs/evaluation.md`](docs/evaluation.md) |

The full, end-to-end run with every output is in [`main.ipynb`](main.ipynb).

## Repository layout

```
Generate-to-detect/
├── main.ipynb                 # The complete project, run end to end (with outputs)
├── notebooks/                 # Each stage as a standalone notebook
│   ├── preprocess.ipynb
│   ├── generator_diffusion_lora.ipynb
│   ├── detector_finetune.ipynb
│   └── evaluation.ipynb
├── docs/                      # Written documentation, one file per notebook
├── utils/
│   ├── download_data.py       # Downloads Imagenette and GenImage SD V1.4
│   └── download_model.py      # Downloads SD 1.5, CLIP, ResNet-50, BigGAN, Inception
├── LICENSE
└── README.md
```

These folders are created when the project runs (they are not stored in the repository):

| Folder | Content |
|---|---|
| `data/raw` | Imagenette and GenImage SD V1.4 as downloaded |
| `data/formatted` | Split metadata (CSV), standardized images and generated images |
| `models/pretrained` | SD 1.5, CLIP ViT-L/14, ResNet-50, BigGAN-deep-256, Inception |
| `models/finetuned` | Our LoRA adapters and detector checkpoints |
| `results` | Training histories, test metrics and figures |

## Running the project

> This section is for readers who want to reproduce the results. It needs a CUDA GPU (training used bfloat16 mixed precision) and a lot of disk space for GenImage.

**1. Install the dependencies** (Python 3.11):

```bash
pip install torch torchvision transformers diffusers peft "torchmetrics[image]" scikit-learn pandas numpy matplotlib seaborn pillow tqdm huggingface_hub gdown requests pytorch-pretrained-biggan
```

**2. Download the datasets.** GenImage is hosted on Google Drive: open the official folder, go into the **Stable Diffusion V1.4** sub-folder and copy its URL (see the notes at the top of `utils/download_data.py`).

```bash
python utils/download_data.py --genimage-url "<URL of the Stable Diffusion V1.4 Drive folder>"
```

**3. Download the pretrained models.** Stable Diffusion 1.5 may need `huggingface-cli login` first.

```bash
python utils/download_model.py --with-biggan
```

**4. Run [`main.ipynb`](main.ipynb) from the repository root**, top to bottom. To try the detectors on your own pictures, put them in `data/inference/` and run the inference section (10.5).

## Glossary

| Term | Meaning |
|---|---|
| **Generator** | An AI model that creates images, for example from a text prompt. |
| **Detector** | An AI model that decides whether an image is real or AI-generated. |
| **Fine-tuning** | Further training of an existing model on new data, to specialize it. |
| **LoRA** | A cheap fine-tuning method that trains a small set of extra weights and leaves the original model untouched. |
| **Seen / unseen generator** | Whether the detector saw images from that generator during training. |
| **AUC** | How well a detector ranks fakes above real images, from 0.5 (guessing) to 1.0 (perfect). |
| **F1 score** | One number that balances fakes caught against false alarms (1.0 is perfect). |
| **FID / KID** | How statistically close generated images are to real photos (lower is more realistic). |
| **CLIP score** | How well an image matches its text prompt (higher is better). |

## Team

| Member | Responsibility |
|---|---|
| Brigitta Nathania Lauren | Model evaluation |
| Chrisustomus Boimau | Generative model training |
| Reuben Zachary Susanto | Discriminative model training |
| Verril Savero Nathanael | Dataset processing |

*All members contributed equally.*

**Datasets:** [Imagenette](https://github.com/fastai/imagenette) · [GenImage](https://github.com/GenImage-Dataset/GenImage) (Stable Diffusion V1.4 subset)
**Pretrained models:** [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) · ResNet-50 (torchvision) · BigGAN-deep-256
**Baseline:** UnivFD, Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023)

## License

Released under the [MIT License](LICENSE).
