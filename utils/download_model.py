"""
download_models.py - Download every pretrained model the project needs into ./models

  models/stable-diffusion-v1-5/      generator (LoRA fine-tuning, base SD 1.5 comparison)  ~5 GB
  models/clip-vit-large-patch14/     detector backbone, UnivFD baseline, CLIP score         ~1.7 GB
  models/resnet50/                   ResNet-50 baseline (ImageNet weights)                 ~0.1 GB
  models/torch/hub/checkpoints/      Inception-v3 weights used by FID / KID (torchmetrics) ~0.1 GB
  models/biggan/  (optional)         BigGAN-deep-256, only if you generate BigGAN yourself ~0.2 GB

Requirements:
    pip install huggingface_hub torch torchvision "torchmetrics[image]" transformers
    pip install pytorch-pretrained-biggan          # only for --with-biggan

Usage:
    python download_models.py
    python download_models.py --with-biggan

IMPORTANT for your notebooks: set TORCH_HOME *before* importing torch so the cached
ResNet-50 / Inception weights are found instead of downloaded again:
    import os; os.environ["TORCH_HOME"] = "./models/torch"
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

import torch
from torchvision.models import resnet50, ResNet50_Weights

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

from pytorch_pretrained_biggan import BigGAN



ap = argparse.ArgumentParser(description="Download pretrained models into ./models")
ap.add_argument("--models-dir", default="./models/pretrained", type=Path)
ap.add_argument("--with-biggan", action="store_true", help="also download BigGAN-deep-256")
args = ap.parse_args()

MODELS = args.models_dir.resolve()
MODELS.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(MODELS / "torch")          # must be set before importing torch
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"   # official mirror (runwayml repo was removed)
CLIP_REPO = "openai/clip-vit-large-patch14"


def folder_size_gb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e9


def hf_download(repo_id: str, local_dir: Path, allow_patterns: list[str]) -> None:
    print(f"[hf] {repo_id} -> {local_dir}")
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(local_dir), allow_patterns=allow_patterns)
    except (GatedRepoError, HfHubHTTPError) as e:
        sys.exit(f"[hf] could not download {repo_id}: {e}\n"
                 "If it says 401/403: run `huggingface-cli login` and accept the model licence on its "
                 "Hugging Face page, then run this script again.")


# Stable Diffusion 1.5
def get_sd15() -> None:
    out = MODELS / "stable-diffusion-v1-5"
    # diffusers format, fp32 safetensors only (skips the 4-8 GB .ckpt files and the safety checker)
    hf_download(SD15_REPO, out, [
        "model_index.json",
        "scheduler/*",
        "tokenizer/*",
        "feature_extractor/*",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    ])
    for f in ("unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
              "text_encoder/model.safetensors"):
        if not (out / f).exists():
            sys.exit(f"[sd15] missing {f} - the repo layout may have changed; check {SD15_REPO} on HF")
    print(f"[sd15] ok ({folder_size_gb(out):.1f} GB). Load with:\n"
          f"       StableDiffusionPipeline.from_pretrained('{out}', safety_checker=None, "
          "requires_safety_checker=False)")


# CLIP ViT-L/14
def get_clip() -> None:
    out = MODELS / "clip-vit-large-patch14"
    hf_download(CLIP_REPO, out, ["*.json", "*.txt", "model.safetensors"])
    if not (out / "model.safetensors").exists(): # fall back to the .bin weights
        hf_download(CLIP_REPO, out, ["pytorch_model.bin"])
    print(f"[clip] ok ({folder_size_gb(out):.1f} GB). Load with CLIPModel.from_pretrained('{out}'); "
          f"for CLIP score: CLIPScore(model_name_or_path='{out}')")


# ResNet-50
def get_resnet50() -> None:
    out = MODELS / "resnet50"
    out.mkdir(parents=True, exist_ok=True)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)       # cached under models/torch/hub
    torch.save(model.state_dict(), out / "resnet50_imagenet1k_v2.pth")
    print(f"[resnet50] ok -> {out / 'resnet50_imagenet1k_v2.pth'}")


# Inception for FID/KID
def get_inception() -> None:
    FrechetInceptionDistance(feature=2048)                       # first use downloads the weights
    KernelInceptionDistance(subset_size=50)
    print(f"[inception] ok -> {MODELS / 'torch' / 'hub' / 'checkpoints'}")


# BigGAN (optional)
def get_biggan() -> None:
    out = MODELS / "biggan"
    try:
        BigGAN.from_pretrained("biggan-deep-256", cache_dir=str(out))
        print(f"[biggan] ok -> {out}")
    except Exception as e:                                        # legacy S3 host may be unavailable
        print(f"[biggan] download failed ({e}).\n"
              "         Fallback: use GenImage's BigGAN images (biggan/val/ai) instead of generating them.")


if __name__ == "__main__":
    print(f"Models folder: {MODELS}")
    get_sd15()
    get_clip()
    get_resnet50()
    get_inception()
    if args.with_biggan:
        get_biggan()
    print("\nAll done. In every notebook, before `import torch`:\n"
          f'    import os; os.environ["TORCH_HOME"] = "{MODELS / "torch"}"')