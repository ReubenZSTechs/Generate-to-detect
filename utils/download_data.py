"""
  1. Imagenette (full-size, 10 ImageNet classes)  -> data/imagenette2/{train,val}/<synset>/*.JPEG
  2. GenImage, Stable Diffusion V1.4 subset       -> data/genimage/sd14/{train,val}/{ai,nature}/*

Requirements:
    pip install requests tqdm gdown

GenImage is only hosted on Google Drive / Baidu (no direct URL), so:
  * Open the official Drive folder:
        https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS
  * Open the "Stable Diffusion V1.4" sub-folder and copy ITS url from the browser.
  * Pass it with --genimage-url (do NOT pass the root folder: that is every generator, far too big).
  * The archives are split zips (.zip + .z01, .z02, ...) and need 7-Zip to extract:
        Windows: install 7-Zip (https://www.7-zip.org)    Linux: sudo apt install p7zip-full

If Google Drive blocks the download ("too many users have viewed or downloaded this file"),
download the parts in your browser, put them all in data/_downloads/genimage_sd14/,
and run again with --skip-genimage-download.

Usage:
    python download_data.py --genimage-url "https://drive.google.com/drive/folders/<SD14_FOLDER_ID>"
    python download_data.py --only imagenette
    python download_data.py --only genimage --skip-genimage-download      # parts already downloaded
    python download_data.py --genimage-url "..." --delete-archives       # free disk space afterwards
"""

import argparse
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
import gdown

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def download_file(url: str, dest: Path) -> Path:
    """Stream a file to disk with a progress bar; resumes if a partial file exists."""
    import requests
    from tqdm import tqdm

    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        if r.status_code == 416:                      # already complete
            return dest
        r.raise_for_status()
        resumed = r.status_code == 206
        total = int(r.headers.get("content-length", 0)) + (done if resumed else 0)
        mode = "ab" if resumed else "wb"
        with open(dest, mode) as f, tqdm(total=total, initial=done if resumed else 0,
                                         unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    return dest


def find_7z() -> str | None:
    for name in ("7z", "7za", "7zz"):
        exe = shutil.which(name)
        if exe:
            return exe
    for p in (Path(r"C:\Program Files\7-Zip\7z.exe"), Path(r"C:\Program Files (x86)\7-Zip\7z.exe")):
        if p.exists():
            return str(p)
    return None


# Imagenette
def get_imagenette(data_dir: Path, delete_archive: bool) -> None:
    target = data_dir / "imagenette2"
    if (target / "train").is_dir() and (target / "val").is_dir():
        print(f"[imagenette] already present at {target} - skipping")
    else:
        archive = download_file(IMAGENETTE_URL, data_dir / "_downloads" / "imagenette2.tgz")
        print(f"[imagenette] extracting {archive.name} ...")
        with tarfile.open(archive) as tar:
            kwargs = {"filter": "data"} if sys.version_info >= (3, 12) else {}
            tar.extractall(data_dir, **kwargs)              # archive contains a top folder imagenette2/
        if delete_archive:
            archive.unlink()

    for split in ("train", "val"):
        classes = sorted(d.name for d in (target / split).iterdir() if d.is_dir())
        print(f"[imagenette] {split}: {count_images(target / split):,} images in {len(classes)} classes")


# GenImage SD1.4
def download_genimage_parts(url: str, parts_dir: Path) -> None:
    parts_dir.mkdir(parents=True, exist_ok=True)
    print(f"[genimage] downloading Drive folder into {parts_dir} (several GB; this takes a while) ...")
    gdown.download_folder(url=url, output=str(parts_dir), quiet=False, remaining_ok=True)


def extract_genimage(parts_dir: Path, out_dir: Path) -> None:
    files = [p for p in parts_dir.rglob("*") if p.is_file()]
    if not files:
        sys.exit(f"[genimage] no archive files found in {parts_dir}")

    is_split = any(p.suffix.lower().startswith(".z") and p.suffix[2:].isdigit() for p in files) \
        or any(p.name.endswith(".001") for p in files)
    zips = sorted(p for p in files if p.suffix.lower() == ".zip")
    starts = zips or sorted(p for p in files if p.name.endswith(".001"))
    if not starts:
        sys.exit(f"[genimage] could not find a .zip or .001 archive in {parts_dir}: {[f.name for f in files]}")

    staging = out_dir.parent / "_extract_sd14"
    staging.mkdir(parents=True, exist_ok=True)
    seven = find_7z()

    for archive in starts:
        print(f"[genimage] extracting {archive.name} ...")
        if seven:
            subprocess.run([seven, "x", str(archive), f"-o{staging}", "-y"], check=True)
        elif not is_split:
            with zipfile.ZipFile(archive) as z:
                z.extractall(staging)
        else:
            sys.exit("[genimage] split archive detected but 7-Zip was not found.\n"
                     "  Windows: install 7-Zip from https://www.7-zip.org\n"
                     "  Linux:   sudo apt install p7zip-full\n"
                     "Then run again with --skip-genimage-download.")

    # Normalise layout: find the folder that holds train/ and val/, move them to data/genimage/sd14/
    roots = [d for d in staging.rglob("*") if d.is_dir() and (d / "train").is_dir() and (d / "val").is_dir()]
    if not roots:
        sys.exit(f"[genimage] extracted, but no folder with train/ and val/ found under {staging}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        if (out_dir / split).exists():
            shutil.rmtree(out_dir / split)
        shutil.move(str(roots[0] / split), str(out_dir / split))
    shutil.rmtree(staging, ignore_errors=True)


def get_genimage(data_dir: Path, url: str | None, skip_download: bool, delete_archives: bool) -> None:
    out_dir = data_dir / "genimage" / "sd14"
    parts_dir = data_dir / "_downloads" / "genimage_sd14"

    if (out_dir / "train" / "ai").is_dir() and (out_dir / "val" / "nature").is_dir():
        print(f"[genimage] already present at {out_dir} - skipping")
    else:
        if not skip_download:
            if not url:
                sys.exit("[genimage] pass --genimage-url with the Drive URL of the 'Stable Diffusion V1.4' "
                         "sub-folder (or use --skip-genimage-download if the parts are already in "
                         f"{parts_dir}).")
            download_genimage_parts(url, parts_dir)
        extract_genimage(parts_dir, out_dir)
        if delete_archives:
            shutil.rmtree(parts_dir, ignore_errors=True)

    for split in ("train", "val"):
        for kind in ("ai", "nature"):
            folder = out_dir / split / kind
            n = count_images(folder) if folder.is_dir() else 0
            print(f"[genimage] {split}/{kind:<6}: {n:,} images")
            


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download Imagenette and GenImage SD V1.4 into ./data")
    ap.add_argument("--data-dir", default="./data/raw", type=Path)
    ap.add_argument("--only", choices=["imagenette", "genimage"], help="download just one dataset")
    ap.add_argument("--genimage-url", help="Google Drive URL of the GenImage 'Stable Diffusion V1.4' folder")
    ap.add_argument("--skip-genimage-download", action="store_true",
                    help="parts are already in data/_downloads/genimage_sd14/; only extract")
    ap.add_argument("--delete-archives", action="store_true", help="delete archives after extraction")
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    gb = free_gb(data_dir)
    print(f"Data folder: {data_dir}  |  free disk space: {gb:.0f} GB")
    if gb < 100 and args.only != "imagenette":
        print("WARNING: GenImage SD V1.4 needs a lot of space (archives + extracted copy). "
              "Check the part sizes on Drive; consider --delete-archives.")

    if args.only in (None, "imagenette"):
        get_imagenette(data_dir, args.delete_archives)
    if args.only in (None, "genimage"):
        get_genimage(data_dir, args.genimage_url, args.skip_genimage_download, args.delete_archives)
    print("Done.")