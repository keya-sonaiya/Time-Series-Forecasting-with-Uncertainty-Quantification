"""
Download the M4 daily dataset from Zenodo.

Run:
    python data/download_data.py
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


ZENODO_URL = "https://zenodo.org/records/4656548/files/m4-daily-dataset.zip"
OUT_DIR = Path("data/raw")


def download(out_dir: Path = OUT_DIR, force: bool = False) -> Path:
    """Download and extract the M4 daily archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "m4_daily.zip"
    marker = out_dir / "Daily-train.csv"
    if marker.exists() and not force:
        print(f"Found existing dataset at {marker}. Use --force to download again.")
        return out_dir

    print("Downloading M4 Daily dataset...")
    urlretrieve(ZENODO_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(out_dir)
    print(f"Done. Files extracted to {out_dir}/")
    return out_dir


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download(out_dir=args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
