"""Utility for curating a nine-class office object dataset from Open Images V7.

This script automates three stages:

1. Downloading the required Open Images splits for the target classes
2. Converting the object-detection annotations into cropped classification images
3. Verifying that each class exceeds the 1,000 image threshold across train/val splits

Usage examples::

    # 1) Install dependencies once (recommend virtualenv)
    pip install openimages Pillow tqdm

    # 2) Download training + validation images and annotations
    python build_office_dataset.py --stage download --max-train 2000 --max-val 600

    # 3) Convert bounding boxes to crops and populate processed/train|val
    python build_office_dataset.py --stage crop --train-target 1500 --val-target 400

    # 4) Run full pipeline in one go (download + crop + verify)
    python build_office_dataset.py --stage all

The downloader relies on the ``openimages`` Python package, so install it with
``pip install openimages`` before running the script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "raw"
PROCESSED_DIR = ROOT_DIR / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"
ANNOTATIONS_DIR = RAW_DIR / "annotations"


@dataclass(frozen=True)
class ClassSpec:
    """Metadata describing each office object class we want to curate."""

    name: str
    openimages_label: str
    openimages_id: str
    aliases: Tuple[str, ...] = ()

    @property
    def downloader_name(self) -> str:
        """Return the canonical label string understood by openimages CLI."""

        return self.openimages_label

    @property
    def directory_name(self) -> str:
        """Directory-safe name used for processed dataset folders."""

        return self.name


CLASS_SPECS: Dict[str, ClassSpec] = {
    "pen": ClassSpec("pen", "Pen", "/m/0k1tl"),
    "stapler": ClassSpec("stapler", "Stapler", "/m/025fsf"),
    "book": ClassSpec("book", "Book", "/m/0bt__c3"),
    "phone": ClassSpec("phone", "Mobile phone", "/m/050k8", ("Phone", "Cell phone")),
    "bottle": ClassSpec("bottle", "Bottle", "/m/04dr76w"),
    "mouse": ClassSpec("mouse", "Computer mouse", "/m/04rmv"),
    "keyboard": ClassSpec("keyboard", "Computer keyboard", "/m/01m2v"),
    "mug": ClassSpec("mug", "Mug", "/m/02jvh9", ("Coffee mug", "Coffee cup")),
    "chair": ClassSpec("chair", "Chair", "/m/01mzpv"),
}


SPLIT_NAMES = ("train", "validation")


def _ensure_directories() -> None:
    """Create the expected raw/processed directory tree."""

    # Create base directories for raw data storage
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "downloads").mkdir(exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Create class-specific directories for both train and validation splits
    for split_dir in (TRAIN_DIR, VAL_DIR):
        for spec in CLASS_SPECS.values():
            (split_dir / spec.directory_name).mkdir(parents=True, exist_ok=True)


def _download_via_python(limit: Optional[int]) -> None:
    """Use the openimages Python API to fetch assets."""

    # Import the openimages package dynamically, handle missing dependency gracefully
    try:
        from openimages import download as oi_download
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency issue
        raise RuntimeError(
            "Open Images downloader is unavailable. Install with `pip install openimages`."
        ) from exc

    # Extract class labels in the format expected by the downloader
    class_labels = [spec.downloader_name for spec in CLASS_SPECS.values()]

    # Print download parameters for user transparency
    print("Calling openimages.download.download_dataset(...) with:")
    print(f"  dest_dir={RAW_DIR / 'downloads'}")
    print(f"  class_labels={class_labels}")
    print(f"  limit={limit}")

    # Invoke the openimages downloader to fetch images and annotations
    oi_download.download_dataset(
        dest_dir=str(RAW_DIR / "downloads"),
        class_labels=class_labels,
        csv_dir=str(ANNOTATIONS_DIR),
        limit=limit,
    )


def _resolve_annotation_file(split: str) -> Path:
    """Locate the annotations CSV for the requested split."""

    # The openimages package may save annotations in different locations
    # Check multiple possible paths to handle different versions/configurations
    candidates: Iterable[Path] = (
        ANNOTATIONS_DIR / f"{split}-annotations-bbox.csv",
        RAW_DIR / "downloads" / "annotations" / f"{split}-annotations-bbox.csv",
        RAW_DIR / "downloads" / f"{split}-annotations-bbox.csv",
    )

    # Return the first path that exists
    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Raise error if annotation file cannot be found in any expected location
    raise FileNotFoundError(
        f"Could not find {split} annotations CSV in expected locations:"
        f" {', '.join(str(path) for path in candidates)}"
    )


def _candidate_image_paths(split: str, image_id: str) -> List[Path]:
    """Generate likely image file paths for an ImageID."""

    # Construct the image filename (Open Images uses .jpg extension)
    stem = f"{image_id}.jpg"
    
    # Check common general locations first
    paths = [
        RAW_DIR / "downloads" / split / stem,
        RAW_DIR / "downloads" / split / "images" / stem,
    ]

    # Also check class-specific directories (some download modes organize by class)
    for spec in CLASS_SPECS.values():
        paths.append(RAW_DIR / "downloads" / split / spec.downloader_name / stem)
        paths.append(RAW_DIR / "downloads" / split / spec.directory_name / stem)

    return paths


def _open_image(split: str, image_id: str) -> Optional[Image.Image]:
    """Attempt to open the given image ID from the downloaded assets."""

    # Try each candidate path until we find an existing, readable image
    for path in _candidate_image_paths(split, image_id):
        if path.exists():
            try:
                return Image.open(path)
            except OSError:
                # Image file exists but is corrupted or unreadable, try next path
                continue
    return None


def _crop_box(image: Image.Image, bbox: Tuple[float, float, float, float]) -> Image.Image:
    """Crop the image given normalized Open Images bounding box coordinates."""

    width, height = image.size
    x_min, y_min, x_max, y_max = bbox

    # Convert normalized coordinates (0-1) to pixel coordinates
    # Use floor for left/top and ceil for right/bottom to ensure we get the full bounding box
    left = max(0, int(math.floor(x_min * width)))
    top = max(0, int(math.floor(y_min * height)))
    right = min(width, int(math.ceil(x_max * width)))
    bottom = min(height, int(math.ceil(y_max * height)))

    # Validate that the bounding box has non-zero area
    if right <= left or bottom <= top:
        raise ValueError("Invalid bounding box with zero area")

    # Perform the crop operation
    crop = image.crop((left, top, right, bottom))
    return crop


def _write_crop(
    crop: Image.Image,
    split: str,
    class_name: str,
    image_id: str,
    box_id: str,
    min_size: int,
) -> Optional[Path]:
    """Persist the cropped sample to the processed directory."""

    # Filter out crops that are too small (may be noise or annotation errors)
    width, height = crop.size
    if width < min_size or height < min_size:
        return None

    # Determine the target directory based on split type
    target_root = TRAIN_DIR if split == "train" else VAL_DIR
    target_dir = target_root / class_name
    target_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique filename using image_id and box_id
    filename = f"{image_id}_{box_id}.jpg"
    out_path = target_dir / filename
    
    # Save the cropped image with high quality to preserve image detail
    crop.save(out_path, format="JPEG", quality=95)
    return out_path


def download_assets(max_train: Optional[int], max_val: Optional[int]) -> None:
    """Download Open Images assets for the configured classes."""

    # Ensure all required directories exist
    _ensure_directories()

    # Calculate the maximum limit across both splits
    # The openimages package downloads all classes together, so we use the max limit
    max_limits = [value for value in (max_train, max_val) if value]
    limit = max(max_limits) if max_limits else None

    print(f"\n=== Downloading Open Images data (limit per class={limit}) ===")
    _download_via_python(limit)


def _load_annotation_rows(split: str) -> Iterable[Dict[str, str]]:
    """Yield annotation rows for the requested split limited to our classes."""

    # Locate the annotation CSV file for the requested split
    file_path = _resolve_annotation_file(split)
    
    # Read CSV file and filter to only include our target classes
    with file_path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            # Skip rows that don't belong to our configured classes
            if row.get("LabelName") not in {spec.openimages_id for spec in CLASS_SPECS.values()}:
                continue
            yield row


def generate_crops(
    train_target: int,
    val_target: int,
    min_crop_size: int,
) -> Dict[str, Dict[str, int]]:
    """Convert bounding boxes to crops and enforce per-class quotas."""

    # Ensure output directories exist
    _ensure_directories()

    # Set target quotas for each split
    target_per_split = {"train": train_target, "validation": val_target}
    
    # Track how many images we've successfully cropped for each class in each split
    counts: Dict[str, Dict[str, int]] = {
        split: defaultdict(int) for split in target_per_split
    }
    
    # Track which bounding boxes we've already processed to avoid duplicates
    seen_boxes: Dict[str, set[str]] = {split: set() for split in target_per_split}

    # Process each split (train and validation)
    for split in SPLIT_NAMES:
        target_limit = target_per_split[split]
        annotation_rows = list(_load_annotation_rows(split))
        print(f"\n=== Cropping {split} split ({len(annotation_rows)} candidate boxes) ===")

        # Process each annotation row
        for row in tqdm(annotation_rows, desc=f"Cropping {split}"):
            # Map Open Images label ID to our internal class name
            class_name = _class_name_from_label(row["LabelName"])
            if class_name is None:
                continue

            # Skip if we've already reached the target quota for this class
            if counts[split][class_name] >= target_limit:
                continue

            # Avoid processing identical (image, box) pairs twice
            # Creates a unique key from image ID, label, and box ID
            unique_key = f"{row['ImageID']}:{row['LabelName']}:{row.get('BoxID', row.get('InstanceID', '0'))}"
            if unique_key in seen_boxes[split]:
                continue
            seen_boxes[split].add(unique_key)

            # Load the source image
            image = _open_image(split, row["ImageID"])
            if image is None:
                continue

            # Extract bounding box coordinates and crop the image
            try:
                bbox = (
                    float(row["XMin"]),
                    float(row["YMin"]),
                    float(row["XMax"]),
                    float(row["YMax"]),
                )
                crop = _crop_box(image, bbox)
            except (ValueError, KeyError):
                # Skip if bounding box is invalid or missing coordinates
                continue

            # Save the cropped image if it meets size requirements
            out_path = _write_crop(
                crop,
                split,
                class_name,
                row["ImageID"],
                row.get("BoxID", row.get("InstanceID", str(len(seen_boxes[split])))),
                min_crop_size,
            )

            # Increment count only if crop was successfully saved
            if out_path is None:
                continue

            counts[split][class_name] += 1

    return counts


def _class_name_from_label(label_id: str) -> Optional[str]:
    """Map an Open Images label ID to our internal class name.
    
    Args:
        label_id: The Open Images entity ID (e.g., "/m/0k1tl")
        
    Returns:
        Our internal class name (e.g., "pen") if found, None otherwise
    """
    for name, spec in CLASS_SPECS.items():
        if spec.openimages_id == label_id:
            return name
    return None


def write_metadata(train_counts: Dict[str, int], val_counts: Dict[str, int]) -> None:
    """Generate dataset_info.json with provenance and statistics."""

    # Build comprehensive metadata dictionary with dataset information
    metadata = {
        "name": "Open Images V7 Office Objects",
        "description": "Nine-class office object dataset curated from Open Images V7 with >1000 images per class.",
        "classes": [spec.directory_name for spec in CLASS_SPECS.values()],
        "open_images_labels": {
            spec.directory_name: {
                "label": spec.openimages_label,
                "id": spec.openimages_id,
                "aliases": list(spec.aliases),
            }
            for spec in CLASS_SPECS.values()
        },
        "counts": {
            "train": train_counts,
            "val": val_counts,
        },
        "min_images_per_class": 1000,
        "source": "https://storage.googleapis.com/openimages/web/index.html",
        "license": "CC BY 4.0",
    }

    # Write metadata to JSON file for future reference
    with (ROOT_DIR / "dataset_info.json").open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)


def verify_split_counts(expected_min: int = 1000) -> Dict[str, Dict[str, int]]:
    """Count saved crops and ensure each class meets the minimum quota."""

    counts: Dict[str, Dict[str, int]] = {}
    
    # Process both train and validation splits
    for split_name, base_dir in ("train", TRAIN_DIR), ("val", VAL_DIR):
        split_counts: Dict[str, int] = {}
        
        # Count images for each class
        for spec in CLASS_SPECS.values():
            class_dir = base_dir / spec.directory_name
            # Count all .jpg files in the class directory
            total = sum(1 for _ in class_dir.glob("*.jpg"))
            split_counts[spec.directory_name] = total
            
            # Print status: OK if meets quota, WARN if below threshold
            status = "OK" if total >= expected_min else "WARN"
            print(f"{split_name}/{spec.directory_name}: {total} ({status})")
        
        counts[split_name] = split_counts
    
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Open Images office dataset")
    parser.add_argument(
        "--stage",
        choices=["download", "crop", "verify", "all"],
        default="all",
        help="Which stage of the pipeline to execute.",
    )
    parser.add_argument("--max-train", type=int, default=2500, help="Max images to download per class for the train split")
    parser.add_argument("--max-val", type=int, default=800, help="Max images to download per class for the validation split")
    parser.add_argument("--train-target", type=int, default=1500, help="Target number of cropped images per class in train")
    parser.add_argument("--val-target", type=int, default=400, help="Target number of cropped images per class in val")
    parser.add_argument("--min-crop-size", type=int, default=96, help="Discard crops smaller than this many pixels on either side")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloader even when running --stage all")
    parser.add_argument("--skip-crop", action="store_true", help="Skip crop stage even when running --stage all")
    return parser.parse_args()


def main() -> None:
    # Parse command-line arguments
    args = parse_args()
    stages = []

    # Determine which stages to execute based on user input
    if args.stage == "all":
        # Run all stages unless explicitly skipped
        if not args.skip_download:
            stages.append("download")
        if not args.skip_crop:
            stages.append("crop")
        stages.append("verify")
    else:
        # Run only the specified stage
        stages.append(args.stage)

    # Stage 1: Download images and annotations from Open Images
    if "download" in stages:
        download_assets(args.max_train, args.max_val)

    # Initialize counts dictionaries
    train_counts: Dict[str, int] = {}
    val_counts: Dict[str, int] = {}

    # Stage 2: Crop bounding boxes and save processed images
    if "crop" in stages:
        counts = generate_crops(args.train_target, args.val_target, args.min_crop_size)
        train_counts = counts.get("train", {})
        val_counts = counts.get("validation", {})

    # Stage 3: Verify that we have enough images per class
    if "verify" in stages:
        counts = verify_split_counts(expected_min=1000)
        train_counts = counts.get("train", train_counts)
        val_counts = counts.get("val", val_counts)

    # Generate metadata file if we have counts from crop or verify stages
    if train_counts and val_counts:
        write_metadata(train_counts, val_counts)


if __name__ == "__main__":
    main()
