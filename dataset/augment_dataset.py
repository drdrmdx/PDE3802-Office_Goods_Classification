"""Augmentation module for balancing the office object dataset.

UPDATED WORKFLOW: This script now works on already-split datasets to prevent data leakage.

IMPORTANT: Augment AFTER splitting (use arrange_dataset.py first):
1. Split raw data into train/val/test using arrange_dataset.py
2. Use this script to augment ONLY the training set
3. Keep validation and test sets pure (no augmentation)

This approach ensures:
- No data leakage between splits
- Validation and test sets represent real-world data
- Training benefits from data augmentation without contaminating evaluation

Two modes of operation:

Mode 1: Augment already-split dataset (RECOMMENDED):
    # First, split the dataset
    python arrange_dataset.py --arrange
    
    # Then augment only the training set
    python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 2000

Mode 2: Legacy mode - augment raw data (OLD WORKFLOW):
    # Augment raw data before splitting
    python augment_dataset.py --augment --target-size 1500 --mode raw

Usage examples::

    # 1) Analyze current split dataset
    python augment_dataset.py --analyze --split-dir organized_dataset/train

    # 2) Augment training set to target size
    python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 2000

    # 3) Augment specific classes only
    python augment_dataset.py --augment --split-dir organized_dataset/train --classes stapler mouse pen

    # 4) Use augmentation factor instead of target size
    python augment_dataset.py --augment --split-dir organized_dataset/train --factor 3

    # 5) Legacy: augment raw data (old workflow)
    python augment_dataset.py --augment --mode raw --target-size 1500
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm

# ============================================================================
# Configuration and Constants
# ============================================================================

# Define directory paths relative to script location
ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "raw"
DOWNLOADS_DIR = RAW_DIR / "downloads"
AUGMENTED_DIR = RAW_DIR / "augmented"

# Canonical mapping between user-facing class names and directory names inside
# the raw downloads folder. The first entry is treated as the canonical name
# for reporting while the remaining aliases are evaluated when locating the
# source directory on disk.
# This handles cases where Open Images uses different directory names (e.g., "computer keyboard" vs "keyboard")
CLASS_DIRECTORY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "book": ("book",),
    "bottle": ("bottle",),
    "chair": ("chair",),
    "keyboard": ("keyboard", "computer keyboard"),
    "mouse": ("mouse", "computer mouse"),
    "mug": ("mug",),
    "pen": ("pen",),
    "phone": ("phone", "mobile phone"),
    "stapler": ("stapler",),
}

# Image patterns we recognise when scanning directories. The raw Open Images
# exports are overwhelmingly JPEGs, but we include PNG for completeness.
IMAGE_PATTERNS: Tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png")


def find_image_files(directory: Path) -> List[Path]:
    """Return a sorted list of image files contained in ``directory``.

    The search is recursive and limited to ``IMAGE_PATTERNS`` to keep the scan
    efficient while still catching the variations we expect from Open Images.
    The returned paths are fully resolved to avoid duplicate entries when the
    same file is accessible via multiple relative paths.
    """

    if not directory.exists():
        return []

    files = []
    for pattern in IMAGE_PATTERNS:
        files.extend(directory.rglob(pattern))

    unique_files = {path.resolve() for path in files if path.is_file()}
    return sorted(unique_files)


def gather_class_source_files(class_name: str, source_dir: Optional[Path] = None) -> List[Path]:
    """Collect all raw image files for ``class_name`` from the downloads tree or split directory.
    
    Args:
        class_name: The class identifier (e.g., 'stapler').
        source_dir: If provided, looks in source_dir/class_name/ instead of downloads tree.
                   This is used for augmenting already-split datasets.
    
    Returns:
        Sorted list of image file paths.
    """
    # Mode 1: Work with already-split dataset (RECOMMENDED)
    # This mode prevents data leakage by augmenting only within a specific split
    if source_dir is not None:
        class_dir = source_dir / class_name
        files = find_image_files(class_dir)
        if not files:
            logger.warning(
                "No images located for class '%s' in %s",
                class_name,
                class_dir,
            )
        return files
    
    # Mode 2: Legacy mode - work with raw downloads
    # Fall back to checking raw downloads if no source_dir provided
    aliases = CLASS_DIRECTORY_ALIASES.get(class_name)
    if aliases is None:
        raise KeyError(f"Unknown class '{class_name}'. Update CLASS_DIRECTORY_ALIASES.")

    files: List[Path] = []
    # Check each alias (possible directory name) for this class
    for alias in aliases:
        base_dir = DOWNLOADS_DIR / alias
        # Try both direct folder and images subfolder (openimages may organize differently)
        candidates = (base_dir, base_dir / "images")
        for candidate in candidates:
            files.extend(find_image_files(candidate))

    # Remove duplicates while maintaining sorted order
    unique_files = sorted({path for path in files})
    if not unique_files:
        logger.warning(
            "No raw images located for class '%s'. Checked aliases: %s",
            class_name,
            aliases,
        )
    return unique_files


def gather_class_augmented_files(class_name: str, base_dir: Path = AUGMENTED_DIR) -> List[Path]:
    """Return augmented images created so far for ``class_name`` within ``base_dir``.
    
    Args:
        class_name: The class identifier.
        base_dir: Base directory to search for augmented images.
                 For split datasets, this should be the split directory (e.g., organized_dataset/train).
    
    Returns:
        List of augmented image paths matching the naming pattern.
    """
    # For split datasets, augmented images are stored alongside originals
    # We identify them by the _aug_ pattern in the filename
    all_files = find_image_files(base_dir / class_name)
    aug_files = [f for f in all_files if "_aug_" in f.stem]
    return aug_files


def aggregate_dataset_counts(class_counts: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """Aggregate per-class counts into dataset-level totals."""

    totals = {"original": 0, "augmented": 0, "total": 0}
    for stats in class_counts.values():
        totals["original"] += stats.get("original", 0)
        totals["augmented"] += stats.get("augmented", 0)
        totals["total"] += stats.get("total", stats.get("original", 0) + stats.get("augmented", 0))
    return totals


def reserve_augmented_filename(class_name: str, output_dir: Path, starting_index: int) -> Tuple[str, int]:
    """Generate a unique augmented filename for ``class_name``.

    The function scans sequentially starting at ``starting_index`` to avoid
    collisions with pre-existing augmented images. It returns the filename and
    the next index to attempt for subsequent reservations.
    """

    index = max(0, starting_index)
    while True:
        filename = f"{class_name}_aug_{index:07d}.jpg"
        if not (output_dir / filename).exists():
            return filename, index + 1
        index += 1

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AugmentationConfig:
    """Configuration for augmentation parameters."""

    # Class-specific augmentation factors (multiplier for number of augmented images per source)
    class_factors: Dict[str, int]

    # Minimum image size to accept after augmentation (discard if smaller)
    min_image_size: int = 32

    # Whether to maintain aspect ratio during resizing
    preserve_aspect_ratio: bool = True

    # Random seed for reproducibility
    random_seed: int = 42


# ============================================================================
# Augmentation Pipelines
# ============================================================================

def get_light_augmentation() -> A.Compose:
    """
    Conservative augmentation pipeline for office objects.

    Suitable for: keyboard, pen, stapler, mouse, phone
    - Small rotations and shifts
    - Modest brightness/contrast changes
    - No extreme transformations
    """
    return A.Compose(
        [
            A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            A.HorizontalFlip(p=0.3),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.2),
        ],
        bbox_params=None,  # We're working with cropped images, no bboxes
    )


def get_moderate_augmentation() -> A.Compose:
    """
    Moderate augmentation pipeline for office objects.

    Suitable for: bottle, mug, chair, book
    - More aggressive transformations
    - Greater variety in viewing angles
    - Includes elastic deformations
    """
    return A.Compose(
        [
            A.Rotate(limit=25, p=0.6, border_mode=cv2.BORDER_REFLECT_101),
            A.Perspective(scale=(0.05, 0.1), p=0.3, border_mode=cv2.BORDER_REFLECT_101),
            A.HorizontalFlip(p=0.4),
            A.VerticalFlip(p=0.2),
            A.ElasticTransform(alpha=1, sigma=50, p=0.3),
            A.GaussNoise(p=0.3),
            A.GaussianBlur(blur_limit=5, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
            A.Emboss(alpha=(0.2, 0.5), strength=(0.2, 0.4), p=0.2),
        ],
    )


def get_aggressive_augmentation() -> A.Compose:
    """
    Aggressive augmentation pipeline for severely underrepresented classes.

    Suitable for: stapler (only 34 images)
    - Maximum diversity
    - Strong transformations
    - Realistic variations
    """
    return A.Compose(
        [
            A.Rotate(limit=35, p=0.8, border_mode=cv2.BORDER_REFLECT_101),
            A.Perspective(scale=(0.05, 0.15), p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            A.Affine(shear=(-10, 10), p=0.4),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, p=0.5),
            A.GridDistortion(p=0.2),
            A.GaussNoise(p=0.4),
            A.GaussianBlur(blur_limit=5, p=0.4),
            A.MotionBlur(blur_limit=5, p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.4),
            A.Emboss(alpha=(0.2, 0.5), strength=(0.2, 0.4), p=0.3),
            A.RandomShadow(p=0.2),
        ],
    )


def select_augmentation_pipeline(class_name: str) -> A.Compose:
    """
    Select appropriate augmentation pipeline based on class characteristics.

    Classes are grouped by their rarity and characteristics.
    """
    # Severely underrepresented: use aggressive augmentation
    # Aggressive augmentation applies many strong transformations to maximize diversity
    if class_name == "stapler":
        return get_aggressive_augmentation()

    # Moderately underrepresented: use moderate augmentation
    # Moderate augmentation balances diversity with realistic variations
    if class_name in ("mouse", "pen", "mug", "keyboard"):
        return get_moderate_augmentation()

    # Well-represented: use light augmentation for diversity
    # Light augmentation adds subtle variations without risking unrealistic distortions
    # (book, bottle, chair, phone)
    return get_light_augmentation()


# ============================================================================
# Image Processing
# ============================================================================

def load_image(image_path: Path) -> Optional[np.ndarray]:
    """
    Load image from disk using OpenCV.

    Args:
        image_path: Path to image file.

    Returns:
        Loaded image as numpy array, or None if load fails.
    """
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            logger.warning(f"Failed to load image: {image_path}")
            return None
        return img
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None


def save_image(image: np.ndarray, output_path: Path) -> bool:
    """
    Save image to disk using OpenCV.

    Args:
        image: Image as numpy array.
        output_path: Destination path.

    Returns:
        True if save successful, False otherwise.
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(str(output_path), image)
        if not success:
            logger.warning(f"cv2.imwrite returned False for {output_path}")
            return False
        return True
    except Exception as e:
        logger.error(f"Error saving image to {output_path}: {e}")
        return False


def is_valid_augmented_image(image: np.ndarray, min_size: int = 32) -> bool:
    """
    Validate that augmented image meets minimum quality standards.

    Args:
        image: Image as numpy array.
        min_size: Minimum width and height in pixels.

    Returns:
        True if image is valid, False otherwise.
    """
    # Check if image is None or empty
    if image is None or image.size == 0:
        return False

    # Check minimum size requirements
    height, width = image.shape[:2]
    if width < min_size or height < min_size:
        return False

    # Check that image isn't completely black or white (indicates corruption or invalid augmentation)
    # Mean below 5 suggests near-black image, mean above 250 suggests near-white image
    if np.mean(image) < 5 or np.mean(image) > 250:
        return False

    return True


# ============================================================================
# Augmentation Pipeline
# ============================================================================

def augment_single_image(
    image: np.ndarray,
    augmenter: A.Compose,
    num_augmentations: int,
) -> List[np.ndarray]:
    """
    Generate multiple augmented versions of a single image.

    Args:
        image: Original image as numpy array.
        augmenter: Albumentations composition pipeline.
        num_augmentations: Number of augmented versions to generate.

    Returns:
        List of augmented images.
    """
    augmented_images = []

    for _ in range(num_augmentations):
        try:
            aug_image = augmenter(image=image)["image"]

            if is_valid_augmented_image(aug_image):
                augmented_images.append(aug_image)
            else:
                logger.debug("Augmented image failed validation, retrying...")
        except Exception as e:
            logger.warning(f"Error during augmentation: {e}")

    return augmented_images


def augment_class(
    class_name: str,
    source_images: List[Path],
    target_count: int,
    output_dir: Path,
    min_image_size: int = 32,
    in_place: bool = False,
) -> Tuple[int, int, List[str]]:
    """Augment ``source_images`` for ``class_name`` until ``target_count`` is met.

    Args:
        class_name: Canonical class identifier (e.g., ``"stapler"``).
        source_images: List of raw image paths to draw augmentation samples from.
        target_count: Desired total number of images for the class (original + augmented).
        output_dir: Destination directory for saved images.
                   For split datasets, this is the same as the source directory.
        min_image_size: Minimum acceptable dimension in pixels for augmented samples.
        in_place: If True, augments into the same directory as source (for split datasets).

    Returns:
        Tuple of ``(original_count, newly_augmented_count, log_messages)``.
    """

    original_count = len(source_images)
    if original_count == 0:
        logger.warning("Class '%s' does not contain any source images; skipping.", class_name)
        return 0, 0, []

    output_dir.mkdir(parents=True, exist_ok=True)

    # Count existing augmented images (those with _aug_ in filename)
    # This allows incremental augmentation if script is run multiple times
    existing_augmented = gather_class_augmented_files(class_name, output_dir if in_place else AUGMENTED_DIR)
    current_augmented = len(existing_augmented)
    current_total = original_count + current_augmented

    # Check if we've already reached the target
    if current_total >= target_count:
        logger.info(
            "Class '%s' already satisfies target: %d original + %d augmented ≥ %d.",
            class_name,
            original_count,
            current_augmented,
            target_count,
        )
        return original_count, 0, [
            (
                f"{class_name}: target already satisfied "
                f"({original_count} original + {current_augmented} augmented)."
            )
        ]

    # Calculate how many more images we need to generate
    needed_count = target_count - current_total
    # Calculate how many augmented versions per source image (distribute evenly)
    augmentations_per_image = max(1, math.ceil(needed_count / original_count))

    logger.info(
        "Class '%s': %d original, %d existing augmented; target %d ⇒ need +%d "
        "(~%dx per image)",
        class_name,
        original_count,
        current_augmented,
        target_count,
        needed_count,
        augmentations_per_image,
    )

    augmenter = select_augmentation_pipeline(class_name)

    total_augmented = 0
    filename_index = current_augmented
    messages: List[str] = []

    # Process each source image to generate augmentations
    for image_file in tqdm(source_images, desc=f"Augmenting {class_name}"):
        # Stop if we've reached the target count
        if total_augmented >= needed_count:
            break

        # Load the original image
        original_image = load_image(image_file)
        if original_image is None:
            continue

        # Generate augmented versions
        augmented_images = augment_single_image(
            original_image,
            augmenter,
            augmentations_per_image,
        )

        # Trim excess augmentations if we're close to target
        if total_augmented + len(augmented_images) > needed_count:
            augmented_images = augmented_images[: needed_count - total_augmented]

        # Save each augmented image
        for aug_image in augmented_images:
            # Generate unique filename to avoid collisions
            filename, filename_index = reserve_augmented_filename(
                class_name,
                output_dir,
                filename_index,
            )
            output_path = output_dir / filename

            # Validate augmented image quality before saving
            if not is_valid_augmented_image(aug_image, min_image_size):
                logger.debug("Discarded low-quality augmentation for class '%s'.", class_name)
                continue

            # Save the augmented image and track count
            if save_image(aug_image, output_path):
                total_augmented += 1
            else:
                logger.warning("Failed to persist augmented image: %s", output_path)

        # Early exit if target reached
        if total_augmented >= needed_count:
            break

    final_total = current_total + total_augmented
    messages.append(
        f"{class_name}: {original_count} original + {current_augmented} existing augmented "
        f"+ {total_augmented} new augmented = {final_total} total"
    )

    return original_count, total_augmented, messages


# ============================================================================
# Analysis and Reporting
# ============================================================================

def analyze_raw_distribution(
    include_augmented: bool = True,
    augmented_root: Path = AUGMENTED_DIR,
    split_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, int]]:
    """Compute counts of original vs. augmented images for each class.

    Args:
        include_augmented: When ``True``, incorporate augmented files.
        augmented_root: Root directory for augmented files (legacy mode).
        split_dir: If provided, analyzes a split directory (e.g., organized_dataset/train).

    Returns:
        Mapping of class name to a dictionary containing ``original``, ``augmented`` and
        ``total`` counts.
    """

    distribution: Dict[str, Dict[str, int]] = {}
    for class_name in CLASS_DIRECTORY_ALIASES.keys():
        original_files = gather_class_source_files(class_name, source_dir=split_dir)
        
        if include_augmented:
            if split_dir:
                # For split datasets, augmented files are in the same directory
                augmented_files = gather_class_augmented_files(class_name, split_dir)
            else:
                # Legacy mode: augmented files in raw/augmented
                augmented_files = gather_class_augmented_files(class_name, augmented_root)
        else:
            augmented_files = []

        # For split datasets, original files already include augmented ones
        # We need to filter them out
        if split_dir:
            original_only = [f for f in original_files if "_aug_" not in f.stem]
            distribution[class_name] = {
                "original": len(original_only),
                "augmented": len(augmented_files),
                "total": len(original_files),
            }
        else:
            distribution[class_name] = {
                "original": len(original_files),
                "augmented": len(augmented_files),
                "total": len(original_files) + len(augmented_files),
            }

    return distribution


def print_distribution_report(
    before_counts: Dict[str, Dict[str, int]],
    after_counts: Dict[str, Dict[str, int]],
) -> None:
    """Pretty-print distribution comparison before and after augmentation."""

    print("\n" + "=" * 92)
    print("RAW DATA AUGMENTATION REPORT".center(92))
    print("=" * 92)

    header = f"{'Class':<15} {'Before(orig)':>15} {'Before(aug)':>15} {'After(orig)':>15} {'After(aug)':>15} {'Δ total':>10}"
    print(header)
    print("-" * len(header))

    for class_name in sorted(before_counts.keys()):
        before = before_counts[class_name]
        after = after_counts.get(class_name, {"original": 0, "augmented": 0, "total": 0})
        delta_total = after.get("total", 0) - before.get("total", 0)

        print(
            f"{class_name:<15} "
            f"{before.get('original', 0):>15} "
            f"{before.get('augmented', 0):>15} "
            f"{after.get('original', 0):>15} "
            f"{after.get('augmented', 0):>15} "
            f"{delta_total:>10}"
        )

    before_totals = aggregate_dataset_counts(before_counts)
    after_totals = aggregate_dataset_counts(after_counts)
    print("-" * len(header))
    print(
        f"{'TOTAL':<15} "
        f"{before_totals['original']:>15} "
        f"{before_totals['augmented']:>15} "
        f"{after_totals['original']:>15} "
        f"{after_totals['augmented']:>15} "
        f"{after_totals['total'] - before_totals['total']:>10}"
    )
    print("=" * 92 + "\n")


def save_augmentation_report(
    before_counts: Dict[str, Dict[str, int]],
    after_counts: Dict[str, Dict[str, int]],
    output_path: Path = ROOT_DIR / "augmentation_report.json",
) -> None:
    """Persist augmentation statistics to JSON for downstream tooling."""

    report = {
        "before": before_counts,
        "after": after_counts,
        "totals": {
            "before": aggregate_dataset_counts(before_counts),
            "after": aggregate_dataset_counts(after_counts),
        },
    }

    try:
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info("Augmentation report saved to %s", output_path)
    except Exception as e:
        logger.error("Failed to save augmentation report: %s", e)


# ============================================================================
# Main Pipeline
# ============================================================================

def analyze_and_report() -> None:
    """Analyze current class distribution in raw downloads and augmented sets."""

    counts = analyze_raw_distribution(include_augmented=True, augmented_root=AUGMENTED_DIR)
    totals = aggregate_dataset_counts(counts)

    print("\n" + "=" * 92)
    print("RAW DATASET CLASS DISTRIBUTION".center(92))
    print("=" * 92)
    print(f"{'Class':<15} {'Original':>15} {'Augmented':>15} {'Total':>15} {'Original %':>15} {'Total %':>10}")
    print("-" * 92)

    if totals["total"] == 0:
        print("No images found in raw downloads or augmented directories.")
    else:
        for class_name in sorted(counts.keys()):
            stats = counts[class_name]
            original_pct = (stats["original"] / totals["original"] * 100) if totals["original"] > 0 else 0.0
            total_pct = (stats["total"] / totals["total"] * 100) if totals["total"] > 0 else 0.0
            print(
                f"{class_name:<15} "
                f"{stats['original']:>15} "
                f"{stats['augmented']:>15} "
                f"{stats['total']:>15} "
                f"{original_pct:>14.1f}% "
                f"{total_pct:>9.1f}%"
            )

    print("-" * 92)
    print(
        f"{'TOTAL':<15} "
        f"{totals['original']:>15} "
        f"{totals['augmented']:>15} "
        f"{totals['total']:>15} "
        f"{100.0 if totals['original'] else 0.0:>14.1f}% "
        f"{100.0 if totals['total'] else 0.0:>9.1f}%"
    )
    print("=" * 92 + "\n")


def determine_auto_target(counts: Dict[str, Dict[str, int]]) -> int:
    """Determine a target size based on the current distribution."""

    if not counts:
        return 0

    totals = [stats.get("total", 0) for stats in counts.values()]
    non_zero_totals = [value for value in totals if value > 0]
    if not non_zero_totals:
        return 0

    return max(non_zero_totals)


def augment_dataset(
    target_size: Optional[int] = None,
    classes: Optional[List[str]] = None,
    factor: Optional[int] = None,
    splits: Optional[List[str]] = None,
    output_root: Path = AUGMENTED_DIR,
    split_dir: Optional[Path] = None,
    mode: str = "split",
) -> None:
    """
    Augment underrepresented classes in the dataset.

    Args:
        target_size: Target number of images per class. If None, uses class max.
        classes: Specific classes to augment. If None, augments all.
        factor: Augmentation factor per class. If None, auto-selects based on class.
        splits: Deprecated parameter (legacy mode only).
        output_root: Output root for augmented images (legacy mode only).
        split_dir: Directory of already-split dataset to augment (e.g., organized_dataset/train).
        mode: 'split' for split-then-augment (RECOMMENDED), 'raw' for legacy workflow.
    """
    if mode == "split" and split_dir is None:
        raise ValueError("When mode='split', you must provide --split-dir parameter.")
    
    if mode == "raw":
        # Legacy mode: augment raw data
        if splits:
            logger.warning("Splits parameter is deprecated for the raw augmentation workflow and will be ignored.")

        logger.info("Starting RAW augmentation (legacy mode): target_size=%s, classes=%s, factor=%s", 
                   target_size, classes, factor)
        _augment_raw_mode(target_size, classes, factor, output_root)
    else:
        # Recommended mode: augment already-split dataset
        logger.info("Starting SPLIT augmentation (recommended mode): target_size=%s, classes=%s, factor=%s", 
                   target_size, classes, factor)
        logger.info("Working on split directory: %s", split_dir)
        _augment_split_mode(target_size, classes, factor, split_dir)


def _augment_raw_mode(
    target_size: Optional[int],
    classes: Optional[List[str]],
    factor: Optional[int],
    output_root: Path,
) -> None:
    """Legacy mode: Augment raw data before splitting."""
    before_counts = analyze_raw_distribution(include_augmented=True, augmented_root=output_root, split_dir=None)

    if target_size is None and factor is None:
        target_size = determine_auto_target(before_counts)
        logger.info("Auto-selected target size based on current raw totals: %d", target_size)

    if classes is None:
        classes_to_process = list(CLASS_DIRECTORY_ALIASES.keys())
    else:
        invalid = [cls for cls in classes if cls not in CLASS_DIRECTORY_ALIASES]
        if invalid:
            raise ValueError(f"Unknown classes requested: {invalid}. Update CLASS_DIRECTORY_ALIASES if needed.")
        classes_to_process = classes

    augmentation_results: Dict[str, Dict[str, int]] = {}
    for class_name in classes_to_process:
        source_images = gather_class_source_files(class_name, source_dir=None)

        if factor is not None:
            effective_target = max(len(source_images), 1) * factor
        else:
            if target_size is None or target_size <= 0:
                logger.warning(
                    "Skipping class '%s' because no valid target size could be determined.",
                    class_name,
                )
                continue
            effective_target = target_size

        original_count, new_augmented, messages = augment_class(
            class_name,
            source_images,
            effective_target,
            output_root / class_name,
            in_place=False,
        )

        for message in messages:
            logger.info(message)

        augmentation_results[class_name] = {
            "original": original_count,
            "augmented": new_augmented,
        }

    after_counts = analyze_raw_distribution(include_augmented=True, augmented_root=output_root, split_dir=None)

    print_distribution_report(before_counts, after_counts)
    save_augmentation_report(before_counts, after_counts)

    logger.info("Raw data augmentation complete.")


def _augment_split_mode(
    target_size: Optional[int],
    classes: Optional[List[str]],
    factor: Optional[int],
    split_dir: Path,
) -> None:
    """Recommended mode: Augment already-split dataset in-place."""
    split_dir = Path(split_dir)
    
    # Validate that split directory exists
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    
    # Get current distribution before augmentation
    before_counts = analyze_raw_distribution(include_augmented=True, split_dir=split_dir)

    # Auto-determine target size if not specified
    if target_size is None and factor is None:
        target_size = determine_auto_target(before_counts)
        logger.info("Auto-selected target size based on current split totals: %d", target_size)

    # Determine which classes to process
    if classes is None:
        classes_to_process = list(CLASS_DIRECTORY_ALIASES.keys())
    else:
        # Validate requested classes
        invalid = [cls for cls in classes if cls not in CLASS_DIRECTORY_ALIASES]
        if invalid:
            raise ValueError(f"Unknown classes requested: {invalid}. Update CLASS_DIRECTORY_ALIASES if needed.")
        classes_to_process = classes

    # Augment each class
    augmentation_results: Dict[str, Dict[str, int]] = {}
    for class_name in classes_to_process:
        # Get source images from the split directory (excluding already-augmented ones)
        # This prevents augmenting the same images multiple times
        all_images = gather_class_source_files(class_name, source_dir=split_dir)
        source_images = [f for f in all_images if "_aug_" not in f.stem]

        # Calculate effective target based on factor or target_size
        if factor is not None:
            # Multiply current count by factor
            effective_target = max(len(source_images), 1) * factor
        else:
            if target_size is None or target_size <= 0:
                logger.warning(
                    "Skipping class '%s' because no valid target size could be determined.",
                    class_name,
                )
                continue
            effective_target = target_size

        # Perform augmentation in-place (saves alongside originals in split directory)
        original_count, new_augmented, messages = augment_class(
            class_name,
            source_images,
            effective_target,
            split_dir / class_name,
            in_place=True,
        )

        for message in messages:
            logger.info(message)

        augmentation_results[class_name] = {
            "original": original_count,
            "augmented": new_augmented,
        }

    # Analyze final distribution and generate reports
    after_counts = analyze_raw_distribution(include_augmented=True, split_dir=split_dir)

    print_distribution_report(before_counts, after_counts)
    # Save report in the parent directory of split_dir
    report_path = split_dir.parent / f"augmentation_report_{split_dir.name}.json"
    save_augmentation_report(before_counts, after_counts, output_path=report_path)

    logger.info("Split dataset augmentation complete.")


# ============================================================================
# Command-Line Interface
# ============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Augment underrepresented classes in split or raw datasets."
    )

    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze and report current class distribution.",
    )

    parser.add_argument(
        "--augment",
        action="store_true",
        help="Perform augmentation on underrepresented classes.",
    )

    parser.add_argument(
        "--target-size",
        type=int,
        default=None,
        help="Target number of images per class (default: max of current distribution).",
    )

    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Specific classes to augment (e.g., stapler mouse pen).",
    )

    parser.add_argument(
        "--factor",
        type=int,
        default=None,
        help="Augmentation factor: multiply current count by this factor.",
    )

    parser.add_argument(
        "--split-dir",
        type=str,
        default=None,
        help="Directory of already-split dataset to augment (e.g., organized_dataset/train). RECOMMENDED.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["split", "raw"],
        default=None,
        help="Augmentation mode: 'split' (recommended, requires --split-dir) or 'raw' (legacy).",
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=str(AUGMENTED_DIR),
        help="Directory to store augmented images in raw mode (default: raw/augmented).",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    # Parse command-line arguments
    args = parse_args()

    # Determine mode automatically if not specified
    # Split mode is recommended as it prevents data leakage
    if args.mode is None:
        if args.split_dir:
            args.mode = "split"
            logger.info("Auto-detected mode: 'split' (based on --split-dir parameter)")
        else:
            args.mode = "raw"
            logger.info("Auto-detected mode: 'raw' (no --split-dir provided, using legacy mode)")

    # Convert string paths to Path objects
    split_dir_path = Path(args.split_dir) if args.split_dir else None
    output_root_path = Path(args.output_root) if args.output_root else AUGMENTED_DIR

    # Default to analyze if no action specified (safe operation, no changes made)
    if not args.analyze and not args.augment:
        args.analyze = True

    # Action 1: Analyze dataset distribution
    if args.analyze:
        if args.mode == "split" and split_dir_path:
            logger.info(f"Analyzing split directory: {split_dir_path}")
            analyze_and_report_split(split_dir_path)
        else:
            logger.info("Analyzing raw dataset")
        analyze_and_report()

    # Action 2: Perform augmentation
    if args.augment:
        augment_dataset(
            target_size=args.target_size,
            classes=args.classes,
            factor=args.factor,
            splits=None,
            output_root=output_root_path,
            split_dir=split_dir_path,
            mode=args.mode,
        )


def analyze_and_report_split(split_dir: Path) -> None:
    """Analyze and report distribution for a split directory."""
    counts = analyze_raw_distribution(include_augmented=True, split_dir=split_dir)
    totals = aggregate_dataset_counts(counts)

    print("\n" + "=" * 92)
    print(f"SPLIT DATASET CLASS DISTRIBUTION ({split_dir.name})".center(92))
    print("=" * 92)
    print(f"{'Class':<15} {'Original':>15} {'Augmented':>15} {'Total':>15} {'Original %':>15} {'Total %':>10}")
    print("-" * 92)

    if totals["total"] == 0:
        print(f"No images found in {split_dir}")
    else:
        for class_name in sorted(counts.keys()):
            stats = counts[class_name]
            original_pct = (stats["original"] / totals["original"] * 100) if totals["original"] > 0 else 0.0
            total_pct = (stats["total"] / totals["total"] * 100) if totals["total"] > 0 else 0.0
            print(
                f"{class_name:<15} "
                f"{stats['original']:>15} "
                f"{stats['augmented']:>15} "
                f"{stats['total']:>15} "
                f"{original_pct:>14.1f}% "
                f"{total_pct:>9.1f}%"
            )

    print("-" * 92)
    print(
        f"{'TOTAL':<15} "
        f"{totals['original']:>15} "
        f"{totals['augmented']:>15} "
        f"{totals['total']:>15} "
        f"{100.0 if totals['original'] else 0.0:>14.1f}% "
        f"{100.0 if totals['total'] else 0.0:>9.1f}%"
    )
    print("=" * 92 + "\n")


if __name__ == "__main__":
    main()
