"""Script to split raw dataset into train/val/test splits for ConvNeXt training.

IMPORTANT: This script follows best practices to prevent data leakage:
1. Splits ONLY raw/downloads data into train/val/test
2. Augmentation should be done AFTER splitting (use augment_dataset.py on the splits)
3. Keeps validation and test sets pure (no augmented data)

This workflow ensures:
- No data leakage between train/val/test
- Validation and test sets represent real-world data
- Augmentation only enhances training data

The output directory structure will be:
    organized_dataset/
    ├── train/
    │   ├── book/
    │   ├── bottle/
    │   └── ... (9 classes)
    ├── val/
    │   ├── book/
    │   ├── bottle/
    │   └── ... (9 classes)
    └── test/
        ├── book/
        ├── bottle/
        └── ... (9 classes)

Recommended Workflow::

    # Step 1: Split raw data into train/val/test (this script)
    python arrange_dataset.py --arrange

    # Step 2: Augment ONLY the training set (augment_dataset.py)
    python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 2000

Usage examples::

    # 1) Analyze current raw dataset distribution (no changes made)
    python arrange_dataset.py --analyze

    # 2) Create train/val/test split with default ratios (70% train, 15% val, 15% test)
    python arrange_dataset.py --arrange

    # 3) Custom split ratios (80/10/10 is common for smaller datasets)
    python arrange_dataset.py --arrange --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1

    # 4) Copy files instead of symlinks (safer on Windows)
    python arrange_dataset.py --arrange --copy

    # 5) Specify custom output directory
    python arrange_dataset.py --arrange --output-dir my_training_data
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# Class directory mapping (canonical name -> possible directory names in downloads)
# This handles cases where Open Images uses different directory names than our internal names
# Some classes have aliases (e.g., "keyboard" vs "computer keyboard") to match actual folder names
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

# Image file patterns to recognize - supports common image formats
IMAGE_PATTERNS: Tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png")

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# Image Discovery Functions
# ============================================================================

def find_image_files(directory: Path) -> List[Path]:
    """Return a sorted list of image files contained in ``directory``.
    
    The search is recursive and limited to ``IMAGE_PATTERNS``. Returns
    fully resolved paths to avoid duplicates.
    """
    # Return empty list if directory doesn't exist
    if not directory.exists():
        return []

    # Search recursively for all image patterns
    files = []
    for pattern in IMAGE_PATTERNS:
        files.extend(directory.rglob(pattern))

    # Use resolve() to convert to absolute paths and filter out non-files
    # This helps avoid duplicate entries when paths reference the same file
    unique_files = {path.resolve() for path in files if path.is_file()}
    return sorted(unique_files)


def gather_class_download_files(class_name: str) -> List[Path]:
    """Collect all image files for ``class_name`` from the downloads directory."""
    # Get the list of possible directory names for this class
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
    return unique_files


def gather_class_augmented_files(class_name: str) -> List[Path]:
    """Return augmented images for ``class_name`` from the augmented directory."""
    return find_image_files(AUGMENTED_DIR / class_name)


def gather_class_files(class_name: str, sources: List[str] = None) -> List[Path]:
    """Gather all image files for a class from specified sources.
    
    Args:
        class_name: The class identifier (e.g., 'stapler')
        sources: List of sources to include. Options: 'downloads', 'augmented'.
                If None, uses ONLY 'downloads' (best practice to prevent data leakage).
    
    Returns:
        Sorted list of unique file paths.
    """
    # Default to downloads only to follow best practice: split first, then augment
    # This prevents data leakage between train/val/test sets
    if sources is None:
        sources = ["downloads"]  # Default to downloads only for proper split-then-augment workflow

    files: List[Path] = []
    
    # Gather files from downloads directory
    if "downloads" in sources:
        files.extend(gather_class_download_files(class_name))
    
    # Gather files from augmented directory
    if "augmented" in sources:
        files.extend(gather_class_augmented_files(class_name))

    # Remove duplicates by filename while preserving order
    # Use filename as key since augmented images might be duplicates of original downloads
    unique_files = {}
    for file_path in files:
        key = file_path.name
        unique_files[key] = file_path
    
    return sorted(unique_files.values())


# ============================================================================
# Analysis and Reporting
# ============================================================================

def analyze_dataset(sources: List[str] = None) -> Dict[str, Dict[str, int]]:
    """Analyze the current dataset distribution across sources.
    
    Args:
        sources: List of sources to analyze ('downloads', 'augmented').
                If None, analyzes downloads only (recommended for splitting).
    
    Returns:
        Mapping of class name to counts from each source and total.
    """
    # Default to downloads only for analysis (recommended before splitting)
    if sources is None:
        sources = ["downloads"]  # Default to downloads only

    distribution: Dict[str, Dict[str, int]] = {}
    
    # Count files for each class
    for class_name in CLASS_DIRECTORY_ALIASES.keys():
        # Get individual counts from each source
        download_files = (
            gather_class_download_files(class_name) if "downloads" in sources else []
        )
        augmented_files = (
            gather_class_augmented_files(class_name) if "augmented" in sources else []
        )
        
        # Count unique files (accounting for potential duplicates across sources)
        all_files = gather_class_files(class_name, sources)
        
        # Store counts for this class
        distribution[class_name] = {
            "downloads": len(download_files),
            "augmented": len(augmented_files),
            "total": len(all_files),
        }

    return distribution


def print_analysis_report(distribution: Dict[str, Dict[str, int]]) -> None:
    """Pretty-print the dataset analysis."""
    # Print header
    print("\n" + "=" * 100)
    print("DATASET ANALYSIS REPORT".center(100))
    print("=" * 100)
    
    # Print column headers
    header = f"{'Class':<15} {'Downloads':>15} {'Augmented':>15} {'Total':>15} {'%':>10}"
    print(header)
    print("-" * 100)
    
    # Calculate totals across all classes
    total_downloads = sum(d.get("downloads", 0) for d in distribution.values())
    total_augmented = sum(d.get("augmented", 0) for d in distribution.values())
    total_all = sum(d.get("total", 0) for d in distribution.values())
    
    # Print per-class statistics
    for class_name in sorted(distribution.keys()):
        stats = distribution[class_name]
        # Calculate percentage of total dataset
        pct = (stats["total"] / total_all * 100) if total_all > 0 else 0.0
        print(
            f"{class_name:<15} "
            f"{stats['downloads']:>15} "
            f"{stats['augmented']:>15} "
            f"{stats['total']:>15} "
            f"{pct:>9.1f}%"
        )
    
    # Print totals
    print("-" * 100)
    print(
        f"{'TOTAL':<15} "
        f"{total_downloads:>15} "
        f"{total_augmented:>15} "
        f"{total_all:>15} "
        f"{100.0:>9.1f}%"
    )
    print("=" * 100 + "\n")


# ============================================================================
# Dataset Splitting
# ============================================================================

def create_train_val_test_split(
    files: List[Path],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[List[Path], List[Path], List[Path]]:
    """Split files into train, validation, and test sets.
    
    Args:
        files: List of file paths to split.
        train_ratio: Fraction for training (default 0.7).
        val_ratio: Fraction for validation (default 0.15).
        test_ratio: Fraction for testing (default 0.15).
        random_seed: Random seed for reproducibility.
    
    Returns:
        Tuple of (train_files, val_files, test_files).
    """
    # Validate that ratios sum to approximately 1.0
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.99 <= total_ratio <= 1.01):  # Allow small floating-point error
        raise ValueError(
            f"Ratios must sum to 1.0, got {total_ratio}. "
            f"train={train_ratio}, val={val_ratio}, test={test_ratio}"
        )
    
    # Shuffle files deterministically using seed for reproducibility
    rng = np.random.RandomState(random_seed)
    indices = rng.permutation(len(files))
    shuffled_files = [files[i] for i in indices]
    
    # Calculate split indices (using int to ensure whole numbers)
    # Remaining files (if any) go to test due to rounding
    train_count = int(len(shuffled_files) * train_ratio)
    val_count = int(len(shuffled_files) * val_ratio)
    
    # Split the shuffled files into three sets
    train_files = shuffled_files[:train_count]
    val_files = shuffled_files[train_count : train_count + val_count]
    test_files = shuffled_files[train_count + val_count :]
    
    return train_files, val_files, test_files


# ============================================================================
# Dataset Organization
# ============================================================================

def organize_dataset(
    output_root: Path = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    sources: List[str] = None,
    use_copy: bool = False,
    random_seed: int = 42,
) -> Dict[str, Dict[str, int]]:
    """Organize images into train/val/test splits.
    
    Args:
        output_root: Root directory for organized dataset.
                    Default: ROOT_DIR / "organized_dataset"
        train_ratio: Fraction for training (default 0.7).
        val_ratio: Fraction for validation (default 0.15).
        test_ratio: Fraction for testing (default 0.15).
        sources: List of sources to use ('downloads', 'augmented').
                If None, uses 'downloads' only (recommended to prevent data leakage).
        use_copy: If True, copies files. If False, creates symlinks (default).
        random_seed: Random seed for reproducibility.
    
    Returns:
        Mapping of split to class to count of images organized.
    """
    # Set default output directory if not specified
    if output_root is None:
        output_root = ROOT_DIR / "organized_dataset"
    
    output_root = Path(output_root)
    
    # Default to downloads only to prevent data leakage
    # Best practice: split raw data first, then augment only training set
    if sources is None:
        sources = ["downloads"]  # Default to downloads only
        logger.info("Using default source: downloads only (best practice for split-then-augment)")
    
    logger.info(f"Organizing dataset into {output_root}")
    logger.info(f"Split ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    logger.info(f"Sources: {sources}")
    logger.info(f"File operation: {'copy' if use_copy else 'symlink'}")
    
    # Create output directory structure: organized_dataset/train|val|test/<class_name>/
    output_root.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val", "test"]
    for split in splits:
        for class_name in CLASS_DIRECTORY_ALIASES.keys():
            (output_root / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Track counts for each split and class
    counts: Dict[str, Dict[str, int]] = {split: {} for split in splits}
    
    # Process each class
    for class_name in sorted(CLASS_DIRECTORY_ALIASES.keys()):
        logger.info(f"Processing class: {class_name}")
        
        # Gather all files for this class from specified sources
        all_files = gather_class_files(class_name, sources)
        
        # Skip if no files found
        if not all_files:
            logger.warning(f"No images found for class '{class_name}'")
            for split in splits:
                counts[split][class_name] = 0
            continue
        
        # Split files into train/val/test using specified ratios
        train_files, val_files, test_files = create_train_val_test_split(
            all_files,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
        )
        
        # Organize files into appropriate directories
        split_files = {
            "train": train_files,
            "val": val_files,
            "test": test_files,
        }
        
        # Copy or symlink files to target directories
        for split_name, files in split_files.items():
            output_dir = output_root / split_name / class_name
            counts[split_name][class_name] = 0
            
            for src_file in tqdm(files, desc=f"  {split_name}/{class_name}", leave=False):
                dst_file = output_dir / src_file.name
                
                # Skip if file already exists (allows re-running script safely)
                if dst_file.exists():
                    logger.debug(f"File already exists, skipping: {dst_file}")
                    counts[split_name][class_name] += 1
                    continue
                
                try:
                    if use_copy:
                        # Copy file completely (more portable, uses more disk space)
                        shutil.copy2(src_file, dst_file)
                    else:
                        # Try to create symlink (efficient, saves disk space)
                        try:
                            dst_file.symlink_to(src_file)
                        except OSError as e:
                            # Fall back to copy if symlink fails (Windows may require admin rights)
                            logger.debug(f"Symlink failed for {src_file}, falling back to copy: {e}")
                            shutil.copy2(src_file, dst_file)
                    
                    counts[split_name][class_name] += 1
                except Exception as e:
                    logger.error(f"Failed to process {src_file}: {e}")
    
    return counts


def print_organization_report(
    counts: Dict[str, Dict[str, int]],
    ratios: Tuple[float, float, float],
) -> None:
    """Pretty-print the organization results."""
    # Print header
    print("\n" + "=" * 110)
    print("DATASET ORGANIZATION REPORT".center(110))
    print("=" * 110)
    
    # Display expected vs actual ratios
    expected_ratios = f"Train: {ratios[0]:.0%}, Val: {ratios[1]:.0%}, Test: {ratios[2]:.0%}"
    print(f"Split Ratios: {expected_ratios}\n")
    
    # Print column headers
    header = f"{'Class':<15} {'Train':>15} {'Val':>15} {'Test':>15} {'Total':>15}"
    print(header)
    print("-" * 110)
    
    # Track totals across all classes
    totals = {"train": 0, "val": 0, "test": 0, "total": 0}
    
    # Print per-class statistics
    for class_name in sorted(counts["train"].keys()):
        train_count = counts["train"].get(class_name, 0)
        val_count = counts["val"].get(class_name, 0)
        test_count = counts["test"].get(class_name, 0)
        class_total = train_count + val_count + test_count
        
        print(
            f"{class_name:<15} "
            f"{train_count:>15} "
            f"{val_count:>15} "
            f"{test_count:>15} "
            f"{class_total:>15}"
        )
        
        # Accumulate totals
        totals["train"] += train_count
        totals["val"] += val_count
        totals["test"] += test_count
        totals["total"] += class_total
    
    # Print totals
    print("-" * 110)
    print(
        f"{'TOTAL':<15} "
        f"{totals['train']:>15} "
        f"{totals['val']:>15} "
        f"{totals['test']:>15} "
        f"{totals['total']:>15}"
    )
    
    # Calculate and display actual ratios achieved (may differ slightly due to rounding)
    if totals["total"] > 0:
        actual_ratios = (
            totals["train"] / totals["total"],
            totals["val"] / totals["total"],
            totals["test"] / totals["total"],
        )
        print("\n" + "-" * 110)
        print(
            f"Actual Ratios: "
            f"Train: {actual_ratios[0]:.1%}, Val: {actual_ratios[1]:.1%}, Test: {actual_ratios[2]:.1%}"
        )
    
    print("=" * 110 + "\n")


def save_organization_metadata(
    counts: Dict[str, Dict[str, int]],
    output_root: Path,
    ratios: Tuple[float, float, float],
    sources: List[str],
) -> None:
    """Save organization metadata to JSON."""
    # Build metadata dictionary with all organization details
    metadata = {
        "output_directory": str(output_root),
        "split_ratios": {
            "train": ratios[0],
            "val": ratios[1],
            "test": ratios[2],
        },
        "sources": sources,
        "counts": {
            split: counts[split]
            for split in ["train", "val", "test"]
        },
        "totals": {
            split: sum(counts[split].values())
            for split in ["train", "val", "test"]
        },
    }
    
    # Save metadata to JSON file for record-keeping
    metadata_path = output_root / "dataset_organization.json"
    try:
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to {metadata_path}")
    except Exception as e:
        logger.error(f"Failed to save metadata: {e}")


# ============================================================================
# Command-Line Interface
# ============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Organize dataset into train/val/test splits for model training."
    )
    
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze and report current dataset distribution (no changes made).",
    )
    
    parser.add_argument(
        "--arrange",
        action="store_true",
        help="Create train/val/test splits and organize dataset.",
    )
    
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of images for training (default: 0.7).",
    )
    
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction of images for validation (default: 0.15).",
    )
    
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Fraction of images for testing (default: 0.15).",
    )
    
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["downloads", "augmented"],
        default=None,
        help="Data sources to use (default: 'downloads' only, recommended to prevent data leakage).",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for organized dataset (default: ./organized_dataset).",
    )
    
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of creating symlinks (uses more disk but more portable).",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42).",
    )
    
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    # Parse command-line arguments
    args = parse_args()
    
    # Default to analyze if no action specified (safe operation, no changes made)
    if not args.analyze and not args.arrange:
        args.analyze = True
    
    # Action 1: Analyze dataset distribution
    if args.analyze:
        logger.info("Analyzing dataset distribution...")
        distribution = analyze_dataset(sources=args.sources)
        print_analysis_report(distribution)
    
    # Action 2: Organize dataset into train/val/test splits
    if args.arrange:
        logger.info("Organizing dataset into train/val/test splits...")
        
        # Validate that split ratios sum to 1.0
        total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
        if not (0.99 <= total_ratio <= 1.01):
            raise ValueError(
                f"Ratios must sum to 1.0, got {total_ratio}. "
                f"train={args.train_ratio}, val={args.val_ratio}, test={args.test_ratio}"
            )
        
        # Perform the dataset organization
        counts = organize_dataset(
            output_root=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            sources=args.sources,
            use_copy=args.copy,
            random_seed=args.seed,
        )
        
        # Display results report
        output_root = Path(args.output_dir) if args.output_dir else ROOT_DIR / "organized_dataset"
        print_organization_report(
            counts,
            (args.train_ratio, args.val_ratio, args.test_ratio),
        )
        
        # Save metadata file for future reference
        save_organization_metadata(
            counts,
            output_root,
            (args.train_ratio, args.val_ratio, args.test_ratio),
            args.sources or ["downloads", "augmented"],
        )
        
        logger.info(f"Dataset organization complete! Output: {output_root}")


if __name__ == "__main__":
    main()
