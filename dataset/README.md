# Office Object Dataset Project

A comprehensive Python project for building, curating, and augmenting a nine-class office object detection dataset from Open Images V7. This project automates the entire pipeline from downloading raw images to generating balanced augmented datasets ready for training.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset Classes](#dataset-classes)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Building the Dataset](#building-the-dataset)
  - [Augmenting the Dataset](#augmenting-the-dataset)
- [Dataset Statistics](#dataset-statistics)
- [Architecture](#architecture)
- [Augmentation Strategies](#augmentation-strategies)
- [Contributing](#contributing)

---

## 🎯 Overview

This project builds a machine learning dataset for office object detection with the following features:

- **Data Source**: Open Images V7 (Google's large-scale annotated dataset)
- **9 Object Classes**: Book, Bottle, Chair, Keyboard, Mouse, Mug, Pen, Phone, Stapler
- **Automatic Cropping**: Converts bounding boxes to classification crops
- **Class Balancing**: Uses data augmentation to balance underrepresented classes
- **Train/Val Splits**: Automatically organizes data into training and validation sets
- **Quality Control**: Validates image sizes, handles corrupted files, generates reports

---

## 📦 Dataset Classes

| Class | Open Images Label | Open Images ID | Typical Count |
|-------|-------------------|-----------------|---------------|
| Book | Book | /m/0bt__c3 | ~1,791 images |
| Bottle | Bottle | /m/04dr76w | ~2,000 images |
| Chair | Chair | /m/01mzpv | ~2,000 images |
| Keyboard | Computer keyboard | /m/01m2v | ~1,201 images |
| Mouse | Computer mouse | /m/04rmv | ~431 images |
| Mug | Mug | /m/02jvh9 | ~530 images |
| Pen | Pen | /m/0k1tl | ~536 images |
| Phone | Mobile phone | /m/050k8 | ~1,778 images |
| Stapler | Stapler | /m/025fsf | ~34 images ⚠️ |

**Note**: Stapler has significantly fewer images in Open Images, making it an excellent candidate for augmentation.

---

## 📂 Project Structure

```
dataset/
├── README.md                        # This file
├── build_office_dataset.py          # Script to download and crop dataset
├── augment_dataset.py               # Script to augment underrepresented classes
├── dataset_info.json                # Metadata and statistics (auto-generated)
├── augmentation_report.json         # Augmentation statistics (auto-generated)
│
├── raw/                             # Raw downloaded data (not in repo)
│   ├── downloads/                   # Downloaded images from Open Images
│   │   ├── book/images/             # 1,791 raw images
│   │   ├── bottle/images/           # 2,000 raw images
│   │   ├── chair/images/            # 2,000 raw images
│   │   ├── computer keyboard/images/# 1,201 raw images
│   │   ├── computer mouse/images/   # 431 raw images
│   │   ├── mobile phone/images/     # 1,778 raw images
│   │   ├── mug/images/              # 530 raw images
│   │   ├── pen/images/              # 536 raw images
│   │   └── stapler/images/          # 34 raw images
│   └── annotations/                 # CSV annotation files (auto-downloaded)
│       ├── train-annotations-bbox.csv
│       ├── validation-annotations-bbox.csv
│       └── class-descriptions-boxable.csv
│
└── processed/                       # Processed cropped images (ready for training)
    ├── train/                       # Training split
    │   ├── book/                    # ~1,500 cropped images
    │   ├── bottle/
    │   ├── chair/
    │   ├── keyboard/
    │   ├── mouse/
    │   ├── mug/
    │   ├── pen/
    │   ├── phone/
    │   └── stapler/
    └── val/                         # Validation split
        ├── book/                    # ~400 cropped images per class
        ├── bottle/
        ├── chair/
        ├── keyboard/
        ├── mouse/
        ├── mug/
        ├── pen/
        ├── phone/
        └── stapler/
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8+
- pip package manager
- ~50 GB disk space (for raw downloads)
- ~10 GB disk space (for processed dataset)

### Step 1: Set Up Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
# Install required packages
pip install openimages Pillow tqdm albumentations opencv-python

# Alternatively, create and use requirements.txt:
pip install -r requirements.txt
```

### Requirements

Create `requirements.txt` with:

```
openimages
Pillow>=10.0.0
tqdm>=4.66.1
albumentations>=1.3.0
opencv-python>=4.8.0.76
numpy>=2.1.0
```

---

## 📖 Usage

### **Complete 3-Step Workflow**

**Step 1: Build** → **Step 2: Split** → **Step 3: Augment**

#### Step 2: Dataset Organization (Split)

Use `arrange_dataset.py` to split raw data **before** augmentation:

```bash
# 1. Analyze raw data from downloads
python arrange_dataset.py --analyze

# 2. Split into train/val/test (recommended: 80/10/10 for small datasets)
python arrange_dataset.py --arrange --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --copy

# 3. Alternative: 70/15/15 split for larger datasets
python arrange_dataset.py --arrange --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --copy
```

This creates `organized_dataset/` with proper train/val/test splits from raw data only.

**Why 80/10/10?** With only 34 stapler images, a 70/15/15 split gives you just ~5 staplers in val/test - too few for evaluation!

#### Step 1: Building the Dataset (Download)

The `build_office_dataset.py` script handles downloading and processing images from Open Images V7:

#### Stage 1: Download Images

```bash
# Download with default limits (2500 images per class for train, 800 for validation)
python build_office_dataset.py --stage download

# Download with custom limits
python build_office_dataset.py --stage download --max-train 3000 --max-val 1000

# Download only training split
python build_office_dataset.py --stage download --max-train 2000 --max-val 0
```

**Parameters:**
- `--max-train`: Maximum images per class for training split (default: 2500)
- `--max-val`: Maximum images per class for validation split (default: 800)

#### Stage 2: Crop Bounding Boxes

Converts bounding box annotations into cropped classification images.

```bash
# Crop with default targets (1500 train, 400 val per class)
python build_office_dataset.py --stage crop

# Crop with custom targets
python build_office_dataset.py --stage crop --train-target 2000 --val-target 500

# Set minimum crop size to filter very small bounding boxes
python build_office_dataset.py --stage crop --min-crop-size 96
```

**Parameters:**
- `--train-target`: Target number of cropped images per class in train (default: 1500)
- `--val-target`: Target number of cropped images per class in val (default: 400)
- `--min-crop-size`: Minimum width/height in pixels; smaller crops are discarded (default: 96)

#### Stage 3: Verify

Counts final images and verifies each class meets minimum quota.

```bash
python build_office_dataset.py --stage verify
```

#### Full Pipeline

Run all stages in one command:

```bash
# Run download, crop, and verify in sequence
python build_office_dataset.py --stage all

# Skip download if you already have images:
python build_office_dataset.py --stage all --skip-download

# Skip crop if you only want to verify:
python build_office_dataset.py --stage all --skip-crop
```

#### Step 3: Augmenting the Dataset (AFTER Splitting)

**IMPORTANT:** Augment AFTER splitting to prevent data leakage!

The `augment_dataset.py` script works on already-split datasets:

#### Analyze Split Dataset

```bash
# View training set distribution
python augment_dataset.py --analyze --split-dir organized_dataset/train

# View validation set
python augment_dataset.py --analyze --split-dir organized_dataset/val

# View test set
python augment_dataset.py --analyze --split-dir organized_dataset/test
```

#### Standard Augmentation Strategy

```bash
# 1. Augment ALL classes in training to 1600 images
python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 1600

# 2. Augment ONLY tiny classes in validation (stapler, mouse)
python augment_dataset.py --augment --split-dir organized_dataset/val --classes stapler mouse --target-size 200

# 3. Augment ONLY tiny classes in test (stapler, mouse)
python augment_dataset.py --augment --split-dir organized_dataset/test --classes stapler mouse --target-size 200
```

**Why augment val/test for tiny classes?**
- **Stapler**: Only 34 total images → ~3 in val, ~3 in test (too few!)
- **Mouse**: Only 431 total images → ~43 in val, ~43 in test (borderline)
- **Other classes**: 500+ images → sufficient for pure evaluation

#### Alternative: Training Only (Strict)

```bash
# Augment only training set (keeps val/test 100% pure)
python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 1600

# Use this if you can tolerate tiny validation/test sets for stapler/mouse
```

#### Other Augmentation Options

```bash
# Augment to match the largest class automatically
python augment_dataset.py --augment --split-dir organized_dataset/train

# Augment specific classes only
python augment_dataset.py --augment --split-dir organized_dataset/train --classes stapler mouse pen keyboard

# Use augmentation factor (3x current size)
python augment_dataset.py --augment --split-dir organized_dataset/train --factor 3
```

**Parameters:**
- `--split-dir`: **Required** - Directory to augment (e.g., `organized_dataset/train`)
- `--target-size`: Target number of images per class (default: auto-detect max)
- `--classes`: Specific classes to augment (e.g., `stapler mouse pen`)
- `--factor`: Multiply current class size by this factor (e.g., `--factor 3` = 3x)

#### Legacy Mode (Old Workflow - Not Recommended)

```bash
# Old method: augment raw data before splitting (can cause data leakage)
python augment_dataset.py --augment --mode raw --target-size 1500
```

---

## 📊 Dataset Statistics

### Class Distribution (Before Augmentation)

After running the full build pipeline with default parameters:

| Class | Train | Val | Total | Status |
|-------|-------|-----|-------|--------|
| Book | 1,500 | 400 | 1,900 | ✓ Balanced |
| Bottle | 1,500 | 400 | 1,900 | ✓ Balanced |
| Chair | 1,500 | 400 | 1,900 | ✓ Balanced |
| Keyboard | 1,201 | 400 | 1,601 | ⚠️ Below target (train) |
| Mouse | 431 | 331 | 762 | ⚠️ Severely under |
| Mug | 530 | 314 | 844 | ⚠️ Severely under |
| Pen | 536 | 375 | 911 | ⚠️ Severely under |
| Phone | 1,500 | 400 | 1,900 | ✓ Balanced |
| **Stapler** | **34** | **34** | **68** | 🔴 **Critical** |

### Augmentation Impact (Example with --target-size 1500)

```
Before Augmentation:
Total: 9,233 images

After Augmentation (mouse, pen, mug, stapler):
Total: 14,532 images (+5,299 augmented)

Class: stapler
  Before: 34 images (train)
  After:  1,500 images (train)
  Added:  1,466 augmented images (43x)

Class: mouse
  Before: 431 images (train)
  After:  1,500 images (train)
  Added:  1,069 augmented images (2.5x)
```

### Augmentation Report

After running augmentation, check `augmentation_report.json` for detailed statistics:

```json
{
  "before": {
    "train": { "stapler": 34, "mouse": 431, ... },
    "val": { "stapler": 34, "mouse": 331, ... }
  },
  "after": {
    "train": { "stapler": 1500, "mouse": 1500, ... },
    "val": { "stapler": 400, "mouse": 400, ... }
  },
  "totals": {
    "train": { "before": 7800, "after": 12000 },
    "val": { "before": 3200, "after": 3600 }
  }
}
```

---

## 🧠 Architecture

### Build Pipeline (`build_office_dataset.py`)

```
Download Phase:
  └─ openimages.download_dataset() 
     └─ Downloads raw images per class

Crop Phase:
  ├─ _load_annotation_rows() → Read CSV annotations
  ├─ _open_image() → Load downloaded images
  ├─ _crop_box() → Extract bounding box region
  └─ _write_crop() → Save cropped image to processed/

Verify Phase:
  └─ verify_split_counts() → Count and validate
```

### Augmentation Pipeline (`augment_dataset.py`)

```
Analysis Phase:
  └─ analyze_class_distribution() → Count images per class

Augmentation Phase:
  ├─ select_augmentation_pipeline() → Choose strategy per class
  ├─ load_image() → Read image from disk
  ├─ augment_single_image() → Apply transformations
  ├─ is_valid_augmented_image() → Quality check
  └─ save_image() → Write to disk

Reporting Phase:
  ├─ print_distribution_report() → Console output
  └─ save_augmentation_report() → JSON file
```

---

## 🎨 Augmentation Strategies

Different augmentation pipelines are applied based on class rarity:

### Light Augmentation (Well-Represented Classes)
**Applied to**: Book, Bottle, Chair, Phone

```python
- Rotation: ±15°
- Horizontal flip: 30% probability
- Gaussian blur: Small (σ=0-0.2)
- Brightness/Contrast: ±15%
- Noise: Gaussian
```

**Rationale**: These classes have sufficient data; conservative augmentations maintain diversity while preserving realism.

### Moderate Augmentation (Under-Represented)
**Applied to**: Keyboard, Mouse, Pen, Mug

```python
- Rotation: ±25°
- Perspective shift: 5-10%
- Vertical flip: 20% probability
- Elastic deformation
- Gaussian blur: Medium (σ=0-0.3)
- Brightness/Contrast: ±20%
```

**Rationale**: More aggressive transformations create greater diversity.

### Aggressive Augmentation (Critically Under-Represented)
**Applied to**: Stapler (only 34 images!)

```python
- Rotation: ±35°
- Perspective shift: 5-15%
- Shear: ±10°
- Elastic deformation
- Grid distortion
- Motion blur
- Gaussian blur: Larger (σ=0-0.3)
- Brightness/Contrast: ±25%
- Emboss & shadow effects
```

**Rationale**: Extreme diversity needed to prevent overfitting on limited data.

### Why Separate Pipelines?

- **Prevents unrealistic data**: Stapler rotated 35° is still realistic; book in extreme perspective might not be
- **Maximizes training benefit**: More augmentation for scarcer classes, less for abundant ones
- **Reduces overfitting**: Underrepresented classes benefit from greater variation
- **Domain-aware**: Transformations respect office object characteristics

---

## 📝 Workflow Example

### **RECOMMENDED WORKFLOW (Prevents Data Leakage)**

**Build → Split → Augment** - this ensures no data leakage between train/val/test:

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# 2. Install dependencies
pip install -r requirements.txt

# ============================================================================
# STEP 1: BUILD - Download and prepare raw dataset
# ============================================================================

# 3. Download images from Open Images V7 (takes 1-2 hours)
python build_office_dataset.py --stage download --max-train 2500 --max-val 800

# 4. Analyze what we downloaded
python arrange_dataset.py --analyze

# ============================================================================
# STEP 2: SPLIT - Organize into train/val/test (NO augmentation yet!)
# ============================================================================

# 5. Split raw data into train/val/test
#    Recommended: 80/10/10 for small datasets with underrepresented classes
python arrange_dataset.py --arrange --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --copy

# This creates:
# organized_dataset/train/  (~80% of each class)
# organized_dataset/val/    (~10% of each class)
# organized_dataset/test/   (~10% of each class)

# ============================================================================
# STEP 3: AUGMENT - Balance underrepresented classes in TRAINING ONLY
# ============================================================================

# 6. Analyze training set before augmentation
python augment_dataset.py --analyze --split-dir organized_dataset/train

# 7a. Augment ALL classes in training set to 1600 images each
python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 1600

# 7b. Augment underrepresented classes in validation (stapler, mouse only)
#     This is acceptable because these classes have <100 original images
python augment_dataset.py --augment --split-dir organized_dataset/val --classes stapler mouse --target-size 200

# 7c. Augment underrepresented classes in test (stapler, mouse only)
python augment_dataset.py --augment --split-dir organized_dataset/test --classes stapler mouse --target-size 200

# 8. Verify final distribution across all splits
python augment_dataset.py --analyze --split-dir organized_dataset/train
python augment_dataset.py --analyze --split-dir organized_dataset/val
python augment_dataset.py --analyze --split-dir organized_dataset/test

# ============================================================================
# READY FOR TRAINING!
# ============================================================================
# Your dataset is now ready for image classification model training:
# - Total per class: ~2000 images (1600 train + 200 val + 200 test)
# - Training set: All classes augmented as needed
# - Val/Test sets: Large classes pure, tiny classes augmented
# - NO data leakage between splits!
```

**Key Points:**
- **Stapler (34 images)** and **Mouse (431 images)** need augmentation in ALL splits
- **Other classes** (Book, Bottle, Chair, Keyboard, Mug, Pen, Phone) stay pure in val/test
- Val/test augmentation for tiny classes is justified to enable meaningful evaluation

### **Legacy Workflow (Old Method - Not Recommended)**

If you need the old workflow (augment before splitting):

```bash
# This can cause data leakage - use only if you understand the risks
python augment_dataset.py --augment --mode raw --target-size 1500
```

---

## ⚙️ Configuration

### Modifying Class Specs

Edit `CLASS_SPECS` in `build_office_dataset.py`:

```python
CLASS_SPECS: Dict[str, ClassSpec] = {
    "pen": ClassSpec("pen", "Pen", "/m/0k1tl"),
    "stapler": ClassSpec("stapler", "Stapler", "/m/025fsf"),
    # ... etc
}
```

Fields:
- `name`: Canonical name (directory name)
- `openimages_label`: Label as recognized by Open Images
- `openimages_id`: Open Images entity ID
- `aliases`: Alternative names (optional)

### Augmentation Customization

Modify augmentation pipelines in `augment_dataset.py`:

```python
def get_aggressive_augmentation() -> A.Compose:
    return A.Compose([
        A.Rotate(limit=35, p=0.8, border_mode=cv2.BORDER_REFLECT_101),
        # Add or remove augmentations here
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
    ])
```

---

## 🐛 Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'openimages'`

**Solution**: Install openimages package:
```bash
pip install openimages
```

### Issue: Download stuck or very slow

**Solution**: 
- Check internet connection
- Reduce `--max-train` and `--max-val`
- Run specific classes only (modify script)

### Issue: Very few images for some classes

**This is expected!** Open Images has class imbalance. Solutions:
1. Use augmentation (see Augmentation section)
2. Increase download limits: `--max-train 5000`
3. Use alternative datasets (COCO, ImageNet)

### Issue: Augmented images look unrealistic

**Solution**: Adjust augmentation parameters:
```python
# Reduce rotation, perspective, etc.
A.Rotate(limit=10, p=0.5)  # Was 35
A.Perspective(scale=(0.03, 0.08), p=0.3)  # Was 0.05-0.15
```

### Issue: Out of disk space

**Solution**: 
- Process one class at a time
- Delete raw downloads after cropping: `rm -rf raw/downloads`
- Use external storage

---

## 📈 Performance Tips

### Speed Up Downloads
```bash
# Download fewer images per class
python build_office_dataset.py --stage download --max-train 1000 --max-val 300
```

### Speed Up Augmentation
```bash
# Augment fewer classes
python augment_dataset.py --augment --split-dir organized_dataset/train --classes stapler mouse pen

# Use lower target
python augment_dataset.py --augment --split-dir organized_dataset/train --target-size 1000
```

### Optimize Disk Usage
```bash
# After organizing, you can delete raw data
rm -rf raw/downloads
rm -rf raw/augmented  # Only if using new workflow

# Keep only organized_dataset/ folder for training
```

---

## 📚 Understanding the Dataset

### Why Split First, Then Augment?

**The Problem:** If you augment before splitting, you can get data leakage:
```
❌ BAD:
raw/stapler_001.jpg → goes to TRAIN
raw/stapler_aug_001.jpg (augmented from stapler_001.jpg) → goes to TEST

The model sees variations of the same image in both train and test!
```

**The Solution:** Split first, then augment only training:
```
✓ GOOD:
1. Split raw data: stapler_001.jpg → TRAIN
2. Augment training only: create stapler_aug_001.jpg in TRAIN
3. Val/test remain pure with unseen data
```

This ensures:
- **No data leakage** between splits
- **Accurate evaluation** on truly unseen data
- **Better generalization** in production

### Why Different Download Counts?

The script's behavior is driven by **Open Images V7 data availability**:

- **Abundant classes** (Book, Bottle, Chair, Phone): 1,700+ labeled instances each
- **Moderate classes** (Keyboard, Pen, Mug): 500-1,200 instances
- **Rare class** (Stapler): Only ~34 labeled instances
- The `limit` parameter caps downloads per class, but won't create data that doesn't exist

This is why augmentation is critical for rare classes!

### Bounding Box to Crop Conversion

The cropping process:
1. Reads bounding box coordinates from CSV annotations
2. Normalizes coordinates (0.0 to 1.0 scale)
3. Converts to pixel coordinates
4. Crops image to bounding box region
5. Discards crops smaller than `--min-crop-size`

This creates a **classification dataset from object detection annotations**.

---

## 📄 Output Files

### `dataset_info.json`
Metadata about the dataset:
- Class names and Open Images IDs
- Train/val split counts
- Minimum images per class target
- Source and license information

### `augmentation_report.json`
Augmentation statistics:
- Before/after counts per class
- Total images added
- Per-split summaries

---

## 🔗 Resources

- **Open Images V7**: https://storage.googleapis.com/openimages/web/index.html
- **Albumentations**: https://albumentations.ai/
- **OpenCV**: https://opencv.org/
- **Open Images Downloader**: https://github.com/openimages/dataset

---

## 📝 License

This project uses the **Open Images V7 dataset**, which is licensed under **CC BY 4.0**.

See: https://storage.googleapis.com/openimages/web/index.html

---

## 🤝 Contributing

To extend or modify this project:

1. Add new classes to `CLASS_SPECS`
2. Customize augmentation pipelines in `augment_dataset.py`
3. Modify cropping logic in `build_office_dataset.py`
4. Test with `--analyze` before full runs

---

## ❓ FAQ

**Q: Can I use this dataset for commercial purposes?**  
A: Open Images V7 is CC BY 4.0, so yes, but you must attribute Google.

**Q: How long does the full pipeline take?**  
A: ~2-3 hours total (1-2 hours download, 30 min splitting, 30-60 min augment)

**Q: What's the difference between the old and new workflow?**  
A: **New (recommended):** Split first, augment training only = no data leakage  
**Old (legacy):** Augment first, then split = risk of data leakage

**Q: Can I add more classes?**  
A: Yes, modify `CLASS_SPECS` in `build_office_dataset.py` and `CLASS_DIRECTORY_ALIASES` in both scripts.

**Q: What's the minimum disk space needed?**  
A: ~60 GB while processing (raw downloads + organized), ~10-15 GB final (organized_dataset only)

**Q: Should I augment validation and test sets?**  
A: **Generally NO**, but there's an exception:
- **Large classes** (Book, Bottle, Chair, etc.): Keep val/test pure
- **Tiny classes** (Stapler: 34 images, Mouse: 431 images): Augment val/test too
- With 80/10/10 split, stapler gets only ~3 images in val and ~3 in test - too few!
- Augmenting tiny classes in val/test is acceptable and necessary for meaningful evaluation

**Q: Can I use this workflow with other datasets?**  
A: Absolutely! Use `arrange_dataset.py` and `augment_dataset.py` with any image classification dataset.

---

**Created**: 2025
**Python**: 3.8+  
**Last Updated**: October 2025
