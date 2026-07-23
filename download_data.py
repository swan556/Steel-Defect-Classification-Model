"""
NEU Surface Defect Database Downloader.

Downloads and organizes the NEU-CLS (Classification) dataset into an
ImageFolder-compatible directory structure:
    data/NEU-CLS/{Crazing, Inclusion, Patches, Pitted_Surface, Rolled-in_Scale, Scratches}/

Dataset source: Kaggle (kaustubhdikshit/neu-surface-defect-database)
No API key needed — kagglehub handles public datasets automatically.
"""

import os
import sys
import shutil
from pathlib import Path

# The 6 defect classes in the NEU dataset
DEFECT_CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted_Surface",
    "Rolled-in_Scale",
    "Scratches",
]

DATA_DIR = Path("data")
EXTRACT_DIR = DATA_DIR / "NEU-CLS"


def organize_into_class_folders(source_path: Path):
    """
    The Kaggle download may have images in nested directories.
    This function finds all images and organizes them into class folders
    based on their filename prefix (e.g., 'Crazing_1.bmp' -> Crazing/).
    """
    # Find all image files recursively
    image_files = []
    for ext in ("*.bmp", "*.jpg", "*.png", "*.jpeg"):
        image_files.extend(source_path.rglob(ext))

    if not image_files:
        print("ERROR: No image files found in downloaded data!")
        return False

    print(f"  Found {len(image_files)} images. Organizing into class folders...")

    # Create class directories
    for cls_name in DEFECT_CLASSES:
        (EXTRACT_DIR / cls_name).mkdir(parents=True, exist_ok=True)

    moved = 0
    for img_path in image_files:
        fname = img_path.name
        # Match filename to class (e.g., "Crazing_1.bmp" -> "Crazing")
        for cls_name in DEFECT_CLASSES:
            # Check both exact prefix and normalized (no underscores/hyphens)
            normalized_cls = cls_name.lower().replace("_", "").replace("-", "")
            normalized_fname = fname.lower().replace("_", "").replace("-", "")
            if normalized_fname.startswith(normalized_cls) or fname.lower().startswith(cls_name.lower()):
                dest = EXTRACT_DIR / cls_name / fname
                if img_path.resolve() != dest.resolve():
                    shutil.copy2(str(img_path), str(dest))
                moved += 1
                break

    print(f"  Organized {moved} images into {len(DEFECT_CLASSES)} class folders.")
    return moved > 0


def verify_dataset() -> bool:
    """Verify the dataset is properly organized with all 6 classes."""
    if not EXTRACT_DIR.exists():
        return False

    print("\nDataset Verification:")
    print("-" * 40)
    total = 0
    all_ok = True
    for cls_name in DEFECT_CLASSES:
        cls_dir = EXTRACT_DIR / cls_name
        if cls_dir.exists():
            count = len([f for f in cls_dir.iterdir() if f.is_file()])
            total += count
            status = "✓" if count > 0 else "✗"
            print(f"  {status} {cls_name:20s} — {count:4d} images")
            if count == 0:
                all_ok = False
        else:
            print(f"  ✗ {cls_name:20s} — MISSING")
            all_ok = False

    print("-" * 40)
    print(f"  Total: {total} images")
    return all_ok and total > 0


def main():
    """Main download and setup pipeline."""
    print("=" * 60)
    print("  NEU Surface Defect Database — Downloader")
    print("=" * 60)

    # Check if dataset already exists
    if verify_dataset():
        print("\n✓ Dataset already downloaded and verified. Skipping.")
        return

    # Download via kagglehub
    try:
        import kagglehub
    except ImportError:
        print("ERROR: kagglehub not installed. Run: pip install kagglehub")
        sys.exit(1)

    print("\nDownloading NEU-CLS dataset from Kaggle...")
    try:
        download_path = kagglehub.dataset_download("kaustubhdikshit/neu-surface-defect-database")
        print(f"  Downloaded to: {download_path}")
    except Exception as e:
        print(f"\nERROR: Download failed: {e}")
        print("\nManual download instructions:")
        print("  1. Go to: https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database")
        print("  2. Download and extract to: data/NEU-CLS/")
        print(f"  3. Ensure class folders exist: {', '.join(DEFECT_CLASSES)}")
        sys.exit(1)

    # Organize downloaded files into ImageFolder structure
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    source = Path(download_path)
    organize_into_class_folders(source)

    # Verify
    if verify_dataset():
        print("\n✓ Dataset ready for training!")
        print(f"  Path: {EXTRACT_DIR.resolve()}")
    else:
        print("\n✗ Dataset verification failed. Please check the data directory.")
        sys.exit(1)


if __name__ == "__main__":
    main()
