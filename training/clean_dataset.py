from pathlib import Path
from PIL import Image
import shutil

# ============================================================
# FITGUIDE AI - DATASET CLEANING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
CLEANED_DIR = BASE_DIR / "cleaned_dataset"

SPLITS = ["train", "valid", "test"]

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def check_image(image_path):
    """
    Check whether an image can be opened and verified.
    Returns True if valid, False otherwise.
    """
    try:
        with Image.open(image_path) as img:
            img.verify()

        # Open again after verify to make sure it is readable.
        with Image.open(image_path) as img:
            img.load()

        return True

    except Exception:
        return False


def clean_dataset():
    print("=" * 60)
    print("FITGUIDE AI - DATASET CLEANING")
    print("=" * 60)

    if not DATASET_DIR.exists():
        print(f"\nERROR: Dataset folder not found:")
        print(DATASET_DIR)
        return

    total_images = 0
    valid_images = 0
    invalid_images = 0
    unsupported_files = 0
    empty_classes = 0

    invalid_files = []

    for split in SPLITS:

        split_dir = DATASET_DIR / split

        if not split_dir.exists():
            print(f"\nWARNING: '{split}' folder not found.")
            continue

        print(f"\n{'-' * 60}")
        print(f"Checking: {split.upper()}")
        print(f"{'-' * 60}")

        class_dirs = sorted(
            [folder for folder in split_dir.iterdir() if folder.is_dir()]
        )

        print(f"Classes found: {len(class_dirs)}")

        for class_dir in class_dirs:

            image_files = [
                file for file in class_dir.iterdir()
                if file.is_file()
            ]

            class_valid = 0
            class_invalid = 0

            for image_path in image_files:

                total_images += 1

                if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    unsupported_files += 1
                    invalid_files.append(
                        (split, class_dir.name, image_path.name, "Unsupported format")
                    )
                    continue

                if check_image(image_path):
                    valid_images += 1
                    class_valid += 1
                else:
                    invalid_images += 1
                    class_invalid += 1

                    invalid_files.append(
                        (split, class_dir.name, image_path.name, "Corrupt/unreadable")
                    )

            if class_valid == 0:
                empty_classes += 1

            print(
                f"{class_dir.name[:40]:40} "
                f"Valid: {class_valid:4} | "
                f"Invalid: {class_invalid:3}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n")
    print("=" * 60)
    print("DATASET CLEANING REPORT")
    print("=" * 60)

    print(f"Total files checked     : {total_images}")
    print(f"Valid images            : {valid_images}")
    print(f"Invalid/corrupt images  : {invalid_images}")
    print(f"Unsupported files       : {unsupported_files}")
    print(f"Empty classes           : {empty_classes}")

    # ========================================================
    # SAVE REPORT
    # ========================================================

    report_path = BASE_DIR / "dataset_cleaning_report.txt"

    with open(report_path, "w", encoding="utf-8") as report:

        report.write("FITGUIDE AI - DATASET CLEANING REPORT\n")
        report.write("=" * 60 + "\n\n")

        report.write(f"Total files checked    : {total_images}\n")
        report.write(f"Valid images           : {valid_images}\n")
        report.write(f"Invalid images         : {invalid_images}\n")
        report.write(f"Unsupported files      : {unsupported_files}\n")
        report.write(f"Empty classes          : {empty_classes}\n\n")

        if invalid_files:
            report.write("INVALID FILES\n")
            report.write("-" * 60 + "\n")

            for split, class_name, filename, reason in invalid_files:
                report.write(
                    f"{split} | {class_name} | "
                    f"{filename} | {reason}\n"
                )

    print(f"\nReport saved to:")
    print(report_path)

    print("\nCleaning scan completed successfully.")


if __name__ == "__main__":
    clean_dataset()
