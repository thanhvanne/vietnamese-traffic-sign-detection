import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "data" / "raw_vnts" / "archive"
IMAGES_DIR = ARCHIVE_DIR / "images"
LABELS_DIR = ARCHIVE_DIR / "labels"
CLASSES_VIE_PATH = ARCHIVE_DIR / "classes_vie.txt"
CLASSES_CODE_PATH = ARCHIVE_DIR / "classes.txt"
OUT_CSV = REPO_ROOT / "outputs" / "vnts_class_stats.csv"

MIN_SIZE_PX = 30
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if not ARCHIVE_DIR.exists():
        raise FileNotFoundError(f"Dataset archive not found at: {ARCHIVE_DIR}")

    vie_names = load_lines(CLASSES_VIE_PATH)
    code_names = load_lines(CLASSES_CODE_PATH)

    image_files = [
        p for p in IMAGES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]
    image_files.sort()

    total_images = len(image_files)
    images_with_label_file = 0
    total_boxes = 0
    total_valid_boxes = 0

    total_counts = defaultdict(int)
    valid_counts = defaultdict(int)
    valid_images = defaultdict(set)
    valid_widths = defaultdict(list)
    valid_heights = defaultdict(list)

    for img_path in image_files:
        rel = img_path.relative_to(IMAGES_DIR)
        lbl_path = (LABELS_DIR / rel).with_suffix(".txt")
        if not lbl_path.exists():
            # Fallback: flat lookup by stem
            lbl_path = LABELS_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        images_with_label_file += 1
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue

        with Image.open(img_path) as im:
            img_w, img_h = im.size

        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            bw = float(parts[3])
            bh = float(parts[4])

            w_px = round(bw * img_w)
            h_px = round(bh * img_h)

            total_boxes += 1
            total_counts[cls_id] += 1

            if w_px >= MIN_SIZE_PX and h_px >= MIN_SIZE_PX:
                total_valid_boxes += 1
                valid_counts[cls_id] += 1
                valid_images[cls_id].add(str(rel))
                valid_widths[cls_id].append(w_px)
                valid_heights[cls_id].append(h_px)

    num_classes = max(len(vie_names), len(code_names), (max(total_counts.keys()) + 1) if total_counts else 0)
    rows = []
    for cid in range(num_classes):
        v_name = vie_names[cid] if cid < len(vie_names) else f"Class_{cid}"
        c_name = code_names[cid] if cid < len(code_names) else ""
        ws = valid_widths[cid]
        hs = valid_heights[cid]
        med_w = round(statistics.median(ws), 1) if ws else 0
        med_h = round(statistics.median(hs), 1) if hs else 0
        rows.append({
            "class_id": cid,
            "code": c_name,
            "vietnamese_name": v_name,
            "total_boxes": total_counts[cid],
            "valid_30x30_boxes": valid_counts[cid],
            "images_with_valid": len(valid_images[cid]),
            "median_w_px": med_w,
            "median_h_px": med_h,
        })

    rows.sort(key=lambda r: r["valid_30x30_boxes"], reverse=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "code",
                "vietnamese_name",
                "total_boxes",
                "valid_30x30_boxes",
                "images_with_valid",
                "median_w_px",
                "median_h_px",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Total images: {total_images}")
    print(f"Images with label file: {images_with_label_file}")
    print(f"Total bounding boxes: {total_boxes}")
    print(f"Valid boxes (>= {MIN_SIZE_PX}x{MIN_SIZE_PX} px): {total_valid_boxes}")
    print(f"Total classes: {num_classes}")
    print(f"Saved CSV: {OUT_CSV}")
    print("-" * 100)
    print(f"{'ID':>3} | {'Code':<12} | {'Total':>6} | {'>=30px':>6} | {'Imgs':>5} | {'Med(WxH)':<11} | Vietnamese Name")
    print("-" * 100)
    for r in rows:
        med = f"{r['median_w_px']}x{r['median_h_px']}"
        print(
            f"{r['class_id']:>3} | {r['code']:<12} | {r['total_boxes']:>6} | "
            f"{r['valid_30x30_boxes']:>6} | {r['images_with_valid']:>5} | {med:<11} | {r['vietnamese_name']}"
        )


if __name__ == "__main__":
    main()
