"""Prepare classification crops (64x64) and full-scene test/train manifests."""

import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from class_config import ALL_CLASSES, NON_SIGN_CLASS, TARGET_CLASSES, VNTS_TO_TARGET

sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
MIN_SIZE_PX = 30
ROI_SIZE = 64
MIN_TRAIN_PER_CLASS = 150
MAX_TRAIN_PER_CLASS = 450
N_TRAIN_NONSIGN = 600
N_TEST_NONSIGN = 150
N_TEST_DISTRACTORS = 30

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "data" / "raw_vnts" / "archive"
IMAGES_DIR = ARCHIVE_DIR / "images"
LABELS_DIR = ARCHIVE_DIR / "labels"
SPLIT_DIR = ARCHIVE_DIR / "split_dataset"

CLS_DIR = REPO_ROOT / "data" / "cls_dataset"
RAW_IMAGES_DIR = REPO_ROOT / "data" / "raw_images"
RAW_VIDEOS_DIR = REPO_ROOT / "data" / "raw_videos"
OUT_SUMMARY = REPO_ROOT / "outputs" / "dataset_summary.json"
OUT_PREVIEW = REPO_ROOT / "outputs" / "cls_dataset_preview.png"


def imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    path.write_bytes(encoded.tobytes())


def resize_roi(crop: np.ndarray, size: int = ROI_SIZE) -> np.ndarray:
    h, w = crop.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def load_split_stems(path: Path) -> list[str]:
    return [Path(ln.strip()).stem for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse_yolo_boxes(lbl_path: Path, img_w: int, img_h: int) -> list[dict]:
    if not lbl_path.exists():
        return []
    boxes = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue
        vnts_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        w_px = bw * img_w
        h_px = bh * img_h
        x1 = max(0, int(round((cx - bw / 2.0) * img_w)))
        y1 = max(0, int(round((cy - bh / 2.0) * img_h)))
        x2 = min(img_w, int(round((cx + bw / 2.0) * img_w)))
        y2 = min(img_h, int(round((cy + bh / 2.0) * img_h)))
        boxes.append({
            "vnts_id": vnts_id,
            "bbox": [x1, y1, x2, y2],
            "w_px": int(round(w_px)),
            "h_px": int(round(h_px)),
        })
    return boxes


def crop_with_padding(img: np.ndarray, bbox: list[int], pad_ratio: float = 0.06) -> np.ndarray:
    img_h, img_w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = int(round(pad_ratio * max(x2 - x1, y2 - y1)))
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(img_w, x2 + pad)
    cy2 = min(img_h, y2 + pad)
    return img[cy1:cy2, cx1:cx2]


def augment_crop(roi: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Apply realistic geometric + lighting/blur augmentations (NO horizontal/vertical flips)."""
    out = roi.copy()
    h, w = out.shape[:2]

    # 1. Small rotation + scale (probability 0.65)
    if rng.random() < 0.65:
        angle = rng.uniform(-15.0, 15.0)
        scale = rng.uniform(0.92, 1.08)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Lighting degradation: low-light or backlight gradient
    mode = rng.choice(["low_light", "backlight", "low_light_and_blur", "mild_shift"])
    f = out.astype(np.float32) / 255.0

    if mode in ("low_light", "low_light_and_blur"):
        gamma = rng.uniform(1.5, 2.3)
        gain = rng.uniform(0.55, 0.85)
        f = np.power(np.clip(f, 0.0, 1.0), gamma) * gain
        sigma = rng.uniform(3.0, 9.0) / 255.0
        f = f + np_rng.normal(0.0, sigma, f.shape).astype(np.float32)
    elif mode == "backlight":
        # 2D linear illumination gradient across crop
        x_grad = np.linspace(rng.uniform(0.40, 0.65), rng.uniform(1.10, 1.35), w, dtype=np.float32)
        if rng.random() < 0.5:
            x_grad = x_grad[::-1]
        y_grad = np.linspace(rng.uniform(0.45, 0.70), rng.uniform(1.05, 1.25), h, dtype=np.float32)
        if rng.random() < 0.5:
            y_grad = y_grad[::-1]
        grad = np.outer(y_grad, x_grad)[:, :, None]
        f = f * grad
        # Slight contrast compression
        alpha = rng.uniform(0.75, 0.92)
        f = (f - 0.5) * alpha + 0.45
    else:
        # Mild brightness/contrast jitter
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-0.08, 0.08)
        f = f * alpha + beta

    out = np.clip(f * 255.0, 0, 255).astype(np.uint8)

    # 3. Mild motion/defocus blur
    if mode == "low_light_and_blur" or rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=rng.uniform(0.5, 1.0))

    return out


def compute_iou(box_a: list[int], box_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def has_sign_color_ratio(crop_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    sat_val = (s >= 60) & (v >= 40)
    red = ((h <= 12) | (h >= 165)) & sat_val
    blue = (h >= 95) & (h <= 135) & sat_val
    yellow = (h >= 15) & (h <= 38) & sat_val
    mask = red | blue | yellow
    return float(np.mean(mask))


def has_high_edge_density(crop_bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    return float(np.mean(edges > 0)) >= 0.04


def sample_nonsign_crops(
    stems: list[str],
    target_total: int,
    out_dir: Path,
    rng: random.Random,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    hard_target = int(round(target_total * 0.70))
    clutter_target = target_total - hard_target

    hard_count = 0
    clutter_count = 0
    saved = 0

    shuffled = list(stems)
    rng.shuffle(shuffled)

    # Multiple passes if needed
    for _pass in range(4):
        for stem in shuffled:
            if saved >= target_total:
                return saved
            img_path = IMAGES_DIR / f"{stem}.jpg"
            lbl_path = LABELS_DIR / f"{stem}.txt"
            if not img_path.exists():
                continue
            img = imread_unicode(img_path)
            img_h, img_w = img.shape[:2]
            gt_boxes = [b["bbox"] for b in parse_yolo_boxes(lbl_path, img_w, img_h)]

            per_img_saved = 0
            for _ in range(18):
                if saved >= target_total or per_img_saved >= 2:
                    break
                s = rng.randint(36, min(140, img_w - 2, img_h - 2))
                ar = rng.uniform(0.8, 1.25)
                cw = max(32, min(img_w - 1, int(round(s * ar))))
                ch = max(32, min(img_h - 1, s))
                if img_w - cw <= 1 or img_h - ch <= 1:
                    continue
                x1 = rng.randint(0, img_w - cw - 1)
                y1 = rng.randint(0, img_h - ch - 1)
                cand_box = [x1, y1, x1 + cw, y1 + ch]

                if any(compute_iou(cand_box, gb) > 0.0 for gb in gt_boxes):
                    continue

                crop = img[y1:y1 + ch, x1:x1 + cw]
                color_ratio = has_sign_color_ratio(crop)

                if color_ratio >= 0.15 and hard_count < hard_target:
                    hard_count += 1
                elif clutter_count < clutter_target and has_high_edge_density(crop):
                    clutter_count += 1
                else:
                    continue

                roi = resize_roi(crop, ROI_SIZE)
                imwrite_unicode(out_dir / f"neg_{stem}_{saved:04d}.png", roi)
                saved += 1
                per_img_saved += 1

    return saved


def classify_lighting_condition(img_bgr: np.ndarray, target_boxes: list[dict]) -> str:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    l_mean = float(np.mean(l_chan))
    l_p90 = float(np.percentile(l_chan, 90))

    l_roi = None
    if target_boxes:
        roi_means = []
        for tb in target_boxes:
            x1, y1, x2, y2 = tb["bbox"]
            patch = l_chan[y1:y2, x1:x2]
            if patch.size > 0:
                roi_means.append(float(np.mean(patch)))
        if roi_means:
            l_roi = float(np.mean(roi_means))

    if l_mean < 90.0 or (l_roi is not None and l_roi < 75.0 and l_p90 < 185.0):
        return "thieu_sang"
    if (l_roi is not None and l_p90 >= 185.0 and (l_p90 - l_roi) >= 95.0) or (
        l_roi is None and l_p90 >= 210.0 and l_mean < 135.0
    ):
        return "nguoc_sang"
    return "du_sang"


def build_preview_grid(summary: dict) -> None:
    plt.rcParams["font.family"] = "Arial"
    fig, axes = plt.subplots(4, 4, figsize=(12, 11), dpi=200)
    fig.patch.set_facecolor("white")

    for idx, cls_info in enumerate(ALL_CLASSES):
        ax = axes[idx // 4][idx % 4]
        folder = cls_info["folder"]
        train_dir = CLS_DIR / "train" / folder
        orig_files = sorted(train_dir.glob("orig_*.png"))
        if not orig_files:
            orig_files = sorted(train_dir.glob("*.png"))
        if orig_files:
            img_bgr = imread_unicode(orig_files[0])
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)

        st = summary["cls_dataset"][folder]
        ax.set_title(
            f"{cls_info['qcvn_code']} — {cls_info['vie_name']}\n"
            f"Train: {st['train_total']} ({st['train_orig']} gốc) | Test: {st['test_orig']}",
            fontsize=8.5,
            pad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        "Tổng quan 16 lớp dữ liệu (15 biển QCVN 41:2019 + Non-sign) — Kích thước ROI 64×64",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    OUT_PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PREVIEW, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)

    train_stems = load_split_stems(SPLIT_DIR / "train_files.txt")
    test_stems = load_split_stems(SPLIT_DIR / "test_files.txt")
    overlap = set(train_stems) & set(test_stems)
    assert len(overlap) == 0, f"Overlap detected between train and test: {len(overlap)}"

    # Clean output directories for idempotency
    if CLS_DIR.exists():
        shutil.rmtree(CLS_DIR)
    if RAW_IMAGES_DIR.exists():
        shutil.rmtree(RAW_IMAGES_DIR)
    RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "test"):
        for c in ALL_CLASSES:
            (CLS_DIR / split_name / c["folder"]).mkdir(parents=True, exist_ok=True)
    for cond in ("du_sang", "thieu_sang", "nguoc_sang"):
        (RAW_IMAGES_DIR / cond).mkdir(parents=True, exist_ok=True)

    train_orig_paths: dict[str, list[Path]] = defaultdict(list)
    test_orig_counts: dict[str, int] = defaultdict(int)

    train_manifest = []
    test_ground_truth = []
    distractor_candidates = []

    # 1. Process train split: crop original ROIs + build train_manifest
    for stem in train_stems:
        img_path = IMAGES_DIR / f"{stem}.jpg"
        lbl_path = LABELS_DIR / f"{stem}.txt"
        if not img_path.exists():
            continue
        img = imread_unicode(img_path)
        img_h, img_w = img.shape[:2]
        boxes = parse_yolo_boxes(lbl_path, img_w, img_h)

        valid_targets = []
        for b_idx, b in enumerate(boxes):
            if b["vnts_id"] in VNTS_TO_TARGET and b["w_px"] >= MIN_SIZE_PX and b["h_px"] >= MIN_SIZE_PX:
                cls_info = VNTS_TO_TARGET[b["vnts_id"]]
                folder = cls_info["folder"]
                crop = crop_with_padding(img, b["bbox"], pad_ratio=0.06)
                roi = resize_roi(crop, ROI_SIZE)
                out_p = CLS_DIR / "train" / folder / f"orig_{stem}_{b_idx:02d}.png"
                imwrite_unicode(out_p, roi)
                train_orig_paths[folder].append(out_p)
                valid_targets.append({
                    "cls_id": cls_info["cls_id"],
                    "folder": folder,
                    "qcvn_code": cls_info["qcvn_code"],
                    "vie_name": cls_info["vie_name"],
                    "bbox": b["bbox"],
                })

        if valid_targets:
            train_manifest.append({
                "image_path": str(img_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "stem": stem,
                "width": img_w,
                "height": img_h,
                "target_boxes": valid_targets,
            })

    # 2. Controlled train-only augmentation
    train_aug_counts: dict[str, int] = defaultdict(int)
    for cls_info in TARGET_CLASSES:
        folder = cls_info["folder"]
        orig_list = train_orig_paths[folder]
        n_orig = len(orig_list)
        if n_orig == 0:
            raise RuntimeError(f"Zero train crops for class {folder}")

        if n_orig < 120:
            target_total = MIN_TRAIN_PER_CLASS
        else:
            target_total = min(MAX_TRAIN_PER_CLASS, int(round(n_orig * 1.4)))

        n_to_add = max(0, target_total - n_orig)
        for aug_idx in range(n_to_add):
            src_p = orig_list[aug_idx % n_orig]
            roi = imread_unicode(src_p)
            aug_img = augment_crop(roi, rng, np_rng)
            out_p = CLS_DIR / "train" / folder / f"aug_{aug_idx:04d}.png"
            imwrite_unicode(out_p, aug_img)
            train_aug_counts[folder] += 1

    # 3. Process test split: crop original test ROIs + collect full-scene test images
    cond_counts = defaultdict(int)
    for stem in test_stems:
        img_path = IMAGES_DIR / f"{stem}.jpg"
        lbl_path = LABELS_DIR / f"{stem}.txt"
        if not img_path.exists():
            continue
        img = imread_unicode(img_path)
        img_h, img_w = img.shape[:2]
        boxes = parse_yolo_boxes(lbl_path, img_w, img_h)

        target_boxes = []
        ignore_boxes = []
        has_any_target_class = False

        for b_idx, b in enumerate(boxes):
            if b["vnts_id"] in VNTS_TO_TARGET:
                has_any_target_class = True
                if b["w_px"] >= MIN_SIZE_PX and b["h_px"] >= MIN_SIZE_PX:
                    cls_info = VNTS_TO_TARGET[b["vnts_id"]]
                    folder = cls_info["folder"]
                    crop = crop_with_padding(img, b["bbox"], pad_ratio=0.06)
                    roi = resize_roi(crop, ROI_SIZE)
                    out_p = CLS_DIR / "test" / folder / f"orig_{stem}_{b_idx:02d}.png"
                    imwrite_unicode(out_p, roi)
                    test_orig_counts[folder] += 1
                    target_boxes.append({
                        "cls_id": cls_info["cls_id"],
                        "folder": folder,
                        "qcvn_code": cls_info["qcvn_code"],
                        "vie_name": cls_info["vie_name"],
                        "bbox": b["bbox"],
                    })
                else:
                    ignore_boxes.append({
                        "vnts_id": b["vnts_id"],
                        "bbox": b["bbox"],
                        "reason": "small_<30px",
                    })
            else:
                ignore_boxes.append({
                    "vnts_id": b["vnts_id"],
                    "bbox": b["bbox"],
                    "reason": "other_class",
                })

        if target_boxes:
            cond = classify_lighting_condition(img, target_boxes)
            cond_counts[cond] += 1
            dst_img = RAW_IMAGES_DIR / cond / f"{stem}.jpg"
            shutil.copy2(img_path, dst_img)
            test_ground_truth.append({
                "rel_path": f"{cond}/{stem}.jpg",
                "stem": stem,
                "width": img_w,
                "height": img_h,
                "condition": cond,
                "is_distractor_only": False,
                "target_boxes": target_boxes,
                "ignore_boxes": ignore_boxes,
            })
        elif not has_any_target_class:
            distractor_candidates.append((stem, img_path, img_w, img_h, ignore_boxes))

    # Add up to 30 distractor-only images from test_stems
    rng.shuffle(distractor_candidates)
    for stem, img_path, img_w, img_h, ignore_boxes in distractor_candidates[:N_TEST_DISTRACTORS]:
        img = imread_unicode(img_path)
        cond = classify_lighting_condition(img, [])
        cond_counts[cond] += 1
        dst_img = RAW_IMAGES_DIR / cond / f"{stem}.jpg"
        shutil.copy2(img_path, dst_img)
        test_ground_truth.append({
            "rel_path": f"{cond}/{stem}.jpg",
            "stem": stem,
            "width": img_w,
            "height": img_h,
            "condition": cond,
            "is_distractor_only": True,
            "target_boxes": [],
            "ignore_boxes": ignore_boxes,
        })

    # 4. Sample Non_sign hard-negative crops
    tr_neg = sample_nonsign_crops(train_stems, N_TRAIN_NONSIGN, CLS_DIR / "train" / NON_SIGN_CLASS["folder"], rng)
    te_neg = sample_nonsign_crops(test_stems, N_TEST_NONSIGN, CLS_DIR / "test" / NON_SIGN_CLASS["folder"], rng)

    # Save manifests
    (RAW_IMAGES_DIR / "test_ground_truth.json").write_text(
        json.dumps(test_ground_truth, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (RAW_IMAGES_DIR / "train_manifest.json").write_text(
        json.dumps(train_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Build summary
    cls_summary = {}
    total_tr_orig = 0
    total_tr_aug = 0
    total_te_orig = 0
    for c in TARGET_CLASSES:
        fd = c["folder"]
        to = len(train_orig_paths[fd])
        ta = train_aug_counts[fd]
        te = test_orig_counts[fd]
        if te == 0:
            raise RuntimeError(f"Zero test crops for class {fd}")
        total_tr_orig += to
        total_tr_aug += ta
        total_te_orig += te
        cls_summary[fd] = {
            "cls_id": c["cls_id"],
            "qcvn_code": c["qcvn_code"],
            "vie_name": c["vie_name"],
            "train_orig": to,
            "train_aug": ta,
            "train_total": to + ta,
            "test_orig": te,
        }

    cls_summary[NON_SIGN_CLASS["folder"]] = {
        "cls_id": NON_SIGN_CLASS["cls_id"],
        "qcvn_code": NON_SIGN_CLASS["qcvn_code"],
        "vie_name": NON_SIGN_CLASS["vie_name"],
        "train_orig": tr_neg,
        "train_aug": 0,
        "train_total": tr_neg,
        "test_orig": te_neg,
    }

    summary = {
        "train_stems_count": len(train_stems),
        "test_stems_count": len(test_stems),
        "train_test_overlap": 0,
        "cls_dataset": cls_summary,
        "cls_totals": {
            "train_orig_signs": total_tr_orig,
            "train_aug_signs": total_tr_aug,
            "train_nonsign": tr_neg,
            "train_all": total_tr_orig + total_tr_aug + tr_neg,
            "test_orig_signs": total_te_orig,
            "test_nonsign": te_neg,
            "test_all": total_te_orig + te_neg,
        },
        "full_scene_test": {
            "total_images": len(test_ground_truth),
            "by_condition": dict(cond_counts),
            "distractor_only_images": sum(1 for x in test_ground_truth if x["is_distractor_only"]),
            "total_target_boxes": sum(len(x["target_boxes"]) for x in test_ground_truth),
        },
        "full_scene_train_manifest_images": len(train_manifest),
    }

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    build_preview_grid(summary)

    print("=== DATASET PREPARATION COMPLETE ===")
    print(f"CLS Train total: {summary['cls_totals']['train_all']} | CLS Test total: {summary['cls_totals']['test_all']}")
    print(f"Full-scene test images: {summary['full_scene_test']['total_images']} -> {summary['full_scene_test']['by_condition']}")
    print(f"Saved summary: {OUT_SUMMARY}")
    print(f"Saved preview: {OUT_PREVIEW}")


if __name__ == "__main__":
    main()
