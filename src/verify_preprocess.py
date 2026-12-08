"""Benchmark and visually compare preprocessing methods on train-split images."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from preprocess import METHOD_LABELS_VIE, PREPROCESS_METHODS, preprocess_image

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_MANIFEST = REPO_ROOT / "data" / "raw_images" / "train_manifest.json"
OUT_JSON = REPO_ROOT / "outputs" / "preprocess_benchmark.json"
OUT_FIG = REPO_ROOT / "outputs" / "preprocess_comparison.png"

MAX_PER_CONDITION = 25


def imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def classify_train_scene(img_bgr: np.ndarray, target_boxes: list[dict]) -> tuple[str, float, float]:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    l_mean = float(np.mean(l_chan))
    l_p90 = float(np.percentile(l_chan, 90))

    roi_means = []
    for tb in target_boxes:
        x1, y1, x2, y2 = tb["bbox"]
        patch = l_chan[y1:y2, x1:x2]
        if patch.size > 0:
            roi_means.append(float(np.mean(patch)))
    l_roi = float(np.mean(roi_means)) if roi_means else l_mean

    if l_mean < 90.0 or (l_roi < 75.0 and l_p90 < 185.0):
        cond = "thieu_sang"
    elif l_p90 >= 185.0 and (l_p90 - l_roi) >= 95.0:
        cond = "nguoc_sang"
    else:
        cond = "du_sang"

    return cond, l_roi, l_p90 - l_roi


def compute_roi_metrics(
    orig_bgr: np.ndarray,
    proc_bgr: np.ndarray,
    boxes: list[dict],
) -> tuple[float, float, float]:
    lab_proc = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    hsv_orig = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2HSV)
    hsv_proc = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HSV)

    l_vals = []
    std_vals = []
    hue_diffs = []

    for tb in boxes:
        x1, y1, x2, y2 = tb["bbox"]
        patch_l = lab_proc[y1:y2, x1:x2]
        if patch_l.size > 0:
            l_vals.append(float(np.mean(patch_l)))
            std_vals.append(float(np.std(patch_l)))

        p_orig = hsv_orig[y1:y2, x1:x2]
        p_proc = hsv_proc[y1:y2, x1:x2]
        mask = (p_orig[:, :, 1] >= 50) & (p_orig[:, :, 2] >= 35)
        if np.any(mask):
            h1 = p_orig[:, :, 0][mask].astype(np.int32)
            h2 = p_proc[:, :, 0][mask].astype(np.int32)
            diff = np.abs(h2 - h1)
            circ_diff = np.minimum(diff, 180 - diff)
            hue_diffs.append(float(np.mean(circ_diff)))

    mean_l = float(np.mean(l_vals)) if l_vals else 0.0
    mean_std = float(np.mean(std_vals)) if std_vals else 0.0
    mean_hue = float(np.mean(hue_diffs)) if hue_diffs else 0.0
    return mean_l, mean_std, mean_hue


def crop_context_box(img_bgr: np.ndarray, bbox: list[int], margin: float = 0.25) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = int(round((x2 - x1) * margin))
    pad_y = int(round((y2 - y1) * margin))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    return img_bgr[cy1:cy2, cx1:cx2]


def main() -> None:
    manifest = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    by_cond: dict[str, list[dict]] = defaultdict(list)

    for item in manifest:
        if all(len(by_cond[c]) >= MAX_PER_CONDITION for c in ("thieu_sang", "nguoc_sang", "du_sang")):
            break
        img_path = REPO_ROOT / item["image_path"]
        img_bgr = imread_unicode(img_path)
        cond, l_roi, contrast_gap = classify_train_scene(img_bgr, item["target_boxes"])
        if len(by_cond[cond]) < MAX_PER_CONDITION:
            by_cond[cond].append({
                "img_path": img_path,
                "stem": item["stem"],
                "boxes": item["target_boxes"],
                "l_roi": l_roi,
                "contrast_gap": contrast_gap,
            })

    stats: dict[str, dict[str, dict[str, float]]] = {}
    for cond in ("thieu_sang", "nguoc_sang", "du_sang"):
        samples = by_cond[cond]
        stats[cond] = {}
        for method in PREPROCESS_METHODS:
            times, ls, stds, hues = [], [], [], []
            for s in samples:
                img_bgr = imread_unicode(s["img_path"])
                out_bgr, info = preprocess_image(img_bgr, method=method)
                assert out_bgr.shape == img_bgr.shape and out_bgr.dtype == np.uint8
                assert not np.isnan(out_bgr).any()

                ml, ms, mh = compute_roi_metrics(img_bgr, out_bgr, s["boxes"])
                times.append(info["elapsed_ms"])
                ls.append(ml)
                stds.append(ms)
                hues.append(mh)

            stats[cond][method] = {
                "n_images": len(samples),
                "elapsed_ms_mean": round(statistics.mean(times), 2) if times else 0.0,
                "roi_l_mean": round(statistics.mean(ls), 2) if ls else 0.0,
                "roi_l_std": round(statistics.mean(stds), 2) if stds else 0.0,
                "roi_hue_diff": round(statistics.mean(hues), 2) if hues else 0.0,
            }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Select 1 clear representative sample per condition
    rep_samples = {}
    if by_cond["thieu_sang"]:
        rep_samples["thieu_sang"] = min(by_cond["thieu_sang"], key=lambda x: x["l_roi"])
    if by_cond["nguoc_sang"]:
        rep_samples["nguoc_sang"] = max(by_cond["nguoc_sang"], key=lambda x: x["contrast_gap"])
    if by_cond["du_sang"]:
        # Pick a nice medium-sized sign in bright daylight
        rep_samples["du_sang"] = max(
            by_cond["du_sang"],
            key=lambda x: (x["boxes"][0]["bbox"][2] - x["boxes"][0]["bbox"][0]) * (x["boxes"][0]["bbox"][3] - x["boxes"][0]["bbox"][1]),
        )

    cond_titles = {
        "thieu_sang": "Thiếu sáng",
        "nguoc_sang": "Ngược sáng",
        "du_sang": "Đủ sáng",
    }
    col_titles = [
        "Ảnh gốc toàn cảnh",
        "Original (Vùng biển)",
        "CLAHE kênh L* (Chính)",
        "Gamma Correction",
        "Homomorphic FFT",
    ]

    plt.rcParams["font.family"] = "Arial"
    fig, axes = plt.subplots(3, 5, figsize=(14.5, 8.8), dpi=200)
    fig.patch.set_facecolor("white")

    for row_idx, cond in enumerate(("thieu_sang", "nguoc_sang", "du_sang")):
        s = rep_samples[cond]
        img_bgr = imread_unicode(s["img_path"])
        # Pick largest box in image for crisp zoom
        main_box = max(
            s["boxes"],
            key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]),
        )

        # Col 0: Full scene with green rectangle
        ax0 = axes[row_idx][0]
        scene_vis = img_bgr.copy()
        x1, y1, x2, y2 = main_box["bbox"]
        cv2.rectangle(scene_vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        ax0.imshow(cv2.cvtColor(scene_vis, cv2.COLOR_BGR2RGB))
        ax0.set_ylabel(f"{cond_titles[cond]}\n({main_box['qcvn_code']})", fontsize=10, fontweight="bold")
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=10, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Cols 1..4: Zoomed sign crops from full-scene processed outputs
        for col_offset, method in enumerate(PREPROCESS_METHODS):
            ax = axes[row_idx][col_offset + 1]
            proc_bgr, info = preprocess_image(img_bgr, method=method)
            ml, ms, _ = compute_roi_metrics(img_bgr, proc_bgr, [main_box])
            crop_bgr = crop_context_box(proc_bgr, main_box["bbox"], margin=0.25)
            ax.imshow(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            if row_idx == 0:
                ax.set_title(col_titles[col_offset + 1], fontsize=10, fontweight="bold")
            ax.set_xlabel(f"L*={ml:.1f} | std={ms:.1f} | {info['elapsed_ms']:.1f}ms", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle(
        "So sánh 4 phương pháp tiền xử lý ánh sáng trên tập Train (Toàn cảnh → Vùng biển báo)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=200, facecolor="white")
    plt.close(fig)

    print("=== PREPROCESS BENCHMARK (TRAIN SPLIT) ===")
    for cond in ("thieu_sang", "nguoc_sang", "du_sang"):
        print(f"\n[{cond}] (n={stats[cond]['original']['n_images']})")
        for m in PREPROCESS_METHODS:
            st = stats[cond][m]
            print(
                f"  {m:<12} | L*_mean={st['roi_l_mean']:>6.2f} | L*_std={st['roi_l_std']:>5.2f} | "
                f"dHue={st['roi_hue_diff']:>4.2f} | time={st['elapsed_ms_mean']:>6.2f} ms"
            )
    print(f"\nSaved JSON: {OUT_JSON}")
    print(f"Saved FIG:  {OUT_FIG}")


if __name__ == "__main__":
    main()
