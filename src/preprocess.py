"""Image preprocessing module for low-light and backlit traffic sign enhancement."""

import functools
import time
from typing import Any

import cv2
import numpy as np

PREPROCESS_METHODS = ("original", "clahe", "gamma", "homomorphic")

METHOD_LABELS_VIE = {
    "original": "Ảnh gốc (Không tăng sáng)",
    "clahe": "Median + CLAHE kênh L* (Chính)",
    "gamma": "Median + Hiệu chỉnh Gamma",
    "homomorphic": "Median + Homomorphic FFT",
}


def detect_lighting_condition(img_bgr: np.ndarray) -> str:
    """Classify scene lighting condition using CIE Lab L* channel statistics."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    l_mean = float(np.mean(l_chan))
    l_p90 = float(np.percentile(l_chan, 90))
    l_p20 = float(np.percentile(l_chan, 20))

    if l_mean < 90.0:
        return "thieu_sang"
    if l_p90 >= 190.0 and (l_p90 - l_p20) >= 115.0:
        return "nguoc_sang"
    return "du_sang"


def denoise_median(img_bgr: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply median filter to suppress impulse / sensor grain noise."""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize must be an odd integer >= 3")
    return cv2.medianBlur(img_bgr, ksize)


def enhance_clahe_lab(
    img_bgr: np.ndarray,
    clip_limit: float = 2.4,
    tile_grid_size: tuple[int, int] = (8, 8),
    denoise: bool = True,
) -> np.ndarray:
    """Enhance local contrast on CIE Lab L* channel only to preserve sign colors."""
    work = denoise_median(img_bgr, 3) if denoise else img_bgr
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enh = clahe.apply(l_chan)
    merged = cv2.merge((l_enh, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def enhance_gamma(
    img_bgr: np.ndarray,
    gamma: float | None = None,
    denoise: bool = True,
) -> tuple[np.ndarray, float]:
    """Apply adaptive or fixed gamma correction via 256-entry LUT."""
    work = denoise_median(img_bgr, 3) if denoise else img_bgr
    if gamma is None:
        l_chan = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)[:, :, 0]
        mu = float(np.clip(np.mean(l_chan) / 255.0, 0.05, 0.95))
        gamma_val = float(np.clip(np.log(0.50) / np.log(mu), 0.45, 1.15))
    else:
        gamma_val = float(gamma)

    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma_val) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(work, lut), gamma_val


@functools.lru_cache(maxsize=16)
def _build_homomorphic_filter(
    h_pad: int,
    w_pad: int,
    gamma_l: float,
    gamma_h: float,
    d0: float,
    c: float = 1.0,
) -> np.ndarray:
    """Build and cache 2D Gaussian high-pass homomorphic filter for rfft2."""
    fy = (np.fft.fftfreq(h_pad) * h_pad).reshape(-1, 1)
    fx = (np.fft.rfftfreq(w_pad) * w_pad).reshape(1, -1)
    d2 = (fy ** 2 + fx ** 2).astype(np.float32)
    h_filt = (gamma_h - gamma_l) * (1.0 - np.exp(-c * (d2 / max(d0 ** 2, 1e-6)))) + gamma_l
    return h_filt.astype(np.float32)


def enhance_homomorphic_fft(
    img_bgr: np.ndarray,
    gamma_l: float = 0.65,
    gamma_h: float = 1.35,
    cutoff_ratio: float = 0.06,
    denoise: bool = True,
) -> np.ndarray:
    """Apply 2D FFT homomorphic filtering on CIE Lab L* channel to balance uneven lighting."""
    work = denoise_median(img_bgr, 3) if denoise else img_bgr
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    h, w = l_chan.shape
    h_pad = cv2.getOptimalDFTSize(h)
    w_pad = cv2.getOptimalDFTSize(w)
    l_pad = cv2.copyMakeBorder(l_chan, 0, h_pad - h, 0, w_pad - w, borderType=cv2.BORDER_REFLECT)

    eps = 1.0 / 255.0
    z = np.log(l_pad.astype(np.float32) / 255.0 + eps)
    z_fft = np.fft.rfft2(z)

    d0 = round(max(12.0, cutoff_ratio * min(h, w)), 1)
    h_filt = _build_homomorphic_filter(h_pad, w_pad, gamma_l, gamma_h, d0)
    z_filt = np.fft.irfft2(z_fft * h_filt, s=(h_pad, w_pad))[:h, :w]

    i_raw = np.exp(z_filt) - eps
    p_low, p_high = np.percentile(i_raw, [1.0, 99.5])
    target_low = float(np.clip(np.percentile(l_chan, 1.0) * 0.7, 0.0, 40.0))
    target_high = float(np.clip(max(float(np.percentile(l_chan, 99.5)), 220.0), 180.0, 252.0))

    if p_high - p_low > 1e-5:
        scaled = (i_raw - p_low) / (p_high - p_low) * (target_high - target_low) + target_low
        l_homo = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
    else:
        l_homo = l_chan

    merged = cv2.merge((l_homo, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_image(
    img_bgr: np.ndarray,
    method: str = "clahe",
    **kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run selected preprocessing pipeline and return enhanced BGR image + metadata."""
    if method not in PREPROCESS_METHODS:
        raise ValueError(f"Unsupported method '{method}'. Choose from {PREPROCESS_METHODS}")

    l_before = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    l_mean_before = float(np.mean(l_before))
    l_std_before = float(np.std(l_before))
    lighting_condition = detect_lighting_condition(img_bgr)

    extra: dict[str, Any] = {}
    t0 = time.perf_counter()

    if method == "original":
        out_bgr = img_bgr.copy()
    elif method == "clahe":
        out_bgr = enhance_clahe_lab(img_bgr, **kwargs)
    elif method == "gamma":
        out_bgr, gamma_used = enhance_gamma(img_bgr, **kwargs)
        extra["gamma_used"] = round(gamma_used, 3)
    elif method == "homomorphic":
        out_bgr = enhance_homomorphic_fft(img_bgr, **kwargs)
    else:
        raise ValueError(method)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    l_after = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]

    info: dict[str, Any] = {
        "method": method,
        "label_vie": METHOD_LABELS_VIE[method],
        "lighting_condition": lighting_condition,
        "elapsed_ms": round(elapsed_ms, 2),
        "l_mean_before": round(l_mean_before, 2),
        "l_mean_after": round(float(np.mean(l_after)), 2),
        "l_std_before": round(l_std_before, 2),
        "l_std_after": round(float(np.std(l_after)), 2),
        **extra,
    }
    return out_bgr, info
