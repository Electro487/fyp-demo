"""Test variants of one picture: lighting changes, blur, low resolution, noise.

The geometry never changes, so the same ground truth applies to every variant.
Used to check that results do not depend on the one lucky original picture.
"""
from __future__ import annotations

import cv2
import numpy as np


def gamma(img, g: float):
    lut = np.array([255.0 * (i / 255.0) ** g for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def noise(img, sigma: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def low_res(img, factor: float):
    """What a lower-resolution stream would deliver, stretched back to the same size."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, quality: int):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def tint(img, b: float, g: float, r: float):
    return np.clip(img.astype(np.float32) * np.array([b, g, r], dtype=np.float32), 0, 255).astype(np.uint8)


def make_variants(img) -> dict:
    """name -> picture. 'original' is always first."""
    return {
        "original": img,
        "dark (evening)": gamma(img, 2.2),
        "very dark + noise": noise(gamma(img, 3.2), 6),
        "bright (washed out)": gamma(img, 0.5),
        "low contrast (haze)": np.clip(img.astype(np.float32) * 0.45 + 90, 0, 255).astype(np.uint8),
        "warm lamp light": tint(gamma(img, 1.4), 0.75, 0.95, 1.1),
        "blur (out of focus)": cv2.GaussianBlur(img, (0, 0), 2.0),
        "strong JPEG compression": jpeg(img, 15),
        "half resolution": low_res(img, 0.5),
        "third resolution": low_res(img, 1 / 3),
        "sensor noise": noise(img, 14, seed=1),
    }


def motion_blur(img, length: int):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0 / length
    return cv2.filter2D(img, -1, k)


def make_stress_variants(img) -> dict:
    """Harder set: how far can picture quality drop before back-row people are lost?"""
    out = {}
    for s in (1.0, 2.0, 3.0, 4.0):
        out[f"blur {s:g}"] = cv2.GaussianBlur(img, (0, 0), s)
    for f in (0.5, 0.4, 1 / 3, 0.25):
        out[f"resolution x{f:.2f}"] = low_res(img, f)
    out["motion blur 11 px"] = motion_blur(img, 11)
    out["half res + blur 2"] = cv2.GaussianBlur(low_res(img, 0.5), (0, 0), 2.0)
    out["third res + dark + noise"] = noise(gamma(low_res(img, 1 / 3), 2.4), 6)
    out["half res + JPEG 15"] = jpeg(low_res(img, 0.5), 15)
    return out
