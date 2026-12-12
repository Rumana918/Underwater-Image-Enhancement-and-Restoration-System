"""
Underwater Image Enhancement and Restoration - core algorithms.

All functions work on float32 BGR images in [0, 1] (OpenCV channel order)
unless stated otherwise.

Methods implemented
-------------------
1. Red channel compensation   (Ancuti et al., 2018)
2. Gray-world white balance   (colour cast removal)
3. Contrast stretching + CLAHE on the L channel (contrast enhancement)
4. UDCP dehazing              (Underwater Dark Channel Prior, Drews et al., 2013)
5. Multi-scale fusion         (Ancuti et al., 2012 / 2018) - the "proposed" pipeline
"""
import argparse
import os

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def to_float(img_u8):
    return img_u8.astype(np.float32) / 255.0


def to_uint8(img_f):
    return np.clip(img_f * 255.0 + 0.5, 0, 255).astype(np.uint8)


def guided_filter(guide, src, radius=40, eps=1e-3):
    """Edge-preserving smoothing (He et al., 2010). Used to refine transmission."""
    try:
        return cv2.ximgproc.guidedFilter(guide, src, radius, eps)
    except AttributeError:  # opencv-contrib not installed -> manual version
        ksize = (radius, radius)
        mean_I = cv2.boxFilter(guide, -1, ksize)
        mean_p = cv2.boxFilter(src, -1, ksize)
        corr_Ip = cv2.boxFilter(guide * src, -1, ksize)
        corr_II = cv2.boxFilter(guide * guide, -1, ksize)
        var_I = corr_II - mean_I * mean_I
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        return cv2.boxFilter(a, -1, ksize) * guide + cv2.boxFilter(b, -1, ksize)


# ----------------------------------------------------------------------------
# 1 & 2. Colour correction
# ----------------------------------------------------------------------------
def compensate_red(img, alpha=1.0):
    """Red light is absorbed first under water, so borrow information from the
    green channel to restore it (Ancuti et al., 2018, Eq. 4)."""
    b, g, r = cv2.split(img)
    r_c = r + alpha * (g.mean() - r.mean()) * (1.0 - r) * g
    return cv2.merge([b, g, np.clip(r_c, 0, 1)])


def gray_world(img):
    """Gray-world assumption: the average colour of a scene is gray."""
    means = img.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / (means + 1e-6)
    return np.clip(img * gain, 0, 1)


def white_balance(img, alpha=1.0):
    return gray_world(compensate_red(img, alpha))


def contrast_stretch(img, low=0.5, high=99.5):
    """Per-channel percentile stretch: spreads each channel over the full range
    (also removes any remaining colour cast)."""
    out = np.empty_like(img)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], (low, high))
        out[..., c] = (img[..., c] - lo) / (hi - lo + 1e-6)
    return np.clip(out, 0, 1)


# ----------------------------------------------------------------------------
# 3. Contrast enhancement
# ----------------------------------------------------------------------------
def clahe_lab(img, clip=2.0, grid=8):
    """CLAHE applied only to the lightness channel so colours are not shifted."""
    lab = cv2.cvtColor(to_uint8(img), cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return to_float(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR))


# ----------------------------------------------------------------------------
# 4. Dehazing with the Underwater Dark Channel Prior
# ----------------------------------------------------------------------------
def dark_channel(img, size=15):
    dc = img.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.erode(dc, kernel)


def estimate_background_light(img, dc, top=0.001):
    """Average colour of the 0.1 % pixels with the highest dark-channel value."""
    n = max(int(dc.size * top), 1)
    idx = np.argpartition(dc.ravel(), -n)[-n:]
    return img.reshape(-1, 3)[idx].mean(axis=0)


def dehaze_udcp(img, omega=0.9, size=15, t0=0.1):
    """Image formation model:  I = J * t + A * (1 - t)
    UDCP uses only the blue and green channels to estimate t, because the red
    channel is almost always dark under water and would fool the normal DCP.
    Returns (restored image, transmission map)."""
    bg = np.ascontiguousarray(img[:, :, :2])            # B, G channels
    A = estimate_background_light(img, dark_channel(bg, size))
    t = 1.0 - omega * dark_channel(bg / (A[:2] + 1e-6), size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = guided_filter(gray, t.astype(np.float32), 40, 1e-3)
    t = np.clip(t, t0, 1.0)
    J = (img - A) / t[..., None] + A
    return np.clip(J, 0, 1), t


# ----------------------------------------------------------------------------
# 5. Multi-scale fusion
# ----------------------------------------------------------------------------
def gamma_correct(img, gamma=1.3):
    return np.power(img, gamma)


def sharpen(img, sigma=3):
    """Normalised unsharp masking (Ancuti et al., 2018, Eq. 6)."""
    diff = img - cv2.GaussianBlur(img, (0, 0), sigma)
    diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-6)
    return np.clip((img + diff) / 2.0, 0, 1)


def _normalize(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-6)


def fusion_weights(img):
    """Laplacian contrast + saliency + saturation weights for one input."""
    lab = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2LAB)
    L = lab[..., 0] / 100.0
    w_lap = np.abs(cv2.Laplacian(L, cv2.CV_32F))
    blurred = cv2.GaussianBlur(lab, (5, 5), 0)
    w_sal = np.linalg.norm(blurred - lab.reshape(-1, 3).mean(axis=0), axis=2)
    w_sat = np.sqrt(((img - L[..., None]) ** 2).mean(axis=2))
    return _normalize(w_lap) + _normalize(w_sal) + _normalize(w_sat)


def _gaussian_pyramid(img, levels):
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _laplacian_pyramid(img, levels):
    g = _gaussian_pyramid(img, levels)
    pyr = []
    for i in range(levels - 1):
        h, w = g[i].shape[:2]
        pyr.append(g[i] - cv2.pyrUp(g[i + 1], dstsize=(w, h)))
    pyr.append(g[-1])
    return pyr


def multiscale_fusion(inputs, weights, levels=5):
    """Blend inputs with normalised weight maps using Laplacian pyramids
    (avoids the halo artefacts of naive per-pixel blending)."""
    W = np.stack(weights)
    W = W / (W.sum(axis=0, keepdims=True) + 1e-6)
    fused = None
    for img, w in zip(inputs, W):
        lp = _laplacian_pyramid(img, levels)
        gp = _gaussian_pyramid(w.astype(np.float32), levels)
        contrib = [l * g[..., None] for l, g in zip(lp, gp)]
        fused = contrib if fused is None else [f + c for f, c in zip(fused, contrib)]
    out = fused[-1]
    for lev in reversed(fused[:-1]):
        h, w = lev.shape[:2]
        out = cv2.pyrUp(out, dstsize=(w, h)) + lev
    return np.clip(out, 0, 1)


def fusion_enhance(img, alpha=1.0, gamma=1.3):
    """Proposed pipeline: red compensation -> white balance -> fuse a
    gamma-corrected version (good contrast) with a sharpened version (good detail)."""
    wb = contrast_stretch(white_balance(img, alpha))
    in1, in2 = gamma_correct(wb, gamma), sharpen(wb)
    fused = multiscale_fusion([in1, in2], [fusion_weights(in1), fusion_weights(in2)])
    return contrast_stretch(fused, 0.2, 99.8)


def hybrid_enhance(img, alpha=1.0, omega=0.8, clip=2.0):
    """Alternative pipeline: colour correction -> UDCP dehazing -> CLAHE."""
    wb = white_balance(img, alpha)
    dehazed, _ = dehaze_udcp(wb, omega=omega)
    return clahe_lab(dehazed, clip=clip)


# ----------------------------------------------------------------------------
# Registry used by evaluate.py and app.py
# ----------------------------------------------------------------------------
METHODS = {
    "White Balance": lambda x: white_balance(x),
    "Contrast Stretch": lambda x: contrast_stretch(x),
    "CLAHE": lambda x: clahe_lab(x),
    "UDCP Dehaze": lambda x: dehaze_udcp(x)[0],
    "Hybrid (WB+UDCP+CLAHE)": lambda x: hybrid_enhance(x),
    "Fusion (Proposed)": lambda x: fusion_enhance(x),
}


def enhance_file(path, method="Fusion (Proposed)", max_side=None):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, to_uint8(METHODS[method](to_float(img)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Enhance a single underwater image")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("-m", "--method", default="Fusion (Proposed)", choices=list(METHODS))
    args = ap.parse_args()
    _, out = enhance_file(args.input, args.method)
    out_path = args.output or os.path.splitext(args.input)[0] + "_enhanced.png"
    cv2.imwrite(out_path, out)
    print("Saved", out_path)
