"""
Underwater Image Enhancement and Restoration algorithms.

All functions take and return float32 RGB images in the range [0, 1]
(use `load_image` / `save_image` to convert from/to files).

Methods implemented
-------------------
1. Color correction
   - compensate_red_blue : red (and blue) channel compensation (Ancuti et al., 2018)
   - gray_world_wb       : Gray-World white balance
   - white_balance       : compensation + gray world (used by all pipelines)
2. Contrast enhancement
   - clahe_lab           : CLAHE applied to the L channel in CIELAB space
   - gamma_correct
   - unsharp_sharpen     : normalized unsharp masking
3. Restoration (dehazing)
   - udcp_dehaze         : Underwater Dark Channel Prior (Drews et al., 2013)
                           using the physical image formation model
                           I(x) = J(x) t(x) + B (1 - t(x))
   - guided_filter       : edge-preserving refinement of the transmission map
4. Complete pipelines
   - enhance_fusion      : multi-scale fusion (Ancuti et al., 2012/2018)
   - enhance_hybrid      : proposed system = compensation + WB -> UDCP -> CLAHE -> sharpen
"""

import cv2
import numpy as np

EPS = 1e-6


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------
def load_image(path, max_side=None):
    """Read an image file as float32 RGB in [0, 1]. Optionally downscale."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if max_side is not None and max(bgr.shape[:2]) > max_side:
        s = max_side / max(bgr.shape[:2])
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save_image(path, img):
    """Save a float RGB [0, 1] image to disk."""
    out = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


def to_uint8(img):
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


# --------------------------------------------------------------------------
# 1. Colour correction
# --------------------------------------------------------------------------
def compensate_red_blue(img, alpha=1.0, compensate_blue=False):
    """
    Red channel compensation (Ancuti et al., "Color Balance and Fusion for
    Underwater Image Enhancement", IEEE TIP 2018).

    Red light is absorbed first under water, so the red channel is very weak.
    The green channel is relatively well preserved, so part of it is
    transferred to the red channel - mostly where red is small:

        Irc = Ir + alpha * (mean(Ig) - mean(Ir)) * (1 - Ir) * Ig
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mr, mg, mb = r.mean(), g.mean(), b.mean()
    rc = r + alpha * (mg - mr) * (1.0 - r) * g
    bc = b
    if compensate_blue:  # useful for greenish / turbid water
        bc = b + alpha * (mg - mb) * (1.0 - b) * g
    return np.clip(np.dstack([rc, g, bc]), 0, 1)


def gray_world_wb(img):
    """Gray-World assumption: the average scene colour is grey."""
    means = img.reshape(-1, 3).mean(axis=0) + EPS
    gray = means.mean()
    return np.clip(img * (gray / means), 0, 1)


def white_balance(img, compensate_blue=None):
    """Red(/blue) compensation followed by Gray-World white balance.
    If compensate_blue is None it is decided automatically: blue is
    compensated when it is clearly weaker than green (greenish water)."""
    if compensate_blue is None:
        compensate_blue = img[..., 2].mean() < 0.85 * img[..., 1].mean()
    return gray_world_wb(compensate_red_blue(img, compensate_blue=compensate_blue))


# --------------------------------------------------------------------------
# 2. Contrast / detail enhancement
# --------------------------------------------------------------------------
def clahe_lab(img, clip_limit=2.0, tile=8):
    """Contrast Limited Adaptive Histogram Equalization on the L channel only,
    so contrast improves without shifting colours."""
    lab = cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def gamma_correct(img, gamma=1.3):
    """gamma > 1 darkens mid-tones (adds contrast to washed-out images)."""
    return np.power(np.clip(img, 0, 1), gamma)


def unsharp_sharpen(img, sigma=2.0):
    """Normalized unsharp masking (Ancuti 2018): S = (I + N{I - G*I}) / 2,
    where N{} is linear histogram stretching. Avoids over-sharpening halos."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    detail = img - blur
    lo, hi = detail.min(), detail.max()
    detail_n = (detail - lo) / (hi - lo + EPS)          # N{I - G*I} in [0, 1]
    sharp = (img + detail_n) / 2.0
    sharp += img.mean() - sharp.mean()                   # keep overall brightness
    return np.clip(sharp, 0, 1)


def stretch(img, low=0.5, high=99.5):
    """Per-channel percentile contrast stretch."""
    out = np.empty_like(img)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], [low, high])
        out[..., c] = (img[..., c] - lo) / (hi - lo + EPS)
    return np.clip(out, 0, 1)


# --------------------------------------------------------------------------
# 3. Restoration: Underwater Dark Channel Prior
# --------------------------------------------------------------------------
def guided_filter(guide, src, radius=40, eps=1e-3):
    """Fast guided filter (He et al., 2010) with a grayscale guide."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    box = lambda x: cv2.boxFilter(x, cv2.CV_32F, ksize)
    mean_i, mean_p = box(guide), box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def dark_channel(img, patch=15, channels=(1, 2)):
    """Minimum over the selected channels and a local patch.
    Underwater DCP uses only G and B because red is always dark under water,
    which would make the ordinary dark channel useless."""
    m = img[..., list(channels)].min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(m, kernel)


def estimate_background_light(img, dark, top=0.001):
    """Background (veiling) light B: among the top 0.1% brightest dark-channel
    pixels (most haze-opaque), take the one with the highest G+B intensity."""
    flat_dark = dark.ravel()
    n = max(1, int(flat_dark.size * top))
    idx = np.argpartition(flat_dark, -n)[-n:]
    cand = img.reshape(-1, 3)[idx]
    return cand[np.argmax(cand[:, 1] + cand[:, 2])]


def udcp_dehaze(img, patch=15, omega=0.85, t0=0.15, radius=40, return_maps=False):
    """
    Restore the scene radiance with the underwater image formation model

        I(x) = J(x) t(x) + B (1 - t(x))  =>  J(x) = (I(x) - B) / max(t(x), t0) + B

    t(x) : transmission (fraction of light reaching the camera)
    B    : background light, J : haze-free radiance.
    """
    dark = dark_channel(img, patch)
    B = estimate_background_light(img, dark)
    norm = img / (B[None, None, :] + EPS)
    t_raw = 1.0 - omega * dark_channel(norm, patch)
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    t = np.clip(guided_filter(gray, t_raw.astype(np.float32), radius), 0, 1)
    J = (img - B[None, None, :]) / np.maximum(t, t0)[..., None] + B[None, None, :]
    J = np.clip(J, 0, 1)
    if return_maps:
        return J, {"dark": dark, "t_raw": t_raw, "t": t, "B": B}
    return J


# --------------------------------------------------------------------------
# 4a. Multi-scale fusion (Ancuti et al.)
# --------------------------------------------------------------------------
def _gauss_pyr(img, levels):
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(img, levels):
    g = _gauss_pyr(img, levels)
    pyr = []
    for i in range(levels - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        pyr.append(g[i] - up)
    pyr.append(g[-1])
    return pyr


def _weights(img):
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # Laplacian contrast weight: global contrast / edges
    w_lap = np.abs(cv2.Laplacian(lum, cv2.CV_32F))
    # Saliency weight (Achanta et al.): distance from mean Lab colour
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    blur = cv2.GaussianBlur(lab, (5, 5), 0)
    w_sal = np.linalg.norm(blur - lab.reshape(-1, 3).mean(0), axis=2)
    w_sal /= w_sal.max() + EPS
    # Saturation weight: favours highly saturated (well coloured) regions
    w_sat = np.sqrt(((img - lum[..., None]) ** 2).mean(axis=2))
    return w_lap + w_sal + w_sat


def enhance_fusion(img, levels=5):
    """Fuse a gamma-corrected and a sharpened version of the white-balanced
    image using normalized weight maps and Laplacian-pyramid blending."""
    wb = white_balance(img)
    in1 = gamma_correct(wb, 1.3).astype(np.float32)   # improves global contrast
    in2 = unsharp_sharpen(wb).astype(np.float32)       # recovers edges / detail
    w1, w2 = _weights(in1), _weights(in2)
    s = w1 + w2 + EPS
    w1, w2 = w1 / s, w2 / s

    levels = min(levels, int(np.log2(min(img.shape[:2]))) - 2)
    out_pyr = []
    for l1, l2, g1, g2 in zip(_lap_pyr(in1, levels), _lap_pyr(in2, levels),
                              _gauss_pyr(w1.astype(np.float32), levels),
                              _gauss_pyr(w2.astype(np.float32), levels)):
        out_pyr.append(l1 * g1[..., None] + l2 * g2[..., None])
    out = out_pyr[-1]
    for lev in reversed(out_pyr[:-1]):
        out = cv2.pyrUp(out, dstsize=(lev.shape[1], lev.shape[0])) + lev
    return np.clip(out, 0, 1)


# --------------------------------------------------------------------------
# 4b. Proposed hybrid pipeline
# --------------------------------------------------------------------------
def enhance_hybrid(img, omega=0.8, clip_limit=2.0, sharpen=True, return_steps=False):
    """
    Proposed system:
      Step 1  Colour correction : red/blue compensation + Gray-World WB
      Step 2  Haze removal      : Underwater Dark Channel Prior restoration
      Step 3  Contrast          : CLAHE on L channel (LAB)
      Step 4  Clarity           : mild unsharp masking
    """
    steps = {"input": img}
    x = white_balance(img);            steps["1_color_corrected"] = x
    x = udcp_dehaze(x, omega=omega);   steps["2_dehazed"] = x
    x = clahe_lab(x, clip_limit);      steps["3_clahe"] = x
    if sharpen:
        blur = cv2.GaussianBlur(x, (0, 0), 1.5)
        x = np.clip(x + 0.6 * (x - blur), 0, 1)
    steps["4_final"] = x
    return (x, steps) if return_steps else x


# Registry used by the batch runner and the app
METHODS = {
    "white_balance": white_balance,
    "clahe": lambda im: clahe_lab(im, 2.5),
    "udcp": udcp_dehaze,
    "fusion": enhance_fusion,
    "hybrid (proposed)": enhance_hybrid,
}
