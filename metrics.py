"""
Image quality metrics.

Full-reference (need a ground-truth image, e.g. UIEB 'reference-890'):
    PSNR, SSIM                      - higher is better

No-reference (underwater-specific, work on any image, e.g. UIEB challenging-60):
    UCIQE (Yang & Sowmya, 2015)     - higher is better
    UIQM  (Panetta et al., 2016)    - higher is better

Note: published UIQM/UCIQE code differs slightly between papers. Always compare
methods using the SAME implementation (this file) rather than against numbers
copied from papers.
"""
import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ----------------------------------------------------------------------------
# Full-reference
# ----------------------------------------------------------------------------
def psnr(img_u8, ref_u8):
    return peak_signal_noise_ratio(ref_u8, img_u8, data_range=255)


def ssim(img_u8, ref_u8):
    return structural_similarity(ref_u8, img_u8, channel_axis=2, data_range=255)


# ----------------------------------------------------------------------------
# UCIQE
# ----------------------------------------------------------------------------
def uciqe(img_bgr_u8):
    rgb = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2RGB)
    lab = rgb2lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std() / 100.0                       # chroma std
    Ls = np.sort(L.ravel())
    n = max(int(0.01 * Ls.size), 1)
    con_l = (Ls[-n:].mean() - Ls[:n].mean()) / 100.0      # luminance contrast
    sat = chroma / (np.sqrt(chroma ** 2 + L ** 2) + 1e-6)
    mu_s = sat.mean()                                     # mean saturation
    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s


# ----------------------------------------------------------------------------
# UIQM = c1*UICM + c2*UISM + c3*UIConM
# ----------------------------------------------------------------------------
def _alpha_trimmed(x, a=0.1):
    x = np.sort(x.ravel())
    k = int(a * x.size)
    x = x[k: x.size - k]
    return x.mean(), x.var()


def _uicm(rgb):
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mu_rg, var_rg = _alpha_trimmed(R - G)
    mu_yb, var_yb = _alpha_trimmed((R + G) / 2 - B)
    return -0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb)


def _blocks(ch, k=8):
    h, w = ch.shape
    h, w = h - h % k, w - w % k
    ch = ch[:h, :w]
    return ch.reshape(h // k, k, w // k, k).swapaxes(1, 2).reshape(-1, k * k)


def _eme(ch, k=8):
    blk = _blocks(ch, k)
    mx, mn = blk.max(axis=1), blk.min(axis=1)
    valid = (mn > 0) & (mx > 0)
    if not valid.any():
        return 0.0
    return 2.0 / blk.shape[0] * np.sum(np.log(mx[valid] / mn[valid]))


def _uism(rgb):
    total = 0.0
    for c, wgt in zip(range(3), (0.299, 0.587, 0.114)):
        ch = rgb[..., c]
        gx = cv2.Sobel(ch, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(ch, cv2.CV_64F, 0, 1)
        edge = np.sqrt(gx ** 2 + gy ** 2) * ch
        total += wgt * _eme(edge)
    return total


def _uiconm(rgb, k=8):
    gray = rgb.mean(axis=2)
    blk = _blocks(gray, k)
    mx, mn = blk.max(axis=1), blk.min(axis=1)
    ratio = (mx - mn) / (mx + mn + 1e-6)
    valid = ratio > 0
    if not valid.any():
        return 0.0
    return np.abs(np.sum(ratio[valid] * np.log(ratio[valid]))) / blk.shape[0]


def uiqm(img_bgr_u8):
    rgb = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float64)
    return 0.0282 * _uicm(rgb) + 0.2953 * _uism(rgb) + 3.5753 * _uiconm(rgb)


def all_metrics(img_u8, ref_u8=None):
    m = {"UCIQE": uciqe(img_u8), "UIQM": uiqm(img_u8)}
    if ref_u8 is not None:
        if ref_u8.shape != img_u8.shape:
            ref_u8 = cv2.resize(ref_u8, (img_u8.shape[1], img_u8.shape[0]))
        m["PSNR"] = psnr(img_u8, ref_u8)
        m["SSIM"] = ssim(img_u8, ref_u8)
    return m
