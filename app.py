"""
Interactive demo for your viva / presentation.
Run:  streamlit run app.py
"""
import cv2
import numpy as np
import streamlit as st

from enhance import (clahe_lab, dehaze_udcp, fusion_enhance, hybrid_enhance,
                     to_float, to_uint8, white_balance)
from metrics import all_metrics

st.set_page_config(page_title="Underwater Image Enhancement", layout="wide")
st.title("Underwater Image Enhancement and Restoration System")

with st.sidebar:
    st.header("Settings")
    method = st.selectbox("Method", ["Fusion (Proposed)", "Hybrid (WB+UDCP+CLAHE)",
                                     "White Balance", "CLAHE", "UDCP Dehaze"])
    alpha = st.slider("Red compensation (alpha)", 0.0, 2.0, 1.0, 0.1)
    gamma = st.slider("Gamma (fusion)", 0.8, 2.0, 1.3, 0.05)
    omega = st.slider("Dehaze strength (omega)", 0.5, 1.0, 0.8, 0.05)
    clip = st.slider("CLAHE clip limit", 1.0, 5.0, 2.0, 0.5)
    show_t = st.checkbox("Show transmission map")

up = st.file_uploader("Upload an underwater image", type=["png", "jpg", "jpeg", "bmp"])
ref_up = st.file_uploader("Optional: reference (ground-truth) image for PSNR/SSIM",
                          type=["png", "jpg", "jpeg", "bmp"])


def read(f):
    return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)


if up:
    img = read(up)
    if max(img.shape[:2]) > 1024:
        s = 1024 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    x = to_float(img)

    if method == "Fusion (Proposed)":
        y = fusion_enhance(x, alpha, gamma)
    elif method == "Hybrid (WB+UDCP+CLAHE)":
        y = hybrid_enhance(x, alpha, omega, clip)
    elif method == "White Balance":
        y = white_balance(x, alpha)
    elif method == "CLAHE":
        y = clahe_lab(x, clip)
    else:
        y = dehaze_udcp(x, omega)[0]
    out = to_uint8(y)

    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Input", use_container_width=True)
    c2.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), caption=method, use_container_width=True)

    ref = cv2.resize(read(ref_up), (img.shape[1], img.shape[0])) if ref_up else None
    m_in, m_out = all_metrics(img, ref), all_metrics(out, ref)
    st.subheader("Quality metrics (higher is better)")
    cols = st.columns(len(m_out))
    for col, k in zip(cols, m_out):
        col.metric(k, f"{m_out[k]:.3f}", f"{m_out[k] - m_in[k]:+.3f}")

    if show_t:
        _, t = dehaze_udcp(white_balance(x, alpha), omega)
        st.image(to_uint8(t), caption="Estimated transmission map (bright = clear, dark = hazy)",
                 use_container_width=True, clamp=True)

    ok, buf = cv2.imencode(".png", out)
    st.download_button("Download enhanced image", buf.tobytes(), "enhanced.png", "image/png")
else:
    st.info("Upload an image from UIEB / EUVP to get started.")
