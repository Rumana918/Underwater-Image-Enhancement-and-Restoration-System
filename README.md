# Underwater Image Enhancement and Restoration System

Corrects colour distortion, removes haze and restores clarity in underwater images
using classical image processing (no GPU needed). Python + OpenCV.

## 1. Why underwater images look bad

Underwater image formation model (the basis of the whole project):

    I(x) = J(x) * t(x) + A * (1 - t(x))

- `I`: captured image, `J`: clear scene we want, `A`: background (water) light,
  `t = e^(-beta*d)`: transmission (how much light survives distance `d`)
- **Colour cast:** red is absorbed fastest, then green, then blue, which makes images blue-green.
- **Haze / low contrast:** suspended particles scatter light (the `A(1-t)` term).
- **Blur:** forward scattering softens edges.

## 2. Methods implemented (`enhance.py`)

| Problem | Technique | Function |
|---|---|---|
| Lost red channel | Red channel compensation (Ancuti 2018) | `compensate_red` |
| Colour cast | Gray-world white balance | `gray_world` |
| Low contrast | Percentile contrast stretch, CLAHE on L channel | `contrast_stretch`, `clahe_lab` |
| Haze | Underwater Dark Channel Prior + guided filter | `dehaze_udcp` |
| Blur / detail | Normalised unsharp masking | `sharpen` |
| Combine all | Laplacian-pyramid multi-scale fusion | `fusion_enhance` (proposed) |

**Proposed pipeline (Fusion):**
Input → red compensation → gray-world WB → contrast stretch →
two inputs [gamma-corrected, sharpened] → weight maps [Laplacian contrast,
saliency, saturation] → multi-scale pyramid fusion → output

**Alternative pipeline (Hybrid):** WB → UDCP dehaze → CLAHE

## 3. Setup

    pip install -r requirements.txt

## 4. Dataset

Download **UIEB** from Kaggle (search "UIEB dataset") and arrange it like this:

    data/UIEB/raw-890/          890 degraded images
    data/UIEB/reference-890/    matching reference images (same file names)
    data/UIEB/challenging-60/   60 hard images, no reference

EUVP (`Paired/.../trainA` and `trainB`) works the same way. SUIM is a segmentation
dataset; you can optionally use its masks to show that enhancement helps segmentation
(see Extensions).

## 5. Run

    # single image
    python enhance.py path/to/image.jpg -m "Fusion (Proposed)"

    # full evaluation: metrics table + comparison grids for your report
    python evaluate.py --raw data/UIEB/raw-890 --ref data/UIEB/reference-890 --limit 200
    python evaluate.py --raw data/UIEB/challenging-60 --out results_challenging

    # interactive demo for the viva
    streamlit run app.py

## 6. Evaluation metrics (`metrics.py`)

| Metric | Type | Meaning |
|---|---|---|
| PSNR | Full-reference | Pixel fidelity to the reference (dB) |
| SSIM | Full-reference | Structural similarity to the reference (0–1) |
| UCIQE | No-reference | Chroma, contrast and saturation balance |
| UIQM | No-reference | Colourfulness + sharpness + contrast |

Higher is better for all four. Use PSNR/SSIM on raw-890 and UCIQE/UIQM on challenging-60.

Sanity test (4 synthetically degraded images, already run):

| Method | UCIQE | UIQM | PSNR | SSIM |
|---|---|---|---|---|
| Input (raw) | 0.291 | 1.71 | 12.46 | 0.685 |
| White Balance | 0.205 | 1.78 | 15.86 | 0.755 |
| Contrast Stretch | 0.438 | 2.02 | 13.97 | 0.793 |
| CLAHE | 0.337 | 2.44 | 12.61 | 0.729 |
| UDCP Dehaze | 0.409 | 2.14 | 12.31 | 0.709 |
| Hybrid | 0.363 | 2.77 | 16.05 | 0.785 |
| **Fusion (Proposed)** | **0.441** | 2.36 | 15.51 | **0.822** |

Replace this table with your own UIEB numbers.

## 7. Development roadmap

1. **Literature review:** read Ancuti 2012/2018 (fusion), Drews 2013 (UDCP),
   He 2009 (dark channel prior), Li 2019 (UIEB paper).
2. **Data:** download UIEB and explore a few images. Plot RGB histograms to show the red-channel loss.
3. **Baselines:** white balance, CLAHE, UDCP. Run each one on its own first.
4. **Proposed method:** fusion pipeline. Tune `alpha`, `gamma` and `omega` in the app.
5. **Evaluation:** run `evaluate.py` and collect the metrics table and comparison grids.
6. **Ablation study:** remove one step at a time (no red compensation, no sharpening,
   etc.) and show how the scores drop. Examiners like this.
7. **Demo:** Streamlit app with upload, method picker, sliders, metrics and transmission map.
8. **Report and slides.**

## 8. Suggested report structure

Abstract · Introduction (applications in marine research and robotics) · Underwater
image formation · Literature survey · Methodology (block diagram + each step with
equations) · Dataset · Results (visual grids + metrics table) · Ablation ·
Limitations · Conclusion and future work · References

## 9. Extensions (for extra marks)

- **Deep learning comparison:** train a small U-Net on EUVP paired data
  (PyTorch, L1 + SSIM loss) or run a pretrained FUnIE-GAN, then compare with the classical methods.
- **Downstream task:** show that enhancement increases ORB/SIFT keypoint matches
  (robot navigation) or improves SUIM segmentation accuracy.
- **Video:** apply the pipeline frame by frame to an underwater video.

## 10. Limitations to mention honestly

- Gray-world fails when one colour dominates the scene (e.g. a large red coral).
- UDCP can over-darken bright objects such as white sand or fish bellies.
- Artificial lighting in deep water breaks the uniform-background-light assumption.
- No-reference metrics (UIQM/UCIQE) don't always match human judgement.

## References

1. C. Ancuti et al., "Enhancing underwater images and videos by fusion," CVPR 2012.
2. C. O. Ancuti et al., "Color balance and fusion for underwater image enhancement," IEEE TIP 2018.
3. P. Drews et al., "Transmission estimation in underwater single images," ICCV Workshops 2013.
4. K. He et al., "Single image haze removal using dark channel prior," CVPR 2009.
5. C. Li et al., "An underwater image enhancement benchmark dataset and beyond (UIEB)," IEEE TIP 2019.
6. M. Yang, A. Sowmya, "An underwater color image quality evaluation metric (UCIQE)," IEEE TIP 2015.
7. K. Panetta et al., "Human-visual-system-inspired underwater image quality measures (UIQM)," IEEE JOE 2016.
8. M. J. Islam et al., "Fast underwater image enhancement for improved visual perception (EUVP)," IEEE RA-L 2020.
