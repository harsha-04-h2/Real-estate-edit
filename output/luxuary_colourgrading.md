# Luxury Real Estate Color Grading Analysis & LUT Report

This report documents the extraction of the color profile from the reference reel ([refrence.mp4](file:///c:/Users/harsh/OneDrive/Desktop/real%20estate%20videos/refrence.mp4)), the resulting Adobe 3D LUT ([luxury_real_estate.cube](file:///c:/Users/harsh/OneDrive/Desktop/real%20estate%20videos/luxury_real_estate.cube)), and the details of the matching color transformation applied to the recreated luxury real estate reel footage.

---

## 1. Reference Reel Color Analysis

We sampled the reference reel's color characteristics across multiple key frames using CIELAB and HSV color spaces to generate a precise mathematical profile of the target grading style.

### A. Histogram & Contrast Curve
* **Mean Brightness**: **43.25 / 100** (Low-key styling, keeping the scenes looking expensive and atmospheric rather than overly bright and washed out).
* **Contrast (Std Dev)**: **27.75** (Highly structured contrast, creating dynamic separation).
* **Luminance Distribution**:
  * **Shadows (< 35% brightness)**: **40.57%** of the frame (rich, deep darks).
  * **Highlights (> 75% brightness)**: **15.34%** of the frame (clean, bright whites).
* **Contrast S-Curve Profile**: 
  The cumulative distribution function (CDF) reveals a classic filmic S-curve with soft roll-offs in both shadows and highlights:
  `[0.0214, 0.1972, 0.2795, 0.3677, 0.4565, 0.568, 0.6836, 0.8086, 0.9051, 0.9764]` (sampled 10 points from 0 to 100).

### B. Saturation Profile
* **Overall Mean Saturation**: **0.26 / 1.0** (A tasteful, slightly desaturated premium commercial aesthetic).
* **Saturation distribution in Value/Brightness Bins** (from dark to bright):
  `[0.480, 0.361, 0.301, 0.289, 0.214, 0.179, 0.167, 0.137, 0.191, 0.166]`
  * **Observation**: High saturation in the deep shadow and dark midtone values to keep colors (like rich wood or dark stone) vibrant, with a steep drop in highlights to maintain clean whites and realistic highlights.

### C. Color Temperature & Tonal Tints
* **Color Temperature Balance**: **Cool** highlight balance (highlights lean cool to give a clean, modern, architectural aesthetic).
* **Shadow Tint**: **Magenta-Blue**
  * *a-channel*: +1.389 (slightly magenta)
  * *b-channel*: -1.423 (slightly blue)
  * *Result*: Rich, deep, cinematic shadows.
* **Midtone Tint**: **Warm Yellow**
  * *a-channel*: -0.253 (neutral)
  * *b-channel*: +2.414 (warm yellow)
  * *Result*: Preserves warm sunlight, natural wood, and gold/bronze interior accents.
* **Highlight Tint**: **Cool Teal**
  * *a-channel*: -3.344 (green-teal)
  * *b-channel*: -5.270 (blue)
  * *Result*: Architectural whites, skies, and glass surfaces lean into a premium, clean teal-blue.

---

## 2. 3D LUT Implementation

Based on these parameters, a **33x33x33 Adobe 3D LUT** was programmatically generated and exported to:
👉 [luxury_real_estate.cube](file:///c:/Users/harsh/OneDrive/Desktop/real%20estate%20videos/luxury_real_estate.cube)

### Color Grading Mathematics
The LUT transforms incoming RGB coordinates `(r, g, b) ∈ [0, 1]` via:
1. **Luminance Mapping**: Converting to Luma ($L = 0.299R + 0.587G + 0.114B$) and applying a custom S-Curve transformation for contrast.
2. **Three-Way Tonal Split**:
   * Applying **Lift (Shadows)**: Adding the magenta-blue tint offsets weighted by $w_{\text{shadow}} = \max(0, 1.0 - 2.5L)$.
   * Applying **Gamma (Midtones)**: Adding the warm yellow tint offsets weighted by $w_{\text{mid}} = 1 - w_{\text{shadow}} - w_{\text{highlight}}$.
   * Applying **Gain (Highlights)**: Adding the cool teal tint offsets weighted by $w_{\text{highlight}} = \max(0, 2.5(L - 0.6))$.
3. **Saturation Boost**: Boosting overall chroma by 15% using a luma-preserving saturation equation to bring out the dynamic colors in the graded footage.

---

## 3. Video Pipeline Integration & Optimization

The 3D LUT is applied during compilation in [recreate_reel.py](file:///c:/Users/harsh/OneDrive/Desktop/real%20estate%20videos/recreate_reel.py) using a highly optimized, vectorized trilinear interpolation algorithm:

* **Vectorized Trilinear Interpolation**: NumPy indexing is used to sample and interpolate between the 8 closest color cubes in the 3D grid, avoiding nested Python loops and running in near real-time.
* **Performance Optimization**: 
  Instead of color grading the final 1080x1920 frames (which requires calculating colors for over 2 million pixels per frame), the color grading is applied to the **raw cropped shot frames** (e.g. 232x414 or 405x720) *before* resizing.
  * **Original Pipeline**: ~1.5 seconds per frame
  * **Optimized Pipeline**: ~0.05 seconds per frame (**30x speedup!**)
  * The compiled reel finishes processing in under 80 seconds.
* **Subtle Vignette**: A luma-mapped radial vignette is layered on the graded frame in the LUT application function, mimicking the corner shading of premium cinema lenses.

---

## 4. Verification

The graded video has been compiled and verified with [verify_reel.py](file:///c:/Users/harsh/OneDrive/Desktop/real%20estate%20videos/verify_reel.py):
* **Resolution**: Exactly 1080x1920 (9:16 vertical format).
* **Duration**: 24.067 seconds (matches the reference reel's 24.192 seconds within the 0.2s tolerance).
* **Audio**: Preserved and synced from the reference reel's audio track.
* **Frame Rate**: Exactly 30.00 fps.

Final compiled video is located at:
👉 [recreated_reel.mp4](file:///c:/Users/harsh/OneDrive/Desktop/real%20estate%20videos/output/recreated_reel.mp4)
