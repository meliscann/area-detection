# Scaled Grid Overlay for Non-Geometric Area Measurement

Measure the real-world area of an irregular (non-geometric) object from a single image, using only a known reference length and classic OpenCV image processing — no specialized hardware, depth sensors, or manual geometry required.

Built as a course project for **Fundamentals of Image Processing**.

<p align="center">
  <img src="assets/04_result_nongeometric_shape.png" width="600" alt="Area measurement result on an irregular shape">
</p>

## Overview

Measuring the real-world area of an object from an image is useful across engineering, mapping, and medical applications, but it becomes difficult once the object's shape is irregular — standard geometric formulas (length × width, πr²) simply don't apply, and manual measurement is slow and error-prone.

**Problem statement:** given a single image and a known reference length, how can we accurately measure the real-world area of an irregular object?

This project answers that with a lightweight pipeline that combines simple user input (two clicks for calibration, one rectangle for object selection) with automatic image processing to detect the object, compute its area in pixels, and convert that into real-world units — visualized with a scaled grid overlay for an intuitive, at-a-glance sense of scale.

## How It Works

The pipeline runs in four stages:

**1. Reference calibration**
The user clicks two points on an object of known length (e.g. a ruler). The pixel distance between the points is measured, the user enters the real-world length of that distance, and the system derives a pixel-to-real-world scale:

```
pixels_per_unit = pixel_distance / real_world_length
```

<p align="center">
  <img src="assets/01_reference_calibration.png" width="520" alt="Step 1: selecting two reference points on a ruler">
</p>

**2. ROI-based target selection**
The user draws a rough bounding box around the target object. Restricting processing to this Region of Interest (ROI) avoids false detections from background clutter and keeps the algorithm focused on the object that actually matters.

<p align="center">
  <img src="assets/02_roi_selection.png" width="520" alt="Step 2: selecting the target object with a bounding box">
</p>

**3. Automatic object detection**
Inside the ROI, the image is converted to grayscale, denoised with a Gaussian blur, and segmented with **Otsu's thresholding** — tested in both normal and inverted polarity, so the method works whether the object is brighter or darker than its background. The largest valid contour is selected as the target (candidates that are too small or that cover almost the entire ROI, typically background, are rejected).

**4. Mask generation, area calculation, and visualization**
The detected contour is filled into a binary mask; counting the mask's white pixels gives the object's area in pixels. Using the calibration scale from step 1:

```
real_world_area = pixel_area / (pixels_per_unit ** 2)
```

A grid scaled to the same real-world units is drawn across the full image, the detected object is highlighted and outlined, and the computed area is annotated directly on the result.

## Result Validation

To validate accuracy, the method was tested on a standard credit card — a real-world object with fixed, known dimensions (8.56 × 5.40 cm → 46.22 cm²).

<p align="center">
  <img src="assets/03_result_credit_card.png" width="600" alt="Validation result: measured area on a credit card">
</p>

| | Value |
|---|---|
| Real area | 46.22 cm² |
| Measured area | 47.61 cm² |
| Accuracy | ~97% (≈3% deviation) |

The small deviation is mainly attributable to:
- manual reference point selection
- perspective distortion
- image resolution and thresholding effects

The same pipeline, applied to a non-geometric shape with no closed-form formula, demonstrates the flexibility of pixel-based masking over traditional geometric measurement.

## Tech Stack

- **Python 3**
- **OpenCV** — grayscale conversion, Gaussian blur, Otsu thresholding, contour detection, masking, drawing/annotation
- **NumPy** — pixel array and mask operations

## Usage

```bash
pip install opencv-python numpy
python code.py
```

1. Place your input image in the working directory and set `IMAGE_PATH` at the top of the script.
2. **Reference Selection window:** click the two endpoints of a known-length reference object, then press any key.
3. Enter the real-world length of that reference distance and its unit (cm / m / km).
4. **Select Target Object window:** draw a bounding box around the object and press Enter.
5. Enter the desired grid spacing (in the same unit).
6. The annotated result is displayed and saved as `result.jpg`, showing the scaled grid, the highlighted object, and its computed real-world area.

## Project Structure

```
.
├── code.py       # full pipeline: calibration, ROI selection, detection, masking, visualization
├── assets/       # example screenshots used in this README
└── README.md
```

## Limitations & Possible Extensions

- Reference and ROI selection are manual (mouse-driven); an automatic calibration marker (e.g. a checkerboard or ArUco tag) would remove user input from the accuracy equation.
- Otsu thresholding assumes a reasonably uniform background; highly textured or low-contrast backgrounds can reduce detection reliability.
- No perspective/lens correction is applied — measurements assume the reference and target lie in the same plane, roughly parallel to the camera sensor.
- A natural next step would be swapping the classic-CV detection stage for a learned object detector (e.g. YOLO) to generalize beyond single, high-contrast objects per image.

## Author

**Melis Can** — Software Engineering, Istanbul Atlas University
