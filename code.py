# Scaled Grid Overlay for a Defined Non-Geometric Area
# Created by Melis Can 

import cv2
import numpy as np

IMAGE_PATH = "kagit.jpg"

# =============================================================================
# Global state (used by the reference selection UI)
# =============================================================================
# reference_points: holds exactly two mouse clicks that define a known real-world distance.
# temp_image: a drawable copy of the image used for interactive visualization.
reference_points = []
temp_image = None


def reference_callback(event, x, y, flags, param):
    """
    Mouse callback for the reference selection.

    The user clicks two points on the image that correspond to a known real-world
    distance. These points are later used to compute the scale (pixels per unit).

    Notes:
    - We limit the selection to 2 points.
    - The function also draws:
      * a filled circle for each click,
      * a label ("1. point", "2. point"),
      * a line connecting the two points once both are selected.
    """
    global reference_points, temp_image

    if event == cv2.EVENT_LBUTTONDOWN and len(reference_points) < 2:
        reference_points.append((x, y))

        # Draw the selected point.
        cv2.circle(
            temp_image,
            (x, y),
            10,             
            (0, 0, 255),
            -1               
        )

        # Label the points.
        label = f"{len(reference_points)}. point"
        cv2.putText(
            temp_image,
            label,
            (x + 15, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,        
            (0, 255, 255),
            4               
        )

        # Once 2 points are selected, draw a line between them to confirm.
        if len(reference_points) == 2:
            cv2.line(
                temp_image,
                reference_points[0],
                reference_points[1],
                (0, 255, 0),
                4            
            )

        # Refresh the interactive window with the updated drawings.
        cv2.imshow("Step 1: Reference Selection", temp_image)


def draw_grid_layer(height, width, spacing_px, major_every=5):
    """
    Generate a grid image (same size as the input image) to be overlaid later.

    Parameters
    ----------
    height, width : int
        Dimensions of the target canvas.
    spacing_px : int or float
        Grid spacing in pixels between minor lines.
    major_every : int
        Every N-th line is drawn thicker to create a major grid.

    Returns
    -------
    layer : np.ndarray (H x W x 3, uint8)
        An image containing only grid lines on a black background.
    """
    layer = np.zeros((height, width, 3), dtype=np.uint8)

    # Sanitize spacing: avoid 0 or overly dense grids that become unreadable.
    spacing_px = int(round(spacing_px))
    spacing_px = max(6, spacing_px)

    # Vertical lines
    i = 0
    for x in range(0, width, spacing_px):
        thickness = 3 if (i % major_every == 0) else 2
        cv2.line(layer, (x, 0), (x, height - 1), (255, 255, 255), thickness)
        i += 1

    # Horizontal lines
    j = 0
    for y in range(0, height, spacing_px):
        thickness = 3 if (j % major_every == 0) else 2
        cv2.line(layer, (0, y), (width - 1, y), (255, 255, 255), thickness)
        j += 1

    return layer


def colorize_mask(image_bgr, mask, color=(0, 255, 0), alpha=0.18):
    """
    Apply a semi-transparent color overlay only inside a binary mask.

    Parameters
    ----------
    image_bgr : np.ndarray
        Base image in BGR format.
    mask : np.ndarray
        Binary mask (0/255) where 255 marks the region to be colored.
    color : tuple (B, G, R)
        Overlay color.
    alpha : float
        Blend factor for the overlay (0 = no overlay, 1 = solid color).

    Returns
    -------
    output : np.ndarray
        Image with the colored overlay applied only to masked pixels.
    """
    output = image_bgr.copy()

    # Solid color canvas used for blending.
    overlay = np.zeros_like(image_bgr, dtype=np.uint8)
    overlay[:] = color

    # Apply blending only where mask is 255 to keep background unchanged.
    indices = (mask == 255)
    output[indices] = cv2.addWeighted(output[indices], 1 - alpha, overlay[indices], alpha, 0)

    return output


def find_target_contour_in_roi(image, roi, area_ratio_reject=0.95, min_area=200):
    """
    Detect the most plausible object contour inside a user-selected ROI rectangle.

    Approach
    --------
    1) Crop the ROI region from the original image. (ROI means Region of Interest)
    2) Convert to grayscale and blur to reduce noise.
    3) Apply Otsu thresholding in two modes:
       - THRESH_BINARY
       - THRESH_BINARY_INV
       This allows detection for both "bright object on dark background"
       and "dark object on bright background" cases.
    4) For each threshold result:
       - Find external contours.
       - Pick the largest contour.
       - Reject it if it is too small or if it covers almost the whole ROI
         (common when the ROI background becomes the detected region).
    5) Choose the contour with the larger area among the valid candidates.
    6) Convert contour coordinates from ROI space back to full-image space.

    Parameters
    ----------
    image : np.ndarray
        Original BGR image.
    roi : tuple (x, y, w, h)
        Rectangle selected by the user.
    area_ratio_reject : float
        If a contour area exceeds this fraction of ROI area, it is treated as
        background and rejected.
    min_area : int
        Minimum contour area (in pixels) to be considered valid.

    Returns
    -------
    best : np.ndarray or None
        Contour in full-image coordinates, or None if detection fails.
    """
    x, y, w, h = roi
    cropped = image[y:y + h, x:x + w]
    if cropped.size == 0:
        return None

    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    roi_area = float(w * h)

    def best_contour_from_threshold(th):
        """
        Helper: select a valid main contour from a thresholded ROI image.

        This function removes a 1-pixel border first to reduce the chance that
        ROI edges are detected as contours.
        """
        th = th.copy()

        # Remove a 1-pixel frame so the ROI boundary is less likely to be detected.
        th[0, :] = 0
        th[-1, :] = 0
        th[:, 0] = 0
        th[:, -1] = 0

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))

        # Reject very small detections (noise).
        if area < min_area:
            return None

        # Reject contours that basically fill the ROI (typically background).
        if area > area_ratio_reject * roi_area:
            return None

        return contour

    # Otsu threshold in normal polarity
    _, th1 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    c1 = best_contour_from_threshold(th1)

    # Otsu threshold in inverted polarity
    _, th2 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    c2 = best_contour_from_threshold(th2)

    # If both fail, we cannot extract a target contour.
    if c1 is None and c2 is None:
        return None

    # Pick the contour with the larger area among valid candidates.
    area1 = float(cv2.contourArea(c1)) if c1 is not None else 0.0
    area2 = float(cv2.contourArea(c2)) if c2 is not None else 0.0
    best = c1 if area1 >= area2 else c2

    # Convert ROI-local contour coordinates back to the original image coordinates.
    best = best.copy()
    best[:, :, 0] += x
    best[:, :, 1] += y
    return best


def main():
    """
    Main pipeline for the "Scaled Grid Overlay for a Defined Non-Geometric Area".

    Steps
    -----
    1) Load the image.
    2) Reference calibration:
       - User clicks two points with known real distance.
       - Compute pixels_per_unit (px per cm/m/km).
    3) Target selection:
       - User draws an ROI around the target.
       - Detect the target contour automatically inside ROI.
    4) Measurement:
       - Convert target contour to a filled mask.
       - Count pixels inside mask (area in pixels).
       - Convert to real-world area using (px per unit)^2.
    5) Visualization:
       - Draw a scaled grid across the entire image.
       - Color only the detected target region.
       - Draw the target contour boundary.
       - Add text annotations and save the final output.
    """
    global temp_image, reference_points

    # Load input image
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print(f"Error: '{IMAGE_PATH}' could not be read!")
        return

    img_height, img_width = image.shape[:2]

    # =========================================================
    # STEP 1: REFERENCE (2 clicks)
    # =========================================================
    reference_points = []
    temp_image = image.copy()

    reference_window = "Step 1: Reference Selection"
    cv2.namedWindow(reference_window, cv2.WINDOW_NORMAL)
    cv2.imshow(reference_window, temp_image)

    # Attempt to keep the window in front.
    try:
        cv2.setWindowProperty(reference_window, cv2.WND_PROP_TOPMOST, 1)
        for _ in range(10):
            cv2.waitKey(1)
    except:
        pass

    cv2.setMouseCallback(reference_window, reference_callback)

    print("\n--- STEP 1: REFERENCE ---")
    print("Click the two endpoints of the reference length.")
    print("After selecting 2 points, press any key to continue...")

    # Wait until the user presses a key after selecting 2 points.
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key != 255 and len(reference_points) == 2:
            break

    cv2.destroyWindow(reference_window)

    # Compute pixel distance between the two reference points.
    pixel_distance = float(np.linalg.norm(np.array(reference_points[0]) - np.array(reference_points[1])))
    if pixel_distance <= 0:
        print("Error: Reference pixel distance is zero.")
        return

    # Ask user for real-world distance so we can compute scale.
    print("\n--- SCALE INFORMATION ---")
    real_length = float(input("What is the real-world length of this distance? (e.g., 8.5): ").strip())
    unit = input("Unit (cm/m/km): ").strip()
    if real_length <= 0:
        print("Error: Real-world length must be positive.")
        return

    # pixels_per_unit is used to convert between pixels and physical units.
    pixels_per_unit = pixel_distance / real_length
    print(f"Scale: {pixels_per_unit:.4f} px/{unit}")

    # =========================================================
    # STEP 2: TARGET OBJECT SELECTION (ROI)
    # =========================================================
    print("\n--- STEP 2: TARGET OBJECT ---")
    print("Draw a bounding box around the target object and press ENTER.")

    roi_window = "Step 2: Select Target Object"
    cv2.namedWindow(roi_window, cv2.WINDOW_NORMAL)
    roi = cv2.selectROI(roi_window, image, fromCenter=False)
    cv2.destroyWindow(roi_window)

    x, y, w, h = map(int, roi)
    if w == 0 or h == 0:
        print("ROI selection cancelled.")
        return

    # Detect the target contour inside the ROI.
    target_contour = find_target_contour_in_roi(image, (x, y, w, h))
    if target_contour is None:
        print("Target object could not be detected (threshold/contrast issue possible).")
        return

    # =========================================================
    # STEP 3: MASK + AREA COMPUTATION
    # =========================================================
    # Create a full-size binary mask and fill the detected contour.
    object_mask = np.zeros((img_height, img_width), dtype=np.uint8)
    cv2.drawContours(object_mask, [target_contour], -1, 255, -1)

    # Pixel area is simply the number of non-zero pixels inside the mask.
    area_pixels = int(cv2.countNonZero(object_mask))

    # Convert pixel area to real-world area using (px per unit)^2.
    real_area = area_pixels / (pixels_per_unit ** 2)

    # =========================================================
    # STEP 4: GRID OVERLAY (FULL IMAGE) + COLORING (MASK ONLY)
    # =========================================================
    print("\n--- STEP 3: GRID AND RESULT ---")
    grid_spacing = float(input(f"Grid spacing in {unit} (e.g., 1): ").strip())
    if grid_spacing <= 0:
        print("Error: Grid spacing must be positive.")
        return

    # Convert user-specified spacing in physical units to pixels.
    spacing_px = int(round(grid_spacing * pixels_per_unit))
    spacing_px = max(6, spacing_px)

    grid_layer = draw_grid_layer(img_height, img_width, spacing_px, major_every=5)

    result = cv2.addWeighted(image, 1.0, grid_layer, 0.55, 0)
    result = colorize_mask(result, object_mask, color=(0, 255, 0), alpha=0.18)

    cv2.drawContours(result, [target_contour], -1, (0, 255, 0), 4)

    # =========================================================
    # TEXT ANNOTATIONS
    # =========================================================
    h, w = result.shape[:2]
    font_scale = w / 800.0
    thickness_main = max(2, int(font_scale * 3))
    thickness_shadow = max(3, int(font_scale * 4))

    text1 = f"Area: {real_area:.2f} {unit}^2"
    cv2.putText(result, text1, (130, 180), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 5)
    cv2.putText(result, text1, (125, 175), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 3)

    text2 = f"Grid: {grid_spacing:g} {unit}"
    cv2.putText(result, text2, (130, 250), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 5)
    cv2.putText(result, text2, (125, 245), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 3)

    print(f"\nResult: {real_area:.2f} {unit}^2 (pixel area: {area_pixels})")

    # =========================================================
    # SAVE + DISPLAY
    # =========================================================
    output_path = "result.jpg"
    cv2.imwrite(output_path, result)
    print(f"Result saved: {output_path}")

    cv2.imshow("Final Results", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
