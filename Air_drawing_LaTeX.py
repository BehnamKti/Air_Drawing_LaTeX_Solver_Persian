import cv2
import mediapipe as mp
import numpy as np
import time
import os
from fractions import Fraction

from tensorflow.keras.models import load_model

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# =========================================================
# MODEL / PREPROCESSING CONFIG
# =========================================================

MODEL_PATH = "persian_digits_classifier.h5"

# This must match the training pipeline. The supplied .h5 model does not store
# class names or input polarity, so verify these values against the training
# script / dataset loader.
MODEL_CLASSES = [
    '۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹',
    '+', '-', '×', '/', '='
]

# Keep the classifier's real class token separate from what is shown in the UI.
# The model was trained on a slash-shaped division symbol ('/'), while the UI
# may display it as the more recognizable division glyph ('÷').
DISPLAY_SYMBOL_MAP = {'/': '÷'}
LATEX_SYMBOL_MAP = {'×': r'\times', '/': r'\div'}

def display_symbol(token):
    return DISPLAY_SYMBOL_MAP.get(token, token)

def latex_symbol(token):
    return LATEX_SYMBOL_MAP.get(token, token)

PERSIAN_TO_ASCII = {
    persian: ascii_digit
    for persian, ascii_digit in zip(MODEL_CLASSES[:10], "0123456789")
}
ASCII_TO_PERSIAN = {
    ascii_digit: persian
    for persian, ascii_digit in PERSIAN_TO_ASCII.items()
}

# Preview runs only after the pen has been idle briefly. It never commits a
# result; thumbs-up always performs a fresh final segmentation and solve.
PREVIEW_IDLE_SECONDS = 0.75
PREVIEW_MIN_INTERVAL = 0.90

INVERT_FOR_MODEL = False

MODEL_SIZE = 32
CONTENT_SIZE = 28
MIN_NORMALIZED_STROKE = 2.4

# Drawing with a fixed width is more consistent than changing width with speed.
DRAW_THICKNESS = 7

# Component grouping keeps narrow components and joins the two bars of '='.
# Division is a single slash-shaped class ('/'), so it needs no dot grouping.
MIN_COMPONENT_PIXELS = 12
STACKED_X_OVERLAP = 0.45
MAX_STACKED_VERTICAL_GAP = 35
MAX_BROKEN_STROKE_GAP = 7

DEBUG_DIR = "debug_model_inputs"
os.makedirs(DEBUG_DIR, exist_ok=True)


# =========================================================
# MediaPipe Setup
# =========================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# =========================================================
# Webcam Setup
# =========================================================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# =========================================================
# Canvas
# =========================================================

canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

canvas_history   = []
previous_drawing = False
stroke_times     = []
SYMBOL_TIMEOUT   = 1.2

# =========================================================
# Smoothing Variables
# =========================================================

smooth_x = None
smooth_y = None
SMOOTHING = 0.35

# =========================================================
# Drawing State
# =========================================================

prev_point = None

# =========================================================
# Gesture Stability
# =========================================================

gesture_frames           = 0
GESTURE_STABILITY_FRAMES = 3

# =========================================================
# Solve Gesture Stability
# =========================================================

solve_frames         = 0
SOLVE_FRAME_THRESHOLD = 10
solve_triggered      = False

# =========================================================
# Performance
# =========================================================

frame_count = 0
results     = None

# =========================================================
# Utility Functions
# =========================================================

def get_pixel_coords(landmark, width, height):
    return (int(landmark.x * width), int(landmark.y * height))


def finger_up(hand_landmarks, tip_id, pip_id):
    return hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[pip_id].y


def normalize_symbol(roi):
    """
    Convert a binary ROI into the exact model input geometry:
      * white foreground on black background
      * preserved aspect ratio
      * centered in a 32x32 image
      * minimum normalized stroke width

    The returned image is uint8. Conversion to float32 [0, 1] happens in
    recognize_symbols().
    """
    if roi is None or roi.size == 0:
        raise ValueError("Empty symbol ROI")

    if roi.ndim == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    binary = np.where(roi > 0, 255, 0).astype(np.uint8)

    foreground = cv2.findNonZero(binary)
    if foreground is None:
        raise ValueError("No foreground pixels in symbol ROI")

    x, y, w, h = cv2.boundingRect(foreground)
    glyph = binary[y:y + h, x:x + w]

    scale = min(CONTENT_SIZE / max(w, 1), CONTENT_SIZE / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(glyph, (new_w, new_h), interpolation=interpolation)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    # Large air-drawn symbols can become one-pixel-wide after shrinking.
    # Measure with a black border (distanceTransform needs background pixels),
    # then thicken on a padded image so a 1-pixel line can actually expand.
    stroke_probe = cv2.copyMakeBorder(
        resized, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0
    )
    distance = cv2.distanceTransform(stroke_probe, cv2.DIST_L2, 5)
    estimated_stroke = 2.0 * float(distance.max()) if distance.size else 0.0

    if 0.0 < estimated_stroke < MIN_NORMALIZED_STROKE:
        stroke_probe = cv2.dilate(
            stroke_probe, np.ones((2, 2), np.uint8), iterations=1
        )
        thick_foreground = cv2.findNonZero(stroke_probe)
        tx, ty, tw, th = cv2.boundingRect(thick_foreground)
        resized = stroke_probe[ty:ty + th, tx:tx + tw]

    canvas_sym = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.uint8)
    x_off = (MODEL_SIZE - resized.shape[1]) // 2
    y_off = (MODEL_SIZE - resized.shape[0]) // 2

    canvas_sym[
        y_off:y_off + resized.shape[0],
        x_off:x_off + resized.shape[1]
    ] = resized

    return canvas_sym


def _axis_overlap(a1, a2, b1, b2):
    return max(0, min(a2, b2) - max(a1, b1))


def _axis_gap(a1, a2, b1, b2):
    if a2 < b1:
        return b1 - a2
    if b2 < a1:
        return a1 - b2
    return 0


def _components_belong_together(a, b):
    """
    Join:
      1. two vertically stacked horizontal bars belonging to '=';
      2. very close side-by-side fragments of one broken stroke.

    Unlike the original function, this does not merge every pair of symbols
    whose boxes happen to be within 20 pixels.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    x_overlap = _axis_overlap(ax, ax2, bx, bx2)
    y_overlap = _axis_overlap(ay, ay2, by, by2)

    x_overlap_ratio = x_overlap / max(1, min(aw, bw))
    y_overlap_ratio = y_overlap / max(1, min(ah, bh))

    horizontal_gap = _axis_gap(ax, ax2, bx, bx2)
    vertical_gap = _axis_gap(ay, ay2, by, by2)

    # Only merge stacked components as '=' when both components look like
    # horizontal bars. This avoids accidentally joining unrelated symbols.
    a_is_horizontal_bar = aw >= max(10, 2.0 * ah)
    b_is_horizontal_bar = bw >= max(10, 2.0 * bh)
    stacked_equals_parts = (
        a_is_horizontal_bar
        and b_is_horizontal_bar
        and x_overlap_ratio >= STACKED_X_OVERLAP
        and vertical_gap <= MAX_STACKED_VERTICAL_GAP
    )

    broken_side_by_side_stroke = (
        y_overlap_ratio >= 0.35
        and horizontal_gap <= MAX_BROKEN_STROKE_GAP
    )

    return stacked_equals_parts or broken_side_by_side_stroke


def group_component_boxes(boxes):
    """Group disconnected contours that belong to the same written symbol."""
    if not boxes:
        return []

    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_j] = root_i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _components_belong_together(boxes[i], boxes[j]):
                union(i, j)

    groups = {}
    for i, box in enumerate(boxes):
        groups.setdefault(find(i), []).append(box)

    merged = []
    for members in groups.values():
        x1 = min(box[0] for box in members)
        y1 = min(box[1] for box in members)
        x2 = max(box[0] + box[2] for box in members)
        y2 = max(box[1] + box[3] for box in members)
        merged.append((x1, y1, x2 - x1, y2 - y1))

    return sorted(merged, key=lambda box: box[0])


def _longest_foreground_run(values):
    """Return the longest contiguous non-zero run in a 1-D array."""
    best = 0
    current = 0
    for value in values:
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def analyze_symbol_geometry(symbol):
    """
    Extract simple, interpretable geometry from a normalized 32x32 symbol.

    These features are not a replacement for the CNN. They are used only as
    conservative guards for three known failure modes:
      * a tall vertical '۱' being called '+';
      * a simple oval '۰' being called '۵' or '۶';
      * a Persian '۲' with a top hook and narrow lower stem being called
        '۷', '+', or '۳';
      * a diagonal cross '×' being called '۵' or '۶'.
    """
    binary = (symbol > 127).astype(np.uint8)
    points = cv2.findNonZero(binary)

    if points is None:
        return {
            "empty": True,
            "aspect": 0.0,
            "angle": 0.0,
            "horizontal_run": 0.0,
            "vertical_run": 0.0,
            "bottom_run": 0.0,
            "top_run": 0.0,
            "top_center_x": 0.5,
            "middle_center_x": 0.5,
            "bottom_center_x": 0.5,
            "top_span": 0.0,
            "middle_span": 0.0,
            "bottom_span": 0.0,
            "hook_shift": 0.0,
            "lower_stem_drift": 1.0,
            "top_peak_count": 0,
            "hole_count": 0,
            "circularity": 0.0,
            "solidity": 0.0,
            "ellipse_error": 999.0,
            "width_symmetry_error": 1.0,
            "upper_lower_area_imbalance": 1.0,
            "top_outer_span": 0.0,
            "bottom_outer_span": 0.0,
            "top_bottom_span_delta": 1.0,
            "hole_area_ratio": 0.0,
            "hole_center_offset": 1.0,
            "diag_a_score": 0.0,
            "diag_b_score": 0.0,
            "diagonal_cross": False,
            "crossing": False,
        }

    x, y, w, h = cv2.boundingRect(points)
    glyph = binary[y:y + h, x:x + w]
    aspect = w / max(h, 1)

    # A true air-drawn zero is usually a vertically balanced ring. Persian ۵
    # can also contain one hole, so hole_count alone is not sufficient. These
    # profile features compare the outer width and ink mass of the upper and
    # lower halves. They are deliberately scale-independent.
    outer_width_profile = []
    for row in glyph:
        xs = np.flatnonzero(row)
        outer_width_profile.append(
            int(xs[-1] - xs[0] + 1) if xs.size else 0
        )
    outer_width_profile = np.asarray(outer_width_profile, dtype=np.float32)

    paired_width_errors = []
    for row_index in range(h // 2):
        opposite_index = h - 1 - row_index
        top_width = outer_width_profile[row_index]
        bottom_width = outer_width_profile[opposite_index]
        if top_width > 0 and bottom_width > 0:
            paired_width_errors.append(
                abs(float(top_width - bottom_width)) / max(w, 1)
            )
    width_symmetry_error = (
        float(np.mean(paired_width_errors))
        if paired_width_errors else 1.0
    )

    upper_ink = float(glyph[:max(1, h // 2)].sum())
    lower_ink = float(glyph[h // 2:].sum())
    total_ink = max(upper_ink + lower_ink, 1.0)
    upper_lower_area_imbalance = abs(upper_ink - lower_ink) / total_ink

    profile_band = max(1, int(round(0.22 * h)))
    top_outer_span = float(
        outer_width_profile[:profile_band].max() / max(w, 1)
    )
    bottom_outer_span = float(
        outer_width_profile[-profile_band:].max() / max(w, 1)
    )
    top_bottom_span_delta = abs(top_outer_span - bottom_outer_span)

    row_runs = np.array([
        _longest_foreground_run(row) for row in glyph
    ], dtype=np.float32)
    col_runs = np.array([
        _longest_foreground_run(column) for column in glyph.T
    ], dtype=np.float32)

    longest_row_index = int(np.argmax(row_runs)) if len(row_runs) else 0
    longest_col_index = int(np.argmax(col_runs)) if len(col_runs) else 0

    horizontal_run = float(row_runs.max() / max(w, 1))
    vertical_run = float(col_runs.max() / max(h, 1))

    top_limit = max(1, int(round(0.45 * h)))
    bottom_start = min(h - 1, int(round(0.60 * h)))
    top_run = float(row_runs[:top_limit].max() / max(w, 1))
    bottom_run = float(row_runs[bottom_start:].max() / max(w, 1))

    def band_stats(start_fraction, end_fraction):
        """Return normalized horizontal center and span for a height band."""
        start = min(h - 1, max(0, int(round(start_fraction * h))))
        end = min(h, max(start + 1, int(round(end_fraction * h))))
        band_y, band_x = np.where(glyph[start:end] > 0)
        if band_x.size == 0:
            return 0.5, 0.0
        center = float(np.mean(band_x) / max(w - 1, 1))
        span = float((band_x.max() - band_x.min() + 1) / max(w, 1))
        return center, span

    # Persian ۲ normally has one broad hook in the upper third and a much
    # narrower, nearly vertical stem below it. Unlike ۷, the lower and middle
    # centers stay on roughly the same side; unlike ۳, the middle band does not
    # remain wide because there is only one upper hook rather than two humps.
    top_center_x, top_span = band_stats(0.00, 0.34)
    middle_center_x, middle_span = band_stats(0.34, 0.67)
    bottom_center_x, bottom_span = band_stats(0.67, 1.00)
    lower_center_x = 0.5 * (middle_center_x + bottom_center_x)
    hook_shift = float(top_center_x - lower_center_x)
    lower_stem_drift = float(abs(middle_center_x - bottom_center_x))

    # Count broad peaks in the upper-band vertical projection. A typical ۲
    # has at most two peaks (stem side and hook tip), while ۳ usually produces
    # three because of its two adjacent humps. Smoothing and prominence checks
    # make this insensitive to one-pixel noise.
    top_end = max(2, int(round(0.36 * h)))
    top_projection = glyph[:top_end].sum(axis=0).astype(np.float32)
    top_projection /= max(float(top_end), 1.0)
    projection_kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    projection_kernel /= projection_kernel.sum()
    smooth_projection = np.convolve(
        top_projection, projection_kernel, mode='same'
    )

    peak_indices = []
    for peak_index in range(1, len(smooth_projection) - 1):
        is_local_maximum = (
            smooth_projection[peak_index] >= smooth_projection[peak_index - 1]
            and smooth_projection[peak_index] > smooth_projection[peak_index + 1]
        )
        if not is_local_maximum or smooth_projection[peak_index] < 0.18:
            continue

        left = max(0, peak_index - 4)
        right = min(len(smooth_projection), peak_index + 5)
        left_minimum = float(smooth_projection[left:peak_index + 1].min())
        right_minimum = float(smooth_projection[peak_index:right].min())
        prominence = float(
            smooth_projection[peak_index] - max(left_minimum, right_minimum)
        )
        if prominence < 0.08:
            continue

        if not peak_indices or peak_index - peak_indices[-1] >= 3:
            peak_indices.append(peak_index)
        elif smooth_projection[peak_index] > smooth_projection[peak_indices[-1]]:
            peak_indices[-1] = peak_index

    top_peak_count = len(peak_indices)

    # Check whether the strongest horizontal and vertical strokes intersect.
    y0 = max(0, longest_row_index - 1)
    y1 = min(h, longest_row_index + 2)
    x0 = max(0, longest_col_index - 1)
    x1 = min(w, longest_col_index + 2)
    crossing = bool(np.any(glyph[y0:y1, x0:x1]))

    # Dominant orientation. A Persian '۱' should be close to vertical; a '/'
    # is intentionally diagonal and should not be corrected to '۱'.
    coords = points.reshape(-1, 2).astype(np.float32)
    if len(coords) >= 2:
        vx, vy, _, _ = cv2.fitLine(
            coords, cv2.DIST_L2, 0, 0.01, 0.01
        ).flatten()
        angle = float(np.degrees(np.arctan2(vy, vx)) % 180.0)
    else:
        angle = 90.0

    glyph_u8 = glyph * 255
    contours, hierarchy = cv2.findContours(
        glyph_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )

    hole_count = 0
    hole_area_ratio = 0.0
    hole_center_offset = 1.0
    outer = None
    outer_index = None
    hierarchy_items = None

    if contours:
        if hierarchy is not None:
            hierarchy_items = hierarchy[0]
            outer_indices = [
                i for i, item in enumerate(hierarchy_items)
                if item[3] == -1
            ]
            if outer_indices:
                outer_index = max(
                    outer_indices,
                    key=lambda index: cv2.contourArea(contours[index]),
                )
                outer = contours[outer_index]

        if outer is None:
            outer_index = int(np.argmax([
                cv2.contourArea(contour) for contour in contours
            ]))
            outer = contours[outer_index]

        if hierarchy_items is not None and outer_index is not None:
            hole_indices = [
                i for i, item in enumerate(hierarchy_items)
                if item[3] == outer_index
            ]
            hole_count = len(hole_indices)

            if hole_indices:
                largest_hole_index = max(
                    hole_indices,
                    key=lambda index: cv2.contourArea(contours[index]),
                )
                largest_hole = contours[largest_hole_index]
                outer_area_for_hole = max(float(cv2.contourArea(outer)), 1.0)
                hole_area = float(cv2.contourArea(largest_hole))
                hole_area_ratio = hole_area / outer_area_for_hole

                moments = cv2.moments(largest_hole)
                if moments["m00"] > 0:
                    hole_cx = moments["m10"] / moments["m00"]
                    hole_cy = moments["m01"] / moments["m00"]
                    normalized_dx = (
                        hole_cx - (w - 1) / 2.0
                    ) / max(w, 1)
                    normalized_dy = (
                        hole_cy - (h - 1) / 2.0
                    ) / max(h, 1)
                    hole_center_offset = float(np.hypot(
                        normalized_dx, normalized_dy
                    ))

    circularity = 0.0
    solidity = 0.0
    ellipse_error = 999.0

    if outer is not None:
        area = float(cv2.contourArea(outer))
        perimeter = float(cv2.arcLength(outer, True))
        if perimeter > 0:
            circularity = float(4.0 * np.pi * area / (perimeter ** 2))

        hull = cv2.convexHull(outer)
        hull_area = float(cv2.contourArea(hull))
        if hull_area > 0:
            solidity = area / hull_area

        # A plain zero closely follows one ellipse. A loop with a tail, such
        # as many handwritten sixes, has a substantially larger residual.
        if len(outer) >= 5:
            (cx, cy), (axis_a, axis_b), ellipse_angle = cv2.fitEllipse(outer)
            semi_a = max(axis_a / 2.0, 1e-3)
            semi_b = max(axis_b / 2.0, 1e-3)
            theta = np.radians(ellipse_angle)
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)

            contour_points = outer[:, 0, :].astype(np.float32)
            dx = contour_points[:, 0] - cx
            dy = contour_points[:, 1] - cy
            rotated_x = cos_t * dx + sin_t * dy
            rotated_y = -sin_t * dx + cos_t * dy
            radii = np.sqrt(
                (rotated_x / semi_a) ** 2 +
                (rotated_y / semi_b) ** 2
            )
            ellipse_error = float(np.mean(np.abs(radii - 1.0)))

    # Detect an actual multiplication cross using two long line families with
    # opposite diagonal orientations. Curved digits may contain short diagonal
    # fragments, but they should not contain one long line in each family.
    diagonal_length = max(float(np.hypot(w, h)), 1.0)
    diag_a_score = 0.0
    diag_b_score = 0.0
    edges = cv2.Canny(glyph_u8, 50, 150)
    hough_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=5,
        minLineLength=max(5, int(round(0.32 * diagonal_length))),
        maxLineGap=5,
    )

    if hough_lines is not None:
        for line in hough_lines[:, 0, :]:
            x1, y1, x2, y2 = [float(value) for value in line]
            dx = x2 - x1
            dy = y2 - y1
            line_length = float(np.hypot(dx, dy))
            line_angle = float(
                np.degrees(np.arctan2(dy, dx)) % 180.0
            )
            line_score = line_length / diagonal_length

            if 20.0 <= line_angle <= 75.0:
                diag_a_score = max(diag_a_score, line_score)
            elif 105.0 <= line_angle <= 160.0:
                diag_b_score = max(diag_b_score, line_score)

    diagonal_cross = bool(
        diag_a_score >= 0.62 and diag_b_score >= 0.62
    )

    return {
        "empty": False,
        "aspect": float(aspect),
        "angle": float(angle),
        "horizontal_run": horizontal_run,
        "vertical_run": vertical_run,
        "bottom_run": bottom_run,
        "top_run": top_run,
        "top_center_x": top_center_x,
        "middle_center_x": middle_center_x,
        "bottom_center_x": bottom_center_x,
        "top_span": top_span,
        "middle_span": middle_span,
        "bottom_span": bottom_span,
        "hook_shift": hook_shift,
        "lower_stem_drift": lower_stem_drift,
        "top_peak_count": int(top_peak_count),
        "hole_count": int(hole_count),
        "circularity": float(circularity),
        "solidity": float(solidity),
        "ellipse_error": float(ellipse_error),
        "width_symmetry_error": float(width_symmetry_error),
        "upper_lower_area_imbalance": float(upper_lower_area_imbalance),
        "top_outer_span": float(top_outer_span),
        "bottom_outer_span": float(bottom_outer_span),
        "top_bottom_span_delta": float(top_bottom_span_delta),
        "hole_area_ratio": float(hole_area_ratio),
        "hole_center_offset": float(hole_center_offset),
        "diag_a_score": float(diag_a_score),
        "diag_b_score": float(diag_b_score),
        "diagonal_cross": diagonal_cross,
        "crossing": crossing,
    }


def apply_shape_guards(raw_token, symbol, probabilities):
    """
    Correct only strong, explainable shape/model contradictions.

    The CNN remains the primary classifier. These rules are deliberately
    narrow so they do not silently rewrite unrelated predictions.
    """
    features = analyze_symbol_geometry(symbol)
    if features["empty"]:
        return raw_token, None, features

    angle = features["angle"]
    vertical_deviation = abs(angle - 90.0)

    # Guard 1: Persian ۲ is a top hook attached to a narrow, stable lower
    # stem. It does not require a bottom baseline. Evaluate this before the
    # one-guard because a narrow ۲ can otherwise look like a vertical stroke.
    common_two_shape = (
        raw_token in {'۷', '+', '۳'}
        and features["hole_count"] == 0
        and 0.34 <= features["aspect"] <= 1.12
        and features["top_span"] >= 0.52
        and features["top_span"] >= features["middle_span"] + 0.14
        and features["top_span"] >= features["bottom_span"] + 0.18
        and features["hook_shift"] >= 0.10
        and features["lower_stem_drift"] <= 0.16
        and features["bottom_span"] <= 0.56
    )

    # A raw ۳ needs stricter evidence because both ۲ and ۳ can have a left
    # stem and rightward upper structure. The middle of ۳ usually remains
    # wide due to its second hump; the middle of ۲ narrows into the stem.
    if raw_token == '۳':
        two_like = (
            common_two_shape
            and features["middle_span"] <= 0.50
            and features["hook_shift"] >= 0.14
            and features["top_peak_count"] <= 2
        )
    else:
        two_like = (
            common_two_shape
            and features["middle_span"] <= 0.62
        )

    if two_like:
        return '۲', "single upper hook over a narrow stable stem", features

    # Guard 2: '+' must contain a meaningful horizontal arm. A tall, narrow,
    # nearly vertical stroke without the hook/stem pattern is Persian one.
    one_like = (
        features["aspect"] <= 0.48
        and vertical_deviation <= 28.0
        and features["hole_count"] == 0
    )
    if raw_token == '+' and one_like:
        return '۱', "tall vertical stroke without a plus arm", features

    # Guard 3: multiplication is two long, crossing diagonal stroke families.
    # Restrict the rewrite to the observed ۵/۶ confusion. The no-hole check
    # protects loop-shaped digits, and requiring both diagonals protects '/'.
    multiply_like = (
        raw_token in {'۵', '۶'}
        and features["hole_count"] == 0
        and 0.55 <= features["aspect"] <= 1.55
        and features["diagonal_cross"]
        and features["horizontal_run"] <= 0.78
        and features["vertical_run"] <= 0.78
    )
    if multiply_like:
        return '×', "two long opposite diagonals forming a cross", features

    # Guard 4: a clean, vertically balanced ring is zero. Persian ۵ can also
    # have one hole, so the v4 rule was too broad. The new rule additionally
    # requires similar upper/lower widths, balanced ink, and a centered hole.
    zero_like = (
        0.55 <= features["aspect"] <= 1.50
        and features["hole_count"] == 1
        and features["solidity"] >= 0.90
        and features["circularity"] >= 0.52
        and features["ellipse_error"] <= 0.18
        and features["width_symmetry_error"] <= 0.16
        and features["upper_lower_area_imbalance"] <= 0.18
        and features["top_bottom_span_delta"] <= 0.17
        and features["hole_area_ratio"] >= 0.10
        and features["hole_center_offset"] <= 0.18
    )
    if raw_token in {'۵', '۶'} and zero_like:
        return '۰', "vertically symmetric oval with a centered hole", features

    return raw_token, None, features


def recognize_symbols(normalized_symbols, model, verbose=True):
    """
    Predict a list of 32x32 uint8 symbol images, then apply conservative
    geometry guards for the observed confusion groups.

    Returns:
        recognised: list[str]
        equation:   str
        details:    list[dict]
    """
    if not normalized_symbols:
        return [], "", []

    batch = np.stack(normalized_symbols).astype(np.float32) / 255.0

    if INVERT_FOR_MODEL:
        batch = 1.0 - batch

    batch = batch[..., np.newaxis]

    if batch.shape[1:] != (MODEL_SIZE, MODEL_SIZE, 1):
        raise ValueError(f"Unexpected model batch shape: {batch.shape}")

    predictions = model.predict(batch, verbose=0)

    recognised = []
    details = []

    for symbol_index, pred in enumerate(predictions):
        raw_class_idx = int(np.argmax(pred))
        raw_token = MODEL_CLASSES[raw_class_idx]
        raw_confidence = float(pred[raw_class_idx]) * 100.0

        corrected_token, correction_reason, features = apply_shape_guards(
            raw_token,
            normalized_symbols[symbol_index],
            pred,
        )
        corrected_idx = MODEL_CLASSES.index(corrected_token)
        corrected_model_probability = float(pred[corrected_idx]) * 100.0

        recognised.append(corrected_token)
        details.append({
            "raw_token": raw_token,
            "raw_confidence": raw_confidence,
            "token": corrected_token,
            "token_model_probability": corrected_model_probability,
            "correction_reason": correction_reason,
            "features": features,
        })

        top3 = np.argsort(pred)[::-1][:3]
        top3_text = " | ".join(
            f"{MODEL_CLASSES[i]}({pred[i] * 100:.1f}%)"
            for i in top3
        )

        if verbose:
            model_image = batch[symbol_index, :, :, 0]
            print(
                f"  Input {symbol_index}: shape={model_image.shape}, "
                f"min={model_image.min():.3f}, max={model_image.max():.3f}, "
                f"mean={model_image.mean():.3f}, foreground="
                f"{np.mean(model_image > 0.5) * 100:.1f}%"
            )
            print(f"  Top-3 -> {top3_text}")
            print(
                "  Geometry -> "
                f"aspect={features['aspect']:.2f}, "
                f"angle={features['angle']:.1f}, "
                f"h_run={features['horizontal_run']:.2f}, "
                f"v_run={features['vertical_run']:.2f}, "
                f"top_run={features['top_run']:.2f}, "
                f"bottom_run={features['bottom_run']:.2f}, "
                f"top_span={features['top_span']:.2f}, "
                f"mid_span={features['middle_span']:.2f}, "
                f"bottom_span={features['bottom_span']:.2f}, "
                f"hook_shift={features['hook_shift']:.2f}, "
                f"stem_drift={features['lower_stem_drift']:.2f}, "
                f"top_peaks={features['top_peak_count']}, "
                f"holes={features['hole_count']}, "
                f"ellipse_error={features['ellipse_error']:.2f}, "
                f"width_sym={features['width_symmetry_error']:.2f}, "
                f"ink_imbalance={features['upper_lower_area_imbalance']:.2f}, "
                f"span_delta={features['top_bottom_span_delta']:.2f}, "
                f"hole_ratio={features['hole_area_ratio']:.2f}, "
                f"hole_offset={features['hole_center_offset']:.2f}, "
                f"diag=({features['diag_a_score']:.2f},"
                f"{features['diag_b_score']:.2f})"
            )
            if correction_reason:
                print(
                    f"  Shape guard -> '{raw_token}' changed to "
                    f"'{corrected_token}': {correction_reason}"
                )

    equation = " ".join(recognised)
    return recognised, equation, details



# =========================================================
# Segmentation, formatting, LaTeX, and arithmetic
# =========================================================

_UI_FONT_CACHE = {}


def _get_ui_font(size):
    if not PIL_AVAILABLE:
        return None
    if size in _UI_FONT_CACHE:
        return _UI_FONT_CACHE[size]

    candidates = [
        # Windows fonts with Persian/Arabic numeral coverage.
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/arial.ttf",
        # Common Linux fonts.
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansArabic-Regular.ttf",
        # Pillow/fontconfig may resolve this by name.
        "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            font = ImageFont.truetype(candidate, size=size)
            _UI_FONT_CACHE[size] = font
            return font
        except OSError:
            continue

    font = ImageFont.load_default()
    _UI_FONT_CACHE[size] = font
    return font


def draw_unicode_text(image_bgr, text, position, font_size=22,
                      color_bgr=(255, 255, 255)):
    """Draw Unicode text without requiring Pillow's optional libraqm.

    Persian digits do not need complex Arabic shaping, so passing Pillow's
    ``direction`` argument is unnecessary. On Pillow builds without libraqm,
    that argument raises ``KeyError``. The plain draw call works on standard
    Windows Pillow installations.
    """
    if not text:
        return image_bgr

    if not PIL_AVAILABLE:
        cv2.putText(
            image_bgr, text, position, cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color_bgr, 1, cv2.LINE_AA
        )
        return image_bgr

    try:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_image)
        font = _get_ui_font(font_size)
        color_rgb = tuple(reversed(color_bgr))

        # Do not pass direction/language/features here. Those options require
        # Pillow to be compiled with libraqm, which is commonly absent on
        # Windows virtual environments.
        draw.text(position, text, font=font, fill=color_rgb)
        return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)

    except (KeyError, TypeError, ValueError, OSError, RuntimeError, UnicodeError) as exc:
        # UI text rendering must never stop the recognition loop. This fallback
        # may not render Persian glyphs perfectly, but keeps the application
        # operational and exposes the underlying Pillow issue once.
        if not getattr(draw_unicode_text, "_warning_shown", False):
            print(f"Pillow Unicode rendering fallback: {exc}")
            draw_unicode_text._warning_shown = True

        cv2.putText(
            image_bgr, str(text), position, cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color_bgr, 1, cv2.LINE_AA
        )
        return image_bgr


def group_tokens(tokens):
    """Combine adjacent classified digit symbols into multi-digit numbers."""
    grouped = []
    digits = []

    def flush_digits():
        if digits:
            grouped.append("".join(digits))
            digits.clear()

    for token in tokens:
        if token in PERSIAN_TO_ASCII:
            digits.append(PERSIAN_TO_ASCII[token])
        else:
            flush_digits()
            grouped.append(token)
    flush_digits()
    return grouped


def ascii_to_persian(text):
    return "".join(ASCII_TO_PERSIAN.get(char, char) for char in str(text))


def tokens_to_display(tokens):
    parts = []
    for item in group_tokens(tokens):
        if item.isdigit():
            parts.append(ascii_to_persian(item))
        else:
            parts.append(display_symbol(item))
    return " ".join(parts)


def tokens_to_latex(tokens):
    parts = []
    for item in group_tokens(tokens):
        if item.isdigit():
            parts.append(item)
        else:
            parts.append(latex_symbol(item))
    return " ".join(parts)


def fraction_to_ascii(value):
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def fraction_to_display(value):
    return ascii_to_persian(fraction_to_ascii(value))


def fraction_to_latex(value):
    if value.denominator == 1:
        return str(value.numerator)
    sign = "-" if value.numerator < 0 else ""
    return (
        f"{sign}\\frac{{{abs(value.numerator)}}}"
        f"{{{value.denominator}}}"
    )


class ArithmeticSyntaxError(ValueError):
    pass


def evaluate_expression_tokens(symbol_tokens):
    """
    Evaluate digits and + - × / using exact Fractions.

    No eval() is used. The grammar supports operator precedence and unary
    plus/minus but intentionally excludes any token outside the 15 classes.
    """
    lexemes = group_tokens(symbol_tokens)
    if not lexemes:
        raise ArithmeticSyntaxError("empty expression")
    if '=' in lexemes:
        raise ArithmeticSyntaxError("unexpected '=' inside expression")

    position = 0

    def parse_factor():
        nonlocal position
        sign = 1
        while position < len(lexemes) and lexemes[position] in {'+', '-'}:
            if lexemes[position] == '-':
                sign *= -1
            position += 1

        if position >= len(lexemes) or not lexemes[position].isdigit():
            raise ArithmeticSyntaxError("expected a number")
        value = Fraction(sign * int(lexemes[position]), 1)
        position += 1
        return value

    def parse_term():
        nonlocal position
        value = parse_factor()
        while position < len(lexemes) and lexemes[position] in {'×', '/'}:
            operator = lexemes[position]
            position += 1
            right = parse_factor()
            if operator == '×':
                value *= right
            else:
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                value /= right
        return value

    def parse_expression():
        nonlocal position
        value = parse_term()
        while position < len(lexemes) and lexemes[position] in {'+', '-'}:
            operator = lexemes[position]
            position += 1
            right = parse_term()
            value = value + right if operator == '+' else value - right
        return value

    result = parse_expression()
    if position != len(lexemes):
        raise ArithmeticSyntaxError(
            f"unexpected token '{lexemes[position]}'"
        )
    return result


def solve_recognised_tokens(tokens):
    """
    Convert and solve/verify the recognised sequence.

    Supported forms:
      ۱۲ + ۳ =      -> computes and appends ۱۵
      ۱۲ + ۳ = ۱۵   -> verifies both sides
      ۱۲ + ۳        -> computes on thumbs-up, while preview remains noncommittal
    """
    equals_positions = [i for i, token in enumerate(tokens) if token == '=']
    input_latex = tokens_to_latex(tokens)

    if len(equals_positions) > 1:
        raise ArithmeticSyntaxError("only one '=' is supported")

    if not equals_positions:
        value = evaluate_expression_tokens(tokens)
        return {
            "mode": "solved_expression",
            "latex": f"{input_latex} = {fraction_to_latex(value)}",
            "display": f"{tokens_to_display(tokens)} = {fraction_to_display(value)}",
            "status": f"Result: {fraction_to_display(value)}",
            "value": value,
        }

    equals_index = equals_positions[0]
    left_tokens = tokens[:equals_index]
    right_tokens = tokens[equals_index + 1:]

    if not left_tokens:
        raise ArithmeticSyntaxError("the left side of '=' is empty")

    left_value = evaluate_expression_tokens(left_tokens)

    if not right_tokens:
        return {
            "mode": "solved_equation",
            "latex": (
                f"{tokens_to_latex(left_tokens)} = "
                f"{fraction_to_latex(left_value)}"
            ),
            "display": (
                f"{tokens_to_display(left_tokens)} = "
                f"{fraction_to_display(left_value)}"
            ),
            "status": f"Solved: {fraction_to_display(left_value)}",
            "value": left_value,
        }

    right_value = evaluate_expression_tokens(right_tokens)
    is_correct = left_value == right_value
    if is_correct:
        status = "Equation is correct"
    else:
        status = (
            f"Incorrect: left={fraction_to_display(left_value)}, "
            f"right={fraction_to_display(right_value)}"
        )

    return {
        "mode": "verified_equation",
        "latex": input_latex,
        "display": tokens_to_display(tokens),
        "status": status,
        "left_value": left_value,
        "right_value": right_value,
        "is_correct": is_correct,
    }


def render_latex_result(latex_source, status):
    """Render LaTeX with Matplotlib mathtext; no system LaTeX install needed."""
    if MATPLOTLIB_AVAILABLE:
        figure = Figure(figsize=(8.0, 2.2), dpi=100, facecolor="white")
        canvas_agg = FigureCanvasAgg(figure)
        axis = figure.add_axes([0, 0, 1, 1])
        axis.axis("off")
        axis.text(
            0.5, 0.62, f"${latex_source}$",
            ha="center", va="center", fontsize=30, color="black"
        )
        axis.text(
            0.5, 0.18, status,
            ha="center", va="center", fontsize=13, color="black"
        )
        canvas_agg.draw()
        rgba = np.asarray(canvas_agg.buffer_rgba())
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    panel = np.full((220, 800, 3), 255, dtype=np.uint8)
    cv2.putText(
        panel, f"LaTeX: {latex_source}", (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA
    )
    return draw_unicode_text(panel, status, (20, 145), 22, (0, 0, 0))


def segment_canvas(source_canvas, model, save_debug=False, verbose=False):
    """Run the same segmentation/classification for preview and final solve."""
    frozen_canvas = source_canvas.copy()
    gray = cv2.cvtColor(frozen_canvas, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    raw_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        pixel_count = cv2.countNonZero(thresh[y:y + h, x:x + w])
        if pixel_count >= MIN_COMPONENT_PIXELS:
            raw_boxes.append((x, y, w, h))

    raw_boxes.sort(key=lambda box: box[0])
    boxes = group_component_boxes(raw_boxes)

    if verbose:
        print(
            f"Components kept: {len(raw_boxes)} -> "
            f"symbols after grouping: {len(boxes)}"
        )
        print(f"Raw boxes: {raw_boxes}")
        print(f"Grouped boxes: {boxes}")

    normalized_symbols = []
    raw_symbols = []
    run_dir = None

    if save_debug:
        run_dir = os.path.join(DEBUG_DIR, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(run_dir, exist_ok=True)

    for i, (x, y, w, h) in enumerate(boxes):
        roi = thresh[y:y + h, x:x + w]
        normalized = normalize_symbol(roi)
        raw_symbols.append(roi)
        normalized_symbols.append(normalized)

        if run_dir:
            cv2.imwrite(os.path.join(run_dir, f"{i:02d}_raw.png"), roi)
            cv2.imwrite(
                os.path.join(run_dir, f"{i:02d}_model.png"), normalized
            )

    recognised, canonical_equation, details = recognize_symbols(
        normalized_symbols, model, verbose=verbose
    )

    return {
        "threshold": thresh,
        "raw_boxes": raw_boxes,
        "boxes": boxes,
        "raw_symbols": raw_symbols,
        "normalized_symbols": normalized_symbols,
        "tokens": recognised,
        "canonical_equation": canonical_equation,
        "display_equation": tokens_to_display(recognised),
        "latex": tokens_to_latex(recognised),
        "details": details,
        "run_dir": run_dir,
    }


# =========================================================
# UI
# =========================================================

print("=" * 65)
print("AIR DRAWING + SEGMENTATION")
print("=" * 65)
print("✌️  Index + Middle Up -> DRAW")
print("Live preview appears after a short drawing pause")
print("👍 Thumbs Up Hold -> SEGMENT + LATEX + SOLVE")
print("Press 'c' -> Clear canvas")
print("Press 'u' -> Undo last symbol")
print("Press 'q' -> Quit")
print("=" * 65)

# =========================================================
# Load Trained Model
# =========================================================

print("Loading Farsi math recognizer...")
model = load_model(MODEL_PATH, compile=False)

if tuple(model.input_shape[1:]) != (MODEL_SIZE, MODEL_SIZE, 1):
    raise ValueError(
        f"Model expects {model.input_shape}, but preprocessing produces "
        f"(None, {MODEL_SIZE}, {MODEL_SIZE}, 1)"
    )
if int(model.output_shape[-1]) != len(MODEL_CLASSES):
    raise ValueError(
        f"Model has {model.output_shape[-1]} outputs, but "
        f"{len(MODEL_CLASSES)} class names were configured"
    )

dummy_input = np.zeros((1, MODEL_SIZE, MODEL_SIZE, 1), dtype=np.float32)
model.predict(dummy_input, verbose=0)

print("Model loaded successfully.")
print(f"Input shape: {model.input_shape}")
print(f"Output shape: {model.output_shape}")
print(f"INVERT_FOR_MODEL = {INVERT_FOR_MODEL}")
print("=" * 65)

last_equation = ""
last_latex = ""
last_solution_status = ""
preview_equation = ""
preview_latex = ""
preview_hint = "Draw an expression"
preview_dirty = False
last_canvas_change_time = 0.0
last_preview_time = 0.0

# =========================================================
# Main Loop
# =========================================================

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    frame_count += 1

    if frame_count % 2 == 0:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

    index_pos = None
    drawing   = False
    thumbs_up = False

    if results and results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(180, 180, 180), thickness=1),
            mp_draw.DrawingSpec(color=(120, 120, 120), thickness=1)
        )

        index_tip = hand_landmarks.landmark[8]
        raw_x, raw_y = get_pixel_coords(index_tip, frame_width, frame_height)

        if smooth_x is None:
            smooth_x, smooth_y = raw_x, raw_y
        else:
            smooth_x = int(SMOOTHING * raw_x + (1 - SMOOTHING) * smooth_x)
            smooth_y = int(SMOOTHING * raw_y + (1 - SMOOTHING) * smooth_y)

        index_pos = (smooth_x, smooth_y)

        index_up  = finger_up(hand_landmarks, 8, 6)
        middle_up = finger_up(hand_landmarks, 12, 10)
        ring_up   = finger_up(hand_landmarks, 16, 14)
        pinky_up  = finger_up(hand_landmarks, 20, 18)

        raw_drawing = (index_up and middle_up and not ring_up and not pinky_up)
        gesture_frames = gesture_frames + 1 if raw_drawing else 0
        drawing = (gesture_frames >= GESTURE_STABILITY_FRAMES)

        thumb_mcp = hand_landmarks.landmark[2]
        thumb_tip = hand_landmarks.landmark[4]
        thumb_vertical = thumb_mcp.y - thumb_tip.y

        thumbs_up = (thumb_vertical > 0.1 and
                     not index_up and not middle_up and
                     not ring_up and not pinky_up)

        cv2.circle(frame, index_pos, 12,
                   (0, 255, 0) if drawing else (0, 0, 255),
                   -1 if drawing else 2)

        if previous_drawing and not drawing:
            stroke_times.append(time.time())

        if not previous_drawing and drawing:
            canvas_history.append(canvas.copy())
            preview_dirty = True
            last_canvas_change_time = time.time()
            last_solution_status = ""
            last_latex = ""
            print(f"New stroke started. History size: {len(canvas_history)}")
            if stroke_times and time.time() - stroke_times[-1] > SYMBOL_TIMEOUT:
                print("(New symbol - timeout reached)")

        previous_drawing = drawing

        if drawing:
            if prev_point is None:
                # Preserve a tap/short dot; the old code drew nothing here.
                cv2.circle(
                    canvas,
                    index_pos,
                    max(1, DRAW_THICKNESS // 2),
                    (255, 255, 255),
                    -1,
                    lineType=cv2.LINE_AA
                )
            else:
                cv2.line(
                    canvas,
                    prev_point,
                    index_pos,
                    (255, 255, 255),
                    DRAW_THICKNESS,
                    lineType=cv2.LINE_AA
                )
                cv2.circle(
                    canvas,
                    index_pos,
                    max(1, DRAW_THICKNESS // 2),
                    (255, 255, 255),
                    -1,
                    lineType=cv2.LINE_AA
                )

        if drawing:
            preview_dirty = True
            last_canvas_change_time = time.time()

        prev_point = index_pos if drawing else None
    else:
        if previous_drawing:
            stroke_times.append(time.time())
        prev_point = None
        previous_drawing = False
        gesture_frames = 0

    # =====================================================
    # NON-COMMITTING LIVE PREVIEW
    # =====================================================
    now = time.time()
    preview_ready = (
        preview_dirty
        and not drawing
        and not thumbs_up
        and now - last_canvas_change_time >= PREVIEW_IDLE_SECONDS
        and now - last_preview_time >= PREVIEW_MIN_INTERVAL
    )

    if preview_ready:
        try:
            preview_result = segment_canvas(
                canvas, model, save_debug=False, verbose=False
            )
            preview_equation = preview_result["display_equation"]
            preview_latex = preview_result["latex"]
            if preview_result["tokens"]:
                preview_hint = (
                    "Ready: thumbs up to solve"
                    if '=' in preview_result["tokens"]
                    else "Preview only: add '=' or thumbs up to evaluate"
                )
            else:
                preview_hint = "Draw an expression"
        except Exception as preview_error:
            preview_equation = ""
            preview_latex = ""
            preview_hint = f"Preview unavailable: {preview_error}"

        preview_dirty = False
        last_preview_time = now

    # Latch the solve gesture so a held thumb triggers segmentation only once.
    if thumbs_up and not solve_triggered:
        solve_frames += 1
    elif not thumbs_up:
        solve_frames = 0
        solve_triggered = False

    # =====================================================
    # FINAL SEGMENTATION + LATEX + SOLVE
    # =====================================================
    if solve_frames >= SOLVE_FRAME_THRESHOLD and not solve_triggered:
        print("\n" + "=" * 50)
        print("FINAL SEGMENTATION / LATEX / SOLVE")
        print("=" * 50)
        solve_triggered = True

        try:
            final_result = segment_canvas(
                canvas, model, save_debug=True, verbose=True
            )
            recognised = final_result["tokens"]
            prediction_details = final_result["details"]
            boxes = final_result["boxes"]
            thresh = final_result["threshold"]
            normalized_symbols = final_result["normalized_symbols"]
            display_equation = final_result["display_equation"]
            latex_input = final_result["latex"]

            if not recognised:
                raise ArithmeticSyntaxError("no symbols were detected")

            solution = solve_recognised_tokens(recognised)
            last_equation = solution["display"]
            last_latex = solution["latex"]
            last_solution_status = solution["status"]

            preview_equation = display_equation
            preview_latex = latex_input
            preview_hint = "Solved — clear or continue editing"
            preview_dirty = False

            print(f"Detected {len(normalized_symbols)} symbols")
            print(f"Detected expression: {display_equation}")
            print(f"Input LaTeX:         {latex_input}")
            print(f"Final LaTeX:         {last_latex}")
            print(f"Status:              {last_solution_status}")

            for i, (token, detail) in enumerate(
                zip(recognised, prediction_details)
            ):
                shown = display_symbol(token)
                if detail["correction_reason"]:
                    print(
                        f"  Symbol {i}: raw model '{detail['raw_token']}' "
                        f"({detail['raw_confidence']:.1f}%) -> "
                        f"corrected '{shown}' by shape guard"
                    )
                else:
                    print(
                        f"  Symbol {i}: '{shown}' "
                        f"({detail['raw_confidence']:.1f}%)"
                    )

            segmentation_view = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
            for i, (x, y, w, h) in enumerate(boxes):
                cv2.rectangle(
                    segmentation_view, (x, y), (x + w, y + h),
                    (0, 255, 0), 2
                )
                if i < len(recognised):
                    detail = prediction_details[i]
                    score_text = (
                        "shape" if detail["correction_reason"]
                        else f"{detail['raw_confidence']:.0f}%"
                    )
                    segmentation_view = draw_unicode_text(
                        segmentation_view,
                        display_symbol(recognised[i]),
                        (x, max(0, y - 28)),
                        24,
                        (0, 255, 255),
                    )
                    cv2.putText(
                        segmentation_view, score_text,
                        (x, min(segmentation_view.shape[0] - 5, y + h + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA
                    )

            segmentation_view = draw_unicode_text(
                segmentation_view,
                f"Detected: {display_equation}",
                (10, 8),
                23,
                (255, 255, 0),
            )
            cv2.imshow("Segmentation", segmentation_view)

            latex_panel = render_latex_result(last_latex, last_solution_status)
            cv2.imshow("LaTeX Result", latex_panel)

            if final_result["run_dir"]:
                print(
                    "Saved raw and exact model images to: "
                    f"{final_result['run_dir']}"
                )

        except (ArithmeticSyntaxError, ZeroDivisionError, ValueError) as error:
            last_solution_status = f"Cannot solve: {error}"
            last_latex = preview_latex
            preview_hint = "Fix the expression and try thumbs up again"
            print(last_solution_status)

            error_panel = np.full((180, 800, 3), 255, dtype=np.uint8)
            error_panel = draw_unicode_text(
                error_panel, last_solution_status, (20, 60), 24, (0, 0, 255)
            )
            cv2.imshow("LaTeX Result", error_panel)

    # =====================================================
    # Combine Frame + Canvas
    # =====================================================
    display = cv2.add(frame, canvas)

    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (frame_width, 175), (0, 0, 0), -1)
    display = cv2.addWeighted(display, 0.75, overlay, 0.25, 0)

    status = "DRAWING" if drawing else "READY"
    status_color = (0, 255, 0) if drawing else (0, 0, 255)
    cv2.putText(
        display, f"MODE: {status}", (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2
    )

    if thumbs_up:
        progress = min(
            100, int((solve_frames / SOLVE_FRAME_THRESHOLD) * 100)
        )
        cv2.putText(
            display, f"SOLVING: {progress}%", (15, 58),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
        )
    else:
        cv2.putText(
            display, "Thumbs up: segment + LaTeX + solve", (15, 58),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1
        )

    cv2.putText(
        display, "Draw | c Clear | u Undo | q Quit", (15, 84),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1
    )

    preview_text = preview_equation if preview_equation else "..."
    display = draw_unicode_text(
        display, f"Preview: {preview_text}",
        (15, 94), 22, (0, 255, 255)
    )
    display = draw_unicode_text(
        display, preview_hint,
        (15, 124), 18, (210, 210, 210)
    )

    if last_solution_status:
        display = draw_unicode_text(
            display, last_solution_status,
            (15, 148), 18, (0, 255, 0)
        )

    cv2.imshow("Air Drawing", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0
        prev_point = None
        canvas_history.clear()
        stroke_times.clear()
        last_equation = ""
        last_latex = ""
        last_solution_status = ""
        preview_equation = ""
        preview_latex = ""
        preview_hint = "Draw an expression"
        preview_dirty = False
        last_canvas_change_time = 0.0
        smooth_x = smooth_y = None
        previous_drawing = False
        gesture_frames = 0
        solve_frames = 0
        solve_triggered = False
        for window_name in ("Segmentation", "LaTeX Result"):
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
        print("Canvas cleared")
    elif key == ord('u'):
        if canvas_history:
            canvas[:] = canvas_history.pop()
            prev_point = None
            smooth_x = smooth_y = None
            stroke_times.clear()
            preview_equation = ""
            preview_latex = ""
            preview_hint = "Updating preview..."
            preview_dirty = True
            last_canvas_change_time = time.time()
            last_solution_status = ""
            last_latex = ""
            print(f"Undo. History size: {len(canvas_history)}")
        else:
            print("Nothing to undo")

# =========================================================
# Cleanup
# =========================================================

cap.release()
cv2.destroyAllWindows()
print("Program ended.")