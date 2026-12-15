import cv2
import numpy as np

# =======================================================
# DOT POSITION SLIDERS (PERFECT SQUARE UPDATE)
# We now anchor the dot to the left segment, and force the 
# ROI to be a perfect square based on the segment's width.
# =======================================================
DOT_X_POSITION = 1.00  # 0.0 = Left edge of digit, 1.0 = Right edge of digit.
                       # 1.00 places the center of the dot directly on the right edge.

DOT_Y_POSITION = 0.95  # 0.0 = Top edge of digit, 1.0 = Bottom edge of digit.
                       # 0.95 places it near the bottom.

DOT_SIZE_RATIO = 0.25  # Side length of the square ROI, as a fraction of the 
                       # digit's WIDTH (e.g., 0.25 = 25% of the digit's width).

# =======================================================
# 1. THE THRESHOLDING & DEBUG VISUALIZER
# =======================================================
_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _get_segment_boxes(h, w):
    """Returns [y1, y2, x1, x2] ROIs for the 7 segments (a-g), sized to avoid horizontal/vertical overlap."""
    return [
        [int(h * 0.03), int(h * 0.21), int(w * 0.30), int(w * 0.72)],  # 0: Top
        [int(h * 0.20), int(h * 0.42), int(w * 0.04), int(w * 0.34)],  # 1: Top-Left
        [int(h * 0.20), int(h * 0.42), int(w * 0.66), int(w * 0.98)],  # 2: Top-Right
        [int(h * 0.38), int(h * 0.58), int(w * 0.28), int(w * 0.72)],  # 3: Middle
        [int(h * 0.56), int(h * 0.78), int(w * 0.02), int(w * 0.32)],  # 4: Bottom-Left
        [int(h * 0.56), int(h * 0.78), int(w * 0.64), int(w * 0.94)],  # 5: Bottom-Right
        [int(h * 0.78), int(h * 0.97), int(w * 0.26), int(w * 0.72)],  # 6: Bottom
    ]


def apply_threshold(crop_img):
    """
    Extracts bright LED segments cleanly without requiring pure-white clipping
    on all 3 BGR channels (which causes notches/flicker on red LEDs) and
    without picking up dim outer red halo or matte bezel reflections.
    """
    if crop_img is None or crop_img.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    # Weight Red higher than standard BGR2GRAY so red LED cores stay solid
    # while outer low-G/B red glow and dimmer gray bezels stay below threshold.
    b, g, r = cv2.split(crop_img)
    score = cv2.addWeighted(r, 0.50, g, 0.30, 0)
    score = cv2.addWeighted(score, 1.0, b, 0.20, 0)

    if score.shape[0] >= 3 and score.shape[1] >= 3:
        score = cv2.GaussianBlur(score, (3, 3), 0)

    _, thresh = cv2.threshold(score, 150, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, _MORPH_KERNEL)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, _MORPH_KERNEL)
    return thresh


def get_debug_threshold_image(crop_img):
    thresh = apply_threshold(crop_img)
    debug_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    h, w = thresh.shape

    for y1, y2, x1, x2 in _get_segment_boxes(h, w):
        if y2 > y1 and x2 > x1:
            # Bright Magenta for high visibility (1px so mask remains clear)
            cv2.rectangle(debug_bgr, (x1, y1), (x2, y2), (255, 0, 255), 1)

    return debug_bgr


# =======================================================
# 2. THE DECIMAL DOT DETECTOR (Square anchored to Left Segment)
# =======================================================
def get_dot_roi_between(left_segment, right_segment, frame_w=None, frame_h=None):
    """
    Computes the dot's ROI anchored to the bottom right of the left segment.
    Forces the ROI to be a perfect square based on the segment's width.
    """
    lx1, ly1, lx2, ly2 = left_segment["x1"], left_segment["y1"], left_segment["x2"], left_segment["y2"]

    # Base dimensions entirely on the left segment
    seg_w = max(1, lx2 - lx1)
    seg_h = max(1, ly2 - ly1)

    # Position center based on sliders
    center_x = lx1 + (seg_w * DOT_X_POSITION)
    center_y = ly1 + (seg_h * DOT_Y_POSITION)

    # Force a perfect square based solely on the segment's width
    square_side = max(4, int(seg_w * DOT_SIZE_RATIO))

    x1 = int(center_x - square_side / 2)
    y1 = int(center_y - square_side / 2)
    x2 = int(center_x + square_side / 2)
    y2 = int(center_y + square_side / 2)

    # Clamp to frame edges to prevent numpy wrapping errors
    if frame_w is not None:
        x1 = max(0, x1)
        x2 = min(frame_w, x2)
    if frame_h is not None:
        y1 = max(0, y1)
        y2 = min(frame_h, y2)

    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def find_decimal(crop_img, fill_ratio=0.15):
    """Takes an already-cropped dot ROI image and returns '.' or ''."""
    thresh = apply_threshold(crop_img)
    total_pixels = thresh.shape[0] * thresh.shape[1]
    if total_pixels == 0:
        return ""
    lit_pixels = cv2.countNonZero(thresh)

    if (lit_pixels / total_pixels) > fill_ratio:
        return "."
    return ""


def find_decimal_between(frame, left_segment, right_segment, fill_ratio=0.15):
    frame_h, frame_w = frame.shape[:2]
    roi = get_dot_roi_between(left_segment, right_segment, frame_w=frame_w, frame_h=frame_h)

    if roi["x2"] <= roi["x1"] or roi["y2"] <= roi["y1"]:
        return ""

    crop = frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]
    if crop.size == 0:
        return ""
    return find_decimal(crop, fill_ratio=fill_ratio)


def draw_dot_roi_debug(frame, left_segment, right_segment, color=(255, 0, 0)): # Changed to Blue to match your screenshot
    frame_h, frame_w = frame.shape[:2]
    roi = get_dot_roi_between(left_segment, right_segment, frame_w=frame_w, frame_h=frame_h)
    
    cv2.rectangle(frame, (roi["x1"], roi["y1"]), (roi["x2"], roi["y2"]), color, 2)
    
    return frame


# =======================================================
# 3. THE 7-SEGMENT CHARACTER READER 
# =======================================================
def find_character(crop_img, fill_ratio=0.35):
    thresh = apply_threshold(crop_img)
    h, w = thresh.shape

    segments = _get_segment_boxes(h, w)

    segment_states = []

    for seg in segments:
        y1, y2, x1, x2 = seg
        if y2 <= y1 or x2 <= x1:
            segment_states.append(0)
            continue

        region = thresh[y1:y2, x1:x2]
        total_area = region.shape[0] * region.shape[1]

        if total_area == 0:
            segment_states.append(0)
            continue

        lit_area = cv2.countNonZero(region)

        if (lit_area / total_area) > fill_ratio:
            segment_states.append(1)
        else:
            segment_states.append(0)

    state_tuple = tuple(segment_states)

    # Segment tuple order: (Top, Top-Left, Top-Right, Middle, Bottom-Left, Bottom-Right, Bottom)
    # Digits keep priority for glyphs shared on 7-segment displays (0/O, 1/I, 2/Z, 5/S, 6, 8/B, 9/g).
    DIGIT_MAP = {
        # Digits
        (1, 1, 1, 0, 1, 1, 1): "0",
        (0, 0, 1, 0, 0, 1, 0): "1",
        (1, 0, 1, 1, 1, 0, 1): "2",
        (1, 0, 1, 1, 0, 1, 1): "3",
        (0, 1, 1, 1, 0, 1, 0): "4",
        (1, 1, 0, 1, 0, 1, 1): "5",
        (1, 1, 0, 1, 1, 1, 1): "6",
        (1, 0, 1, 0, 0, 1, 0): "7",
        (1, 1, 1, 0, 0, 1, 0): "7",  # hooked 7
        (1, 1, 1, 1, 1, 1, 1): "8",
        (1, 1, 1, 1, 0, 1, 1): "9",
        # Letters (uppercase & lowercase representable on 7-segment)
        (1, 1, 1, 1, 1, 1, 0): "A",
        (1, 0, 1, 1, 1, 1, 1): "a",
        (0, 1, 0, 1, 1, 1, 1): "b",
        (1, 1, 0, 0, 1, 0, 1): "C",
        (0, 0, 0, 1, 1, 0, 1): "c",
        (0, 0, 1, 1, 1, 1, 1): "d",
        (1, 1, 0, 1, 1, 0, 1): "E",
        (1, 1, 1, 1, 1, 0, 1): "e",
        (1, 1, 0, 1, 1, 0, 0): "F",
        (1, 1, 0, 0, 1, 1, 1): "G",
        (0, 1, 1, 1, 1, 1, 0): "H",
        (0, 1, 0, 1, 1, 1, 0): "h",
        (0, 1, 0, 0, 1, 0, 0): "I",
        (0, 0, 0, 0, 1, 0, 0): "i",
        (0, 0, 1, 0, 1, 1, 1): "J",
        (0, 0, 1, 0, 0, 1, 1): "j",
        (1, 1, 0, 1, 1, 1, 0): "k",
        (0, 1, 0, 0, 1, 0, 1): "L",
        (1, 0, 0, 1, 1, 1, 0): "m",
        (1, 1, 1, 0, 1, 1, 0): "N",
        (0, 0, 0, 1, 1, 1, 0): "n",
        (0, 0, 0, 1, 1, 1, 1): "o",
        (1, 1, 1, 1, 1, 0, 0): "P",
        (1, 1, 1, 1, 0, 1, 0): "q",
        (0, 0, 0, 1, 1, 0, 0): "r",
        (0, 1, 0, 1, 1, 0, 1): "t",
        (0, 1, 1, 0, 1, 1, 1): "U",
        (0, 0, 0, 0, 1, 1, 1): "u",
        (0, 1, 0, 1, 0, 1, 1): "w",
        (0, 1, 1, 1, 0, 1, 1): "y",
        # Symbols / blank
        (0, 0, 0, 1, 0, 0, 0): "-",
        (0, 0, 0, 0, 0, 0, 1): "_",
        (0, 0, 0, 0, 0, 0, 0): " ",
    }

    char = DIGIT_MAP.get(state_tuple, False)
    return char, state_tuple