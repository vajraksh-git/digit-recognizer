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
def apply_threshold(crop_img):
    lower_bound = np.array([230, 230, 230], dtype=np.uint8)
    upper_bound = np.array([255, 255, 255], dtype=np.uint8)
    return cv2.inRange(crop_img, lower_bound, upper_bound)


def get_debug_threshold_image(crop_img):
    thresh = apply_threshold(crop_img)
    debug_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    h, w = thresh.shape

    segments = [
        [0, int(h * 0.25), int(w * 0.25), int(w * 0.75)],            # 0: Top
        [int(h * 0.15), int(h * 0.45), 0, int(w * 0.35)],            # 1: Top-Left
        [int(h * 0.15), int(h * 0.45), int(w * 0.65), w],            # 2: Top-Right
        [int(h * 0.40), int(h * 0.60), int(w * 0.25), int(w * 0.75)],  # 3: Middle
        [int(h * 0.55), int(h * 0.85), 0, int(w * 0.35)],            # 4: Bottom-Left
        [int(h * 0.55), int(h * 0.85), int(w * 0.65), w],            # 5: Bottom-Right
        [int(h * 0.75), h, int(w * 0.25), int(w * 0.75)]             # 6: Bottom
    ]

    for seg in segments:
        y1, y2, x1, x2 = seg
        if y2 > y1 and x2 > x1:
            # Bright Magenta for high visibility
            cv2.rectangle(debug_bgr, (x1, y1), (x2, y2), (255, 0, 255), 2)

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

    segments = [
        [0, int(h * 0.25), int(w * 0.25), int(w * 0.75)],
        [int(h * 0.15), int(h * 0.45), 0, int(w * 0.35)],
        [int(h * 0.15), int(h * 0.45), int(w * 0.65), w],
        [int(h * 0.40), int(h * 0.60), int(w * 0.25), int(w * 0.75)],
        [int(h * 0.55), int(h * 0.85), 0, int(w * 0.35)],
        [int(h * 0.55), int(h * 0.85), int(w * 0.65), w],
        [int(h * 0.75), h, int(w * 0.25), int(w * 0.75)]
    ]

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

    DIGIT_MAP = {
        (1, 1, 1, 0, 1, 1, 1): "0",
        (0, 0, 1, 0, 0, 1, 0): "1",
        (1, 0, 1, 1, 1, 0, 1): "2",
        (1, 0, 1, 1, 0, 1, 1): "3",
        (0, 1, 1, 1, 0, 1, 0): "4",
        (1, 1, 0, 1, 0, 1, 1): "5",
        (1, 1, 0, 1, 1, 1, 1): "6",
        (1, 0, 1, 0, 0, 1, 0): "7",
        (1, 1, 1, 1, 1, 1, 1): "8",
        (1, 1, 1, 1, 0, 1, 1): "9",
        (0, 0, 0, 1, 0, 0, 0): "-",
        (1, 1, 1, 1, 1, 1, 0): "A",
        (0, 1, 1, 0, 1, 1, 1): "U",
        (0, 0, 0, 0, 1, 1, 1): "u",
        (0, 0, 0, 0, 0, 0, 0): " ",  
    }

    char = DIGIT_MAP.get(state_tuple, False)
    return char, state_tuple