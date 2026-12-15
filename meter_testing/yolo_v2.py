import time
from pathlib import Path
import numpy as np
import cv2
import ai_edge_litert.interpreter as litert

BASE_DIR = Path(__file__).resolve().parent

# =====================================================================
# CONFIGURATION & CLASSES
# =====================================================================
MODEL_PATH = str(BASE_DIR / "models" / "yolo_v2.tflite")  # Update path if needed

CLASS_NAMES = {
    0: 'display',
    1: 'segment',
    2: 'dot'
}

CLASS_COLORS = {
    0: (255, 180, 0),   # Blue / Cyan
    1: (0, 255, 0),     # Bright Green
    2: (0, 255, 255)    # Yellow
}

# ---------------------------------------------------------------------
# PER-CLASS CONFIDENCE THRESHOLDS
# Tune these independently. Segment detection tends to be reliable so
# it can stay stricter; dot detection is flakier so keep it looser,
# but you can raise DOT if you start getting false positives instead.
# ---------------------------------------------------------------------
CONF_THRESHOLD_DISPLAY = 0.25
CONF_THRESHOLD_SEGMENT = 0.30
CONF_THRESHOLD_DOT     = 0.10

# Floor used only for the initial raw pass (must be <= the lowest of the above)
CONF_THRESHOLD_FLOOR = min(CONF_THRESHOLD_DISPLAY, CONF_THRESHOLD_SEGMENT, CONF_THRESHOLD_DOT)

NMS_THRESHOLD = 0.30
SKIP_FRAMES = 2         # Run AI inference every N frames

CLASS_THRESHOLDS = {
    0: CONF_THRESHOLD_DISPLAY,
    1: CONF_THRESHOLD_SEGMENT,
    2: CONF_THRESHOLD_DOT,
}

# =====================================================================
# GEOMETRY HELPERS
# =====================================================================
def box_center(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def point_in_box(point, box, margin_pct=0.0):
    """
    Checks if a point falls inside a box, optionally expanded by margin_pct
    (e.g. 0.05 = 5% padding on each side) to tolerate boxes that are
    slightly cropped at the display's edge.
    """
    px, py = point
    x, y, w, h = box
    mx = w * margin_pct
    my = h * margin_pct
    return (x - mx) <= px <= (x + w + mx) and (y - my) <= py <= (y + h + my)


def filter_to_display(display_box, candidate_boxes, candidate_class_ids, candidate_confs, margin_pct=0.05):
    """
    Keeps only the candidate boxes whose center falls inside (or near) the
    given display box. Everything else is discarded as noise.
    """
    kept_boxes, kept_class_ids, kept_confs = [], [], []
    for box, cid, conf in zip(candidate_boxes, candidate_class_ids, candidate_confs):
        center = box_center(box)
        if point_in_box(center, display_box, margin_pct=margin_pct):
            kept_boxes.append(box)
            kept_class_ids.append(cid)
            kept_confs.append(conf)
    return kept_boxes, kept_class_ids, kept_confs


# =====================================================================
# DEBUG FUNCTION: Draws bounding boxes, labels, and HUD
# =====================================================================
def show_debug_window(frame, rects, class_ids, confs, class_names, fps, summary_text, img_w, img_h):
    debug_frame = frame.copy()
    orig_h, orig_w = debug_frame.shape[:2]

    scale_x = orig_w / img_w
    scale_y = orig_h / img_h

    for (x, y, w, h), cid, conf in zip(rects, class_ids, confs):
        if w <= 1.0 and h <= 1.0:
            x1 = int(x * orig_w)
            y1 = int(y * orig_h)
            box_w = int(w * orig_w)
            box_h = int(h * orig_h)
        else:
            x1 = int(x * scale_x)
            y1 = int(y * scale_y)
            box_w = int(w * scale_x)
            box_h = int(h * scale_y)

        x2 = x1 + box_w
        y2 = y1 + box_h

        label = class_names.get(cid, "Unknown")
        color = CLASS_COLORS.get(cid, (0, 255, 0))

        cv2.rectangle(debug_frame, (x1, y1), (x2, y2), color, 2)

        label_text = f"{label} {conf:.2f}"
        label_w = len(label_text) * 8 + 10
        cv2.rectangle(debug_frame, (x1, max(0, y1 - 18)), (x1 + label_w, y1), color, -1)
        cv2.putText(debug_frame, label_text, (x1 + 3, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

    cv2.putText(debug_frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(debug_frame, summary_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Debug - YOLO v2 Inference", debug_frame)
    cv2.waitKey(1)


# =====================================================================
# INITIALIZE LITER-T INTERPRETER
# =====================================================================
interpreter = litert.Interpreter(model_path=MODEL_PATH, num_threads=2)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape']
is_nchw = input_shape[1] == 3 or input_shape[1] == 1

if is_nchw:
    img_h, img_w = input_shape[2], input_shape[3]
else:
    img_h, img_w = input_shape[1], input_shape[2]

# =====================================================================
# CAMERA SETUP
# =====================================================================
cap = cv2.VideoCapture("/dev/video2", cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

if not cap.isOpened():
    print("ERROR: could not open camera")
    exit(1)

print("Starting LiteRT 3-Class YOLOv2 detector (display-filtered)...")

frame_count = 0
prev_time = time.time()
summary_text = "Detecting..."

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera frame not available.")
            break

        frame_count += 1

        if frame_count % SKIP_FRAMES == 0:
            resized = cv2.resize(frame, (img_w, img_h))
            rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

            input_data = np.expand_dims(rgb_frame, axis=0).astype(np.float32) * (1.0 / 255.0)
            if is_nchw:
                input_data = np.transpose(input_data, (0, 3, 1, 2))

            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()

            output = interpreter.get_tensor(output_details[0]['index'])
            predictions = np.squeeze(output)

            if predictions.shape[0] == 7:
                predictions = predictions.T

            scores = predictions[:, 4:]
            class_ids = np.argmax(scores, axis=1)
            confidences = scores[np.arange(len(scores)), class_ids]

            # --- STEP 1: raw floor mask (cheap first pass) ---
            floor_mask = confidences > CONF_THRESHOLD_FLOOR
            preds = predictions[floor_mask]
            cids = class_ids[floor_mask]
            confs = confidences[floor_mask]

            # --- STEP 2: per-class threshold mask ---
            keep = np.array([conf > CLASS_THRESHOLDS.get(cid, 1.0) for cid, conf in zip(cids, confs)], dtype=bool)
            preds = preds[keep]
            cids = cids[keep]
            confs = confs[keep]

            final_rects, final_class_ids, final_confs = [], [], []

            if len(preds) > 0:
                cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
                x1 = cx - w / 2.0
                y1 = cy - h / 2.0

                raw_rects = [[float(x), float(y), float(bw), float(bh)]
                             for x, y, bw, bh in zip(x1, y1, w, h)]

                # --- STEP 3: NMS per class (prevents a segment box from
                # suppressing a dot box just because they overlap) ---
                for cid in set(cids.tolist()):
                    idxs = [i for i, c in enumerate(cids) if c == cid]
                    cls_rects = [raw_rects[i] for i in idxs]
                    cls_confs = [float(confs[i]) for i in idxs]

                    nms_idx = cv2.dnn.NMSBoxes(cls_rects, cls_confs,
                                                CLASS_THRESHOLDS.get(cid, 0.25),
                                                NMS_THRESHOLD)
                    if len(nms_idx) > 0:
                        for j in np.array(nms_idx).flatten():
                            final_rects.append(cls_rects[j])
                            final_class_ids.append(cid)
                            final_confs.append(cls_confs[j])

            # --- STEP 4: find the best display box, then filter everything
            # else to only what's inside it ---
            display_candidates = [(r, c) for r, cid, c in zip(final_rects, final_class_ids, final_confs) if cid == 0]

            if display_candidates:
                # pick highest-confidence display box if multiple
                display_box, display_conf = max(display_candidates, key=lambda item: item[1])

                non_display = [(r, cid, c) for r, cid, c in zip(final_rects, final_class_ids, final_confs) if cid != 0]
                nd_rects = [item[0] for item in non_display]
                nd_class_ids = [item[1] for item in non_display]
                nd_confs = [item[2] for item in non_display]

                kept_rects, kept_class_ids, kept_confs = filter_to_display(
                    display_box, nd_rects, nd_class_ids, nd_confs, margin_pct=0.05
                )

                # Re-add the display box itself so it's still drawn/counted
                kept_rects.append(display_box)
                kept_class_ids.append(0)
                kept_confs.append(display_conf)

                counts = {name: 0 for name in CLASS_NAMES.values()}
                for cid in kept_class_ids:
                    cname = CLASS_NAMES.get(cid, "Unknown")
                    if cname in counts:
                        counts[cname] += 1

                summary_text = f"Display: {counts['display']} | Segments: {counts['segment']} | Dots: {counts['dot']}"

                final_rects, final_class_ids, final_confs = kept_rects, kept_class_ids, kept_confs
            else:
                # No display found at all this frame -> discard everything,
                # since segment/dot boxes without a display anchor are meaningless.
                final_rects, final_class_ids, final_confs = [], [], []
                summary_text = "No display found"

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time

            print(f"[FPS: {fps:.1f}] {summary_text}")

            show_debug_window(frame, final_rects, final_class_ids, final_confs,
                               CLASS_NAMES, fps, summary_text, img_w, img_h)

except KeyboardInterrupt:
    print("\nStopping YOLOv2 reader...")

cap.release()
cv2.destroyAllWindows()