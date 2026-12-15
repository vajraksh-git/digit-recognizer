import cv2
import numpy as np
import ai_edge_litert.interpreter as litert

# =====================================================================
# THRESHOLD PARAMETERS (per-class, same approach as yolo_v2.py)
# =====================================================================
CONF_THRESHOLD_DISPLAY = 0.25
CONF_THRESHOLD_SEGMENT = 0.30
CONF_THRESHOLD_DOT     = 0.10   # kept for reference, not required for lock-on

NMS_THRESHOLD = 0.30

CLASS_NAMES = {
    0: 'display',
    1: 'segment',
    2: 'dot'
}

CLASS_THRESHOLDS = {
    0: CONF_THRESHOLD_DISPLAY,
    1: CONF_THRESHOLD_SEGMENT,
    2: CONF_THRESHOLD_DOT,
}

CONF_THRESHOLD_FLOOR = min(CONF_THRESHOLD_DISPLAY, CONF_THRESHOLD_SEGMENT, CONF_THRESHOLD_DOT)

EXPECTED_SEGMENTS = 3  # this meter has 3 digit cells

# =====================================================================
# GEOMETRY HELPERS
# =====================================================================
def box_center(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def point_in_box(point, box, margin_pct=0.05):
    px, py = point
    x, y, w, h = box
    mx = w * margin_pct
    my = h * margin_pct
    return (x - mx) <= px <= (x + w + mx) and (y - my) <= py <= (y + h + my)


def filter_to_display(display_box, boxes, class_ids, confs, margin_pct=0.05):
    kept_boxes, kept_class_ids, kept_confs = [], [], []
    for box, cid, conf in zip(boxes, class_ids, confs):
        if point_in_box(box_center(box), display_box, margin_pct=margin_pct):
            kept_boxes.append(box)
            kept_class_ids.append(cid)
            kept_confs.append(conf)
    return kept_boxes, kept_class_ids, kept_confs


# =====================================================================
# DEBUG DRAWING (mirrors yolo_v2_filtered.py's style so calibration is
# visually inspectable, not just text)
# =====================================================================
def draw_calibration_debug(frame, boxes, class_ids, confs, status_text, locked=False):
    debug_frame = frame.copy()

    for (x, y, w, h), cid, conf in zip(boxes, class_ids, confs):
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)
        color = CLASS_COLORS.get(cid, (0, 255, 0))
        label = CLASS_NAMES.get(cid, "?")

        cv2.rectangle(debug_frame, (x1, y1), (x2, y2), color, 2)
        label_text = f"{label} {conf:.2f}"
        label_w = len(label_text) * 8 + 10
        cv2.rectangle(debug_frame, (x1, max(0, y1 - 18)), (x1 + label_w, y1), color, -1)
        cv2.putText(debug_frame, label_text, (x1 + 3, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

    banner_color = (0, 255, 0) if locked else (0, 0, 255)
    cv2.putText(debug_frame, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, banner_color, 2)

    cv2.imshow("Phase 1: Calibrating", debug_frame)
    cv2.waitKey(1)
    return debug_frame


CLASS_COLORS = {
    0: (255, 180, 0),   # display
    1: (0, 255, 0),     # segment
    2: (0, 255, 255),   # dot
}


# =====================================================================
# MAIN CALIBRATION FUNCTION
# =====================================================================
def get_meter_roi(cap, model_path="yolo_v2.tflite", debug=True):
    """
    Runs the 3-class YOLO model (display / segment / dot) until it
    consistently locks on to a display containing EXPECTED_SEGMENTS
    segment boxes. Returns real-pixel-coordinate geometry:

    {
        "display": {"x1": .., "y1": .., "x2": .., "y2": ..},
        "segments": [ {"x1": .., "y1": .., "x2": .., "y2": ..}, ... ]  # sorted left-to-right
    }

    Dots are intentionally NOT required for lock-on since detection is
    unreliable when off -- dot positions are derived later in recognizer.py
    from the calibrated segment geometry instead.
    """
    print("PHASE 1: Loading AI to find display + segments...")

    interpreter = litert.Interpreter(model_path=str(model_path), num_threads=2)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = input_details[0]['shape']

    is_nchw = input_shape[1] == 3 or input_shape[1] == 1
    img_h, img_w = (input_shape[2], input_shape[3]) if is_nchw else (input_shape[1], input_shape[2])

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        orig_h, orig_w = frame.shape[:2]

        resized = cv2.resize(frame, (img_w, img_h))
        rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_data = np.expand_dims(rgb_frame, axis=0).astype(np.float32) * (1.0 / 255.0)
        if is_nchw:
            input_data = np.transpose(input_data, (0, 3, 1, 2))

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        predictions = np.squeeze(interpreter.get_tensor(output_details[0]['index']))
        if predictions.shape[0] == 7:  # 3 classes + 4 coords
            predictions = predictions.T

        scores = predictions[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]

        # STEP 1: raw floor mask
        floor_mask = confidences > CONF_THRESHOLD_FLOOR
        preds = predictions[floor_mask]
        cids = class_ids[floor_mask]
        confs = confidences[floor_mask]

        # STEP 2: per-class threshold mask
        keep = np.array([conf > CLASS_THRESHOLDS.get(cid, 1.0) for cid, conf in zip(cids, confs)], dtype=bool)
        preds = preds[keep]
        cids = cids[keep]
        confs = confs[keep]

        real_boxes, real_class_ids, real_confs = [], [], []
        scale_x = orig_w / img_w
        scale_y = orig_h / img_h

        if len(preds) > 0:
            cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
            x1 = cx - w / 2.0
            y1 = cy - h / 2.0

            raw_rects = [[float(x), float(y), float(bw), float(bh)]
                         for x, y, bw, bh in zip(x1, y1, w, h)]

            # STEP 3: per-class NMS
            for cid in set(cids.tolist()):
                idxs = [i for i, c in enumerate(cids) if c == cid]
                cls_rects = [raw_rects[i] for i in idxs]
                cls_confs = [float(confs[i]) for i in idxs]

                nms_idx = cv2.dnn.NMSBoxes(cls_rects, cls_confs,
                                            CLASS_THRESHOLDS.get(cid, 0.25),
                                            NMS_THRESHOLD)
                if len(nms_idx) > 0:
                    for j in np.array(nms_idx).flatten():
                        x, y, bw, bh = cls_rects[j]

                        # convert normalized/model-space -> real pixel coords
                        if bw <= 1.0 and bh <= 1.0:
                            real_x1 = x * orig_w
                            real_y1 = y * orig_h
                            real_w = bw * orig_w
                            real_h = bh * orig_h
                        else:
                            real_x1 = x * scale_x
                            real_y1 = y * scale_y
                            real_w = bw * scale_x
                            real_h = bh * scale_y

                        real_boxes.append([real_x1, real_y1, real_w, real_h])
                        real_class_ids.append(cid)
                        real_confs.append(cls_confs[j])

        # STEP 4: find best display box, filter segments/dots to inside it
        display_candidates = [(b, c) for b, cid, c in zip(real_boxes, real_class_ids, real_confs) if cid == 0]

        locked = False
        result = None

        if display_candidates:
            display_box, display_conf = max(display_candidates, key=lambda item: item[1])

            non_display = [(b, cid, c) for b, cid, c in zip(real_boxes, real_class_ids, real_confs) if cid != 0]
            nd_boxes = [item[0] for item in non_display]
            nd_class_ids = [item[1] for item in non_display]
            nd_confs = [item[2] for item in non_display]

            kept_boxes, kept_class_ids, kept_confs = filter_to_display(
                display_box, nd_boxes, nd_class_ids, nd_confs, margin_pct=0.05
            )

            segment_boxes = [b for b, cid in zip(kept_boxes, kept_class_ids) if cid == 1]

            if len(segment_boxes) >= EXPECTED_SEGMENTS:
                # sort left-to-right, take exactly EXPECTED_SEGMENTS
                segment_boxes.sort(key=lambda b: b[0])
                segment_boxes = segment_boxes[:EXPECTED_SEGMENTS]

                dx, dy, dw, dh = display_box
                result = {
                    "display": {
                        "x1": int(max(0, dx - 2)), "y1": int(max(0, dy - 2)),
                        "x2": int(min(orig_w, dx + dw + 2)), "y2": int(min(orig_h, dy + dh + 2)),
                    },
                    "segments": [
                        {
                            "x1": int(max(0, sx - 2)), "y1": int(max(0, sy - 2)),
                            "x2": int(min(orig_w, sx + sw + 2)), "y2": int(min(orig_h, sy + sh + 2)),
                        }
                        for sx, sy, sw, sh in segment_boxes
                    ],
                }
                locked = True

        if locked:
            print(f"Locking on! Found display + {len(result['segments'])} segments.")

            if debug:
                # show the successful lock frame, with boxes, briefly so it's
                # actually visible instead of instantly disappearing
                lock_boxes = [display_box] + segment_boxes
                lock_class_ids = [0] + [1] * len(segment_boxes)
                lock_confs = [display_conf] + [1.0] * len(segment_boxes)
                draw_calibration_debug(frame, lock_boxes, lock_class_ids, lock_confs,
                                        "LOCKED ON!", locked=True)
                cv2.waitKey(400)  # brief pause so the locked frame is visible

            del interpreter
            return result

        if debug:
            status = f"PHASE 1: Calibrating (need display + {EXPECTED_SEGMENTS} segments)..."
            draw_calibration_debug(frame, real_boxes, real_class_ids, real_confs, status, locked=False)