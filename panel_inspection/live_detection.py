import cv2
import numpy as np
import onnxruntime as ort
import yaml
import time
import os
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/inspection_v2_fp32.onnx"
YAML_PATH = BASE_DIR / "models/data.yaml"

CAMERA_SOURCE = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 15

CONF = 0.15
NUM_THREADS = 2

# ==========================================
# LOAD MODEL
# ==========================================

options = ort.SessionOptions()
options.intra_op_num_threads = NUM_THREADS
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

inp = session.get_inputs()[0]
input_name = inp.name
input_size = int(inp.shape[2])

dtype = (
    np.float16
    if inp.type == "tensor(float16)"
    else np.float32
)

with open(YAML_PATH) as f:
    names = yaml.safe_load(f)["names"]

print("Model:", MODEL_PATH.name)
print("Input:", inp.shape, inp.type)
print("Output:", session.get_outputs()[0].shape)
print("Classes:", names)

rng = np.random.default_rng(42)
colors = rng.integers(50, 255, size=(len(names), 3))

# ==========================================
# CAMERA
# ==========================================

backend = (
    cv2.CAP_DSHOW if os.name == "nt"
    else cv2.CAP_V4L2
)

cap = cv2.VideoCapture(CAMERA_SOURCE, backend)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

# ==========================================
# INFERENCE
# ==========================================

def detect(frame):
    h, w = frame.shape[:2]

    # Letterbox preprocessing
    scale = min(input_size / w, input_size / h)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(frame, (nw, nh))

    pad_x = (input_size - nw) // 2
    pad_y = (input_size - nh) // 2

    canvas = np.full(
        (input_size, input_size, 3),
        114,
        dtype=np.uint8
    )

    canvas[
        pad_y:pad_y + nh,
        pad_x:pad_x + nw
    ] = resized

    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = blob.transpose(2, 0, 1)
    blob = blob.astype(dtype) / 255.0
    blob = np.ascontiguousarray(blob[None], dtype=dtype)

    # Run inference
    start = time.perf_counter()

    outputs = session.run(None, {input_name: blob})

    latency = (time.perf_counter() - start) * 1000

    # (1, 11, 3549) -> (3549, 11)
    predictions = outputs[0][0].T

    boxes = []
    scores = []
    class_ids = []

    for pred in predictions:
        class_scores = pred[4:]
        cls = int(np.argmax(class_scores))
        score = float(class_scores[cls])

        if score < CONF:
            continue

        cx, cy, bw, bh = pred[:4]

        # Convert xywh centre format to corners
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale

        x1 = int(np.clip(x1, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        x2 = int(np.clip(x2, 0, w - 1))
        y2 = int(np.clip(y2, 0, h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        class_ids.append(cls)

    result = frame.copy()
    count = 0

    # Class-aware NMS
    for cls in set(class_ids):

        indices = [
            i for i, c in enumerate(class_ids)
            if c == cls
        ]

        cls_boxes = [boxes[i] for i in indices]
        cls_scores = [scores[i] for i in indices]

        keep = cv2.dnn.NMSBoxes(
            cls_boxes,
            cls_scores,
            CONF,
            0.45
        )

        if len(keep) == 0:
            continue

        for k in np.array(keep).flatten():
            i = indices[int(k)]

            x, y, bw, bh = boxes[i]
            score = scores[i]

            color = tuple(int(c) for c in colors[cls])
            label = f"{names[cls]} {score:.2f}"

            cv2.rectangle(
                result,
                (x, y),
                (x + bw, y + bh),
                color,
                2
            )

            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                1
            )

            ty = max(th + 5, y)

            cv2.rectangle(
                result,
                (x, ty - th - 5),
                (x + tw + 4, ty),
                color,
                -1
            )

            cv2.putText(
                result,
                label,
                (x + 2, ty - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1
            )

            count += 1

    return result, latency, count

# ==========================================
# LIVE DETECTION LOOP
# ==========================================

rotation = 0
paused = False
frame = None

try:
    while True:

        start = time.perf_counter()

        if not paused or frame is None:
            ret, frame = cap.read()

            if not ret:
                print("Camera read failed")
                break

        image = frame.copy()

        if rotation == 1:
            image = cv2.rotate(
                image, cv2.ROTATE_90_CLOCKWISE
            )
        elif rotation == 2:
            image = cv2.rotate(
                image, cv2.ROTATE_180
            )
        elif rotation == 3:
            image = cv2.rotate(
                image, cv2.ROTATE_90_COUNTERCLOCKWISE
            )

        annotated, latency, count = detect(image)

        fps = 1 / max(
            time.perf_counter() - start, 0.001
        )

        info = (
            f"{latency:.1f}ms | FPS: {fps:.1f} "
            f"| Conf: {CONF:.2f} | Objects: {count}"
        )

        cv2.rectangle(
            annotated, (0, 0),
            (annotated.shape[1], 30),
            (0, 0, 0), -1
        )

        cv2.putText(
            annotated, info, (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 1
        )

        cv2.imshow("YOLO26 Live Detection", annotated)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key in (ord("+"), ord("=")):
            CONF = min(0.95, CONF + 0.05)

        elif key == ord("-"):
            CONF = max(0.05, CONF - 0.05)

        elif key == ord("r"):
            rotation = (rotation + 1) % 4

        elif key == ord(" "):
            paused = not paused

        elif key == ord("s"):
            folder = BASE_DIR / "debug_captures"
            folder.mkdir(exist_ok=True)

            stamp = time.time_ns()

            cv2.imwrite(
                str(folder / f"{stamp}_raw.jpg"),
                image
            )

            cv2.imwrite(
                str(folder / f"{stamp}_detected.jpg"),
                annotated
            )

            print("Saved debug images")

finally:
    cap.release()
    cv2.destroyAllWindows()