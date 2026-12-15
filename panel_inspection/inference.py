import ast
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

# Distinct BGR colors cycled by class_id
CLASS_PALETTE = [
    (0, 200, 0),      # green
    (255, 160, 0),    # blue-cyan
    (0, 140, 255),    # orange
    (255, 0, 180),    # magenta
    (0, 0, 255),      # red
    (255, 255, 0),    # cyan
    (180, 105, 255),  # pink
]


def load_class_names(data_yaml_path=None, metadata=None):
    """
    Loads ordered class names from data.yaml first, falling back to ONNX metadata.
    Never assumes a hardcoded class order.
    """
    if data_yaml_path is not None and Path(data_yaml_path).exists():
        with open(data_yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        names = data.get("names")
        if isinstance(names, list):
            return {i: str(name) for i, name in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}

    if metadata and "names" in metadata:
        parsed = ast.literal_eval(metadata["names"])
        if isinstance(parsed, dict):
            return {int(k): str(v) for k, v in parsed.items()}
        if isinstance(parsed, list):
            return {i: str(name) for i, name in enumerate(parsed)}

    raise ValueError("Could not load class names from data.yaml or ONNX model metadata.")


def letterbox(image, target_shape, color=(114, 114, 114)):
    """Resizes and pads image to target_shape (H, W) preserving aspect ratio."""
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_shape

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (left, top)


class InspectionDetector:
    """Single-init ONNX Runtime CPU detector for YOLO26n inspection models."""

    def __init__(self, model_path, data_yaml_path=None, num_threads=2, iou_threshold=0.45):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at: {self.model_path}. "
                f"Place inspection_fp16.onnx in {self.model_path.parent}"
            )

        if data_yaml_path is None:
            candidate_yaml = self.model_path.parent / "data.yaml"
            data_yaml_path = candidate_yaml if candidate_yaml.exists() else None

        self.iou_threshold = iou_threshold

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        # Inspect model input/output tensors and metadata
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape
        self.input_type = inp.type
        self.input_dtype = np.float16 if "float16" in self.input_type else np.float32

        self.input_h = int(self.input_shape[2]) if isinstance(self.input_shape[2], int) else 416
        self.input_w = int(self.input_shape[3]) if isinstance(self.input_shape[3], int) else 416

        self.output_name = out.name
        self.output_shape = out.shape
        self.output_type = out.type

        self.metadata = self.session.get_modelmeta().custom_metadata_map
        self.end2end = str(self.metadata.get("end2end", "False")).lower() == "true"
        self.class_names = load_class_names(data_yaml_path=data_yaml_path, metadata=self.metadata)

        print(f"[MODEL] Loaded: {self.model_path}")
        print(f"[MODEL] Providers: {self.session.get_providers()} | Threads: {num_threads}")
        print(f"[MODEL] Input: {self.input_name} {self.input_shape} ({self.input_type})")
        print(f"[MODEL] Output: {self.output_name} {self.output_shape} ({self.output_type}) | end2end={self.end2end}")
        print(f"[MODEL] Classes ({len(self.class_names)}): {self.class_names}")

    def preprocess(self, frame):
        """Letterboxes, converts BGR->RGB, normalizes to [0, 1], and formats NCHW."""
        padded, scale, (pad_x, pad_y) = letterbox(frame, (self.input_h, self.input_w))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        tensor = np.expand_dims(tensor, axis=0).astype(self.input_dtype)
        return tensor, scale, (pad_x, pad_y)

    def _decode_end2end(self, output, conf_threshold):
        """Decodes NMS-free end-to-end YOLO26 output of shape [1, N, 6] or [N, 6]."""
        preds = np.squeeze(output, axis=0) if output.ndim == 3 else output
        if preds.size == 0:
            return []

        scores = preds[:, 4]
        keep = scores >= conf_threshold
        preds = preds[keep]
        if len(preds) == 0:
            return []

        boxes = preds[:, :4].copy()
        # Handle normalized coords if exported that way
        if np.max(boxes) <= 1.5:
            boxes[:, [0, 2]] *= self.input_w
            boxes[:, [1, 3]] *= self.input_h

        decoded = []
        for row in preds:
            x1, y1, x2, y2, score, cls_id = row[:6]
            decoded.append((float(x1), float(y1), float(x2), float(y2), float(score), int(cls_id)))
        return decoded

    def _decode_raw_with_nms(self, output, conf_threshold):
        """Decodes raw [1, 4 + nc, N] (or [1, N, 4 + nc]) YOLO output and runs class-aware NMS."""
        preds = np.squeeze(output, axis=0) if output.ndim == 3 else output
        num_classes = len(self.class_names)
        expected_cols = 4 + num_classes

        if preds.ndim != 2:
            raise ValueError(f"Unexpected ONNX output shape: {output.shape}")

        # Transpose [4 + nc, num_anchors] -> [num_anchors, 4 + nc]
        if preds.shape[0] == expected_cols and preds.shape[1] != expected_cols:
            preds = preds.T

        if preds.shape[1] < expected_cols:
            raise ValueError(f"Expected at least {expected_cols} channels, got shape {preds.shape}")

        box_cxcywh = preds[:, :4].astype(np.float32)
        class_scores = preds[:, 4:expected_cols].astype(np.float32)

        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_scores)), class_ids]

        mask = scores >= conf_threshold
        box_cxcywh = box_cxcywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        if len(box_cxcywh) == 0:
            return []

        # Convert center (cx, cy, w, h) to top-left (x, y, w, h) for cv2.dnn.NMSBoxes
        cx = box_cxcywh[:, 0]
        cy = box_cxcywh[:, 1]
        bw = box_cxcywh[:, 2]
        bh = box_cxcywh[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0

        # Class-aware NMS via coordinate offset per class
        max_wh = max(self.input_w, self.input_h) * 2.0
        nms_boxes = []
        for bx1, by1, w, h, cid in zip(x1, y1, bw, bh, class_ids):
            offset = float(cid) * max_wh
            nms_boxes.append([float(bx1 + offset), float(by1 + offset), float(w), float(h)])

        indices = cv2.dnn.NMSBoxes(
            nms_boxes, scores.tolist(), float(conf_threshold), float(self.iou_threshold)
        )
        if len(indices) == 0:
            return []

        decoded = []
        for idx in np.array(indices).flatten():
            bx1 = float(x1[idx])
            by1 = float(y1[idx])
            bx2 = bx1 + float(bw[idx])
            by2 = by1 + float(bh[idx])
            decoded.append((bx1, by1, bx2, by2, float(scores[idx]), int(class_ids[idx])))
        return decoded

    def postprocess(self, output, orig_shape, scale, pad_xy, conf_threshold):
        """Decodes model output and restores coordinates back to original frame pixels."""
        orig_h, orig_w = orig_shape
        pad_x, pad_y = pad_xy

        # Use end2end decoder if metadata marks end2end or output tail dim is 6
        is_end2end = self.end2end or (output.ndim >= 2 and output.shape[-1] == 6)
        raw_dets = (
            self._decode_end2end(output, conf_threshold)
            if is_end2end
            else self._decode_raw_with_nms(output, conf_threshold)
        )

        detections = []
        for x1, y1, x2, y2, conf, cls_id in raw_dets:
            rx1 = int(round(max(0.0, min(orig_w, (x1 - pad_x) / scale))))
            ry1 = int(round(max(0.0, min(orig_h, (y1 - pad_y) / scale))))
            rx2 = int(round(max(0.0, min(orig_w, (x2 - pad_x) / scale))))
            ry2 = int(round(max(0.0, min(orig_h, (y2 - pad_y) / scale))))

            if rx2 <= rx1 or ry2 <= ry1:
                continue

            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": self.class_names.get(cls_id, f"class_{cls_id}"),
                    "confidence": conf,
                    "box": (rx1, ry1, rx2, ry2),
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def detect(self, frame, conf_threshold=0.25):
        """Runs full preprocess -> ONNX CPU inference -> postprocess pipeline on one frame."""
        t_start = time.perf_counter()

        input_tensor, scale, pad_xy = self.preprocess(frame)

        t_inf_start = time.perf_counter()
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

        detections = self.postprocess(
            outputs[0], frame.shape[:2], scale, pad_xy, conf_threshold
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        counts = dict(Counter(d["class_name"] for d in detections))
        return {
            "detections": detections,
            "counts": counts,
            "inference_ms": inference_ms,
            "total_ms": total_ms,
        }


def annotate_frame(frame, detections):
    """Draws bounding boxes, class names, and confidence scores onto a copy of frame."""
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cls_id = det["class_id"]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        color = CLASS_PALETTE[cls_id % len(CLASS_PALETTE)]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, label_y1), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return annotated
