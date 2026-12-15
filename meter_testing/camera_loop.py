import cv2
import time
import platform
from pathlib import Path
import numpy as np
from bounding_box import get_meter_roi

from recognizer import (
    find_character,
    find_decimal_between,
    get_dot_roi_between,
    get_debug_threshold_image,
    apply_threshold,
)

# =======================================================
# CONFIGURATION
# =======================================================

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "yolo_v2.tflite"

IS_WINDOWS = platform.system() == "Windows"

# Change these if necessary
WINDOWS_CAMERA = 0
LINUX_CAMERA = "/dev/video2"

DEFAULT_CAMERA_SOURCE = (
    WINDOWS_CAMERA if IS_WINDOWS else LINUX_CAMERA
)

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15

# =======================================================
# DRAWING FUNCTIONS FOR VISUAL DEBUGGING
# =======================================================
def draw_digit_box(frame, x1, y1, x2, y2, box_id):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"D{box_id}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def draw_dot_box(frame, x1, y1, x2, y2, box_id):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f".{box_id}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)


# =======================================================
# THE VISION CLASS (Exported for main.py)
# =======================================================
class MeterCamera:
    def __init__(self, video_source=None,
                model_path=DEFAULT_MODEL_PATH,
                failure_timeout=1.5):

        self.model_path = str(model_path)
        self.failure_timeout = failure_timeout

        if video_source is None:
            video_source = DEFAULT_CAMERA_SOURCE

        # Convert numeric strings into camera indices
        if isinstance(video_source, str) and video_source.isdigit():
            video_source = int(video_source)

        # Select appropriate camera backend
        if IS_WINDOWS:
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        else:
            backends = [cv2.CAP_V4L2]

        self.cap = None

        for backend in backends:
            print(f"[CAMERA] Trying source {video_source}, backend {backend}")

            cap = cv2.VideoCapture(video_source, backend)

            if cap.isOpened():
                cap.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"MJPG")
                )
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

                ret, frame = cap.read()

                if ret and frame is not None:
                    self.cap = cap
                    break

            cap.release()

        if self.cap is None:
            raise RuntimeError(
                f"Could not open camera device: {video_source}"
            )

        print(f"[CAMERA] OS: {platform.system()}")
        print(f"[CAMERA] Source: {video_source}")
        print(f"[CAMERA] Backend: {self.cap.getBackendName()}")
        print(
            f"[CAMERA] Resolution: "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        )
        print(f"[CAMERA] FPS: {self.cap.get(cv2.CAP_PROP_FPS)}")

        self.geometry = None
        self.failure_start_time = None

        try:
            self.recalibrate()
        except BaseException:
            self.cap.release()
            raise

        self.prev_time = time.time()

    def recalibrate(self):
        """Wipes old geometry and re-runs YOLO to find the (possibly shifted) meter."""
        print("\n--> [AUTO-RECOVERY] Vision lost/shifted! Re-running YOLO calibration...")
        self.geometry = get_meter_roi(self.cap, model_path=self.model_path)

        if cv2.getWindowProperty("Phase 1: Calibrating", cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow("Phase 1: Calibrating")

        num_segments = len(self.geometry["segments"])
        print(f"--> [SUCCESS] Locked onto display + {num_segments} segments! Resuming tracking.\n")

        self.failure_start_time = None
        self.prev_time = time.time()  # reset FPS timer after calibration pause

    def get_reading(self, show_debug=True):
        ret, frame = self.cap.read()
        if not ret:
            return None

        thresh_canvas = np.zeros_like(frame)
        segments = self.geometry["segments"]

        chars = []          # one entry per segment box, in left-to-right order
        segment_valid = []  # True/False per segment: did it match a known digit pattern?

        # ---- read each digit segment ----
        for i, box in enumerate(segments):
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

            if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0] or x1 >= x2 or y1 >= y2:
                chars.append("?")
                segment_valid.append(False)
                continue

            crop = frame[y1:y2, x1:x2]

            if show_debug:
                draw_digit_box(frame, x1, y1, x2, y2, i)
                debug_crop = get_debug_threshold_image(crop)
                thresh_canvas[y1:y2, x1:x2] = debug_crop

            char, _state_tuple = find_character(crop)
            if char is False:
                chars.append("?")
                segment_valid.append(False)
            else:
                chars.append(char)
                segment_valid.append(True)

        # ---- interleave dots, derived from geometry between adjacent segments ----
        current_readout = ""
        for i in range(len(segments)):
            current_readout += chars[i]

            if i < len(segments) - 1:
                left_seg, right_seg = segments[i], segments[i + 1]
                dot_char = find_decimal_between(frame, left_seg, right_seg)
                current_readout += dot_char

                if show_debug:
                    frame_h, frame_w = frame.shape[:2]
                    roi = get_dot_roi_between(left_seg, right_seg, frame_w=frame_w, frame_h=frame_h)
                    draw_dot_box(frame, roi["x1"], roi["y1"], roi["x2"], roi["y2"], i)
                    dot_crop = frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]
                    if dot_crop.size > 0 and roi["x2"] > roi["x1"] and roi["y2"] > roi["y1"]:
                        dot_thresh = apply_threshold(dot_crop)
                        thresh_canvas[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]] = cv2.cvtColor(
                            dot_thresh, cv2.COLOR_GRAY2BGR
                        )

        # ---- position-aware validation ----
        # A blank digit (matched to " " in DIGIT_MAP -- all segments off) is
        # only legitimate in the LEFTMOST position (leading-zero suppression
        # on a 0.0-99.9 / 0-999 meter). A blank anywhere else, or a truly
        # unmatched pattern ("?") anywhere, is a real invalid read.
        position_valid = []
        for i, (char, was_matched) in enumerate(zip(chars, segment_valid)):
            if not was_matched:
                position_valid.append(False)          # genuinely unmatched -> invalid
            elif char == " ":
                position_valid.append(i == 0)          # blank only OK leftmost
            else:
                position_valid.append(True)

        read_success = len(position_valid) > 0 and all(position_valid)

        # normalize a legitimate leading blank to '0' so downstream comparison
        # logic gets a clean numeric string, e.g. " 9.9" -> "09.9"
        if read_success and chars and chars[0] == " ":
            current_readout = "0" + current_readout[1:]

        # ---- auto-recovery ----
        if not read_success:
            if self.failure_start_time is None:
                self.failure_start_time = time.time()
            elif time.time() - self.failure_start_time > self.failure_timeout:
                print(f"[WARNING] Readout stuck on '{current_readout}'. Triggering Auto-Recovery!")
                self.recalibrate()
                return "RECALIBRATING"
        else:
            self.failure_start_time = None

        # ---- FPS ----
        curr_time = time.time()
        fps = 1.0 / (curr_time - self.prev_time)
        self.prev_time = curr_time

        if show_debug:
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Readout: {current_readout}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("1. Color Camera View", frame)
            cv2.imshow("2. What the AI Sees (Segments)", thresh_canvas)
            cv2.waitKey(1)

        return current_readout

    def shutdown(self):
        self.cap.release()
        cv2.destroyAllWindows()


# =======================================================
# STANDALONE DEBUG MODE
# =======================================================
def camera_output():
    print("=== RUNNING CAMERA IN STANDALONE DEBUG MODE ===")

    try:
        meter = MeterCamera(video_source=DEFAULT_CAMERA_SOURCE, model_path=DEFAULT_MODEL_PATH)
    except Exception as e:
        print(f"Failed to start camera: {e}")
        exit(1)

    last_readout = ""

    try:
        while True:
            readout = meter.get_reading(show_debug=True)

            if readout is None:
                print("Camera feed lost. Exiting...")
                break

            if readout != last_readout and readout != "RECALIBRATING":
                print(f"[DEBUG] Current Display: {readout}")
                last_readout = readout

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n'q' pressed. Quitting standalone mode...")
                break

    except KeyboardInterrupt:
        print("\n[SYSTEM] Ctrl+C pressed. Shutting down cleanly...")
    finally:
        meter.shutdown()
        print("Standalone test ended.")


if __name__ == "__main__":
    camera_output()