import argparse
import platform
from datetime import datetime
from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR.parent / "dataset" / "panel_inspection" / "captures"

# Use 1 instead of 0 on Windows if 0 opens your laptop's built-in camera
DEFAULT_CAMERA_SOURCE = 0 if platform.system() == "Windows" else "/dev/video2"


def open_capture_camera(source):
    try:
        parsed = int(source)
    except (TypeError, ValueError):
        parsed = str(source)

    system = platform.system()
    if system == "Windows" and isinstance(parsed, int):
        cap = cv2.VideoCapture(parsed, cv2.CAP_DSHOW)
    elif system == "Linux":
        cap = cv2.VideoCapture(parsed, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(parsed)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam: {parsed}")
    return cap


def main():
    parser = argparse.ArgumentParser(description="Panel inspection dataset image collector")
    parser.add_argument("--source", default=DEFAULT_CAMERA_SOURCE, help="Camera index or /dev/videoN")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output folder")
    args = parser.parse_args()

    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    cap = open_capture_camera(args.source)
    count = len(list(folder.glob("*.jpg")))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            preview = frame.copy()
            cv2.putText(
                preview,
                f"Images: {count} | SPACE: Capture | Q: Quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Dataset Collector", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = folder / f"meter_{timestamp}.jpg"
                if cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                    count += 1
                    print(f"Saved: {path}")
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
