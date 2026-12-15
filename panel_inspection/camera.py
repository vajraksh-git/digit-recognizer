import platform
import cv2


class InspectionCamera:
    """Cross-platform USB webcam wrapper matching capture.py / v2 settings."""

    def __init__(self, source=0, width=640, height=480, fps=15):
        self.source = self._parse_source(source)
        self.width = width
        self.height = height
        self.fps = fps

        system = platform.system()
        if system == "Windows" and isinstance(self.source, int):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        elif system == "Linux":
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        else:
            self.cap = cv2.VideoCapture(self.source)

        # Request MJPG when supported by the camera/backend
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam source: {self.source}")

    @staticmethod
    def _parse_source(source):
        if isinstance(source, int):
            return source
        text = str(source).strip()
        try:
            return int(text)
        except ValueError:
            return text

    def read(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
