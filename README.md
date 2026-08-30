# Automated 7-Segment Meter QA Jig (v2)

Automated QA system for industrial energy meters (Elmeasure LG 6435). Visually
verifies 7-segment display readings against RS485 Modbus RTU ground truth and
validates UI button responsiveness via closed-loop servo actuation.

All software in this project must be capable of being locally hosted and
tested by cloning the repository.

---

## Hardware Connections

### 1. Raspberry Pi Pinout
- **Servo Signal (PWM):** GPIO 18 (Physical Pin 12)
- **Servo Ground:** GND (Physical Pin 6)

### 2. USB Interfaces
- **Camera:** USB Camera (`/dev/video0` or `/dev/video2`)
- **RS485 Converter (CH340):** USB Port (`/dev/ttyUSB0`)
  - **A (D+)** → Meter RS485 Terminal A
  - **B (D-)** → Meter RS485 Terminal B

---

## Remote Access & Sync

### 1. Access

```bash
# Find IP on local network
ip neighbor

# SSH access (Password: 123)
ssh yolo@10.42.0.193

# VNC GUI access: Connect to 10.42.0.193 via VNC Viewer
```

### 2. Sync Files from Host Laptop

```bash
# Sync v2 directory to the Raspberry Pi
rsync -avz --exclude='.venv' --exclude='.git' --exclude='__pycache__' \
  ~/python_projects/digit-recognizer/v2 yolo@10.42.0.193:~/digit-recognizer/v2

# Copy standalone scripts if updated
scp ~/python_projects/digit-recognizer/yolo.py yolo@10.42.0.193:~/digit-recognizer/yolo.py
```

---

## File Overview (`v2/`)

| File | Purpose |
|---|---|
| `main.py` | Core QA state machine orchestrating vision, Modbus, and servo testing. |
| `camera_loop.py` | Frame capture, display auto-recalibration, and visual debugging feed. |
| `hardware_control.py` | Sysfs hardware PWM driver (`SafeServo`) controlling GPIO 18. |
| `bounding_box.py` | Computes display and individual segment/dot bounding boxes with YOLO. |
| `recognizer.py` | Segment thresholding, bitmask character matching, and decimal detection. |
| `rs485.py` | Modbus RTU interface for reading live voltage and current registers. |
| `yolo_v2.py` | Standalone inference runner for the YOLO model. |
| `models/yolo_v2.tflite` | Neural network model used to locate the meter display. |
| `pyproject.toml` | Project + dependency configuration for `uv`. |
| `requirements.txt` | Mandatory pinned dependency list for standard `venv`/`pip` setups. |
| `README.md` | This file. |

---

## Setup & Execution

### 1. Environment Setup

Navigate to the project directory on the Pi:

```bash
cd ~/digit-recognizer/v2

# Sync dependencies using uv
uv sync
```

**What `uv sync` actually does, and why `pyproject.toml` matters:**

`pyproject.toml` is the single source of truth for this project's dependencies
and metadata (Python version, package list, tool config) — it's the modern
standard replacement for a loose `requirements.txt` alone. `uv sync` reads
`pyproject.toml` (and the accompanying `uv.lock` lockfile, if present) and:

- Creates a `.venv` in the project directory if one doesn't exist.
- Installs exactly the dependency versions pinned in `uv.lock`, so the Pi and
  your laptop get byte-identical dependency resolution — not just "whatever
  the latest compatible version happens to be today."
- Is idempotent — safe to re-run any time after pulling new code; it will
  only install/update what's actually changed.

This is why you should run `uv sync` after every `rsync`/`git pull` that
touches `pyproject.toml` or `uv.lock` — new dependencies won't be available
until you do.

`requirements.txt` is kept **in addition to** `pyproject.toml` as a mandatory
fallback for anyone (or any CI system) that expects a plain
`pip install -r requirements.txt` workflow without `uv` installed. Keep both
in sync manually, or regenerate `requirements.txt` from `uv.lock` with:

```bash
uv export --format requirements-txt > requirements.txt
```

### 2. Runnable Scripts

**`main.py` — Main automated test suite:**

```bash
uv run main.py
```

Runs the full QA cycle: captures display readings, cross-checks them against
live Modbus RS485 values, commands the servo to press the button, and
verifies the UI display response.

**`camera_loop.py` — Vision & OCR debugger:**

```bash
uv run camera_loop.py
```

Launches a standalone GUI test window displaying real-time bounding boxes,
thresholded 7-segment masks, and parsed readouts with FPS metrics.
(Press `q` to quit.)

**`hardware_control.py` — Servo manual test & calibration:**

```bash
uv run hardware_control.py
```

Interactive CLI to test physical servo travel, resting positions, and button
press angles without running the vision pipeline.

**`yolo_v2.py` — Standalone YOLO inference viewer:**

```bash
uv run yolo_v2.py
```

Runs raw 3-class (display / segment / dot) detection with live debug overlay,
independent of the recognition/calibration pipeline — useful for checking
detection quality or tuning confidence thresholds in isolation.

---

## Quick Troubleshooting Reference

- **`vcgencmd get_throttled` returns non-zero** → the Pi has browned out at
  some point (often mid-camera-capture). Put the webcam behind a **powered
  USB hub** rather than directly into the Pi's USB port; this is the durable
  fix, not a cable swap alone.
- **`ioctl(VIDIOC_QBUF): Bad file descriptor` / camera drops** → almost
  always the same power issue above, or the camera re-enumerated to a
  different `/dev/videoN` after a brief disconnect — check `ls /dev/video*`
  and `lsusb`.
- **`cv2.imshow()` tanking FPS over VNC** → expected. A live photographic
  frame is expensive to compress/stream over VNC compared to text; keep
  debug windows off (`show_debug=False`) for real throughput numbers, and
  only enable them for active troubleshooting.
- **Servo jitters or doesn't move but power reads 5V** → measure voltage
  *under load*, not at idle — MG996R stall current can spike well past what
  a marginal buck converter/cable can sustain briefly.