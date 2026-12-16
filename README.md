# Digit Recognizer & Panel Inspection

Monorepo for two vision/Modbus applications sharing one root `uv` environment:
- **`meter_testing/`** — 7-segment display reading (`yolo_v2.tflite`) and RS485 MFM vs. display voltage/current verification.
- **`panel_inspection/`** — PLC-triggered YOLO26n (`inspection_v2_fp32.onnx`) + RapidOCR assembly inspection.

---

## Project Structure

```text
digit-recognizer/
├── pyproject.toml
├── uv.lock
├── README.md
├── Modbus Register.pdf
├── raspi-config.txt
├── shared/
│   ├── __init__.py
│   └── rs485.py                    # Shared serialized Modbus RTU client (MFM + PLC)
├── dataset/
│   ├── digit_recognition/          # data.yaml, images/, labels/, meter_testing_dataset.zip
│   └── panel_inspection/           # data.yaml, train/, valid/, test/, panel_inspection_dataset.zip
├── meter_testing/
│   ├── models/
│   │   └── yolo_v2.tflite
│   ├── voltage_testing.py          # Main voltage/current QA + PLC reporting loop
│   ├── camera_loop.py              # 7-segment camera & threshold debug viewer
│   ├── bounding_box.py             # TFLite display/segment ROI calibration
│   ├── recognizer.py               # 7-segment thresholding & character decoding
│   └── yolo_v2.py                  # Standalone TFLite YOLO debug viewer
└── panel_inspection/
    ├── models/
    │   ├── inspection_fp16.onnx
    │   └── inspection_v2_fp32.onnx
    ├── main.py                     # Main PLC-triggered panel inspection loop
    ├── live_detection.py           # Continuous live ONNX detection viewer
    ├── capture.py                  # 1920x1080 dataset image collector
    ├── camera.py                   # DirectShow (Windows) / V4L2 (Linux) webcam wrapper
    ├── inference.py                # ONNX Runtime CPU YOLO26 decoder
    ├── ocr.py                      # RapidOCR crop deskewing & HP/MCB parser
    ├── meter_inspection.py         # Panel isolation, 4-test checks & result builder
    └── test_inspection.py          # Unit & integration tests
```

---

## Environment Setup (`uv`)

Run from the repository root (`E:\Projects\digit-recognizer` on Windows or `~/digit-recognizer` on Raspberry Pi):

```bash
# Create .venv and install dependencies from uv.lock
uv venv
uv sync
```

Activate `.venv` (optional when using `uv run`):

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Linux / Raspberry Pi:** `source .venv/bin/activate`

---

## Run Commands (from repository root)

### Main Loops
- **Meter testing loop (voltage & current):**
  ```bash
  uv run meter_testing/voltage_testing.py
  ```
- **Panel inspection loop (PLC Modbus toggle trigger):**
  ```bash
  uv run panel_inspection/main.py
  # Optional overrides:
  uv run panel_inspection/main.py --source /dev/video2 --modbus-port /dev/ttyACM0
  uv run panel_inspection/main.py --image dataset/panel_inspection/test/images/<file>.jpg
  ```
- **Panel inspection manual mode (webcam + SPACEbar, no PLC/Modbus):**
  ```bash
  uv run panel_inspection/main.py --manual
  # Raspberry Pi camera override:
  uv run panel_inspection/main.py --manual --source /dev/video2
  ```

### Standalone Debugging & Tools
- **7-segment camera & mask debugger:** `uv run meter_testing/camera_loop.py`
- **Standalone TFLite YOLO viewer:** `uv run meter_testing/yolo_v2.py`
- **Continuous ONNX live detection:** `uv run panel_inspection/live_detection.py`
- **Dataset image collector:** `uv run panel_inspection/capture.py`
- **Modbus bus monitor:** `uv run shared/rs485.py`
- **Automated tests:** `uv run python -m unittest panel_inspection/test_inspection.py -v`

---

## Configuration Locations

- **`meter_testing/voltage_testing.py`**: `VIDEO_SOURCE`, `MODBUS_PORT`, `MODEL_PATH`, `PLC_SLAVE_ID`, `PLC_REG_*`, `PLC_START_REG`, `TOLERANCE_V`, `TOLERANCE_I`, `FLAG_PASS`, `FLAG_FAIL`.
- **`meter_testing/camera_loop.py` / `yolo_v2.py`**: `video_source` / `MODEL_PATH` (`meter_testing/models/yolo_v2.tflite`).
- **`panel_inspection/main.py`**: `VIDEO_SOURCE`, `WINDOWS_VIDEO_SOURCE`, `MODBUS_PORT`, `WINDOWS_MODBUS_PORT`, `MODEL_PATH`, `CAMERA_WIDTH`, `CAMERA_HEIGHT`, `CAMERA_FPS`, `NUM_THREADS`, `PLC_SLAVE_ID`, `PLC_TRIGGER_REG`, `PLC_REG_*`, `FLAG_*`, `STATUS_*`, `CONFIDENCE_THRESHOLD`, `SCREW_HOLE_*`, `HP_TO_MCB`, and `SHOW_*` / `ENABLE_KEYBOARD_TRIGGER`.
- **`panel_inspection/live_detection.py`**: `MODEL_PATH`, `YAML_PATH`, `CAMERA_SOURCE`, `CAMERA_WIDTH`, `CAMERA_HEIGHT`, `CAMERA_FPS`, `CONF`, `NUM_THREADS`.
- **`shared/rs485.py`**: Default serial settings (`9600` baud, `EVEN` parity, `8E1`, `timeout=1.0`, `byteorder=3` CDAB word-swap) and MFM registers (`142` = V R phase, `150` = Current R phase on `slave_id=6`).

---

## PLC Register Map & Flags (`PLC_SLAVE_ID = 3`)

### `meter_testing/voltage_testing.py`
| Register | Type | Direction | Description |
|---|---|---|---|
| `0` | 16-bit int | PLC → Pi | `PLC_START_REG`: `1` = START, `0` = STOP |
| `100` (`100..101`) | Float32 | Pi → PLC | `PLC_REG_MFM_VOLTAGE` (MFM voltage, V) |
| `102` (`102..103`) | Float32 | Pi → PLC | `PLC_REG_MPR_VOLTAGE` (CV voltage, V) |
| `104` (`104..105`) | Float32 | Pi → PLC | `PLC_REG_VOLTAGE_RESULT` (`1.0` = FAIL, `2.0` = PASS) |
| `106` (`106..107`) | Float32 | Pi → PLC | `PLC_REG_MFM_CURRENT` (MFM current, A) |
| `108` (`108..109`) | Float32 | Pi → PLC | `PLC_REG_MPR_CURRENT` (CV current, A) |
| `110` (`110..111`) | Float32 | Pi → PLC | `PLC_REG_CURRENT_RESULT` (`1.0` = FAIL, `2.0` = PASS) |

### `panel_inspection/main.py`
| Register | Type | Direction | Description |
|---|---|---|---|
| `1` | 16-bit int | PLC → Pi | `PLC_TRIGGER_REG`: toggle `0 ↔ 1` triggers one inspection |
| `112` (`112..113`) | Float32 | Pi → PLC | `PLC_REG_SCREW_RESULT` |
| `114` (`114..115`) | Float32 | Pi → PLC | `PLC_REG_PUSHBUTTON_RESULT` |
| `116` (`116..117`) | Float32 | Pi → PLC | `PLC_REG_STICKER_RESULT` |
| `118` (`118..119`) | Float32 | Pi → PLC | `PLC_REG_MCB_RESULT` |
| `120` | 16-bit int | Pi → PLC | `PLC_REG_INSPECTION_STATUS`: `0`=IDLE, `1`=BUSY, `2`=DONE, `3`=ERROR |

**Result Flags (Float32):** `FLAG_PENDING = 0.0`, `FLAG_FAIL = 1.0`, `FLAG_PASS = 2.0`, `FLAG_REVIEW = 3.0`.
