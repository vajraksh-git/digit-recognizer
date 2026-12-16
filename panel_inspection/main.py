import argparse
import platform
import sys
import time
from pathlib import Path
import cv2
import serial

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from camera import InspectionCamera
from inference import InspectionDetector, annotate_frame
from meter_inspection import InspectionConfig, inspect_panel
from ocr import OCREngine
from shared.rs485 import ModbusMeter

# ================================================================
# HARDWARE & MODEL CONFIGURATION
# ================================================================
VIDEO_SOURCE = "/dev/video0"
WINDOWS_VIDEO_SOURCE = 0

MODBUS_PORT = "/dev/ttyUSB0"
WINDOWS_MODBUS_PORT = "COM3"

# Serial settings matching shared/rs485.py / meter_testing
MODBUS_BAUDRATE = 9600
MODBUS_PARITY = serial.PARITY_EVEN
MODBUS_BYTESIZE = 8
MODBUS_STOPBITS = 1
MODBUS_TIMEOUT = 1.0
MODBUS_BYTEORDER = 3  # CDAB Float32 word-swap

MODEL_PATH = "./models/inspection_v2_fp32.onnx"

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 15

NUM_THREADS = 2

# ================================================================
# PLC MODBUS CONFIGURATION
# ================================================================
PLC_SLAVE_ID = 3

PLC_TRIGGER_REG = 1            # 16-bit toggle: 0 or 1

# Float32 results, two registers per result
PLC_REG_SCREW_RESULT = 112
PLC_REG_PUSHBUTTON_RESULT = 114
PLC_REG_STICKER_RESULT = 116
PLC_REG_MCB_RESULT = 118

# 16-bit inspection status
PLC_REG_INSPECTION_STATUS = 120

MODBUS_POLL_INTERVAL = 0.1

# ================================================================
# RESULT FLAGS (32-bit floats)
# ================================================================
FLAG_PENDING = 0
FLAG_FAIL = 1
FLAG_PASS = 2
FLAG_REVIEW = 3

# ================================================================
# INSPECTION STATUS (16-bit integers)
# ================================================================
STATUS_IDLE = 0
STATUS_BUSY = 1
STATUS_DONE = 2
STATUS_ERROR = 3

# ================================================================
# INSPECTION THRESHOLDS
# ================================================================
CONFIDENCE_THRESHOLD = 0.25

SCREW_HOLE_MIN_CONFIDENCE = 0.65
SCREW_HOLE_CONFIDENCE_MARGIN = 0.25
REVIEW_CONFIDENCE_THRESHOLD = 0.45
MIN_OCR_CONFIDENCE = 0.50

EXPECTED_SCREWS = 2
EXPECTED_GREEN_SWITCHES = 1
EXPECTED_RED_SWITCHES = 1
EXPECTED_STICKERS = 1
EXPECTED_MCB = 1
EXPECTED_METERS = 1

HP_TO_MCB = {
    0.5: "C6",
    0.75: "C10",
    1.5: "C16",
    2.0: "C25",
    3.0: "C25",
}

CROP_PAD_PX = 8
STICKER_UPSCALE = 2.0
MCB_UPSCALE = 2.5

# ================================================================
# DEBUG CONFIGURATION
# ================================================================
SHOW_CAMERA_PREVIEW = True
SHOW_INSPECTION_RESULT = True
SHOW_OCR_CROPS = False
ENABLE_KEYBOARD_TRIGGER = False

STATUS_COLORS = {
    "PASS": (0, 200, 0),
    "FAIL": (0, 0, 230),
    "REVIEW": (0, 165, 255),
}

RESULT_STATUS_TO_FLAG = {
    "PASS": FLAG_PASS,
    "FAIL": FLAG_FAIL,
    "REVIEW": FLAG_REVIEW,
}


def resolve_platform_ports(source_override=None, modbus_port_override=None):
    is_windows = platform.system() == "Windows"
    cam_source = (
        source_override
        if source_override is not None
        else (WINDOWS_VIDEO_SOURCE if is_windows else VIDEO_SOURCE)
    )
    serial_port = (
        modbus_port_override
        if modbus_port_override is not None
        else (WINDOWS_MODBUS_PORT if is_windows else MODBUS_PORT)
    )
    return cam_source, serial_port


def build_inspection_config():
    return InspectionConfig(
        hp_to_mcb=dict(HP_TO_MCB),
        expected_counts={
            "screw": EXPECTED_SCREWS,
            "hole": 0,
            "green_switch": EXPECTED_GREEN_SWITCHES,
            "red_switch": EXPECTED_RED_SWITCHES,
            "mcb": EXPECTED_MCB,
            "sticker": EXPECTED_STICKERS,
            "meter": EXPECTED_METERS,
        },
        review_confidence_threshold=REVIEW_CONFIDENCE_THRESHOLD,
        min_ocr_confidence=MIN_OCR_CONFIDENCE,
        screw_hole_min_winner_conf=SCREW_HOLE_MIN_CONFIDENCE,
        screw_hole_conflict_margin=SCREW_HOLE_CONFIDENCE_MARGIN,
        crop_pad_px=CROP_PAD_PX,
        sticker_upscale=STICKER_UPSCALE,
        mcb_upscale=MCB_UPSCALE,
    )


def draw_inspection_overlay(frame, result):
    """Draws target detections, ambiguous markers, 4 test statuses, and reasons."""
    annotated = annotate_frame(frame, result["target_detections"])

    for amb in result.get("screw_hole_conflicts", {}).get("ambiguous_locations", []):
        x1, y1, x2, y2 = amb["screw_box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(
            annotated,
            f"AMBIG S={amb['screw_conf']:.2f}/H={amb['hole_conf']:.2f}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 165, 255),
            1,
        )

    for bg in result.get("ignored_detections", []):
        x1, y1, x2, y2 = bg["box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (140, 140, 140), 1)

    tests = result["test_results"]
    reasons = result["failure_reasons"] + result["review_reasons"]
    bar_height = 116 + min(4, len(reasons)) * 18
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (annotated.shape[1], bar_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

    status = result["status"]
    banner_color = STATUS_COLORS.get(status, (255, 255, 255))
    hp_txt = result["sticker_hp"] if result["sticker_hp"] is not None else "?"
    exp_mcb = result["expected_mcb"] or "?"
    act_mcb = result["actual_mcb"] or "?"

    cv2.putText(
        annotated,
        f"OVERALL: {status} | HP: {hp_txt} | Exp MCB: {exp_mcb} | Act MCB: {act_mcb} | {result['total_latency_ms']:.0f}ms",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        banner_color,
        2,
        cv2.LINE_AA,
    )

    test_lines = [
        ("Screw inspection", tests["screw"]),
        ("Pushbutton inspection", tests["pushbutton"]),
        ("Sticker inspection", tests["sticker"]),
        ("MCB rating inspection", tests["mcb"]),
    ]
    for idx, (label, t_status) in enumerate(test_lines):
        col = 10 if idx % 2 == 0 else 330
        row = 48 if idx < 2 else 70
        cv2.putText(
            annotated,
            f"{label}: {t_status}",
            (col, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            STATUS_COLORS.get(t_status, (220, 220, 220)),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Counts: {result['component_counts']}",
        (10, 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    for idx, reason in enumerate(reasons[:4]):
        cv2.putText(
            annotated,
            f"- {reason[:95]}",
            (10, 114 + idx * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            banner_color,
            1,
            cv2.LINE_AA,
        )

    return annotated


def print_inspection_report(result, transmitted_regs=None):
    tests = result["test_results"]
    print("\n===================================================")
    print(f"Screw inspection:      {tests['screw']}")
    print(f"Pushbutton inspection: {tests['pushbutton']}")
    print(f"Sticker inspection:    {tests['sticker']}")
    print(f"MCB rating inspection: {tests['mcb']}")
    print("---------------------------------------------------")
    print(f"Detected HP:           {result['sticker_hp']} ({result['sticker_match_type']})")
    print(f"Expected MCB rating:   {result['expected_mcb']}")
    print(f"Actual MCB rating:     {result['actual_mcb']} ({result['mcb_match_type']})")
    print(f"Total inspection time: {result['total_latency_ms']:.1f} ms (YOLO={result['inference_latency_ms']:.1f} ms, OCR={result['ocr_latency_ms']:.1f} ms)")
    print(f"Raw OCR -> Sticker:    {result['raw_ocr_text']['sticker']} | MCB: {result['raw_ocr_text']['mcb']}")
    if result["failure_reasons"]:
        print("Failure reasons:")
        for reason in result["failure_reasons"]:
            print(f"  [FAIL] {reason}")
    if result["review_reasons"]:
        print("Review reasons:")
        for reason in result["review_reasons"]:
            print(f"  [REVIEW] {reason}")
    if transmitted_regs:
        print("PLC registers transmitted:")
        for reg_addr, val in transmitted_regs:
            print(f"  reg {reg_addr} <- {val}")
    print("===================================================")


def show_debug_crops(result):
    sticker_ocr = result.get("sticker_ocr")
    mcb_ocr = result.get("mcb_ocr")

    if sticker_ocr is not None:
        sticker_vis = sticker_ocr.get("deskewed_crop")
        if sticker_vis is None or sticker_vis.size == 0:
            sticker_vis = sticker_ocr.get("processed_crop")
        if sticker_vis is not None and sticker_vis.size > 0:
            cv2.imshow("Debug Crop - Sticker (OCR Input)", sticker_vis)

    if mcb_ocr is not None:
        mcb_vis = mcb_ocr.get("deskewed_crop")
        if mcb_vis is None or mcb_vis.size == 0:
            mcb_vis = mcb_ocr.get("processed_crop")
        if mcb_vis is not None and mcb_vis.size > 0:
            cv2.imshow("Debug Crop - MCB (OCR Input)", mcb_vis)


class PLCInspectionController:
    """Manages Modbus RTU toggle triggering, BUSY/DONE/ERROR status, and 4-register reporting."""

    def __init__(
        self,
        modbus,
        detector,
        ocr_engine,
        config,
        conf_threshold=CONFIDENCE_THRESHOLD,
        plc_slave_id=PLC_SLAVE_ID,
        trigger_reg=PLC_TRIGGER_REG,
    ):
        self.modbus = modbus
        self.detector = detector
        self.ocr_engine = ocr_engine
        self.config = config
        self.conf_threshold = conf_threshold
        self.plc_slave_id = plc_slave_id
        self.trigger_reg = trigger_reg
        self.last_trigger = None

    def initialize_baseline(self):
        """Reads and stores initial trigger register without starting an inspection."""
        val = self.modbus.read_register(
            register_address=self.trigger_reg,
            slave_id=self.plc_slave_id,
        )
        if val in (0, 1):
            self.last_trigger = val
            print(f"[PLC] Startup trigger baseline stored: reg {self.trigger_reg} = {val}")
        else:
            self.last_trigger = None
            print(f"[PLC WARN] Invalid/unavailable startup trigger value: {val}")

        self.modbus.send_register(
            register_address=PLC_REG_INSPECTION_STATUS,
            value=STATUS_IDLE,
            slave_id=self.plc_slave_id,
        )
        return self.last_trigger

    def _clear_previous_results(self):
        pending_writes = [
            (PLC_REG_SCREW_RESULT, FLAG_PENDING),
            (PLC_REG_PUSHBUTTON_RESULT, FLAG_PENDING),
            (PLC_REG_STICKER_RESULT, FLAG_PENDING),
            (PLC_REG_MCB_RESULT, FLAG_PENDING),
        ]
        for reg_addr, val in pending_writes:
            if not self.modbus.send_register(
                register_address=reg_addr, value=val, slave_id=self.plc_slave_id
            ):
                return False
        return True

    def execute_inspection(self, frame_getter):
        """Executes BUSY -> clear PENDING -> capture -> inspect -> write 4 floats -> DONE/ERROR."""
        transmitted = []
        busy_ok = self.modbus.send_register(
            register_address=PLC_REG_INSPECTION_STATUS,
            value=STATUS_BUSY,
            slave_id=self.plc_slave_id,
        )
        transmitted.append((PLC_REG_INSPECTION_STATUS, STATUS_BUSY))
        if not busy_ok:
            print("[PLC ERROR] Failed to set STATUS_BUSY; aborting inspection.")
            return None, None, transmitted

        if not self._clear_previous_results():
            print("[PLC ERROR] Failed to clear previous registers to FLAG_PENDING.")
            self.modbus.send_register(
                register_address=PLC_REG_INSPECTION_STATUS,
                value=STATUS_ERROR,
                slave_id=self.plc_slave_id,
            )
            transmitted.append((PLC_REG_INSPECTION_STATUS, STATUS_ERROR))
            return None, None, transmitted

        try:
            frame = frame_getter()
            if frame is None:
                raise RuntimeError("Failed to capture fresh camera frame.")

            result = inspect_panel(
                frame,
                self.detector,
                self.ocr_engine,
                conf_threshold=self.conf_threshold,
                config=self.config,
            )
        except Exception as exc:
            print(f"[INSPECTION ERROR] {exc}")
            self.modbus.send_register(
                register_address=PLC_REG_INSPECTION_STATUS,
                value=STATUS_ERROR,
                slave_id=self.plc_slave_id,
            )
            transmitted.append((PLC_REG_INSPECTION_STATUS, STATUS_ERROR))
            return None, None, transmitted

        tests = result["test_results"]
        result_writes = [
            (PLC_REG_SCREW_RESULT, RESULT_STATUS_TO_FLAG[tests["screw"]]),
            (PLC_REG_PUSHBUTTON_RESULT, RESULT_STATUS_TO_FLAG[tests["pushbutton"]]),
            (PLC_REG_STICKER_RESULT, RESULT_STATUS_TO_FLAG[tests["sticker"]]),
            (PLC_REG_MCB_RESULT, RESULT_STATUS_TO_FLAG[tests["mcb"]]),
        ]

        all_sent = True
        for reg_addr, flag_val in result_writes:
            ok = self.modbus.send_register(
                register_address=reg_addr,
                value=flag_val,
                slave_id=self.plc_slave_id,
            )
            transmitted.append((reg_addr, flag_val))
            if not ok:
                all_sent = False

        if all_sent:
            done_ok = self.modbus.send_register(
                register_address=PLC_REG_INSPECTION_STATUS,
                value=STATUS_DONE,
                slave_id=self.plc_slave_id,
            )
            transmitted.append((PLC_REG_INSPECTION_STATUS, STATUS_DONE if done_ok else STATUS_ERROR))
            if not done_ok:
                self.modbus.send_register(
                    register_address=PLC_REG_INSPECTION_STATUS,
                    value=STATUS_ERROR,
                    slave_id=self.plc_slave_id,
                )
        else:
            self.modbus.send_register(
                register_address=PLC_REG_INSPECTION_STATUS,
                value=STATUS_ERROR,
                slave_id=self.plc_slave_id,
            )
            transmitted.append((PLC_REG_INSPECTION_STATUS, STATUS_ERROR))

        return result, frame, transmitted

    def poll_once(self, frame_getter):
        """
        Polls PLC_TRIGGER_REG once.
        Triggers one inspection only on valid 0->1 or 1->0 transitions.
        """
        val = self.modbus.read_register(
            register_address=self.trigger_reg,
            slave_id=self.plc_slave_id,
        )
        if val not in (0, 1):
            if val is not None:
                print(f"[PLC WARN] Ignoring invalid trigger register value: {val}")
            return None

        if self.last_trigger is None:
            self.last_trigger = val
            print(f"[PLC] Trigger baseline initialized: reg {self.trigger_reg} = {val}")
            return None

        if val == self.last_trigger:
            return None

        prev = self.last_trigger
        self.last_trigger = val
        print(f"\n[PLC] Trigger toggled ({prev} -> {val}). Starting inspection...")
        return self.execute_inspection(frame_getter)


def main():
    parser = argparse.ArgumentParser(description="PLC-Triggered YOLO26n + RapidOCR Panel Inspection")
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional static image path for offline testing without webcam/Modbus",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional override for camera source (e.g. 0, 1, or /dev/video2)",
    )
    parser.add_argument(
        "--modbus-port",
        default=None,
        help="Optional override for RS485 serial port (e.g. /dev/ttyACM0 or COM3)",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Skip OpenCV GUI windows",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Run manual webcam inspection without Modbus/PLC (press SPACE to inspect, Q to quit)",
    )
    args = parser.parse_args()

    resolved_model_path = _SCRIPT_DIR / MODEL_PATH
    config = build_inspection_config()
    conf_threshold = CONFIDENCE_THRESHOLD
    
    detector = InspectionDetector(
        model_path=resolved_model_path,
        num_threads=NUM_THREADS,
    )
    ocr_engine = OCREngine(
        num_threads=NUM_THREADS,
        min_ocr_confidence=MIN_OCR_CONFIDENCE,
    )

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise RuntimeError(f"Could not load image: {args.image}")
        result = inspect_panel(
            frame, detector, ocr_engine, conf_threshold=CONFIDENCE_THRESHOLD, config=config
        )
        print_inspection_report(result)
        if not args.no_gui:
            annotated = draw_inspection_overlay(frame, result)
            cv2.imshow("Meter Inspection - Result", annotated)
            if SHOW_OCR_CROPS:
                show_debug_crops(result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cam_source, serial_port = resolve_platform_ports(args.source, args.modbus_port)

    modbus = None
    controller = None
    if not args.manual:
        modbus = ModbusMeter(
            port=serial_port,
            slave_id=PLC_SLAVE_ID,
            baudrate=MODBUS_BAUDRATE,
            parity=MODBUS_PARITY,
            bytesize=MODBUS_BYTESIZE,
            stopbits=MODBUS_STOPBITS,
            timeout=MODBUS_TIMEOUT,
            byteorder=MODBUS_BYTEORDER,
        )
        if not modbus.connected:
            print("[FATAL] Could not connect to RS485 Modbus port. Exiting.")
            return

    camera = InspectionCamera(
        source=cam_source,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        fps=CAMERA_FPS,
    )

    if not args.manual:
        controller = PLCInspectionController(
            modbus=modbus,
            detector=detector,
            ocr_engine=ocr_engine,
            config=config,
            conf_threshold=conf_threshold,
            plc_slave_id=PLC_SLAVE_ID,
            trigger_reg=PLC_TRIGGER_REG,
        )
        controller.initialize_baseline()
        print(
            f"[READY] Waiting for PLC trigger toggle on slave={PLC_SLAVE_ID}, reg={PLC_TRIGGER_REG} "
            f"(poll={MODBUS_POLL_INTERVAL}s). Press Q in preview or Ctrl+C to quit."
        )
    else:
        print("[READY] Manual mode active (Modbus disabled). Press SPACE to inspect, +/- for conf, Q to quit.")

    last_poll_time = 0.0

    def capture_fresh_frame():
        # Flush one buffered frame if possible, then capture current frame
        camera.read()
        return camera.read()

    def present_result(result, inspected_frame, transmitted=None):
        if result is None:
            return
        print_inspection_report(result, transmitted_regs=transmitted)
        if SHOW_INSPECTION_RESULT and not args.no_gui:
            annotated = draw_inspection_overlay(inspected_frame, result)
            cv2.imshow("Meter Inspection - Result", annotated)
        if SHOW_OCR_CROPS and not args.no_gui:
            show_debug_crops(result)

    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("[ERROR] Camera feed lost.")
                break

            if SHOW_CAMERA_PREVIEW and not args.no_gui:
                preview = frame.copy()
                if args.manual:
                    hint = f"MANUAL MODE | Conf: {conf_threshold:.2f} | SPACE: Inspect | +/-: Conf | Q: Quit"
                else:
                    hint = (
                        f"PLC Trigger Reg {PLC_TRIGGER_REG}={controller.last_trigger} | "
                        f"Conf: {conf_threshold:.2f} | +/-: Conf | Q: Quit"
                    )
                    if ENABLE_KEYBOARD_TRIGGER:
                        hint = "SPACE: Manual Inspect | " + hint
                cv2.putText(
                    preview,
                    hint,
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Meter Inspection - Live Preview", preview)

            if not args.manual:
                now = time.monotonic()
                if now - last_poll_time >= MODBUS_POLL_INTERVAL:
                    last_poll_time = now
                    outcome = controller.poll_once(capture_fresh_frame)
                    if outcome is not None:
                        result, inspected_frame, transmitted = outcome
                        present_result(result, inspected_frame, transmitted)

            if not args.no_gui:
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" ") and (args.manual or ENABLE_KEYBOARD_TRIGGER):
                    if args.manual:
                        fresh = capture_fresh_frame()
                        if fresh is None:
                            print("[ERROR] Failed to capture fresh camera frame.")
                        else:
                            res = inspect_panel(
                                fresh,
                                detector,
                                ocr_engine,
                                conf_threshold=conf_threshold,
                                config=config,
                            )
                            present_result(res, fresh)
                    else:
                        result, inspected_frame, transmitted = controller.execute_inspection(
                            capture_fresh_frame
                        )
                        present_result(result, inspected_frame, transmitted)
                elif key in (ord("+"), ord("=")):
                    conf_threshold = min(0.95, round(conf_threshold + 0.05, 2))
                    if controller is not None:
                        controller.conf_threshold = conf_threshold
                    print(f"[UI] Confidence threshold -> {conf_threshold:.2f}")
                elif key in (ord("-"), ord("_")):
                    conf_threshold = max(0.05, round(conf_threshold - 0.05, 2))
                    if controller is not None:
                        controller.conf_threshold = conf_threshold
                    print(f"[UI] Confidence threshold -> {conf_threshold:.2f}")
                elif key in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n[SYSTEM] Shutting down cleanly...")
    finally:
        camera.release()
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
