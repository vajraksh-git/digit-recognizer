import sys
import time
from pathlib import Path
import cv2

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from camera_loop import MeterCamera
from shared.rs485 import ModbusMeter

BASE_DIR = Path(__file__).resolve().parent

# =================================================================
# HARDWARE & MODEL CONFIGURATION
# =================================================================
VIDEO_SOURCE = "/dev/video0"   # Camera device path (e.g. "/dev/video0" or "/dev/video2")
MODBUS_PORT = "/dev/ttyUSB0"   # RS485 USB adapter port
MODEL_PATH = BASE_DIR / "models" / "yolo_v2.tflite"

# =================================================================
# PLC MODBUS CONFIGURATION (32-bit float outputs, +2 register step)
# =================================================================
PLC_SLAVE_ID = 3               # Target PLC slave ID

PLC_REG_MFM_VOLTAGE = 100      # 32-bit float (regs 100..101): MFM ground-truth voltage (V)
PLC_REG_MPR_VOLTAGE = 102      # 32-bit float (regs 102..103): MPR/CV-detected voltage (V)
PLC_REG_VOLTAGE_RESULT = 104   # 32-bit float (regs 104..105): Voltage test result (FLAG_PASS / FLAG_FAIL)

PLC_REG_MFM_CURRENT = 106      # 32-bit float (regs 106..107): MFM ground-truth current (A)
PLC_REG_MPR_CURRENT = 108      # 32-bit float (regs 108..109): MPR/CV-detected current (A)
PLC_REG_CURRENT_RESULT = 110   # 32-bit float (regs 110..111): Current test result (FLAG_PASS / FLAG_FAIL)

PLC_START_REG = 0            # 16-bit control register from PLC: 1 = START, 0 = STOP

# =================================================================
# TEST THRESHOLDS & COMMON RESULT FLAGS (sent as 32-bit floats)
# =================================================================
TOLERANCE_V = 5.0              # Voltage pass threshold (+/- 5.0 V)
TOLERANCE_I = 0.6              # Current pass threshold (+/- 0.1 A)
REQUIRED_STREAK = 5            # Consecutive identical camera reads before Modbus check

FLAG_PASS = 2.0                # Common PASS / ON flag value (sent as float)
FLAG_FAIL = 1.0                # Common FAIL / OFF flag value (sent as float)


def is_valid_reading(readout_str):
    if not readout_str or readout_str == "RECALIBRATING":
        return False
    cleaned = readout_str.lstrip("?")
    if len(cleaned) < 2 or ("?" in cleaned and "-" not in cleaned):
        return False
    return True


def main():
    print("=== STARTING SOFTWARE-ONLY VOLTAGE & CURRENT TESTING (NO GPIO) ===")
    print(
        f"Thresholds: V +/- {TOLERANCE_V:.1f}V | I +/- {TOLERANCE_I:.2f}A | "
        f"Flags: PASS={FLAG_PASS}, FAIL={FLAG_FAIL} | "
        f"PLC slave={PLC_SLAVE_ID} (V: 100-104, I: 106-110, Start: {PLC_START_REG})"
    )
    print("Press 'q' in window or Ctrl+C to quit.\n")

    try:
        camera = MeterCamera(video_source=VIDEO_SOURCE, model_path=MODEL_PATH)
    except Exception as e:
        print(f"[FATAL] Failed to start camera: {e}")
        return

    modbus = ModbusMeter(port=MODBUS_PORT)
    if not modbus.connected:
        print("[FATAL] Cannot run testing without Modbus ground-truth. Exiting.")
        camera.shutdown()
        return

    v_streak = 0
    last_v = None
    i_streak = 0
    last_i = None
    was_running = False

    try:
        while True:
            start_flag = modbus.read_register(
                register_address=PLC_START_REG,
                slave_id=PLC_SLAVE_ID,
            )

            if start_flag != 1:
                if was_running:
                    print("[PLC] Start flag = 0 (STOP). Pausing testing...")
                    was_running = False
                v_streak = 0
                last_v = None
                i_streak = 0
                last_i = None
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\n'q' pressed. Quitting testing...")
                    break
                time.sleep(0.5)
                continue

            if not was_running:
                print("[PLC] Start flag = 1 (START). Running testing...")
                was_running = True

            readout = camera.get_reading(show_debug=True)

            if readout is None:
                print("[ERROR] Camera feed lost. Exiting...")
                break

            if readout != "RECALIBRATING":
                print(f"[FRAME] Display: {readout}")

            if is_valid_reading(readout):
                cleaned_readout = readout.lstrip("?")

                if "-" in cleaned_readout:
                    v_streak = 0
                    last_v = None
                    i_streak = 0
                    last_i = None

                # --- CURRENT TESTING (decimal readout) ---
                elif "." in cleaned_readout:
                    v_streak = 0
                    last_v = None
                    try:
                        current_val = float(cleaned_readout)
                    except ValueError:
                        current_val = None

                    if current_val is not None:
                        if current_val == last_i:
                            i_streak += 1
                        else:
                            i_streak = 1
                            last_i = current_val

                        if i_streak >= REQUIRED_STREAK:
                            _, true_i = modbus.get_readings()

                            if true_i is not None:
                                diff_i = abs(true_i - current_val)
                                passed = diff_i <= TOLERANCE_I
                                result_flag = FLAG_PASS if passed else FLAG_FAIL
                                tag = "PASS" if passed else "FAIL"

                                print(
                                    f"[{tag}] Current | Display: {current_val:.2f}A | "
                                    f"Modbus: {true_i:.2f}A | Diff: {diff_i:.2f}A "
                                    f"(limit +/- {TOLERANCE_I:.2f}A)"
                                )

                                modbus.send_float(
                                    register_address=PLC_REG_MFM_CURRENT,
                                    value=float(true_i),
                                    slave_id=PLC_SLAVE_ID,
                                )
                                modbus.send_float(
                                    register_address=PLC_REG_MPR_CURRENT,
                                    value=float(current_val),
                                    slave_id=PLC_SLAVE_ID,
                                )
                                modbus.send_float(
                                    register_address=PLC_REG_CURRENT_RESULT,
                                    value=result_flag,
                                    slave_id=PLC_SLAVE_ID,
                                )
                            else:
                                print("[WARN] Failed to read current from Modbus.")

                            i_streak = 0

                # --- VOLTAGE TESTING (integer readout) ---
                else:
                    i_streak = 0
                    last_i = None
                    try:
                        voltage_val = float(cleaned_readout)
                    except ValueError:
                        voltage_val = None

                    if voltage_val is not None:
                        if voltage_val == last_v:
                            v_streak += 1
                        else:
                            v_streak = 1
                            last_v = voltage_val

                        if v_streak >= REQUIRED_STREAK:
                            true_v, _ = modbus.get_readings()

                            if true_v is not None:
                                diff_v = abs(true_v - voltage_val)
                                passed = diff_v <= TOLERANCE_V
                                result_flag = FLAG_PASS if passed else FLAG_FAIL
                                tag = "PASS" if passed else "FAIL"

                                print(
                                    f"[{tag}] Voltage | Display: {voltage_val:.1f}V | "
                                    f"Modbus: {true_v:.2f}V | Diff: {diff_v:.2f}V "
                                    f"(limit +/- {TOLERANCE_V:.1f}V)"
                                )

                                modbus.send_float(
                                    register_address=PLC_REG_MFM_VOLTAGE,
                                    value=float(true_v),
                                    slave_id=PLC_SLAVE_ID,
                                )
                                modbus.send_float(
                                    register_address=PLC_REG_MPR_VOLTAGE,
                                    value=float(voltage_val),
                                    slave_id=PLC_SLAVE_ID,
                                )
                                modbus.send_float(
                                    register_address=PLC_REG_VOLTAGE_RESULT,
                                    value=result_flag,
                                    slave_id=PLC_SLAVE_ID,
                                )
                            else:
                                print("[WARN] Failed to read voltage from Modbus.")

                            v_streak = 0
            else:
                v_streak = 0
                last_v = None
                i_streak = 0
                last_i = None

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n'q' pressed. Quitting testing...")
                break

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n[SYSTEM] Ctrl+C pressed. Shutting down cleanly...")
    finally:
        camera.shutdown()
        print("Testing ended.")


if __name__ == "__main__":
    main()
