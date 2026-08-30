import time
import collections
from camera_loop import MeterCamera
from hardware_control import SafeServo
from rs485 import ModbusMeter

# =================================================================
# 1. QA TARGETS & THRESHOLDS (Dynamic via Modbus)
# =================================================================
TOLERANCE_V = 2.0        
TOLERANCE_I = 0.5        

# =================================================================
# 2. SERVO CONFIGURATION & RETRY LOGIC
# =================================================================
SERVO_REST_ANGLE = 90
SERVO_INITIAL_PRESS_ANGLE = 5

MAX_RETRIES = 2             
ANGLE_INCREMENT = -1.0       
BUTTON_HOLD_TIMEOUT = 3.0   

# =================================================================
# 3. TIMEOUTS, STREAKS & FAILURES
# =================================================================
REQUIRED_STREAK = 5         
READING_PHASE_TIMEOUT = 12.0 # Slightly longer to account for Modbus checks
MAX_MISMATCH_FAILS = 2      # Fail the board if Display != Modbus twice

# =================================================================
# 4. HELPER FUNCTIONS
# =================================================================
def is_valid_reading(readout_str):
    if not readout_str or readout_str == "RECALIBRATING":
        return False
    cleaned = readout_str.lstrip('?')
    if len(cleaned) < 2 or ('?' in cleaned and "-" not in cleaned):
        return False
    return True

# =================================================================
# 5. MAIN CONTROL LOOP (State Machine)
# =================================================================
def main():
    print("=== STARTING AUTOMATED HEADLESS QA JIG ===")
    
    # Initialize all hardware
    camera = MeterCamera(video_source="/dev/video0") # Update port if needed
    button_servo = SafeServo(name="Button Presser", pin=18, default_angle=SERVO_REST_ANGLE)
    modbus = ModbusMeter(port="/dev/ttyUSB0")

    if not modbus.connected:
        print("[FATAL] Cannot run QA jig without Modbus ground-truth. Exiting.")
        camera.shutdown()
        return

    # State Trackers
    voltage_verified = False
    current_verified = False
    
    # Error Trackers
    v_fail_count = 0
    i_fail_count = 0

    press_attempts = 0
    current_press_angle = SERVO_INITIAL_PRESS_ANGLE
    verifying_press = False
    press_timestamp = 0

    qa_status = "IN_PROGRESS"
    
    # Streak Trackers
    v_streak = 0
    last_v = None
    i_streak = 0
    last_i = None

    last_log_time = time.time()
    test_start_time = time.time()

    try:
        while qa_status == "IN_PROGRESS":
            
            # Read from camera
            readout = camera.get_reading(show_debug=False)
            
            if not is_valid_reading(readout):
                continue

            # ---------------------------------------------------------
            # PHASE 1 & 2: VERIFY DISPLAY AGAINST MODBUS
            # ---------------------------------------------------------
            if not (voltage_verified and current_verified):
                
                if time.time() - test_start_time > READING_PHASE_TIMEOUT:
                    print(f"\n[FAIL] Exceeded {READING_PHASE_TIMEOUT}s timeout. Rejecting board.")
                    qa_status = "FAILED"
                    continue

                cleaned_readout = readout.lstrip('?')
                
                # --- CHECK CURRENT ---
                if "." in cleaned_readout:
                    try:
                        current_val = float(cleaned_readout)
                    except ValueError:
                        continue

                    if current_val == last_i:
                        i_streak += 1
                    else:
                        i_streak = 1
                        last_i = current_val

                    # If display is stable, check it against Modbus
                    if i_streak >= REQUIRED_STREAK and not current_verified:
                        _, true_i = modbus.get_readings()
                        
                        if true_i is not None:
                            if abs(true_i - current_val) <= TOLERANCE_I:
                                print(f"\n[PASS] Current Matches! Display: {current_val}A | Modbus: {true_i:.2f}A")
                                current_verified = True
                            else:
                                i_fail_count += 1
                                print(f"\n[ERROR] Current Mismatch! Display: {current_val}A | Modbus: {true_i:.2f}A (Strike {i_fail_count})")
                                if i_fail_count >= MAX_MISMATCH_FAILS:
                                    print("[FAIL] Screen is showing inaccurate Current. Rejecting board.")
                                    qa_status = "FAILED"
                                    continue
                                i_streak = 0 # Reset streak to try again

                # --- CHECK VOLTAGE ---
                else:
                    try:
                        if "-" in cleaned_readout:
                            continue
                        voltage_val = float(cleaned_readout)
                    except ValueError:
                        continue

                    if voltage_val == last_v:
                        v_streak += 1
                    else:
                        v_streak = 1
                        last_v = voltage_val
                        
                    # If display is stable, check it against Modbus
                    if v_streak >= REQUIRED_STREAK and not voltage_verified:
                        true_v, _ = modbus.get_readings()
                        
                        if true_v is not None:
                            if abs(true_v - voltage_val) <= TOLERANCE_V:
                                print(f"\n[PASS] Voltage Matches! Display: {int(voltage_val)}V | Modbus: {true_v:.1f}V")
                                voltage_verified = True
                            else:
                                v_fail_count += 1
                                print(f"\n[ERROR] Voltage Mismatch! Display: {voltage_val}V | Modbus: {true_v:.1f}V (Strike {v_fail_count})")
                                if v_fail_count >= MAX_MISMATCH_FAILS:
                                    print("[FAIL] Screen is showing inaccurate Voltage. Rejecting board.")
                                    qa_status = "FAILED"
                                    continue
                                v_streak = 0 # Reset streak to try again
                
                # Non-blocking progress log
                if time.time() - last_log_time > 1.0:
                    print(f"[VISION] Looking at Display... (Raw: {readout}) | Time left: {READING_PHASE_TIMEOUT - (time.time() - test_start_time):.1f}s")
                    last_log_time = time.time()

            # ---------------------------------------------------------
            # PHASE 3: THE CLOSED-LOOP BUTTON PRESS (HOLD)
            # ---------------------------------------------------------
            elif not verifying_press:
                if press_attempts > MAX_RETRIES:
                    print(f"\n[FAIL] Button press failed after {MAX_RETRIES + 1} attempts. Rejecting board.")
                    button_servo.set_angle(SERVO_REST_ANGLE)
                    qa_status = "FAILED"
                    continue

                print(f"\n[ACTION] Holding servo at {current_press_angle} degrees (Attempt {press_attempts + 1}/{MAX_RETRIES + 1})...")
                button_servo.set_angle(current_press_angle)
                
                verifying_press = True
                press_timestamp = time.time()
                print(f"[WAITING] Holding button for up to {BUTTON_HOLD_TIMEOUT}s... Looking for '---'")

            # ---------------------------------------------------------
            # PHASE 4: VERIFY THE DASHES (WITH TIMEOUT)
            # ---------------------------------------------------------
            else:
                if "-" in readout:
                    print(f"\n[PASS] Screen shows '{readout}'. Button press successful!")
                    button_servo.set_angle(SERVO_REST_ANGLE)
                    qa_status = "PASSED"
                
                elif time.time() - press_timestamp > BUTTON_HOLD_TIMEOUT:
                    print(f"[WARNING] Held for {BUTTON_HOLD_TIMEOUT}s but did not see '---'. Recalculating force...")
                    press_attempts += 1
                    current_press_angle += ANGLE_INCREMENT
                    verifying_press = False

            time.sleep(0.05)

        # =============================================================
        # END OF TEST CYCLE
        # =============================================================
        print("\n===========================================")
        if qa_status == "PASSED":
            print(">>> GREEN LIGHT: BOARD PASSED ALL QA TESTS! <<<")
        else:
            print(">>> RED LIGHT: BOARD FAILED QA TESTS! <<<")
        print("===========================================")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Shutting down cleanly...")
    finally:
        camera.shutdown()
        button_servo.set_angle(SERVO_REST_ANGLE)
        button_servo.detach()

if __name__ == "__main__":
    main()