import time
import os

class SafeServo:
    def __init__(self, name, pin=18, min_angle=-90, max_angle=90, default_angle=0,
                 min_pulse_width=0.0006, max_pulse_width=0.0024):
        self.name = name

        if pin != 18:
            print("[ERROR] True hardware PWM via sysfs is only mapped to GPIO 18.")

        self.pwm_chip = "/sys/class/pwm/pwmchip0"
        self.pwm_dir = f"{self.pwm_chip}/pwm0"

        self.min_angle = min_angle
        self.max_angle = max_angle
        self.current_angle = default_angle

        # Convert pulse widths (seconds) to nanoseconds for sysfs
        self.min_ns = int(min_pulse_width * 1_000_000_000)
        self.max_ns = int(max_pulse_width * 1_000_000_000)

        self.hardware_available = os.path.exists(self.pwm_chip)

        if self.hardware_available:
            self._setup_hardware_pwm()
            self.set_angle(default_angle, speed_delay=0)
            print(f"[HARDWARE] {self.name} initialized on GPIO {pin} (sysfs Hardware PWM).")
        else:
            print(f"[WARNING] Hardware PWM not found at {self.pwm_chip}. Did you add dtoverlay=pwm-2chan to config.txt?")

    def _setup_hardware_pwm(self):
        if not os.path.exists(self.pwm_dir):
            with open(f"{self.pwm_chip}/export", "w") as f:
                f.write("0")
            time.sleep(0.2)

        with open(f"{self.pwm_dir}/period", "w") as f:
            f.write("20000000")

        with open(f"{self.pwm_dir}/enable", "w") as f:
            f.write("1")

    def _angle_to_ns(self, angle):
        percent = (angle - self.min_angle) / (self.max_angle - self.min_angle)
        ns = self.min_ns + (percent * (self.max_ns - self.min_ns))
        return int(ns)

    def set_angle(self, target_angle, step_size=1.0, speed_delay=0.015):
        safe_target = max(self.min_angle, min(self.max_angle, target_angle))

        if not self.hardware_available:
            self.current_angle = safe_target
            return

        if abs(self.current_angle - safe_target) < 0.1:
            return

        if speed_delay <= 0:
            ns = self._angle_to_ns(safe_target)
            with open(f"{self.pwm_dir}/duty_cycle", "w") as f:
                f.write(str(ns))
            self.current_angle = safe_target
            return

        step_dir = step_size if safe_target > self.current_angle else -step_size
        current_step = float(self.current_angle)

        with open(f"{self.pwm_dir}/duty_cycle", "w") as f:
            while (step_dir > 0 and current_step < safe_target) or (step_dir < 0 and current_step > safe_target):
                current_step += step_dir

                if (step_dir > 0 and current_step > safe_target) or (step_dir < 0 and current_step < safe_target):
                    current_step = safe_target

                ns = self._angle_to_ns(current_step)

                f.seek(0)
                f.write(str(ns))
                f.flush()
                time.sleep(speed_delay)

            ns = self._angle_to_ns(safe_target)
            f.seek(0)
            f.write(str(ns))
            f.flush()

        self.current_angle = safe_target

    def detach(self):
        """Turns off signal pulses to stop holding torque and prevent idle hum/heating."""
        if self.hardware_available:
            with open(f"{self.pwm_dir}/enable", "w") as f:
                f.write("0")


if __name__ == "__main__":
    servo1 = SafeServo(
        "Test Servo 1",
        pin=18,
        min_angle=-90,
        max_angle=90,
        default_angle=0
    )

    print("\nEnter an angle between -90 and 90 to move the servo.")
    print("Type 'q' to quit and detach the servo.\n")

    try:
        while True:
            user_input = input(f"Current angle: {servo1.current_angle:.1f} -> Enter target angle: ").strip()

            if user_input.lower() in ("q", "quit", "exit"):
                break

            try:
                target = float(user_input)
            except ValueError:
                print("[INVALID] Please enter a number, or 'q' to quit.")
                continue

            if target < servo1.min_angle or target > servo1.max_angle:
                print(f"[CLAMPED] {target} is outside [{servo1.min_angle}, {servo1.max_angle}], will be clamped.")

            print(f"Moving to {target}...")
            servo1.set_angle(target, step_size=1.0, speed_delay=0.015)
            print(f"Arrived at {servo1.current_angle:.1f}. Holding position.\n")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        servo1.detach()
        print("Servo detached. Exiting.")
