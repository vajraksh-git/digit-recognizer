from contextlib import contextmanager
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import minimalmodbus
import serial

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

_PORT_LOCKS_GUARD = threading.Lock()
_PORT_LOCKS = {}


def _get_port_lock(port):
    key = str(port)
    with _PORT_LOCKS_GUARD:
        if key not in _PORT_LOCKS:
            _PORT_LOCKS[key] = threading.RLock()
        return _PORT_LOCKS[key]


@contextmanager
def _cross_process_port_lock(port):
    """Serializes RS485 bus access across threads and concurrent Python processes."""
    thread_lock = _get_port_lock(port)
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(port))
    lock_path = Path(tempfile.gettempdir()) / f"digit_recognizer_rs485_{sanitized}.lock"

    with thread_lock:
        lock_file = open(lock_path, "a+b")
        try:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            elif msvcrt is not None:
                lock_file.seek(0)
                if lock_path.stat().st_size == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            yield
        finally:
            try:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                elif msvcrt is not None:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                lock_file.close()


class ModbusMeter:
    def __init__(
        self,
        port="/dev/ttyACM0",
        slave_id=6,
        baudrate=9600,
        parity=serial.PARITY_EVEN,
        bytesize=8,
        stopbits=1,
        timeout=1.0,
        byteorder=3,
    ):
        self.port = port
        self.slave_id = slave_id
        self.connected = False
        self.byteorder = byteorder  # 3 = CDAB word-swap
        self._serial_config = dict(baudrate=baudrate, parity=parity,
                                   bytesize=bytesize, stopbits=stopbits, timeout=timeout)
        self._failure_counts = {}
        self._last_reconnect = float('-inf')
        self._reconnect_interval = 2.0
        self._max_failures = 3

        try:
            with _cross_process_port_lock(self.port):
                self.meter = minimalmodbus.Instrument(port, slave_id)
                for key, value in self._serial_config.items():
                    setattr(self.meter.serial, key, value)
            self.connected = True
            print(f"[MODBUS] Successfully initialized on {port} (default slave_id={slave_id})")
        except Exception as e:
            print(f"[MODBUS ERROR] Could not connect to {port}: {e}")

    def _reconnect_locked(self):
        """Reopen the serial port under the existing bus lock."""
        now = time.monotonic()
        if now - self._last_reconnect < self._reconnect_interval:
            return False
        self._last_reconnect = now
        print(f"[MODBUS] Reconnecting serial port {self.port}...")
        try:
            ser = self.meter.serial
            if ser.is_open:
                ser.close()
            for key, value in self._serial_config.items():
                setattr(ser, key, value)
            ser.open()
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            print("[MODBUS] Serial port reopened; awaiting slave response.")
            return True
        except Exception as e:
            print(f"[MODBUS ERROR] Reconnection failed: {e}")
            return False

    def _with_slave(self, slave_id, fn):
        """Serialize transactions and recover after consecutive communication failures."""
        target_id = self.slave_id if slave_id is None else slave_id
        with _cross_process_port_lock(self.port):
            prev_id = self.meter.address
            self.meter.address = target_id
            failures = self._failure_counts.get(target_id, 0)
            try:
                if failures >= self._max_failures or not self.meter.serial.is_open:
                    reopened = self._reconnect_locked()
                    if not reopened and not self.meter.serial.is_open:
                        raise serial.SerialException("Serial port unavailable; awaiting recovery")
                result = fn()
                if failures >= self._max_failures:
                    print(f"[MODBUS] Communication restored with slave {target_id}")
                self._failure_counts[target_id] = 0
                return result
            except (minimalmodbus.NoResponseError, minimalmodbus.InvalidResponseError,
                    serial.SerialException, OSError):
                failures += 1
                self._failure_counts[target_id] = failures
                if failures == self._max_failures:
                    print(f"[MODBUS WARN] Communication lost with slave {target_id}")
                raise
            finally:
                self.meter.address = prev_id

    def get_readings(self):
        """Returns (voltage_L1, current_L1) from the MFM. Returns (None, None) on failure."""
        if not self.connected:
            return None, None
        try:
            v_r_phase = self.read_float(142, slave_id=self.slave_id)
            current_r = self.read_float(150, slave_id=self.slave_id)
            if v_r_phase is None or current_r is None:
                return None, None
            return v_r_phase, current_r
        except Exception as e:
            print(f"[MODBUS ERROR] Failed to read MFM registers: {e}")
            return None, None

    def read_register(self, register_address, slave_id=None, number_of_decimals=0, functioncode=3, signed=False):
        """Reads a single 16-bit integer/flag register. Returns None on failure."""
        if not self.connected:
            return None
        target_id = self.slave_id if slave_id is None else slave_id
        try:
            return self._with_slave(
                target_id,
                lambda: self.meter.read_register(
                    register_address, number_of_decimals=number_of_decimals,
                    functioncode=functioncode, signed=signed,
                ),
            )
        except Exception as e:
            print(f"[MODBUS ERROR] Read register failed (slave={target_id}, reg={register_address}): {e}")
            return None

    def read_float(self, register_address, slave_id=None, functioncode=3, number_of_registers=2, byteorder=None):
        """Reads a 32-bit float from any slave_id on the bus. Returns None on failure."""
        if not self.connected:
            return None
        order = self.byteorder if byteorder is None else byteorder
        target_id = self.slave_id if slave_id is None else slave_id
        try:
            return self._with_slave(
                target_id,
                lambda: self.meter.read_float(
                    register_address, functioncode=functioncode,
                    number_of_registers=number_of_registers, byteorder=order,
                ),
            )
        except Exception as e:
            print(f"[MODBUS ERROR] Read float failed (slave={target_id}, reg={register_address}): {e}")
            return None

    def send_float(self, register_address, value, slave_id=1, number_of_registers=2, byteorder=None):
        """Writes a 32-bit float to slave_id (FC16). Returns True on success, False on failure."""
        if not self.connected:
            return False
        order = self.byteorder if byteorder is None else byteorder
        try:
            self._with_slave(
                slave_id,
                lambda: self.meter.write_float(
                    register_address, float(value),
                    number_of_registers=number_of_registers, byteorder=order,
                ),
            )
            return True
        except Exception as e:
            print(f"[MODBUS ERROR] Send float failed (slave={slave_id}, reg={register_address}): {e}")
            return False

    def send_register(self, register_address, value, slave_id=1, number_of_decimals=0, functioncode=6, signed=False):
        """Writes a single 16-bit integer/flag register. Returns True on success, False on failure."""
        if not self.connected:
            return False
        try:
            self._with_slave(
                slave_id,
                lambda: self.meter.write_register(
                    register_address, value, number_of_decimals=number_of_decimals,
                    functioncode=functioncode, signed=signed,
                ),
            )
            return True
        except Exception as e:
            print(f"[MODBUS ERROR] Send register failed (slave={slave_id}, reg={register_address}): {e}")
            return False


if __name__ == "__main__":
    modbus = ModbusMeter(port="/dev/ttyACM0", slave_id=6)
    if not modbus.connected:
        print("[EXIT] Could not connect to Modbus bus.")
    else:
        print("Reading Modbus data... Press Ctrl+C to stop.")
        try:
            while True:
                v_r, i_r = modbus.get_readings()
                plc_val = modbus.read_register(register_address=0, slave_id=3)
                print(f"[MFM s=6] V R phase: {v_r} | Current R phase: {i_r}")
                print(f"[PLC s=3] Register 0: {plc_val}")
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nStopped.")
