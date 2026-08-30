import minimalmodbus
import serial

class ModbusMeter:
    def __init__(self, port='/dev/ttyUSB0', slave_id=1):
        self.port = port
        self.connected = False
        try:
            self.meter = minimalmodbus.Instrument(port, slave_id)
            self.meter.serial.baudrate = 9600
            self.meter.serial.parity = serial.PARITY_EVEN
            self.meter.serial.bytesize = 8
            self.meter.serial.stopbits = 1
            self.meter.serial.timeout = 1.0 
            self.byteorder = 3 # The CDAB word-swap we discovered
            self.connected = True
            print(f"[MODBUS] Successfully initialized on {port}")
        except Exception as e:
            print(f"[MODBUS ERROR] Could not connect to {port}: {e}")

    def get_readings(self):
        """Returns (voltage_L1, current_L1). Returns (None, None) on failure."""
        if not self.connected:
            return None, None
            
        try:
            # Address 142 = V R phase (Line-to-Neutral)
            v_r_phase = self.meter.read_float(142, functioncode=3, number_of_registers=2, byteorder=self.byteorder)
            
            # Address 150 = Current R phase
            current_r = self.meter.read_float(150, functioncode=3, number_of_registers=2, byteorder=self.byteorder)
            
            return v_r_phase, current_r
        except Exception as e:
            print(f"[MODBUS ERROR] Failed to read registers: {e}")
            return None, None