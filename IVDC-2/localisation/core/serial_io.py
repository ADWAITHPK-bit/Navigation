"""Serial producers only enqueue. No producer reads or modifies EKF state."""
import queue
import threading
import time
from .models import SensorEvent

class SerialHub:

    def __init__(self, config):
        self.config = config
        self.events = queue.Queue(maxsize=config.queue_size)
        self.stop = threading.Event()
        self.enqueue_lock = threading.Lock()
        self.failures = queue.Queue()
        self.threads = []

    def _publish(self, sensor, raw):
        with self.enqueue_lock:
            event = SensorEvent(sensor, time.monotonic(), raw)
            try:
                self.events.put_nowait(event)
            except queue.Full:
                self.failures.put('Sensor queue overflow; run stopped without silently losing data')
                self.stop.set()

    def _reader(self, sensor, port, baud):
        import serial
        while not self.stop.is_set():
            try:
                with serial.Serial(port, baud, timeout=0.25, write_timeout=0.25) as device:
                    self._publish('status_' + sensor, 'connected; waiting for valid data')
                    while not self.stop.is_set():
                        raw = device.read_until(b'\n', size=1024)
                        if not raw:
                            continue
                        if not raw.endswith(b'\n'):
                            self._publish('status_' + sensor, 'partial/oversized line discarded')
                            while raw and (not raw.endswith(b'\n')) and (not self.stop.is_set()):
                                raw = device.read_until(b'\n', size=1024)
                            continue
                        self._publish(sensor, raw.decode('ascii', errors='replace').strip())
            except (serial.SerialException, OSError) as exc:
                self._publish('status_' + sensor, f'disconnected: {exc}')
                if sensor == 'imu':
                    self.failures.put('IMU disconnected: restart stationary calibration and heading alignment')
                    self.stop.set()
                    return
                self.stop.wait(self.config.reconnect_seconds)

    def publish_encoder(self, raw):
        """Share the same ordered reception clock/queue as GPS and IMU readers."""
        if not self.stop.is_set():
            self._publish('wheel', raw)

    def start(self):
        import serial
        for sensor, port, baud in (('gps', self.config.gps_port, self.config.gps_baud), ('imu', self.config.imu_port, self.config.imu_baud)):
            thread = threading.Thread(target=self._reader, args=(sensor, port, baud), name='localization_v2_' + sensor, daemon=False)
            self.threads.append(thread)
            thread.start()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=3.0)
        if any((thread.is_alive() for thread in self.threads)):
            raise RuntimeError('Serial worker did not terminate within shutdown timeout')
