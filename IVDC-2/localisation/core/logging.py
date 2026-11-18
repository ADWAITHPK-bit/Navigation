import csv, json
from .config import output

class LiveLogger:

    def __init__(self, path, config):
        self.path = output(path)
        sidecar = self.path.with_suffix('.config.json')
        if self.path.exists() or sidecar.exists():
            raise FileExistsError('Choose new output filenames')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sidecar.open('x', encoding='utf-8') as f:
            json.dump({'config': config.to_dict(), 'time_basis': 'monotonic reception', 'hardware_accuracy_validated': False}, f, indent=2)
        self.file = self.path.open('x', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['sensor', 'event_t', 'raw', 'state_t', 'ready', 'E', 'N', 'vE', 'vN', 'heading', 'gps_fresh', 'imu_fresh', 'gps_status', 'imu_status', 'covariance', 'latest_gps_diagnostic', 'wheel_fresh', 'wheel_status', 'wheel_distance_m'])

    def record(self, event, manager):
        s = manager.snapshot(event.timestamp)
        self.writer.writerow([event.sensor, event.timestamp, event.raw, s.timestamp, int(s.ready), s.east, s.north, s.velocity_east, s.velocity_north, s.heading, s.gps_fresh, s.imu_fresh, s.gps_status, s.imu_status, json.dumps(s.covariance), json.dumps(manager.gps_diagnostics[-1] if manager.gps_diagnostics else {}), s.wheel_fresh, s.wheel_status, s.wheel_distance_m])
        self.file.flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()
