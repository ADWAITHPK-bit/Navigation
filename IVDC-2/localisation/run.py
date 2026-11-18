"""Run GPS + IMU localization. No hardware opens on import."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,json,time,queue
from dataclasses import replace
from core.config import Config,output
from core.manager import Manager

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=str(Path(__file__).resolve().parent/"config_motion.json"))
    p.add_argument("--output",required=True)
    p.add_argument("--stationary",action="store_true")
    p.add_argument("--anchor",action="store_true")
    args=p.parse_args()
    # Never enable full geographical acceleration on the current unmounted hardware.
    config=Config.load(args.config)
    if config.mode!="relative" or config.anchor_enabled or config.use_zupt:
        raise ValueError("Live config must use relative motion defaults; enable stationary options explicitly on CLI")
    if args.anchor and not args.stationary:
        raise ValueError("--anchor requires --stationary")
    config=replace(config,stationary=args.stationary,anchor_enabled=args.anchor)
    from core.serial_io import SerialHub
    from core.logging import LiveLogger
    hub=SerialHub(config);manager=Manager(config);last=0.
    try:
        with LiveLogger(args.output,config) as logger:
            hub.start()
            print("Hold still through origin/calibration. ZUPT:",config.use_zupt,"anchor:",config.anchor_enabled)
            while not hub.stop.is_set():
                try:
                    event=hub.events.get(timeout=.2)
                    if time.monotonic()-event.timestamp>config.max_queue_age:raise RuntimeError("Excessive queue latency")
                    manager.process(event);logger.record(event,manager)
                except queue.Empty:pass
                now=time.monotonic()
                if now-last>1:
                    state=manager.snapshot(now)
                    print(f"E={state.east:+.2f} N={state.north:+.2f} speed={state.speed:.3f} heading(rel)={state.heading:.3f} ready={state.ready} GPS={state.gps_status} IMU={state.imu_status}")
                    last=now
            if not hub.failures.empty():raise RuntimeError(hub.failures.get_nowait())
    except KeyboardInterrupt:print("Stopped")
    finally:hub.close()
    return 0

if __name__=="__main__":raise SystemExit(main())
