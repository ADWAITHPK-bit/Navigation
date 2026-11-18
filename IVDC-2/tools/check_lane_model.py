"""Run the vendored model on an image; no camera or motor port is opened."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'perception'))

import cv2
import numpy as np
from lane_detection.neural_lane import LaneDetector
from lane_detection import lane_detector_V1 as paint
from lane_detection.upstream.stable_tracker import draw_stable_boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'tests/artifacts/lane')
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error('Image cannot be read')
    detector = LaneDetector(paint.Bev())
    times = []
    for _ in range(5):
        begin = time.perf_counter()
        center, mask, left, right = detector.vision.process_frame(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        times.append(time.perf_counter()-begin)
    overlay=image.copy()
    overlay[mask>0]=(0,255,0)
    draw_stable_boundary(overlay,left,'OBSERVED')
    draw_stable_boundary(overlay,right,'OBSERVED')
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(args.output/'mask.png'),mask)
    cv2.imwrite(str(args.output/'overlay.png'),overlay)
    result=dict(center_x=center, mask_pixels=int(np.count_nonzero(mask)),
                left_nodes=len(left['nodes']) if left else 0,
                right_nodes=len(right['nodes']) if right else 0,
                latency_s=times, calibration_validated=False,
                note='Image-space neural inference only; no vehicle accuracy claim')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
