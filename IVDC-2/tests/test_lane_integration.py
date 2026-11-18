import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lane_detection import lane_detector_V1 as paint
from lane_detection.neural_lane import LaneDetector
import perception_main as perception
from pathfinder import Pathfinder, PathfinderConfig
from hazard_detector import Hazard

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT.parent / 'IVDC/IVDC_competition'


class Vision:
    def __init__(self, bev, *, missing=False, crossed=False):
        self.bev, self.missing, self.crossed = bev, missing, crossed

    def process_frame(self, rgb):
        rows = np.linspace(5, self.bev.rows-6, 12)
        left_col = float(self.bev.to_px(1, 1.525)[0])
        right_col = float(self.bev.to_px(1, -1.525)[0])
        left = dict(nodes=[(r,left_col) for r in rows])
        right = dict(nodes=[(r,right_col) for r in rows])
        if self.crossed:
            left, right = right, left
        return None, np.zeros(rgb.shape[:2],np.uint8), left, None if self.missing else right


def fixture(missing=False, crossed=False):
    bev = paint.Bev(x_min=0.5,x_max=3,y_max=2,res=0.02)
    img = np.full((bev.rows,bev.cols,3),50,np.uint8)
    H_ground = np.linalg.inv(bev.A)
    detector = LaneDetector(bev, vision=Vision(bev,missing=missing,crossed=crossed))
    return bev,img,H_ground,detector


def test_metric_lane_conversion_without_old_lane_tracker(monkeypatch):
    bev,img,H,detector = fixture()
    def forbidden(*args):
        raise AssertionError('Old lane tracking must not run')
    monkeypatch.setattr(paint.LaneTracker,'update',forbidden)
    state = detector.process(img,H)
    assert state.status == 'TRACKING (2 lines)'
    assert state.width_m == pytest.approx(3.05)
    assert state.offset_m == pytest.approx(0,abs=1e-5)
    assert np.polyval(state.left,1.5) == pytest.approx(1.525)
    assert np.polyval(state.right,1.5) == pytest.approx(-1.525)


def test_potholes_and_stop_lines_equal_original_outputs():
    bev,img,H,detector = fixture()
    col,row = bev.to_px(1.7,0.2)
    cv2.circle(img,(int(col),int(row)),15,(255,255,255),-1)
    original = paint.LaneDetector(bev).process(img,H)
    actual = detector.process(img,H)
    assert len(original.potholes) > 0
    assert actual.potholes == original.potholes
    assert actual.stop_line_m == original.stop_line_m
    a,b = bev.to_px(2.5,1),bev.to_px(2.5,-1)
    cv2.line(img,(int(a[0]),int(a[1])),(int(b[0]),int(b[1])),(255,255,255),5)
    original = paint.LaneDetector(bev).process(img,H)
    actual = detector.process(img,H)
    assert original.stop_line_m is not None
    assert actual.stop_line_m == original.stop_line_m


@pytest.mark.parametrize('missing,crossed', [(True,False),(False,True)])
def test_invalid_or_missing_boundaries_do_not_form_lane(missing,crossed):
    bev,img,H,detector = fixture(missing,crossed)
    state = detector.process(img,H)
    assert state.centre is None
    planner = Pathfinder(PathfinderConfig(x_min_m=-2,x_max_m=2,y_min_m=.4,y_max_m=3.1,cell_m=.05))
    assert perception.build_lane_mask(state,planner,bev) is None


def test_neural_lanes_feed_existing_planner_detours_and_pothole_hazards():
    bev,img,H,detector = fixture()
    state = detector.process(img,H)
    planner = Pathfinder(PathfinderConfig(x_min_m=-2,x_max_m=2,y_min_m=.4,y_max_m=3.1,
                                          cell_m=.05,start_clear_radius_m=0))
    path,mask = perception.plan_lane(state,planner,bev,[],.35)
    assert not path.blocked and path.reached_goal
    goal_forward = state.observed_forward_max - .15
    hazards = [Hazard(1,0,goal_forward,.6,.25,goal_forward-.25,True)]
    path,mask = perception.plan_lane(state,planner,bev,hazards,.35)
    assert not path.blocked and path.reached_goal
    assert abs(path.points[-1][0]) > .6
    hazards = [Hazard(i,x,1.8,.65,.3,1.5,True) for i,x in enumerate(np.arange(-1.5,1.6,.3))]
    path,mask = perception.plan_lane(state,planner,bev,hazards,.35)
    assert path.blocked
    hazards = perception.planning_hazards([],[(1.7,.2,.3)],.35)
    assert len(hazards)==1 and hazards[0].radius == pytest.approx(.65)


@pytest.mark.parametrize('name', ['perception/igvc-not-ivdc/hazard_detector.py',
    'perception/igvc-not-ivdc/depth_viewer.py', 'perception/lane_detection/lane_detector_V1.py',
    'perception/igvc-not-ivdc/pathfinder.py'])
def test_preserved_subsystems_are_byte_identical(name):
    manifest = json.loads((ROOT/'tests/preserved_subsystems.json').read_text(encoding='utf-8-sig'))
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == manifest[name]
    if ORIGINAL.is_dir():
        assert hashlib.sha256((ROOT/name).read_bytes()).digest() == hashlib.sha256((ORIGINAL/name).read_bytes()).digest()
