import math
from types import SimpleNamespace

import numpy as np
import pytest

from autonav import AutoNav,CourseMode
from vehicle import PurePursuit,VehicleConfig
from pathfinder import Pathfinder,PathfinderConfig,PathResult
from hazard_detector import Hazard


def test_pursuit_aims_beyond_artificial_approach_into_observed_turn():
    follower=PurePursuit()
    command=follower.compute([(0,0),(0,2.1),(.6,2.7)],measured_speed_m_s=.6,
                              minimum_lookahead_m=2.45)
    assert command.linear_m_s>0 and command.angular_rad_s>0.01


@pytest.mark.parametrize('lookahead',[float('nan'),-1])
def test_invalid_observed_lookahead_rejected(lookahead):
    with pytest.raises(ValueError):
        PurePursuit().compute([(0,0),(0,2)],minimum_lookahead_m=lookahead)


def test_pivot_is_opt_in_and_never_translates_into_unseen_space():
    default=AutoNav(VehicleConfig())
    assert default._gps_turn((-2,1),[])[2].angular_rad_s==0
    allowed=AutoNav(VehicleConfig(robot_radius_m=.42),allow_gps_pivot=True)
    _,status,command=allowed._gps_turn((-2,1),[])
    assert command.linear_m_s==0 and -.5<=command.angular_rad_s<0
    blocked=[Hazard(1,.3,0,.6,.18,.12,True)]
    assert allowed._gps_turn((-2,1),blocked)[2].angular_rad_s==0


def test_reacquisition_needs_consecutive_safe_paths():
    planner=Pathfinder(PathfinderConfig(x_min_m=-2,x_max_m=2,y_min_m=-.1,y_max_m=3))
    mask=np.ones((planner.ny,planner.nx),dtype=bool)
    mission=AutoNav(VehicleConfig(),reacquire_confirm_frames=3)
    mission.mode=CourseMode.REACQUIRE_LANE
    path=PathResult([(0,0),(0,2)],True,False)
    mission.step(path,planner,mask,[],1.2)
    assert mission.mode is CourseMode.REACQUIRE_LANE
    mission.step(None,planner,None,[],1.2)
    assert mission._reacquire_count==0
    for _ in range(3):mission.step(path,planner,mask,[],1.2)
    assert mission.mode is CourseMode.LANE


def test_lane_following_issues_nonzero_steering_for_visible_curvature():
    planner=Pathfinder(PathfinderConfig(x_min_m=-2,x_max_m=2,y_min_m=.4,y_max_m=3.1))
    mask=np.ones((planner.ny,planner.nx),dtype=bool)
    mission=AutoNav(VehicleConfig())
    path=PathResult([(.25,2.0),(.65,2.8)],True,False)
    _,status,command=mission.step(path,planner,mask,[],1.2)
    assert command.linear_m_s>0 and command.angular_rad_s>0


def test_route_runs_lane_to_gps_to_confirmed_lane_with_no_truth_pose_input():
    cfg=VehicleConfig()
    mission=AutoNav(cfg,route=[(0,0),(0,3)],arrival_radius_m=.5)
    origin=SimpleNamespace(convert=lambda lat,lon,alt:(lat,lon,0))
    state=SimpleNamespace(east=0,north=0,heading=math.pi/2,speed=0,ready=True,
                          gps_fresh=True,imu_fresh=True,heading_reference='geographical_enu')
    planner=Pathfinder(PathfinderConfig(x_min_m=-2,x_max_m=2,y_min_m=-.1,y_max_m=3.1))
    mask=np.ones((planner.ny,planner.nx),dtype=bool)
    _,status,command=mission.step(None,planner,None,[],1.2,state,origin)
    assert mission.mode is CourseMode.WAYPOINT and command.linear_m_s>0
    state.north=3
    mission.step(None,planner,None,[],1.2,state,origin)
    assert mission.mode is CourseMode.REACQUIRE_LANE and mission.target_index==2
    path=PathResult([(0,0),(0,2)],True,False)
    for _ in range(3):mission.step(path,planner,mask,[],1.2,state,origin)
    assert mission.mode is CourseMode.LANE


def test_stale_gps_cannot_trigger_a_pivot_or_waypoint_motion():
    mission=AutoNav(VehicleConfig(),route=[(0,0),(1,3)],allow_gps_pivot=True)
    state=SimpleNamespace(ready=True,gps_fresh=False,imu_fresh=True)
    _,status,command=mission.step(None,None,None,[],1.2,state,object())
    assert command.linear_m_s==0 and command.angular_rad_s==0


def test_missing_paint_near_entry_uses_gps_but_does_not_skip_entry():
    mission=AutoNav(VehicleConfig(),route=[(0,2),(0,5)],arrival_radius_m=.5)
    origin=SimpleNamespace(convert=lambda a,b,c:(a,b,0))
    state=SimpleNamespace(east=0,north=0,heading=math.pi/2,speed=0,ready=True,
                          gps_fresh=True,imu_fresh=True,heading_reference='geographical_enu')
    _,status,command=mission.step(None,None,None,[],1.2,state,origin)
    assert mission.mode is CourseMode.WAYPOINT
    assert mission.target_index==0 and command.linear_m_s>0


def test_missing_paint_far_from_surveyed_entry_stays_stopped():
    mission=AutoNav(VehicleConfig(),route=[(0,10),(0,15)],arrival_radius_m=.5)
    origin=SimpleNamespace(convert=lambda a,b,c:(a,b,0))
    state=SimpleNamespace(east=0,north=0,heading=math.pi/2,speed=0,ready=True,
                          gps_fresh=True,imu_fresh=True,heading_reference='geographical_enu')
    _,status,command=mission.step(None,None,None,[],1.2,state,origin)
    assert mission.mode is CourseMode.LANE and command.linear_m_s==0
