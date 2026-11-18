from types import SimpleNamespace

import numpy as np

from adapters import Controller,SensorWorld
from scene import make_scene


def test_sensor_timestamp_uses_exact_same_float_as_physics_freshness_clock():
    events=[]
    sensor=object.__new__(SensorWorld)
    sensor.data=SimpleNamespace(time=21.639999999999816)
    sensor.manager=SimpleNamespace(process=events.append)
    sensor.raw_events=[]
    sensor.event('imu','0,0,0,0,0,0,0,0,0')
    assert events[0].timestamp==sensor.data.time
    assert sensor.data.time-events[0].timestamp==0


def controller():
    model=SimpleNamespace(joint=lambda name:SimpleNamespace(dofadr=[6 if name=='left' else 7],
                                                            qposadr=[7 if name=='left' else 8]))
    data=SimpleNamespace(time=.1,qvel=np.zeros(10),qpos=np.zeros(11),ctrl=np.zeros(2))
    return Controller(model,data),data


def test_zero_command_resets_controller_integral_like_reference_firmware():
    bridge,data=controller()
    bridge.integral[:]=1.5
    bridge.tick(.005)
    assert np.all(bridge.integral==0)
    assert np.all(data.ctrl==0)


def test_controller_watchdog_stops_without_any_navigation_callback():
    bridge,data=controller()
    bridge.write(b'D,1,3.0,3.0,200\n')
    data.time=.13
    bridge.tick(.005)
    assert bridge.seq==1 and np.all(bridge.targets==3)
    data.time=.34
    bridge.tick(.005)
    assert np.all(bridge.targets==0)
    assert bridge.faults==1 and bridge.watchdog_stops==1
    bridge.write(b'D,2,3.0,3.0,200\n')
    data.time=.38
    bridge.tick(.005)
    assert bridge.faults==1 and np.all(bridge.targets==0)
    bridge.write(b'D,3,0.0,0.0,200\n')
    data.time=.42
    bridge.tick(.005)
    assert bridge.faults==0


def test_fresh_zero_speed_command_applies_opposing_braking_torque():
    bridge,data=controller()
    data.qvel[6:8]=3
    bridge.tick(.005)
    assert np.all(data.ctrl<0)
    assert np.all(bridge.integral==0)


def test_robot_has_two_powered_wheels_and_unpowered_swivel_caster():
    import mujoco
    model=mujoco.MjModel.from_xml_string(make_scene())
    assert model.nu==2
    assert model.joint('caster_yaw').id>=0
    assert model.joint('caster_roll').id>=0
    driven=set(int(v) for v in model.actuator_trnid[:,0])
    assert model.joint('caster_yaw').id not in driven
    assert model.joint('caster_roll').id not in driven


def test_unmarked_surface_is_visual_only_not_a_second_collision_floor():
    import mujoco
    model=mujoco.MjModel.from_xml_string(make_scene('turning_handoff'))
    for name in ('unmarked_crossing','apron'):
        geom=model.geom(name)
        assert geom.contype[0]==0 and geom.conaffinity[0]==0


def test_true_geographic_route_round_trip_in_wgs84():
    from sensor_model import GeoReference
    geo=GeoReference()
    for x,y in [(17.85,7.5),(-17.5,1.0),(0,13)]:
        latitude,longitude,altitude=geo.to_geodetic(x,y)
        enu=geo.local.convert(latitude,longitude,altitude)
        assert np.allclose(enu,[x,y,0],atol=1e-5)
