import pytest

from igvc_vehicle.drive import BridgeStatus, packet, wheel_pwm


def test_checksum_round_trip_and_corruption():
    assert packet("123456789") == b"123456789,29B1\n"
    status = packet("S,42,7,1,0,1")
    assert BridgeStatus.parse(status) == BridgeStatus(42, 7, True, False, True)
    for bad in (status.replace(b"42", b"43"), packet("S,42,-7,1,0,1"),
                packet("S,42,7,2,0,1"), b"S,42,7,1,0,1"):
        with pytest.raises(ValueError):
            BridgeStatus.parse(bad)


def test_differential_conversion_and_forward_only_guard():
    assert wheel_pwm(.5, 0, .60, 1.0, 200) == (100, 100)
    assert wheel_pwm(.5, 1.0, .60, 1.0, 200) == (40, 160)
    assert wheel_pwm(.8, 1.0, .60, 1.0, 200)[1] == 200
    with pytest.raises(ValueError, match="Reverse"):
        wheel_pwm(.1, 1.0, .60, 1.0, 200)
    with pytest.raises(ValueError):
        wheel_pwm(float("nan"), 0, .60, 1.0, 200)
