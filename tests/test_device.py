"""Round-trip test for the Isaac device-representation codec (device.py).

Fields are packed as float32, so values are chosen to be float32-exact.
"""

from __future__ import annotations

import numpy as np

from adamo_isaac_teleop.device import (
    BUTTONS,
    ControllerDevice,
    decode_controller,
    encode_controller,
    from_isaac_controller,
    to_isaac_controller,
)


def test_controller_round_trip():
    dev = ControllerDevice(
        side="right",
        grip_position=np.array([0.5, -1.0, 2.0]),
        grip_orientation=np.array([0.0, 0.0, 0.0, 1.0]),
        aim_position=np.array([0.25, 0.5, -0.5]),
        aim_orientation=np.array([0.5, 0.5, 0.5, 0.5]),
        buttons={"trigger_value": 1.0, "squeeze_value": 0.5},
        grip_valid=True,
        aim_valid=False,
    )
    out = decode_controller(encode_controller(dev))

    assert out.side == "right"
    np.testing.assert_allclose(out.grip_position, dev.grip_position)
    np.testing.assert_allclose(out.grip_orientation, dev.grip_orientation)
    np.testing.assert_allclose(out.aim_position, dev.aim_position)
    np.testing.assert_allclose(out.aim_orientation, dev.aim_orientation)
    assert out.grip_valid is True
    assert out.aim_valid is False
    # all buttons present; unset ones default to 0.0
    assert set(out.buttons) == set(BUTTONS)
    assert out.buttons["trigger_value"] == 1.0
    assert out.buttons["squeeze_value"] == 0.5
    assert out.buttons["primary_click"] == 0.0


def test_canonical_isaac_controller_survives_wire_round_trip():
    from isaacteleop.retargeting_engine.interface import OptionalTensorGroup
    from isaacteleop.retargeting_engine.tensor_types import ControllerInput
    from isaacteleop.retargeting_engine.tensor_types import ControllerInputIndex as i

    controller = OptionalTensorGroup(ControllerInput())
    controller[i.GRIP_POSITION] = np.array([1.0, 2.0, 3.0], np.float32)
    controller[i.GRIP_ORIENTATION] = np.array([0.0, 0.0, 0.0, 1.0], np.float32)
    controller[i.GRIP_IS_VALID] = True
    controller[i.AIM_POSITION] = np.array([4.0, 5.0, 6.0], np.float32)
    controller[i.AIM_ORIENTATION] = np.array([0.5, 0.5, 0.5, 0.5], np.float32)
    controller[i.AIM_IS_VALID] = True
    for field in BUTTONS:
        controller[getattr(i, field.upper())] = 0.25

    wire = encode_controller(from_isaac_controller("right", controller))
    restored = to_isaac_controller(decode_controller(wire))

    assert not restored.is_none
    np.testing.assert_array_equal(restored[i.GRIP_POSITION], controller[i.GRIP_POSITION])
    np.testing.assert_array_equal(restored[i.AIM_ORIENTATION], controller[i.AIM_ORIENTATION])
    for field in BUTTONS:
        assert restored[getattr(i, field.upper())] == controller[getattr(i, field.upper())]
