"""Isaac Teleop device-representation seam over Adamo.

This is the wire between **Isaac Teleop #1 (device interface)** and **Isaac Teleop #2
(retargeting)**. It carries Isaac Teleop's canonical *device* representation — the
fields of ``ControllerInput`` (grip pose, aim pose, buttons) — rather than any
particular frontend's format. So the retargeting side accepts anything an Isaac device
interface produces, regardless of how the operator was originally captured.

Compact little-endian binary (latency over self-description), published on
``{robot}/teleop/device/controller``; the handedness travels in the payload, so a
single topic carries any number of controllers.
"""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

# Isaac ControllerInput button/axis scalars, in tensor-index order.
BUTTONS = (
    "primary_click",
    "secondary_click",
    "thumbstick_x",
    "thumbstick_y",
    "thumbstick_click",
    "menu_click",
    "squeeze_value",
    "trigger_value",
)


@dataclass
class ControllerDevice:
    """Isaac Teleop ``ControllerInput`` fields for one controller."""

    side: str
    grip_position: np.ndarray        # (3,)
    grip_orientation: np.ndarray     # (4,) xyzw
    aim_position: np.ndarray         # (3,)
    aim_orientation: np.ndarray      # (4,) xyzw
    buttons: dict[str, float] = field(default_factory=dict)
    grip_valid: bool = True
    aim_valid: bool = True
    t: float = 0.0


def encode_controller(dev: ControllerDevice) -> bytes:
    side = dev.side.encode("utf-8")
    return (
        struct.pack("<B", len(side)) + side
        + struct.pack("<3f", *dev.grip_position)
        + struct.pack("<4f", *dev.grip_orientation)
        + struct.pack("<3f", *dev.aim_position)
        + struct.pack("<4f", *dev.aim_orientation)
        + struct.pack("<8f", *[float(dev.buttons.get(b, 0.0)) for b in BUTTONS])
        + struct.pack("<2B", 1 if dev.grip_valid else 0, 1 if dev.aim_valid else 0)
    )


def decode_controller(data: bytes) -> ControllerDevice:
    n = data[0]
    off = 1
    side = data[off:off + n].decode("utf-8"); off += n
    gp = np.array(struct.unpack_from("<3f", data, off), np.float64); off += 12
    gq = np.array(struct.unpack_from("<4f", data, off), np.float64); off += 16
    ap = np.array(struct.unpack_from("<3f", data, off), np.float64); off += 12
    aq = np.array(struct.unpack_from("<4f", data, off), np.float64); off += 16
    bvals = struct.unpack_from("<8f", data, off); off += 32
    gv, av = struct.unpack_from("<2B", data, off)
    buttons = dict(zip(BUTTONS, bvals, strict=True))  # both are exactly len(BUTTONS)
    return ControllerDevice(side, gp, gq, ap, aq, buttons, bool(gv), bool(av))


def from_isaac_controller(side: str, controller) -> ControllerDevice | None:
    """Copy one canonical Isaac ``ControllerInput`` tensor into the wire value."""
    if getattr(controller, "is_none", False):
        return None
    from isaacteleop.retargeting_engine.tensor_types import ControllerInputIndex as index

    return ControllerDevice(
        side=side,
        grip_position=np.asarray(controller[index.GRIP_POSITION], dtype=np.float32),
        grip_orientation=np.asarray(controller[index.GRIP_ORIENTATION], dtype=np.float32),
        aim_position=np.asarray(controller[index.AIM_POSITION], dtype=np.float32),
        aim_orientation=np.asarray(controller[index.AIM_ORIENTATION], dtype=np.float32),
        buttons={name: float(controller[getattr(index, name.upper())]) for name in BUTTONS},
        grip_valid=bool(controller[index.GRIP_IS_VALID]),
        aim_valid=bool(controller[index.AIM_IS_VALID]),
    )


def to_isaac_controller(dev: ControllerDevice):
    """Reconstruct the canonical Isaac ``ControllerInput`` tensor after transport."""
    from isaacteleop.retargeting_engine.interface import OptionalTensorGroup
    from isaacteleop.retargeting_engine.tensor_types import (
        ControllerInput,
    )
    from isaacteleop.retargeting_engine.tensor_types import (
        ControllerInputIndex as index,
    )

    controller = OptionalTensorGroup(ControllerInput())
    controller[index.GRIP_POSITION] = np.asarray(dev.grip_position, dtype=np.float32)
    controller[index.GRIP_ORIENTATION] = np.asarray(dev.grip_orientation, dtype=np.float32)
    controller[index.GRIP_IS_VALID] = dev.grip_valid
    controller[index.AIM_POSITION] = np.asarray(dev.aim_position, dtype=np.float32)
    controller[index.AIM_ORIENTATION] = np.asarray(dev.aim_orientation, dtype=np.float32)
    controller[index.AIM_IS_VALID] = dev.aim_valid
    for name in BUTTONS:
        controller[getattr(index, name.upper())] = float(dev.buttons[name])
    return controller


class DeviceSink:
    """Isaac Teleop #1 output — publish the device representation over Adamo."""

    def __init__(self, robot_name: str, session) -> None:
        self._key = f"{robot_name}/teleop/device/controller"
        self._pub = session.publisher(self._key, express=True, reliable=False)

    def controller(self, dev: ControllerDevice) -> None:
        self._pub.put(encode_controller(dev))

    def close(self) -> None:
        pass


class DeviceSource:
    """Isaac Teleop #2 input — subscribe the device representation over Adamo.

    Tracks whatever handedness(es) actually arrive; no side is hardcoded.
    """

    def __init__(self, robot_name: str, session) -> None:
        self._lock = threading.Lock()
        self._ctrl: dict[str, ControllerDevice] = {}
        self._sub = session.subscribe(
            f"{robot_name}/teleop/device/controller", callback=self._cb)

    def _cb(self, sample) -> None:
        try:
            dev = decode_controller(bytes(sample.payload))
            dev.t = time.time()
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self._ctrl[dev.side] = dev

    def controller(self, side: str) -> ControllerDevice | None:
        with self._lock:
            return self._ctrl.get(side)

    def controller_input(self, side: str):
        """Return the latest value as a canonical Isaac ``ControllerInput`` tensor."""
        dev = self.controller(side)
        return None if dev is None else to_isaac_controller(dev)

    def sides(self) -> list[str]:
        with self._lock:
            return list(self._ctrl)

    def close(self) -> None:
        self._sub = None
