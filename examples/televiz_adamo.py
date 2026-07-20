#!/usr/bin/env python3
"""Display an Adamo robot video track with Isaac Teleop's native Televiz."""

from __future__ import annotations

import argparse
import os
import signal
import time

import cupy as cp
import isaacteleop.viz as viz

from adamo_isaac_teleop.device import DeviceSink, from_isaac_controller
from adamo_isaac_teleop.video import AdamoVideoSource


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", help="Adamo robot name")
    parser.add_argument("--track", default="main", help="Adamo video track")
    parser.add_argument("--width", type=int, required=True, help="packed decoded frame width")
    parser.add_argument("--height", type=int, required=True, help="packed decoded frame height")
    parser.add_argument("--mode", choices=("window", "xr"), default="window")
    parser.add_argument("--stereo-layout", choices=("mono", "sbs", "tb"), default="mono")
    parser.add_argument("--codec", choices=("h264", "h265", "av1"))
    parser.add_argument("--decoder", help="GStreamer decoder factory, e.g. nvh264dec")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--library", help="path to adamo-c libadamo.so")
    parser.add_argument("--distance", type=float, default=1.5, help="XR plane distance in metres")
    parser.add_argument("--plane-width", type=float, default=1.6, help="XR plane width in metres")
    return parser.parse_args()


def split_views(image, layout):
    if layout == "sbs":
        half = image.shape[1] // 2
        return image[:, :half], image[:, half:]
    if layout == "tb":
        half = image.shape[0] // 2
        return image[:half], image[half:]
    return image, None


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def rotate_vec(q, v):
    pure = (0.0, *v)
    conjugate = (q[0], -q[1], -q[2], -q[3])
    return quat_mul(quat_mul(q, pure), conjugate)[1:]


def update_xr_placement(session, layer, distance, size):
    head = session.head_pose_now()
    if head is None:
        return
    forward = rotate_vec(head.orientation, (0.0, 0.0, -1.0))
    position = tuple(head.position[i] + forward[i] * distance for i in range(3))
    # Quad front faces +Z; turn it around relative to OpenXR's -Z gaze.
    orientation = quat_mul(head.orientation, (0.0, 0.0, 1.0, 0.0))
    layer.set_placement(viz.QuadLayerPlacement(viz.Pose3D(position, orientation), size))


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("ADAMO_API_KEY")
    if not api_key:
        raise SystemExit("set ADAMO_API_KEY")
    if args.stereo_layout == "sbs" and args.width % 2:
        raise SystemExit("--width must be even for side-by-side stereo")
    if args.stereo_layout == "tb" and args.height % 2:
        raise SystemExit("--height must be even for top-bottom stereo")

    eye_width = args.width // 2 if args.stereo_layout == "sbs" else args.width
    eye_height = args.height // 2 if args.stereo_layout == "tb" else args.height
    stereo = args.stereo_layout != "mono"
    plane_size = (args.plane_width, args.plane_width * eye_height / eye_width)

    with cp.cuda.Device(args.gpu_id):
        controllers = None
        control_pipeline = None
        cfg = viz.VizSessionConfig()
        cfg.app_name = "adamo-televiz"
        cfg.mode = viz.DisplayMode.kXr if args.mode == "xr" else viz.DisplayMode.kWindow
        if args.mode == "xr":
            from isaacteleop.deviceio import DeviceIOSession
            from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
            from isaacteleop.retargeting_engine.interface import OutputCombiner

            controllers = ControllersSource(name="controllers")
            control_pipeline = OutputCombiner(
                {
                    ControllersSource.LEFT: controllers.output(ControllersSource.LEFT),
                    ControllersSource.RIGHT: controllers.output(ControllersSource.RIGHT),
                }
            )
            cfg.required_extensions = DeviceIOSession.get_required_extensions(
                [controllers.get_tracker()]
            )
        session = viz.VizSession.create(cfg)

        layer_cfg = viz.QuadLayerConfig()
        layer_cfg.name = f"{args.robot}/{args.track}"
        layer_cfg.resolution = viz.Resolution(eye_width, eye_height)
        layer_cfg.format = viz.PixelFormat.kRGBA8
        layer_cfg.stereo = stereo
        if args.mode == "xr":
            layer_cfg.placement = viz.QuadLayerPlacement(
                viz.Pose3D((0.0, 0.0, -args.distance), (0.0, 0.0, 1.0, 0.0)),
                plane_size,
            )
        layer = session.add_quad_layer(layer_cfg)

        source = AdamoVideoSource(
            args.robot,
            args.track,
            args.width,
            args.height,
            api_key=api_key,
            codec=args.codec,
            decoder=args.decoder,
            gpu_id=args.gpu_id,
            library=args.library,
        )
        teleop = None
        control_session = None
        control_sink = None
        if args.mode == "xr":
            import adamo
            from isaacteleop.oxr import OpenXRSessionHandles
            from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig

            teleop = TeleopSession(
                TeleopSessionConfig(
                    app_name="adamo-televiz-control",
                    pipeline=control_pipeline,
                    oxr_handles=OpenXRSessionHandles(*session.get_oxr_handles()),
                )
            )
            teleop.__enter__()
            control_session = adamo.connect(api_key=api_key, protocol="quic", mtls=True)
            control_sink = DeviceSink(f"{args.robot}-isaac", control_session)
        stopping = False

        def stop(_signum=None, _frame=None):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)

        last_stats = time.monotonic()
        source.start()
        print(
            f"Televiz receiving {args.robot}/video/{args.track} "
            f"({args.width}x{args.height}, {args.stereo_layout}, {args.mode})",
            flush=True,
        )
        try:
            while not stopping and not session.should_close():
                if teleop is not None:
                    control = teleop.step()
                    for side, key in (
                        ("left", controllers.LEFT),
                        ("right", controllers.RIGHT),
                    ):
                        value = from_isaac_controller(side, control[key])
                        if value is not None:
                            control_sink.controller(value)
                frame = source.latest()
                if frame is not None:
                    left, right = split_views(frame.image, args.stereo_layout)
                    if right is None:
                        layer.submit(left)
                    else:
                        layer.submit(left, right)
                if args.mode == "xr":
                    update_xr_placement(session, layer, args.distance, plane_size)
                session.render()
                if time.monotonic() - last_stats >= 2.0:
                    stats = source.stats()
                    print(
                        f"decoded={stats.frames_decoded} dropped={stats.frames_dropped} "
                        f"fec={stats.rlnc_recovered}",
                        flush=True,
                    )
                    last_stats = time.monotonic()
                if frame is None and args.mode == "window":
                    time.sleep(0.001)
        finally:
            source.stop()
            if teleop is not None:
                teleop.__exit__(None, None, None)
            if control_session is not None:
                control_session.close()
            session.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
