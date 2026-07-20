"""Unit tests for the adamo-c decoded-video adapter."""

from __future__ import annotations

import sys
import types

from adamo_isaac_teleop import video


class _FakeDevice:
    def __init__(self, _device_id):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class _FakeImage:
    def __init__(self):
        self.data = types.SimpleNamespace(ptr=0x1000)
        self.nbytes = 8
        self.strides = (8, 4, 1)


class _FakeLibrary:
    def adamo_last_error(self):
        return None

    def adamo_video_receiver_try_recv_cuda(
        self, _receiver, device, capacity, pitch, width, height, out_info
    ):
        assert device.value == 0x1000
        assert capacity == 8
        assert pitch == 8
        assert width == 2
        assert height == 1
        info = out_info._obj
        info.width = 2
        info.height = 1
        info.seq = 2
        info.capture_unix_us = 1236
        info.keyframe = 1
        return 1


def test_latest_uploads_into_cuda_buffer(monkeypatch):
    fake_cupy = types.SimpleNamespace(cuda=types.SimpleNamespace(Device=_FakeDevice))
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    source = object.__new__(video.AdamoVideoSource)
    source.width = 2
    source.height = 1
    source._gpu_id = 0
    source._receiver = object()
    source._lib = _FakeLibrary()
    source._image = _FakeImage()

    frame = source.latest()

    assert frame is not None
    assert frame.seq == 2
    assert frame.capture_unix_us == 1236
    assert frame.keyframe is True


def test_constructor_rejects_invalid_dimensions():
    try:
        video.AdamoVideoSource("robot", "main", 0, 1080, api_key="key")
    except ValueError as exc:
        assert "width and height" in str(exc)
    else:
        raise AssertionError("invalid dimensions were accepted")
