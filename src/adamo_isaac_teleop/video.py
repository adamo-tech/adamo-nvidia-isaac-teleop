"""Adamo video receiver adapter for NVIDIA Isaac Teleop's Televiz renderer.

``adamo-c`` owns transport, FEC, depacketization, codec decode, and upload into
caller-owned CUDA memory. :class:`AdamoVideoSource` exposes that reusable CUDA
buffer to Televiz through ``__cuda_array_interface__``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from pathlib import Path


class AdamoVideoError(RuntimeError):
    """An error reported by the native Adamo SDK."""


class _ReceiveOptions(ctypes.Structure):
    _fields_ = [
        ("codec", ctypes.c_char_p),
        ("decoder", ctypes.c_char_p),
        ("max_queued_frames", ctypes.c_uint32),
    ]


class _NativeFrameInfo(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("seq", ctypes.c_uint64),
        ("capture_unix_us", ctypes.c_uint64),
        ("keyframe", ctypes.c_int32),
    ]


class _ReceiverStats(ctypes.Structure):
    _fields_ = [
        ("packets", ctypes.c_uint64),
        ("frames", ctypes.c_uint64),
        ("keyframes", ctypes.c_uint64),
        ("frames_decoded", ctypes.c_uint64),
        ("frames_dropped", ctypes.c_uint64),
        ("rlnc_recovered", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class VideoFrame:
    """One GPU-resident RGBA frame ready for ``QuadLayer.submit``."""

    image: object
    seq: int
    capture_unix_us: int
    keyframe: bool


@dataclass(frozen=True)
class VideoStats:
    packets: int
    frames: int
    keyframes: int
    frames_decoded: int
    frames_dropped: int
    rlnc_recovered: int


def _library_candidates(explicit: str | os.PathLike[str] | None):
    if explicit:
        yield str(explicit)
        return
    if env_path := os.environ.get("ADAMO_LIBRARY"):
        yield env_path
    if found := ctypes.util.find_library("adamo"):
        yield found
    # Convenient development-tree locations. Installed deployments should use
    # ADAMO_LIBRARY or put libadamo on the dynamic loader's search path.
    for root in (Path.home() / "adamo-network", Path.home() / "adamo-network-2"):
        for profile in ("release", "debug"):
            base = root / f"adamo-c/build/cargo-target/{profile}"
            yield str(base / "libadamo.so")
            yield str(base / "libadamo.dylib")
            yield str(base / "adamo.dll")


def _load_library(explicit: str | os.PathLike[str] | None = None):
    errors = []
    for candidate in _library_candidates(explicit):
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")
    else:
        detail = "\n  ".join(errors) if errors else "no candidates"
        raise AdamoVideoError(
            "could not load adamo-c with video support; set ADAMO_LIBRARY to "
            f"libadamo.so\n  {detail}"
        )

    lib.adamo_last_error.argtypes = []
    lib.adamo_last_error.restype = ctypes.c_char_p
    lib.adamo_open_mtls.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.adamo_open_mtls.restype = ctypes.c_void_p
    lib.adamo_session_free.argtypes = [ctypes.c_void_p]
    lib.adamo_session_free.restype = None
    lib.adamo_video_receiver_open_configured.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_ReceiveOptions),
    ]
    lib.adamo_video_receiver_open_configured.restype = ctypes.c_void_p
    try:
        recv_cuda = lib.adamo_video_receiver_try_recv_cuda
    except AttributeError as exc:
        raise AdamoVideoError(
            "adamo-c does not provide GPU video upload; rebuild it with the current "
            "video-enabled SDK"
        ) from exc
    recv_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_NativeFrameInfo),
    ]
    recv_cuda.restype = ctypes.c_int32
    lib.adamo_video_receiver_request_keyframe.argtypes = [ctypes.c_void_p]
    lib.adamo_video_receiver_request_keyframe.restype = ctypes.c_int32
    lib.adamo_video_receiver_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ReceiverStats)]
    lib.adamo_video_receiver_stats.restype = ctypes.c_int32
    lib.adamo_video_receiver_free.argtypes = [ctypes.c_void_p]
    lib.adamo_video_receiver_free.restype = None
    return lib


class AdamoVideoSource:
    """Pull decoded Adamo frames directly into a reusable CUDA RGBA buffer."""

    def __init__(
        self,
        robot: str,
        track: str,
        width: int,
        height: int,
        *,
        api_key: str,
        codec: str | None = None,
        decoder: str | None = None,
        gpu_id: int = 0,
        library: str | os.PathLike[str] | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if not api_key:
            raise ValueError("api_key is required")
        self.robot = robot
        self.track = track
        self.width = width
        self.height = height
        self._api_key = api_key
        self._codec = codec.encode() if codec else None
        self._decoder = decoder.encode() if decoder else None
        self._gpu_id = gpu_id
        self._lib = _load_library(library)
        self._session = None
        self._receiver = None
        self._image = None

    def _error(self, fallback: str) -> AdamoVideoError:
        raw = self._lib.adamo_last_error()
        message = raw.decode("utf-8", "replace") if raw else fallback
        return AdamoVideoError(message)

    def start(self) -> None:
        if self._receiver:
            return
        # adamo_protocol_t::QUIC = 1
        self._session = self._lib.adamo_open_mtls(self._api_key.encode(), 1)
        if not self._session:
            raise self._error("adamo_open_mtls failed")
        opts = _ReceiveOptions(self._codec, self._decoder, 1)
        self._receiver = self._lib.adamo_video_receiver_open_configured(
            self._session, self.robot.encode(), self.track.encode(), ctypes.byref(opts)
        )
        if not self._receiver:
            self._lib.adamo_session_free(self._session)
            self._session = None
            raise self._error("adamo_video_receiver_open_configured failed")
        try:
            import cupy as cp

            with cp.cuda.Device(self._gpu_id):
                self._image = cp.empty((self.height, self.width, 4), dtype=cp.uint8)
        except Exception:
            self.stop()
            raise

    def latest(self) -> VideoFrame | None:
        if not self._receiver:
            raise RuntimeError("AdamoVideoSource is not started")

        import cupy as cp

        info = _NativeFrameInfo()
        with cp.cuda.Device(self._gpu_id):
            result = self._lib.adamo_video_receiver_try_recv_cuda(
                self._receiver,
                ctypes.c_void_p(self._image.data.ptr),
                self._image.nbytes,
                self._image.strides[0],
                self.width,
                self.height,
                ctypes.byref(info),
            )
        if result == 0:
            return None
        if result < 0:
            raise self._error("CUDA video receive failed")
        return VideoFrame(
            image=self._image,
            seq=int(info.seq),
            capture_unix_us=int(info.capture_unix_us),
            keyframe=bool(info.keyframe),
        )

    def request_keyframe(self) -> None:
        if not self._receiver:
            raise RuntimeError("AdamoVideoSource is not started")
        if self._lib.adamo_video_receiver_request_keyframe(self._receiver) != 0:
            raise self._error("keyframe request failed")

    def stats(self) -> VideoStats:
        if not self._receiver:
            raise RuntimeError("AdamoVideoSource is not started")
        native = _ReceiverStats()
        if self._lib.adamo_video_receiver_stats(self._receiver, ctypes.byref(native)) != 0:
            raise self._error("video stats failed")
        return VideoStats(*(int(getattr(native, name)) for name, _ in native._fields_))

    def stop(self) -> None:
        self._image = None
        if self._receiver:
            self._lib.adamo_video_receiver_free(self._receiver)
            self._receiver = None
        if self._session:
            self._lib.adamo_session_free(self._session)
            self._session = None

    def __enter__(self) -> AdamoVideoSource:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
