"""RustMedia: Rust decoding engine for pipeline.

Public API mirrors the legacy Python helpers so pipeline code can switch
backends without changing call sites.
"""

from __future__ import annotations

from ._rustmedia import __version__, sample_positions  # re-exported
from ._rustmedia import PyEngine as _Engine


def _probe_wh(path: str):
    """Source (w, h) via ffprobe, matching legacy decode._probe."""
    import json
    import subprocess

    ffp = (
        _ffmpeg_bin().replace("ffmpeg.exe", "ffprobe.exe").replace("ffmpeg", "ffprobe")
    )
    try:
        out = subprocess.run(
            [
                ffp,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout
        st = json.loads(out)["streams"][0]
        return int(st["width"]), int(st["height"])
    except Exception:
        return 0, 0


_FFMPEG_BIN = "ffmpeg"


def _ffmpeg_bin() -> str:
    return _FFMPEG_BIN


def _letterbox_cv2(frame: bytes, path: str, size: int) -> bytes:
    """Identical to legacy decode._letterbox: cv2.resize(INTER_LINEAR)
    to fit size×size preserving aspect, center-pad with gray 114."""
    import cv2
    import numpy as np

    w, h = _probe_wh(path)
    if not w or not h:
        return frame
    img = np.frombuffer(frame, np.uint8).reshape(h, w, 3)
    scale = size / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.full((size, size, 3), 114, np.uint8)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(img, (nw, nh))
    return canvas.tobytes()


class Engine:
    """Thin wrapper: legacy-compatible methods over the Rust engine."""

    def __init__(self, backend: str = "auto", ffmpeg_bin: str = "ffmpeg"):
        self._e = _Engine(backend=backend, ffmpeg_bin=ffmpeg_bin)

    @staticmethod
    def version() -> str:
        return _Engine.version()

    @staticmethod
    def sample_positions(duration, fps, step, limit) -> list[int]:
        return list(sample_positions(duration, fps, step, limit))

    def probe(self, path: str) -> dict:
        return dict(self._e.probe(path))

    def decode_video(self, path, positions, hwaccel: bool = False, size=None):
        """→ (frames: list[bytes], actual_positions: list[int], status: str).

        Matches legacy decode.decode_video byte-for-byte: original-res
        RGB24 via ffmpeg select=eq(n,p); when `size` is given, letterbox each
        frame with the identical cv2.resize(INTER_LINEAR) + pad-114 the legacy
        uses (so the RustMedia path is byte-exact vs the legacy cv2 letterbox,
        not ffmpeg's bicubic+black-pad)."""
        frames, actual, status = self._e.decode_video(
            str(path), list(positions), hwaccel=hwaccel, size=None
        )
        frames = [bytes(f) for f in frames]
        if size:
            frames = [_letterbox_cv2(f, path, size) for f in frames]
        return frames, list(actual), status

    def decode_each(self, path, positions, on_frame, hwaccel=True, timeout=None) -> str:
        """Streaming decode: on_frame(position, rgb24_bytes) once per frame, in
        display order, without accumulating frames. Returns the status string;
        raises TimeoutError after `timeout` seconds."""
        return self._e.decode_each(
            str(path), list(positions), on_frame, hwaccel=hwaccel, timeout=timeout
        )

    def load_gray_frames(
        self, path, fps: float = 5.0, max_frames: int = 400, w: int = 320, h: int = 180
    ) -> bytes:
        return bytes(self._e.load_gray_frames(str(path), fps, max_frames, w, h))

    def load_gray_frames_nvdec(
        self,
        path,
        fps_num: int = 5,
        fps_den: int = 1,
        max_frames: int = 400,
        w: int = 320,
        h: int = 180,
    ) -> bytes:
        """NVDEC direct decode -> bicubic gray (GPU for default colorspace,
        CPU bt709 cascade). Byte-exact vs load_gray_frames on CFR H.264."""
        return bytes(
            self._e.load_gray_frames_nvdec(
                str(path), fps_num, fps_den, max_frames, w, h
            )
        )

    def iter_mobile_frames(
        self, path, step: int = 4, max_frames: int = 2000, size: int = 224
    ) -> list[bytes]:
        return [
            bytes(f)
            for f in self._e.iter_mobile_frames(str(path), step, max_frames, size)
        ]
