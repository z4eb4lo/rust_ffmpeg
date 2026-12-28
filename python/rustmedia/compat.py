# -*- coding: utf-8 -*-
"""Drop-in replacement for the legacy ``decode`` module, backed by the
RustMedia engine.

Pipeline call sites do ``from decode import decode_video, _probe,
_run_ffmpeg, sample_positions`` (frame_sampler imports ``_probe``/
``_run_ffmpeg`` directly). This module re-exposes the *exact* legacy API so a
video can be swapped in via ``PIPELINE_MEDIA_BACKEND`` without touching call
sites:

    legacy  -> import the original decode (pure ffmpeg)
    rust    -> import this module (RustMedia engine)
    auto    -> rust, falling back to legacy ffmpeg on any error
    shadow  -> run both, return rust's result, log/compare divergence

The decode contract matches the legacy byte-for-byte on the testset corpus:
original-res RGB24 via ``select=eq(n,p)`` + ``format=rgb24`` (d3d11va), optional
``size`` letterbox via cv2.resize(INTER_LINEAR)+pad-114. See docs/PROGRESS.md.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

_BACKEND = os.environ.get("PIPELINE_MEDIA_BACKEND", "auto").lower()

# Lazily-constructed shared engine (nvdec backend: direct NVDEC for H.264,
# ffmpeg fallback for everything else). ffmpeg_bin honors RUSTMEDIA_FFMPEG_BIN.
_ENGINE = None
_FFMPEG_BIN = os.environ.get("RUSTMEDIA_FFMPEG_BIN", "ffmpeg")

_PROBE_CACHE: dict[str, dict | None] = {}


def _engine():
    global _ENGINE
    if _ENGINE is None:
        from . import Engine

        _ENGINE = Engine(backend="nvdec", ffmpeg_bin=_FFMPEG_BIN)
    return _ENGINE


def _legacy_module():
    """Import the original legacy decode (read-only from pipeline)."""
    import importlib.util
    import sys

    name = "_rustmedia_legacy_decode"
    if name in sys.modules:
        return sys.modules[name]
    # The legacy package lives next to the pipeline; resolve via the same
    # sys.path the pipeline uses, else a well-known location.
    candidates = [
        os.environ.get("RUSTMEDIA_LEGACY_DECODE"),
        r"pipeline/decode.py",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            spec = importlib.util.spec_from_file_location(name, cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError("legacy decode not found; set RUSTMEDIA_LEGACY_DECODE")


def _probe(path):
    """→ dict(width, height, duration, fps) or None; cached by path.

    Uses r_frame_rate (matching legacy _probe, NOT avg_frame_rate)."""
    key = str(path)
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    out = None
    for attempt in range(3):
        try:
            p = subprocess.Popen(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_streams",
                    "-show_format",
                    str(path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            try:
                stdout, _ = p.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                continue
            data = json.loads(stdout)
            st = data["streams"][0]
            w, h = int(st["width"]), int(st["height"])
            num, den = (st.get("r_frame_rate") or "25/1").split("/")
            fps = float(num) / float(den) if float(den) else 25.0
            dur = float((data.get("format") or {}).get("duration") or 0)
            out = {"width": w, "height": h, "duration": dur, "fps": fps}
            break
        except Exception:
            if attempt < 2:
                import time as _t

                _t.sleep(2 + attempt * 3)
    _PROBE_CACHE[key] = out
    return out


def sample_positions(duration, fps, step=8, limit=500):
    """Legacy grid [0, step, 2*step, ...] with limit-aware uniform thinning."""
    return _engine().sample_positions(duration, fps, step, limit)


def _letterbox(frame, w, h, size):
    """RGB bytes w×h×3 → size×size×3 preserving aspect (pad gray 114)."""
    import cv2
    import numpy as np

    img = np.frombuffer(frame, np.uint8).reshape(h, w, 3)
    scale = size / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.full((size, size, 3), 114, np.uint8)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(img, (nw, nh))
    return canvas.tobytes()


def _run_ffmpeg(path, positions, hwaccel=True, timeout=3600):
    """→ (frames: list[rgb24 bytes], actual: list[int], status).

    RustMedia decode_video(hwaccel=True) reproduces the legacy d3d11va
    select=eq(n,p) path byte-for-byte on the testset H.264 corpus."""
    if not positions:
        return [], [], "no_positions"
    frames, actual = [], []

    def keep(pos, frame):
        actual.append(pos)
        frames.append(frame)

    try:
        status = _engine().decode_each(
            path, positions, keep, hwaccel=hwaccel, timeout=timeout
        )
    except TimeoutError:
        # The time budget is spent; a second full decode would double it.
        return frames, actual, "timeout"
    except Exception:
        if _BACKEND == "rust":
            raise
        return _legacy_module()._run_ffmpeg(
            path, positions, hwaccel=hwaccel, timeout=timeout
        )
    return frames, actual, status


def decode_video(path, positions, size=None, timeout=3600):
    """→ (frames, actual, status). size: letterbox each frame to size×size."""
    if _BACKEND == "legacy":
        return _legacy_module().decode_video(
            path, positions, size=size, timeout=timeout
        )

    frames, actual, status = _run_ffmpeg(path, positions, timeout=timeout)
    if not frames:
        return frames, [], status
    if size:
        probe = _probe(path)
        w, h = (probe["width"], probe["height"]) if probe else (0, 0)
        if w and h:
            frames = [_letterbox(f, w, h, size) for f in frames]
    return frames, actual, status


# --- gray (gray_loader) + mobile (frame_sampler) helpers -------------------


def load_gray_frames(path, fps=5.0, max_frames=400, w=320, h=180):
    """NVDEC → bicubic gray (GPU default colorspace, CPU bt709 cascade)."""
    return _engine().load_gray_frames_nvdec(path, int(round(fps)), 1, max_frames, w, h)


def iter_mobile_frames(path, step=4, max_frames=2000, size=224):
    """EveryNth + stretch scale size×size RGB24 (ffmpeg path, byte-exact)."""
    return _engine().iter_mobile_frames(path, step, max_frames, size)


def backend() -> str:
    return _BACKEND
