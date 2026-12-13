from __future__ import annotations

from pathlib import Path
import time

import cv2

from doudizhu_copilot.interfaces import CaptureSource
from doudizhu_copilot.models import Frame


class VideoFileCapture(CaptureSource):
    """Offline MP4 capture source for development, calibration, and replay testing."""

    def __init__(
        self,
        video_path: str | Path,
        target_size: tuple[int, int] = (1280, 720),
        sample_fps: float = 5.0,
        realtime: bool = False,
    ) -> None:
        self.video_path = Path(video_path)
        self.target_size = target_size
        self.sample_fps = max(0.5, float(sample_fps))
        self.realtime = realtime
        self._cap: cv2.VideoCapture | None = None
        self._native_fps: float = 30.0
        self._frame_step: int = 1
        self._next_frame_idx: int = 0
        self._last_emit_wall: float = 0.0

    def start(self) -> None:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.video_path}")
        self._cap = cap
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        self._native_fps = native_fps if native_fps and native_fps > 0 else 30.0
        self._frame_step = max(1, int(round(self._native_fps / self.sample_fps)))
        self._next_frame_idx = 0
        self._last_emit_wall = 0.0

    def _normalize(self, bgr) -> Frame:
        h, w = bgr.shape[:2]
        tw, th = self.target_size
        if (w, h) != (tw, th):
            interp = cv2.INTER_AREA if w > tw else cv2.INTER_LINEAR
            resized = cv2.resize(bgr, (tw, th), interpolation=interp)
        else:
            resized = bgr
        ts = self._next_frame_idx / self._native_fps
        return Frame(image=resized, timestamp=ts, source_size=(w, h))

    def get_frame(self) -> Frame | None:
        if self._cap is None:
            return None
        if self.realtime and self._last_emit_wall > 0:
            wait = (1.0 / self.sample_fps) - (time.monotonic() - self._last_emit_wall)
            if wait > 0:
                time.sleep(wait)

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._next_frame_idx)
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        frame = self._normalize(bgr)
        self._next_frame_idx += self._frame_step
        self._last_emit_wall = time.monotonic()
        return frame

    def seek_seconds(self, sec: float) -> None:
        self._next_frame_idx = max(0, int(round(sec * self._native_fps)))

    def frame_at(self, sec: float) -> Frame | None:
        if self._cap is None:
            return None
        self.seek_seconds(sec)
        return self.get_frame()

    @property
    def duration_seconds(self) -> float:
        if self._cap is None:
            return 0.0
        total = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return float(total / self._native_fps) if self._native_fps > 0 else 0.0

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
