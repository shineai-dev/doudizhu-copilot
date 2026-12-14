from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from doudizhu_copilot.capture.scrcpy import (
    CaptureError,
    ScrcpyCapture,
    ScrcpyConnectionConfig,
)
from doudizhu_copilot.capture.video_file import VideoFileCapture


def _make_sample_video(path: Path, frames: int = 10, size=(320, 180), fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((size[1], size[0], 3), i * 20, dtype=np.uint8)
        writer.write(img)
    writer.release()


def test_video_file_capture_reads_and_normalizes_frames(tmp_path: Path):
    video_path = tmp_path / "tiny.mp4"
    _make_sample_video(video_path, frames=10, size=(320, 180), fps=10.0)

    cap = VideoFileCapture(video_path, target_size=(1280, 720), sample_fps=5.0, realtime=False)
    cap.start()
    frames = []
    while True:
        frame = cap.get_frame()
        if frame is None:
            break
        frames.append(frame)
    cap.stop()

    assert len(frames) >= 4
    assert frames[0].image.shape == (720, 1280, 3)
    assert frames[0].source_size == (320, 180)
    assert all(frames[i].timestamp <= frames[i + 1].timestamp for i in range(len(frames) - 1))


def test_video_file_capture_frame_at_real_sample_if_present():
    sample = Path("samples/d30137300ed2b0edb02ae25a842ba094.mp4")
    if not sample.exists():
        pytest.skip("No local sample video present")
    cap = VideoFileCapture(sample, target_size=(1280, 720), sample_fps=5.0, realtime=False)
    cap.start()
    frame = cap.frame_at(25.0)
    cap.stop()
    assert frame is not None
    assert frame.image.shape == (720, 1280, 3)


def test_scrcpy_capture_missing_binary_raises_clear_error():
    cfg = ScrcpyConnectionConfig(mode="usb")
    cap = ScrcpyCapture(cfg)
    with patch("shutil.which", return_value=None):
        with pytest.raises(CaptureError, match="scrcpy"):
            cap.start()


def test_scrcpy_capture_wifi_mode_runs_adb_connect_and_resizes_frame():
    cfg = ScrcpyConnectionConfig(
        mode="wifi",
        wifi_address="192.168.1.5:5555",
        target_size=(1280, 720),
    )
    cap = ScrcpyCapture(cfg)

    fake_bgra = np.zeros((540, 960, 4), dtype=np.uint8)
    fake_bgra[:, :, 1] = 180  # green channel

    mock_sct = MagicMock()
    mock_sct.grab.return_value = fake_bgra
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    with (
        patch("shutil.which", side_effect=lambda name: f"C:/tools/{name}.exe"),
        patch("subprocess.run") as mock_run,
        patch("subprocess.Popen", return_value=mock_proc),
        patch.object(ScrcpyCapture, "_find_window_rect", return_value=(100, 100, 960, 540)),
        patch("mss.mss", return_value=mock_sct),
    ):
        mock_run.return_value = MagicMock(returncode=0, stdout="connected to 192.168.1.5:5555", stderr="")
        cap.start()
        frame = cap.get_frame()
        cap.stop()

    assert any("192.168.1.5:5555" in " ".join(c.args[0]) for c in mock_run.call_args_list)
    assert frame is not None
    assert frame.image.shape == (720, 1280, 3)
    assert frame.source_size == (960, 540)
    assert int(frame.image[10, 10, 1]) == 180


def test_scrcpy_capture_window_closed_returns_none_cleanly():
    cfg = ScrcpyConnectionConfig(mode="usb", target_size=(1280, 720))
    cap = ScrcpyCapture(cfg)
    mock_sct = MagicMock()
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    with (
        patch("shutil.which", side_effect=lambda name: f"C:/tools/{name}.exe"),
        patch("subprocess.Popen", return_value=mock_proc),
        patch.object(ScrcpyCapture, "_find_window_rect", side_effect=[(0, 0, 960, 540), None]),
        patch("mss.mss", return_value=mock_sct),
    ):
        cap.start()
        frame = cap.get_frame()
        cap.stop()

    assert frame is None


def test_scrcpy_adb_failed_to_connect_and_screenshot_error_handled():
    import mss.exception

    cfg = ScrcpyConnectionConfig(mode="wifi", wifi_address="192.168.1.9:5555")
    cap = ScrcpyCapture(cfg)
    with (
        patch("shutil.which", side_effect=lambda name: f"C:/tools/{name}.exe"),
        patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="failed to connect to 192.168.1.9:5555", stderr="")),
    ):
        with pytest.raises(CaptureError, match="Failed to connect"):
            cap.start()

    cap2 = ScrcpyCapture(ScrcpyConnectionConfig(mode="usb", attach_existing=True))
    mock_sct = MagicMock()
    mock_sct.grab.side_effect = mss.exception.ScreenShotError("window gone")
    with (
        patch("mss.mss", return_value=mock_sct),
        patch.object(ScrcpyCapture, "_find_window_rect", return_value=(0, 0, 800, 600)),
    ):
        cap2.start()
        assert cap2.get_frame() is None
        cap2.stop()
