from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from doudizhu_copilot.models import Frame, GamePhase, Seat
from doudizhu_copilot.recognition.layout import LayoutConfig
from doudizhu_copilot.recognition.opencv_template import OpenCVTemplateRecognizer
from doudizhu_copilot.tools.adb_screenshots import (
    list_recent_phone_screenshots,
    pull_phone_screenshots,
)
from doudizhu_copilot.tools.auto_calibrate import (
    DEFAULT_BASELINE_DIR,
    auto_calibrate_from_images,
)


def test_list_and_pull_phone_screenshots_via_adb(tmp_path: Path):
    fake_connect = MagicMock(returncode=0, stdout="connected to 10.200.1.231:39013", stderr="")
    fake_ls = MagicMock(
        returncode=0,
        stdout="/sdcard/DCIM/Screenshots/shot2.jpg\n/sdcard/DCIM/Screenshots/shot1.jpg\n",
        stderr="",
    )
    fake_pull = MagicMock(returncode=0, stdout="1 file pulled", stderr="")

    with (
        patch("doudizhu_copilot.tools.adb_screenshots._resolve_adb", return_value="adb.exe"),
        patch("subprocess.run", side_effect=[fake_connect, fake_ls, fake_pull, fake_pull]),
    ):
        listed = list_recent_phone_screenshots(device_serial="10.200.1.231:39013", limit=5)
        assert listed == [
            "/sdcard/DCIM/Screenshots/shot2.jpg",
            "/sdcard/DCIM/Screenshots/shot1.jpg",
        ]
        pulled = pull_phone_screenshots(listed, tmp_path, device_serial="10.200.1.231:39013")
        assert [p.name for p in pulled] == ["shot2.jpg", "shot1.jpg"]


def test_auto_calibrate_classifies_and_extracts_without_labels(tmp_path: Path):
    # Use synthetic scaled screenshots derived from baseline templates (simulating another phone ratio)
    baseline = DEFAULT_BASELINE_DIR
    assert (baseline / "hand").exists() and (baseline / "icons").exists()

    def _scaled(path: Path, sx: float, sy: float) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return cv2.resize(img, (max(8, int(round(img.shape[1] * sx))), max(8, int(round(img.shape[0] * sy)))))

    # Simulate a phone where cards/icons are 0.85x wide and 0.90x tall, shifted slightly
    sx, sy = 0.85, 0.90
    shot_bid = np.full((720, 1280, 3), (120, 80, 50), dtype=np.uint8)
    bid_btn = _scaled(baseline / "icons" / "btn_bid.png", sx, sy)
    shot_bid[360 : 360 + bid_btn.shape[0], 480 : 480 + bid_btn.shape[1]] = bid_btn
    card_A = _scaled(baseline / "hand" / "A_red.png", sx, sy)
    card_K = _scaled(baseline / "hand" / "K_black.png", sx, sy)
    shot_bid[480 : 480 + card_A.shape[0], 300 : 300 + card_A.shape[1]] = card_A
    shot_bid[480 : 480 + card_K.shape[0], 350 : 350 + card_K.shape[1]] = card_K

    shot_play = np.full((720, 1280, 3), (120, 80, 50), dtype=np.uint8)
    play_btn = _scaled(baseline / "icons" / "btn_play.png", sx, sy)
    pass_btn = _scaled(baseline / "icons" / "pass.png", sx, sy)
    ll_badge = _scaled(baseline / "icons" / "landlord.png", sx, sy)
    shot_play[350 : 350 + play_btn.shape[0], 700 : 700 + play_btn.shape[1]] = play_btn
    shot_play[210 : 210 + pass_btn.shape[0], 960 : 960 + pass_btn.shape[1]] = pass_btn
    shot_play[200 : 200 + ll_badge.shape[0], 1120 : 1120 + ll_badge.shape[1]] = ll_badge
    shot_play[480 : 480 + card_A.shape[0], 300 : 300 + card_A.shape[1]] = card_A

    p1 = tmp_path / "img_001.png"
    p2 = tmp_path / "img_002.png"
    cv2.imwrite(str(p1), shot_bid)
    cv2.imwrite(str(p2), shot_play)

    out_layout = tmp_path / "out_layout.json"
    out_tpls = tmp_path / "out_templates"

    report = auto_calibrate_from_images(
        image_paths=[p1, p2],
        output_layout=out_layout,
        output_templates=out_tpls,
        baseline_dir=baseline,
    )

    assert out_layout.exists()
    assert "btn_bid" in report.extracted_icons
    assert "btn_play" in report.extracted_icons
    assert "pass" in report.extracted_icons
    assert "landlord" in report.extracted_icons
    assert "A" in report.extracted_hand_ranks
    assert "K" in report.extracted_hand_ranks

    # Verify generated layout + templates recognize the simulated phone's play screenshot!
    layout = LayoutConfig.load(out_layout)
    rec = OpenCVTemplateRecognizer(layout=layout, templates_dir=out_tpls)
    obs = rec.recognize(Frame(image=shot_play, timestamp=0.0, source_size=(1280, 720)))
    assert obs.active_seat == Seat.SELF
    assert obs.pass_flags[Seat.RIGHT] is True
    assert obs.landlord_seat == Seat.RIGHT
    assert obs.ui_phase_hint == GamePhase.PLAYING


def test_overlay_adapt_button_state_and_calibration_dialog_subset_preview(tmp_path: Path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from doudizhu_copilot.ui.calibration_dialog import CalibrationDialog
    from doudizhu_copilot.ui.overlay import PySide6OverlayWindow

    app = QApplication.instance() or QApplication([])
    shots_dir = tmp_path / "shots"
    win = PySide6OverlayWindow(history_path=tmp_path / "hist.json", shots_dir=shots_dir)

    # Main window has no standalone browse_btn; adapt_btn enabled for USB/WiFi, disabled for video
    assert not hasattr(win, "browse_btn")
    win.source_combo.setCurrentIndex(0)  # USB
    assert win.adapt_btn.isEnabled() is True
    win.source_combo.setCurrentIndex(1)  # WiFi
    assert win.adapt_btn.isEnabled() is True
    win.source_combo.setCurrentIndex(2)  # Local MP4
    assert win.adapt_btn.isEnabled() is False
    assert "浏览选择本地文件" in win.source_input.itemText(0)
    win.close()

    # CalibrationDialog: take F9 snapshot, show preview thumbnail, allow subset selection
    frame = Frame(image=np.full((720, 1280, 3), 88, dtype=np.uint8), timestamp=1.0, source_size=(1280, 720))
    chosen_received: list[Path] = []

    def _fake_cal(paths: list[Path]) -> str:
        chosen_received.extend(paths)
        return "ok"

    # Pre-create 2 shots + snap 1 more via F9 handler
    shots_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(shots_dir / "a.png"), frame.image)
    cv2.imwrite(str(shots_dir / "b.png"), frame.image)

    dlg = CalibrationDialog(
        mode="wifi",
        target="10.200.1.231:39013",
        shots_dir=shots_dir,
        get_latest_frame=lambda: frame,
        fetch_phone_previews=None,
        run_auto_calibrate=_fake_cal,
    )
    dlg._handle_snapshot()
    assert dlg.list_widget.count() == 3
    assert not dlg.preview_label.pixmap().isNull()

    # Uncheck first item -> only 2 items remain selected
    dlg.list_widget.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert len(dlg.selected_paths()) == 2
    dlg.close()
    app.processEvents()


def test_calibration_dialog_auto_opens_and_closes_preview_capture(tmp_path: Path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from doudizhu_copilot.interfaces import CaptureSource
    from doudizhu_copilot.ui.calibration_dialog import CalibrationDialog

    class _FakePreview(CaptureSource):
        def __init__(self):
            self.started = False
            self.stopped = False

        def start(self) -> None:
            self.started = True

        def get_frame(self) -> Frame | None:
            return Frame(image=np.full((720, 1280, 3), 66, dtype=np.uint8), timestamp=1.0, source_size=(1280, 720))

        def stop(self) -> None:
            self.stopped = True

    app = QApplication.instance() or QApplication([])
    fake_cap = _FakePreview()
    dlg = CalibrationDialog(
        mode="wifi",
        target="10.200.1.231:39013",
        shots_dir=tmp_path / "shots",
        get_latest_frame=lambda: None,
        create_preview_capture=lambda m, t: fake_cap,
    )
    assert fake_cap.started is True
    dlg._handle_snapshot()
    assert dlg.list_widget.count() == 1
    dlg.done(0)
    assert fake_cap.stopped is True
    app.processEvents()
