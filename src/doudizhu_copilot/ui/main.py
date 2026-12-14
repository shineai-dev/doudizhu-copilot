from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from doudizhu_copilot.capture.scrcpy import ScrcpyCapture, ScrcpyConnectionConfig
from doudizhu_copilot.capture.video_file import VideoFileCapture
from doudizhu_copilot.pipeline import CopilotPipeline
from doudizhu_copilot.recognition.layout import LayoutConfig
from doudizhu_copilot.recognition.opencv_template import OpenCVTemplateRecognizer
from doudizhu_copilot.state.tracker import GameStateTracker
from doudizhu_copilot.strategy.douzero_strategy import DouZeroStrategy
from doudizhu_copilot.tools.adb_screenshots import (
    list_recent_phone_screenshots,
    pull_phone_screenshots,
)
from doudizhu_copilot.tools.auto_calibrate import auto_calibrate_from_images
from doudizhu_copilot.ui.overlay import PySide6OverlayWindow, QtObserverBridge


def _show_phone_screenshot_picker(parent, remote_paths: list[str]) -> list[str]:
    dlg = QDialog(parent)
    dlg.setWindowTitle("选择手机最近截图（可多选，无需区分类型）")
    dlg.setMinimumWidth(460)
    layout = QVBoxLayout(dlg)
    layout.addWidget(QLabel("勾选 3~5 张对局截图（叫地主 / 加倍 / 出牌等），程序会自动识别分类："))

    list_widget = QListWidget()
    for path in remote_paths:
        item = QListWidgetItem(Path(path).name)
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked)
        list_widget.addItem(item)
    layout.addWidget(list_widget)

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    layout.addWidget(buttons)

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return []
    selected: list[str] = []
    for i in range(list_widget.count()):
        item = list_widget.item(i)
        if item.checkState() == Qt.CheckState.Checked:
            selected.append(str(item.data(Qt.ItemDataRole.UserRole)))
    return selected


def run_copilot(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch doudizhu-copilot overlay")
    parser.add_argument("--layout", type=str, default="config/layout.json")
    parser.add_argument("--templates", type=str, default="config/templates")
    parser.add_argument("--weights", type=str, default="weights/douzero")
    args = parser.parse_args(argv)

    layout_path = Path(args.layout)
    layout_holder: dict[str, LayoutConfig] = {
        "layout": LayoutConfig.load(layout_path) if layout_path.exists() else LayoutConfig.default_happy_doudizhu()
    }

    app = QApplication(sys.argv)
    pipeline_holder: dict[str, CopilotPipeline | None] = {"pipeline": None}

    def _stop() -> None:
        p = pipeline_holder["pipeline"]
        if p is not None:
            p.stop()
            pipeline_holder["pipeline"] = None

    def _reset() -> None:
        p = pipeline_holder["pipeline"]
        if p is not None:
            p.reset_round()

    def _pick_phone_shots(mode: str, target: str, dest_dir: Path) -> list[Path]:
        serial = target if (mode == "wifi" and target) else None
        remote_paths = list_recent_phone_screenshots(device_serial=serial, limit=12)
        if not remote_paths:
            raise RuntimeError("手机截图目录中未找到图片，请先在游戏内截几张图")
        chosen = _show_phone_screenshot_picker(window, remote_paths)
        if not chosen:
            return []
        return pull_phone_screenshots(chosen, dest_dir=dest_dir, device_serial=serial)

    def _run_auto_calibrate(shots_dir: Path) -> str:
        images = sorted(
            p for p in shots_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        report = auto_calibrate_from_images(
            image_paths=images,
            output_layout=layout_path,
            output_templates=args.templates,
        )
        new_layout = LayoutConfig.load(layout_path)
        layout_holder["layout"] = new_layout
        window._layout_config = new_layout
        return report.summary_text()

    def _start(mode: str, target: str) -> bool:
        _stop()
        cur_layout = layout_holder["layout"]
        if mode == "video":
            if not target:
                window.error_signal.emit("请先选择一个本地 MP4 录屏文件")
                return False
            capture = VideoFileCapture(target, target_size=cur_layout.reference_size, realtime=True)
        elif mode == "wifi":
            if not target:
                window.error_signal.emit("请先输入手机 WiFi IP 地址（例如 192.168.1.5:5555）")
                return False
            capture = ScrcpyCapture(
                ScrcpyConnectionConfig(mode="wifi", wifi_address=target, target_size=cur_layout.reference_size)
            )
        else:
            capture = ScrcpyCapture(ScrcpyConnectionConfig(mode="usb", target_size=cur_layout.reference_size))

        recognizer = OpenCVTemplateRecognizer(layout=cur_layout, templates_dir=args.templates)
        tracker = GameStateTracker(debounce_frames=2)
        strategy = DouZeroStrategy(weights_dir=args.weights, top_k=3, device="cpu")
        pipeline = CopilotPipeline(
            capture=capture,
            recognizer=recognizer,
            tracker=tracker,
            strategy=strategy,
            observer=bridge,
        )
        pipeline_holder["pipeline"] = pipeline
        window.status_msg_label.setText(f"运行中 ({mode})")
        window.status_msg_label.setStyleSheet("color: #0a7d32;")
        pipeline.start_background()
        return True

    window = PySide6OverlayWindow(
        on_start=_start,
        on_stop=_stop,
        on_reset=_reset,
        on_pick_phone_shots=_pick_phone_shots,
        on_run_auto_calibrate=_run_auto_calibrate,
        layout_config=layout_holder["layout"],
    )
    bridge = QtObserverBridge(window)
    window.show()
    exit_code = app.exec()
    _stop()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_copilot())
