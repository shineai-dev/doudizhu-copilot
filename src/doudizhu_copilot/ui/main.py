from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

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

    def _create_preview_capture(mode: str, target: str):
        cur_layout = layout_holder["layout"]
        if mode == "wifi":
            if not target:
                raise RuntimeError("请先填写手机 WiFi IP:端口")
            return ScrcpyCapture(
                ScrcpyConnectionConfig(mode="wifi", wifi_address=target, target_size=cur_layout.reference_size)
            )
        if mode == "usb":
            return ScrcpyCapture(ScrcpyConnectionConfig(mode="usb", target_size=cur_layout.reference_size))
        return None

    def _fetch_phone_previews(mode: str, target: str, cache_dir: Path) -> list[Path]:
        serial = target if (mode == "wifi" and target) else None
        remote_paths = list_recent_phone_screenshots(device_serial=serial, limit=8)
        if not remote_paths:
            return []
        return pull_phone_screenshots(remote_paths, dest_dir=cache_dir, device_serial=serial)

    def _run_auto_calibrate(selected_images: list[Path]) -> str:
        report = auto_calibrate_from_images(
            image_paths=selected_images,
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
                window.error_signal.emit("请先从下拉框选择或输入本地 MP4 录屏路径")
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
        on_create_preview_capture=_create_preview_capture,
        on_fetch_phone_previews=_fetch_phone_previews,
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
