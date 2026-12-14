from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
import json
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from doudizhu_copilot.interfaces import AssistantObserver
from doudizhu_copilot.models import (
    RANK_DESC_ORDER,
    BidAdvice,
    Frame,
    FrameObservation,
    GamePhase,
    GameState,
    MoveRecommendation,
    Rank,
    Seat,
)
from doudizhu_copilot.recognition.layout import LayoutConfig
from doudizhu_copilot.tools.calibrate import draw_debug_overlay


def format_cards(cards: Sequence[Rank]) -> str:
    if not cards:
        return "不出 (PASS)"
    labels = {Rank.RED_JOKER: "大王", Rank.BLACK_JOKER: "小王"}
    return "-".join(labels.get(c, c.value) for c in cards)


class ConnectionHistoryStore:
    """Persists recent connection targets and last selected mode for quick reconnect."""

    def __init__(self, path: str | Path = "config/history.json", max_items: int = 10) -> None:
        self.path = Path(path)
        self.max_items = max(1, int(max_items))

    def load(self) -> tuple[str, list[str]]:
        if not self.path.exists():
            return "usb", []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            mode = str(data.get("last_mode", "usb"))
            if mode not in ("usb", "wifi", "video"):
                mode = "usb"
            items = [str(x) for x in data.get("targets", []) if str(x).strip()]
            return mode, items[: self.max_items]
        except Exception:
            return "usb", []

    def record(self, mode: str, target: str) -> list[str]:
        _, existing = self.load()
        cleaned = target.strip()
        if cleaned:
            existing = [cleaned] + [x for x in existing if x != cleaned]
            existing = existing[: self.max_items]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"last_mode": mode, "targets": existing}
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return existing


class PySide6OverlayWindow(QWidget):
    """Always-on-top compact side panel showing card counter, seat status, and AI advice."""

    state_signal = Signal(object, object, object, object, object)
    error_signal = Signal(str)
    stopped_signal = Signal()

    def __init__(
        self,
        on_start: Callable[[str, str], bool | None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_reset: Callable[[], None] | None = None,
        on_pick_phone_shots: Callable[[str, str, Path], list[Path]] | None = None,
        on_run_auto_calibrate: Callable[[Path], str] | None = None,
        layout_config: LayoutConfig | None = None,
        history_path: str | Path = "config/history.json",
        shots_dir: str | Path = "config/calibration_shots",
    ) -> None:
        super().__init__()
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_reset = on_reset
        self._on_pick_phone_shots = on_pick_phone_shots
        self._on_run_auto_calibrate = on_run_auto_calibrate
        self._layout_config = layout_config or LayoutConfig.default_happy_doudizhu()
        self._history_store = ConnectionHistoryStore(history_path)
        self._shots_dir = Path(shots_dir)
        self._latest_frame: Frame | None = None

        self.setWindowTitle("doudizhu-copilot")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setMinimumWidth(420)
        self.move(1000, 40)

        root = QVBoxLayout(self)

        # 1. Source & Controls
        ctrl_box = QGroupBox("连接与控制")
        ctrl_layout = QVBoxLayout(ctrl_box)
        row1 = QHBoxLayout()
        self.source_combo = QComboBox()
        self.source_combo.addItems(["USB 投屏 (scrcpy)", "WiFi 投屏 (ADB)", "本地录屏 (MP4)"])
        self.source_input = QComboBox()
        self.source_input.setEditable(True)
        self.source_input.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.source_input.lineEdit().setPlaceholderText("WiFi IP:端口 或 MP4 路径（可下拉选历史）")
        self.source_input.setMinimumWidth(190)
        self.browse_btn = QPushButton("选择文件")
        self.browse_btn.clicked.connect(self._browse_video)
        row1.addWidget(self.source_combo)
        row1.addWidget(self.source_input, 1)
        row1.addWidget(self.browse_btn)

        row2 = QHBoxLayout()
        self.start_btn = QPushButton("开始分析")
        self.stop_btn = QPushButton("停止")
        self.reset_btn = QPushButton("新局重置")
        self.debug_checkbox = QCheckBox("调试视图")
        self.start_btn.clicked.connect(self._handle_start)
        self.stop_btn.clicked.connect(self._handle_stop)
        self.reset_btn.clicked.connect(self._handle_reset)
        row2.addWidget(self.start_btn)
        row2.addWidget(self.stop_btn)
        row2.addWidget(self.reset_btn)
        row2.addWidget(self.debug_checkbox)

        ctrl_layout.addLayout(row1)
        ctrl_layout.addLayout(row2)

        row3 = QHBoxLayout()
        self.pull_shots_btn = QPushButton("手机选图(ADB)")
        self.snap_btn = QPushButton("截一帧 (F9)")
        self.adapt_btn = QPushButton("一键适配")
        self.pull_shots_btn.clicked.connect(self._handle_pull_phone_shots)
        self.snap_btn.clicked.connect(self._handle_snapshot)
        self.adapt_btn.clicked.connect(self._handle_auto_calibrate)
        row3.addWidget(self.pull_shots_btn)
        row3.addWidget(self.snap_btn)
        row3.addWidget(self.adapt_btn)
        ctrl_layout.addLayout(row3)

        self._snap_shortcut = QShortcut(QKeySequence("F9"), self)
        self._snap_shortcut.activated.connect(self._handle_snapshot)
        root.addWidget(ctrl_box)

        # Restore saved connection history
        self._load_history()
        self.set_running(False)

        # 2. Card Counter Grid
        counter_box = QGroupBox("记牌器（未知剩余牌）")
        grid = QGridLayout(counter_box)
        self.counter_labels: dict[Rank, QLabel] = {}
        display_names = {Rank.RED_JOKER: "大王", Rank.BLACK_JOKER: "小王"}
        for idx, rank in enumerate(RANK_DESC_ORDER):
            name_lbl = QLabel(display_names.get(rank, rank.value))
            name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name_lbl.setStyleSheet("font-weight: bold;")
            val_lbl = QLabel("1" if rank in (Rank.RED_JOKER, Rank.BLACK_JOKER) else "4")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(name_lbl, 0, idx)
            grid.addWidget(val_lbl, 1, idx)
            self.counter_labels[rank] = val_lbl
        root.addWidget(counter_box)

        # 3. Seat & Phase Status
        status_box = QGroupBox("局势状态")
        status_layout = QVBoxLayout(status_box)
        self.seat_status_label = QLabel("阶段: IDLE | 上家: -- | 下家: -- | 底牌: --")
        status_layout.addWidget(self.seat_status_label)
        root.addWidget(status_box)

        # 4. AI Recommendation
        ai_box = QGroupBox("AI 最佳打法建议")
        ai_layout = QVBoxLayout(ai_box)
        self.win_rate_label = QLabel("预估胜率: --")
        self.best_move_label = QLabel("▶ 推荐: 等待轮到己方出牌...")
        self.best_move_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #0a7d32;")
        self.alternatives_label = QLabel("备选: --")
        self.bid_label = QLabel("叫地主参考: --")
        ai_layout.addWidget(self.win_rate_label)
        ai_layout.addWidget(self.best_move_label)
        ai_layout.addWidget(self.alternatives_label)
        ai_layout.addWidget(self.bid_label)
        root.addWidget(ai_box)

        # 5. Play History (for live tracking & debugging)
        history_box = QGroupBox("出牌历史（本局记录）")
        history_layout = QVBoxLayout(history_box)
        self.history_view = QPlainTextEdit()
        self.history_view.setReadOnly(True)
        self.history_view.setMaximumHeight(140)
        self.history_view.setPlaceholderText("暂无出牌记录...")
        history_layout.addWidget(self.history_view)
        root.addWidget(history_box)

        # 6. Optional Debug Preview & Status Message
        self.debug_preview = QLabel()
        self.debug_preview.setVisible(False)
        self.debug_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.debug_checkbox.toggled.connect(self.debug_preview.setVisible)
        root.addWidget(self.debug_preview)

        self.status_msg_label = QLabel("就绪")
        self.status_msg_label.setStyleSheet("color: #666;")
        root.addWidget(self.status_msg_label)

        self.state_signal.connect(self.apply_state_update)
        self.error_signal.connect(self._show_error)
        self.stopped_signal.connect(self._on_pipeline_stopped)

    def _load_history(self) -> None:
        mode, items = self._history_store.load()
        mode_idx = {"usb": 0, "wifi": 1, "video": 2}.get(mode, 0)
        self.source_combo.setCurrentIndex(mode_idx)
        self.source_input.clear()
        self.source_input.addItems(items)
        if items:
            self.source_input.setCurrentIndex(0)
        else:
            self.source_input.setCurrentText("")

    def _refresh_history_items(self, items: list[str], current_text: str) -> None:
        self.source_input.blockSignals(True)
        self.source_input.clear()
        self.source_input.addItems(items)
        self.source_input.setCurrentText(current_text)
        self.source_input.blockSignals(False)

    def set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.source_combo.setEnabled(not running)
        self.source_input.setEnabled(not running)
        self.browse_btn.setEnabled(not running)

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择对局录屏", "samples", "Video Files (*.mp4 *.mov *.avi)")
        if path:
            self.source_combo.setCurrentIndex(2)
            self.source_input.setCurrentText(path)

    def _handle_start(self) -> None:
        idx = self.source_combo.currentIndex()
        mode = ("usb", "wifi", "video")[idx]
        target = self.source_input.currentText().strip()
        if self._on_start:
            started = self._on_start(mode, target)
            if started is False:
                self.set_running(False)
                return
        items = self._history_store.record(mode, target)
        self._refresh_history_items(items, target)
        self.set_running(True)

    def _handle_stop(self) -> None:
        if self._on_stop:
            self._on_stop()
        self.set_running(False)
        self.status_msg_label.setText("已停止")
        self.status_msg_label.setStyleSheet("color: #666;")

    def _handle_reset(self) -> None:
        if self._on_reset:
            self._on_reset()

    def _count_calibration_shots(self) -> int:
        if not self._shots_dir.exists():
            return 0
        return sum(1 for p in self._shots_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

    def _handle_snapshot(self) -> None:
        if self._latest_frame is None:
            self._show_error("当前暂无投屏画面，请先点击「开始分析」后再按 F9 截帧")
            return
        self._shots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = self._shots_dir / f"shot_{stamp}.png"
        cv2.imwrite(str(out_path), self._latest_frame.image)
        total = self._count_calibration_shots()
        self.status_msg_label.setText(f"已保存投屏截图: {out_path.name}（共 {total} 张，随时点「一键适配」）")
        self.status_msg_label.setStyleSheet("color: #0a7d32;")

    def _handle_pull_phone_shots(self) -> None:
        if not self._on_pick_phone_shots:
            return
        idx = self.source_combo.currentIndex()
        mode = ("usb", "wifi", "video")[idx]
        target = self.source_input.currentText().strip()
        try:
            pulled = self._on_pick_phone_shots(mode, target, self._shots_dir)
        except Exception as exc:
            self._show_error(str(exc))
            return
        if pulled:
            total = self._count_calibration_shots()
            self.status_msg_label.setText(f"已从手机导入 {len(pulled)} 张截图（目录共 {total} 张，请点「一键适配」）")
            self.status_msg_label.setStyleSheet("color: #0a7d32;")

    def _handle_auto_calibrate(self) -> None:
        if not self._on_run_auto_calibrate:
            return
        if self._count_calibration_shots() == 0:
            self._show_error("尚未收集截图：请先用「手机选图(ADB)」导入或投屏按 F9 截 3~5 帧")
            return
        try:
            summary = self._on_run_auto_calibrate(self._shots_dir)
        except Exception as exc:
            self._show_error(f"自动适配失败: {exc}")
            return
        self.status_msg_label.setText("机型自动适配完成！下次「开始分析」自动生效")
        self.status_msg_label.setStyleSheet("color: #0a7d32;")
        QMessageBox.information(self, "机型自动适配报告", summary)

    def _on_pipeline_stopped(self) -> None:
        self.set_running(False)

    def _show_error(self, message: str) -> None:
        self.set_running(False)
        self.status_msg_label.setText(f"错误: {message}")
        self.status_msg_label.setStyleSheet("color: #c62828;")

    def apply_state_update(
        self,
        state: GameState,
        recommendation: MoveRecommendation | None,
        bid_advice: BidAdvice | None,
        frame: Frame | None = None,
        observation: FrameObservation | None = None,
    ) -> None:
        if frame is not None:
            self._latest_frame = frame
        for rank, lbl in self.counter_labels.items():
            cnt = state.remaining_cards.get(rank, 0)
            lbl.setText(str(cnt))
            lbl.setStyleSheet("color: #999;" if cnt == 0 else "color: #111; font-weight: bold;")

        ll = state.landlord_seat
        left_role = "地主" if ll == Seat.LEFT else ("农民" if ll else "--")
        right_role = "地主" if ll == Seat.RIGHT else ("农民" if ll else "--")
        bottom_txt = format_cards(state.bottom_cards) if state.bottom_cards else "--"
        turn_txt = state.active_seat.value if state.active_seat else "--"
        self.seat_status_label.setText(
            f"阶段: {state.phase.value} | 回合: {turn_txt} | "
            f"上家({left_role}): {state.hand_counts.get(Seat.LEFT, 0)}张 | "
            f"下家({right_role}): {state.hand_counts.get(Seat.RIGHT, 0)}张 | 底牌: {bottom_txt}"
        )

        if bid_advice is not None:
            self.bid_label.setText(f"叫地主参考: {bid_advice.action}（评分 {bid_advice.score}/100，{bid_advice.reason}）")
        else:
            self.bid_label.setText("叫地主参考: --")

        if recommendation is not None:
            pct = int(round(recommendation.win_rate * 100))
            self.win_rate_label.setText(f"预估胜率: {pct}% ({recommendation.engine_name})")
            self.best_move_label.setText(f"▶ 推荐: {format_cards(recommendation.best_move)}")
            alts = [
                f"{format_cards(opt.cards)} ({int(round(opt.win_rate * 100))}%)"
                for opt in recommendation.alternatives[1:]
            ]
            self.alternatives_label.setText("备选: " + (" | ".join(alts) if alts else "--"))
        elif state.phase == GamePhase.PLAYING:
            self.win_rate_label.setText("预估胜率: --")
            self.best_move_label.setText("▶ 等待轮到己方出牌...")
            self.alternatives_label.setText("备选: --")
        else:
            self.win_rate_label.setText("预估胜率: --")
            self.best_move_label.setText("▶ 推荐: 等待对局开始...")
            self.alternatives_label.setText("备选: --")

        if state.play_history:
            seat_names = {Seat.SELF: "我", Seat.RIGHT: "下家", Seat.LEFT: "上家"}
            lines = []
            for idx, rec in enumerate(state.play_history, start=1):
                role_tag = "(地主)" if state.landlord_seat == rec.seat else ""
                lines.append(f"#{idx:<2d} {seat_names[rec.seat]}{role_tag}: {format_cards(rec.cards)}")
            text = "\n".join(lines)
            if self.history_view.toPlainText() != text:
                self.history_view.setPlainText(text)
                bar = self.history_view.verticalScrollBar()
                bar.setValue(bar.maximum())
        else:
            if self.history_view.toPlainText():
                self.history_view.clear()

        if self.debug_checkbox.isChecked() and frame is not None:
            boxes = observation.debug_boxes if observation else ()
            vis = draw_debug_overlay(frame.image, self._layout_config, boxes)
            rgb = vis[:, :, ::-1].copy()
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaledToWidth(400, Qt.TransformationMode.SmoothTransformation)
            self.debug_preview.setPixmap(pix)


class QtObserverBridge(AssistantObserver):
    """Thread-safe AssistantObserver bridge emitting signals to PySide6OverlayWindow."""

    def __init__(self, window: PySide6OverlayWindow) -> None:
        self._window = window

    def on_state_update(
        self,
        state: GameState,
        recommendation: MoveRecommendation | None,
        bid_advice: BidAdvice | None,
        frame: Frame | None = None,
        observation: FrameObservation | None = None,
    ) -> None:
        self._window.state_signal.emit(state, recommendation, bid_advice, frame, observation)

    def on_error(self, message: str) -> None:
        self._window.error_signal.emit(message)

    def on_stopped(self) -> None:
        self._window.stopped_signal.emit()
