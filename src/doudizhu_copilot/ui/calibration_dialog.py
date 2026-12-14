from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from doudizhu_copilot.interfaces import CaptureSource
from doudizhu_copilot.models import Frame


def _load_pixmap(path: Path, max_w: int, max_h: int) -> QPixmap:
    pix = QPixmap(str(path))
    if pix.isNull():
        return pix
    return pix.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


class PhoneShotPickerDialog(QDialog):
    """Modal picker displaying real thumbnail previews of recent phone screenshots."""

    def __init__(self, cached_paths: list[Path], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("选择手机最近截图（勾选需要用于适配的图片）")
        self.resize(760, 440)

        root = QVBoxLayout(self)
        root.addWidget(QLabel("已拉取手机最近截图预览，请勾选 3~5 张对局截图（叫地主 / 加倍 / 出牌等），无需分类："))

        body = QHBoxLayout()
        self.list_widget = QListWidget()
        self.list_widget.setIconSize(QSize(144, 81))
        self.list_widget.currentItemChanged.connect(self._on_select)
        for p in cached_paths:
            item = QListWidgetItem(QIcon(_load_pixmap(p, 144, 81)), p.name)
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.list_widget.addItem(item)
        body.addWidget(self.list_widget, 3)

        self.preview_label = QLabel("点击左侧图片查看大图预览")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(360, 220)
        self.preview_label.setStyleSheet("border: 1px solid #ccc; background: #1e1e1e; color: #aaa;")
        body.addWidget(self.preview_label, 4)
        root.addLayout(body, 1)

        footer = QHBoxLayout()
        self.ok_btn = QPushButton("导入所选截图")
        self.cancel_btn = QPushButton("取消")
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addStretch(1)
        footer.addWidget(self.ok_btn)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _on_select(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            return
        p = Path(str(current.data(Qt.ItemDataRole.UserRole)))
        pix = _load_pixmap(p, 380, 240)
        if not pix.isNull():
            self.preview_label.setPixmap(pix)

    def selected_paths(self) -> list[Path]:
        chosen: list[Path] = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                chosen.append(Path(str(item.data(Qt.ItemDataRole.UserRole))))
        return chosen


class CalibrationDialog(QDialog):
    """Unified phone adaptation dialog supporting ADB screenshot import and live F9 capture."""

    def __init__(
        self,
        mode: str,
        target: str,
        shots_dir: Path,
        get_latest_frame: Callable[[], Frame | None],
        create_preview_capture: Callable[[str, str], CaptureSource | None] | None = None,
        fetch_phone_previews: Callable[[str, str, Path], list[Path]] | None = None,
        run_auto_calibrate: Callable[[list[Path]], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._target = target
        self._shots_dir = shots_dir
        self._get_latest_frame = get_latest_frame
        self._create_preview_capture = create_preview_capture
        self._preview_capture: CaptureSource | None = None
        self._fetch_phone_previews = fetch_phone_previews
        self._run_auto_calibrate = run_auto_calibrate

        self.setWindowTitle(f"机型自动适配（当前连接: {mode.upper()}）")
        self.resize(780, 500)
        self.move(990, 40)

        root = QVBoxLayout(self)

        # Top action bar: two acquisition paths + clear
        top_bar = QHBoxLayout()
        self.import_adb_btn = QPushButton("从手机最近截图选取 (ADB)")
        self.snap_btn = QPushButton("投屏截一帧 (F9)")
        self.clear_btn = QPushButton("清空列表")
        self.import_adb_btn.clicked.connect(self._handle_import_adb)
        self.snap_btn.clicked.connect(self._handle_snapshot)
        self.clear_btn.clicked.connect(self._handle_clear)
        top_bar.addWidget(self.import_adb_btn)
        top_bar.addWidget(self.snap_btn)
        top_bar.addStretch(1)
        top_bar.addWidget(self.clear_btn)
        root.addLayout(top_bar)

        self.tip_label = QLabel("勾选下方待适配的截图（可点击左侧缩略图预览），无需区分截图类型，点「开始适配所选截图」即可：")
        root.addWidget(self.tip_label)

        # Middle: checkable thumbnail list + large right preview
        body = QHBoxLayout()
        self.list_widget = QListWidget()
        self.list_widget.setIconSize(QSize(144, 81))
        self.list_widget.currentItemChanged.connect(self._on_select)
        body.addWidget(self.list_widget, 3)

        self.preview_label = QLabel("暂无截图，请通过上方按钮导入或截帧")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(380, 240)
        self.preview_label.setStyleSheet("border: 1px solid #ccc; background: #1e1e1e; color: #aaa;")
        body.addWidget(self.preview_label, 4)
        root.addLayout(body, 1)

        # Bottom: status + calibrate / close
        footer = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #555;")
        self.calibrate_btn = QPushButton("开始适配所选截图")
        self.close_btn = QPushButton("关闭")
        self.calibrate_btn.clicked.connect(self._handle_calibrate)
        self.close_btn.clicked.connect(self.accept)
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.calibrate_btn)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

        self._f9_shortcut = QShortcut(QKeySequence("F9"), self)
        self._f9_shortcut.activated.connect(self._handle_snapshot)

        self.refresh_gallery()
        self._ensure_preview_mirror()

    def _ensure_preview_mirror(self) -> None:
        """Open a live scrcpy mirror automatically if the main pipeline isn't already running."""
        if self._get_latest_frame() is not None or self._create_preview_capture is None:
            return
        try:
            cap = self._create_preview_capture(self._mode, self._target)
            if cap is not None:
                cap.start()
                self._preview_capture = cap
                self.status_label.setText(self.status_label.text() + " | 投屏已打开，随时按 F9 截帧")
        except Exception as exc:
            self.status_label.setText(f"投屏未自动打开（{exc}），仍可使用 ADB 选图")

    def done(self, result: int) -> None:
        if self._preview_capture is not None:
            try:
                self._preview_capture.stop()
            except Exception:
                pass
            self._preview_capture = None
        super().done(result)

    def refresh_gallery(self) -> None:
        previously_unchecked = {
            str(self.list_widget.item(i).data(Qt.ItemDataRole.UserRole))
            for i in range(self.list_widget.count())
            if self.list_widget.item(i).checkState() == Qt.CheckState.Unchecked
        }
        self.list_widget.clear()
        self._shots_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(
            (p for p in self._shots_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files:
            item = QListWidgetItem(QIcon(_load_pixmap(p, 144, 81)), p.name)
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            state = Qt.CheckState.Unchecked if str(p) in previously_unchecked else Qt.CheckState.Checked
            item.setCheckState(state)
            self.list_widget.addItem(item)

        self.status_label.setText(f"当前共 {len(files)} 张候选截图")
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)
        else:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("暂无截图，请通过上方按钮导入或截帧")

    def _on_select(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            return
        p = Path(str(current.data(Qt.ItemDataRole.UserRole)))
        pix = _load_pixmap(p, 400, 260)
        if not pix.isNull():
            self.preview_label.setPixmap(pix)

    def selected_paths(self) -> list[Path]:
        chosen: list[Path] = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                chosen.append(Path(str(item.data(Qt.ItemDataRole.UserRole))))
        return chosen

    def _handle_import_adb(self) -> None:
        if not self._fetch_phone_previews:
            return
        cache_dir = self._shots_dir / "_adb_preview_cache"
        self.status_label.setText("正在拉取手机最近截图预览...")
        self.repaint()
        try:
            cached = self._fetch_phone_previews(self._mode, self._target, cache_dir)
        except Exception as exc:
            QMessageBox.warning(self, "读取手机截图失败", str(exc))
            self.status_label.setText("读取手机截图失败")
            return
        if not cached:
            QMessageBox.information(self, "提示", "手机截图目录中未找到图片")
            return

        picker = PhoneShotPickerDialog(cached, parent=self)
        if picker.exec() != QDialog.DialogCode.Accepted:
            self.status_label.setText("已取消导入")
            return
        picked = picker.selected_paths()
        if not picked:
            return
        self._shots_dir.mkdir(parents=True, exist_ok=True)
        for src in picked:
            dst = self._shots_dir / src.name
            dst.write_bytes(src.read_bytes())
        self.refresh_gallery()
        self.status_label.setText(f"已导入 {len(picked)} 张手机截图")

    def _handle_snapshot(self) -> None:
        frame = self._get_latest_frame()
        if frame is None and self._preview_capture is not None:
            frame = self._preview_capture.get_frame()
        if frame is None:
            QMessageBox.information(self, "提示", "当前未获取到投屏画面，请确认手机已连接 USB/WiFi。")
            return
        self._shots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = self._shots_dir / f"shot_{stamp}.png"
        cv2.imwrite(str(out_path), frame.image)
        self.refresh_gallery()
        self.status_label.setText(f"已截取投屏帧: {out_path.name}")

    def _handle_clear(self) -> None:
        if self._shots_dir.exists():
            for p in self._shots_dir.iterdir():
                if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    p.unlink(missing_ok=True)
        self.refresh_gallery()

    def _handle_calibrate(self) -> None:
        chosen = self.selected_paths()
        if not chosen:
            QMessageBox.warning(self, "提示", "请至少勾选 1 张截图后再开始适配。")
            return
        if not self._run_auto_calibrate:
            return
        self.status_label.setText(f"正在分析 {len(chosen)} 张截图，请稍候...")
        self.repaint()
        try:
            summary = self._run_auto_calibrate(chosen)
        except Exception as exc:
            QMessageBox.critical(self, "适配失败", str(exc))
            self.status_label.setText("适配失败")
            return
        self.status_label.setText("适配完成！")
        QMessageBox.information(self, "机型自动适配报告", summary)
