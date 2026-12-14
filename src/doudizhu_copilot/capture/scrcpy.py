from __future__ import annotations

from dataclasses import dataclass
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Literal

import cv2
import mss
import mss.exception
import numpy as np

from doudizhu_copilot.interfaces import CaptureSource
from doudizhu_copilot.models import Frame


class CaptureError(RuntimeError):
    """Raised when screen mirroring or window capture cannot start."""


@dataclass(frozen=True)
class ScrcpyConnectionConfig:
    mode: Literal["usb", "wifi"] = "usb"
    wifi_address: str | None = None
    window_title: str = "doudizhu-copilot-scrcpy"
    target_size: tuple[int, int] = (1280, 720)
    sample_fps: float = 15.0
    scrcpy_path: str | None = None
    adb_path: str | None = None
    startup_timeout_sec: float = 8.0
    attach_existing: bool = False
    max_size: int = 1280
    window_x: int = 20
    window_y: int = 40
    window_width: int = 960


class ScrcpyCapture(CaptureSource):
    """Captures an Android phone via USB/WiFi scrcpy and Win32 window client rect."""

    def __init__(self, config: ScrcpyConnectionConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[bytes] | None = None
        self._sct: mss.mss | None = None
        self._last_capture_time: float = 0.0

    def _resolve_binary(self, name: str, override: str | None) -> str:
        if override:
            return override
        found = shutil.which(name)
        if found:
            return found
        if sys.platform == "win32":
            winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.exists():
                for match in winget_root.glob(f"Genymobile.scrcpy_*/**/{name}.exe"):
                    return str(match)
        raise CaptureError(
            f"Required tool '{name}' was not found on PATH. "
            "Install scrcpy (which bundles adb), e.g. `winget install Genymobile.scrcpy`, "
            "or pass an explicit path in ScrcpyConnectionConfig."
        )

    @staticmethod
    def _adb_env(binary_path: str) -> dict[str, str]:
        env = os.environ.copy()
        bin_dir = str(Path(binary_path).parent)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        # Avoid Windows lock contention on shared %TEMP%\adb.log
        adb_tmp = Path(tempfile.gettempdir()) / f"doudizhu-copilot-adb-{os.getpid()}"
        adb_tmp.mkdir(parents=True, exist_ok=True)
        env["TMP"] = str(adb_tmp)
        env["TEMP"] = str(adb_tmp)
        return env

    def _find_window_hwnd(self, title: str) -> int | None:
        try:
            import win32gui  # type: ignore
        except ImportError as exc:
            raise CaptureError("pywin32 is required for Windows window capture.") from exc
        hwnd = win32gui.FindWindow(None, title)
        if not hwnd or not win32gui.IsWindowVisible(hwnd):
            return None
        return int(hwnd)

    def _find_window_rect(self, title: str) -> tuple[int, int, int, int] | None:
        try:
            import win32gui  # type: ignore
        except ImportError as exc:
            raise CaptureError("pywin32 is required for Windows window capture.") from exc

        hwnd = self._find_window_hwnd(title)
        if not hwnd:
            return None
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        w = right - left
        h = bottom - top
        if w <= 0 or h <= 0:
            return None
        screen_left, screen_top = win32gui.ClientToScreen(hwnd, (0, 0))
        return (screen_left, screen_top, w, h)

    @staticmethod
    def _grab_printwindow(hwnd: int, width: int, height: int) -> np.ndarray | None:
        """Capture window surface even when occluded by an always-on-top overlay."""
        if sys.platform != "win32":
            return None
        try:
            import win32gui  # type: ignore
            import win32ui  # type: ignore
        except ImportError:
            return None

        hwnd_dc = None
        mfc_dc = None
        save_dc = None
        bitmap = None
        try:
            hwnd_dc = win32gui.GetDC(hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(bitmap)
            # PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2) = 3
            ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 3)
            if not ok:
                return None
            raw = bitmap.GetBitmapBits(True)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))
            bgr = arr[:, :, :3].copy()
            if int(bgr.max()) == 0:
                return None
            return bgr
        except Exception:
            return None
        finally:
            if bitmap is not None:
                try:
                    win32gui.DeleteObject(bitmap.GetHandle())
                except Exception:
                    pass
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if hwnd_dc is not None:
                try:
                    win32gui.ReleaseDC(hwnd, hwnd_dc)
                except Exception:
                    pass

    @staticmethod
    def _enable_dpi_awareness() -> None:
        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass

    def start(self) -> None:
        self._enable_dpi_awareness()
        if not self.config.attach_existing:
            scrcpy_bin = self._resolve_binary("scrcpy", self.config.scrcpy_path)
            sub_env = self._adb_env(scrcpy_bin)
            cmd = [
                scrcpy_bin,
                "--window-title",
                self.config.window_title,
                "--no-audio",
                "--max-size",
                str(self.config.max_size),
                "--window-x",
                str(self.config.window_x),
                "--window-y",
                str(self.config.window_y),
                "--window-width",
                str(self.config.window_width),
            ]

            if self.config.mode == "wifi":
                if not self.config.wifi_address:
                    raise CaptureError("wifi_address (e.g. '192.168.1.5:5555') is required in wifi mode.")
                adb_bin = self._resolve_binary("adb", self.config.adb_path)
                addr = self.config.wifi_address
                if ":" not in addr:
                    addr = f"{addr}:5555"
                res = subprocess.run(
                    [adb_bin, "connect", addr],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    env=sub_env,
                )
                combined = (res.stdout + " " + res.stderr).lower()
                if res.returncode != 0 or any(
                    err in combined for err in ("unable to connect", "failed to connect", "cannot connect")
                ):
                    raise CaptureError(f"Failed to connect via ADB WiFi to {addr}: {res.stdout or res.stderr}")
                cmd.extend(["-s", addr])

            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=sub_env)

            deadline = time.monotonic() + self.config.startup_timeout_sec
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    err_msg = ""
                    if self._proc.stderr is not None:
                        err_msg = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()[-300:]
                    raise CaptureError(
                        f"scrcpy exited unexpectedly with code {self._proc.returncode}. {err_msg}".strip()
                    )
                if self._find_window_rect(self.config.window_title) is not None:
                    break
                time.sleep(0.15)
            else:
                self.stop()
                raise CaptureError(
                    f"Timed out waiting for scrcpy window '{self.config.window_title}'. "
                    "Check USB debugging / WiFi ADB authorization on the phone."
                )

        self._sct = mss.mss()
        self._last_capture_time = 0.0

    def get_frame(self) -> Frame | None:
        if self._sct is None:
            return None
        if self._proc is not None and self._proc.poll() is not None:
            return None

        min_interval = 1.0 / max(1.0, self.config.sample_fps)
        now = time.monotonic()
        if self._last_capture_time > 0 and (now - self._last_capture_time) < min_interval:
            time.sleep(min_interval - (now - self._last_capture_time))

        rect = self._find_window_rect(self.config.window_title)
        if rect is None:
            return None

        left, top, width, height = rect
        bgr: np.ndarray | None = None
        hwnd = self._find_window_hwnd(self.config.window_title)
        if hwnd is not None:
            bgr = self._grab_printwindow(hwnd, width, height)
        if bgr is None:
            try:
                raw = np.asarray(
                    self._sct.grab({"left": left, "top": top, "width": width, "height": height})
                )
            except mss.exception.ScreenShotError:
                return None
            bgr = raw[:, :, :3].copy()
        tw, th = self.config.target_size
        if (width, height) != (tw, th):
            interp = cv2.INTER_AREA if width > tw else cv2.INTER_LINEAR
            bgr = cv2.resize(bgr, (tw, th), interpolation=interp)

        self._last_capture_time = time.monotonic()
        return Frame(image=bgr, timestamp=self._last_capture_time, source_size=(width, height))

    def stop(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
