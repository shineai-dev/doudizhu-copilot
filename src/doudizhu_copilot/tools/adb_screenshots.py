from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import subprocess

from doudizhu_copilot.capture.scrcpy import CaptureError, ScrcpyCapture, ScrcpyConnectionConfig


def _resolve_adb() -> str:
    helper = ScrcpyCapture(ScrcpyConnectionConfig())
    return helper._resolve_binary("adb", None)


def list_recent_phone_screenshots(
    device_serial: str | None = None,
    limit: int = 12,
) -> list[str]:
    """Return full remote paths of the most recent screenshots on the Android device."""
    adb_bin = _resolve_adb()
    env = ScrcpyCapture._adb_env(adb_bin)

    if device_serial and ":" in device_serial:
        subprocess.run([adb_bin, "connect", device_serial], capture_output=True, text=True, timeout=8, env=env)

    cmd = [adb_bin]
    if device_serial:
        cmd.extend(["-s", device_serial])
    # List both common Android screenshot directories sorted newest-first
    shell_cmd = (
        f"ls -t /sdcard/DCIM/Screenshots/*.jpg /sdcard/DCIM/Screenshots/*.png "
        f"/sdcard/Pictures/Screenshots/*.jpg /sdcard/Pictures/Screenshots/*.png 2>/dev/null | head -n {int(limit)}"
    )
    cmd.extend(["shell", shell_cmd])

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, env=env)
    if res.returncode != 0 and not res.stdout.strip():
        raise CaptureError(f"无法读取手机截图目录: {res.stderr.strip() or '请确认手机已连接 ADB'}")

    paths: list[str] = []
    for line in res.stdout.splitlines():
        cleaned = line.strip()
        if cleaned and cleaned.startswith("/sdcard/"):
            paths.append(cleaned)
    return paths[:limit]


def pull_phone_screenshots(
    remote_paths: Sequence[str],
    dest_dir: str | Path,
    device_serial: str | None = None,
) -> list[Path]:
    """Pull selected screenshots from the Android device into dest_dir."""
    adb_bin = _resolve_adb()
    env = ScrcpyCapture._adb_env(adb_bin)
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pulled: list[Path] = []
    for remote in remote_paths:
        filename = Path(remote).name
        local_path = out_dir / filename
        cmd = [adb_bin]
        if device_serial:
            cmd.extend(["-s", device_serial])
        cmd.extend(["pull", remote, str(local_path)])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, env=env)
        if res.returncode != 0:
            raise CaptureError(f"拉取截图失败 ({filename}): {res.stderr or res.stdout}")
        pulled.append(local_path)
    return pulled
