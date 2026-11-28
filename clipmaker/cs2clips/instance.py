"""Одна копия интерфейса на компьютер: общая блокировка для `ui` и `app`.

В state/app.lock лежит {pid, port, mode, started}. Второй запуск не поднимает
второй сервер (и вторую очередь нарезки), а показывает уже открытый интерфейс.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .util import read_json, write_json


def lock_path(state_dir: Path) -> Path:
    return Path(state_dir) / "app.lock"


def _image_name(pid: int) -> str:
    """Имя исполняемого файла процесса (Windows), '' — если процесса нет."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return "python"
        except OSError:
            return ""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(
        0x1000, False, pid
    )  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        code = wintypes.DWORD()
        if (
            not kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            or code.value != 259
        ):
            return ""  # 259 = STILL_ACTIVE
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return Path(buf.value).name.lower()
        return "unknown"
    finally:
        kernel32.CloseHandle(handle)


def running(state_dir: Path) -> dict | None:
    """Данные живой копии или None. PID, доставшийся чужой программе, не считается."""
    data = read_json(lock_path(state_dir), {}) or {}
    pid = int(data.get("pid") or 0)
    if not pid or pid == os.getpid():
        return None
    name = _image_name(pid)
    if not name or "python" not in name:
        return None
    return data


def acquire(state_dir: Path, mode: str, port: int) -> None:
    write_json(
        lock_path(state_dir),
        {"pid": os.getpid(), "port": port, "mode": mode, "started": time.time()},
    )


def release(state_dir: Path) -> None:
    path = lock_path(state_dir)
    data = read_json(path, {}) or {}
    if int(data.get("pid") or 0) == os.getpid():
        try:
            path.unlink()
        except OSError:
            pass


def focus_window(pid: int, title_part: str = "Клипмейкер") -> bool:
    """Разворачивает и выводит на передний план окно процесса pid. True — если нашлось."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _lparam):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if title_part.lower() in buf.value.lower():
                found.append(hwnd)
                return False
        return True

    user32.EnumWindows(callback, 0)
    if not found:
        return False
    hwnd = found[0]
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    return True


def message_box(text: str, title: str = "Клипмейкер", error: bool = True) -> None:
    """Окно с сообщением — когда программа запущена без консоли (pythonw)."""
    if os.name != "nt":
        return
    import ctypes

    flags = 0x10 if error else 0x40  # MB_ICONERROR / MB_ICONINFORMATION
    ctypes.windll.user32.MessageBoxW(None, text, title, flags)
