from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDER_TITLE = "Dialog to TXT"


def show_window(title: str) -> bool:
    if os.name != "nt":
        return False
    from ctypes import WinDLL, c_int, wintypes

    user32 = WinDLL("user32")
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    window = user32.FindWindowW(None, title)
    if not window:
        return False
    if user32.IsIconic(window):
        user32.ShowWindow(window, 9)  # SW_RESTORE
    user32.SetForegroundWindow(window)
    return True


def open_mode(parent, *, queue: bool) -> None:
    if not queue and show_window(RECORDER_TITLE):
        return
    command = [sys.executable, str(PROJECT_ROOT / "main.py")]
    if queue:
        command.append("--queue")
    try:
        subprocess.Popen(
            command, cwd=PROJECT_ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        from tkinter import messagebox

        messagebox.showerror(RECORDER_TITLE, str(exc), parent=parent)
