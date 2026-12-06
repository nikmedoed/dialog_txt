"""Draw a tinted button from the current Windows button theme."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import tkinter as tk


def configure_tinted_button(app, style) -> None:
    class BitmapInfoHeader(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("width", wintypes.LONG),
                    ("height", wintypes.LONG), ("planes", wintypes.WORD),
                    ("bit_count", wintypes.WORD), ("compression", wintypes.DWORD),
                    ("size_image", wintypes.DWORD), ("xppm", wintypes.LONG),
                    ("yppm", wintypes.LONG), ("used", wintypes.DWORD), ("important", wintypes.DWORD)]

    class BitmapInfo(ctypes.Structure):
        _fields_ = [("header", BitmapInfoHeader), ("colors", wintypes.DWORD * 3)]

    gdi = ctypes.WinDLL("gdi32", use_last_error=True)
    theme = ctypes.WinDLL("uxtheme", use_last_error=True)
    gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi.CreateCompatibleDC.restype = wintypes.HDC
    gdi.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.POINTER(BitmapInfo), wintypes.UINT,
                                     ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
    gdi.CreateDIBSection.restype = wintypes.HBITMAP
    gdi.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi.SelectObject.restype = wintypes.HGDIOBJ
    gdi.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi.DeleteDC.argtypes = [wintypes.HDC]
    theme.OpenThemeData.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
    theme.OpenThemeData.restype = wintypes.HANDLE
    theme.DrawThemeBackground.argtypes = [wintypes.HANDLE, wintypes.HDC, ctypes.c_int,
                                           ctypes.c_int, ctypes.POINTER(wintypes.RECT), ctypes.c_void_p]
    theme.CloseThemeData.argtypes = [wintypes.HANDLE]
    handle = theme.OpenThemeData(app.winfo_id(), "BUTTON")
    if not handle:
        style.configure("Folder.TButton", background="#d9efff")
        return

    images = []
    try:
        for state in (1, 2, 3, 4):
            size = 16
            dc = gdi.CreateCompatibleDC(None)
            info = BitmapInfo()
            info.header.size = ctypes.sizeof(BitmapInfoHeader)
            info.header.width, info.header.height = size, -size
            info.header.planes, info.header.bit_count = 1, 32
            bits = ctypes.c_void_p()
            bitmap = gdi.CreateDIBSection(dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
            if not dc or not bitmap or not bits.value:
                raise OSError("Could not render the Windows button")
            old = gdi.SelectObject(dc, bitmap)
            try:
                pixels = (ctypes.c_ubyte * (size * size * 4)).from_address(bits.value)
                for i in range(0, len(pixels), 4):
                    pixels[i:i + 4] = (240, 240, 240, 255)
                rect = wintypes.RECT(0, 0, size, size)
                if theme.DrawThemeBackground(handle, dc, 1, state, ctypes.byref(rect), None):
                    raise OSError("Could not draw the Windows button theme")
                rgb = bytearray()
                for i in range(0, len(pixels), 4):
                    b, g, r = pixels[i:i + 3]
                    # Tint the near-white button face while retaining the native border and corners.
                    if state != 4 and min(r, g, b) >= 245:
                        r, g, b = max(0, r - 38), max(0, g - 16), b
                    rgb.extend((r, g, b))
                image = tk.PhotoImage(master=app, data=f"P6 {size} {size} 255\n".encode() + rgb, format="PPM")
                images.append(image)
            finally:
                gdi.SelectObject(dc, old)
                gdi.DeleteObject(bitmap)
                gdi.DeleteDC(dc)
    finally:
        theme.CloseThemeData(handle)
    app._folder_button_images = images
    normal, active, pressed, disabled = images
    style.element_create("Folder.button", "image", normal, ("disabled", disabled),
                         ("pressed", pressed), ("active", active), border=3, sticky="nswe")
    style.layout("Folder.TButton", [("Folder.button", {"sticky": "nswe", "children": [
        ("Button.focus", {"sticky": "nswe", "children": [
            ("Button.padding", {"sticky": "nswe", "children": [
                ("Button.label", {"sticky": "nswe"})]})]})]})])


