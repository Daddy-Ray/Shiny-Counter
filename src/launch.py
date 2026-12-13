import engine, tkinter, sys, ctypes, traceback, queue, shutil, uuid, threading, base64, json, os, time
from tkinter import ttk, messagebox, simpledialog, filedialog
from pathlib import Path

rootdir = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
bundle = Path(getattr(sys, "_MEIPASS", rootdir))
try:
    exec(compile((bundle / "desktop.py").read_text("utf-8-sig"), "desktop.py", "exec"))
except Exception:
    if "--selftest" in sys.argv:
        (rootdir / "selftest-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    else:
        messagebox.showerror("Shiny Counter", traceback.format_exc())
    sys.exit(1)
