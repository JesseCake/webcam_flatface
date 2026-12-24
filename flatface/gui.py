from __future__ import annotations

import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from .cameras import find_output, list_cameras
from .pipeline import Settings
from .worker import Worker

SETUP = Path(__file__).resolve().parent.parent / "setup-virtual-camera.sh"
SLIDERS = (("Expression", "expression", 0.0, 2.0),
           ("Squareness", "square", 0.0, 1.0),
           ("Wrap angle", "coverage", 95.0, 130.0))


class App:
    def __init__(self, root: tk.Tk, size: int, camera: str | None = None):
        self.root, self.size = root, size
        self.settings = Settings()
        self.worker: Worker | None = None
        self.cameras = []
        root.title("Flatface")
        root.protocol("WM_DELETE_WINDOW", self.quit)
        f = ttk.Frame(root, padding=10)
        f.grid()

        bar = ttk.Frame(f)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(bar, text="Camera").pack(side="left")
        self.choice = ttk.Combobox(bar, state="readonly", width=42)
        self.choice.pack(side="left", padx=6)
        self.choice.bind("<<ComboboxSelected>>", lambda _: self.start())
        ttk.Button(bar, text="Refresh", command=self.refresh).pack(side="left")
        self.scan_btn = ttk.Button(bar, text="Scan my head", command=self.toggle_scan)
        self.scan_btn.pack(side="left", padx=(20, 4))
        ttk.Button(bar, text="Delete scan", command=lambda: self.send("clear")).pack(side="left")

        blank = ImageTk.PhotoImage(Image.new("RGB", (640, 360), "#222"))
        self.cam_view, self.out_view = ttk.Label(f, image=blank), ttk.Label(f, image=blank)
        self.cam_view.image = self.out_view.image = blank
        self.cam_view.grid(row=1, column=0, padx=(0, 8))
        self.out_view.grid(row=1, column=1)
        self.status = ttk.Label(f, font=("", 15))
        self.status.grid(row=2, column=0, columnspan=2, pady=8)

        ctl = ttk.Frame(f)
        ctl.grid(row=3, column=0, columnspan=2, sticky="ew")
        for i, (label, attr, lo, hi) in enumerate(SLIDERS):
            ctl.columnconfigure(i, weight=1)
            ttk.Label(ctl, text=label).grid(row=0, column=i)
            ttk.Scale(ctl, from_=lo, to=hi, value=getattr(self.settings, attr),
                      command=lambda v, a=attr: setattr(self.settings, a, float(v))
                      ).grid(row=1, column=i, sticky="ew", padx=8)
        self.mirror = tk.BooleanVar(value=self.settings.mirror)
        ttk.Checkbutton(ctl, text="Mirror output", variable=self.mirror,
                        command=lambda: setattr(self.settings, "mirror", self.mirror.get())
                        ).grid(row=1, column=len(SLIDERS), padx=8)
        self.out_label = ttk.Label(f, foreground="#777")
        self.out_label.grid(row=4, column=0, columnspan=2, pady=(8, 0))

        self.setup_btn = ttk.Button(f, text="Set up virtual camera", command=self.setup)
        self.setup_btn.grid(row=5, column=0, columnspan=2, pady=(4, 0))

        self.refresh(camera)
        self.start()
        self.tick()

    def refresh(self, prefer: str | None = None) -> None:
        keep = prefer or self.current()
        self.cameras = list_cameras()
        self.choice["values"] = [str(c) for c in self.cameras]
        paths = [c.path for c in self.cameras]
        if paths:
            self.choice.current(paths.index(keep) if keep in paths else 0)
        else:
            self.choice.set("No cameras found")

    def current(self) -> str | None:
        chosen = self.choice.get()
        return next((c.path for c in self.cameras if str(c) == chosen), None)

    def start(self) -> None:
        self.halt()
        if (path := self.current()) is None:
            return
        out = find_output()
        self.out_label["text"] = (f"Sending to the 'Flatface' camera ({out}), {self.size}x{self.size}" if out else
                                  "Preview only: meeting apps can't see Flatface until the virtual camera is set up")
        self.setup_btn.grid_remove() if out else self.setup_btn.grid()
        self.worker = Worker(path, out, self.size, self.settings)
        self.worker.start()

    def halt(self) -> None:
        if self.worker:
            self.worker.stop()
            self.worker.join(5)
            self.worker = None

    def setup(self) -> None:
        """Install the virtual camera; the desktop asks for the password."""
        self.halt()  # the driver cannot reload while we hold a camera
        self.setup_btn.state(["disabled"])
        self.choice.state(["disabled"])
        self.status["text"] = "Setting up the virtual camera - enter your password when asked"
        result: list[str] = []

        def work() -> None:
            try:
                r = subprocess.run(["pkexec", str(SETUP)], capture_output=True, text=True)
                if r.returncode == 126:
                    result.append("Setup cancelled")
                else:
                    result.append("" if r.returncode == 0 else r.stderr.strip() or "Setup failed")
            except OSError as e:
                result.append(f"Could not ask for your password: {e}")

        def poll() -> None:
            if not result:
                self.root.after(100, poll)
                return
            self.setup_btn.state(["!disabled"])
            self.choice.state(["!disabled"])
            self.refresh()
            self.start()
            if result[0]:
                self.out_label["text"] = result[0]

        threading.Thread(target=work, daemon=True).start()
        poll()

    def send(self, cmd: str) -> None:
        if self.worker:
            self.worker.command(cmd)

    def toggle_scan(self) -> None:
        if self.worker:
            self.send("cancel" if self.worker.scanning else "scan")

    def tick(self) -> None:
        w = self.worker
        if w:
            self.scan_btn["text"] = "Cancel scan" if w.scanning else "Scan my head"
            if w.error:
                self.status["text"] = w.error
            else:
                self.status["text"] = w.status + ("" if w.scanning else f"   {w.fps:.0f} fps")
            if w.view:
                cam, out = w.view
                w.view = None
                self.show(self.cam_view, cam)
                self.show(self.out_view, cv2.resize(out, (360, 360), interpolation=cv2.INTER_AREA))
        self.root.after(30, self.tick)

    @staticmethod
    def show(label, bgr) -> None:
        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        label.configure(image=img)
        label.image = img  # tkinter does not hold a reference

    def quit(self) -> None:
        self.halt()
        self.root.destroy()


def run(size: int, camera: str | None) -> None:
    root = tk.Tk(className="Flatface")  # matches StartupWMClass in the launcher
    App(root, size, camera)
    root.mainloop()
