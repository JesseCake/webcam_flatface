from __future__ import annotations

import argparse
import sys
import time

from .cameras import find_output, list_cameras


def main() -> int:
    ap = argparse.ArgumentParser(prog="flatface", description="Your face as a live, flattened UV map, on a virtual webcam.")
    ap.add_argument("--list", action="store_true", help="list usable cameras and exit")
    ap.add_argument("--camera", metavar="/dev/videoN", help="camera to use (default: first found)")
    ap.add_argument("--size", type=int, default=720, choices=(480, 720, 1080), help="output width and height")
    ap.add_argument("--no-gui", action="store_true", help="just run, using the saved scan and default look")
    a = ap.parse_args()

    if a.list:
        for c in list_cameras():
            print(f"{c.path}\t{c.name}")
        print(f"output: {find_output() or 'not set up (run ./setup-virtual-camera.sh)'}")
        return 0
    if not a.no_gui:
        from .gui import run
        run(a.size, a.camera)
        return 0

    from .pipeline import Settings
    from .worker import Worker
    cams, out = list_cameras(), find_output()
    if not out:
        print("No 'Flatface' virtual camera. Run ./setup-virtual-camera.sh first.", file=sys.stderr)
        return 1
    if not (a.camera or cams):
        print("No cameras found.", file=sys.stderr)
        return 1
    w = Worker(a.camera or cams[0].path, out, a.size, Settings())
    print(f"{w.camera} -> {out}  (Ctrl+C to stop)")
    w.start()
    try:
        while w.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        w.stop()
        w.join(5)
    if w.error:
        print(w.error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
