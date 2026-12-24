# Flatface

Turn up to video meetings as the unwrapped face texture of a video-game character.

Flatface takes your webcam, flattens your face out to the ears so it fills a
square, and sends the result to a virtual webcam that meeting apps can use. Your
features keep their natural proportions in the middle and follow your expressions
live; the stretching happens round the sides.

- Choose any connected webcam from a simple window
- Guided head scan fills in your ears and the sides of your head
- Your face stays centred and whole even when you turn away
- Scanned areas are re-tinted continuously to match the current light
- Everything runs on your own computer

## Requirements

- Linux with a desktop session
- [uv](https://docs.astral.sh/uv/), which fetches Python and the other dependencies
- The [v4l2loopback](https://github.com/umlaeute/v4l2loopback) driver
  (`sudo apt install v4l2loopback-dkms` on Debian/Ubuntu)
- A GPU or software renderer with OpenGL 3.3

Developed on Ubuntu 22.04 with Intel graphics; other setups are untested.

## Install

    git clone https://github.com/JesseCake/webcam_flatface.git
    cd webcam_flatface
    uv sync
    ./install-launcher.sh

This adds **Flatface** to your applications menu. You can also start it with
`uv run flatface`.

The first time it opens, press **Set up virtual camera** and enter your password.
Close other apps that use a camera first. To do this from a terminal instead, run
`./setup-virtual-camera.sh`.

### Already using v4l2loopback?

If the driver is already configured for something else, such as OBS, setup stops
without changing anything. Add a device labelled exactly `Flatface` to your own
configuration, for example in `/etc/modprobe.d/`:

    options v4l2loopback devices=2 video_nr=10,21 exclusive_caps=1,1 card_label="OBS Virtual Camera,Flatface"

Then reload the driver or reboot. Flatface finds its output by that label.

## Use

1. Choose your webcam from the **Camera** list.
2. Press **Scan my head** and follow the prompts: look straight ahead, slowly turn
   until one ear shows, come back to the centre, then do the other side.
3. Choose **Flatface** as the camera in your meeting app. Start Flatface first,
   because many apps only list a virtual camera while something is feeding it.

| Control | Effect |
| --- | --- |
| Expression | Left pins your features like a real UV map, the middle is natural, right exaggerates |
| Squareness | How far your face outline is pushed into the corners |
| Wrap angle | How far round your head the picture reaches |
| Mirror output | Flips the picture sent to other apps |

Closing the window releases your webcam. If your face leaves the frame, the last
picture is held, so you may still appear to be there.

### Tips

- Use even light, and keep hair off your ears while scanning.
- Detail depends on how much of the frame your face fills. Sit close, and use a
  1080p webcam if you have one.
- Scan with the same camera you will use in meetings.

### Command line

    uv run flatface --list                            # show usable cameras
    uv run flatface --camera /dev/video0              # start with a given camera
    uv run flatface --size 1080                       # output size: 480, 720 or 1080
    uv run flatface --no-gui --camera /dev/video0     # no window, uses the saved scan

## Privacy

Video is processed locally. The scan, a picture of your face plus its 3D shape, is
stored in `~/.local/share/flatface/scan.npz`, readable only by your user account.
**Delete scan** removes it.

## Troubleshooting

| Problem | Try |
| --- | --- |
| Flatface is missing from the meeting app | Start Flatface first, then restart the app or reload the page |
| "The driver is in use" during setup | Close browsers and meeting apps and try again, or reboot |
| "Could not open /dev/video..." | Close any other program using that webcam |
| The sides look smeared | Run a scan |
| Ears are cut off | Raise **Wrap angle** |

## How it works

1. MediaPipe tracks 468 face landmarks and the head's 3D position.
2. The head's movement is removed, so the face stays centred while expressions
   still move. In a strictly fixed UV map, your lips would never open.
3. The landmark mesh is extended past the ears with a simple skull model.
4. The mesh is laid flat: a true front view in the middle, easing into an unwrap
   from the cheekbones back, with the outline pushed out towards a square.
5. OpenGL draws the live camera picture and the scan onto that mesh, using live
   video wherever the camera has a good view and the scan everywhere else.

| File | Purpose |
| --- | --- |
| `flatface/geometry.py` | Head model, flattening and pose maths |
| `flatface/tracker.py` | Face landmarks and smoothing |
| `flatface/scan.py` | Guided scan and scan storage |
| `flatface/renderer.py` | OpenGL drawing, blending and light matching |
| `flatface/pipeline.py` | Camera frame in, flattened frame out |
| `flatface/cameras.py` | Camera list, capture and virtual camera output |
| `flatface/worker.py`, `gui.py` | Background thread and window |

Run the tests with `uv run pytest`. They need OpenGL but no camera.

## Uninstall

    ./install-launcher.sh --remove
    ./setup-virtual-camera.sh --remove
    rm -r ~/.local/share/flatface

Then delete this folder. If you only move the folder, run `uv sync --reinstall` and
`./install-launcher.sh` again.

## Licence

[MIT](LICENSE). The bundled MediaPipe face model files are under Apache 2.0; see
[flatface/assets/NOTICE.md](flatface/assets/NOTICE.md). Dependencies are installed
separately under their own licences; note that pyvirtualcam is GPL-2.0.
