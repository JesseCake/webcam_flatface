#!/usr/bin/env bash
# Adds a v4l2loopback device called "Flatface" (/dev/video21).
#   ./setup-virtual-camera.sh           install
#   ./setup-virtual-camera.sh --remove  go back to how it was
#
# Existing config files are never edited. modprobe applies the last file
# alphabetically, so ours restates any devices we know about and adds one.
set -euo pipefail
CONF=/etc/modprobe.d/zzz-flatface.conf
LOAD=/etc/modules-load.d/flatface.conf

# Needs root: ask in the terminal if there is one, otherwise with a desktop prompt.
if ((EUID != 0)); then
    self=$(readlink -f "${BASH_SOURCE[0]}")
    if [[ -t 0 ]]; then exec sudo "$self" "$@"; else exec pkexec "$self" "$@"; fi
fi

if ! modinfo v4l2loopback >/dev/null 2>&1; then
    echo "The v4l2loopback driver is not installed. On Debian/Ubuntu: sudo apt install v4l2loopback-dkms" >&2
    exit 1
fi

if [[ ${1:-} != --remove ]]; then
    others=$(grep -lsE '^[[:space:]]*options[[:space:]]+v4l2loopback' /etc/modprobe.d/*.conf | grep -vxF "$CONF" || true)
    if grep -qs 'devices=2 video_nr=-1,20 ' /etc/modprobe.d/zz-oakdlite-webcam.conf; then
        options='devices=3 video_nr=-1,20,21 exclusive_caps=1,1,1 card_label="Intel MIPI Camera,OAK-D Point Cloud,Flatface"'
    elif [[ -z $others ]] && { [[ ! -d /sys/module/v4l2loopback ]] || [[ -f $CONF ]]; }; then
        options='devices=1 video_nr=21 exclusive_caps=1 card_label="Flatface"'
        echo v4l2loopback > "$LOAD"  # load at boot
    else
        echo "v4l2loopback is already in use here, so nothing was changed." >&2
        echo "See 'Already using v4l2loopback?' in the README to add Flatface by hand." >&2
        exit 1
    fi
    printf '# Added by flatface\noptions v4l2loopback %s\n' "$options" > "$CONF"
else
    rm -f "$CONF" "$LOAD"
fi

# The driver only reads its options when loaded, so reload it. On some laptops the
# built-in camera's relay service uses it too and has to pause for a moment.
if systemctl is-active --quiet v4l2-relayd; then
    restart_relay() { systemctl start v4l2-relayd; }
    trap restart_relay EXIT
    systemctl stop v4l2-relayd
fi
if [[ -d /sys/module/v4l2loopback ]] && ! modprobe -r v4l2loopback; then
    echo "The driver is in use. Close apps using a virtual camera (browser, Zoom, OBS)" >&2
    echo "and run this again, or just reboot: the config is saved." >&2
    exit 1
fi
modprobe v4l2loopback
sleep 1
if [[ ${1:-} != --remove ]] && ! grep -qsx Flatface /sys/class/video4linux/video*/name; then
    echo "The driver reloaded but the Flatface camera did not appear." >&2
    exit 1
fi
echo "Done."
