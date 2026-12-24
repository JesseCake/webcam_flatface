#!/usr/bin/env bash
# Adds Flatface to your applications menu (this user only, no sudo).
#   ./install-launcher.sh --remove  takes it out again
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
entry=$data/applications/flatface.desktop
icon=$data/icons/hicolor/scalable/apps/flatface.svg

if [[ ${1:-} == --remove ]]; then
    rm -f "$entry" "$icon"
    echo "Removed the Flatface launcher."
    exit 0
fi
[[ -x $here/.venv/bin/python ]] || (cd "$here" && uv sync)
install -Dm644 "$here/flatface/assets/flatface.svg" "$icon"
mkdir -p "$(dirname "$entry")"
cat > "$entry" <<D
[Desktop Entry]
Type=Application
Name=Flatface
Comment=Your face as a flattened UV map, on a virtual webcam
Exec="$here/.venv/bin/python" -m flatface
Path=$here
Icon=$icon
Terminal=false
Categories=AudioVideo;Video;
Keywords=webcam;camera;face;filter;
StartupWMClass=Flatface
D
update-desktop-database "$(dirname "$entry")" 2>/dev/null || true
echo "Installed. Search for Flatface in your applications menu."
