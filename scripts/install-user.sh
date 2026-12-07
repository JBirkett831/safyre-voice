#!/bin/bash
# Install a user-level launcher pointing at this checkout's release binary
# (nothing system-wide). Remove with: scripts/install-user.sh --remove
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
apps=${XDG_DATA_HOME:-$HOME/.local/share}/applications
icons=${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps
if [ "${1:-}" = "--remove" ]; then
  rm -f "$apps/safyre-voice.desktop" "$icons/safyre-voice.svg"
  exit 0
fi
mkdir -p "$apps" "$icons"
cp "$root/data/safyre-voice.svg" "$icons/safyre-voice.svg"
sed "s|^Exec=safyre-voice|Exec=$root/target/release/safyre-voice|" \
  "$root/data/safyre-voice.desktop" > "$apps/safyre-voice.desktop"
echo "installed $apps/safyre-voice.desktop -> $root/target/release/safyre-voice"
