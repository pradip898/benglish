#!/bin/bash
# Lets the Benglish site start the Whisper helper by itself. Nothing runs until you use English speech typing:
# macOS only holds port 47821, starts the helper on the first request, and the helper quits after 5 idle minutes or when you leave the site.
#   ./install.sh            set up
#   ./install.sh remove     undo
set -e
LABEL=com.benglish.whisper
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/Volumes/pradip_SSD/tools_for_AI/.venv_mlx/bin/python
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
if [ "$1" = remove ]; then rm -f "$PLIST"; echo "Removed."; exit 0; fi
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
cat > "$PLIST" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>$PY</string><string>-I</string><string>$HERE/whisper_helper.py</string></array>
  <key>Sockets</key><dict><key>Listener</key><dict>
    <key>SockNodeName</key><string>127.0.0.1</string><key>SockServiceName</key><string>47821</string>
    <key>SockFamily</key><string>IPv4</string></dict></dict>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/benglish-whisper.log</string>
</dict></plist>
XML
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Ready: the helper starts only when the site asks for it."
