#!/bin/bash
# Make the demo video for the README: docs/demo.mp4 and docs/demo.gif.
#
# Runs on the Mac Mini (it needs Xcode, the Simulator and the server).
# 1. Gets 2 minutes of a public meeting (AMI Meeting Corpus, ES2002a, CC BY 4.0).
# 2. Builds the app (Debug) and starts it in the Simulator in demo mode:
#    the file plays as if it were the mic, and a timer taps Listen, Explain,
#    Explain Everything, Stop, and opens the summary.
# 3. Records the Simulator screen and makes the mp4 and the GIF.
#
# The server must be running on 127.0.0.1:8765. The demo meeting is saved in the
# database like a real one, and Claude makes its summary (a few cents).
#
# Settings (all optional):
#   DEMO_DEVICE   Simulator name, for example "iPhone 17 Pro" (default: the first iPhone Pro)
#   DEMO_START    where the excerpt starts in the meeting, in seconds (default 60)
#   DEMO_LENGTH   excerpt length in seconds (default 120)
#   DEMO_SECONDS  how long to record (default: excerpt length + 75)
#   DEMO_AUDIO_DELAY  seconds from the start of the video to the first sound. The Simulator
#                 records no sound, so the meeting audio is added at the end. By default the
#                 script measures this (the app writes the moment it starts to play the file).
#   DEMO_ONLY_VIDEO=1  do not record again: only make the mp4 and GIF from the last recording
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$HOME/ListenExplainDemo"
SERVER="http://127.0.0.1:8765"
BUNDLE="com.muni.ListenExplain"
START="${DEMO_START:-60}"
LENGTH="${DEMO_LENGTH:-120}"
SECONDS_TO_RECORD="${DEMO_SECONDS:-$((LENGTH + 75))}"
AMI_URL="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/ES2002a.Mix-Headset.wav"

mkdir -p "$WORK"

if [ "${DEMO_ONLY_VIDEO:-0}" != "1" ]; then

echo "== 1. Meeting audio"
if [ ! -f "$WORK/ES2002a.wav" ]; then
    curl -fL --progress-bar -o "$WORK/ES2002a.wav" "$AMI_URL"
fi
# 16 kHz, mono, 16-bit, with a plain 44-byte WAV header (the demo mic skips 44 bytes).
ffmpeg -y -loglevel error -ss "$START" -t "$LENGTH" -i "$WORK/ES2002a.wav" \
    -ac 1 -ar 16000 -c:a pcm_s16le -map_metadata -1 -fflags +bitexact -flags:a +bitexact \
    "$WORK/demo.wav"

echo "== 2. Server"
if ! curl -fs "$SERVER/health" >/dev/null; then
    echo "The server does not answer at $SERVER. Start it first (see ops/README.md)."
    exit 1
fi

echo "== 3. Build the app"
DEVICE="${DEMO_DEVICE:-$(xcrun simctl list devices available | grep -oE 'iPhone [0-9]+ Pro' | head -1)}"
if [ -z "$DEVICE" ]; then
    echo "No iPhone Simulator found. Set DEMO_DEVICE, for example DEMO_DEVICE=\"iPhone 16\"."
    exit 1
fi
echo "Simulator: $DEVICE"
xcodebuild -quiet -project "$ROOT/ios/ListenExplain/ListenExplain.xcodeproj" \
    -scheme ListenExplain -configuration Debug \
    -destination "platform=iOS Simulator,name=$DEVICE" \
    -derivedDataPath "$WORK/build" build
APP="$WORK/build/Build/Products/Debug-iphonesimulator/ListenExplain.app"

echo "== 4. Simulator"
xcrun simctl boot "$DEVICE" 2>/dev/null || true
# Simulator.app lives inside Xcode, so "open -a Simulator" does not always find it.
open "$(xcode-select -p)/Applications/Simulator.app" || open -a Simulator || true
xcrun simctl bootstatus "$DEVICE" -b >/dev/null
xcrun simctl ui "$DEVICE" appearance light
xcrun simctl status_bar "$DEVICE" override --time 9:41 --batteryState charged \
    --batteryLevel 100 --cellularBars 4 --wifiBars 3
xcrun simctl terminate "$DEVICE" "$BUNDLE" 2>/dev/null || true
xcrun simctl install "$DEVICE" "$APP"
xcrun simctl privacy "$DEVICE" grant microphone "$BUNDLE" || true
sleep 2

echo "== 5. Record ($SECONDS_TO_RECORD s)"
rm -f "$WORK/raw.mov" "$WORK/demo.wav.started" "$WORK/recorder.log"
now() { python3 -c 'import time; print(time.time())'; }
xcrun simctl io "$DEVICE" recordVideo --codec h264 --force "$WORK/raw.mov" >"$WORK/recorder.log" 2>&1 &
RECORDER=$!
until grep -q "Recording started" "$WORK/recorder.log"; do sleep 0.05; done
now >"$WORK/recording.started"
sleep 2
xcrun simctl launch "$DEVICE" "$BUNDLE" \
    -demoWav "$WORK/demo.wav" -demoScript -serverURL "$SERVER"
sleep "$SECONDS_TO_RECORD"
kill -INT "$RECORDER"
wait "$RECORDER" || true
xcrun simctl status_bar "$DEVICE" clear
fi

if [ ! -f "$WORK/raw.mov" ] || [ ! -f "$WORK/demo.wav" ]; then
    echo "No recording yet. Run the script once without DEMO_ONLY_VIDEO."
    exit 1
fi

echo "== 6. Video and GIF"
# The meeting sound starts when the app starts to play the file.
if [ -n "${DEMO_AUDIO_DELAY:-}" ]; then
    AUDIO_DELAY="$DEMO_AUDIO_DELAY"
elif [ -f "$WORK/demo.wav.started" ] && [ -f "$WORK/recording.started" ]; then
    AUDIO_DELAY=$(awk -v a="$(cat "$WORK/demo.wav.started")" -v b="$(cat "$WORK/recording.started")" \
        'BEGIN { printf "%.2f", a - b }')
else
    AUDIO_DELAY=4.5
fi
echo "Sound starts at $AUDIO_DELAY s"
DELAY_MS=$(awk "BEGIN { printf \"%d\", $AUDIO_DELAY * 1000 }")
ffmpeg -y -loglevel error -i "$WORK/raw.mov" -i "$WORK/demo.wav" \
    -map 0:v -map 1:a -af "adelay=${DELAY_MS}:all=1" \
    -vf "scale=590:-2" -c:v libx264 -crf 28 -pix_fmt yuv420p \
    -c:a aac -b:a 64k -movflags +faststart \
    "$ROOT/docs/demo.mp4"
# The GIF: the first 60 s at double speed, small and light enough for the README.
ffmpeg -y -loglevel error -t 60 -i "$WORK/raw.mov" \
    -vf "setpts=0.5*PTS,fps=6,scale=300:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer" \
    "$ROOT/docs/demo.gif"

ls -la "$ROOT/docs/demo.mp4" "$ROOT/docs/demo.gif"
echo "Done. Watch docs/demo.mp4 before you commit it."
