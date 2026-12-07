#!/bin/bash
# Live path test through PipeWire without touching the user's devices:
# a temporary virtual source (pw-cat, priority 0) plays IN.wav, the engine
# runs headless on it, pw-record records the "Safyre Voice" virtual mic.
# All test nodes belong to the processes started here and vanish with them.
# usage: scripts/live-test.sh IN.wav OUT.wav [preset]
set -euo pipefail
in=${1:?usage: live-test.sh IN.wav OUT.wav [preset]}
out=${2:?usage}
preset=${3:-natural}
bin=${SV_BIN:-$(dirname "$0")/../target/release/safyre-voice}
dur=$(python3 -c "import wave,sys
try:
  w=wave.open(sys.argv[1]); print(w.getnframes()/w.getframerate())
except Exception: print(12)" "$in")
tmp=$(mktemp --suffix=.wav)
# 1.5 s of leading silence so the engine and recorder can attach first
ffmpeg -loglevel error -y -i "$in" -af adelay=1500,apad=pad_dur=0.5 -ar 48000 -ac 1 "$tmp"
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -f "$tmp"; }
trap cleanup EXIT
# order matters: the session manager only honours target.object for nodes
# that already exist, so source -> engine -> recorder
pw-cat -p --target 0 --rate 48000 --channels 1 \
  -P '{ media.class=Audio/Source node.name=sv_live_test_src node.description="SV live test" priority.session=0 priority.driver=0 node.virtual=true }' \
  "$tmp" &
pids+=($!)
sleep 0.4
"$bin" --headless --preset "$preset" --input sv_live_test_src > "${SV_LOG:-/dev/null}" &
pids+=($!)
sleep 0.5
pw-record --target safyre_voice --rate 48000 --channels 1 --format f32 "$out" &
pids+=($!)
sleep "$(python3 -c "print($dur + 1.5)")"
cleanup
trap - EXIT
echo "recorded $out"
