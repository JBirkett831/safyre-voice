#!/bin/bash
# Neural mode through PipeWire without touching the user's devices or
# settings: a temporary virtual source (pw-cat, priority 0) loops IN.wav
# (or the synthetic male vowels with --synth), the engine runs headless with
# neural=true on it for 20 s, then the last neural status line is printed
# (state, late, rt, chunk compute, margin quantum, latency, xruns, drops).
# Settings go to a temporary XDG_CONFIG_HOME; the model is read from the
# usual models dir. All test nodes vanish with the processes started here.
# SV_OUT=FILE keeps the virtual-mic recording; SV_ALL=1 prints every
# status line; SV_SECONDS changes the run length.
# usage: scripts/neural-headless.sh IN.wav | --synth
set -euo pipefail
in=${1:?usage: neural-headless.sh IN.wav | --synth}
secs=${SV_SECONDS:-20}
bin=${SV_BIN:-$(dirname "$0")/../target/release/safyre-voice}
work=$(mktemp -d)
pids=()
cleanup() {
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
  rm -rf "$work"
}
trap cleanup EXIT
if [ "$in" = --synth ]; then
  "$bin" --synth "$work/synth.wav" > /dev/null
  in=$work/synth.wav
fi
# 1.5 s of leading silence so the engine can attach, then the file looped
# for the whole run
ffmpeg -loglevel error -y -stream_loop -1 -i "$in" -t "$((secs + 2))" \
  -af adelay=1500 -ar 48000 -ac 1 "$work/src.wav"
# order matters: the session manager only honours target.object for nodes
# that already exist, so source -> engine
pw-cat -p --target 0 --rate 48000 --channels 1 \
  -P '{ media.class=Audio/Source node.name=sv_neural_test_src node.description="SV neural test" priority.session=0 priority.driver=0 node.virtual=true }' \
  "$work/src.wav" &
pids+=($!)
sleep 0.4
mkdir -p "$work/config"
XDG_CONFIG_HOME=$work/config "$bin" --headless --quiet --set neural=true \
  --input sv_neural_test_src --seconds "$secs" > "$work/log" 2>&1 &
engine=$!
pids+=($engine)
sleep 0.5
# a consumer on the virtual mic, as an app would be
pw-record --target safyre_voice --rate 48000 --channels 1 --format f32 "$work/out.wav" &
rec=$!
pids+=($rec)
wait "$engine" || true
kill "$rec" 2>/dev/null || true
wait "$rec" 2>/dev/null || true # finishes the wav header
if [ -n "${SV_OUT:-}" ]; then cp "$work/out.wav" "$SV_OUT"; fi
grep -v "^neural " "$work/log" | grep -v '^Safyre Voice running' || true
grep "^neural " "$work/log" | if [ -n "${SV_ALL:-}" ]; then cat; else tail -n 1; fi
