#!/usr/bin/env bash
# Fetch a small real-speech test corpus for objective evaluation.
#
# Source: CMU ARCTIC databases, Language Technologies Institute, Carnegie
# Mellon University, http://festvox.org/cmu_arctic/
# Licence (COPYING in every voice): "free for use for any purpose
# (commercial or otherwise)", BSD-style: keep the CMU copyright notice,
# mark modifications (here: resampled 16 kHz -> 48 kHz, nothing else),
# keep the authors' names. Copyright (c) 2003 Carnegie Mellon University.
#
# The audio is NOT stored in this repository. Layout produced under DIR:
#   test/{male,female}/<spk>_<utt>.wav   held-out evaluation speakers,
#        sentences arctic_a0001..a0030 (individual wav downloads)
#        male: bdl rms jmk awb ksp   female: slt clb
#   train/{male,female}/<spk>_<utt>.wav  gender-classifier training speakers,
#        sentences arctic_a0100..a0129 (other sentences, other speakers;
#        only available as per-speaker tarballs, streamed, 30 files kept)
#        male: ahw fem rxr   female: eey ljm lnh axb
#
# usage: scripts/fetch-corpus.sh DIR       (needs curl, tar, bzip2, ffmpeg)
set -euo pipefail
dir=${1:?usage: fetch-corpus.sh DIR}
base=http://festvox.org/cmu_arctic
n=30
mkdir -p "$dir/raw" "$dir/test/male" "$dir/test/female" "$dir/train/male" "$dir/train/female"

to48k() { # in out
    ffmpeg -loglevel error -y -i "$1" -ac 1 -ar 48000 -c:a pcm_s16le "$2"
}

test_spk() { # speaker gender
    local s=$1 g=$2
    curl -sfL "$base/cmu_arctic/cmu_us_${s}_arctic/COPYING" -o "$dir/raw/COPYING.$s"
    for i in $(seq -f %04g 1 $n); do
        local out="$dir/test/$g/${s}_a$i.wav"
        [ -s "$out" ] && continue
        curl -sfL "$base/cmu_arctic/cmu_us_${s}_arctic/wav/arctic_a$i.wav" -o "$dir/raw/tmp.wav"
        to48k "$dir/raw/tmp.wav" "$out"
    done
    echo "test $g $s"
}

train_spk() { # speaker gender
    local s=$1 g=$2 x="$dir/raw/$s"
    if [ "$(ls "$dir/train/$g/${s}_"*.wav 2>/dev/null | wc -l)" -ge $n ]; then
        return
    fi
    mkdir -p "$x"
    curl -sfL "$base/packed/cmu_us_${s}_arctic.tar.bz2" |
        tar -xj -C "$x" --wildcards --no-anchored "wav/arctic_a01[0-2]*.wav" '*COPYING*' 2>/dev/null || true
    local k=0
    for f in $(find "$x" -name 'arctic_a01*.wav' | sort); do
        k=$((k + 1))
        [ $k -gt $n ] && break
        to48k "$f" "$dir/train/$g/${s}_$(basename "$f" .wav | sed 's/arctic_//').wav"
    done
    echo "train $g $s ($k files)"
}

for s in bdl rms jmk awb ksp; do test_spk $s male; done
for s in slt clb; do test_spk $s female; done
for s in ahw fem rxr; do train_spk $s male; done
for s in eey ljm lnh axb; do train_spk $s female; done
rm -f "$dir/raw/tmp.wav"
echo "done: $dir"
