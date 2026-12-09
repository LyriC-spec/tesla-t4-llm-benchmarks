#!/bin/bash
# Hy4-Flash SQ-128 + Engram + Vision, gepinnte Revision, mit SHA-256-Prüfung
set -u
REV=995bac227ab7e0d221772be641e2b5954a9fac06
D=/mnt/apps/strata/hy4-flash
mkdir -p $D && cd $D
B=https://huggingface.co/strata-engine/Hy4-Flash-Strata/resolve/$REV
curl -sfL -o SHA256SUMS.txt $B/SHA256SUMS.txt
curl -sfL -o README.md $B/README.md
for f in Hy4-Flash-Vision.strata Hy4-Flash-Engram-Q8.strata Hy4-Flash-SQ-128.strata; do
  echo "$(date +%T) start $f"
  curl -fL -C - --retry 20 --retry-delay 10 -s -o $f $B/$f || { echo "FEHLER $f"; exit 1; }
  echo "$(date +%T) fertig $f $(stat -c %s $f)"
done
echo "$(date +%T) pruefe"
grep -E "SQ-128|Engram|Vision" SHA256SUMS.txt | sha256sum -c - && echo ALLES_OK
