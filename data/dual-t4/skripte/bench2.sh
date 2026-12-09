#!/bin/bash
# bench2.sh <modell.gguf> <name> <args...> : eine Einzelmessung, Ergebnis wie bench.sh
M=$1; N=${M%.gguf}; name=$2; shift 2; O=/mnt/apps/messung/llama
[ -s $O/$N.$name.jsonl ] && { echo "skip $N $name"; exit 0; }
echo "$(date +%T) $N $name: $*"
sudo docker run --rm --gpus all --shm-size 2g -v /mnt/apps/modelle:/m:ro --entrypoint /app/llama-bench ghcr.io/ggml-org/llama.cpp:full-cuda \
  -m /m/$M -fa on -p 512,2048 -n 128 -r 3 -o jsonl "$@" > $O/$N.$name.jsonl.tmp 2> $O/$N.$name.err
if [ $? -eq 0 ] && [ -s $O/$N.$name.jsonl.tmp ]; then mv $O/$N.$name.jsonl.tmp $O/$N.$name.jsonl; echo "  ok"; exit 0; fi
rm -f $O/$N.$name.jsonl.tmp; echo "  FEHLER: $(grep -i -m1 -e error -e 'out of memory' $O/$N.$name.err)"; exit 1
