#!/bin/bash
# bench.sh <modell.gguf> : llama-bench 1 GPU / 2 GPU layer / row / tensor
M=$1; N=${M%.gguf}; O=/mnt/apps/messung/llama; mkdir -p $O
IMG=ghcr.io/ggml-org/llama.cpp:full-cuda
run() { # name, args...
  local name=$1; shift
  [ -s $O/$N.$name.jsonl ] && { echo "skip $name"; return 0; }
  echo "$(date +%T) $N $name: $*"
  sudo docker run --rm --gpus all --shm-size 2g -v /mnt/apps/modelle:/m:ro --entrypoint /app/llama-bench $IMG \
    -m /m/$M -fa on -p 512,2048 -n 128 -r 3 -o jsonl "$@" > $O/$N.$name.jsonl.tmp 2> $O/$N.$name.err
  local rc=$?
  if [ $rc -eq 0 ] && [ -s $O/$N.$name.jsonl.tmp ]; then mv $O/$N.$name.jsonl.tmp $O/$N.$name.jsonl; echo "  ok"; return 0; fi
  rm -f $O/$N.$name.jsonl.tmp; echo "  FEHLER rc=$rc: $(grep -i -m2 -e error -e 'out of memory' -e failed $O/$N.$name.err)"; return 1
}
for sm in layer tensor; do run 2gpu-$sm -ngl 99 -sm $sm; done
# eine Karte: erst voll, dann MoE-Experten teilweise/ganz in den RAM, dann Schichten
run 1gpu -ngl 99 -sm none -mg 0 -dev CUDA0 && exit 0
for c in 4 8 12 16 24 32 48 99; do run 1gpu-ncmoe$c -ngl 99 -ncmoe $c -sm none -dev CUDA0 && exit 0; done
# dichtes Modell: Teil-Offload ueber Schichtzahl
for n in 48 44 40 36 32 28 24; do run 1gpu-ngl$n -ngl $n -sm none -dev CUDA0 && exit 0; done
