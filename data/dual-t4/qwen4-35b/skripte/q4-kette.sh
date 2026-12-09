#!/bin/bash
# q4-kette.sh: nach dem Laden Strata Ultra, llama-bench UD-Q6_K, llama-server UD-Q6_K nacheinander messen
cd /mnt/apps/messung
until grep -q "alles geladen" q4-laden.log; do sleep 30; done
grep -q FEHLER q4-laden.log && { echo "Ladefehler, Abbruch"; exit 1; }
./q4-lauf.sh strata strata-qwen4-ultra-gpu01
mkdir -p llama/qwen4-q6
./bench.sh qwen4-q6/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf
./q4-lauf.sh llama llama-qwen4-q6-layer
echo "$(date +%T) KETTE FERTIG"
