#!/bin/bash
# q38-kette.sh : Qwen3.8-27B auf einer und zwei T4 in mehreren Stufen
cd /mnt/apps/messung
IDX="--ctx-size 49152 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 2 --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 64 -ub 256 -b 256 -ctk q8_0 -ctv q8_0"
B70="--ctx-size 131072 --spec-type draft-mtp --spec-draft-n-max 3 -b 4096 -ub 1024 -ctk f16 -ctv f16"
until [ -e /mnt/apps/modelle/Qwen3.8-27B-UD-IQ4_XS.gguf ]; do sleep 30; done
./q38-lauf.sh q38-iq4xs-1karte-idx       Qwen3.8-27B-UD-IQ4_XS.gguf 0   $IDX
./q38-lauf.sh q38-iq4xs-2karten-tp-idx   Qwen3.8-27B-UD-IQ4_XS.gguf 0,1 -sm tensor $IDX
./q38-lauf.sh q38-iq4xs-2karten-tp-128k  Qwen3.8-27B-UD-IQ4_XS.gguf 0,1 -sm tensor $B70
./q38-lauf.sh q38-q5km-2karten-tp-128k   Qwen3.8-27B-UD-Q5_K_M.gguf 0,1 -sm tensor $B70
until grep -q -E "Q6_FERTIG|Q6_FEHLER" q6-dl.log; do sleep 30; done
grep -q Q6_FERTIG q6-dl.log && ./q38-lauf.sh q38-q6k-2karten-tp-128k Qwen3.8-27B-UD-Q6_K.gguf 0,1 -sm tensor $B70
./q38-lauf.sh q38-q5km-2karten-tp-128k-ohnemtp Qwen3.8-27B-UD-Q5_K_M.gguf 0,1 -sm tensor --ctx-size 131072 -b 4096 -ub 1024 -ctk f16 -ctv f16
echo "KETTE-ENDE"
