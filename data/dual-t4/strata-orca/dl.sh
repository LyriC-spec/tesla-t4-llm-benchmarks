#!/bin/bash
# Orca IQ3_XXS (gesperrtes HF-Repo). Token liegt in .hf_token (0600), wird nie ausgegeben.
R=https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF/resolve/d27c0a15447dd92ae7c90919352c6810496945b1
cd /mnt/apps/strata/orca-iq3_xxs
[ -s .hf_token ] || { echo "kein .hf_token" >> dl.log; exit 1; }
umask 077; H=$(mktemp); printf "Authorization: Bearer %s\n" "$(tr -d " \n\r" < .hf_token)" > $H
for i in 1 2; do
  f=Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-0000$i-of-00002.gguf
  ( curl -fsSL --retry 20 --retry-delay 5 -C - -H @$H -o $f "$R/$f" && echo "$(date +%T) $f $(stat -c %s $f)" >> dl.log || echo "$(date +%T) FEHLER $f" >> dl.log ) &
done
wait; rm -f $H
echo FERTIG >> dl.log
