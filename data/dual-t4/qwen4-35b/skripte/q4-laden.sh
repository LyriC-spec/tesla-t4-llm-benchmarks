#!/bin/bash
# q4-laden.sh: Qwen4-35B-A3B Ultra (.strata) und Unsloth UD-Q6_K laden, sha256 pruefen
set -u
lade() { # url ziel sha
  echo "$(date +%T) lade $2"
  sudo wget -q -c -O "$2" "$1" || { echo "FEHLER wget $2"; return 1; }
  s=$(sudo sha256sum "$2" | cut -d" " -f1)
  [ "$s" = "$3" ] && echo "$(date +%T) ok $2" || { echo "FEHLER sha $2"; return 1; }
}
M=/mnt/apps/strata/data/Strata-data/models/qwen4-35b-a3b
lade https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Ultra.strata $M/Qwen4-35B-A3B-Ultra.strata 63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438 \
  && echo "sha256 63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438" | sudo tee $M/Qwen4-35B-A3B-Ultra.strata.done >/dev/null
sudo mkdir -p /mnt/apps/modelle/qwen4-q6
U=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K
lade $U/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf /mnt/apps/modelle/qwen4-q6/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf 51a62faf719e54096d462a20aa7cb8061213bc5a875c6ba59697461ad3cf52f4
lade $U/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf /mnt/apps/modelle/qwen4-q6/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
echo "$(date +%T) alles geladen"
