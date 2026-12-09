#!/bin/bash
# q4-lauf.sh <strata|llama> <name> [schritte] : Qwen4-35B-A3B starten, messen (tempo quali bench), stoppen
# strata: Ultra-Paket, beide Karten angefragt, STRATA_Q4_NO_CHUNK=1 (Turing-Fehler #8425/#8467)
# llama : Unsloth UD-Q6_K, llama-server, beide Karten (SM=layer|tensor), 32K
eng=$1; name=$2; schritte=${3:-"tempo quali bench"}
K=$(sudo sed -n "s/^API_KEY=//p" /mnt/apps/strata/.env)
sudo docker rm -f strata q4llama >/dev/null 2>&1
echo "$(date +%T) $name start ($eng)"
if [ "$eng" = strata ]; then
  C=strata
  sudo docker run -d --name strata --gpus all -p 127.0.0.1:8080:8080 --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
    -v /mnt/apps/strata/data:/data -e FAMILY=qwen4-35b-a3b -e MODEL=Ultra -e PRESET=qwen4-ultra -e GPUS=0,1 \
    -e API_KEY=$K -e VISION=off -e TUNE=skip -e CONTEXT=32k -e STRATA_Q4_NO_CHUNK=1 ${STRATA_SET:+-e STRATA_SET="$STRATA_SET"} \
    ghcr.io/niko1221/strata:latest-cuda13 >/dev/null
  bereit() { sudo docker logs strata 2>&1 | grep -q "Strata is serving"; }
else
  C=q4llama
  sudo docker run -d --name q4llama --gpus all -p 127.0.0.1:8080:8080 --shm-size 2g -v /mnt/apps/modelle:/m:ro \
    --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp:full-cuda \
    -m /m/qwen4-q6/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf -ngl 99 -sm ${SM:-layer} -fa on -c 32768 -np 1 \
    --jinja --host 0.0.0.0 --port 8080 --api-key $K --alias qwen4-35b-a3b-ud-q6_k ${LLAMA_EXTRA:-} >/dev/null
  bereit() { curl -sf -H "Authorization: Bearer $K" http://127.0.0.1:8080/v1/models >/dev/null; }
fi
for i in $(seq 1 360); do
  sleep 10; bereit && break
  [ "$(sudo docker inspect -f {{.State.Status}} $C)" != running ] && { echo "  Container beendet"; sudo docker logs --tail 30 $C 2>&1; sudo docker rm $C >/dev/null; exit 1; }
done
echo "$(date +%T) $name bereit; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " ")"
for s in $schritte; do
  case $s in
    tempo) API_KEY=$K timeout 2400 python3 /mnt/apps/messung/apibench.py $name
           API_KEY=$K timeout 3600 python3 /mnt/apps/messung/prefill.py $name ;;
    quali) API_KEY=$K timeout 7200 python3 /mnt/apps/messung/quali/quali.py $name ;;
    bench) for l in $(seq 1 ${LAEUFE:-4}); do API_KEY=$K timeout 7200 python3 /mnt/apps/messung/agentcode/bench.py $name $l; done ;;
  esac
  [ "$(sudo docker inspect -f {{.State.Status}} $C)" != running ] && echo "  WARNUNG: Container lief nach $s nicht mehr"
done
sudo docker logs $C > /mnt/apps/messung/api/$name.server.log 2>&1
[ "$eng" = strata ] && sudo cp /mnt/apps/strata/data/state/strata/launch/qwen4-ultra.engine.log /mnt/apps/messung/api/$name.engine.log 2>/dev/null
sudo docker stop $C >/dev/null; sudo docker rm $C >/dev/null
echo "$(date +%T) $name fertig"
