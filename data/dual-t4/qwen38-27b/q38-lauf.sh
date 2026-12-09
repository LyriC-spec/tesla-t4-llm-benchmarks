#!/bin/bash
# q38-lauf.sh <name> <datei> <0|0,1> <llama-server-args...> : Qwen3.8-27B mit llama-server starten, apibench + prefill, stoppen
name=$1; datei=$2; gpus=$3; shift 3
K=$(sudo sed -n "s/^API_KEY=//p" /mnt/apps/strata/.env)
sudo docker rm -f strata q4llama q38 >/dev/null 2>&1
echo "$(date +%T) $name start ($datei, GPU $gpus): $*"
sudo docker run -d --name q38 --gpus "\"device=$gpus\"" --shm-size 2g -p 127.0.0.1:8080:8080 -v /mnt/apps/modelle:/m:ro \
  --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp:full-cuda \
  -m /m/$datei --alias qwen38 -ngl 99 --fit off --parallel 1 -fa on --jinja --host 0.0.0.0 --port 8080 --api-key $K "$@" >/dev/null
for i in $(seq 1 120); do
  sleep 5; curl -sf -m 3 http://127.0.0.1:8080/health >/dev/null && break
  [ "$(sudo docker inspect -f {{.State.Running}} q38)" != true ] && { echo "  START-FEHLER: $(sudo docker logs q38 2>&1 | grep -i -m3 -E 'error|out of memory|failed' | tr '\n' ' ')"; sudo docker logs q38 > /mnt/apps/messung/api/$name.server.log 2>&1; sudo docker rm q38 >/dev/null; exit 1; }
done
echo "$(date +%T) $name bereit; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " ")"
API_KEY=$K timeout 2400 python3 /mnt/apps/messung/apibench.py $name
API_KEY=$K timeout 3600 python3 /mnt/apps/messung/prefill.py $name
[ -n "$QUALI" ] && API_KEY=$K timeout 7200 python3 /mnt/apps/messung/quali/quali.py $name
sudo docker logs q38 > /mnt/apps/messung/api/$name.server.log 2>&1
sudo docker rm -f q38 >/dev/null
echo "$(date +%T) $name fertig"
