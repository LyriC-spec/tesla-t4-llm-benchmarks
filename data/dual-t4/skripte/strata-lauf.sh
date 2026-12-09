#!/bin/bash
# strata-lauf.sh <messname> <preset> <modellordner|-> <env...>  : Strata starten, warten, messen, stoppen
name=$1; preset=$2; mp=$3; shift 3
K=$(sudo sed -n "s/^API_KEY=//p" /mnt/apps/strata/.env)
E=(); for e in "$@"; do E+=(-e "$e"); done
V=(); [ "$mp" != "-" ] && V=(-v "$mp:/models:ro" -e MODEL_PATH=/models)
sudo docker rm -f strata >/dev/null 2>&1
echo "$(date +%T) $name start: $*"
sudo docker run -d --name strata --gpus all -p 127.0.0.1:8080:8080 --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v /mnt/apps/strata/data:/data "${V[@]}" -e PRESET=$preset -e API_KEY=$K -e VISION=off -e TUNE=skip -e CONTEXT=32k "${E[@]}" \
  ghcr.io/niko1221/strata:latest-cuda13 >/dev/null
for i in $(seq 1 180); do
  sleep 10
  sudo docker logs --tail 5 strata 2>&1 | grep -q "Strata is serving" && break
  [ "$(sudo docker inspect -f {{.State.Status}} strata)" != running ] && { echo "  Container beendet"; sudo docker logs --tail 20 strata; exit 1; }
done
echo "$(date +%T) $name bereit; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " ")"
sudo docker logs strata 2>&1 | grep -i -E "Main:|Helper:|cards" | tail -2
API_KEY=$K timeout 1500 python3 /mnt/apps/messung/apibench.py $name
sudo tail -40 /mnt/apps/strata/data/state/strata/launch/$preset.engine.log > /mnt/apps/messung/api/$name.engine.log 2>/dev/null
sudo grep -c "engine started" /mnt/apps/strata/data/state/strata/launch/$preset.engine.log | sed "s/^/  Engine-Starts im Log: /"
sudo docker stop strata >/dev/null; sudo docker rm strata >/dev/null
echo "$(date +%T) $name fertig"
