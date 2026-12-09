#!/bin/bash
# hy4-lauf.sh <0|0,1> <name> [schritte] : Tencent Hy4-Flash SQ-128 über Strata (strata-hy4) starten, messen, stoppen
# Modell liegt fertig unter /mnt/apps/strata/hy4-flash (MODEL_PATH, nur lesend); Kontext per CONTEXT (Standard 32k)
gpus=$1; name=$2; schritte=${3:-"tempo"}
K=$(sudo sed -n "s/^API_KEY=//p" /mnt/apps/strata/.env)
preset=hy4-$(echo $gpus | tr -d ,)
sudo docker rm -f strata q4llama >/dev/null 2>&1
echo "$(date +%T) $name start (GPUS=$gpus, CONTEXT=${CONTEXT:-32k})"
sudo docker run -d --name strata --gpus all -p 127.0.0.1:8080:8080 --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v /mnt/apps/strata/data:/data -v /mnt/apps/strata/hy4-flash:/hy4:ro \
  -e FAMILY=hy4-flash -e MODEL=SQ-128 -e MODEL_PATH=/hy4 -e PRESET=$preset -e GPUS=$gpus \
  -e API_KEY=$K -e VISION=off -e TUNE=skip -e CONTEXT=${CONTEXT:-32k} ${DRAFT:+-e DRAFTING=$DRAFT} ${STRATA_SET:+-e STRATA_SET="$STRATA_SET"} \
  -e STRATA_BF16_TC=1 \
  ghcr.io/niko1221/strata:latest-cuda13 >/dev/null
bereit() { sudo docker logs strata 2>&1 | grep -q "Strata is serving"; }
for i in $(seq 1 540); do
  sleep 10; bereit && break
  [ "$(sudo docker inspect -f {{.State.Status}} strata)" != running ] && { echo "  Container beendet"; sudo docker logs --tail 40 strata 2>&1; sudo docker logs strata > /mnt/apps/messung/api/$name.server.log 2>&1; sudo docker rm strata >/dev/null; exit 1; }
done
bereit || { echo "  nicht bereit nach 90 min"; sudo docker logs --tail 40 strata 2>&1; exit 1; }
echo "$(date +%T) $name bereit; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " "); RAM: $(free -g | awk '/Mem/{print $3" GiB belegt"}')"
for s in $schritte; do
  case $s in
    tempo) API_KEY=$K timeout 2400 python3 /mnt/apps/messung/apibench.py $name
           API_KEY=$K timeout 3600 python3 /mnt/apps/messung/prefill.py $name ;;
    quali) API_KEY=$K timeout 7200 python3 /mnt/apps/messung/quali/quali.py $name ;;
    bench) for l in $(seq 1 ${LAEUFE:-4}); do API_KEY=$K timeout 7200 python3 /mnt/apps/messung/agentcode/bench.py $name $l; done ;;
    lang)  API_KEY=$K timeout 3700 python3 /mnt/apps/messung/lang256.py $name ${ZEILEN:-5500} ;;
  esac
  [ "$(sudo docker inspect -f {{.State.Status}} strata)" != running ] && echo "  WARNUNG: Container lief nach $s nicht mehr"
done
sudo docker logs strata > /mnt/apps/messung/api/$name.server.log 2>&1
sudo cp /mnt/apps/strata/data/state/strata/launch/$preset.engine.log /mnt/apps/messung/api/$name.engine.log 2>/dev/null
sudo docker stop strata >/dev/null; sudo docker rm strata >/dev/null
echo "$(date +%T) $name fertig"
