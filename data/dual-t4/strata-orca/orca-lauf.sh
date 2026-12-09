#!/bin/bash
# orca-lauf.sh <gpu0|gpu01> : Strata mit Orca IQ3_XXS (Konfig /mnt/apps/strata/data/orca/orca-<tag>.json) starten, messen, stoppen
tag=$1; name=strata-orca-iq3xxs-$tag${MODUS:+-$MODUS}; [ "$MODUS" = quali ] && name=strata-$tag
K=$(sudo sed -n "s/^API_KEY=//p" /mnt/apps/strata/.env)
sudo docker rm -f strata >/dev/null 2>&1
CFG=orca-$tag; [ "$MODUS" = quali ] && CFG=$tag
sudo rm -f /mnt/apps/strata/data/orca/ready-$tag
echo "$(date +%T) $name start"
sudo docker run -d --name strata --gpus all -p 127.0.0.1:8080:8080 --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v /mnt/apps/strata/data:/data -v /mnt/apps/strata/orca-iq3_xxs:/orca:ro -v /mnt/apps/strata/flashnext-q2_0:/models:ro -e API_KEY=$K \
  -e STRATA_ROUTE_TAIL_SKIP=0 -e STRATA_PIN_GUARD=2 -e STRATA_BF16_TC=1 -e STRATA_SELECT_SIMT=1 -e STRATA_IO_STATS=1 \
  -w /opt/strata/terminal --entrypoint /opt/strata/terminal/python/bin/python3 ghcr.io/niko1221/strata:latest-cuda13 \
  /opt/strata/terminal/serve/server.py --engine strata --config /data/orca/$CFG.json --host 0.0.0.0 --port 8080 --ready-file /data/orca/ready-$tag >/dev/null
for i in $(seq 1 360); do
  sleep 10
  [ -e /mnt/apps/strata/data/orca/ready-$tag ] && break
  [ "$(sudo docker inspect -f {{.State.Status}} strata)" != running ] && { echo "  Container beendet"; sudo docker logs --tail 30 strata; exit 1; }
done
echo "$(date +%T) $name bereit; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " ")"
if [ "$MODUS" = quali ]; then
  API_KEY=$K timeout 7200 python3 /mnt/apps/messung/quali/quali.py $name
elif [ "$MODUS" = 256k ]; then
  API_KEY=$K timeout 3700 python3 /mnt/apps/messung/lang256.py $name ${ZEILEN:-12250}
else
  API_KEY=$K timeout 2400 python3 /mnt/apps/messung/apibench.py $name
  API_KEY=$K timeout 3600 python3 /mnt/apps/messung/prefill.py $name
fi
sudo cp /mnt/apps/strata/data/orca/$CFG.engine.log /mnt/apps/messung/api/$name.engine.log
sudo docker logs strata > /mnt/apps/messung/api/$name.server.log 2>&1
sudo docker stop strata >/dev/null; sudo docker rm strata >/dev/null
echo "$(date +%T) $name fertig"
