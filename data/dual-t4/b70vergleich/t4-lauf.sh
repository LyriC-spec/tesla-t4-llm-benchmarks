#!/bin/bash
# t4-lauf.sh <tag> <llama-server-args...> : Qwen3.8 auf den T4 wie auf der B70 starten und die B70-MTP-Reihe (7 Prompts) fahren
TAG=$1; shift; D=/mnt/apps/messung/b70vergleich; cd $D
docker rm -f llama-t4 >/dev/null 2>&1
docker run -d --name llama-t4 --gpus all --shm-size 2g -p 127.0.0.1:18140:8080 -v /mnt/apps/modelle:/models:ro \
  --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp:full-cuda \
  -m /models/Qwen3.8-27B-UD-Q5_K_M.gguf --alias qwen38 \
  --batch-size 4096 --ubatch-size 1024 --gpu-layers all -fit off --parallel 1 --cache-ram 0 --no-context-shift \
  --flash-attn on --cache-type-k f16 --cache-type-v f16 --host 0.0.0.0 --port 8080 --jinja --temp 0 \
  --ctx-size 131072 "$@" >/dev/null
ok=0
for i in $(seq 1 180); do
  sleep 5; curl -sf -m 3 http://127.0.0.1:18140/health >/dev/null && { ok=1; break; }
  [ "$(docker inspect -f '{{.State.Running}}' llama-t4 2>/dev/null)" != true ] && break
done
docker logs llama-t4 > $D/$TAG.server.log 2>&1
if [ $ok != 1 ]; then echo "$(date +%T) $TAG START-FEHLER: $(grep -i -m3 -E 'error|out of memory|failed|abort' $D/$TAG.server.log | tr '\n' ' ')"; docker rm -f llama-t4 >/dev/null; echo "T4-ENDE $TAG"; exit 1; fi
echo "$(date +%T) $TAG geladen nach $((i*5)) s; $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
for p in prompts/*.txt; do
  ABTAST=instruct python3 anfrage.py qwen38 $p 700 http://127.0.0.1:18140 > /tmp/t4z.json
  python3 -c 'import json,sys;d=json.loads(open("/tmp/t4z.json").read());d["tag"]=sys.argv[1];print(json.dumps(d,ensure_ascii=False))' $TAG >> $D/ergebnis-t4.jsonl
  python3 -c 'import json;d=json.load(open("/tmp/t4z.json"));t=d.get("timings",{});print(d["prompt"],"pn",t.get("prompt_n"),"pps",round(t.get("prompt_per_second",0),1),"n",t.get("predicted_n"),"tps",round(t.get("predicted_per_second",0),1),"dn",t.get("draft_n"),"da",t.get("draft_n_accepted"),"fin",d.get("finish"),"err",d.get("error"))'
done
docker logs llama-t4 > $D/$TAG.server.log 2>&1
docker rm -f llama-t4 >/dev/null
echo "T4-ENDE $TAG"
