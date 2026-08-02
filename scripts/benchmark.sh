#!/bin/bash
# Benchmark one llama.cpp configuration.
#
#   ./benchmark.sh "label" model.gguf 16384 [extra llama-server flags...]
#
# Starts a fresh container, waits for health, measures, prints one line.
# Adjust HOST and the models path for your machine.

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8082}
MODELS=${MODELS:-/mnt/nvme-tank/ai/models}
IMAGE=${IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}

label="$1"; model="$2"; ctx="$3"; shift 3

docker rm -f llama-bench >/dev/null 2>&1
docker run -d --name llama-bench --gpus all -p "$PORT:8080" \
    -v "$MODELS:/models:ro" "$IMAGE" \
    -m "/models/$model" --host 0.0.0.0 --port 8080 \
    --n-gpu-layers 99 --ctx-size "$ctx" --parallel 1 --jinja \
    -fa on -ctk q8_0 -ctv q8_0 "$@" >/dev/null 2>&1

for i in $(seq 1 180); do
    [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' "http://$HOST:$PORT/health")" = "200" ] && break
    docker ps -q -f name=llama-bench | grep -q . || break
    sleep 2
done

if [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' "http://$HOST:$PORT/health")" != "200" ]; then
    printf "  %-26s FAILED: %s\n" "$label" \
        "$(docker logs llama-bench 2>&1 | grep -ioE 'out of memory|failed to allocate[^,]*' | head -1)"
    exit 1
fi

vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
HOST=$HOST PORT=$PORT python3 "$(dirname "$0")/measure.py" "$label" "$vram"
