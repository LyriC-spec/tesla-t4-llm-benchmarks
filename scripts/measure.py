#!/usr/bin/env python3
"""Measure prefill and generation speed of a running llama-server.

    HOST=192.168.1.10 PORT=8080 ./measure.py "label" [vram_mb]

Warms up twice with a prompt of the size to be measured, then reports the
median of three runs. The warm-up is not optional: CUDA builds its execution
graphs per batch shape, and a short warm-up call does not cover a long prompt.
Skipping it produced errors of 50-65% in our own first attempt.

A spread under ~1% between the three runs means the measurement is warm.
Anything noisier means you are still measuring warm-up.
"""
import json, os, sys, statistics, urllib.request

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = os.environ.get("PORT", "8080")
BASE = "http://%s:%s" % (HOST, PORT)

label = sys.argv[1] if len(sys.argv) > 1 else "run"
vram = sys.argv[2] if len(sys.argv) > 2 else "-"

# Repetition count tuned for ~1800 tokens on most tokenizers.
REPS = int(os.environ.get("REPS", "120"))


def prompt_of(seed):
    # Vary the text slightly so the prompt cache cannot shortcut a run.
    return ("Module %d communicates with other components through defined "
            "interfaces. " % seed) * REPS + "\n\nSummarise the above."


def call(prompt, n_predict):
    req = urllib.request.Request(
        BASE + "/completion",
        data=json.dumps({
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.7,
            "cache_prompt": False,     # otherwise a repeated prefix is free
        }).encode(),
        headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read()).get("timings", {})


# Warm up at the size we are about to measure, twice. Results discarded.
for seed in (900, 901):
    call(prompt_of(seed), 8)

prefill, generation, ntok = [], [], 0
for seed in range(1, 4):
    t = call(prompt_of(seed), 40)
    prefill.append(t.get("prompt_per_second", 0))
    generation.append(t.get("predicted_per_second", 0))
    ntok = t.get("prompt_n", 0)

print("  %-24s %6s MB %6s tok %9.1f %9.1f   [%s]" % (
    label, vram, ntok,
    statistics.median(prefill), statistics.median(generation),
    " ".join("%.0f" % x for x in prefill)))
