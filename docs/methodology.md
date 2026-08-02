# Methodology — and the mistake that nearly poisoned the data

## The procedure

For every configuration:

1. Start `llama-server` fresh in a container with the flags under test.
2. Poll `/health` until it returns 200.
3. **Two warm-up calls with a prompt of the size to be measured** (~1800 tokens
   here), results discarded.
4. Three measured calls, `cache_prompt: false`, slightly varied prompt text so
   the prompt cache cannot shortcut them.
5. Report the median of the three, and the individual values so readers can
   judge the spread.

Timings come from llama.cpp's own `timings` object in the response
(`prompt_per_second`, `predicted_per_second`), not from wall-clock measurement.
That excludes network and client overhead.

VRAM is read with `nvidia-smi --query-gpu=memory.used` after the server is up,
before the measurement, with no other process on the card.

## The mistake

Our first benchmark matrix warmed up with a **5-token** call and then measured a
**1800-token** prompt. CUDA compiles and caches its execution graphs per batch
shape on first encounter, so the first large prompt paid a one-time cost that
landed entirely in the measurement.

The resulting numbers looked plausible. They were not:

| Configuration | Bad run | Correct run |
|---|---:|---:|
| flash attention off — generation | 20.9 tok/s | 32.7 tok/s |
| flash attention on — generation | 33.0 tok/s | 32.6 tok/s |
| KV cache f16 — generation | 33.1 tok/s | 33.1 tok/s |
| KV cache q8_0 — generation | 11.9 tok/s | 33.0 tok/s |
| KV cache q4_0 — generation | 16.6 tok/s | 32.1 tok/s |

Two conclusions were drawn from that table and both were wrong: that flash
attention buys 50 % more generation speed (it buys none, only 220 MB of VRAM),
and that quantizing the KV cache costs two thirds of generation performance (it
costs nothing measurable). The second error was the more dangerous one — acting
on it would have meant giving up roughly 1 GB of VRAM at 64k context for no
reason at all.

**The tell was in the data.** Bad runs produced values that drifted between
repetitions; correct runs produce a spread under 1 %:

```
correct:   [927 921 918]   [913 912 913]   [660 661 659]
```

If your repetitions disagree by more than a percent or two, you are still
measuring warm-up, not the configuration.

A separate, harmless variant of the same effect: the very first request after a
container start takes ~20 s regardless of prompt size. That is the CUDA context
and graph build. Expect it, do not debug it, and never let it into a measurement.

## Prompt cache

llama.cpp reuses a prompt prefix it has already processed. In one early run the
same long prompt reported **4 tokens** instead of 1459 on the second call — the
cache had absorbed it. All measured runs therefore set `cache_prompt: false` and
vary the prompt text.

This matters beyond benchmarking. For agent stacks with a large fixed system
prompt, the prefix is processed once and reused afterwards — but only while it
stays byte-identical. Anything varying early in the prompt (a timestamp, an
updated memory block) invalidates it and the full cost returns on every turn.

## Test prompt

A German text of roughly 1800 tokens, built by repeating a sentence about
software modules, followed by a request to summarise. Deliberately mundane: the
goal was a stable, reproducible token count, not a meaningful task.

The choice of language turned out to matter more than expected. Tokenizers
disagree substantially on German — see the token counts in the main README.
Anyone reproducing this in English should expect different ratios between models.

## What was not measured

* **Answer quality.** Not scored, not compared, not implied.
* **Long-context behaviour.** Context sizes were tested for *fit and speed at a
  fixed prompt length*, never for whether a model still reasons well at 100k.
* **Concurrency.** Everything ran with `--parallel 1`. Batched serving has
  different characteristics entirely.
* **Sustained load.** Runs lasted seconds to minutes. Thermals were monitored
  (the GPU stayed at 55–60 °C, never throttled) but this is not a soak test.
