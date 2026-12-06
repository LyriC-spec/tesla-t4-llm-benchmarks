# Memory budget: running a 16 GB card at the limit

Every entry in the current config runs within 100–500 MiB of the 15,929 MiB
the T4 offers with ECC off. These are the rules we learned getting there,
mostly by crashing.

## 1. Idle free VRAM is not your budget

After loading, `nvidia-smi` shows weights, KV cache and *one* compute buffer. It
does not show what the first long prompt will need.

* **Gemma 4 26B QAT, 64K, ECC on, nothing offloaded:** loaded with ~315 MiB free,
  then died in `ggml_cuda_graph_evaluate_and_capture`. The CUDA graph capture
  needs memory that idle usage does not show.
* **Ornith 1.5 35B-A3B, 128K, `--n-cpu-moe 12`:** loaded with 455 MiB free, short
  prompts fine, then `CUDA error: out of memory` on an 18,617-token prompt. The
  server died; llama-swap restarted it immediately, so the client only saw a
  502. With 14 offloaded layers it ran.

**Rule:** after every change to context, batch size or offload, send a prompt
close to the context limit and watch the peak.

## 2. Batch size sets the compute buffer

Gemma 26B at 128K, nothing offloaded:

| `-ub` / `-b` | compute buffer | result |
|---|---:|---|
| 512 / 2048 (default) | 705 MiB | loads, OOM at the first long prompt |
| 256 / 256 | 608 MiB | runs, peak 15,841 of 15,929 MiB |

Smaller batches cost prefill speed (Gemma 128K read 413 tok/s with
`-ub 256`), but they are often the difference between running and not running.
Qwen3.8 27B with MTP at 48K also needs `-ub 256 -b 256`.

## 3. Speculative decoding brings its own memory

* Draft model or MTP head weights.
* Draft KV cache. Set its type separately with `-ctkd q8_0 -ctvd q8_0`, otherwise
  it defaults to f16.
* A second compute buffer for the draft context: ~525 MiB for Gemma 26B's MTP
  head (454 MiB with `-ub 256`).

Examples: Gemma 26B fits 96K plain but only 64K with its MTP head. Qwen3.8 27B
with MTP n-max 3 at 48K was 73 MiB short; n-max 2 runs.

## 4. Do not trust `--fit` near the limit

`--fit` (on by default in recent builds) picks a layer split from **idle** free
memory and a safety margin.

* Gemma 128K with `--fit on`: it demanded 1,024 MiB headroom and silently moved
  parts of four expert layers to system RAM.
* Ornith 1.5 35B: `--fit-target 450` left 1,011 MiB free at 31.5 tok/s; tuned by
  hand with 12 layers it left 467 MiB at 34.4 tok/s.
* With `--n-gpu-layers 99` set explicitly, fitting is disabled anyway
  ("n_gpu_layers already set by user").

`--fit` is a good way to get a new model running. Once tuned by hand, write
`--fit off` into the entry so a future build cannot change the split.

## 5. Useful constants (T4, llama.cpp b10xxx–b12xxx)

| Item | Value |
|---|---|
| Usable VRAM, ECC on / off | 14,912 / 15,929 MiB |
| One offloaded MoE expert layer, Gemma 26B and Ornith 35B | 408 MiB, very constant |
| KV `q8_0`, Gemma 26B | ~1 GB per 64K tokens |
| KV `q8_0`, Qwen3.8 27B dense | ~39 MiB per 1K tokens |
| Host RAM for offloaded experts | `--n-cpu-moe` × 408 MiB + 1–2 GB |
| Two models at once | does not fit (`failed to allocate compute pp buffers`) |

Host RAM right after loading looks too small because GGUF files are memory
mapped and pages arrive on the first real request.

## 6. Measuring memory honestly

* `docker stats` counts the page cache of the memory-mapped GGUF: we saw
  30.9 GB reported against 1.46 GB actually allocated (`anon` in the cgroup's
  `memory.stat`). Use `memory.stat` or `free -h` → *available*.
* On ZFS, the ARC caches model files on load (11.7 GiB after loading Gemma). Set
  `primarycache=metadata` on the models dataset. Load time stayed at ~20 s and
  the ARC stayed at 2 GiB.
* Some scripts print "free = 16,384 − used". That overstates headroom by the
  driver's 455 MiB reserve.
