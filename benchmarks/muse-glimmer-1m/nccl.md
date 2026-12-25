# Does NCCL help two Tesla T4s run Muse Glimmer 1.5?

**We would keep internal AllReduce for tensor split on this machine.** Switching to NCCL changed mean decode throughput by **+2.7% at 128K, −0.7% at 256K and −5.8% at 512K**. The slowest 512K NCCL run also missed a code. With only two documents per length and different temperatures across runs, these results cannot establish a general speed or accuracy penalty.

For a new long document followed by a short answer, **layer split finished first at all three lengths**. Both tensor modes generated tokens faster once the document had been processed.

[Experimental DFlash-2 fix and results](dflash-mirror.md) · [36 requests (CSV)](nccl.csv) · [Separate repeat (CSV)](nccl-repeat.csv) · [Replay script](replay.py) · [Earlier build without NCCL](fp16.md)

## Same binary, three configurations

We built llama.cpp b13537 with NCCL support and tested the following modes on 24–25 December 2026.

* **Layer** splits consecutive groups of layers between the cards. The log confirmed pipeline parallelism. This is the reference for a different way of splitting work.
* **Tensor, internal** splits work inside layers and combines partial results using llama.cpp's internal two-GPU AllReduce pipeline.
* **Tensor, NCCL** uses the same tensor split with NVIDIA's collective communication library. Both ranks completed initialization in all three windows. The log showed `via SHM/direct/direct` in both directions. The results describe this shared-memory transport on our host. We did not force a peer-to-peer route.

The NCCL comparison is between the two **tensor** rows for each window. All three modes used the same quantized model weights (`UD-Q4_K_XL`), **FP16 for both K and V**, one slot and no speculative decoding. Layer and internal baselines were measured again with the same executable.

## Initial requests

Each row is the arithmetic mean of two uncached requests. Decode includes reasoning tokens. Time covers the first complete response, including prompt processing and generation. GPU energy includes input preparation and token counting and excludes the rest of the machine. Scores are shown in seed order (41 / 42), each out of 14.

| Window | Mode | Prefill (tok/s) | Decode (tok/s) | Elapsed (s) | Both GPUs (Wh) | Scores |
|---|---|---:|---:|---:|---:|---:|
| 128K | Layer | 478.33 | 14.96 | 295.04 | 10.64 | 14 / 14 |
| 128K | Tensor, internal | 392.64 | 16.92 | 342.43 | 12.51 | 14 / 14 |
| 128K | Tensor, NCCL | 407.11 | **17.39** | 328.31 | 12.02 | 14 / 14 |
| 256K | Layer | 381.74 | 13.41 | 680.46 | 24.54 | 14 / 14 |
| 256K | Tensor, internal | 318.84 | **16.07** | 795.60 | 28.83 | 14 / 14 |
| 256K | Tensor, NCCL | 323.21 | 15.96 | 781.28 | 28.29 | 14 / 14 |
| 512K | Layer | 263.43 | 11.05 | 1,886.07 | 67.70 | 14 / 14 |
| 512K | Tensor, internal | 236.11 | **15.28** | 2,074.97 | 74.96 | 14 / 14 |
| 512K | Tensor, NCCL | 232.75 | 14.39 | 2,110.03 | 75.91 | 13 / 14 |

Window sizes were 131,072, 262,144 and 524,288 tokens. Actual initial inputs were 120,134 / 120,160, 240,140 / 240,169 and 480,154 / 480,147 tokens respectively. All six document hashes and prompt counts matched across the three modes. We calculated percentages before rounding.

At 512K, the two NCCL runs decoded at **13.61 and 15.17 tok/s**. The internal runs both rounded to **15.28 tok/s**. Peak temperatures in those NCCL runs reached 79 °C on the hotter card, versus 75 °C for internal. We observed no thermal slowdown. The tests were sequential, so differences in temperature, clock speeds or generated lengths could influence small margins. No single cause was isolated.

## Retrieval and cached follow-ups

Each document contained 12 current locker codes, four superseded codes and two locations with no entry. Muse retrieved **251 of 252 fields** across the 18 initial requests. All 18 follow-ups were correct and used the cached prefix. Each follow-up asked for one code. Different reasoning lengths affected elapsed time.

| Window | Layer mean (s) | Tensor, internal mean (s) | Tensor, NCCL mean (s) |
|---|---:|---:|---:|
| 128K | 19.07 | 7.67 | 9.08 |
| 256K | 15.13 | 10.19 | 13.78 |
| 512K | 16.60 | 16.38 | 17.98 |

The 512K NCCL run with seed 41 returned `Moosburg=FEHLT` for an entry containing `756315`, about 54% of the way through the synthetic document by character count. The follow-up asked about a different location. A fresh NCCL server with the same seed and document produced the identical answer, again 13/14, at 15.35 tok/s versus 13.61 initially. Layer and internal AllReduce retrieved that code on their first runs. This is a repeatable miss on one input with this configuration. It does not demonstrate a defect in NCCL. The repeat is separate from all means and scores above.

## Why DFlash-2 aborted with tensor split

At a 128K window, the default DFlash-2 placement failed during startup with limits of 3 and 15 draft tokens. We reproduced the failure with NCCL and again with all six draft layers on CUDA0 via `--spec-draft-device CUDA0`. Both GGUFs had already loaded. The earlier [non-NCCL build](fp16.md) hit the same assertion.

A separate diagnostic build logged the operation immediately before the existing assertion. The check stayed in place. The timing runs used unmodified source.

```text
DIAG op=TOP_K name=node_630 src=result_output src_op=MUL_MAT ne=202048,2,1,1 axis=0
```

This draft GGUF has no `output.weight` or `token_embd.weight` of its own. [DFlash reuses the target's output projection](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/src/models/dflash.cpp#L320-L342). The [DFlash-2 selector](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/src/models/dflash2.cpp#L128-L144) asks for the 16 best candidates across the vocabulary. The incoming row of 202,048 scores was split on axis 0. In this build [TOP_K uses a row operation](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-backend-meta.cpp#L1154-L1157) that [rejects that split](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-backend-meta.cpp#L585-L589). Moving only the drafter leaves the shared output projection in the target. The immediate failure is a split-layout assertion. We saw no allocation failure at that point.

We also pinned both the drafter and `output.weight` to CUDA0. That configuration failed at `ggml-backend.cpp:1407` with an incompatible buffer. Placing the output on CPU with three proposals hit another assertion in `ggml-backend-meta.cpp:2268`. A separate [experimental patch and its 128K–512K measurements](dflash-mirror.md) keep a full copy of the output weight on each GPU. That configuration completed the tests.

**MTP** needs trained prediction layers. We tried `--spec-type draft-mtp --spec-draft-n-max 3` on this Muse GGUF. The server [rejected the MTP context](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/src/llama-context.cpp#L5029-L5035) because the model lacks those layers. For a tested speculative configuration, see [layer split with DFlash-2 and a Q8 KV cache](dflash15.md).

## Reproduce

Two Tesla T4s (16 GB, 70 W each, ECC off, PCIe 3.0 ×8 per GPU, no NVLink) on a Xeon D-1541 with 128 GB RAM, NVIDIA driver 580.173.02. GCC 12.2, CUDA toolkit 12.8 (nvcc 12.8.93), NCCL 2.27.5 from `nvidia-nccl-cu12` (library banner `2.27.5+cuda12.9`). Source [3e09b6332](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d/). The server reported 53/53 layers on the GPUs. The model SHA-256 is `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa`.

Build from the llama.cpp checkout with the NCCL include and library directories under `NCCL_ROOT`. Confirm that CMake found NCCL and that the CUDA backend links to `libnccl.so.2`.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
  -DNCCL_ROOT="$NCCL_ROOT" -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build --target llama-server
```

Use the [FP16 launch command and replay instructions](fp16.md#reproducing-the-comparison) with this build. Set `SPLIT=tensor` and export one of the following [AllReduce choices](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-cuda/ggml-cuda.cu#L1760-L1800) before starting each server.

```bash
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P,SHM
export NCCL_SOCKET_IFNAME='=lo' NCCL_RAS_ENABLE=0
export GGML_CUDA_ALLREDUCE=nccl     # or internal
```

For the layer control, unset `GGML_CUDA_ALLREDUCE` and set `SPLIT=layer`. Keep the template date at 2026-12-24 across midnight. For every fresh server we warmed up with arithmetic and a short journal (target 4,096, seed 43), then ran seeds 41 and 42, each followed immediately by its cached question. Order was NCCL → internal → layer at 128K, internal → layer → NCCL at 256K, and layer → NCCL → internal at 512K. The CSV uses `allreduce=none` for layer split. In a follow-up row, `prompt_n` is the number of newly processed tokens and `cached` is the reused prefix.
