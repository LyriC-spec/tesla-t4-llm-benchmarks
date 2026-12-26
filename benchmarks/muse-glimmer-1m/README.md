# Muse Glimmer 1.5 with DFlash-2 on two Tesla T4s and one Arc Pro B70

**Two 16 GB T4s processed more than a million input tokens in a single request.** Both documents fit a 1,048,576-token window with a Q8 KV cache. The pair took just under two hours per document, retrieved all 14 answers twice and answered both follow-ups correctly. Follow-ups took 30 and 44 seconds with the document cached. One external Arc Pro B70 completed the same initial requests in about 47½ minutes each. Mean decode throughput at this length was **9.64 tok/s for the T4 pair and 22.86 tok/s for the B70**.

[All 81 measured requests (CSV)](results.csv) · [Reproduce the test](replay.py) · [Earlier B70 test on a different document](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/benchmarks/muse-glimmer-1m)

[**3 vs 15 proposals at 256K and 512K**](dflash15.md) covers 16 additional requests and matches them to the three-proposal runs below.

## Reading a long document

We measured both systems on 23–24 December 2026 using the same two synthetic German maintenance logs at each length. The initial requests have matching user-text hashes and prompt counts across systems. We held DFlash-2 at three draft tokens and used `q8_0` for the target KV cache throughout this table. Time includes processing the prompt and generating the entire answer on an already loaded server. Each pair of scores follows seed order 41, 42.

Time, prefill and decode are arithmetic means of two runs. Rates are in tokens/s. Scores are out of 14 per run. T4 columns cover the pair.

| Input tokens | T4 s | B70 s | T4 prefill | B70 prefill | T4 decode | B70 decode | T4 score | B70 score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120,134 / 120,160 | 313.0 | 138.5 | 432.4 | 933.8 | 19.92 | 67.00 | 14 / 14 | 14 / 14 |
| 240,140 / 240,169 | 729.8 | 325.8 | 346.4 | 763.7 | 16.18 | 51.37 | 14 / 14 | 14 / 14 |
| 480,154 / 480,147 | 2031.2 | 878.8 | 242.0 | 559.3 | 13.27 | 35.50 | 13 / 14 | 14 / 14 |
| 1,001,328 / 1,001,331 | 7164.7 | 2853.1 | 141.3 | 353.9 | 9.64 | 22.86 | 14 / 14 | 14 / 14 |

At one million actual input tokens the T4 pair took 2.51 times as long as the B70. Mean GPU energy per initial request was 244.6 Wh on the pair and 209.6 Wh on the B70.

The document had twelve locations with six-digit codes. Four had an earlier, superseded code. Two more locations appeared only in the question. We awarded one point for each latest code or correct absence. As in the previous B70 test, each run needed at least 13/14. A repeat with a different seed changes the codes, assignments, filler and question order. Reusing the same seed across lengths keeps some values and assignments fixed.

Both systems passed all four sizes on these two documents. The only miss was on a T4 run at 480,154 tokens, where the model marked one present location as absent. All 16 follow-ups were correct. Two trials per size cannot establish a reliable maximum or a general accuracy rate. The earlier B70 experiment using private wiki text, a different host and a different build scored 13 and 12 at around 961K–971K. Keep that result separate.

## Follow-up latency and the midnight cache miss

Each follow-up asked for one updated code. We sent the conversation again with the visible answer and allowed prompt reuse. A follow-up can use the prior answer, so we scored it separately from retrieval. Times below are seconds in seed order.

| Approx. input | 2 × T4 | B70 |
|---|---:|---:|
| 120K | 12.0 / 9.8 | 3.2 / 3.6 |
| 240K | 705.4 / 16.5 | 3.7 / 4.3 |
| 480K | 23.5 / 15.7 | 6.2 / 6.2 |
| 1.001M | 30.2 / 43.8 | 16.6 / 10.2 |

The first 240K T4 request started before midnight local time. Its follow-up arrived after midnight. Only the first 39 tokens matched. The server reused zero tokens and processed 240,276 again. The same template with only the date changed from 23 to 24 December reproduced the first mismatch at zero-based offset 39. In the second run it reused 240,164 and processed 140. This is why the CSV reports cached and newly processed tokens separately. The date comes from the server clock, which used local time on the T4 host and UTC inside the B70 container. The system prefix can therefore differ even when the input document matches.

## How many draft tokens?

Three short inputs per setting (4,220–4,241 prompt tokens, 131,072 context). Values are medians, except acceptance which pools accepted and proposed tokens over the three runs. All 24 answers scored 14/14. The workload generates a repetitive list of codes, so acceptance and speed can be very different for prose, tools or code.

| Draft limit | T4 tok/s | B70 tok/s | T4 s | B70 s | T4 acceptance | B70 acceptance |
|---|---:|---:|---:|---:|---:|---:|
| Off | 16.44 | 32.77 | 38.39 | 17.81 | — | — |
| 3 | 25.20 | 85.05 | 27.97 | 9.47 | 77.3% | 80.9% |
| 6 | 21.26 | 112.52 | 33.18 | 8.03 | 68.3% | 68.8% |
| 15 | 50.59 | 141.02 | 17.90 | 7.18 | 41.7% | 39.8% |

On these short inputs a limit of 15 proposals gave the highest median decode rate on both systems. In the [256K and 512K follow-up with 15 proposals](dflash15.md), the T4 pair gained decode speed and the B70 lost speed compared with three proposals. Six proposals slowed the T4s relative to three even though they sped up the B70. The acceptance rate alone does not predict the fastest setting.

### Layer versus tensor split on the T4s

[Same-build NCCL comparison](nccl.md) · [Experimental DFlash-2 patch and long-context measurements](dflash-mirror.md). Replicating the shared output weight on both GPUs resolved the startup assertion in these tests.

[Follow-up with 176 requests](tensor-dflash.md) — At 512K, splitting DFlash-2 across both T4s reached **28.04 tok/s** versus **13.15 tok/s** with the draft on CUDA0 alone. Muse used tensor split in both cases. The new comparison includes a narrower patch and matched controls.

[Qwen4 UD-Q4_K_XL with IncoAI DFlash-2](qwen4-tp.md) reached **63.60 tok/s** with three proposals versus **46.51 tok/s** with the normal tensor split and speculation off. For 120K inputs and 150-token answers, the complete response arrived four seconds earlier with speculation off.

[Long-context comparison with FP16 KV at 128K, 256K and 512K](fp16.md) · [24 additional requests (CSV)](fp16.csv). With speculative decoding off, tensor split decoded faster at all three lengths and layer split finished the first response sooner.

In the short controls with an F16 KV cache and no drafter, the median rates were 17.14 tok/s for layer split and 20.13 tok/s for tensor split. Layer split with DFlash-2 at three proposals reached 23.96 tok/s. All nine short controls scored 14/14. Tensor split with DFlash-2 and F16 hit an assertion in `ggml-backend-meta.cpp` during the startup probe. We have no throughput result for that combination. The long Q8 tests in this report used layer split on the T4s.

## Systems and limits

* **T4 pair** — Xeon D-1541, 128 GB RAM, two Tesla T4s at 70 W each, ECC off, PCIe 3.0 ×8 per card, no NVLink. NVIDIA driver 580.173.02, official Ubuntu CUDA 12.8 build without NCCL. Both cards shared the layers. The server reported 53/53 target and 6/6 draft layers on GPU. The CUDA log also listed a 721.42 MiB CPU-mapped model buffer. At 1M the initial compute allocation failed with pipeline parallelism enabled. llama.cpp retried successfully without pipelining, still using both cards. The NVML high-water readings were about 14.2 and 15.2 GiB including reservations.
* **B70** — One 32 GB ASRock Intel Arc Pro B70, 275 W cap, external AG03 on the front 80 Gbit/s Thunderbolt 5 / USB4 v2 port of a Core Ultra 9 285HX system with 64 GB RAM. Patched SYCL v20 build. The first 1M attempt ended after 831,634 tokens logged. The OS reported a Thunderbolt disconnect and a failed GPU reset. The card recovered. The table excludes that attempt and three retries interrupted to free the card for other requests. Only complete responses count. This compares two running configurations, including their different hosts, builds and GPU links.
* **Common settings** — llama.cpp b13537 (`3e09b6332`), single slot, batch 4,096, microbatch 512, Flash Attention, medium reasoning, temperature 1, top-p 0.95, top-k 64, min-p 0. Context shift disabled. The target weights are UD-Q4_K_XL. **Q8 refers to the target KV cache.** We only ran the 1M workload at Q8. The draft model used its default cache settings.
* **Temperature and energy** — The two T4s peaked at 69 and 72 °C. Both NVIDIA thermal slowdown counters remained at zero. The B70 peaked at 71 °C in completed runs. GPU energy comes from both NVML counters summed or the Intel GPU energy counter. Sampling covers input construction, token-count calibration and the request, excluding model load. Different counters make small gaps hard to interpret. These are GPU readings and exclude host power. `elapsed_s` is the HTTP request duration. `monitored_s` is the energy interval. Decode throughput uses the server timing and includes reasoning tokens. The first model load and warm-up are excluded.

## Reproduce

Use the [Muse Glimmer 1.5 GGUF files](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) matching these SHA-256 digests.

```text
638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa  Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9  dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

With both GPUs free, start the CUDA server from the model directory. The 1M run has little spare VRAM. Check the log for actual placement and any allocation failures. A short query with a large window alone cannot confirm long-input performance.

```bash
llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --alias muse1.5 \
  --ctx-size 1048576 --batch-size 4096 --ubatch-size 512 \
  --gpu-layers all --split-mode layer --main-gpu 0 -fit off \
  --parallel 1 --cache-ram 0 --no-context-shift --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 18885 -lv 4 \
  --jinja --chat-template-kwargs '{"reasoning_effort":"medium"}' \
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 \
  --spec-type draft-dflash --spec-draft-n-max 3 \
  --spec-draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

For the SYCL build replace `--split-mode layer` with `--split-mode none --device SYCL0 --override-tensor token_embd.weight=SYCL0 --no-host`. We set `GGML_SYCL_FA_XMX_D256=1` and `GGML_SYCL_FA_XMX_D256_MIN_KV=65536` on the patched build. For the no-draft baseline omit all three `--spec-*` options. For other rows use the context and draft limit in the CSV.

Place `results.csv` next to `replay.py` and run Python 3.11 or later. Each replay uses the recorded row count and verifies the UTF-8 input hash. The original measurements used the server tokenizer to choose that count. The target is a lookup key, while `prompt_n` includes the template. The script prints the answer key locally and sends only the constructed task to the server.

```bash
python3 replay.py --target 1001000 --seed 41 --verify-only
python3 replay.py --target 1001000 --seed 41
python3 replay.py --target 1001000 --seed 42
```

Other targets are 4096, 120000, 240000 and 480000 with context sizes 131072, 131072, 262144 and 524288 respectively. Only the short target also uses seed 43. The script requests up to 1,536 generated tokens for the main request and 512 for the follow-up. Warm up each loaded server before timing. The main request disables prompt reuse. Follow-ups use the preceding visible answer. Their CSV hash refers to the parent document.
