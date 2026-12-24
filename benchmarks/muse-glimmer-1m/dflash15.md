# Muse Glimmer 1.5 at 256K and 512K with 3 or 15 draft tokens

**The two Tesla T4s decoded faster with 15 proposals. The Arc Pro B70 decoded faster with 3.** Both results held for each of the two documents at both context sizes. On the B70, the best setting in our [short lookup test](README.md#how-many-draft-tokens) lost its advantage on longer inputs.

[Per-request data](results.csv) · [Replay script](replay.py) · [Hardware and server flags](README.md#systems-and-limits)

## Decode speed

The limit is the maximum number of tokens DFlash-2 can propose at a time. Rates are arithmetic means of the two initial requests per setting, including reasoning tokens. Percentages use unrounded rates. Each T4 number covers the pair working together.

| System | Window | 3 proposals (tok/s) | 15 proposals (tok/s) | Change |
|---|---:|---:|---:|---:|
| 2 × T4 | 256K | 16.18 | **24.05** | +48.6% |
| 2 × T4 | 512K | 13.27 | **15.96** | +20.3% |
| B70 | 256K | **51.37** | 39.33 | −23.4% |
| B70 | 512K | **35.50** | 20.31 | −42.8% |

At 512K the T4 results were 13.73 and 12.81 tok/s with three proposals, then 15.22 and 16.69 with fifteen. The B70 went from 34.64 and 36.36 to 19.53 and 21.09 tok/s. Acceptance dropped on both systems. At 512K the T4s accepted 68.9% of proposed tokens with three and 28.0% with fifteen. The B70 accepted 66.6% and 23.8%. Acceptance alone cannot explain the difference between systems.

## Time to a complete answer

Times below are means in seconds for a loaded server with a fresh prompt. The total includes reading the input and writing the response. Output lengths varied with sampling.

| System | Window | Generation, 3 | Generation, 15 | Total, 3 | Total, 15 |
|---|---:|---:|---:|---:|---:|
| 2 × T4 | 256K | 36.0 | 24.9 | 729.8 | 725.8 |
| 2 × T4 | 512K | 46.1 | 37.2 | 2,031.2 | 2,055.9 |
| B70 | 256K | 11.2 | 13.2 | 325.8 | 328.3 |
| B70 | 512K | 20.1 | 26.9 | 878.8 | 886.9 |

The T4s saved about nine seconds generating the 512K answer but spent about 34 seconds longer processing the prompt. Prefill fell from 242.0 to 238.0 tok/s. The total went up by about 25 seconds over a roughly 34-minute request. Across the four comparisons, the change in total time was under 1.3% in either direction. With two runs per setting, treat small timing differences cautiously.

For long inputs on this B70 we would keep three proposals. On the T4 pair, fifteen is worth trying when output speed matters. For a single short lookup after reading a large document, the end-to-end benefit is small or absent.

## Accuracy and follow-ups

Each document contains 12 requested locations, including four whose earlier codes have been superseded. Two extra locations are absent. With 15 proposals, every initial response scored 14/14 and all eight follow-ups were correct. The three-proposal runs had one missed location on the T4 pair at 512K. A single miss gives little evidence about accuracy differences.

The table shows follow-up times in seconds for seeds 41 and 42 with 15 proposals and the preceding response in the conversation.

| Window | 2 × T4 | B70 |
|---|---:|---:|
| 256K | 11.9 / 13.0 | 5.6 / 8.7 |
| 512K | 18.8 / 15.4 | 10.6 / 11.1 |

All eight reused the long prompt. The earlier three-proposal T4 run included a [cache miss across midnight](README.md#follow-up-latency-and-the-midnight-cache-miss). We kept follow-ups separate from the initial requests.

## Repeat the test

We added 16 requests on 24 December 2026 and paired them with 16 from the previous series. The user-text SHA-256 and server prompt length matched for each pair. The chat template adds a date which can differ between sessions. These were separate runs, with no randomized order. The results describe a structured German lookup task on two different machines. They do not predict performance on arbitrary chat or coding workloads.

Use the [original setup](README.md#reproduce) with Muse Glimmer 1.5 30B UD-Q4_K_XL, DFlash-2 Q4_K_M and a Q8 KV cache. Keep batch 4,096 and microbatch 512. The T4s used CUDA layer split. The single external B70 used SYCL on the 80 Gbit/s port. The T4s peaked at 70 and 73 °C with zero recorded thermal slowdown. The B70 peaked at 71 °C on complete requests. Interrupted attempts that yielded the B70 to other workloads are excluded.

For each window start the server once with `--spec-draft-n-max 3` and once with `--spec-draft-n-max 15`. Warm up the model, then run both seeds. The script follows each initial request with a question.

| Window | `--ctx-size` | `--target` | Actual prompt tokens |
|---|---:|---:|---:|
| 256K | 262144 | 240000 | 240,140 / 240,169 |
| 512K | 524288 | 480000 | 480,154 / 480,147 |

```bash
# With the 256K server running
python3 replay.py --target 240000 --seed 41
python3 replay.py --target 240000 --seed 42

# After switching to the 512K server
python3 replay.py --target 480000 --seed 41
python3 replay.py --target 480000 --seed 42
```

Filter the CSV to `context` 262144 or 524288, `draft_max` 3 or 15 and `part` main or follow. Use `decode_tps` for generation speed and `elapsed_s` for the whole request. No 1M result with 15 proposals was measured.
