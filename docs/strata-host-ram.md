# How much host RAM does one Tesla T4 need for Flash-Next?

On this machine, the Orca IQ3_XXS configuration kept essentially the same speed with a **64 GiB container limit**. At 16K input tokens, time to first token for Unsloth Q4 rose from 36 to 109 seconds. For Orca Q5 it rose from 33 to 172 seconds. For IQ3 the first token arrived after about 26 seconds in both cases.

These are historical single-card results from 17 October 2026. The [December measurements](strata-on-t4.md) use a different Strata release and include a second T4.

## Results at 32,768 tokens of configured context

Rates are tokens/s. TTFT is client time to first token in seconds. Peak memory is host RAM charged to the container, in GiB.

| Qwen3.8-Flash-Next variant | RAM limit | Peak | Decode | Prefill 4K | Prefill 16K | TTFT short | TTFT 4K | TTFT 16K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Orca IQ3_XXS | Uncapped | 54.07 | 20.9 | 427.6 | 610.9 | 1.454 | 9.491 | 26.352 |
| Orca IQ3_XXS | 64 GiB | 54.33 | 21.7 | 428.0 | 614.9 | 1.425 | 9.484 | 26.176 |
| Unsloth UD-Q4_K_XL | Uncapped | 79.37 | 17.8 | 291.1 | 445.6 | 1.810 | 13.896 | 36.109 |
| Unsloth UD-Q4_K_XL | 64 GiB | 64.00 | 11.0 | 91.3 | 147.3 | 2.905 | 44.093 | 109.130 |
| Orca Q5_K_M | Uncapped | 91.04 | 16.4 | 249.8 | 484.6 | 1.958 | 16.176 | 33.209 |
| Orca Q5_K_M | 64 GiB | 64.00 | 6.4 | 49.8 | 93.7 | 6.087 | 80.791 | 171.510 |

Orca IQ3_XXS peaked near 54 GiB in both profiles. Its experts fit within the available memory budget. Q4 and Q5 reached the limit and used Strata's hybrid RAM/SSD mode, which can read experts from NVMe on demand. The package and engine settings differ across rows. Compare the two limits **within each variant**. The slight IQ3 speed difference is too small to interpret with this sample size.

## Method and limitations

- Xeon D-1541, 128 GB installed throughout, one Tesla T4 with 15 GiB usable, model NVMe at PCIe 3.0 ×4. Ubuntu Server 26.04.1, Linux 7.0.0-38-generic, NVIDIA 580.178.04. Strata 0.1.45 (`477ac13cbe8e582c20484871ce459d20d82df09d`, sm_75), MTP up to four draft tokens.
- First all three variants with no container cap, then all three with `memory.max=68719476736`. No swap. The limit included pinned host memory and the Linux file cache for model weights. The operating system, ZFS ARC (4 GiB target) and GPU memory were outside it. A computer with only 64 GiB installed would also have to accommodate the host.
- Same weights across both budgets for each variant. IQ3 kept the same settings. For capped Q4 and Q5 we set `--resident-budget-gib 64`. Strata reduced the resident expert set further to leave room for other allocations. The comparison includes that change.
- After warm-up, each of six configurations completed six short requests at 100 output tokens and two fresh prompts at each of 4,019 and 16,058 tokens with 24 output tokens. All 60 requests completed. No reused prompt tokens in the prefill measurements. Rates use engine timings. Values are medians, with only two observations for each long input.
- This table reproduces the recorded aggregates. The October run measured performance, with no new quality evaluation. Results at much longer context lengths require separate tests.
