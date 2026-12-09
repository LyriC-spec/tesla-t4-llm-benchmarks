# Raw data: two T4 (December 2026)

Raw results and the scripts that produced them, for the pages
[dual-t4.md](../../docs/dual-t4.md), [dual-t4-qwen4.md](../../docs/dual-t4-qwen4.md),
[dual-t4-qwen38.md](../../docs/dual-t4-qwen38.md),
[dual-t4-long-context.md](../../docs/dual-t4-long-context.md) and
[strata-on-t4.md](../../docs/strata-on-t4.md).

The files are copied as they were written during the runs, so names, comments
and log messages are **German**. Paths such as `/mnt/apps/...` are the test
machine's; adjust them. API keys are always read from a file or an environment
variable, never stored here.

| Folder | Content | Page |
|---|---|---|
| `llama/` | `llama-bench` JSONL per model: `1gpu-ngl…`/`1gpu-ncmoe…` = one card, `2gpu-layer`, `2gpu-tensor`; `lauf*.log` = run logs | dual-t4 |
| `skripte/` | `bench.sh`/`bench2.sh` (llama-bench runs), `apibench.py` (generation through the OpenAI API), `strata-lauf.sh`, `strata-compose.yaml`, `zus.py` (summary) | all |
| `api/` | first Strata runs: Flash-Next Q2_0 on one (`gpu0`) and two (`gpu01`) cards, Qwen4 Balanced crash | strata-on-t4 |
| `b70vergleich/` | server runs with the B70 configuration: `t4-lauf*.sh`, `anfrage.py`, server logs, `results-t4.jsonl` (timings only, answers removed) | dual-t4-long-context |
| `qwen4-35b/` | Qwen4-35B-A3B Q6: `llama-bench/`, `api/` (`*.json` speed, `*.prefill.json`, `*.quali.json`, `*-laufN.code.json`/`.bench.json` coding and agent runs, `*.bewertung.json` scores), `skripte/`, German `README.md` | dual-t4-qwen4 |
| `qwen38-27b/` | Qwen3.8-27B one vs two cards: `q38-lauf.sh` (one run), `q38-kette.sh` (all runs), results per run | dual-t4-qwen38 |
| `strata-orca/` | Orca IQ3_XXS: `dl.sh` (download, reads the HF token from a file), `prefill.py` (cold prefill), `lang256.py` (256K needle), engine logs | strata-on-t4 |
| `strata-quali/` | quality test: `aufgaben.py`/`aufgaben.json` (34 tasks), `quali.py` (runner), `bewerten.py` (scoring, run it in a container without network) | strata-on-t4 |
| `strata-bench/` | coding (12) and agent (8) tasks: `bench.py`, `code_aufgaben.*`, `code_bewerten.py`, results of four runs per model | strata-on-t4 |
| `strata-hy4/` | Hy4-Flash: `hy4-dl.sh` (pinned revision, SHA-256 check), `hy4-lauf.sh`, results | strata-on-t4 |

A few German words that appear in file names: *Karte* card, *Lauf* run,
*Aufgaben* tasks, *Bewertung* score, *Kette* chain (all runs in sequence),
*lang* long, *kurz* short. `idx` in the Qwen3.8 file names marks the
single-card configuration taken over from the one-T4 machine.

**Run model-generated code only in a sandbox without network.** `bewerten.py`
and `code_bewerten.py` execute the code the model wrote.
