# LLMs auf der Tesla T4: gemessen, nicht geschätzt (Kurzfassung)

Messwerte und funktionierende Konfigurationen für aktuelle offene Modelle mit
`llama.cpp` auf einer **Tesla T4** (16 GB, Turing). Die ausführliche Fassung mit
allen Tabellen ist englisch: [README.md](README.md).

## Das Wichtigste vom Dezember 2026

[NCCL im Vergleich zum internen AllReduce](benchmarks/muse-glimmer-1m/nccl.md) brachte beim Schreiben je nach Kontext +2,7 %, −0,7 % und −5,8 %.
Mit einem [experimentellen Patch für DFlash-2](benchmarks/muse-glimmer-1m/dflash-mirror.md) erreichten die beiden T4 im Tensor-Modus mit 15 Vorschlagstoken **51,95 Token/s bei 128K, 37,04 bei 256K und 27,98 bei 512K**. Bei einem der beiden 512K-Texte übersah Muse einen Code.

Im [direkten Vergleich mit 176 Anfragen](benchmarks/muse-glimmer-1m/tensor-dflash.md) erreichte Muse bei 512K mit DFlash auf beiden T4 **28,04 Token/s**. Mit DFlash nur auf der ersten Karte waren es **13,15 Token/s**. Muse selbst lief in beiden Fällen auf beiden Karten.

[Qwen4-35B-A3B mit 256k Kontext](benchmarks/qwen4-mtp-dflash-256k/README.md) (26.12.2026). Nach 240.000 Eingabetoken gab die B70 die Liste mit DFlash-2 Q8 und drei Vorschlägen mit **84,89 Token/s** aus. Die beiden T4 erreichten mit sieben MTP-Vorschlägen **71,11 Token/s**. Beim ersten Durchlauf zählte vor allem die Zeit zum Einlesen.

[Qwen4-35B-A3B mit MTP und IncoAI DFlash-2](benchmarks/qwen4-mtp-dflash/README.md) (26.12.2026). Bei der Ausgabe einer Liste mit sieben MTP-Vorschlägen erreichte die B70 über USB4 v2 bei 4k **171,08 Token/s**, die beiden T4 zusammen **95,09**. Bei 120k lagen die T4 mit **82,56 Token/s** vor der B70 mit **65,70**. Die B70 las das Dokument schneller ein und lieferte die Antwort 37 Sekunden früher.

[Qwen3.8-27B mit MTP und DFlash-2 auf zwei T4](benchmarks/qwen38-mtp-dflash/README.md) erreichte bei rund 120.000 Eingabetoken mit drei Vorschlägen **28,41 Token/s mit MTP** und **25,05 mit DFlash Q8**. Bei freiem Text war ein MTP-Vorschlag am schnellsten. Für kurze Antworten nach langen Eingaben lohnte sich hier keine der beiden Methoden.

[Eine B70 über USB4 v2 im direkten Vergleich mit den beiden T4](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/c0cb0790968cb37722c2fe1ed32559cacc74c6a1/benchmarks/qwen38-mtp-dflash/). Mit sieben MTP-Vorschlägen erreichte die B70 bei der Suche im 120k-Dokument 45,67 Token/s, die T4 zusammen 32,78. Ohne Vorschläge dauerte die ganze Anfrage auf der B70 210 Sekunden und auf den T4 457 Sekunden.

[Qwen4 mit IncoAI DFlash-2](benchmarks/muse-glimmer-1m/qwen4-tp.md) erreichte mit drei Vorschlägen **63,60 Token/s** bei rund 120.000 Eingabetoken. Ohne DFlash waren es 46,51. Die vollständige Antwort mit 150 Token kam ohne DFlash vier Sekunden früher.

[Layer und Tensor mit FP16 im KV-Cache bei 128K, 256K und 512K](benchmarks/muse-glimmer-1m/fp16.md).
Mit Tensor erzeugten die T4 pro Sekunde 18 bis 30 % mehr Token. Layer las
neue Dokumente schneller ein. Bei 512K war die erste Antwort mit Layer
4 Minuten und 21 Sekunden früher fertig.

[DFlash-2 mit 3 oder 15 Vorschlagstoken bei 256K und 512K](benchmarks/muse-glimmer-1m/dflash15.md).
Mit 15 Vorschlägen schrieben die beiden T4 rund 49 % und 20 % schneller,
die B70 dagegen 23 % und 43 % langsamer.

**[Muse Glimmer 1.5 mit DFlash-2 und einer Million Eingabetoken](benchmarks/muse-glimmer-1m/README.md)** (24.12.2026).
Die beiden T4 erreichten mit Q8-KV-Cache beim Schreiben im Mittel 9,64 Token/s,
eine Arc Pro B70 kam auf 22,86 Token/s. Beide Systeme beantworteten in zwei
Durchläufen jeweils alle 14 Fragen zum künstlichen Betriebsjournal richtig.
Die erste Antwort dauerte auf den T4 rund 119 Minuten, auf der B70 rund 48 Minuten.

**ECC aus bringt ein Gigabyte.** Mit ECC meldet die T4 15.360 MiB, ohne ECC
16.384 MiB, davon kann llama.cpp 15.929 MiB nutzen. Dazu kommen 4–6 % mehr Tempo.
Abschalten mit `sudo nvidia-smi -e 0` und Neustart, danach mit `nvidia-smi -q -d ECC`
prüfen. Erst dieses Gigabyte macht die meisten Einträge unten möglich.
Einzelheiten und Abwägung: [docs/ecc-off.md](docs/ecc-off.md).

**Sieben Modelle im Alltag**, alle bis kurz vor die Kontextgrenze mit einer
Nadel-Probe getestet (je ein Lauf, alle richtig):

| Eintrag | Modell | Kontext | VRAM-Spitze | Tempo |
|---|---|---:|---:|---|
| `gptoss` | gpt-oss 20B MXFP4 | 128K | 13,2 GB | ~55 Token/s kurz |
| `gemma26b` | Gemma 4 26B-A4B QAT | 96K | 15,5 GB | ~60 kurz |
| `gemma26b-mtp` | dasselbe mit MTP-Kopf | 64K | 15,6 GB | 65 Prosa, 87 Code |
| `qwen38-t4-48k-mtp` | Qwen3.8 27B dicht, MTP + ngram-mod | 48K | 15,8 GB | 18 Text, 110 beim Abschreiben |
| `lfm24b` | LFM2.5-24B-A2B | 64K | 15,2 GB | Einlesen 1.269 Token/s |
| `ornith9b-q8` | Ornith 1.5 9B Q8_0 | 128K | 11,1 GB | |
| `bonsai25` | Bonsai 2.5 27B ternär (Fork) | 160K | 14,2 GB | 152K einlesen dauert 20 min |

**Spekulatives Decoding lohnt sich auf Turing.** Ein MTP-Kopf hebt das dichte
Qwen3.8 27B von 10 auf 18 Token/s. `ngram-mod` macht Aufgaben, bei denen die
Antwort die Eingabe wiederholt (Datei mit zwei Änderungen zurückgeben), rund
fünfmal schneller. [docs/speculative-decoding.md](docs/speculative-decoding.md)

**An der Speichergrenze zählt nicht der freie Speicher im Leerlauf.** Der
Rechenpuffer für lange Prompts, die Stapelgröße (`-ub 256 -b 256`) und der
Entwurfskontext beim MTP brauchen eigenen Platz. Nach jeder Änderung mit einem
langen Prompt testen und `--fit off` setzen, sobald ein Eintrag eingemessen ist.
[docs/memory-budget.md](docs/memory-budget.md)

**Zwei T4 in einem Rechner** (Xeon D-1541, 128 GB RAM), elf Modelle gemessen:

* **Qwen4-35B-A3B in Q6 schafft 51–52 Token/s** mit llama.cpp im
  Tensor-Parallel (`-sm tensor`). In unseren Qualitäts- und Coding-Tests liegt
  es gleichauf mit 80B-MoE-Modellen, und als einziges Modell hat es eine
  mehrstündige Agentenaufgabe allein fertiggestellt.
  [docs/dual-t4-qwen4.md](docs/dual-t4-qwen4.md)
* **Tensor-Parallel ist bei dichten Modellen rund 40 % schneller als Layer-Split**,
  aus 4–6 Token/s auf einer Karte werden rund 20. Nemotron, GLM-4.7-Flash und
  Inkling können noch kein Tensor-Parallel. [docs/dual-t4.md](docs/dual-t4.md)
* **Eine Karte: die Stufe, die passt; zwei Karten: eine Stufe höher.** Qwen3.8-27B
  IQ4_XS läuft auf einer Karte mit 14–18 Token/s bei 48K, auf zwei mit 25–27, oder
  als Q6_K mit 128K und MTP mit 21–24. [docs/dual-t4-qwen38.md](docs/dual-t4-qwen38.md)
* **Bei MoE-Modellen mit 3B aktiven Parametern** kommen zwei T4 auf 90–98 % einer
  Arc Pro B70. [docs/dual-t4-long-context.md](docs/dual-t4-long-context.md)
* **Strata** bringt die 80B-Familie Qwen3.8-Flash-Next auf 35–44 Token/s, nutzt
  aber mehrere Karten nur im Layer-Split. Hy4-Flash ist auf dieser CPU mit 7 Token/s
  zu langsam. [docs/strata-on-t4.md](docs/strata-on-t4.md)

## Wie viel Arbeitsspeicher braucht Strata mit einer T4?

Im [RAM-Vergleich vom Oktober](docs/strata-host-ram.md) haben wir den
Container auf 64 GiB begrenzt. Im Rechner blieben 128 GB eingebaut. Bei
16.058 Eingabetoken kam das erste Token mit Orca IQ3 in beiden Fällen nach
rund 26 Sekunden. Mit Unsloth Q4 stieg die Wartezeit von 36 auf 109 Sekunden,
mit Orca Q5 von 33 auf 172 Sekunden.

## Weiterhin gültig vom August 2026

* MoE-Modelle schlagen dichte deutlich, weil nur wenige Parameter pro Token
  aktiv sind.
* `-fa on` und KV-Cache `q8_0` kosten auf der T4 nichts messbar und sparen Speicher.
* Jede Expertenschicht, die auf der Karte bleibt, macht schneller
  (`--n-cpu-moe` so klein wie möglich).
* Vor jeder Messung zweimal mit einem Prompt in Zielgröße aufwärmen. Ohne das
  entstanden bei uns zwei völlig falsche Schlüsse.
* Token zählen, nicht nur Token/s: Für denselben deutschen Text brauchte ein
  Modell 3.009 Token, ein anderes 1.806.

Die Konfiguration für [llama-swap](https://github.com/mostlygeek/llama-swap) mit
allen Einträgen liegt unter [examples/llama-swap-config.yaml](examples/llama-swap-config.yaml).

Gemessen auf eigener Hardware (UGREEN NASync iDX6011 mit TrueNAS SCALE),
ausgewertet mit Hilfe eines KI-Assistenten. Vor allem Tempo und Speicher, keine
Qualitätsrangliste.
