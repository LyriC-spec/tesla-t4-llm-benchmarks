# Qwen4-35B-A3B in Q6: Strata Ultra gegen llama.cpp UD-Q6_K (07.12.2026)

Zwei Wege zum selben Modell auf den zwei Tesla T4:

- **Strata Ultra** (`strata-engine/Qwen4-35B-A3B-Strata`, 28,1 GB, laut
  Modellkarte 97,6 % gleiche Wortwahl wie das Original), Strata 0.2.28,
  Engine `strata-q4-lite` 0.1.75.1, 32K, `STRATA_Q4_NO_CHUNK=1` gegen den
  Turing-Absturz (Strata-Issues #8291, #8425; Fix angekündigt). Die Engine
  nutzt nur eine Karte: 44 % der Experten auf der Karte, Rest und PLE-Tabelle
  (20,3 GB) im RAM.
- **llama.cpp** (`ghcr.io/ggml-org/llama.cpp:full-cuda`, Build vom 05.12.) mit
  Unsloth `UD-Q6_K` (29,2 + 21,8 GB), llama-server mit `-ngl 99 -sm layer -fa on
  -c 32768`, beide Karten je ~14 GB belegt.

Gleiche Messskripte wie bei Orca und Q2_0 (apibench, prefill, quali, bench mit
Sampling nach Modellkarte: temperature 1.0, top_p 0.95, top_k 20, min_p 0).
Modellcode der Antworten nur im Container ohne Netz ausgeführt (siehe Hinweis
unten).

## Tempo (Token/s)

| | Strata Ultra (1 Karte) | llama-server Q6 layer | llama-server Q6 tensor |
|---|---:|---:|---:|
| Generierung kurz / lang | 20,8 / 19,9 | 46,1 / 45,6 | **52,5 / 51,1** |
| Kalter Prefill ~4,8K Token | 181–200 (24–27 s) | 865–1124 (4–6 s) | 1031–1041 (4,6–4,7 s) |
| Kalter Prefill ~19,5K Token | 208–209 (93–94 s) | 1144–1217 (16–17 s) | 1127–1142 (17 s) |

llama-bench (pp2048 / tg128): eine Karte mit `-ncmoe 24` 223 / 26,7; zwei
Karten layer 466 / 43,8; **zwei Karten tensor 1305 / 58,3**. Im Server bringt
Tensor-Split (Nachmessung 16:37–17:07) 12–14 % mehr beim Generieren, beim
Prefill nichts; llama-bench zeigt mehr, weil es ohne Chat-Vorlage und mit
festem Prompt misst.

## Qualität und Bench

| | Strata Ultra | llama Q6 layer | llama Q6 tensor | Orca IQ3_XXS | Q2_0 |
|---|---:|---:|---:|---:|---:|
| Qualitätstest (34) | 32 | **33** | 32 | 33 | 30 |
| Coding (4 × 12) | 42 (11/10/10/11) | 43 (10/11/12/10) | 40 (10/10/9/11) | 39 | **45** |
| Agent (4 × 8) | 28 | 28 | 28 | 31 | **32** |
| Zeit je Lauf Code / Agent | 700 s / 288 s | 236 s / 86 s | **213 s / 77 s** | 903 s / 187 s | 436 s / 102 s |

Layer und Tensor rechnen mit derselben Datei; die Unterschiede bei Qualität und
Coding (33 gegen 32, 43 gegen 40) liegen in der Streuung durch temperature 1.0
(Coding-Läufe einzeln 9 bis 12).

Qualitätstest: Bei beiden fällt f2 (Format) durch, bei Strata zusätzlich c8.
Agent: A1 (Port in einer von mehreren YAML-Dateien ändern, sonst nichts)
scheitert in allen acht Läufen beider Wege, obwohl die Schlussantwort jeweils
richtig `dienste/api.yaml` nennt. Die Prüfung verlangt exakt unveränderte
übrige Dateien; welche Abweichung Qwen4 schreibt, ist nicht nachgeprüft (die
Werkzeugargumente werden nicht protokolliert).

## Einordnung

Q6 von Qwen4-35B-A3B liefert in Qualität und Coding das Niveau von Orca und
Q2_0, im Agententest einen systematischen Fehler bei A1. Strata ist hier der
falsche Weg: eine Karte, Experten aus dem RAM, gut 20 Token/s und lange
Prompts fünf- bis sechsmal langsamer als llama.cpp. llama.cpp mit beiden Karten
bringt 46 Token/s mit Layer- und 51–52 mit Tensor-Split bei vollem Q6;
Tensor-Split ist damit die Empfehlung.

## Hinweis zur Ausführung

Die erste Bewertung des Strata-Qualitätstests lief versehentlich direkt auf dem
Host statt im Container ohne Netz (acht kurze Code-Antworten mit Asserts,
Benutzer truenas_admin). Danach wurde sie im Container wiederholt, Ergebnis
gleich; alle übrigen Bewertungen liefen nur im Container.
