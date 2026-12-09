#!/usr/bin/env python3
"""apibench.py <name> [url] : misst einen OpenAI-kompatiblen Server per Streaming.
Je Lauf: Zeit bis zum ersten Token (TTFT), Generierung in Token/s. Prompt kurz (~60 Token) und lang (~2000 Token)."""
import json, sys, time, urllib.request, os, statistics
name = sys.argv[1]; url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080"
key = os.environ.get("API_KEY", "")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
model = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/models", headers=H)))["data"][0]["id"]
absatz = ("Der Rechner im Keller hat zwei Grafikkarten vom Typ Tesla T4, einen Xeon D-1541, 128 GB RAM "
          "und einen SAS-Controller. Er dient als Speicher und als Rechenknecht fuer Sprachmodelle. ")
kurz = "Erklaere in etwa 300 Woertern, wie ein Mixture-of-Experts-Sprachmodell funktioniert."
lang = absatz * 60 + "\n\nFasse den obigen Text zusammen und schreibe danach etwa 300 Woerter ueber sinnvolle Einsatzzwecke."
def lauf(prompt, n=400):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
            "temperature": 0.6, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time(); t1 = None; stuecke = 0; usage = {}; timings = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for zeile in r:
            zeile = zeile.decode().strip()
            if not zeile.startswith("data:") or zeile == "data: [DONE]": continue
            d = json.loads(zeile[5:])
            if d.get("usage"): usage = d["usage"]
            if d.get("timings"): timings = d["timings"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    stuecke += 1
                    if t1 is None: t1 = time.time()
    t2 = time.time()
    ct = usage.get("completion_tokens") or stuecke; pt = usage.get("prompt_tokens", 0)
    return {"prompt_tok": pt, "gen_tok": ct, "ttft_s": round(t1 - t0, 2) if t1 else None,
            "gen_tps": round((ct - 1) / (t2 - t1), 1) if t1 and t2 > t1 else None,
            "prefill_tps": round(pt / (t1 - t0), 1) if t1 and pt else None, "timings": timings}
erg = {"name": name, "model": model, "kurz": [], "lang": []}
lauf("Hallo", 16)  # aufwaermen
for art, p in (("kurz", kurz), ("lang", lang)):
    for _ in range(3):
        erg[art].append(lauf(p))
for art in ("kurz", "lang"):
    g = [x["gen_tps"] for x in erg[art] if x["gen_tps"]]; f = [x["prefill_tps"] for x in erg[art] if x["prefill_tps"]]
    t = [x["ttft_s"] for x in erg[art] if x["ttft_s"]]
    erg[art + "_median"] = {"gen_tps": statistics.median(g) if g else None, "prefill_tps": statistics.median(f) if f else None,
                            "ttft_s": statistics.median(t) if t else None, "prompt_tok": erg[art][0]["prompt_tok"]}
    print("%-28s %-5s prompt %5s tok  TTFT %6s s  prefill %7s t/s  gen %6s t/s" % (name, art, erg[art+"_median"]["prompt_tok"],
          erg[art+"_median"]["ttft_s"], erg[art+"_median"]["prefill_tps"], erg[art+"_median"]["gen_tps"]))
os.makedirs("/mnt/apps/messung/api", exist_ok=True)
json.dump(erg, open("/mnt/apps/messung/api/%s.json" % name, "w"), indent=1)
