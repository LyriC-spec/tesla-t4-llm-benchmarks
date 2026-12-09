#!/usr/bin/env python3
"""prefill.py <name> [url] : kalter Prefill mit ~4K und ~16K Token, eindeutiger Anfang je Lauf (kein Prompt-Cache)."""
import json, sys, time, urllib.request, os, random
name = sys.argv[1]; url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080"
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")}
model = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/models", headers=H)))["data"][0]["id"]
def text(n):
    r = random.Random(n * 7919 + int(time.time()))
    w = "Rechner Speicher Karte Netz Datei Modell Lauf Wert Zeile Messung Kanal Platte Schalter Dienst".split()
    return "\n".join("%d: %s" % (i, " ".join(r.choice(w) for _ in range(12))) for i in range(n))
erg = {"name": name, "prefill": []}
for zeilen in (230, 920, 230, 920):
    p = "Kennung %d.\n" % random.getrandbits(48) + text(zeilen) + "\n\nWie viele Zeilen hat der Text? Antworte kurz."
    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 32, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time(); t1 = None; usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for z in r:
            z = z.decode().strip()
            if not z.startswith("data:") or z == "data: [DONE]": continue
            d = json.loads(z[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                if (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")) and t1 is None: t1 = time.time()
    pt = usage.get("prompt_tokens", 0); tt = (t1 or time.time()) - t0
    e = {"prompt_tok": pt, "ttft_s": round(tt, 2), "prefill_tps": round(pt / tt, 1) if pt else None}
    erg["prefill"].append(e); print("%-24s prefill %6d tok  TTFT %7.2f s  %7.1f t/s" % (name, pt, tt, e["prefill_tps"] or 0), flush=True)
os.makedirs("/mnt/apps/messung/api", exist_ok=True)
json.dump(erg, open("/mnt/apps/messung/api/%s.prefill.json" % name, "w"), indent=1)
