#!/usr/bin/env python3
"""lang256.py <name> [zeilen] : ein kalter Lauf nahe 256K (eindeutiger Text), 128 Token Antwort; TTFT, Gesamtzeit, Ausgabe-t/s.
Am Ende steht eine Frage nach einer Kennzahl aus der Mitte des Textes (einfache Nadel-Probe)."""
import json, sys, time, urllib.request, os, random
name = sys.argv[1]; zeilen = int(sys.argv[2]) if len(sys.argv) > 2 else 12250
url = "http://127.0.0.1:8080"
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")}
model = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/models", headers=H)))["data"][0]["id"]
r = random.Random(int(time.time()))
w = "Rechner Speicher Karte Netz Datei Modell Lauf Wert Zeile Messung Kanal Platte Schalter Dienst".split()
L = ["%d: %s" % (i, " ".join(r.choice(w) for _ in range(12))) for i in range(zeilen)]
nadel = r.randint(100000, 999999); pos = zeilen // 2
L[pos] = "%d: Die geheime Kennzahl lautet %d." % (pos, nadel)
p = "Kennung %d.\n" % r.getrandbits(48) + "\n".join(L) + "\n\nWie lautet die geheime Kennzahl im Text? Antworte nur mit der Zahl."
body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 128, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True}, "reasoning_budget_tokens": 64}
req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
t0 = time.time(); t1 = None; usage = {}; text = ""; denk = ""
with urllib.request.urlopen(req, timeout=3600) as resp:
    for z in resp:
        z = z.decode().strip()
        if not z.startswith("data:") or z == "data: [DONE]": continue
        d = json.loads(z[5:])
        if d.get("usage"): usage = d["usage"]
        for c in d.get("choices", []):
            dl = c.get("delta", {})
            stueck = dl.get("content") or ""; ds = dl.get("reasoning_content") or dl.get("reasoning") or ""
            if (stueck or ds) and t1 is None: t1 = time.time()
            text += stueck; denk += ds
t2 = time.time()
pt = usage.get("prompt_tokens", 0); ct = usage.get("completion_tokens", 0)
e = {"name": name, "prompt_tok": pt, "gen_tok": ct, "ttft_s": round(t1 - t0, 1), "gesamt_s": round(t2 - t0, 1),
     "prefill_tps": round(pt / (t1 - t0), 1), "gen_tps": round((ct - 1) / (t2 - t1), 1) if ct > 1 else None,
     "nadel": nadel, "nadel_gefunden": str(nadel) in text or str(nadel) in denk, "antwort": text[-200:]}
print(json.dumps(e, ensure_ascii=False), flush=True)
json.dump(e, open("/mnt/apps/messung/api/%s.256k.json" % name, "w"), indent=1, ensure_ascii=False)
