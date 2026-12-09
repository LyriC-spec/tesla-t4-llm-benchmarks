#!/usr/bin/env python3
# [B70-MTP-ANFRAGE v6] 14.11.2026: bei ABTAST=muse chat_template_kwargs reasoning_strength=low (Template-Standard high; ein Aus gibt es nicht, --reasoning off wirkt nicht).
# [B70-MTP-ANFRAGE v5] 13.11.2026: ABTAST=muse (temp 1.0, top_p 0.95, top_k 64; Metas Standardwerte laut Unsloth-Doku, gleich wie Gemma).
# [B70-MTP-ANFRAGE v4] 13.11.2026: ABTAST=gemma (temp 1.0, top_p 0.95, top_k 64; Gemma-4-Modellkarte "Best Practices", einheitlich fuer alle Faelle).
# [B70-MTP-ANFRAGE v3] 13.11.2026: ABTAST=ornith (temp 0.6, top_p 0.95, top_k 20; Ornith-1.5-Modellkarte fuer allgemeine Aufgaben).
# [B70-MTP-ANFRAGE v2] 13.11.2026: Abtastwerte waehlbar ueber ABTAST=instruct (temp 0.7, top_p 0.8, top_k 20, presence_penalty 1.5; Qwen3.8-Instruct-Empfehlung) oder ABTAST=null (temp 0, wie v1).
# [B70-MTP-ANFRAGE v1] 13.11.2026: eine Chat-Anfrage an llama-swap, Ergebnis als eine JSON-Zeile (Modell, Prompt, timings, Antwort).
import json, os, sys, time, urllib.request
modell, pfad, maxtok, url = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
text = open(pfad, encoding="utf-8").read()
abtast = os.environ.get("ABTAST", "null")
samp = {"instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}, "ornith": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "gemma": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "muse": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "keine": {}}.get(abtast, {"temperature": 0})
body = {"model": modell, "messages": [{"role": "user", "content": text}], "max_tokens": maxtok,
        "chat_template_kwargs": ({"enable_thinking": False, "reasoning_strength": "low"} if abtast == "muse" else {"enable_thinking": False}), **samp}
req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.time(); out = {"model": modell, "prompt": pfad.rsplit("/", 1)[-1][:-4], "zeit": time.strftime("%F %T"), "abtast": abtast}
try:
    with urllib.request.urlopen(req, timeout=1500) as r:
        d = json.load(r)
    out["dauer_s"] = round(time.time() - t0, 1)
    out["timings"] = d.get("timings", {})
    out["finish"] = d["choices"][0].get("finish_reason")
    out["antwort"] = d["choices"][0]["message"].get("content", "")
except Exception as e:
    out["dauer_s"] = round(time.time() - t0, 1); out["error"] = str(e)[:300]
print(json.dumps(out, ensure_ascii=False))
