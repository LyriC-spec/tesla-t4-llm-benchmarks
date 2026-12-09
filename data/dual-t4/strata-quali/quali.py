#!/usr/bin/env python3
"""quali.py <name> : stellt alle Aufgaben aus aufgaben.json (temp 0, ohne Stream), speichert Antworten nach api/<name>.quali.json"""
import json, sys, time, urllib.request, os
name = sys.argv[1]; url = "http://127.0.0.1:8080"
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")}
model = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/models", headers=H)))["data"][0]["id"]
erg = []
for t in json.load(open("/mnt/apps/messung/quali/aufgaben.json")):
    body = {"model": model, "messages": [{"role": "user", "content": t["frage"]}], "max_tokens": 4096,
            "temperature": 0, "reasoning_budget_tokens": 2048}
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H), timeout=900))
        m = d["choices"][0]["message"]; u = d.get("usage", {})
        e = {"id": t["id"], "inhalt": m.get("content") or "", "denken": m.get("reasoning_content") or m.get("reasoning") or "",
             "ende": d["choices"][0].get("finish_reason"), "prompt_tok": u.get("prompt_tokens"), "gen_tok": u.get("completion_tokens")}
    except Exception as x:
        e = {"id": t["id"], "inhalt": "", "denken": "", "fehler": str(x)}
    e["sek"] = round(time.time() - t0, 1); erg.append(e)
    print("%-4s %6.1f s  %5s tok  %s" % (t["id"], e["sek"], e.get("gen_tok"), (e["inhalt"].strip().splitlines() or [""])[-1][:70]), flush=True)
json.dump({"name": name, "model": model, "antworten": erg}, open("/mnt/apps/messung/api/%s.quali.json" % name, "w"), ensure_ascii=False, indent=1)
