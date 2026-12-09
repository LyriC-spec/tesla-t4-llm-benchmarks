#!/usr/bin/env python3
"""code_bewerten.py <bench.json>... : führt die Code-Antworten gegen die Tests aus (Aufruf im Container ohne Netz), schreibt .code.json"""
import json, sys, re, subprocess, os
T = {t["id"]: t for t in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_aufgaben.json")))}
for f in sys.argv[1:]:
    d = json.load(open(f)); z = []
    for e in d["code"]:
        b = re.findall(r"```(?:python|py)?\s*\n(.*?)```", e.get("inhalt", ""), re.S); src = "\n".join(b) if b else e.get("inhalt", "")
        try:
            p = subprocess.run([sys.executable, "-I", "-c", src + "\n" + T[e["id"]]["tests"]], capture_output=True, text=True, timeout=30)
            ok, info = p.returncode == 0, (p.stderr.strip().splitlines() or [""])[-1][:120]
        except subprocess.TimeoutExpired: ok, info = False, "Zeitlimit"
        if not e.get("inhalt"): info = "leer " + str(e.get("ende") or e.get("fehler"))
        z.append({"id": e["id"], "ok": ok, "info": "" if ok else info})
    json.dump(z, open(f.replace(".bench.json", ".code.json"), "w"), ensure_ascii=False, indent=1)
    print("%s: code %d/%d  agent %d/%d   falsch code: %s   falsch agent: %s" % (os.path.basename(f), sum(x["ok"] for x in z), len(z), sum(a["ok"] for a in d["agent"]), len(d["agent"]),
          [x["id"] for x in z if not x["ok"]], [a["id"] for a in d["agent"] if not a["ok"]]))
