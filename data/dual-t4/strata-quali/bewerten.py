#!/usr/bin/env python3
"""bewerten.py <antworten.json>... : bewertet gegen aufgaben.json. Code läuft in einem Unterprozess mit Zeitlimit (Aufruf im Container ohne Netz)."""
import json, sys, re, subprocess, os
A = {t["id"]: t for t in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aufgaben.json")))}
def antwort(inhalt):
    m = re.findall(r"ANTWORT:\s*(.+)", inhalt, re.I)
    if m: return m[-1].strip()
    z = [l for l in inhalt.strip().splitlines() if l.strip()]
    return z[-1].strip() if z else ""
def zahl(s):
    s = s.replace("€", "").replace(" ", "").replace(" ", "").replace("*", "")
    m = re.search(r"-?\d[\d.,]*", s)
    if not m: return None
    v = m.group(0).rstrip(".,")
    if "," in v and "." in v: v = v.replace(".", "").replace(",", ".")
    elif "," in v: v = v.replace(",", ".")
    elif v.count(".") > 1 or re.fullmatch(r"\d{1,3}(\.\d{3})+", v): v = v.replace(".", "")
    try: return float(v)
    except: return None
def code_ok(inhalt, tests):
    b = re.findall(r"```(?:python)?\s*\n(.*?)```", inhalt, re.S)
    src = b[-1] if b else inhalt
    try:
        p = subprocess.run([sys.executable, "-I", "-c", src + "\n" + tests], capture_output=True, timeout=20, text=True)
        return p.returncode == 0, p.stderr.strip().splitlines()[-1:] if p.returncode else ""
    except subprocess.TimeoutExpired: return False, "Zeitlimit"
def bewerte(t, e):
    inh = e.get("inhalt", ""); a = antwort(inh); al = a.lower().strip(" .*`\"'")
    if not inh.strip(): return False, "leer (" + str(e.get("ende")) + ")"
    typ, erw = t["typ"], t["erwartet"]
    if typ == "zahl":
        v = zahl(a); return (v is not None and abs(v - float(erw)) < 0.006), a
    if typ == "text":
        if t["id"] == "l2": return al.startswith("ja"), a
        return (str(erw).lower() in al), a
    if typ == "code": ok, f = code_ok(inh, erw); return ok, f
    if typ == "json":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", inh.strip())
        try:
            j = json.loads(s); ok = j.get("bundesland") == "Bayern" and isinstance(j.get("einwohner"), int) and "münchen" in str(j.get("stadt")).lower()
            return ok, s[:80]
        except Exception as x: return False, "kein JSON: " + inh.strip()[:60]
    if typ == "drei":
        w = re.findall(r"\w+", inh); return (len(w) == 3 and "blau" in inh.lower()), inh.strip()
for f in sys.argv[1:]:
    d = json.load(open(f)); summe = {}; zeilen = []
    for e in d["antworten"]:
        t = A[e["id"]]; ok, info = bewerte(t, e)
        s = summe.setdefault(t["art"], [0, 0]); s[0] += ok; s[1] += 1
        zeilen.append({"id": e["id"], "ok": ok, "info": str(info)[:100], "gen_tok": e.get("gen_tok"), "sek": e.get("sek"), "ende": e.get("ende")})
    gesamt = sum(v[0] for v in summe.values())
    tok = sum(z["gen_tok"] or 0 for z in zeilen); sek = sum(z["sek"] or 0 for z in zeilen)
    out = {"name": d["name"], "gesamt": gesamt, "von": len(zeilen), "je_art": summe, "gen_tok": tok, "sek": round(sek, 1), "zeilen": zeilen}
    json.dump(out, open(f.replace(".quali.json", ".bewertung.json"), "w"), ensure_ascii=False, indent=1)
    print("%s: %d/%d  %s  Token %d  Zeit %.0f s" % (d["name"], gesamt, len(zeilen), {k: "%d/%d" % tuple(v) for k, v in summe.items()}, tok, sek))
    for z in zeilen:
        if not z["ok"]: print("   falsch %-4s %s" % (z["id"], z["info"]))
