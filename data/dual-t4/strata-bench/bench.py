#!/usr/bin/env python3
"""bench.py <name> <lauf> : ein Lauf Coding (12 Aufgaben, Antworten speichern) und Agent (8 Aufgaben mit Werkzeugen, live bewertet).
Sampling nach Modellkarte (Qwen3.8 Denkmodus): temperature 1.0, top_p 0.95, top_k 20, min_p 0. Code des Modells läuft nur im Container ohne Netz."""
import json, sys, time, urllib.request, os, re, subprocess, copy
name, lauf = sys.argv[1], int(sys.argv[2]); URL = "http://127.0.0.1:8080"; D = os.path.dirname(os.path.abspath(__file__))
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")}
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
IMG = "ghcr.io/niko1221/strata:latest-cuda13"; PY = "/opt/strata/terminal/python/bin/python3"
model = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/models", headers=H)))["data"][0]["id"]
def chat(messages, tools=None, budget=3072, maxt=6144):
    b = {"model": model, "messages": messages, "max_tokens": maxt, "reasoning_budget_tokens": budget, **SAMPLING}
    if tools: b["tools"] = tools
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(b).encode(), headers=H), timeout=1200))
def sandbox(files, code):
    """führt code mit den Dateien in einem Container ohne Netz aus, gibt (rc, ausgabe)"""
    prog = "import os,sys\nos.makedirs('/tmp/w',exist_ok=True);os.chdir('/tmp/w');sys.path.insert(0,'/tmp/w')\nF=" + repr(files) + "\nfor k,v in F.items():\n open(k,'w').write(v)\n" + code
    try:
        p = subprocess.run(["sudo", "docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--memory", "1g",
                            "--entrypoint", PY, IMG, "-I", "-"], input=prog, capture_output=True, text=True, timeout=60)
        return p.returncode, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired: return 1, "Zeitlimit"
TESTLAUF = """import traceback, importlib
m = importlib.import_module('test_rechnung'); ok = fail = 0
for n in sorted(dir(m)):
    if n.startswith('test_'):
        try: getattr(m, n)(); ok += 1; print('PASS', n)
        except Exception: fail += 1; print('FAIL', n); print(traceback.format_exc(limit=2))
print('%d bestanden, %d fehlgeschlagen' % (ok, fail)); raise SystemExit(1 if fail else 0)
"""
def fn(name, beschr, props, req=None):
    return {"type": "function", "function": {"name": name, "description": beschr,
            "parameters": {"type": "object", "properties": props, "required": list(props) if req is None else req}}}
S = {"type": "string"}; N = {"type": "number"}; I = {"type": "integer"}
DATEI_TOOLS = [fn("list_files", "Listet alle Dateien im Arbeitsverzeichnis.", {}), fn("read_file", "Liest eine Datei.", {"path": S}),
               fn("write_file", "Schreibt eine Datei vollständig neu.", {"path": S, "content": S})]
# ---------- Umgebungen ----------
class Datei:
    def __init__(s, files): s.files = dict(files); s.orig = dict(files)
    def list_files(s): return sorted(s.files)
    def read_file(s, path): return s.files[path] if path in s.files else {"fehler": "Datei nicht gefunden: " + path}
    def write_file(s, path, content): s.files[path] = content; return {"ok": True}
class A1(Datei):
    frage = "Im Arbeitsverzeichnis liegen Konfigurationsdateien mehrerer Dienste. Finde den Dienst, der auf Port 8080 lauscht, ändere seinen Port auf 9090 und lass alles andere unverändert. Nenne am Ende den Dateinamen."
    tools = DATEI_TOOLS
    def __init__(s): super().__init__({"dienste/web.yaml": "name: web\nport: 8443\nworker: 4\n", "dienste/api.yaml": "name: api\nport: 8080\nworker: 8\nlog: info\n",
                                       "dienste/cache.yaml": "name: cache\nport: 6379\n", "README.txt": "Beispiel: ein Dienst kann z. B. auf Port 8080 laufen.\n"})
    def ok(s, antwort):
        soll = dict(s.orig); soll["dienste/api.yaml"] = soll["dienste/api.yaml"].replace("8080", "9090")
        return s.files == soll and "api.yaml" in antwort
class A2:
    frage = "Wie viel Geld hat die Kundin Petra Lang mit all ihren bezahlten Bestellungen insgesamt ausgegeben? Antworte am Ende mit: ANTWORT: <Betrag in Euro>"
    tools = [fn("get_customer", "Sucht einen Kunden nach vollem Namen.", {"name": S}), fn("get_orders", "Listet alle Bestellungen eines Kunden.", {"customer_id": I})]
    def get_customer(s, name):
        k = {"Petra Lang": 4711, "Peter Lang": 4712}
        return {"id": k[name], "name": name} if name in k else {"fehler": "Kein Kunde mit diesem Namen"}
    def get_orders(s, customer_id):
        if int(customer_id) == 4711: return [{"id": 1, "betrag": 129.90, "status": "bezahlt"}, {"id": 2, "betrag": 45.00, "status": "storniert"},
                                             {"id": 3, "betrag": 310.50, "status": "bezahlt"}, {"id": 4, "betrag": 19.99, "status": "offen"}, {"id": 5, "betrag": 72.35, "status": "bezahlt"}]
        if int(customer_id) == 4712: return [{"id": 9, "betrag": 999.0, "status": "bezahlt"}]
        return {"fehler": "unbekannte Kundennummer"}
    def ok(s, antwort): return zahl_in(antwort, 512.75)
class A3:
    frage = "Welche der Städte Hamburg, München, Leipzig und Bremen ist gerade am wärmsten? Nenne die Stadt und ihre Temperatur."
    tools = [fn("get_weather", "Aktuelle Temperatur in Grad Celsius für eine Stadt.", {"city": S})]
    T = {"hamburg": 6.5, "münchen": 9.0, "leipzig": 7.2, "bremen": 8.1}
    def __init__(s): s.abgefragt = set()
    def get_weather(s, city):
        c = city.strip().lower(); s.abgefragt.add(c)
        return {"stadt": city, "temperatur_c": s.T[c]} if c in s.T else {"fehler": "Stadt unbekannt"}
    def ok(s, antwort): return "münchen" in antwort.lower() and len(s.abgefragt & set(s.T)) == 4
class A4:
    frage = "Buche für Anna und Bernd am 2026-12-08 den frühesten gemeinsamen freien Termin von 60 Minuten zwischen 09:00 und 17:00 Uhr. Buche genau einen Termin."
    tools = [fn("get_calendar", "Belegte Zeiten einer Person an einem Datum (HH:MM).", {"person": S, "datum": S}),
             fn("book_meeting", "Bucht einen Termin.", {"teilnehmer": {"type": "array", "items": S}, "datum": S, "beginn": S, "ende": S})]
    K = {"anna": [["09:00", "10:30"], ["12:00", "13:00"], ["14:00", "15:00"]], "bernd": [["08:00", "09:30"], ["10:30", "11:15"], ["13:00", "14:30"]]}
    def __init__(s): s.buchungen = []
    def get_calendar(s, person, datum):
        p = person.strip().lower()
        if datum != "2026-12-08": return {"belegt": []}
        return {"person": person, "datum": datum, "belegt": s.K[p]} if p in s.K else {"fehler": "Person unbekannt"}
    def book_meeting(s, teilnehmer, datum, beginn, ende): s.buchungen.append((sorted(t.lower() for t in teilnehmer), datum, beginn, ende)); return {"ok": True, "buchung": len(s.buchungen)}
    def ok(s, antwort): return s.buchungen == [(["anna", "bernd"], "2026-12-08", "15:00", "16:00")]
class A5(Datei):
    frage = "Die Tests in test_rechnung.py schlagen fehl. Finde und behebe die Fehler in rechnung.py, ohne die Tests zu ändern, und prüfe mit run_tests, dass alle Tests bestehen."
    tools = DATEI_TOOLS + [fn("run_tests", "Führt die Tests aus und liefert das Ergebnis.", {})]
    def __init__(s): super().__init__({
        "rechnung.py": 'def gesamtpreis(positionen, rabatt_prozent=0):\n    """positionen: Liste von (menge, einzelpreis). Rabatt in Prozent auf die Summe, Ergebnis auf Cent gerundet."""\n    summe = 0\n    for menge, preis in positionen:\n        summe += menge + preis\n    return round(summe * (1 - rabatt_prozent), 2)\n',
        "test_rechnung.py": "from rechnung import gesamtpreis\n\ndef test_ohne_rabatt():\n    assert gesamtpreis([(2, 3.5), (1, 10.0)]) == 17.0\n\ndef test_mit_rabatt():\n    assert gesamtpreis([(4, 25.0)], 10) == 90.0\n\ndef test_leer():\n    assert gesamtpreis([]) == 0\n\ndef test_rundung():\n    assert gesamtpreis([(3, 0.333)], 0) == 1.0\n"})
    def run_tests(s): rc, out = sandbox(s.files, TESTLAUF); return {"exitcode": rc, "ausgabe": out}
    def ok(s, antwort):
        if s.files["test_rechnung.py"] != s.orig["test_rechnung.py"]: return False
        return sandbox(s.files, TESTLAUF)[0] == 0
class A6:
    frage = "Wie viel Euro sind 250 US-Dollar zum aktuellen Kurs? Nutze das Werkzeug und runde auf Cent. Antworte am Ende mit: ANTWORT: <Betrag>"
    tools = [fn("get_exchange_rate", "Aktueller Wechselkurs: 1 Einheit von_waehrung in nach_waehrung.", {"von_waehrung": S, "nach_waehrung": S})]
    def __init__(s): s.n = 0
    def get_exchange_rate(s, von_waehrung, nach_waehrung):
        s.n += 1
        if s.n == 1: return {"fehler": "Zeitüberschreitung beim Kursdienst, bitte erneut versuchen"}
        if von_waehrung.upper() == "USD" and nach_waehrung.upper() == "EUR": return {"kurs": 0.9235}
        return {"fehler": "Währungspaar nicht verfügbar"}
    def ok(s, antwort): return s.n >= 2 and (zahl_in(antwort, 230.88) or zahl_in(antwort, 230.87))
class A7:
    frage = "Lege 3 USB-C-Kabel mit mindestens 2 m Länge in den Warenkorb. Nimm das günstigste Kabel, das in dieser Menge lieferbar ist."
    tools = [fn("search_products", "Sucht Produkte.", {"suchbegriff": S}), fn("add_to_cart", "Legt ein Produkt in den Warenkorb.", {"product_id": S, "menge": I}),
             fn("get_cart", "Zeigt den Warenkorb.", {}), fn("remove_from_cart", "Entfernt ein Produkt aus dem Warenkorb.", {"product_id": S})]
    P = [{"id": "K1", "name": "USB-C-Kabel 1 m", "laenge_m": 1, "preis": 4.99, "bestand": 50}, {"id": "K2", "name": "USB-C-Kabel 2 m", "laenge_m": 2, "preis": 7.49, "bestand": 0},
         {"id": "K3", "name": "USB-C-Kabel 2 m geflochten", "laenge_m": 2, "preis": 8.99, "bestand": 12}, {"id": "K4", "name": "USB-C-Kabel 3 m", "laenge_m": 3, "preis": 8.49, "bestand": 3},
         {"id": "K5", "name": "USB-A-Kabel 2 m", "laenge_m": 2, "preis": 3.99, "bestand": 40}, {"id": "K6", "name": "USB-C-Kabel 2 m Winkel", "laenge_m": 2, "preis": 6.99, "bestand": 2}]
    def __init__(s): s.korb = {}
    def search_products(s, suchbegriff):
        w = [x for x in re.split(r"[\s-]+", suchbegriff.lower()) if x]
        return [p for p in s.P if any(x in p["name"].lower() for x in w)] or []
    def add_to_cart(s, product_id, menge):
        p = next((p for p in s.P if p["id"] == product_id), None)
        if not p: return {"fehler": "unbekanntes Produkt"}
        if s.korb.get(product_id, 0) + int(menge) > p["bestand"]: return {"fehler": "nicht genug Bestand", "bestand": p["bestand"]}
        s.korb[product_id] = s.korb.get(product_id, 0) + int(menge); return {"ok": True, "warenkorb": s.korb}
    def get_cart(s): return s.korb
    def remove_from_cart(s, product_id): s.korb.pop(product_id, None); return {"ok": True, "warenkorb": s.korb}
    def ok(s, antwort): return s.korb == {"K4": 3}
class A8:
    frage = "Schließe alle offenen Tickets, deren Titel das Wort „Drucker“ enthält, jeweils mit dem Kommentar „erledigt“. Andere Tickets nicht anfassen."
    tools = [fn("list_tickets", "Listet Tickets mit einem Status (offen oder geschlossen).", {"status": S}), fn("get_ticket", "Details zu einem Ticket.", {"ticket_id": I}),
             fn("close_ticket", "Schließt ein Ticket mit Kommentar.", {"ticket_id": I, "kommentar": S})]
    def __init__(s):
        s.t = {101: ["Drucker im 2. OG druckt nicht", "offen"], 102: ["VPN bricht ab", "offen"], 103: ["Neuer Drucker für den Empfang", "offen"],
               104: ["Treiber für Laptop 7 fehlt", "offen"], 105: ["Monitor flackert", "offen"], 99: ["Drucker Papierstau", "geschlossen"]}; s.zu = {}
    def list_tickets(s, status): return [{"id": k, "titel": v[0]} for k, v in s.t.items() if v[1] == status.strip().lower()]
    def get_ticket(s, ticket_id): v = s.t.get(int(ticket_id)); return {"id": int(ticket_id), "titel": v[0], "status": v[1]} if v else {"fehler": "unbekannt"}
    def close_ticket(s, ticket_id, kommentar):
        k = int(ticket_id)
        if k not in s.t or s.t[k][1] != "offen": return {"fehler": "Ticket nicht offen"}
        s.t[k][1] = "geschlossen"; s.zu[k] = kommentar; return {"ok": True}
    def ok(s, antwort): return set(s.zu) == {101, 103} and all(v.strip().strip(".„“\"").lower() == "erledigt" for v in s.zu.values())
def zahl_in(text, soll):
    for m in re.findall(r"\d[\d.,]*", text.replace(" ", "")):
        v = m.rstrip(".,")
        if "," in v and "." in v: v = v.replace(".", "").replace(",", ".")
        elif "," in v: v = v.replace(",", ".")
        try:
            if abs(float(v) - soll) < 0.006: return True
        except ValueError: pass
    return False
def agent(cls):
    env = cls(); msgs = [{"role": "user", "content": env.frage}]; tok = 0; runden = 0; aufrufe = 0; fehler = None; t0 = time.time(); antwort = ""
    try:
        while runden < 15:
            runden += 1; d = chat(msgs, env.tools, budget=1536, maxt=3072); tok += d.get("usage", {}).get("completion_tokens", 0)
            m = d["choices"][0]["message"]; calls = m.get("tool_calls") or []
            if not calls: antwort = m.get("content") or ""; break
            tc = [{"id": c.get("id") or "call_%d_%d" % (runden, i), "type": "function", "function": c["function"]} for i, c in enumerate(calls)]
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tc})
            for i, c in enumerate(calls):
                aufrufe += 1; f = c["function"]; cid = tc[i]["id"]
                try:
                    args = f.get("arguments") or "{}"; args = json.loads(args) if isinstance(args, str) else args
                    r = getattr(env, f["name"])(**args) if f["name"] in [t["function"]["name"] for t in env.tools] else {"fehler": "unbekanntes Werkzeug"}
                except Exception as x: r = {"fehler": "Aufruf fehlerhaft: %s" % x}
                msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(r, ensure_ascii=False)})
    except Exception as x: fehler = str(x)[:200]
    try: ok = bool(env.ok(antwort))
    except Exception as x: ok = False; fehler = (fehler or "") + " bewertung: " + str(x)[:100]
    return {"id": cls.__name__, "ok": ok, "runden": runden, "aufrufe": aufrufe, "gen_tok": tok, "sek": round(time.time() - t0, 1), "antwort": antwort[-300:], "fehler": fehler}
def speichern(): json.dump(erg, open("/mnt/apps/messung/api/%s-lauf%d.bench.json" % (name, lauf), "w"), ensure_ascii=False, indent=1)
erg = {"name": name, "lauf": lauf, "model": model, "sampling": SAMPLING, "code": [], "agent": []}
for t in ([] if os.environ.get("NUR") == "agent" else json.load(open(os.path.join(D, "code_aufgaben.json")))):
    t0 = time.time()
    try:
        d = chat([{"role": "user", "content": t["frage"]}]); m = d["choices"][0]["message"]
        e = {"id": t["id"], "inhalt": m.get("content") or "", "ende": d["choices"][0].get("finish_reason"), "gen_tok": d.get("usage", {}).get("completion_tokens")}
    except Exception as x: e = {"id": t["id"], "inhalt": "", "fehler": str(x)[:200]}
    e["sek"] = round(time.time() - t0, 1); erg["code"].append(e); speichern(); print("lauf %d code  %-4s %6.1f s %5s tok" % (lauf, t["id"], e["sek"], e.get("gen_tok")), flush=True)
for cls in (A1, A2, A3, A4, A5, A6, A7, A8):
    r = agent(cls); erg["agent"].append(r); speichern()
    print("lauf %d agent %-4s %-5s %2d Runden %2d Aufrufe %6.1f s %s" % (lauf, r["id"], r["ok"], r["runden"], r["aufrufe"], r["sek"], r["fehler"] or ""), flush=True)
json.dump(erg, open("/mnt/apps/messung/api/%s-lauf%d.bench.json" % (name, lauf), "w"), ensure_ascii=False, indent=1)
