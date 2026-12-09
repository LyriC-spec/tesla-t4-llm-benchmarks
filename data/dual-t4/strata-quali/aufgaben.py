#!/usr/bin/env python3
"""aufgaben.py : schreibt aufgaben.json (fester Satz, automatisch bewertbar). Kontexttabelle mit festem Seed."""
import json, random
A = []
S = " Antworte am Ende in einer eigenen Zeile mit: ANTWORT: <Ergebnis>"
def a(id, art, frage, erwartet, typ="zahl"):
    A.append({"id": id, "art": art, "frage": frage, "erwartet": erwartet, "typ": typ})
# Rechnen
a("m1","rechnen","Ein Händler kauft 120 Kisten zu je 7,50 € und verkauft 85 % davon zu je 11 €. Die übrigen Kisten werden weggeworfen. Wie hoch ist sein Gewinn in Euro?"+S,222)
a("m2","rechnen","Wie viele positive ganze Zahlen kleiner als 1000 sind durch 3 oder durch 7 teilbar, aber nicht durch 21?"+S,381)
a("m3","rechnen","Zug A fährt um 14:10 Uhr mit konstant 80 km/h los. Zug B fährt um 14:40 Uhr vom selben Bahnhof in dieselbe Richtung mit konstant 120 km/h. Um wie viel Uhr holt B den Zug A ein? Gib die Uhrzeit als HH:MM an."+S,"15:40","text")
a("m4","rechnen","Wie groß ist die Quersumme von 2 hoch 20?"+S,31)
a("m5","rechnen","Ein Rechteck hat einen Umfang von 46 cm und eine Diagonale von 17 cm. Wie groß ist seine Fläche in Quadratzentimetern?"+S,120)
a("m6","rechnen","Berechne 17 · 23 + 144 / 12 − 3²."+S,394)
a("m7","rechnen","Wie groß ist die Wahrscheinlichkeit, mit zwei fairen sechsseitigen Würfeln die Augensumme 9 zu werfen? Gib einen vollständig gekürzten Bruch an."+S,"1/9","text")
a("m8","rechnen","5000 € werden 3 Jahre lang zu 4 % pro Jahr mit Zinseszins angelegt. Wie hoch ist der Endbetrag in Euro, auf den Cent genau?"+S,5624.32)
a("m9","rechnen","Wie viele Minuten liegen zwischen 21:47 Uhr und 03:12 Uhr am folgenden Tag?"+S,325)
a("m10","rechnen","Was ist das kleinste gemeinsame Vielfache von 18, 24 und 40?"+S,360)
# Logik
a("l1","logik","Anna ist älter als Ben. Ben ist älter als Carla. Dieter ist jünger als Carla. Eva ist älter als Anna. Wer ist die zweitälteste Person? Antworte nur mit dem Namen."+S,"anna","text")
a("l2","logik","Alle Bloops sind Razzies, und alle Razzies sind Lazzies. Sind damit alle Bloops sicher auch Lazzies? Antworte mit Ja oder Nein."+S,"ja","text")
a("l3","logik","Eine Schnecke sitzt am Boden eines 10 m tiefen Brunnens. Tagsüber klettert sie 3 m hoch, nachts rutscht sie 2 m ab. An welchem Tag erreicht sie den oberen Rand?"+S,8)
a("l4","logik","Der 1. März 2027 ist ein Montag. Welcher Wochentag ist der 1. Mai 2027?"+S,"samstag","text")
# Wissen
a("w1","wissen","Welches chemische Element hat die Ordnungszahl 26? Nenne den deutschen Namen."+S,"eisen","text")
a("w2","wissen","In welchem Jahr fiel die Berliner Mauer?"+S,1989)
a("w3","wissen","Wie heißt die Hauptstadt von Australien?"+S,"canberra","text")
a("w4","wissen","Wie viele Bit hat eine IPv6-Adresse?"+S,128)
a("w5","wissen","Welcher TCP-Port ist der Standard für HTTPS?"+S,443)
a("w6","wissen","Wer schrieb das Drama „Faust“? Nenne den Nachnamen."+S,"goethe","text")
# Code
C = " Gib nur die Python-Funktion in einem ```python-Block aus, ohne Beispielaufrufe."
a("c1","code","Schreibe eine Python-Funktion ist_palindrom(s), die True liefert, wenn s ein Palindrom ist. Groß-/Kleinschreibung und alle Zeichen außer Buchstaben und Ziffern werden ignoriert."+C,
  "assert ist_palindrom('Reliefpfeiler')\nassert ist_palindrom('A man, a plan, a canal: Panama')\nassert not ist_palindrom('Hallo')\nassert ist_palindrom('')","code")
a("c2","code","Schreibe eine Python-Funktion fib(n), die die n-te Fibonacci-Zahl liefert, mit fib(0)=0 und fib(1)=1. Sie muss auch fib(90) sofort berechnen."+C,
  "assert fib(0)==0 and fib(1)==1 and fib(10)==55\nassert fib(90)==2880067194370816120","code")
a("c3","code","Schreibe eine Python-Funktion zusammenfuehren(intervalle), die eine Liste von Intervallen [a, b] bekommt, überlappende oder sich berührende Intervalle zusammenführt und die Ergebnisse als nach Anfang sortierte Liste von Listen [a, b] zurückgibt."+C,
  "assert zusammenfuehren([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert zusammenfuehren([[1,4],[4,5]])==[[1,5]]\nassert zusammenfuehren([[5,7],[1,2]])==[[1,2],[5,7]]\nassert zusammenfuehren([])==[]","code")
a("c4","code","Schreibe eine Python-Funktion roemisch(n), die eine ganze Zahl von 1 bis 3999 in eine römische Zahl umwandelt."+C,
  "assert roemisch(1)=='I' and roemisch(4)=='IV' and roemisch(9)=='IX'\nassert roemisch(1994)=='MCMXCIV' and roemisch(3999)=='MMMCMXCIX' and roemisch(2026)=='MMXXVI'","code")
a("c5","code","Schreibe eine Python-Funktion wortzaehlung(text), die ein dict zurückgibt: Schlüssel sind die Wörter in Kleinschreibung, Werte ihre Häufigkeit. Ein Wort ist eine Folge von Zeichen, auf die der reguläre Ausdruck \\w+ passt."+C,
  "assert wortzaehlung('Der Hund, der Katze: der!')=={'der':3,'hund':1,'katze':1}\nassert wortzaehlung('')=={}\nassert wortzaehlung('Äpfel äpfel')=={'äpfel':2}","code")
a("c6","code","Schreibe eine Python-Funktion ist_primzahl(n), die für ganze Zahlen True liefert, wenn n eine Primzahl ist, sonst False (auch für 0, 1 und negative Zahlen)."+C,
  "assert [x for x in range(-5,30) if ist_primzahl(x)]==[2,3,5,7,11,13,17,19,23,29]\nassert ist_primzahl(1000003) and not ist_primzahl(1000001)","code")
a("c7","code","Schreibe eine Python-Funktion flach(liste), die eine beliebig tief verschachtelte Liste in eine flache Liste umwandelt und die Reihenfolge beibehält."+C,
  "assert flach([1,[2,[3,[4,[5]]]],6])==[1,2,3,4,5,6]\nassert flach([])==[] and flach([[],[[]]])==[]\nassert flach(['ab',['c']])==['ab','c']","code")
a("c8","code","Schreibe eine Python-Funktion iban_pruefen(iban), die die Prüfsumme einer IBAN nach dem Modulo-97-Verfahren prüft und True oder False liefert. Leerzeichen sollen ignoriert werden."+C,
  "assert iban_pruefen('DE89 3704 0044 0532 0130 00')\nassert not iban_pruefen('DE89 3704 0044 0532 0130 01')\nassert iban_pruefen('GB82WEST12345698765432')","code")
# Kontext: Servertabelle mit festem Seed
r = random.Random(20261206)
orte = ["Frankfurt","Berlin","München","Hamburg","Köln"]
rams = r.sample(range(16, 2049, 8), 250)
zeilen = []; tab = []
for i in range(250):
    name = "srv-%03d" % (i + 1); ip = "10.%d.%d.%d" % (r.randint(0,255), r.randint(0,255), r.randint(1,254))
    ort = r.choice(orte); tab.append((name, ip, rams[i], ort))
    zeilen.append("Server %s hat die IP %s, %d GB RAM und steht in %s." % (name, ip, rams[i], ort))
T = "Inventarliste:\n" + "\n".join(zeilen) + "\n\n"
x = tab[137]; y = max(tab, key=lambda t: t[2])
a("k1","kontext",T+"Welche IP-Adresse hat der Server %s?" % x[0]+S, x[1], "text")
a("k2","kontext",T+"Welcher Server hat am meisten RAM? Nenne seinen Namen."+S, y[0], "text")
a("k3","kontext",T+"Wie viele Server stehen in Köln?"+S, sum(1 for t in tab if t[3]=="Köln"))
a("k4","kontext",T+"Wie viel RAM in GB haben alle Server in Hamburg zusammen?"+S, sum(t[2] for t in tab if t[3]=="Hamburg"))
# Format
a("f1","format","Gib ausschließlich ein gültiges JSON-Objekt aus, ohne weiteren Text, mit den Feldern \"stadt\" (String), \"einwohner\" (Ganzzahl, ungefähr) und \"bundesland\" (String) für die Stadt München.","", "json")
a("f2","format","Antworte mit genau drei Wörtern und sonst nichts: Welche Farbe hat der Himmel bei klarem Wetter am Tag?","blau","drei")
json.dump(A, open("aufgaben.json","w"), ensure_ascii=False, indent=1)
print(len(A), "Aufgaben;", "k3", A[-4]["erwartet"] if False else "", [t["erwartet"] for t in A if t["art"]=="kontext"])
