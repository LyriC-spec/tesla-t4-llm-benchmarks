"""Paired Muse Glimmer 1.5 tests. For labels, see the table in the report."""
from pathlib import Path
import json
PROMPTS={
'prose': 'Erkläre einem zwölfjährigen Kind in 100 bis 140 deutschen Wörtern, warum sich zwei Menschen beim Kofferpacken helfen können, aber ein Koffer auf dem Weg zum Bahnhof dadurch nicht doppelt so schnell ankommt. Übertrage das Beispiel am Ende auf zwei Grafikkarten. Schreibe einen Fließtext ohne Überschrift.',
'sql': 'Schreibe genau eine SQLite-Abfrage ohne Kommentare, Markdown oder Erklärung. Die Tabelle messung(karte TEXT, wert INTEGER) enthält Messwerte und NULL-Werte. Gib pro Karte genau zwei Spalten aus, karte und die Summe aller positiven Werte. Behalte nur Karten mit mindestens zwei positiven Messungen. Doppelte Messwerte zählen mit. Sortiere nach Summe absteigend, bei gleicher Summe nach karte aufsteigend.'
}
def cfg(label,ctx):
    return dict(ctx=ctx,draft=int(label[1:]),kv='f16',split='tensor',reduce='internal' if label[0]=='i' else 'nccl',
                extra='--spec-draft-device CUDA0' if label[0]=='s' else '',control=label in ('n0','i0'))
def order(ctx,single):
    keys=['n0','n15','i3','n7','i11','i0','i15','n3','i7','n11']
    if single:keys.insert(1,'s15')
    if ctx==262144:keys.reverse()
    if ctx==524288:keys=keys[5:]+keys[:5]
    return keys
def plan(single):
    for ctx,target in ((131072,120000),(262144,240000),(524288,480000)):
        for j,label in enumerate(order(ctx,single)):
            seeds=[41,42] if (j+(ctx==262144))%2==0 else [42,41]
            yield label,cfg(label,ctx),target,seeds
def records(file):
    return [json.loads(s) for s in Path(file).read_text().splitlines()] if Path(file).exists() else []
