"""Replay the two-system Muse 1.5 lookup test against a local llama-server."""
import argparse
import csv
import hashlib
import json
import random
import re
import time
import urllib.request
from pathlib import Path

PLACES = [
    'Ahornfeld', 'Birkenau', 'Dornheim', 'Eichental', 'Falkenort',
    'Ginsterau', 'Hirschwalde', 'Kieselberg', 'Lindenried', 'Moosburg',
    'Nussbach', 'Quellborn', 'Sonnenau', 'Waldhagen',
]


def build(rows, seed):
    """Keep the original PRNG call order, line endings and UTF-8 text."""
    rng = random.Random(938421 + seed)
    names = PLACES.copy()
    rng.shuffle(names)
    codes = rng.sample(range(100000, 1000000), 16)
    expected = {name: str(codes[i]) if i < 12 else 'FEHLT'
                for i, name in enumerate(names)}
    old = {names[8+i]: str(codes[12+i]) for i in range(4)}
    entries = {}

    def insert(n, key, value):
        entries[n] = (f'\nSchrankregister | Standort {key} | '
                      f'gültiger Schrankcode {value}.\n')

    for i, (key, value) in enumerate(old.items()):
        insert((2*i+1)*rows//24, key, value)
    for i, (key, value) in enumerate(list(expected.items())[:12]):
        insert((2*i+1 if i >= 4 else 2*i+2)*rows//24, key, value)
    assert len(entries) == 16

    text = ['Lies das vollständige Betriebsjournal. Bei mehreren Einträgen pro '
            'Standort gilt immer der letzte Schrankcode in Leserichtung.\n']
    for i in range(rows):
        if i in entries:
            text.append(entries[i])
        text.append(
            f'Protokoll {i+1}, Halle {rng.randrange(100)}. Im Abschnitt '
            f'{rng.choice(["Nord","West","Ost","Süd"])} meldet der Sensor '
            f'{rng.randrange(4,39)} Grad. Die Anlage lief {rng.randrange(180)} Minuten. '
            f'Bei der Kontrolle war der Filter '
            f'{rng.choice(["sauber","trocken","feucht","verstaubt"])}.\n')
    order = PLACES.copy()
    rng.shuffle(order)
    text.append('Ende des Journals. Gib für jeden der folgenden Standorte den '
                'zuletzt genannten Schrankcode mit sechs Ziffern an. Bei fehlendem '
                'Standort schreibe FEHLT. Antworte nur mit einer Zeile pro Ort im '
                'Format Ortsname=Code. Gesucht sind ' + ', '.join(order) + '.')
    return ''.join(text), expected, old, names[9]


def score(answer, expected, old):
    """Accept only a single parseable answer per location."""
    found = {}
    for name in expected:
        pattern = r'(?im)\b' + name + r'\b[^\n\d]{0,20}?(\b\d{6}\b|\bFEHLT\b)'
        values = re.findall(pattern, answer or '')
        if len(values) == 1:
            found[name] = values[0].upper()
    return dict(correct=sum(found.get(k) == v for k, v in expected.items()),
                stale=sum(found.get(k) == v for k, v in old.items()),
                missing=sum(found.get(k) == 'FEHLT' for k, v in expected.items()
                            if v == 'FEHLT'), parsed=len(found))


def request(port, messages, seed, follow=False):
    data = dict(model='muse1.5', messages=messages, temperature=1.0, top_p=0.95,
                top_k=64, min_p=0.0, seed=seed, cache_prompt=follow,
                max_tokens=512 if follow else 1536, stream=False)
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        json.dumps(data, ensure_ascii=False).encode(), {'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=43200) as f:
        result = json.load(f)
    elapsed = time.monotonic() - start
    choice = result['choices'][0]
    return (choice['message'].get('content') or '', dict(elapsed_s=elapsed,
            finish=choice['finish_reason'], timings=result['timings']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18885)
    parser.add_argument('--target', type=int, required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--verify-only', action='store_true', help='Offline input hash check')
    args = parser.parse_args()
    with Path(__file__).with_name('results.csv').open(encoding='utf-8') as f:
        matches = [r for r in csv.DictReader(f) if r['part']=='main'
                   and int(r['target']) == args.target and int(r['seed']) == args.seed]
    if not matches:
        parser.error('No matching target and seed in results.csv')
    text, expected, old, name = build(int(matches[0]['rows']), args.seed)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if any(digest != r['input_text_sha256'] for r in matches):
        raise ValueError('Input hash mismatch. Check Python version and generator.')
    print(json.dumps(dict(input_text_sha256=digest, expected=expected, superseded=old,
                          follow_up=name)), flush=True)
    if args.verify_only:
        return
    messages = [dict(role='user', content=text)]
    answer, data = request(args.port, messages, args.seed)
    print(json.dumps(dict(answer=answer, **score(answer,expected,old), **data)), flush=True)
    if args.target > 4096:
        messages += [dict(role='assistant', content=answer),
                     dict(role='user', content=f'Wie lautet der letzte Schrankcode für {name}? Antworte nur mit den sechs Ziffern.')]
        reply, follow = request(args.port, messages, args.seed, True)
        correct = int(re.findall(r'\b\d{6}\b',reply)==[expected[name]])
        print(json.dumps(dict(answer=reply, correct=correct, **follow)), flush=True)


if __name__ == '__main__':
    main()
