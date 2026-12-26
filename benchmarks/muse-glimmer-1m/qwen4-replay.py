"""Replay a Qwen4 journal using the same generator as the Muse experiments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

from replay import build, score


def request(port, messages, seed, follow=False):
    data = dict(model='qwen4', messages=messages, temperature=1.0, top_p=0.95,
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
    parser.add_argument('--port', type=int, default=18886)
    parser.add_argument('--target', type=int, required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--verify-only', action='store_true', help='Offline input hash check')
    args = parser.parse_args()
    with Path(__file__).with_name('qwen4-tp.csv').open(encoding='utf-8') as f:
        matches = [r for r in csv.DictReader(f) if r['part']=='main'
                   and int(r['target']) == args.target and int(r['seed']) == args.seed]
    if not matches:
        parser.error('No matching target and seed in results.csv')
    text, expected, old, name = build(int(matches[0]['rows']), args.seed)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if any(digest != r['input_hash'] for r in matches):
        raise ValueError('Input hash mismatch. Check Python version and generator.')
    print(json.dumps(dict(input_hash=digest, expected=expected, superseded=old,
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
