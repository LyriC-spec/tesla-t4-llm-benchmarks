"""Verify the published tensor-split inputs offline, or replay one short task."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from matrix import PROMPTS, cfg, order, plan
from quality import score_sql, words
from replay import build

def read(name):
    with Path(__file__).with_name(name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def verify():
    hashes = {}
    for row in read('results.csv'):
        if row['part'] != 'main':
            continue
        key = int(row['target']), int(row['seed'])
        if key[0] in (4096, 120000, 240000, 480000):
            if key not in hashes:
                hashes[key] = sha(build(int(row['rows']), key[1])[0])
            assert hashes[key] == row['input_text_sha256']

    required = {(l, c['ctx'], t, s, part) for l,c,t,seeds in plan(True)
                for s in seeds for part in ('main', 'follow')}
    required.update((l, 131072, 0, s, task) for l in order(131072, True)
                    for s in (41,42) for task in PROMPTS)
    required.update((l, 131072, 4096, 43, 'main') for l in order(131072, True)+['s3','u0'])
    for row in read('tp-checks.csv') + read('tp-runs.csv'):
        label = row['mode']
        window, target, seed = [int(row[k]) for k in ('context','target','seed')]
        part = row['part']
        required.remove((label, window, target, seed, part))
        config = cfg(label, window)
        assert row['collective'] == config['reduce'] and int(row['limit']) == config['draft']
        assert row['mirrored'] == str(int(bool(config['draft'] or config['control'])))
        assert row['drafter'] == ('CUDA0' if config['extra'] else 'both' if config['draft'] else 'off')
        digest = sha(PROMPTS[part]) if part in PROMPTS else hashes[target,seed]
        assert digest == row['input_hash']
        assert 0 <= int(row['accepted']) <= int(row['proposed'])
        assert 0 <= int(row['score']) <= int(row['out_of'])
        if part == 'main':
            assert int(row['cached']) == 0 and abs(int(row['prompt']) - target) < 512
        if part == 'follow':
            assert int(row['cached']) > target - 480
        if row['rounds']:
            assert abs(float(row['draft_ms'])/int(row['rounds'])-float(row['draft_ms_per_call'])) < 0.001
            assert abs(float(row['generation_ms'])/int(row['rounds'])-float(row['decode_ms_per_call'])) < 0.001
    assert not required, sorted(required)
    print('Input hashes, coverage and counter checks passed.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=sorted(PROMPTS), help='Use a running local llama-server')
    parser.add_argument('--port', type=int, default=18885)
    parser.add_argument('--seed', type=int, choices=[41,42], default=41)
    args = parser.parse_args()
    if not args.task:
        return verify()
    data = dict(model='muse1.5', messages=[dict(role='user', content=PROMPTS[args.task])],
                seed=args.seed, temperature=1.0, top_p=0.95, top_k=64, min_p=0.0,
                max_tokens=4096, cache_prompt=False, stream=False)
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                                 json.dumps(data, ensure_ascii=False).encode(),
                                 {'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as f:
        result = json.load(f)
    elapsed = time.monotonic() - start
    choice = result['choices'][0]
    answer = choice['message'].get('content') or ''
    metrics = (dict(sql_fixtures_passed=score_sql(answer)) if args.task == 'sql'
               else dict(words=words(answer), in_range=100 <= words(answer) <= 140))
    print(json.dumps(dict(answer=answer, **metrics, elapsed_s=elapsed,
                          finish=choice['finish_reason'], timings=result['timings']),
                     ensure_ascii=False))

if __name__ == '__main__':
    main()
