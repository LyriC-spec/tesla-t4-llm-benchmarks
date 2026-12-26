"""Replay a Qwen4 test against a local llama-server, or check all input hashes offline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / 'muse-glimmer-1m'
if SHARED.is_dir():
    sys.path.insert(0, str(SHARED))
from replay import build, score
from matrix import PROMPTS
from quality import score_sql, words


def call(args, messages, limit, follow=False):
    data = dict(model='qwen4', messages=messages, temperature=1.0, top_p=0.95,
                top_k=64, min_p=0.0, seed=args.seed, cache_prompt=follow,
                max_tokens=limit, stream=False)
    req = urllib.request.Request(
        f'http://127.0.0.1:{args.port}/v1/chat/completions',
        json.dumps(data, ensure_ascii=False).encode(), {'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as response:
        result = json.load(response)
    choice = result['choices'][0]
    return choice['message'].get('content') or '', dict(
        elapsed_s=time.monotonic()-start, finish=choice['finish_reason'], timings=result['timings'])


def inputs():
    source = {}
    for fn in ('checks.csv','requests.csv','large.csv','micro.csv'):
        with (HERE/fn).open(encoding='utf-8') as f:
            for x in csv.DictReader(f):
                key = (x['task'],int(x['target']),int(x['seed']))
                desc = x['rows'],x['input_hash']
                if x['task'] == 'follow':
                    key = ('main', *key[1:])
                if source.setdefault(key,desc) != desc:
                    raise ValueError(f'Inconsistent input {key}')
    for (task, target, seed),(rows,digest) in source.items():
        prompt = PROMPTS[task] if task in PROMPTS else build(int(rows),seed)[0]
        if hashlib.sha256(prompt.encode()).hexdigest() != digest:
            raise ValueError(f'Input hash mismatch {task}, {target}, {seed}')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18886)
    parser.add_argument('--task', choices=['main','prose','sql','warm'],default='main')
    parser.add_argument('--target', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--verify-only', action='store_true')
    args=parser.parse_args()
    source=inputs()
    if args.verify_only:
        print(f'Verified {len(source)} distinct inputs.')
        return
    if args.task == 'warm':
        args.seed = 42
        text = 'Wie viel ist 17 plus 8? Antworte nur mit der Zahl.'
        limit = 160
    elif args.task in PROMPTS:
        text = PROMPTS[args.task]
        limit = 4096
    else:
        key = ('main',args.target,args.seed)
        if key not in source:
            parser.error('No published journal for that target and seed.')
        text,expected,old,name = build(int(source[key][0]),args.seed)
        limit = 1536
    messages = [dict(role='user',content=text)]
    answer, data = call(args,messages,limit)
    if args.task == 'prose':
        data.update(words=words(answer), in_range=100<=words(answer)<=140)
    if args.task == 'sql':
        data.update(fixtures_passed=score_sql(answer))
    if args.task == 'main':
        data.update(score(answer,expected,old))
    print(json.dumps(dict(answer=answer,**data),ensure_ascii=False),flush=True)
    if args.task == 'main' and args.target>4096:
        messages += [dict(role='assistant',content=answer),dict(role='user',
                     content=f'Wie lautet der letzte Schrankcode für {name}? Antworte nur mit den sechs Ziffern.')]
        reply, follow = call(args,messages,512,True)
        correct = int(re.findall(r'\b\d{6}\b',reply)==[expected[name]])
        print(json.dumps(dict(answer=reply,correct=correct,**follow)),flush=True)


if __name__ == '__main__':
    main()
