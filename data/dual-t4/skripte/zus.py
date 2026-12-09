import json,glob,os
for f in sorted(glob.glob('/mnt/apps/messung/llama/*.jsonl')):
    n=os.path.basename(f)[:-6]
    r={}
    for l in open(f):
        d=json.loads(l); r["pp%d"%d["n_prompt"] if d["n_prompt"] else "tg%d"%d["n_gen"]]=d["avg_ts"]
    print("%-48s pp512 %7.1f  pp2048 %7.1f  tg128 %6.1f" % (n, r.get("pp512",0), r.get("pp2048",0), r.get("tg128",0)))
