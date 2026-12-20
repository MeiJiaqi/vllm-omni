"""Verify paired image identity and report request-wall and worker timings separately."""
from pathlib import Path
import json, math, random, statistics as st, sys
def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def stats(values):
    return dict(mean=st.mean(values), median=st.median(values), maximum=max(values), minimum=min(values))
def paired(x,y):
    delta=[a-b for a,b in zip(x,y,strict=True)]
    n=len(delta)
    rng=random.Random(555819)
    draws=sorted(sum(rng.choices(delta,k=n))/n for _ in range(25000))
    return dict(A=stats(x),B=stats(y),saved_s=st.mean(delta),median_pair_saved_s=st.median(delta),reduction_percent=100*(1-sum(y)/sum(x)),speedup=sum(x)/sum(y),wins=sum(d>0 for d in delta),paired_mean_bootstrap_95_s=[draws[624],draws[24374]],deltas_s=delta)
def summarize(root):
    both={m:read(root/m/'requests.jsonl') for m in 'AB'}
    formal={m:[r for r in data if not r['warmup']] for m,data in both.items()}
    n=len(formal['A'])
    assert n>0 and n==len(formal['B'])
    prompts=read(Path(__file__).with_name("prompts.jsonl"))
    images=[]
    for i,(a,b) in enumerate(zip(formal['A'],formal['B'],strict=True)):
        for k in ['id','text','seed']:
            assert a[k]==b[k]==prompts[i][k],i
        assert a['size']==b['size']==int(root.name)
        for r,count in [(a,300),(b,50)]:
            assert len(r['ranks'])==2
            assert all(rank["rows"]==300 and rank["calls"]==count for rank in r['ranks'])
        images.append({'id':a['id'],'rgb_match':a['rgb_sha256']==b['rgb_sha256'],'a':a['http_s'],'b':b['http_s'],'saved':a['http_s']-b['http_s']})
    diff=[r for r in read(root/'diff.jsonl') if not r['warmup']]
    assert [r['id'] for r in diff]==[r['id'] for r in images]
    assert all((d['max_abs']==0)==r['rgb_match'] for r,d in zip(images,diff))
    out=dict(pairs=n,size=int(root.name),images=images,rgb_match=sum(r['rgb_match'] for r in images),
        max_abs=max(r["max_abs"] for r in diff), changed_pixels=sum(r["changed_pixels"] for r in diff),
        warmup={m:[r["http_s"] for r in both[m] if r['warmup']] for m in 'AB'})
    for k in ['http_s','model_s','other_s']:
        vals=[[r[k] if k!='other_s' else r["http_s"]-r["model_s"] for r in formal[m]] for m in 'AB']
        out[k]=paired(*vals)
    for k in ['peak_alloc_GiB','peak_reserved_GiB']:
        out[k]={m:[max(r["ranks"][i][k] for r in formal[m]) for i in range(2)] for m in 'AB'}
    for tag in ['ViT-B-16','ViT-B-32']:
        f=[root/m/('scores-'+tag+'.json') for m in 'AB']
        if all(p.exists() for p in f):
            a,b=[json.loads(p.read_text()) for p in f]
            assert all([case["id"] for case in s["cases"]]==[r["id"] for r in images] for s in (a,b))
            out[tag]=dict(A=a['mean'],B=b['mean'],max_abs_delta=max(abs(s["score"]-t["score"]) for s,t in zip(a["cases"],b["cases"])))
    print(json.dumps({k:v for k,v in out.items() if k not in ('images','other_s')},indent=2))
    (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': summarize(Path(sys.argv[1]))
