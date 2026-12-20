"""Candidate-only fresh worker comparison. Time through the entire Base64 HTTP response, before client decoding."""
import argparse, base64, hashlib, http.client, io, json, sys, time
from pathlib import Path
from PIL import Image, ImageChops

parser=argparse.ArgumentParser()
parser.add_argument("directory",type=Path)
parser.add_argument("--size",type=int,default=4096)
parser.add_argument("--count",type=int,default=10)
parser.add_argument("--start",type=int,default=0)
parser.add_argument("--control",action="store_true")
parser.add_argument("--stop",action="store_true")
parser.add_argument("--no-warmup",action="store_true")
a=parser.parse_args()
folder=a.directory
samples=[json.loads(s) for s in Path("prompts.jsonl").read_text().splitlines()]
for i in range(1750):
    if (folder/'port').exists():break
    if (folder/'service.log').exists() and 'Traceback (most recent call last)' in (folder/'service.log').read_text():raise RuntimeError("server failed")
    time.sleep(1)
port=int((folder/'port').read_text())
dest=folder/str(a.size)
dest.mkdir(exist_ok=True)

def call(item,mode,warmup=False):
    id=item['id']
    spec=dict(mode=mode,id=f"{mode}-{a.size}-{id}",prompt=item["text"],size=a.size,seed=item["seed"])
    cli=http.client.HTTPConnection("127.0.0.1",port,timeout=500)
    payload=json.dumps(spec)
    start=time.perf_counter()
    cli.request("POST","/generate",body=payload,headers={"Content-Type":"application/json"})
    res=cli.getresponse()
    body=res.read()
    dt=time.perf_counter()-start
    cli.close()
    if res.status!=200:raise RuntimeError(body[:1300])
    metadata=json.loads(body)
    png=base64.b64decode(metadata.pop('b64_json'),validate=True)
    im=Image.open(io.BytesIO(png));im.load()
    assert im.mode=="RGB" and im.size==(a.size,a.size)
    p=dest/mode
    (p/"full").mkdir(exist_ok=True,parents=True)
    (p/"inputs").mkdir(exist_ok=True,parents=True)
    (p/"full"/f"{id}.png").write_bytes(png)
    im.resize((224,224),Image.Resampling.BICUBIC).save(p/"inputs"/f"{id}.png")
    row=dict(**item,mode=mode,size=a.size,warmup=warmup,http_s=dt,model_s=max(x["model_s"] for x in metadata["ranks"]),rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest(),bytes=len(png),**metadata)
    print(time.strftime("%T"),mode,id,round(dt,4),round(row['model_s'],4),row["rgb_sha256"][:16],[(r["calls"],round(r["peak_alloc_GiB"],2)) for r in row["ranks"]],flush=True)
    with (p/"requests.jsonl").open("a") as f:print(json.dumps(row),file=f)
    return im

def pair(i,item,warm=False):
    if a.control:
        call(item,'B',warm)
        return
    ims={x:call(item,x,warm) for x in ("BA" if i%2 else "AB")}
    diff=ImageChops.difference(ims["A"],ims["B"])
    import numpy as np
    delta=np.asarray(diff)
    row=dict(id=item['id'],warmup=warm,changed_pixels=int(np.count_nonzero(delta.any(axis=2))),max_abs=int(delta.max()),mean_abs=float(delta.mean()),rmse=float(np.sqrt(np.square(delta,dtype=np.float32).mean(dtype=np.float64))))
    with (dest/"diff.jsonl").open('a') as f: print(json.dumps(row),file=f)
    print(row,flush=True)
if not a.no_warmup:pair(0,{"id":"warmup","text":"A blue ceramic teapot on a wooden table next to yellow tulips, morning light.","seed":631001},True)
for i in range(a.start,a.start+a.count):pair(i,samples[i])
if a.stop:
    con=http.client.HTTPConnection("127.0.0.1",port,timeout=30)
    con.request("POST","/stop",body="{}")
    con.getresponse().read()
