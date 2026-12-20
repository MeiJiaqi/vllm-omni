"""Independent offline verification of the full-size PNGs and CLIP inputs."""
import hashlib, json, sys
from pathlib import Path
from PIL import Image
from analyze import read

def verify(raw, local):
    validated=[]
    for pair in read(raw/'diff.jsonl'):
        if pair["warmup"]:continue
        item=pair['id']
        evidence={}
        for tag in ("A","B"):
            p=local/tag/'full'/(item+".png")
            rec=next(i for i in read(raw/tag/'requests.jsonl') if i["id"]==item)
            assert p.stat().st_size==rec['bytes']
            with Image.open(p) as im:
                im.load()
                assert im.format=="PNG" and im.mode=="RGB" and im.size==(int(raw.name),)*2
                image_hash=hashlib.sha256(im.tobytes()).hexdigest()
                assert image_hash==rec["rgb_sha256"]
                preview=im.resize((224,224),Image.Resampling.BICUBIC)
                with Image.open(raw/tag/'inputs'/(item+".png")) as clip_input:
                    assert preview.tobytes()==clip_input.tobytes()
                extrema=im.getextrema()
                assert any(hi>lo for lo,hi in extrema)
                evidence[tag]=dict(rgb_sha256=image_hash, png_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                   clip_rgb_sha256=hashlib.sha256(preview.tobytes()).hexdigest(),extrema=extrema)
        assert (evidence['A']['rgb_sha256']==evidence['B']['rgb_sha256'])==(pair['changed_pixels']==0)
        print(item, evidence['A']['png_sha256']==evidence['B']['png_sha256'])
        validated.append(dict(id=item,**evidence))
    (raw/'verified.json').write_text(json.dumps(validated,indent=2)+'\n')
if __name__=="__main__": verify(Path(sys.argv[1]),Path(sys.argv[2]))
