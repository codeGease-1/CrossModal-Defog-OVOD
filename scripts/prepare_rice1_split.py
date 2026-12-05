#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, os, random, tempfile
from pathlib import Path
from PIL import Image

ROOT = Path(os.environ.get("RICE_ROOT", "/root/gpufree-share/datasets/RICE")).expanduser()
ARCHIVE = Path(os.environ.get("RICE_ARCHIVE", "/root/gpufree-data/RICE_DATASET.zip")).expanduser()
MANIFEST = ROOT / "rice1_split_manifest_seed42.json"
SEED = 42
EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def sha256_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def canonical_sha(payload):
    body=dict(payload)
    body.pop("manifest_sha256", None)
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def records():
    cloud=sorted((ROOT/"RICE1"/"cloud").iterdir(), key=lambda p:p.name)
    label={p.name:p for p in (ROOT/"RICE1"/"label").iterdir() if p.is_file() and p.suffix.lower() in EXT}
    out=[]
    for c in cloud:
        if not c.is_file() or c.suffix.lower() not in EXT: continue
        if c.name not in label: raise ValueError(f"missing label for {c.name}")
        with Image.open(c) as ic, Image.open(label[c.name]) as il:
            if ic.size != (512,512) or il.size != (512,512) or ic.mode != "RGB" or il.mode != "RGB":
                raise ValueError(f"invalid dimensions/mode for {c.name}")
        out.append({"name":c.stem,"input":c.relative_to(ROOT).as_posix(),"target":label[c.name].relative_to(ROOT).as_posix()})
    if len(out)!=500: raise ValueError(f"expected 500 RICE1 pairs, found {len(out)}")
    return out

pairs=records()
random.Random(SEED).shuffle(pairs)
payload={
 "format_version":1,
 "dataset":"RICE1",
 "seed":SEED,
 "split_method":"sorted cloud/label pairs shuffled with random.Random(seed), 360 train / 40 val / 100 sealed test",
 "source_archive":{"path":str(ARCHIVE),"sha256":sha256_file(ARCHIVE)},
 "counts":{"all":500,"train":360,"val":40,"test":100},
 "train":pairs[:360],"val":pairs[360:400],"test":pairs[400:],
}
payload["manifest_sha256"]=canonical_sha(payload)
ROOT.mkdir(parents=True,exist_ok=True)
if MANIFEST.exists():
    old=json.loads(MANIFEST.read_text())
    if old.get("manifest_sha256") != canonical_sha(old) or old.get("manifest_sha256") != payload["manifest_sha256"]:
        raise ValueError("existing manifest differs or has invalid SHA")
else:
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=ROOT,delete=False) as f:
        json.dump(payload,f,ensure_ascii=False,indent=2); f.write("\n"); tmp=Path(f.name)
    tmp.replace(MANIFEST)
print(json.dumps({"manifest":str(MANIFEST),"manifest_sha256":payload["manifest_sha256"],"archive_sha256":payload["source_archive"]["sha256"],"counts":payload["counts"]},indent=2))
