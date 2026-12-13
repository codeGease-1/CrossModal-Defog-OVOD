"""Stage byte-verified Train/Val images in this node's temporary read cache."""
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.prepare_phase2b_from_last import MANIFEST, ROOT, read_manifest

dataset = ROOT.parent / "datasets/SateHaze1k"
manifest = read_manifest(MANIFEST)
relative_paths = sorted({row[key] for name in ("train", "val") for row in manifest[name]
                         for key in ("input", "target")})
destination = Path(tempfile.mkdtemp(prefix="pphd-clean624-phase2b-", dir="/tmp"))


def cache_one(relative):
    source = (dataset / relative).resolve(strict=True)
    assert source.is_relative_to(dataset)
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    original = source.read_bytes()
    target.write_bytes(original)
    digest = hashlib.sha256(original).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    return str(source), {"cache": str(target), "sha256": digest, "bytes": len(original)}


with ThreadPoolExecutor(max_workers=12) as workers:
    copied = dict(workers.map(cache_one, relative_paths))
index = ROOT / "evidence/train_val_cache.json"
temporary = index.with_suffix(".tmp")
temporary.write_text(json.dumps(copied), encoding="utf-8")
temporary.replace(index)
print(f"Verified {len(copied)} Train/Val files, {sum(row['bytes'] for row in copied.values()):,} bytes")
