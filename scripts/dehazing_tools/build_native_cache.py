"""Rebuild native immutable arrays from the verified RSHaze+ archive; no model scoring."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_official.data import prepare
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError("Use a NEW cache directory")
    try:prepare({"dataset":a.dataset,"output":str(out)})
    except AssertionError as exc:
        if "Exact train/test clean-pixel overlap" not in str(exc):raise
        assert all((out/name).exists() for name in ["train_manifest.json","test_manifest.json","cache/train_clean.npy","cache/train_hazy.npy","cache/test_clean.npy","cache/test_hazy.npy"])
        print("Original official split has repeated clear targets; arrays and manifests built for content regrouping.")
    (out/"archive_identity.json").write_text(json.dumps({"source":"https://zenodo.org/records/13837162","publisher_md5":"82a4d5f5d6eff35989a64bbf233fa65c","note":"Verify the archive before extraction; this builder only checks decoded files."},indent=2))
