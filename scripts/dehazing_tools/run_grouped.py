"""Safe start/resume wrapper. Completed frozen outputs are never modified."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write
from scripts.dehazing_grouped.data import sources
from scripts.dehazing_grouped.run import main
def run():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/rshaze_grouped_20261110.json")
    p.add_argument("--output");p.add_argument("--native-cache");p.add_argument("--resume",action="store_true");p.add_argument("--dry-run",action="store_true");a=p.parse_args()
    cfg=read(a.config)
    if a.output:cfg["output"]=str(Path(a.output).resolve())
    if a.native_cache:cfg["native_cache_source"]=str(Path(a.native_cache).resolve())
    out=Path(cfg["output"]);state=read(out/"status.json") if (out/"status.json").exists() else {}
    if (out/"protocol.json").exists():
        protocol=read(out/"protocol.json")
        assert protocol["config"]==cfg and protocol["source_sha256"]==sources(),"Frozen config/source differs; use a new directory"
    if a.dry_run:
        print({"output":str(out),"status":state,"resume_required":out.exists() and state.get("status")!="complete","source_files":len(sources())});return
    if state.get("status")=="complete":print("Completed frozen experiment preserved:",out);return
    if out.exists() and not a.resume:raise FileExistsError("Use --resume for matching partial experiment or a new output directory")
    cache=Path(cfg["native_cache_source"])
    assert all((cache/n).exists() for n in ["train_manifest.json","test_manifest.json","cache/train_clean.npy","cache/train_hazy.npy","cache/test_clean.npy","cache/test_hazy.npy"]),"Build native cache first"
    out.mkdir(parents=True,exist_ok=True);config=out/"run_config.json"
    if config.exists():assert read(config)==cfg
    else:write(config,cfg)
    main(str(config))
if __name__=="__main__":run()
