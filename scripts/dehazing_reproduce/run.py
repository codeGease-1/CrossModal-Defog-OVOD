"""Reproduce round two from its explicitly frozen round-one H estimators and data."""
import argparse,copy,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,digest,sources
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/dehazing_20261110.json")
    p.add_argument("--output",required=True,help="New absolute cloud output directory")
    p.add_argument("--parent",required=True,help="Complete round-one output with frozen guidance and cache")
    p.add_argument("--run",action="store_true",help="Without this option only verify and print the plan")
    a=p.parse_args();cfg=read(a.config);parent=Path(a.parent).resolve();out=Path(a.output).resolve()
    if out.exists():raise FileExistsError("Use a new output directory")
    if out==parent or parent in out.parents or out in parent.parents:raise ValueError("Outputs may not overlap")
    status=read(parent/"status.json")
    assert status["status"]=="complete"
    pp=read(parent/"protocol.json")
    assert pp["config"]["dataset"]==cfg["dataset"],"Dataset source differs"
    hashes={}
    for kind in ["rgb","dynamic"]:
        path=parent/"guidance"/kind/"portable.pth"
        hashes[kind]=digest(path)
        assert hashes[kind]==read(parent/"guidance"/kind/"COMPLETE.json")["portable_sha256"]
    print(json.dumps({"new_output":str(out),"parent":str(parent),"guidance_sha256":hashes,
                     "config_changes":{"output":str(out),"guidance_reused_from":str(parent)},
                     "mode":"execute" if a.run else "verified dry run"},indent=2))
    if not a.run:return
    cfg=copy.deepcopy(cfg);cfg.update(output=str(out),guidance_reused_from=str(parent))
    out.mkdir(parents=True);(out/"cache").symlink_to(parent/"cache",target_is_directory=True)
    for name in ["train_manifest.json","development_manifest.json","data_audit.json"]:shutil.copy2(parent/name,out/name)
    shutil.copytree(parent/"guidance",out/"guidance")
    protocol=copy.deepcopy(pp);protocol.update(config=cfg,source_sha256=sources(),parent_protocol_sha256=digest(parent/"protocol.json"),
        reused_guidance_sha256=hashes,budget={"guidance_steps_per_model":0,"guidance_reused_steps_per_model":800,
                                           "dehazing_steps_per_model":cfg["steps"],"seeds":[cfg["seed"]]})
    write(out/"protocol.json",protocol);config=out/"run_config.json";write(config,cfg)
    subprocess.run([sys.executable,"-u","scripts/dehazing/run.py","--config",str(config)],cwd=ROOT,check=True)
    subprocess.run([sys.executable,"-u","scripts/dehazing_runtime/verify.py","--config",str(config)],cwd=ROOT,check=True)
if __name__=="__main__":main()
