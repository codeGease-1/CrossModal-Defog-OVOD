"""Portable development-only reproduction; frozen research modules stay unchanged."""
import argparse,hashlib,json,platform,subprocess,sys,zipfile,stat,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def execute(script,*args):
    subprocess.run([sys.executable,"-u",str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)
def config(name,changes,path):
    c=json.loads((ROOT/"configs"/name).read_text());c.update(changes)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==c,"Config differs; choose a new work directory"
    else:path.write_text(json.dumps(c,ensure_ascii=False,indent=2)+"\n")
    return c
def doctor():
    import torch,numpy,PIL,importlib.metadata as md
    return {"python":platform.python_version(),"torch":torch.__version__,"cuda_runtime":torch.version.cuda,
        "cuda_available":torch.cuda.is_available(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy":numpy.__version__,"Pillow":PIL.__version__,
        "notebook_packages":{k:md.version(k) for k in ["nbformat","nbclient","ipykernel"]},
        "reproducer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_status":subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
def unpack(archive,dest):
    archive=archive.resolve();dest=dest.resolve()
    if dest.exists():raise FileExistsError("Choose a new extraction directory")
    h=hashlib.md5()
    with archive.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    if h.hexdigest()!="82a4d5f5d6eff35989a64bbf233fa65c":raise ValueError("RSHaze+ publisher MD5 differs")
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            p=dest/m.filename
            if not p.resolve().is_relative_to(dest) or stat.S_ISLNK(m.external_attr>>16):raise ValueError("Unsafe archive member")
        dest.mkdir(parents=True);z.extractall(dest)
    return dest/"RSHaze+"
def synthetic(cache):
    import numpy as np
    from scripts.dehazing.common import write
    from scripts.dehazing.data import procedural
    from PIL import Image
    cache.mkdir(parents=True);(cache/"cache").mkdir();(cache/"images").mkdir()
    for split,n in [("train",5),("test",2)]:
        rows=[];xs=[];ys=[]
        for si,sub in enumerate(["RSHaze_G","RSHaze_L","RSHaze_S"]):
            for i in range(n):
                seed=si*100+i+(1000 if split=="test" else 0)
                y=procedural(seed,512);x=np.rint(y.astype(np.float32)*.65+255*.35).clip(0,255).astype(np.uint8)
                hazy_path=cache/"images"/f"{sub}_{split}_{i}.png";Image.fromarray(x).save(hazy_path)
                rows.append({"hazy":str(hazy_path),"id":f"{sub}_{split}_{i}","subset":sub,"split":split,"filename":f"{i}.png",
                    "clean_pixel_sha256":hashlib.sha256(y.tobytes()).hexdigest()});xs.append(x);ys.append(y)
        np.save(cache/"cache"/(split+"_hazy.npy"),np.stack(xs));np.save(cache/"cache"/(split+"_clean.npy"),np.stack(ys))
        write(cache/(split+"_manifest.json"),rows)
    write(cache/"archive_identity.json",{"source":"procedural smoke data, NOT RSHaze+","not_research_metrics":True})
def baseline(work,cache,smoke=False):
    import torch
    if not torch.cuda.is_available():raise RuntimeError("CUDA GPU required for training")
    from scripts.dehazing.common import seed_all,write
    from scripts.dehazing_grouped.run import setup,train,MODES
    from scripts.dehazing_grouped.fit_guidance import main as guidance
    out=work/"grouped";cp=work/"configs/grouped.json"
    changes={"native_cache_source":str(cache),"output":str(out),"dataset":"native arrays and hashed manifests",
        "test_policy":"Development only. Do not call freeze_and_test in this reproduction."}
    if smoke:changes.update(steps=2,guidance_steps=2,save_every=1,eval_every=1,batch_size=2)
    cfg=config("rshaze_grouped_20261110.json",changes,cp)
    if out.exists():raise FileExistsError("Output already exists; use another work directory")
    seed_all(cfg["seed"]);p=setup(cfg);execute("scripts/dehazing_tools/check_grouped_data.py","--config",cp)
    guidance(cfg)
    for mode in MODES:train(cfg,mode,p)
    write(out/"status.json",{"status":"complete","stage":"development_only","test_evaluated":False,"smoke":smoke})
    # Native cache files named test are original storage partitions; group indices determine actual development access.
def followup(work,stage,smoke=False):
    cp=work/"configs"/(stage+".json")
    if stage=="refinement":
        changes={"parent":str(work/"grouped"),"output":str(work/"refinement")}
        name="rshaze_refine_20261110.json";script="scripts/dehazing_refine/run.py";audit="scripts/dehazing_refine_audit/review.py"
    else:
        changes={"parent":str(work/"grouped"),"previous":str(work/"refinement"),"output":str(work/"inside")}
        name="rshaze_inside_20261110.json";script="scripts/dehazing_inside/experiment.py";audit="scripts/dehazing_inside_review/audit.py"
    if smoke:changes.update(steps=2,eval_every=1,batch_size=2)
    config(name,changes,cp);execute(script,"--config",cp);execute(audit,"--config",cp)
def main(a):
    if a.stage=="doctor":print(json.dumps(doctor(),indent=2));return
    work=a.work_dir.resolve()
    if work==ROOT or ROOT in work.parents:raise ValueError("Put data/outputs outside the Git project")
    if a.stage=="prepare":
        if not a.archive:raise ValueError("--archive required")
        if work.exists():raise FileExistsError("Use new work directory")
        work.mkdir(parents=True);ds=unpack(a.archive,work/"dataset")
        execute("scripts/dehazing_tools/build_native_cache.py","--dataset",ds,"--output",work/"native")
    elif a.stage=="baseline":baseline(work,(a.native_cache or work/"native").resolve())
    elif a.stage in ["refinement","inside"]:followup(work,a.stage)
    elif a.stage=="smoke":
        if work.exists():raise FileExistsError("Smoke work directory must be new")
        work.mkdir(parents=True);synthetic(work/"native")
        baseline(work,work/"native",True)
        followup(work,"refinement",True);followup(work,"inside",True)
        (work/"SMOKE_COMPLETE.json").write_text(json.dumps({"scope":"Synthetic end-to-end functional check only. Not research results.","environment":doctor(),"test_evaluated":False},indent=2))
    elif a.stage=="summary":
        summary={}
        for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]:
            p=work/"grouped/models"/mode/"selected_development_summary.json"
            if p.exists():summary[mode]=json.loads(p.read_text())["subset_macro"]
        for st,file in [("refinement","review/development_summary.json"),("inside","review/results.json")]:
            p=work/st/file
            if p.exists():summary[st]=json.loads(p.read_text())
        print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["doctor","prepare","baseline","refinement","inside","smoke","summary"])
    p.add_argument("--work-dir",type=Path,default=Path.cwd().parent/"dehaze-reproduction");p.add_argument("--archive",type=Path);p.add_argument("--native-cache",type=Path)
    main(p.parse_args())
