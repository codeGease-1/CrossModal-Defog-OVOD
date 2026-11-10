import argparse,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write
def main(config):
    cfg=read(config);out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True);started=time.time()
    stages=[("contracts",["scripts/dehazing/contracts.py","--output",str(out)]),
            ("prepare",["scripts/dehazing/prepare.py","--config",config]),
            ("guidance",["scripts/dehazing/fit_guidance.py","--config",config])]
    stages += [(mode,["scripts/dehazing/train.py","--config",config,"--mode",mode]) for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]]
    stages += [("evaluate",["scripts/dehazing/evaluate.py","--config",config]),("report",["scripts/dehazing/report.py","--config",config])]
    for name,args in stages:
        write(out/"status.json",{"stage":name,"status":"running","started_unix":started,"updated_unix":time.time()})
        print("STAGE",name,flush=True)
        try:subprocess.run([sys.executable,"-u"]+args,cwd=ROOT,check=True)
        except Exception as exc:
            write(out/"status.json",{"stage":name,"status":"failed","error":repr(exc),"started_unix":started,"updated_unix":time.time()});raise
    write(out/"status.json",{"stage":"complete","status":"complete","started_unix":started,"finished_unix":time.time()})
    print("ALL_COMPLETE",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
