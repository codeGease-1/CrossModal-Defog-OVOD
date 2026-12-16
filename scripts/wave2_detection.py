"""One-shot detection. No test metadata access until the development gate passes."""
import copy
import time
from unittest.mock import patch

import numpy as np
import torch
import torchvision
from ultralytics.utils.nms import TorchNMS

from scripts.wave1_dev import front, detector, ARMS, probe
from scripts.wave2 import RUN, ROOT, read, sha256, atomic_json

OUT = RUN/"detection"
PLAN = ROOT/"reports/wave2_preregistration.md"
LIMIT = 0.002


def input_image(path):
    with probe.Image.open(path) as im:
        assert im.getexif().get(274,1)==1
        return np.asarray(im.convert("RGB"))


def nms(raw,labels,legacy):
    # Wave 1 default and torchvision use identical Ultralytics preprocessing.
    def invoke():
        return probe.non_max_suppression(raw.clone(),conf_thres=probe.CONF,iou_thres=probe.IOU,
                                         max_det=1000,max_time_img=10.)
    if legacy:
        with patch.object(torchvision.ops,"nms",TorchNMS.nms):
            boxes=invoke()
    else:
        boxes=invoke()
    kept=torch.tensor(list(labels),device=raw.device)
    return [b[torch.isin(b[:,5].long(),kept)][:probe.MAX_DET] for b in boxes]


def metrics(truth,records):
    m=probe.summarize_coco(copy.deepcopy(truth),records)
    return dict(ap50=m["ap50"],ap5095=m["map50_95"],recall50=m["recall50"],boxes=len(records),
                **{c:v["ap50"] for c,v in m["per_class"].items()})


def geometry_check(ann,base,n):
    assert base.resolve(strict=True)==base and ann.resolve(strict=True)==ann
    truth=probe.COCO(str(ann))
    assert {i:v["name"] for i,v in truth.cats.items()}==probe.NAMES
    rows=sorted(truth.imgs.values(),key=lambda r:r["id"])
    assert len(rows)==n==len({r["file_name"] for r in rows})
    assert {r["file_name"] for r in rows}=={p.name for p in base.iterdir() if p.is_file()}
    swaps=[]
    for r in rows:
        path=base/r["file_name"]
        assert path.resolve(strict=True).parent==base
        with probe.Image.open(path) as im:
            w,h=im.size
            assert im.getexif().get(274,1)==1
        declared=r["width"],r["height"]
        if (w,h)!=declared:
            assert (w,h)==declared[::-1]
            swaps.append(dict(id=r["id"],declared=list(declared),actual=[w,h]))
            r.update(width=w,height=h)
    return truth,rows,dict(count=n,swaps=swaps,annotations_sha256=sha256(ann))


def predict(rows,base,model,detectors,gate):
    canvas=np.full((len(rows),640,640,3),114,dtype=np.uint8)
    shapes=[]
    for i,r in enumerate(rows):
        w,h=r["width"],r["height"]
        rw,rh,l,t=probe.geometry(h,w)
        shapes.append((w,h,rw,rh,l,t))
        frame=input_image(base/r["file_name"])
        canvas[i,t:t+rh,l:l+rw]=probe.cv2.resize(frame,(rw,rh),interpolation=probe.cv2.INTER_LINEAR)
    x=torch.from_numpy(canvas).permute(0,3,1,2).contiguous().cuda().float().div_(255)
    y=model(x).clamp(0,1)
    assert torch.isfinite(y).all()
    for i,(_,_,rw,rh,l,t) in enumerate(shapes):
        x[i,:,t:t+rh,l:l+rw]=y[i,:,t:t+rh,l:l+rw]
    output={}
    for label,(net,mapping) in detectors.items():
        pred=net(x)
        raw=pred[0] if isinstance(pred,(tuple,list)) else pred
        assert torch.isfinite(raw).all()
        for legacy in ([False,True] if gate else [False]):
            boxes=nms(raw,mapping,legacy)
            assert len(boxes)==len(rows)
            records=[]
            for r,b,(w,h,rw,rh,l,t) in zip(rows,boxes,shapes):
                b[:,[0,2]]=((b[:,[0,2]]-l)*w/rw).clamp(0,w)
                b[:,[1,3]]=((b[:,[1,3]]-t)*h/rh).clamp(0,h)
                for x0,y0,x1,y1,score,cat in b.cpu().tolist():
                    if x1>x0 and y1>y0:
                        records.append(dict(image_id=r["id"],category_id=mapping[int(cat)],
                                            bbox=[x0,y0,x1-x0,y1-y0],score=score))
            output["legacy" if legacy else label]=records
    return output


def evaluate(arm,rows,base,detectors,truth,gate):
    folder=OUT/("dev" if gate else "blind")/arm
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"metrics.json"
    if path.exists():
        return read(path)
    model=front(arm)
    combined={}
    for start in range(0,len(rows),4):
        batch=folder/f"numeric_{start:03d}.json"
        if not batch.exists():
            output=predict(rows[start:start+4],base,model,detectors,gate)
            atomic_json(batch,output)
        for key,records in read(batch).items():
            combined.setdefault(key,[]).extend(records)
    scores={key:metrics(truth,r) for key,r in combined.items()}
    atomic_json(path,scores)
    print(time.ctime(),arm,scores,flush=True)
    return scores


def gate_check(detectors):
    path=OUT/"gate.json"
    if path.exists():
        return read(path)
    truth,rows,meta=geometry_check(probe.ANNOTATIONS,probe.REAL_TRAIN,400)
    assert len(meta["swaps"])==16
    checks={}
    for arm in ("Raw","E1_u80"):
        result=evaluate(arm,rows,probe.REAL_TRAIN,{"clear":detectors["clear"]},truth,True)
        diff={k:result["clear"][k]-result["legacy"][k] for k in result["clear"]}
        peak=max(abs(diff[k]) for k in ("ap50","ap5095","car","truck","bus"))
        checks[arm]=dict(result,delta=diff,max_abs_ap=peak)
    status=dict(checks=checks,development=meta,limit=LIMIT,passed=all(v["max_abs_ap"]<=LIMIT for v in checks.values()),
                plan=sha256(PLAN),timestamp=time.time())
    atomic_json(path,status)
    return status


def timed(rows,base,det):
    net,mapping=det
    net.half()
    net.model[-1].shape=None
    kept=torch.tensor(list(mapping),device="cuda")
    frames=[]
    for j in np.random.default_rng(42).permutation(len(rows))[:150]:
        frames.append(torch.from_numpy(probe.cv2.resize(input_image(base/rows[j]["file_name"]),(1280,720))))
    inputs=torch.stack(frames).permute(0,3,1,2).contiguous().cuda().float().div_(255).half()
    results={}
    for arm in ("Raw","E0_u80","MixDehazeNet-S","DehazeFormer-S"):
        path=OUT/f"time_{arm}.json"
        if not path.exists():
            model=front(arm).half()
            times=[]
            for i in range(150):
                x=inputs[i:i+1]
                start=time.perf_counter()
                y=model(x).clamp(0,1) if arm!="Raw" else x
                boxes=probe.detect(net,probe.gpu_letterbox(y),kept,probe.CONF)[0]
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
                assert boxes.is_cuda and torch.isfinite(boxes).all() and torch.isfinite(y).all()
                if i>=30:
                    times.append(elapsed)
            p50,p95=np.percentile(times,[50,95])
            atomic_json(path,dict(p50=float(p50),p95=float(p95),times=times))
        results[arm]=read(path)
    return results


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"result.json").exists()
    assert sha256(PLAN)==(RUN/"plan.sha256").read_text().split()[0]
    assert torchvision.extension._has_ops()
    assert len(list(RUN.glob("*/evaluation.json")))==30
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    probe.cv2.setNumThreads(0)
    nets={k:detector(k) for k in ("clear","COCO")}
    gate=gate_check(nets)
    assert gate["plan"]==sha256(PLAN)
    result=dict(gate=gate)
    print("NMS PASS",gate["passed"],flush=True)
    if gate["passed"]:
        # First and only access to blind metadata follows the persisted gate.
        base=probe.HAZY/"real_world/test"
        ann=base.parent/"test_real.json"
        if not ann.exists():
            ann,=base.parent.glob("*test*.json")
        truth,rows,meta=geometry_check(ann,base,200)
        atomic_json(OUT/"geometry.json",meta)
        result["geometry"]=meta
        result["scores"]={a:evaluate(a,rows,base,nets,truth,False) for a in ARMS}
        result["timing"]=timed(rows,base,nets["clear"])
    atomic_json(OUT/"result.json",result)


if __name__=="__main__":
    main()
