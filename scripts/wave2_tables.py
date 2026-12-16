"""Format the locked gate and, on pass only, the one-shot evaluation."""
from scripts.wave2 import RUN,read,sha256


def detection(obj,lines):
    from scripts.wave2_report import table
    path=RUN/"detection/result.json"
    doc=read(path)
    obj["detection"]=doc
    obj["detection_sha256"]=sha256(path)
    gate=doc["gate"]
    assert gate["plan"]==obj["preregistration_sha256"]
    rows=[]
    for arm,r in gate["checks"].items():
        for key in ("legacy","clear"):
            v=r[key]
            rows.append([arm,key,*[f'{v[j]:.6f}' for j in ("ap50","ap5095","car","truck","bus")],
                         v["boxes"],f'{r["max_abs_ap"]:.8f}'])
    table(lines,"NMS on cloned raw predictions, 400 development frames",
          ["Arm","NMS (clear = CUDA)","AP50","AP50:95","Car","Truck","Bus","Boxes","Max AP gap"],rows)
    if not gate["passed"]:
        obj["decisions"]["H5"]=["Blocked by NMS discrepancy. Blind set sealed."]
        return
    lines.extend(["",f'NMS passed. {len(doc["geometry"]["swaps"])} swapped dimensions in 200 test images. '
                  "Use JPEG geometry with unchanged annotations. Detector AP uses a 640 letterboxed canvas. "
                  "YOLO11s clear is primary. NMS thresholds and mapping follow Wave 1."])
    rows=[]
    findings=[]
    for detector in ("clear","COCO"):
        raw=doc["scores"]["Raw"][detector]
        for a,r in doc["scores"].items():
            v=r[detector]
            rows.append([detector,a,*[f'{v[j]:.4f}' for j in ("ap50","ap5095","car","truck","bus","recall50")],
                         f'{100*(v["ap50"]-raw["ap50"]):+.3f}'])
        for key in ("ap50","ap5095"):
            scores=[r[detector][key]-raw[key] for a,r in doc["scores"].items() if a!="Raw"]
            findings.append(f"{detector} {key}, {sum(v>0 for v in scores)}/5 above Raw, "
                            f"delta range {min(scores)*100:+.3f} to {max(scores)*100:+.3f} pp.")
    table(lines,"One-shot development-independent evaluation",
          ["Detector","Front","AP50","AP50:95","Car","Truck","Bus","Recall50","AP50 delta pp"],rows)
    lines.extend(["","RTX 4090, batch one, 30 warmup and 120 paired measured frames. GPU-resident 720p FP16, "
                  "restoration at input size, letterbox to 640, clear detector, CUDA NMS and class mapping. "
                  "Synchronized wall time excludes host transfer and video I/O."])
    rows=[]
    for a,v in doc["timing"].items():
        assert len(v["times"])==120
        rows.append([a,f'{v["p50"]:.3f}',f'{v["p95"]:.3f}',"pass" if v["p95"]<=33.33 else "miss"])
    table(lines,"Latency",["Front","p50 ms","p95 ms","33.33 ms p95"],rows)
    findings.append("Deadline met by "+", ".join(k for k,v in doc["timing"].items() if v["p95"]<=33.33)+".")
    obj["decisions"]["H5"]=findings
