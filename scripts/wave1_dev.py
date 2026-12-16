"""Frozen detector development comparisons and GPU-resident, batch-one latency."""
import copy
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

from scripts import probe_phase4a_hazydet as probe
from scripts.probe_phase4a_satellite import student_assets, baseline_assets, verified_state
from scripts.wave1 import RUN, PureRGBStudent, build_baseline, read, sha256, atomic_json
from scripts.benchmark_efficiency import count_macs, parameter_count, measure

ARMS = ("Raw", "S0", "E0_u80", "E1_u80", "MixDehazeNet-S", "DehazeFormer-S")


def front(name):
    if name == "Raw":
        return torch.nn.Identity().cuda().eval()
    external = name in ARMS[-2:]
    model = build_baseline(name) if external else PureRGBStudent()
    assets = (baseline_assets if external else student_assets)("rrshid")
    model.load_state_dict(verified_state(*assets[name])["model" if external else "student"])
    return model.cuda().eval()


def detector(kind):
    if kind == "COCO":
        path, digest = probe.WEIGHTS, probe.WEIGHT_HASH
        labels = probe.LABELS
    else:
        path = RUN / "detector/yolo11s_hazydet_clear.pt"
        digest = read(RUN / "detector/train.json")["sha256"]["best.pt"]
        labels = {j: j for j in probe.NAMES}
    assert sha256(path) == digest
    net = YOLO(str(path), task="detect").model.cuda().float().eval()
    assert all(net.names[i] == probe.NAMES[j] for i, j in labels.items())
    return net, labels


@torch.inference_mode()
def development():
    probe.cv2.setNumThreads(0)
    annotations = read(probe.ANNOTATIONS)
    ds = probe.RealTrain(annotations)
    batches = list(DataLoader(ds, batch_size=4, num_workers=4))
    truth = probe.COCO(str(probe.ANNOTATIONS))
    swapped = []
    for _, ids, widths, heights in batches:
        for key, w, h in zip(ids.tolist(), widths.tolist(), heights.tolist()):
            row = truth.imgs[key]
            if (w, h) != (row["width"], row["height"]):
                swapped.append(key)
                row.update(width=w, height=h)
    assert len(swapped) == 16
    detectors = {k: detector(k) for k in ("COCO", "clear")}
    keep = {k: torch.tensor(list(labels), device="cuda") for k, (_, labels) in detectors.items()}
    for name in ARMS:
        out = RUN / f"dev_{name}.json"
        if out.exists():
            continue
        restore = front(name)
        results = {k: [] for k in detectors}
        for images, ids, widths, heights in batches:
            x = images.cuda().float().div_(255)
            pred = restore(x).clamp(0, 1)
            assert torch.isfinite(pred).all()
            coords = []
            for j, (key, w, h) in enumerate(zip(ids.tolist(), widths.tolist(), heights.tolist())):
                rw, rh, left, top = probe.geometry(h, w)
                coords.append((key, w, h, rw, rh, left, top))
                x[j, :, top:top+rh, left:left+rw] = pred[j, :, top:top+rh, left:left+rw]
            for k, (net, labels) in detectors.items():
                detections = probe.detect(net, x, keep[k], probe.CONF)
                assert len(detections) == len(coords)
                for (key, w, h, rw, rh, left, top), boxes in zip(coords, detections):
                    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) * w / rw).clamp(0, w)
                    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) * h / rh).clamp(0, h)
                    for a, b, c, d, score, cat in boxes.cpu().tolist():
                        if c > a and d > b:
                            results[k].append(dict(image_id=key, category_id=labels[int(cat)],
                                                   bbox=[a, b, c-a, d-b], score=score))
        scores = {k: probe.summarize_coco(copy.deepcopy(truth), records) for k, records in results.items()}
        atomic_json(out, dict(scores=scores, swapped=swapped, images=len(ds)))
        print(name, scores, flush=True)
        del restore


@torch.inference_mode()
def width():
    model = PureRGBStudent(base_dim=48).cuda().eval()
    path = RUN / "E0_w48/checkpoints/last.pt"
    model.load_state_dict(verified_state(path, read(RUN / "E0_w48/evaluation.json")["checkpoints"]["last"])["student"])
    times, = measure([model], 512, 50, 200, torch.device("cuda"))
    atomic_json(RUN / "width.json", dict(params=parameter_count(model), gmacs=count_macs(model)/1e9,
                p50=float(np.median(times)), mean=float(np.mean(times)), p95=float(np.percentile(times, 95)),
                times=times))


@torch.inference_mode()
def latency(kind):
    # Ultralytics dispatches to Python-loop TorchNMS unless torchvision is imported.
    import torchvision
    assert torchvision.extension._has_ops()
    net, labels = detector(kind)
    classes = torch.tensor(list(labels), device="cuda")
    ds = probe.RealTrain(read(probe.ANNOTATIONS))
    # Same 150 development frames in every run. No disk, resize-to-source or upload in timing.
    frames = []
    for j in np.random.default_rng(42).permutation(len(ds))[:150]:
        row = ds.rows[j]
        path = probe.REAL_TRAIN / row["file_name"]
        assert path.resolve(strict=True).parent == probe.REAL_TRAIN
        with probe.Image.open(path) as im:
            frame = np.asarray(im.convert("RGB"))
        frames.append(frame)
    for h, w in ((640, 640), (720, 1280)):
        inputs = torch.stack([torch.from_numpy(probe.cv2.resize(f, (w, h))) for f in frames])
        inputs = inputs.permute(0, 3, 1, 2).contiguous().cuda().float().div_(255)
        for dtype in ("fp32", "fp16"):
            out = RUN / f"cuda_nms_{kind}_{w}_{dtype}.json"
            if out.exists():
                continue
            data = inputs.half() if dtype == "fp16" else inputs
            net.to(dtype=data.dtype)
            # YOLO's eval grid cache is dtype-sensitive.
            net.model[-1].shape = None
            table = {}
            for name in ARMS:
                model = front(name).to(dtype=data.dtype)
                durations = []
                for i in range(150):
                    x = data[i:i+1]
                    start = time.perf_counter()
                    y = model(x).clamp(0, 1) if name != "Raw" else x
                    boxes = probe.detect(net, probe.gpu_letterbox(y), classes, probe.CONF)[0]
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - start)*1000
                    if i >= 30:
                        durations.append(elapsed)
                    assert boxes.is_cuda and torch.isfinite(y).all() and torch.isfinite(boxes).all()
                p50, p95 = np.percentile(durations, [50, 95])
                table[name] = dict(p50=float(p50), p95=float(p95), times=durations)
                print(kind, w, dtype, name, p50, p95, flush=True)
                del model
            atomic_json(out, table)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not (RUN / "width.json").exists():
        width()
    development()
    for label in ("clear", "COCO"):
        latency(label)
