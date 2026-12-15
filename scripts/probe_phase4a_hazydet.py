"""Read only the labeled HazyDet real training subset and time a CUDA tensor path."""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace
from ultralytics.utils.nms import non_max_suppression

from pphd.models import PureRGBStudent
from scripts.prepare_phase3c2_closure import ROOT, atomic_json, read, sha256
from scripts.probe_phase4a_satellite import OUT_PROBE, student_assets, verified_state

HAZY = ROOT.parent / "datasets/HazyDet"
REAL_TRAIN = HAZY / "real_world/train"
ANNOTATIONS = HAZY / "real_world/train_real.json"
CLEAR_TRAIN = HAZY / "train/images"
WEIGHTS = OUT_PROBE / "yolo11s.pt"
WEIGHT_HASH = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
LABELS = {2: 0, 7: 1, 5: 2}  # COCO model indices to HazyDet category IDs.
NAMES = {0: "car", 1: "truck", 2: "bus"}
SIDE = 640
CONF, IOU, MAX_DET = 0.001, 0.70, 300


def geometry(height, width):
    ratio = min(SIDE / height, SIDE / width)
    rw, rh = round(width * ratio), round(height * ratio)
    left, top = (SIDE - rw) // 2, (SIDE - rh) // 2
    return rw, rh, left, top


class RealTrain(Dataset):
    def __init__(self, annotations):
        self.rows = sorted(annotations["images"], key=lambda x: x["id"])
        self.allowed = REAL_TRAIN.resolve(strict=True)
        assert self.allowed == REAL_TRAIN
        assert len({row["id"] for row in self.rows}) == len(self.rows) == 400
        selected = {row["file_name"] for row in self.rows}
        assert len(selected) == 400
        assert selected == {p.name for p in self.allowed.iterdir() if p.is_file()}
        assert {row["id"]: row["name"] for row in annotations["categories"]} == NAMES

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        filename = row["file_name"]
        assert Path(filename).name == filename and Path(filename).suffix.lower() in (".jpg", ".jpeg")
        path = self.allowed / filename
        assert path.resolve(strict=True).parent == self.allowed
        declared = row["width"], row["height"]
        with Image.open(path) as image:
            width, height = image.size
            assert image.size in (declared, declared[::-1]), filename
            assert image.getexif().get(274, 1) == 1, filename
            rw, rh, left, top = geometry(height, width)
            resized = cv2.resize(np.asarray(image.convert("RGB")), (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
        canvas[top:top+rh, left:left+rw] = resized
        return torch.from_numpy(canvas).permute(2, 0, 1), row["id"], width, height


def detect(model, rgb, kept_classes, confidence):
    assert rgb.is_cuda
    result = non_max_suppression(model(rgb), conf_thres=confidence, iou_thres=IOU,
                                 max_det=1000, max_time_img=1.0)
    return [boxes[torch.isin(boxes[:, 5].long(), kept_classes)][:MAX_DET] for boxes in result]


def summarize_coco(gt, detections):
    pred = gt.loadRes(detections)
    evaluator = COCOeval(gt, pred, iouType="bbox")
    evaluator.params.catIds = sorted(NAMES)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    p = evaluator.eval["precision"][:, :, :, 0, -1]
    r = evaluator.eval["recall"][:, :, 0, -1]

    def valid_mean(values):
        return float(values[values >= 0].mean())

    return dict(ap50=float(evaluator.stats[1]), map50_95=float(evaluator.stats[0]),
                recall50=valid_mean(r[0]), ar50_95=float(evaluator.stats[8]),
                per_class={NAMES[cat]: dict(ap50=valid_mean(p[0, :, i]),
                                            map50_95=valid_mean(p[:, :, i]),
                                            recall50=valid_mean(r[0, i]),
                                            ar50_95=valid_mean(r[:, i]))
                           for i, cat in enumerate(evaluator.params.catIds)})


@torch.inference_mode()
def evaluate(detector, kept_classes, annotation_data):
    dataset = RealTrain(annotation_data)
    loader = DataLoader(dataset, batch_size=8, num_workers=4, pin_memory=True, shuffle=False)
    all_results, count, feed_ids, dimension_swaps = [], 0, [], {}
    coco = COCO(str(ANNOTATIONS))
    start = time.monotonic()
    for images, ids, widths, heights in loader:
        rgb = images.cuda(non_blocking=True).float().div_(255.0)
        prediction = detect(detector, rgb, kept_classes, CONF)
        assert len(prediction) == len(ids)
        for image_id, width, height, boxes in zip(ids.tolist(), widths.tolist(), heights.tolist(), prediction):
            assert boxes.is_cuda
            feed_ids.append(image_id)
            record = coco.imgs[image_id]
            if (record["width"], record["height"]) != (width, height):
                dimension_swaps[image_id] = dict(annotation_wh=[record["width"], record["height"]], jpeg_wh=[width, height])
                record.update(width=width, height=height)
            rw, rh, left, top = geometry(height, width)
            boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) * width / rw).clamp(0, width)
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) * height / rh).clamp(0, height)
            for x0, y0, x1, y1, score, category in boxes.float().cpu().tolist():
                if x1 > x0 and y1 > y0:
                    all_results.append(dict(image_id=image_id, category_id=LABELS[int(category)],
                                            bbox=[x0, y0, x1-x0, y1-y0], score=score))
        count += len(ids)
    assert count == len(set(feed_ids)) == 400
    assert all_results
    scores = summarize_coco(coco, all_results)
    scores["dimension_swaps"] = dimension_swaps
    scores["dimension_swap_extent_support_images"] = sum(
        any(a["bbox"][0] + a["bbox"][2] > shape["annotation_wh"][0] + 1
            for a in coco.imgToAnns[image_id]) for image_id, shape in dimension_swaps.items())
    scores.update(images=count, detections=len(all_results), confidence=CONF, nms_iou=IOU,
                  model_max_detections=MAX_DET, coco_max_detections=100,
                  annotations=len(annotation_data["annotations"]),
                  ground_truth_by_class=dict(Counter(NAMES[a["category_id"]] for a in annotation_data["annotations"])),
                  wall_seconds=time.monotonic()-start)
    return scores


def gpu_letterbox(x):
    assert x.is_cuda
    rw, rh, left, top = geometry(*x.shape[-2:])
    resized = x if (rh, rw) == x.shape[-2:] else F.interpolate(x, (rh, rw), mode="bilinear", align_corners=False)
    if (rh, rw) == (SIDE, SIDE):
        return resized
    return F.pad(resized, (left, SIDE-rw-left, top, SIDE-rh-top), value=114/255)


@torch.inference_mode()
def latency(detector, precision):
    dtype = torch.float16 if precision == "fp16" else torch.float32
    detector.to(dtype=dtype).eval()
    path, digest = student_assets("sate")["E1_u80"]
    student = PureRGBStudent()
    student.load_state_dict(verified_state(path, digest)["student"])
    student.cuda().to(dtype=dtype).eval()
    classes = torch.tensor(list(LABELS), device="cuda")
    results = {}

    def predict(x, with_dehazing):
        if with_dehazing:
            x = student(x).clamp_(0, 1)
        boxes = detect(detector, gpu_letterbox(x), classes, CONF)
        assert len(boxes) == 1 and boxes[0].is_cuda
        return boxes

    for height, width in ((640, 640), (720, 1280)):
        shape = f"{width}x{height}"
        gen = torch.Generator(device="cuda").manual_seed(42)
        x = torch.rand((1, 3, height, width), generator=gen, dtype=dtype, device="cuda")
        results[shape] = {}
        for name, with_dehazing in (("detector", False), ("dehaze_and_detect", True)):
            for _ in range(30):
                predict(x, with_dehazing)
            torch.cuda.synchronize()
            times = []
            for _ in range(120):
                started = time.perf_counter()
                predict(x, with_dehazing)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - started))
            p50, p95 = np.quantile(times, (0.50, 0.95))
            results[shape][name] = dict(p50_ms=float(p50), p95_ms=float(p95),
                                        fps_at_p50=float(1000/p50), times_ms=times)
    return results


def dry_run_compute_bound(detector):
    """Synthetic forward/backward timing; no optimizer steps or parameter saves."""
    batch_size, steps, objects = 16, 12, 33
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = detector.float().train()
    model.requires_grad_(True)
    if isinstance(model.args, dict):
        model.args = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, **model.args})
    # Prevent synthetic frames from updating running statistics.
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()
    generator = torch.Generator(device="cuda").manual_seed(73)
    rand = lambda shape: torch.rand(shape, device="cuda", generator=generator)
    data = dict(img=rand((batch_size, 3, SIDE, SIDE)),
                batch_idx=torch.arange(batch_size, device="cuda").repeat_interleave(objects),
                cls=torch.randint(0, 3, (batch_size*objects, 1), device="cuda", generator=generator).float(),
                bboxes=torch.cat((rand((batch_size*objects, 2))*0.86 + 0.07,
                                  rand((batch_size*objects, 2))*0.04 + 0.01), dim=1))
    times = []
    for index in range(steps + 4):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            losses, _ = model.loss(data)
        losses.sum().backward()
        torch.cuda.synchronize()
        measured = time.perf_counter() - started
        if index >= 4:
            times.append(measured)
    assert bool(torch.isfinite(losses).all())
    typical, upper = np.quantile(times, (0.5, 0.95))
    # A planning allowance, not a measured input/validation/save overhead.
    epoch_steps = 8000 // batch_size
    overhead = (1.25, 1.60)
    return dict(batch=batch_size, size=SIDE, objects_per_image=objects,
                step_p50_ms=float(typical*1000), step_p95_ms=float(upper*1000),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                planning_overhead_factors=list(overhead), steps_per_epoch=epoch_steps,
                ten_epoch_minutes=[float(10*epoch_steps*t*o/60) for t, o in zip((typical, upper), overhead)],
                fifteen_epoch_minutes=[float(15*epoch_steps*t*o/60) for t, o in zip((typical, upper), overhead)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget-only", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
    assert WEIGHTS.stat().st_size == 19313732 and sha256(WEIGHTS) == WEIGHT_HASH
    assert ANNOTATIONS.resolve(strict=True) == ANNOTATIONS
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(0)
    detector = YOLO(str(WEIGHTS), task="detect").model.cuda().float().eval()
    if args.budget_only:
        result = dry_run_compute_bound(detector)
        atomic_json(OUT_PROBE / "hazy_budget.json", result)
        print("Synthetic compute budget", result, flush=True)
        return
    annotations = read(ANNOTATIONS)
    assert {source: detector.names[source] for source in LABELS} == {source: NAMES[dest] for source, dest in LABELS.items()}
    kept = torch.tensor(list(LABELS), device="cuda")
    clear_count = sum(p.is_file() for p in CLEAR_TRAIN.iterdir())
    assert clear_count == 8000
    scores = evaluate(detector, kept, annotations)
    versions = {key: version(key) for key in ("torch", "torchvision", "ultralytics", "pycocotools", "opencv-python-headless")}
    result = dict(model="YOLO11s COCO", checkpoint_sha256=sha256(WEIGHTS),
                  checkpoint_url="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
                  annotation_sha256=sha256(ANNOTATIONS), evaluation=scores,
                  clear_train_file_metadata_count=clear_count, versions=versions)
    atomic_json(OUT_PROBE / "hazy_train_metrics.json", result)
    print("HazyDet RGB baseline", scores, flush=True)
    result["latency"] = {precision: latency(detector, precision) for precision in ("fp32", "fp16")}
    atomic_json(OUT_PROBE / "hazy_latency.json", result)
    if scores["ap50"] < 0.25:
        result["compute_probe"] = dry_run_compute_bound(detector)
    result["elapsed_seconds"] = time.monotonic() - start
    atomic_json(OUT_PROBE / "hazy_det_final.json", result)
    print("Detector and GPU timing complete", result.get("compute_probe"), flush=True)


if __name__ == "__main__":
    main()
