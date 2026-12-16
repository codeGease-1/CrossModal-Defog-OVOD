"""Stage only clear train/val for YOLO. All runtime caches live on instance scratch."""
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

from PIL import Image
import yaml
from scripts.prepare_phase3c2_closure import ROOT, read, sha256, atomic_json

HAZY = ROOT.parent / "datasets/HazyDet"
RUN = ROOT / "runs/wave1"
LOCAL = Path("/tmp/wave1")
CLEAR = LOCAL / "clear"
CFG = ROOT / "configs/wave1/yolo11s_clear.yaml"
NAMES = {0: "car", 1: "truck", 2: "bus"}


def stage():
    index = {}
    for split, count in (("train", 8000), ("val", 1000)):
        base = HAZY / split
        ann = base / f"{split}_coco.json"
        data = read(ann)
        assert {r["id"]: r["name"] for r in data["categories"]} == NAMES
        assert len(set(r["file_name"] for r in data["images"])) == len(data["images"]) == count
        groups = defaultdict(list)
        for row in data["annotations"]:
            assert row["category_id"] in NAMES
            groups[row["image_id"]].append(row)
        assert set(groups) <= {r["id"] for r in data["images"]}
        images, labels = [CLEAR / d / split for d in ("images", "labels")]
        for d in images, labels:
            d.mkdir(parents=True, exist_ok=True)

        def copy(row):
            name = row["file_name"]
            src = base / "images" / name
            assert Path(name).name == name and src.resolve(strict=True).parent == base / "images"
            dst = images / name
            if not dst.exists():
                shutil.copyfile(src, dst)
            digest = sha256(src)
            assert sha256(dst) == digest
            with Image.open(dst) as im:
                w, h = im.size
                assert im.getexif().get(274, 1) == 1
            assert (w, h) in [(row["width"], row["height"]), (row["height"], row["width"])]
            boxes = []
            for a in groups[row["id"]]:
                x, y, u, v = a["bbox"]
                x2, y2 = min(w, x+u), min(h, y+v)
                x, y = max(0, x), max(0, y)
                if x2 > x and y2 > y:
                    boxes.append(f'{a["category_id"]} {(x+x2)/(2*w):.9f} {(y+y2)/(2*h):.9f} {(x2-x)/w:.9f} {(y2-y)/h:.9f}')
            label = labels / (dst.stem + ".txt")
            label.write_text("\n".join(boxes) + "\n")
            return name, [digest, sha256(label), len(boxes), w != row["width"]]

        with ThreadPoolExecutor(12) as pool:
            items = dict(pool.map(copy, data["images"]))
        assert {p.name for p in images.iterdir()} == set(items)
        index[split] = dict(items=items, annotations_sha256=sha256(ann), images=count,
                            boxes=sum(v[2] for v in items.values()), swapped=sum(v[3] for v in items.values()),
                            original_boxes=len(data["annotations"]))
        print(split, {k:v for k,v in index[split].items() if k != "items"}, flush=True)
    atomic_json(RUN / "clear_index.json", index)
    (CLEAR / "clear.yaml").write_text(yaml.safe_dump(dict(
        path=str(CLEAR), train="images/train", val="images/val", names=NAMES)))


def train():
    import torch
    import ultralytics.engine.trainer as engine
    from ultralytics import YOLO
    from scripts.probe_phase4a_hazydet import WEIGHTS, WEIGHT_HASH
    assert sha256(WEIGHTS) == WEIGHT_HASH
    index = read(RUN / "clear_index.json")
    dest = RUN / "detector"
    dest.mkdir(exist_ok=True)
    if (dest / "train.json").exists():
        return
    cfg = yaml.safe_load(CFG.read_text())
    work = LOCAL / "detector"
    started = time.time()
    model = YOLO(str(WEIGHTS))

    def check_local_amp(net):
        # Avoid downloading an unrelated model during Ultralytics' generic AMP check.
        old = net.training
        with torch.no_grad():
            net.eval()
            x = torch.rand(1, 3, 640, 640, device="cuda")
            out = net(x)[0]
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x)[0]
            assert out.shape == pred.shape and torch.isfinite(pred).all()
        net.train(old)
        return True

    engine.check_amp = check_local_amp
    model.train(data=str(CLEAR / "clear.yaml"), project=str(LOCAL), name=work.name, **cfg)
    assert model.trainer.amp and model.trainer.epoch == 14
    digests = {}
    for name in ("best.pt", "last.pt", "results.csv", "args.yaml"):
        src = work / "weights" / name if name.endswith(".pt") else work / name
        target = dest / name
        shutil.copyfile(src, target)
        digests[name] = sha256(src)
        assert sha256(target) == digests[name]
    frozen = dest / "yolo11s_hazydet_clear.pt"
    shutil.copyfile(dest / "best.pt", frozen)
    assert sha256(frozen) == digests["best.pt"]
    atomic_json(dest / "train.json", dict(seconds=time.time()-started, sha256=digests,
                seed_weights=WEIGHT_HASH, config=cfg, cache_index=sha256(RUN / "clear_index.json"),
                data={k:{i:j for i,j in v.items() if i != "items"} for k,v in index.items()}))


if __name__ == "__main__":
    import sys
    {"stage": stage, "train": train}[sys.argv[1]]()
