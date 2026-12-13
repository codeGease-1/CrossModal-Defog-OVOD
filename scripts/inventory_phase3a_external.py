"""Extract two supplied archives and inventory file, image-header and annotation metadata."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "datasets"
IMG = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
ARCHIVES = {name: DATA / f"{name}.zip" for name in ("RRSHID", "HazyDet")}


def extract(name, archive):
    target = DATA / name
    assert not target.exists(), target
    staging = Path(tempfile.mkdtemp(prefix=f".{name}_phase3a_", dir=DATA))
    with ZipFile(archive) as bundle:
        members = bundle.infolist()
    seen = set()
    for info in members:
        p = PurePosixPath(info.filename)
        assert p.parts and not p.is_absolute() and ".." not in p.parts and "\\" not in info.filename and p not in seen
        assert not stat.S_ISLNK(info.external_attr >> 16)
        seen.add(p)

    def copy_group(group):
        with ZipFile(archive) as bundle:
            for info in group:
                dst = staging / info.filename
                if info.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(info) as source, dst.open("xb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                    assert dst.stat().st_size == info.file_size

    assert shutil.disk_usage(DATA).free > sum(info.file_size for info in members)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(copy_group, [members[i::8] for i in range(8)]))
    count = sum(p.is_file() for p in staging.rglob("*"))
    assert count == sum(not i.is_dir() for i in members) and not target.exists()
    if name == "HazyDet" and list(staging.iterdir()) == [staging / name]:
        (staging / name).rename(target)
        staging.rmdir()
    else:
        staging.rename(target)
    print(name, "extracted files", count, flush=True)
    return count


def header(path):
    # Header metadata only. Image pixels are never decoded.
    with Image.open(path) as image:
        return image.format, image.width, image.height


def summary(paths):
    with ThreadPoolExecutor(max_workers=16) as pool:
        counts = Counter(pool.map(header, paths))
    return ", ".join(f"{kind} {w}x{h} ({count:,})" for (kind, w, h), count in sorted(counts.items()))


def images(path):
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG)


def tree(root):
    lines = [root.name + "/"]
    for path in sorted(p for p in root.rglob("*") if p.is_dir()):
        relative = path.relative_to(root)
        files = Counter(p.suffix.lower() or "(none)" for p in path.iterdir() if p.is_file())
        detail = ", ".join(f"{suffix} {count:,}" for suffix, count in sorted(files.items()))
        lines.append("  " * len(relative.parts) + path.name + "/" + (f" [{detail}]" if detail else ""))
    return "\n".join(lines)


def stems(paths):
    result = {p.stem for p in paths}
    assert len(result) == len(paths)
    return result


def rr(root):
    lines = ["| Fog | Split | Stem-matched pairs | Unmatched hazy / target | Hazy headers | Target headers |",
             "|---|---|---:|---:|---|---|"]
    totals = Counter()
    for tier in ("thin_fog", "moderate_fog", "thick_fog"):
        for split in ("train", "val", "test"):
            directory = root / tier / split
            target, = [p for p in directory.iterdir() if p.is_dir() and p.name.lower() in {"clear", "gt"}]
            hazy, clear = images(directory / "hazy"), images(target)
            a, b = stems(hazy), stems(clear)
            totals[split] += len(a & b)
            lines.append(f"| {tier} | {split} | {len(a & b):,} | {len(a-b):,} / {len(b-a):,} | "
                         f"{summary(hazy)} | {summary(clear)} |")
    assert all(p.suffix.lower() in IMG for p in root.rglob("*") if p.is_file())
    lines.extend(["", f"Matched pairs total {totals['train']:,} train, {totals['val']:,} Val and {totals['test']:,} test.",
                  "The ZIP provides fog-tier training folders and test pairs in its directory structure. "
                  "The archive contains image files only. Real-satellite provenance for training and "
                  "an official standalone 304-pair manifest cannot be verified from this ZIP."])
    return lines


def coco_info(path, paths):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    annotated = {Path(row["file_name"]).name for row in data["images"]}
    actual = {image.name for image in paths}
    classes = ", ".join(f"{row['id']} {row['name']}" for row in data["categories"])
    return (f"{path.name} with {len(data['images']):,} image records, {len(data['annotations']):,} instances, "
            f"{len(annotated & actual):,}/{len(actual):,} filenames matched and categories {classes}")


def hazy(root):
    lines = ["| Subset | Image files | Header distribution | Annotation inventory |",
             "|---|---:|---|---|"]
    for split in ("train", "val", "test"):
        path = root / split
        noisy, clear = images(path / "hazy_images"), images(path / "images")
        assert stems(noisy) == stems(clear)
        lines.append(f"| {split} | {len(clear):,} RGB / {len(noisy):,} hazy | RGB {summary(clear)} "
                     f"and hazy {summary(noisy)} | COCO JSON. {coco_info(path / (split + '_coco.json'), clear)} |")
    for split in ("train", "test"):
        paths = images(root / "real_world" / split)
        info = coco_info(root / "real_world" / f"{split}_real.json", paths)
        lines.append(f"| real_world/{split} | {len(paths):,} | {summary(paths)} | COCO JSON. {info} |")
    paths = images(root / "RDDTS" / "images")
    xml = sorted((root / "RDDTS" / "annotations").glob("*.xml"))
    assert stems(xml) == stems(paths)
    classes, roots = set(), set()
    for path in xml:
        document = ET.parse(path).getroot()
        roots.add(document.tag)
        classes.update(node.text for node in document.findall(".//object/name"))
    info = coco_info(root / "RDDTS/train_coco.json", paths)
    lines.append(f"| RDDTS | {len(paths):,} | {summary(paths)} | {len(xml):,} XML with root "
                 f"{', '.join(sorted(roots))}. XML classes {', '.join(sorted(classes))}. COCO JSON. {info} |")
    return lines


def main():
    found = {p.name for p in DATA.iterdir() if p.is_file() and p.suffix.lower() in {".zip",".tar",".gz",".rar",".7z"}}
    assert found == {p.name for p in ARCHIVES.values()}, found
    with ThreadPoolExecutor(max_workers=2) as pool:
        counts = dict(zip(ARCHIVES, pool.map(lambda pair: extract(*pair), ARCHIVES.items())))
    report = [
        "# Phase 3A external dataset inventory", "",
        "The inventory used archive entries, filenames, image headers and annotation structure. "
        "Image pixels were never decoded or previewed. Zero model inference jobs accessed either dataset.", "",
        "| Archive | Bytes | Extracted files | Extraction directory |", "|---|---:|---:|---|",
    ]
    for name, archive in ARCHIVES.items():
        report.append(f"| {archive.name} | {archive.stat().st_size:,} | {counts[name]:,} | {DATA / name} |")
    fence = chr(96) * 3
    for name, metadata in (("RRSHID", rr), ("HazyDet", hazy)):
        directory = DATA / name
        report.extend(["", f"## {name}", "", fence+"text", tree(directory), fence, "", *metadata(directory)])
        print(name, "metadata complete", flush=True)
    path = ROOT / "reports/phase3a_external_datasets_inventory.md"
    with path.open("x", encoding="utf-8") as out:
        out.write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
