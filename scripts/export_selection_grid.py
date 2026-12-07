from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from scripts.export_raw_visual_pack import (
    load_baselines, load_fusion, load_student, make_dataset, score, tensor_to_png,
)


IMAGE_FILES = {
    "hazy": "hazy.png", "gt": "gt.png", "S0": "s0.png", "E0": "e0.png",
    "E2": "e2.png", "DehazeFormer-S": "dehazeformer.png", "GridDehazeNet": "grid.png",
    "FFA-Net": "ffa.png",
}
SATE_STUDENTS = {
    "S0": "runs/gate2_students_v2/S0_baseline/checkpoints/best.pt",
    "E0": "runs/gate2_students_v3/E0_rgb_distill_ctrl/checkpoints/best.pt",
    "E2": "runs/gate2_students_v3/E2_priv_freq_H/checkpoints/best.pt",
}
RICE_STUDENTS = {
    label: f"runs/rice1_zero_tuning/students/{Path(checkpoint).parts[2]}/checkpoints/best.pt"
    for label, checkpoint in SATE_STUDENTS.items()
}


def gt_features(path: Path) -> dict[str, float]:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    r, g, b = (float(channel) for channel in rgb.mean(axis=(0, 1), dtype=np.float64))
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    padded = np.pad(gray, 1, mode="reflect")
    x_gradient = padded[:, 2:] - padded[:, :-2]
    y_gradient = padded[2:, :] - padded[:-2, :]
    gx = x_gradient[:-2] + 2 * x_gradient[1:-1] + x_gradient[2:]
    gy = y_gradient[:, :-2] + 2 * y_gradient[:, 1:-1] + y_gradient[:, 2:]
    return {
        "luminance_mean": float(gray.mean()),
        "mean_r": r, "mean_g": g, "mean_b": b,
        "sobel_mean": float(np.hypot(gx, gy).mean()),
    }


def rice_filter(dataset) -> tuple[dict[int, dict], dict]:
    features = {index: gt_features(sample[1]) for index, sample in enumerate(dataset.samples)}
    edge_order = sorted(features, key=lambda i: (-features[i]["sobel_mean"], dataset.samples[i][3]))
    top = math.ceil(0.60 * len(edge_order))
    accepted = {}
    for rank, index in enumerate(edge_order[:top], 1):
        item = features[index]
        if (0.25 <= item["luminance_mean"] <= 0.75
                and item["mean_b"] < 1.15 * max(item["mean_r"], item["mean_g"])):
            accepted[index] = {**item, "sobel_rank": rank}
    summary = {"test_count": len(dataset), "sobel_top_60_pct_count": top,
               "sobel_cutoff": features[edge_order[top - 1]]["sobel_mean"], "eligible": len(accepted)}
    return accepted, summary


def select_roi(gain: np.ndarray, h_map: np.ndarray) -> dict:
    size, stride, margin = 112, 16, 16
    height, width = h_map.shape
    ys = np.arange(margin, height - margin - size + 1, stride)
    xs = np.arange(margin, width - margin - size + 1, stride)

    def window_means(array):
        integral = np.pad(array.cumsum(axis=0, dtype=np.float64).cumsum(axis=1), ((1, 0), (1, 0)))
        top, left = ys[:, None], xs[None, :]
        bottom, right = top + size, left + size
        return ((integral[bottom, right] - integral[top, right]
                 - integral[bottom, left] + integral[top, left]) / (size * size))

    h_means = window_means(h_map)
    median = float(np.median(h_map))
    valid = h_means >= median
    if not valid.any():
        raise ValueError(f"No {size}x{size} window reaches median H at shape {h_map.shape}")
    gains = np.where(valid, window_means(gain), -np.inf)
    row, col = np.unravel_index(gains.argmax(), gains.shape)
    return {
        "x": int(xs[col]), "y": int(ys[row]), "width": size, "height": size,
        "mean_h": float(h_means[row, col]), "image_median_h": median,
        "l1_improvement": float(gains[row, col]),
    }


def psnr(prediction, target):
    mse = (prediction - target).square().mean()
    return float(-10.0 * torch.log10(mse.clamp_min(1e-10)))


@torch.inference_mode()
def export_dataset(name: str, device: torch.device, out: Path) -> tuple[list[dict], dict]:
    rice = name == "rice1"
    paths = RICE_STUDENTS if rice else SATE_STUDENTS
    students = {key: load_student(path, device) for key, path in paths.items()}
    baselines = load_baselines(name, device)
    fusion = load_fusion(name, device)
    models = {**students, **baselines}
    records, group_stats = [], {}
    for group in ("RICE1",) if rice else ("Moderate", "Thick"):
        ds = make_dataset(name, None if rice else group)
        candidates, stats = rice_filter(ds) if rice else (
            dict.fromkeys(range(len(ds))), {"test_count": len(ds), "eligible": len(ds)},
        )
        rankings = []
        limit = 12 if rice else 6
        if len(candidates) < limit:
            raise ValueError(f"{name}/{group} has only {len(candidates)} eligible samples")
        for index in candidates:
            item = ds[index]
            rgb = item["input"][None].to(device)
            gt = item["target"][None].to(device)
            scores = [psnr(students[key](rgb).float().clamp(0, 1), gt) for key in ("S0", "E2")]
            rankings.append((scores[1] - scores[0], item["name"], index))
        rankings.sort(key=lambda row: (-row[0], row[1]))
        for rank, (margin, sample, index) in enumerate(rankings[:limit], 1):
            item = ds[index]
            rgb = item["input"][None].to(device)
            gt = item["target"][None].to(device)
            preds = {key: model(rgb).float().clamp(0, 1) for key, model in models.items()}
            metrics = {key: score(pred, gt) for key, pred in preds.items()}
            assert abs(metrics["E2"]["psnr"] - metrics["S0"]["psnr"] - margin) < 1e-4
            h_map = fusion(rgb)[0, 0].float().cpu().numpy()
            gain = ((preds["S0"] - gt).abs() - (preds["E2"] - gt).abs())[0].mean(0).cpu().numpy()
            roi = select_roi(gain, h_map)
            relative = Path(name) / group / str(sample)
            folder = out / relative
            arrays = {"hazy": rgb[0], "gt": gt[0], **{key: pred[0] for key, pred in preds.items()}}
            for key, filename in IMAGE_FILES.items():
                tensor_to_png(arrays[key], folder / filename)
            np.save(folder / "H_map.npy", h_map, allow_pickle=False)
            record = {
                "dataset": name, "subset": group, "sample": str(sample), "rank": rank,
                "filename": ds.samples[index][0].name, "path": relative.as_posix(),
                "e2_minus_s0_psnr_db": margin, "metrics": metrics, "roi": roi,
                "files": {**IMAGE_FILES, "H_map": "H_map.npy"},
            }
            if rice:
                record["rice_filter"] = candidates[index]
            (folder / "per_image_metrics.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            records.append(record)
        group_stats[group] = stats
        print(f"{name}/{group}: {limit} selected from {stats['eligible']} eligible of {len(ds)}", flush=True)
    return records, group_stats


def draw_grid(records: list[dict], raw: Path, output: Path) -> None:
    labels = ("Hazy Input", "Baseline (S0)", "DehazeFormer-S", "Ours (E2)", "GT")
    keys = ("hazy", "S0", "DehazeFormer-S", "E2", "gt")
    label_width, tile, gap, header = 220, 188, 12, 45
    width = label_width + 5 * (tile + gap)
    height = header + len(records) * (tile + gap)
    canvas = Image.new("RGB", (width, height), "#FFFFFF")
    ink, red = "#26343F", "#C84B31"
    draw = ImageDraw.Draw(canvas)
    regular = font_manager.findfont("DejaVu Sans")
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    regular_font, bold_font = ImageFont.truetype(regular, 16), ImageFont.truetype(bold, 17)
    for col, label in enumerate(labels):
        center = label_width + col * (tile + gap) + tile // 2
        draw.text((center, 19), label, fill=ink, font=bold_font, anchor="mm")
    for row, record in enumerate(records):
        top = header + row * (tile + gap)
        m = record["metrics"]
        draw.line((13, top - 5, width - 13, top - 5), fill="#E4E9ED", width=1)
        draw.text((13, top + 32), record["filename"], fill=ink, font=bold_font)
        draw.text((13, top + 56), record["subset"], fill="#566573", font=regular_font)
        draw.text((13, top + 80), f"S0  {m['S0']['psnr']:.2f} dB", fill=ink, font=regular_font)
        draw.text((13, top + 102), f"E2  {m['E2']['psnr']:.2f} dB", fill=ink, font=regular_font)
        draw.text((13, top + 130), f"\u0394PSNR  {record['e2_minus_s0_psnr_db']:+.2f} dB",
                  fill=red, font=bold_font)
        roi = record["roi"]
        x0, y0 = roi["x"], roi["y"]
        x1, y1 = x0 + roi["width"], y0 + roi["height"]
        for col, key in enumerate(keys):
            left = label_width + col * (tile + gap)
            with Image.open(raw / record["path"] / IMAGE_FILES[key]) as image:
                if col == 0:
                    w, h = image.size
                    image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                    thumb_w, thumb_h = image.size
                    left += (tile - thumb_w) // 2
                    y = top + (tile - thumb_h) // 2
                    canvas.paste(image, (left, y))
                    box = (left + round(x0 * thumb_w / w), y + round(y0 * thumb_h / h),
                           left + round(x1 * thumb_w / w), y + round(y1 * thumb_h / h))
                    draw.rectangle(box, outline="#FFFFFF", width=5)
                    draw.rectangle((box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1),
                                   outline="#E73526", width=3)
                else:
                    crop = image.crop((x0, y0, x1, y1)).resize((tile, tile), Image.Resampling.LANCZOS)
                    canvas.paste(crop, (left, top))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-output", type=Path, default=Path("reports/raw_visual_pack"))
    parser.add_argument("--figures-output", type=Path, default=Path("reports/paper_figures"))
    args = parser.parse_args()
    if args.raw_output.exists():
        raise FileExistsError(f"Export needs a fresh directory: {args.raw_output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for frozen-checkpoint inference")
    if torch.cuda.get_device_name(0).find("RTX 4090") < 0:
        raise RuntimeError("Expected the RTX 4090 for this export")
    if any((args.figures_output / f"select_grid_{name}.png").exists()
           for name in ("rice1", "satehaze1k")):
        raise FileExistsError("Selection preview output already exists")

    torch.set_num_threads(1)
    device = torch.device("cuda")
    all_records, stats = [], {}
    for name in ("rice1", "satehaze1k"):
        records, stats[name] = export_dataset(name, device, args.raw_output)
        assert len(records) == 12
        draw_grid(records, args.raw_output, args.figures_output / f"select_grid_{name}.png")
        all_records.extend(records)

    manifest = {
        "count": len(all_records), "groups": stats, "samples": all_records,
        "selection": "Qualitative candidates prioritized by descending E2\u2212S0 PSNR from previously evaluated test sets",
        "rice_filter": "GT Rec.709 luma in [0.25, 0.75]; mean(B) < 1.15 \u00d7 max(mean(R), mean(G)); "
                       "top 60% by mean GT luma Sobel magnitude, rounded up before color/luma filters",
        "roi": {"size": 112, "stride": 16, "margin": 16, "constraint": "mean(H) >= full-image median(H)",
                "objective": "mean(abs(S0 \u2212 GT)) \u2212 mean(abs(E2 \u2212 GT))"},
        "h_definition": "Calibrated effective obscuration from hazy RGB",
        "encoding": "Native dimensions; 8-bit RGB with PNG compression level 0; H stored as float32 NPY",
    }
    (args.raw_output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Exported {len(all_records)} candidates to {args.raw_output}", flush=True)


if __name__ == "__main__":
    main()
