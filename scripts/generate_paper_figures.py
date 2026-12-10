from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from PIL import Image

OUT = Path("reports/paper_figures")
try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    SERIF = "Times New Roman"
except ValueError:
    SERIF = "DejaVu Serif"
plt.rcParams.update({
    "font.family": SERIF, "font.size": 10, "axes.titlesize": 10,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
})



def load_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight',pad_inches=0.06)
    fig.savefig(OUT/f'{name}.pdf',dpi=300,bbox_inches='tight',pad_inches=0.06)
    plt.close(fig)

NAVY, TEAL, AMBER, RED, GRAY = "#2B5B84", "#5BA49F", "#E5A035", "#C84B31", "#6C7A89"
FAINT = "#B9C2CA"
INK = "#333333"
LABELS = {
    "S0_baseline": "Baseline (S0)",
    "E0_rgb_distill_ctrl": "RGB-KD (E0)",
    "E1_priv_uniform": "Priv-KD (E1)",
    "E2_priv_freq_H": "Ours (E2)",
    "T_priv_v3": r"Teacher ($T_{\mathrm{priv}}$)",
    "T_rgb": r"Teacher ($T_{\mathrm{rgb}}$)",
}


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=9, width=0.8, length=3.5)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color=GRAY, alpha=0.25)


def plot_priors(table):
    prior = table["prior_weights"]
    rows = prior["rows"]
    assert [row["group"] for row in rows] == ["Thin", "Moderate", "Thick", "RICE1"]
    h = [row["h_mean"] for row in rows]
    x = np.arange(len(rows))
    width = 0.22
    fig, ax = plt.subplots(figsize=(7.4, 3.55))
    style_axis(ax)
    for i, (key, label, color) in enumerate(zip(
        ("DCP", "contrast", "color"),
        ("Dark channel", "Local contrast", "RGB color difference"),
        (NAVY, TEAL, AMBER),
    )):
        ax.bar(x + (i - 1) * width, [row["weights"][key] for row in rows],
               width, label=label, color=color, zorder=3)
    ax.set_xticks(x, [row["group"] for row in rows])
    ax.set(xlim=(-0.50, 4.08), ylim=(0, 0.70), ylabel="Mean fusion weight")
    ax.set_yticks(np.arange(0, 0.71, 0.1))
    ax.axvline(2.5, color=FAINT, linewidth=0.9, linestyle="--", zorder=2)
    floor = prior["weight_floor"]
    ax.axhline(floor, color=FAINT, linewidth=0.95, linestyle="--", zorder=4)
    ax.annotate(f"Floor = {floor:.2f}", (4.01, floor), xytext=(0, 5), textcoords="offset points",
                ha="right", va="bottom", color=GRAY)

    for center, group in ((1, "SateHaze1k (Urban / Synthetic)"), (3.26, "RICE1 (Natural Cloud)")):
        ax.text(center, 1.025, group, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=GRAY, fontsize=9, clip_on=False)

    ax_h = ax.twinx()
    ax_h.spines[:].set_visible(False)
    ax_h.spines["right"].set_visible(True)
    ax_h.spines["right"].set(color=INK, linewidth=0.8)
    ax_h.set(ylabel=r"Mean $H$", ylim=(0, 0.70))
    ax_h.set_yticks(np.arange(0, 0.71, 0.10))
    ax_h.tick_params(axis="y", colors=INK, labelsize=9, width=0.8, length=3.5)
    ax_h.yaxis.label.set_color(INK)
    (h_line,) = ax_h.plot(x[:3], h[:3], color=RED, marker="o", markeredgecolor="white",
              linestyle="-", linewidth=1.55, markersize=6.2, zorder=5)
    ax_h.plot(x[3:], h[3:], color=RED, marker="D", markeredgecolor="white",
              linestyle="None", markersize=6.6, zorder=5)
    for position, value in zip(x, h, strict=True):
        ax_h.annotate(f"{value:.2f}", (position, value), xytext=(0, 8), textcoords="offset points",
                      ha="center", va="bottom", color=RED,
                      path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")], zorder=6)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(h_line)
    ax.legend(handles, labels + [r"Mean $H$"], loc="lower center", bbox_to_anchor=(0.5, 1.13),
              ncol=4, frameon=False, columnspacing=1.4, handlelength=2)
    save(fig, "fig_prior_weights")


def ppsnr(pred,target):
    from pphd.engine.trainer import _metric_batch

    p,s=_metric_batch(pred,target)
    return float(p[0]),float(s[0])

def get_student(path,device):
    import torch
    from pphd.models import PureRGBStudent

    model=PureRGBStudent().to(device).eval()
    state=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(state['student'])
    return model

def get_test_data(dataset,subset=None):
    from pphd.data import RICE, SateHaze1k

    if dataset=='satehaze1k':
        return SateHaze1k('/root/gpufree-share/datasets/SateHaze1k',split='test',subsets=subset or 'all',crop_size=None,augment=False)
    return RICE('/root/gpufree-share/datasets/RICE',split='test',crop_size=None,augment=False,split_manifest='/root/gpufree-share/datasets/RICE/rice1_split_manifest_seed42.json')

def select_samples(dataset, result_path, desired):
    import torch
    from pphd.baselines.models import build_baseline
    from pphd.models import JointThreePriorFusion

    device=torch.device('cuda')
    result=load_json(result_path)
    base_name=max(result['models'],key=lambda n:load_json(Path('runs/sota_and_figs')/dataset/n/'training_summary.json')['best_validation_psnr'])
    baseline=build_baseline(base_name).to(device).eval()
    state=torch.load(Path('runs/sota_and_figs')/dataset/base_name/'best.pt',map_location='cpu',weights_only=False)
    baseline.load_state_dict(state['model'])
    if dataset=='satehaze1k':
        student_paths={
            'S0_baseline':'runs/gate2_students_v2/S0_baseline/checkpoints/best.pt',
            'E0':'runs/gate2_students_v3/E0_rgb_distill_ctrl/checkpoints/best.pt',
            'E2':'runs/gate2_students_v3/E2_priv_freq_H/checkpoints/best.pt'}
        fusion_path='runs/gate2_students_v2/calibration/fusion_calibrated.pt'
        groups=['Moderate','Thick']
    else:
        student_paths={
            'S0_baseline':'runs/rice1_zero_tuning/students/S0_baseline/checkpoints/best.pt',
            'E0':'runs/rice1_zero_tuning/students/E0_rgb_distill_ctrl/checkpoints/best.pt',
            'E2':'runs/rice1_zero_tuning/students/E2_priv_freq_H/checkpoints/best.pt'}
        fusion_path='runs/rice1_zero_tuning/calibration/fusion_calibrated.pt'
        groups=['RICE1']
    students={k:get_student(v,device) for k,v in student_paths.items()}
    fusion=JointThreePriorFusion().to(device).eval()
    fusion_state=torch.load(fusion_path,map_location='cpu',weights_only=False)
    fusion.load_state_dict(fusion_state.get('fusion',fusion_state.get('model',fusion_state)))
    all_rows=[]
    for subset in groups:
        n=2 if subset=='Thick' or dataset=='rice1' else 1
        ds=get_test_data(dataset,None if dataset=='rice1' else subset)
        candidates=[]
        for item in ds:
            x=item['input'][None].to(device); y=item['target'][None].to(device)
            with torch.inference_mode():
                pred={k:m(x).float().clamp(0,1) for k,m in students.items()}
                pred['SOTA']=baseline(x).float().clamp(0,1)
            scores={k:ppsnr(v,y) for k,v in pred.items()}
            scores[base_name]=scores.pop('SOTA')
            score=min(scores['E2'][0]-scores['S0_baseline'][0],scores['E2'][0]-scores[base_name][0])
            scores['E2 (Ours)']=scores['E2']
            candidates.append({'name':item['name'],'subset':item['subset'],'score':score,'metrics':scores})
        chosen=sorted(candidates,key=lambda r:r['score'],reverse=True)[:n]
        for record in chosen:
            item=next(x for x in ds if x['name']==record['name'])
            rgb=item['input'][None].to(device); target=item['target'][None].to(device)
            with torch.inference_mode():
                guidance=fusion(rgb)
                arrays={'Hazy input':rgb[0].cpu().permute(1,2,0).numpy(),
                        'H map':guidance[0,0].cpu().numpy(),
                        f'{base_name}':baseline(rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'S0_baseline':students['S0_baseline'](rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'E0':students['E0'](rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'E2 (Ours)':students['E2'](rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'Ground truth':target[0].cpu().permute(1,2,0).numpy()}
            record['baseline_name']=base_name
            record['arrays']=arrays
            all_rows.append(record)
    del baseline, students, fusion
    return base_name,all_rows

def roi_box(image, size=96):
    gray=image.mean(2); gy,gx=np.gradient(gray); edge=np.hypot(gx,gy)
    integral=np.pad(edge.cumsum(0).cumsum(1),((1,0),(1,0)))
    sums=integral[size:,size:]-integral[:-size,size:]-integral[size:,:-size]+integral[:-size,:-size]
    y,x=np.unravel_index(np.argmax(sums),sums.shape)
    return int(x),int(y),size

def qualitative(dataset,result_path,name):
    best,rows=select_samples(dataset,result_path,['Moderate','Thick'] if dataset=='satehaze1k' else ['RICE1'])
    labels=['Hazy input','H map',best,'S0_baseline','E0','E2 (Ours)','Ground truth']
    fig,axes=plt.subplots(2*len(rows),7,figsize=(21,4.1*len(rows)),squeeze=False)
    fig.subplots_adjust(hspace=0.34,wspace=0.06,top=0.97,bottom=0.03)
    selection=[]
    h_im=None
    for index,row in enumerate(rows):
        arrays=row['arrays']; metrics=row['metrics']; inp=arrays['Hazy input']; x,y,size=roi_box(arrays['Ground truth'])
        selection.append({k:v for k,v in row.items() if k not in ('arrays',)})
        for col,label in enumerate(labels):
            image=arrays[label]
            ax=axes[2*index,col]
            if label=='H map':
                h_im=ax.imshow(image,cmap='magma',vmin=0,vmax=1)
            else:
                ax.imshow(np.clip(image,0,1))
                if label in metrics:
                    p,s=metrics[label]
                    ax.set_title(f'{label}\n{p:.2f} dB / {s:.4f}')
                else: ax.set_title(label)
                ax.add_patch(Rectangle((x,y),size,size,fill=False,edgecolor='red',linewidth=1.3))
            if label=='H map': ax.set_title('Calibrated H')
            ax.axis('off')
            zoom=axes[2*index+1,col]
            if label=='H map':
                zoom.imshow(image[y:y+size,x:x+size],cmap='magma',vmin=0,vmax=1)
            else: zoom.imshow(np.clip(image[y:y+size,x:x+size],0,1))
            zoom.axis('off')
            if col==0: zoom.set_ylabel('Detail crop',rotation=90)
    if h_im is not None: fig.colorbar(h_im,ax=axes[:,1],fraction=.035,pad=.02,label='H')
    fig.suptitle(f'{dataset}: paired dehazing comparison, selected by per-image PSNR margin',y=1.005)
    save(fig,name)
    (OUT/f'{dataset}_qualitative_samples.json').write_text(json.dumps(selection,indent=2)+'\n')

FINAL_SAMPLES = {
    "satehaze1k": (("Moderate", "040"), ("Thick", "023")),
    "rice1": (("RICE1", "134"), ("RICE1", "220")),
}
QUALITATIVE_COLUMNS = (
    ("hazy", "Hazy Input"),
    ("H_map", r"Calibrated $H$"),
    ("GridDehazeNet", "GridDehazeNet"),
    ("DehazeFormer-S", "DehazeFormer-S"),
    ("S0", "Baseline (S0)"),
    ("E2", "Ours (E2)"),
    ("gt", "Ground Truth"),
)


def panel_colorbar(fig, slot, scale, caption, ticks, labels):
    slot.axis("off")
    slot.text(0.5, 0.71, caption, ha="center", va="center", fontsize=9, color=INK)
    cax = slot.inset_axes([0.12, 0.31, 0.76, 0.075])
    bar = fig.colorbar(scale, cax=cax, orientation="horizontal", ticks=ticks)
    bar.set_ticks(ticks, labels=labels)
    bar.outline.set(linewidth=0.55, edgecolor=INK)
    bar.ax.tick_params(colors=INK, labelsize=8, width=0.55, length=2.3, pad=1)


def offline_qualitative(dataset, raw_pack, selections):
    column_width = 11.1 * (0.995 - 0.040) / (7 + 6 * 0.03)
    panel_heights = [0.22] + [1, 0.50, 0.45, 0.15, 0.13] * len(selections)
    fig = plt.figure(figsize=(11.1, column_width * sum(panel_heights) * 1.008 / 0.98))
    grid = fig.add_gridspec(
        len(panel_heights), len(QUALITATIVE_COLUMNS), height_ratios=panel_heights,
        wspace=0.03, hspace=0.008, left=0.040, right=0.995, top=0.985, bottom=0.005,
    )
    for col, (_, label) in enumerate(QUALITATIVE_COLUMNS):
        header = fig.add_subplot(grid[0, col])
        header.text(0.5, 0.52, label, ha="center", va="center", fontweight="bold", fontsize=11)
        header.axis("off")

    # Error images use the 4× scale, while the colorbar gives errors in original RGB units.
    error_scale = ScalarMappable(norm=Normalize(0, 0.25), cmap="turbo")
    records = []
    for index, (subset, sample) in enumerate(selections):
        folder = raw_pack / dataset / subset / sample
        record = load_json(folder / "per_image_metrics.json")
        metrics = record["metrics"]
        required = ("S0", "E0", "GridDehazeNet") if dataset == "satehaze1k" else ("S0", "E0")
        if any(metrics["E2"]["psnr"] <= metrics[key]["psnr"] for key in required):
            raise ValueError(f"{subset}/{sample} fails the PSNR selection rule")

        roi = record["roi"]
        h = np.load(folder / record["files"]["H_map"], allow_pickle=False)
        y, x = roi["y"], roi["x"]
        side = roi["width"]
        height, width = h.shape
        if (side != 112 or roi["height"] != side or min(x, y, width - x - side, height - y - side) < 16
                or h[y:y + side, x:x + side].mean(dtype=np.float64) < np.median(h)
                or roi["l1_improvement"] <= 0):
            raise ValueError(f"{subset}/{sample} has an invalid archived ROI")
        records.append(dict(record, name=sample, baseline_name="GridDehazeNet / DehazeFormer-S"))

        # Use the same integer crop for all zooms and residuals, centered on the archived ROI.
        view_width, view_height = round(width / 2.2), round(height * 0.50 / 2.2)
        left = int(np.clip(x - (view_width - side) // 2, 0, width - view_width))
        top = int(np.clip(y - (view_height - side) // 2, 0, height - view_height))
        crop = np.s_[top:top + view_height, left:left + view_width]
        if not (left <= x <= left + view_width - side and top <= y <= top + view_height - side):
            raise ValueError(f"Zoom crop omits part of the ROI in {subset}/{sample}")

        images = {}
        for key, _ in QUALITATIVE_COLUMNS:
            if key != "H_map":
                path = folder / record["files"][key]
                with Image.open(path) as png:
                    images[key] = np.asarray(png.convert("RGB"), dtype=np.float32) / 255
                if images[key].shape[:2] != h.shape:
                    raise ValueError(f"Unaligned image {path}")
        gt_crop = images["gt"][crop]

        row = 1 + 5 * index
        for col, (key, _) in enumerate(QUALITATIVE_COLUMNS):
            main_ax = fig.add_subplot(grid[row, col])
            main_ax.axis("off")
            main_ax.add_patch(Rectangle(
                (x - 0.5, y - 0.5), side, side, fill=False, edgecolor="#B92724", linewidth=0.85,
                path_effects=[patheffects.withStroke(linewidth=1.7, foreground="white")],
            ))
            if key == "H_map":
                h_image = main_ax.imshow(h, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
                panel_colorbar(fig, fig.add_subplot(grid[row + 1, col]), h_image,
                               "Haze Prior $H$\n(0.0–1.0, inferno)", (0, 0.5, 1), ("0.0", "0.5", "1.0"))
                panel_colorbar(fig, fig.add_subplot(grid[row + 2, col]), error_scale,
                               "4× Abs. Error\n(0.0–0.25, turbo)", (0, 0.125, 0.25), ("0.0", "0.125", "0.25"))
                continue

            main_ax.imshow(images[key], interpolation="antialiased")
            if key == "hazy":
                main_ax.text(-0.075, 0.5, f"{subset} / {sample}", transform=main_ax.transAxes,
                             rotation=90, ha="center", va="center", fontsize=9, color=INK)
            pred_crop = images[key][crop]
            zoom_ax = fig.add_subplot(grid[row + 1, col])
            zoom_ax.imshow(pred_crop, interpolation="antialiased", aspect="auto")
            zoom_ax.axis("off")
            if key == "hazy":
                guide = fig.add_subplot(grid[row + 2, col])
                guide.text(0.5, 0.5, "4× Zoom Error Map →", ha="center", va="center", fontsize=9, color=GRAY)
                guide.axis("off")
            if key not in metrics:
                continue

            residual = np.clip(np.mean(np.abs(pred_crop - gt_crop), axis=-1) * 4.0, 0, 1)
            error_ax = fig.add_subplot(grid[row + 2, col])
            error_ax.imshow(residual, cmap="turbo", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            error_ax.axis("off")

            metric = metrics[key]
            metric_ax = fig.add_subplot(grid[row + 3, col])
            metric_ax.text(0.5, 0.53, f"{metric['psnr']:.2f} dB / {metric['ssim']:.4f}",
                           ha="center", va="center", fontsize=9.5, color="#9C251E" if key == "E2" else INK,
                           fontweight="bold" if key == "E2" else "normal")
            metric_ax.axis("off")

    save(fig, f"fig_qualitative_{dataset}")
    (OUT / f"{dataset}_qualitative_samples.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8",
    )


def efficiency_figure(master):
    eff = master["efficiency"]
    table = master["tables"]["SateHaze1k"]["best"]
    agreement = eff["student_agreement"]
    if not agreement["within_tolerance"]:
        raise ValueError("The two student timings must pass the same-latency check before sharing an x position")
    student_names = ("S0_baseline", "E2_priv_freq_H")
    shared = agreement["mean_256_ms"]

    def bubble_area(parameters_m):
        return 22 + 43 * parameters_m

    points = {}
    for row in eff["rows"]:
        if row["execution"] != "PyTorch Eager" or row["precision"] != "FP32":
            raise ValueError(f"Unexpected timing protocol for {row['model']}")
        name = row["model"]
        latency = shared if name in student_names else row["latency_256_ms"]
        points[name] = (latency, table[name]["Overall"]["psnr"], row["parameters"] / 1e6)

    fig, ax = plt.subplots(figsize=(7.5, 4.55))
    style_axis(ax)
    ax.set(xlabel="RTX 4090 Eager FP32 latency at 256×256 (ms)", ylabel="SateHaze1k PSNR (dB)",
           xlim=(-0.65, max(p[0] for p in points.values()) + 3.0), ylim=(18.25, 25.50))
    order = sorted(points.values(), key=lambda point: (point[0], -point[1]))
    frontier = []
    for point in order:
        if not frontier or point[1] > frontier[-1][1]:
            frontier.append(point)
    ax.plot([p[0] for p in frontier], [p[1] for p in frontier], color=FAINT,
            linestyle="--", linewidth=1.05, zorder=2)

    label_positions = {
        "AOD-Net": (10, 7, "left", "bottom"),
        "S0_baseline": (9, -8, "left", "top"),
        "E2_priv_freq_H": (-10, 6, "right", "bottom"),
        "T_priv_v3": (8, 7, "left", "bottom"),
        "GridDehazeNet": (-22, -19, "right", "top"),
        "FFA-Net": (0, 25, "center", "bottom"),
        "DehazeFormer-S": (10, 6, "left", "bottom"),
    }
    label_artists = []
    for name, (x, y, params) in points.items():
        ours = name == "E2_priv_freq_H"
        color = RED if ours else TEAL if name == "T_priv_v3" else GRAY if name == "S0_baseline" else NAVY
        ax.scatter(x, y, marker="*" if ours else "o", s=bubble_area(params) * (2.65 if ours else 1),
                   color=color, edgecolor="white", linewidth=0.8, zorder=5)
        dx, dy, ha, va = label_positions[name]
        leader = (dict(arrowstyle="-", color="#666666", lw=0.7, shrinkB=np.sqrt(bubble_area(params))/2)
                  if name in ("GridDehazeNet", "FFA-Net") else None)
        label_artists.append(ax.annotate(LABELS.get(name, name), (x, y), xytext=(dx, dy),
                             textcoords="offset points", ha=ha, va=va, fontsize=9, arrowprops=leader,
                             color=RED if ours else INK, fontweight="bold" if ours else "normal", zorder=6))

    start, end = (points[name][1] for name in student_names)
    ax.annotate("", xy=(shared, end), xytext=(shared, start),
                arrowprops={"arrowstyle": "-|>", "color": RED, "linestyle": "--", "lw": 1.4,
                            "shrinkA": 7, "shrinkB": 10}, zorder=4)
    label_artists.append(ax.annotate(r"$\Delta\mathrm{PSNR}$" + f" = +{end - start:.2f} dB\n(Zero extra latency)",
                         xy=(shared, (start + end) / 2), xytext=(9, 0), textcoords="offset points",
                         va="center", color=RED, linespacing=1.3, zorder=6))
    label_artists.append(ax.annotate("Better", xy=(0.05, 0.965), xytext=(0.11, 0.89),
                         xycoords="axes fraction", textcoords="axes fraction", color=GRAY,
                         arrowprops={"arrowstyle": "->", "color": GRAY, "linewidth": 0.85}, va="center"))
    handles = [ax.scatter([], [], s=bubble_area(size), edgecolor=GRAY, facecolor="white", linewidth=0.8)
               for size in (1, 3, 5)]
    ax.legend(handles, ["1M", "3M", "5M"], title="Params", loc="lower right",
              bbox_to_anchor=(0.985, 0.025), frameon=False, ncol=3, columnspacing=0.8,
              handletextpad=0.35, title_fontsize=9)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    for label in label_artists:
        bbox = label.get_window_extent(renderer)
        if not (bounds.contains(bbox.x0, bbox.y0) and bounds.contains(bbox.x1, bbox.y1)):
            raise ValueError(f"Label outside efficiency plot: {label.get_text()}")
    save(fig, "fig_efficiency_tradeoff")


def ladder_figure(master):
    steps = ("S0_baseline", "E0_rgb_distill_ctrl", "E1_priv_uniform", "E2_priv_freq_H")
    fig, axes = plt.subplots(1, 2, figsize=(10.65, 4.0), sharey=False)
    fig.subplots_adjust(wspace=0.29)
    for ax, dataset in zip(axes, ("SateHaze1k", "RICE1"), strict=True):
        style_axis(ax)
        table = master["tables"][dataset]["best"]
        y = [table[name]["Overall"]["psnr"] for name in steps]
        teachers = [(name, color, table[name]["Overall"]["psnr"])
                    for name, color in (("T_rgb", "#505D68"), ("T_priv_v3", TEAL))]
        span = max(value for _, _, value in teachers) - y[0]
        headroom = 1.47 if dataset == "RICE1" else 1.39
        ax.set(xlim=(-0.35, 3.35), ylim=(y[0] - 0.17 * span, y[0] + headroom * span),
               title=dataset, ylabel="PSNR (dB)")
        labels = [LABELS[name].replace(" (", "\n(") for name in steps]
        ax.set_xticks(range(len(steps)), labels)
        for name, color, value in teachers:
            ax.axhline(value, color=color, linestyle="--", linewidth=1.05, zorder=2)
            below = dataset == "SateHaze1k" and name == "T_rgb"
            ax.annotate(f"{LABELS[name]}: {value:.2f}", (0.979, value),
                        xycoords=ax.get_yaxis_transform(), xytext=(0, -10 if below else 4),
                        textcoords="offset points", va="top" if below else "bottom",
                        ha="right", color=color, zorder=4)
        ax.plot(range(len(y)), y, marker="o", color=RED, linewidth=1.85, markersize=6.5,
                markeredgecolor="white", zorder=5)
        for x, value in enumerate(y):
            offset = 22 if dataset == "SateHaze1k" and x == 1 else 8
            dx = -7 if dataset == "SateHaze1k" and x == 0 else 0
            ax.annotate(f"{value:.2f}", (x, value), xytext=(dx, offset), textcoords="offset points",
                        ha="center", va="bottom", color=RED, zorder=6)
        ax.text(0.04, 0.965, f"Total Gain (S0 → E2): +{y[-1] - y[0]:.2f} dB",
                transform=ax.transAxes, va="top", color=RED, fontweight="bold", fontsize=10,
                bbox={"boxstyle": "square,pad=0.27", "facecolor": "none", "edgecolor": RED, "linewidth": 0.65})
    save(fig, "fig_ablation_ladder")


def main():
    global OUT
    p=argparse.ArgumentParser(); p.add_argument('--sate-results',default='runs/sota_and_figs/satehaze1k_test_metrics.json'); p.add_argument('--rice-results',default='runs/sota_and_figs/rice1_test_metrics.json'); p.add_argument('--skip-qualitative',action='store_true')
    p.add_argument("--raw-pack", type=Path, help="Render the final samples offline from the exported material")
    p.add_argument("--master", type=Path, default=Path("reports/icme_master_tables_2026-12-05.json"))
    p.add_argument("--output-dir", type=Path, default=OUT)
    a = p.parse_args()
    OUT = a.output_dir
    master = load_json(a.master)
    plot_priors(master)
    ladder_figure(master)
    efficiency_figure(master)
    if a.raw_pack and not a.skip_qualitative:
        for dataset, selections in FINAL_SAMPLES.items():
            offline_qualitative(dataset, a.raw_pack, selections)
    elif not a.skip_qualitative:
        qualitative('satehaze1k',a.sate_results,'fig_qualitative_satehaze1k')
        qualitative('rice1',a.rice_results,'fig_qualitative_rice1')
    print('Figures saved to',OUT)
if __name__=='__main__': main()
