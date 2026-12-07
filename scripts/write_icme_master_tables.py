from __future__ import annotations
import argparse
import json
from pathlib import Path

REPORT=Path('reports'); RUNS=Path('runs/sota_and_figs')

def load(p): return json.loads(Path(p).read_text())
def cell(m): return f"{m['psnr']:.2f} / {m['ssim']:.4f}"
def tex_escape(s): return s.replace('_', r'\_').replace('-', r'\text{-}')

def make_latex(title, rows, splits):
    cols='l'+'c'*len(splits)
    lines=[r'\begin{table*}[t]',r'\centering',r'\caption{'+title+'}',r'\begin{tabular}{'+cols+r'}',r'\toprule',
           'Model & '+' & '.join(splits)+r' \\',r'\midrule']
    for name,vals in rows.items():
        lines.append(tex_escape(name)+' & '+' & '.join(cell(vals[s]) for s in splits)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    return '\n'.join(lines)

def norm_sate(m):
    out={}
    for k,v in m.items():
        key='Overall' if k.lower()=='overall' else k
        if key in ('Thin','Moderate','Thick','Overall'): out[key]=v
    return out

MASTER = REPORT / "icme_master_tables_2026-12-05"


def prior_weights():
    sate = load(REPORT / "gate1_tpriv_v3_2026-12-04.json")["results"]["teachers"]["T_priv"]["best"]
    rice = load(REPORT / "rice1_zero_tuning_2026-12-04.json")
    keys = ("DCP", "contrast", "color")
    rows = [
        {"group": group, "weights": sate["weight_mean"][group], "h_mean": sate["H_distribution"][group]["mean"]}
        for group in ("Thin", "Moderate", "Thick")
    ]
    rows.append({
        "group": "RICE1",
        "weights": {key: row["mean"] for key, row in zip(keys, rice["fusion_weight_stats"], strict=True)},
        "h_mean": rice["h_stats"]["mean"],
    })
    return {"weight_floor": 0.15, "rows": rows}


def efficiency_lines(efficiency):
    lines = ["## Unified RTX 4090 efficiency benchmark", ""]
    if not efficiency:
        return lines
    protocol = efficiency["protocol"]
    lines.extend([
        f"PyTorch {efficiency['torch']}, CUDA {efficiency['cuda']}, cuDNN {efficiency['cudnn']}. "
        f"All seven Eager rows use FP32 with TF32 and autocast disabled, batch 1, `torch.inference_mode()`, "
        f"{protocol['warmup']} warmups, and the mean of {protocol['repeats']} timed forwards per input size. "
        "Each timed forward includes `torch.cuda.synchronize()`. The T_priv row includes prior fusion and restoration. "
        "GMACs cover convolution, linear, and window-attention QK/AV operations. Elementwise operations, "
        "pooling, and resize are excluded from GMACs.",
        "",
        "| Model | Parameters (M) | GMACs @256 | Eager @256 (ms) | Eager @512 (ms) |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in efficiency["rows"]:
        lines.append(f"| {row['model']} | {row['parameters']/1e6:.4f} | {row['gmacs_256']:.4f} "
                     f"| {row['latency_256_ms']:.4f} | {row['latency_512_ms']:.4f} |")
    s0, e2 = efficiency["rows"][:2]
    assert (s0["model"], e2["model"]) == ("S0_baseline", "E2_priv_freq_H")
    agreement = efficiency["student_agreement"]
    d256, d512 = (e2[f"latency_{size}_ms"] - s0[f"latency_{size}_ms"] for size in (256, 512))
    lines.extend([
        "",
        "S0 and E2 share 1,511,814 parameters and 4.7408 GMACs at 256 pixels. With alternating timing order, "
        f"the E2-minus-S0 differences were {d256:+.4f} ms at 256 and {d512:+.4f} ms at 512 "
        f"({agreement['e2_minus_s0_256_pct']:+.2f}% and {agreement['e2_minus_s0_512_pct']:+.2f}%).",
        "",
        f"The efficiency figure uses their shared Eager mean of {agreement['mean_256_ms']:.4f} ms for the two "
        "same-architecture markers. The table and JSON retain the individually measured Eager means.",
        "",
        f"Separate E2 TorchScript results: **{e2['torchscript_256_ms']:.4f} ms at 256×256** and "
        f"**{e2['torchscript_512_ms']:.4f} ms at 512×512**.",
    ])
    return lines


def refresh_report(efficiency_path, figures_dir, selection_manifest):
    report_json, report_md = MASTER.with_suffix(".json"), MASTER.with_suffix(".md")
    payload = load(report_json)
    payload["efficiency"] = load(efficiency_path)
    payload["prior_weights"] = prior_weights()
    e2, s0 = (next(row for row in payload["efficiency"]["rows"] if row["model"] == name)
              for name in ("E2_priv_freq_H", "S0_baseline"))
    payload["latency_anomaly"].update({
        "current_s0_eager_ms": s0["latency_256_ms"],
        "current_e2_eager_ms": e2["latency_256_ms"],
        "current_e2_torchscript_ms": e2["torchscript_256_ms"],
    })
    if figures_dir:
        for entry in payload["figures"]["files"]:
            for ext in ("png", "pdf"):
                name = Path(entry[ext]).name
                if name.startswith(("fig_prior_weights.", "fig_ablation_ladder.", "fig_efficiency_tradeoff.")):
                    entry[f"{ext}_bytes"] = (figures_dir / name).stat().st_size

    md = report_md.read_text(encoding="utf-8")
    section_start = md.index("## Unified RTX 4090 efficiency benchmark")
    section_end = md.index("Training records", section_start)
    md = md[:section_start] + "\n".join(efficiency_lines(payload["efficiency"])) + "\n\n" + md[section_end:]
    if selection_manifest:
        selected = load(selection_manifest)
        payload["selection_preview"] = {
            "count": selected["count"], "groups": selected["groups"],
            "manifest": "reports/raw_visual_pack/manifest.json",
            "files": [f"reports/paper_figures/select_grid_{ds}.png" for ds in ("rice1", "satehaze1k")],
        }
        payload["raw_visual_pack"]["manifest"] = "manifest.json inside the archived tarball"
        md = md.split("\n\n## Selection previews (2026-12-07)", maxsplit=1)[0].rstrip()
        md += ("\n\n## Selection previews (2026-12-07)\n\n"
               "The candidate pack contains 12 RICE1 samples, six SateHaze1k Moderate samples, and six "
               "SateHaze1k Thick samples. Candidate ranking uses per-image E2–S0 PSNR gains on already "
               "evaluated test sets. ROI coordinates, H statistics, and metrics are in the pack manifest.\n\n"
               "- `reports/paper_figures/select_grid_rice1.png`\n"
               "- `reports/paper_figures/select_grid_satehaze1k.png`\n"
               "- `reports/raw_visual_pack/manifest.json`\n")
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(md, encoding="utf-8")
    print(f"Refreshed {MASTER}.md and .json")


def main():
    sate_sota=load(RUNS/'satehaze1k_test_metrics.json')
    rice_sota=load(RUNS/'rice1_test_metrics.json')
    t_rgb=load(RUNS/'pphd_t_rgb_v1_test.json')
    sate_students=load(REPORT/'gate2_students_v3_2026-12-04.json')['results']
    sate_priv=load(REPORT/'gate1_tpriv_v3_2026-12-04.json')['results']['teachers']['T_priv']
    rice=load(REPORT/'rice1_zero_tuning_2026-12-04.json')['metrics']
    names=['AOD-Net','GridDehazeNet','FFA-Net','DehazeFormer-S','T_rgb','T_priv_v3','S0_baseline','E0_rgb_distill_ctrl','E1_priv_uniform','E2_priv_freq_H']
    tables={'SateHaze1k':{},'RICE1':{}}
    for version in ('best','last'):
        rows={}
        for name in names[:4]: rows[name]=sate_sota['models'][name][version]
        rows['T_rgb']=t_rgb[version]
        rows['T_priv_v3']=norm_sate({**sate_priv[version]['metrics'],'Overall':sate_priv[version]['overall']})
        for name in names[6:]: rows[name]=sate_students[name][version]
        tables['SateHaze1k'][version]=rows
        rrows={}
        for name in names[:4]: rrows[name]={'Overall':rice_sota['models'][name][version]['Overall']}
        for name in ('T_rgb','T_priv_v3','S0_baseline','E0_rgb_distill_ctrl','E1_priv_uniform','E2_priv_freq_H'):
            values=rice[version][name]
            rrows[name]={'Overall':{'count':values['count'],'psnr':values['psnr'],'ssim':values['ssim']}}
        tables['RICE1'][version]=rrows
    training={}
    for ds in ('satehaze1k','rice1'):
        training[ds]={}
        for name in names[:4]:
            p=RUNS/ds/name/'training_summary.json'
            training[ds][name]=load(p) if p.exists() else {'status':'pending'}
    ffa_rows=[json.loads(line) for line in (RUNS/'satehaze1k/FFA-Net/metrics.jsonl').read_text().splitlines()]
    ffa_spikes=[row for row in ffa_rows if row['train_loss'] > 1.0 or (row['epoch'] >= 74 and row['val_overall']['psnr'] < 20.0)]
    anomalies=[]
    if ffa_spikes:
        anomalies.append({'dataset':'SateHaze1k','model':'FFA-Net','epochs':[row['epoch'] for row in ffa_spikes],
            'train_loss':[row['train_loss'] for row in ffa_spikes],
            'validation_psnr':[row['val_overall']['psnr'] for row in ffa_spikes],
            'validation_ssim':[row['val_overall']['ssim'] for row in ffa_spikes],
            'note':'Abrupt instability began at epoch 74 and persisted through epoch 99. Best checkpoint remains epoch 68. Both best and last test metrics are reported, and the full epoch history is archived.'})
    payload={'date':'2026-12-05','protocol':{
        'seed':42,'epochs':100,'crop_size':256,'optimizer':'AdamW','learning_rate':2e-4,'weight_decay':1e-4,
        'selection':'best validation overall PSNR','sate_manifest_sha256':'04c1c5105c6ff926d9494c0fe256ef3f74e3a3ad8766cfa7c862faf003799879',
        'rice_manifest_sha256':'cc3f46e78cd3259bc7ed484849993648b2b17f8732346b92cab521e36cad9fb2',
        'test_history':'SateHaze1k official test and RICE1 sealed test were evaluated in prior PPHD runs. Results here are same-protocol comparisons, not first-use confirmation.'},
        'frozen_pphd_assets_unchanged':(RUNS/'frozen_pphd_assets_before.sha256').read_text()==(RUNS/'frozen_pphd_assets_after.sha256').read_text(),
        'frozen_pphd_asset_hashes':(RUNS/'frozen_pphd_assets_before.sha256').read_text().splitlines(),
        'latency_anomaly':{'rice_report_text_ms':22.70,'rice_export_json_ms':2.7000593720003963,'gate2_export_json_ms':2.8520043613389134,'exporter_protocol':'The existing exporter uses a 256x256 batch-1 input under torch.inference_mode(), 50 warmups, and 200 timed forwards with CUDA synchronization after each forward. The Rice report prose is inconsistent with its adjacent export JSON by one decimal place.'},
        'tables':tables,'training':training,'training_anomalies':anomalies,'failed_attempts':[{'path':'runs/sota_and_figs/failed/satehaze1k_AOD-Net_attempt1','reason':'Epoch-0 checkpoint write completed but JSON stdout used an invalid flush keyword. Preserved without table inclusion.'},{'path':'runs/sota_and_figs/failed/satehaze1k_GridDehazeNet_preofficial','reason':'17-epoch trial used the preliminary grid implementation and was stopped when the architecture audit completed. Preserved and excluded from comparison.'},{'path':'runs/sota_and_figs/matrix_official.log','reason':'Initial official GridDehazeNet smoke exposed a center-grid index error. Corrected before the verified run.'},{'path':'runs/sota_and_figs/failed/satehaze1k_FFA-Net_batch2_attempt1','reason':'Stopped at epoch 2 to restore effective batch 8 and the same DataLoader augmentation trajectory as the other baselines. Preserved and excluded from comparison.'}],'efficiency':load(RUNS/'efficiency.json') if (RUNS/'efficiency.json').exists() else None}
    payload['prior_weights'] = prior_weights()
    (REPORT/'icme_master_tables_2026-12-05.json').write_text(json.dumps(payload,indent=2)+'\n')
    md=['# ICME SOTA comparison tables (2026-12-05)','',
        'Protocol: 100 epochs, seed 42, 256×256 aligned random crops, flips/rotations, AdamW (lr 2e-4, weight decay 1e-4), and best selection on validation PSNR. FFA-Net uses the full 3×19-block architecture with effective batch 8, micro-batch 2 gradient accumulation, and BF16 autocast to fit the RTX 4090. Other baselines use batch 8 FP32. Parameter counts are reported as instantiated.',
        '', 'The SateHaze1k official test and RICE1 sealed test were evaluated in earlier PPHD runs. These tables are same-protocol comparisons, not first-use confirmation-set results.', '']
    for ds,rows in [('SateHaze1k',tables['SateHaze1k']),('RICE1',tables['RICE1'])]:
        splits=['Thin','Moderate','Thick','Overall'] if ds=='SateHaze1k' else ['Overall']
        for version in ('best','last'):
            md += [f'## Table {1 if ds=="SateHaze1k" else 2} {ds} — {version}', '', '| Model | '+' | '.join(splits)+' |','|---|'+'|'.join(['---:']*len(splits))+'|']
            for name,vals in rows[version].items(): md.append('| '+name+' | '+' | '.join(cell(vals[s]) for s in splits)+' |')
            md += ['', '```latex',make_latex(f'{ds} {version} checkpoint, PSNR / SSIM.',rows[version],splits),'```','']
    md += efficiency_lines(payload['efficiency'])
    md += ['', 'Training records','','| Dataset | Model | Epochs | Best epoch | Seconds | Peak GPU MiB | Batch | Micro batch | AMP |','|---|---|---:|---:|---:|---:|---:|---:|---|']
    for dataset_name, runs in training.items():
        for model_name, detail in runs.items():
            md.append(f"| {dataset_name} | {model_name} | {detail.get('epochs','pending')} | {detail.get('best_epoch','pending')} | {detail.get('elapsed_seconds',0):.1f} | {detail.get('peak_gpu_allocated_mib',0):.1f} | {detail.get('batch_size','pending')} | {detail.get('micro_batch_size','pending')} | {detail.get('amp','pending')} |")
    md += ['', 'Failed and superseded attempts remain under `runs/sota_and_figs/failed/` and their paths and reasons are listed in the JSON companion.', '', 'Training stability note: SateHaze1k FFA-Net validation PSNR dropped abruptly at epoch 74 and stayed near 16.1 dB through epoch 99 after a train-loss spike at epoch 75. The selected best checkpoint is epoch 68. Both best and last test metrics are shown, and all epoch records are archived.', '', 'The earlier RICE report text states 22.70 ms, while its adjacent export JSON records 2.7001 ms. The Gate 2 export JSON records 2.8520 ms. The exporter source uses the same 256×256, batch-1 inference-mode protocol with 50 warmups and 200 synchronized timings, so the 22.70 ms prose figure is a decimal-place reporting error. The newly measured 256×256 and 512×512 figures are listed above.', '', 'Exact training times, peak GPU allocation, checkpoint hashes, and failure-attempt records are included in the JSON companion.', '']
    (REPORT/'icme_master_tables_2026-12-05.md').write_text('\n'.join(md))
    print('wrote master tables')
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-efficiency", type=Path)
    parser.add_argument("--figures-dir", type=Path)
    parser.add_argument("--selection-manifest", type=Path)
    args = parser.parse_args()
    if args.refresh_efficiency:
        refresh_report(args.refresh_efficiency, args.figures_dir, args.selection_manifest)
    else:
        main()
