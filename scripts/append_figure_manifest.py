from __future__ import annotations
import json
from pathlib import Path
report=Path('reports/icme_master_tables_2026-12-05.json')
md=Path('reports/icme_master_tables_2026-12-05.md')
out=Path('reports/paper_figures')
payload=json.loads(report.read_text())
figures=[]
for png in sorted(out.glob('fig_*.png')):
    pdf=png.with_suffix('.pdf')
    figures.append({'png':str(png),'png_bytes':png.stat().st_size,'pdf':str(pdf),'pdf_bytes':pdf.stat().st_size if pdf.exists() else None})
samples={}
for p in sorted(out.glob('*_qualitative_samples.json')):
    samples[p.stem]=json.loads(p.read_text())
payload['figures']={'files':figures,'qualitative_samples':samples}
report.write_text(json.dumps(payload,indent=2)+'\n')
text=md.read_text(encoding='utf-8')
marker='\n## Paper figures and selected samples\n'
if marker in text: text=text.split(marker,1)[0]+'\n'
with md.open('w',encoding='utf-8') as f:
    f.write(text)
    f.write('\n## Paper figures and selected samples\n\n')
    for row in figures:
        f.write(f"- {row['png']} and {row['pdf']}\n")
    for key,rows in samples.items():
        f.write(f"\n### {key}\n\n| Sample | Subset | Strongest baseline | E2 margin score (dB) |\n|---|---|---|---:|\n")
        for row in rows:
            f.write(f"| {row['name']} | {row['subset']} | {row['baseline_name']} | {row['score']:.4f} |\n")
