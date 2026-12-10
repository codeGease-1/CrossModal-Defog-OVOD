from __future__ import annotations

import json
from pathlib import Path


REPORT = Path("reports/icme_master_tables_2026-12-05")
OUT = Path("reports/paper_figures")
HEADING = "## Paper figures and selected samples"


def main():
    report_json, report_md = REPORT.with_suffix(".json"), REPORT.with_suffix(".md")
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    figures = []
    for png in sorted(OUT.glob("fig_*.png")):
        pdf = png.with_suffix(".pdf")
        figures.append({"png": png.as_posix(), "png_bytes": png.stat().st_size,
                        "pdf": pdf.as_posix(), "pdf_bytes": pdf.stat().st_size})
    samples = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(OUT.glob("*_qualitative_samples.json"))
    }
    payload["figures"] = {"files": figures, "qualitative_samples": samples}
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    existing = report_md.read_text(encoding="utf-8")
    front, _, old_section = existing.partition(f"\n{HEADING}\n")
    _, next_heading, rest = old_section.partition("\n## ")
    lines = [front.rstrip(), "", HEADING, ""]
    for row in figures:
        lines.append(f"- {row['png']} and {row['pdf']}")
    for key, rows in samples.items():
        offline = all("e2_minus_s0_psnr_db" in row for row in rows)
        score_key = "e2_minus_s0_psnr_db" if offline else "score"
        score_label = "E2 minus S0 PSNR (dB)" if offline else "E2 margin score (dB)"
        lines += ["", f"### {key}", "",
                  f"| Sample | Subset | Visual reference | {score_label} |", "|---|---|---|---:|"]
        for row in rows:
            lines.append(f"| {row['name']} | {row['subset']} | {row['baseline_name']} | {row[score_key]:+.4f} |")
    if next_heading:
        lines += ["", (next_heading.lstrip("\n") + rest).rstrip()]
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
