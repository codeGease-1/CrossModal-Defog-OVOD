#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.
DEST=reports/sota_and_figs_evidence_2026-12-05
mkdir -p "$DEST"
for DATASET in satehaze1k rice1; do
  for MODEL in AOD-Net GridDehazeNet FFA-Net DehazeFormer-S; do
    SOURCE="runs/sota_and_figs/$DATASET/$MODEL"
    TARGET="$DEST/$DATASET/$MODEL"
    mkdir -p "$TARGET"
    cp "$SOURCE/metrics.jsonl" "$SOURCE/training_summary.json" "$TARGET/"
  done
done
mkdir -p "$DEST/failed" "$DEST/logs"
for FILE in runs/sota_and_figs/failed/*/metrics.jsonl runs/sota_and_figs/failed/*/train.log; do
  [[ -f "$FILE" ]] || continue
  cp "$FILE" "$DEST/failed/$(basename "$(dirname "$FILE")")_$(basename "$FILE")"
done
for FILE in runs/sota_and_figs/*.log; do
  [[ -f "$FILE" ]] || continue
  cp "$FILE" "$DEST/logs/$(basename "$FILE")"
done
if find "$DEST" -type f -name '*.pt' | grep -q .; then
  echo "Refusing to archive checkpoint files into reports" >&2
  exit 1
fi
PYTHONPATH=. python - <<'PY'
import hashlib,json
from pathlib import Path
root=Path('reports/sota_and_figs_evidence_2026-12-05')
files=[]
for path in sorted(root.rglob('*')):
    if path.is_file() and path.name!='manifest.json':
        files.append({'path':str(path),'size_bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
(root/'manifest.json').write_text(json.dumps({'files':files,'checkpoint_files_included':False},indent=2)+'\n')
PY
