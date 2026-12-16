#!/usr/bin/env bash
# Detached companion to the queue. Never relaunch training or evaluate a test set.
set -euo pipefail
out=runs/wave2_final
exec 8>"$out/finish.lock"
flock -n 8
if test -f "$out/final.commit"; then exit 0; fi
pid=$(cat "$out/queue.pid")
while kill -0 "$pid" 2>/dev/null && ! grep -q ' ready$' "$out/queue.log"; do sleep 30; done
if ! grep -q ' ready$' "$out/queue.log"; then
    echo "$(date -Is) queue stopped before final verification"
    exit 1
fi
python - <<'PY'
import hashlib,json
from pathlib import Path
base=Path("runs/wave2_final")
data=json.loads(Path("reports/wave2_final_3seed_and_closure.json").read_text())
assert len(data["runs"])==30 and len(data["decisions"])==5
assert sum(v["rows"] for v in data["images"].values())==11760
assert (base/"checkpoint.commit").read_text().strip()==data["checkpoint_commit"]
det=data["detection"]
if det["gate"]["passed"]:
    assert det["geometry"]["count"]==200 and len(det["scores"])==6
    assert all(set(m)=={"clear","COCO"} for m in det["scores"].values())
    assert len(det["timing"])==4
else:
    assert not (base/"detection/blind").exists() and "scores" not in det
for name,rec in data["runs"].items():
    if rec["seed"]!=42:
        for k,h in rec["checkpoints"].items():
            assert hashlib.sha256((base/name/"checkpoints"/(k+".pt")).read_bytes()).hexdigest()==h
PY
bash scripts/wave2_commit.sh final
date -Is
