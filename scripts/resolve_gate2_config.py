import argparse
import json
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.config)
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    run_dir = Path(config["training"]["output_dir"])
    metrics = run_dir / "metrics.jsonl"
    last_checkpoint = run_dir / "checkpoints" / "last.pt"
    if metrics.is_file() and last_checkpoint.is_file():
        lines = [line for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            last_record = json.loads(lines[-1])
            if int(last_record["epoch"]) < int(config["training"]["epochs"]) - 1:
                config["training"]["resume"] = str(last_checkpoint.resolve())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"resolved config: {output}; resume={config['training'].get('resume')}")


if __name__ == "__main__":
    main()
