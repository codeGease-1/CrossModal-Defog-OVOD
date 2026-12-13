"""Resume the locked Phase 3A sequence and persist each completed Test evaluation."""
import fcntl
import json

import torch
import yaml

from scripts import run_phase2b_from_last as driver
from scripts.prepare_phase3a_clean624 import (
    ARMS, PREVIOUS, REPORT42, ROOT, SEEDS, config_dir, run_dir, sha256,
    verify_assets, verify_cache, verify_or_write_configs,
)
from scripts.report_phase3a_clean624 import write_summary


def main():
    evidence = ROOT / "evidence"
    assert (evidence / "inventory.exit").read_text().strip() == "0"
    assert (evidence / "preflight.exit").read_text().strip() == "0"
    assert (ROOT / "reports/phase3a_external_datasets_inventory.md").is_file()
    verify_cache()
    assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
    assets = verify_assets()
    verify_or_write_configs()
    preflight = json.loads((evidence / "preflight.json").read_text())
    prior = json.loads(REPORT42.read_text())["arms"]

    driver.ROOT = ROOT
    driver.EVIDENCE = evidence
    original_event = driver.event
    results = {42: {arm: prior[arm] for arm in ARMS}}
    with (evidence / "phase3a.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in SEEDS:
            def event(arm, stage, **details):
                original_event(arm, stage, seed=seed, **details)

            driver.event = event
            driver.CONFIG = config_dir(seed)
            driver.RUN = run_dir(seed)
            results[seed] = {}
            for arm in ARMS:
                out = driver.RUN / arm
                config_path = driver.CONFIG / f"{arm}.yaml"
                result_path = out / "test_metrics.json"
                digest = sha256(config_path)
                assert digest == preflight["configs"][str(config_path.relative_to(ROOT))]
                if result_path.exists():
                    record = json.loads(result_path.read_text())
                    assert record["config_sha256"] == digest and record["frozen_asset_sha256"] == assets
                    results[seed][arm] = record
                    continue
                try:
                    config = yaml.safe_load(config_path.read_text())
                    driver.train(arm, config, config_path, out)
                    journals = [json.loads(line) for line in (evidence / "stages.jsonl").read_text().splitlines()]
                    attempts = [event for event in journals
                                if event.get("seed") == seed and event["arm"] == arm and event["stage"] == "train_start"]
                    from pathlib import Path
                    assert attempts and all("image cache ready for 1564 verified Train/Val files"
                                            in Path(attempt["console"]).read_text() for attempt in attempts)
                    results[seed][arm] = driver.evaluate(arm, config, out, assets)
                except Exception as error:
                    event(arm, "failed", error=repr(error))
                    raise
        write_summary(results, assets, preflight)
        original_event("Phase3A", "done", evaluated_new_arms=10, aggregate_arms=15)


if __name__ == "__main__":
    main()
