import json

import pytest
import torch
import yaml

from pphd.engine import trainer


def test_default_matches_plain_adamw():
    plain = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
    configured = torch.nn.Parameter(plain.detach().clone())
    plain_opt = torch.optim.AdamW([plain], lr=2e-4)
    configured_opt = torch.optim.AdamW([configured], lr=2e-4)
    assert trainer.build_training_scheduler(configured_opt, {}) is None
    assert trainer.build_training_scheduler(configured_opt, {"scheduler": "none"}) is None
    for _ in range(4):
        for value, opt in ((plain, plain_opt), (configured, configured_opt)):
            opt.zero_grad()
            value.square().sum().backward()
            opt.step()
    assert torch.equal(plain, configured)
    assert plain_opt.param_groups == [
        dict(configured_opt.param_groups[0], params=[plain])
    ]
    for key, expected in plain_opt.state[plain].items():
        assert torch.equal(expected, configured_opt.state[configured][key])


def test_cosine_schedule_and_resume(tmp_path):
    cfg = {"scheduler": "cosine", "min_lr": 1e-6, "epochs": 100}

    def setup(config):
        value = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
        optimizer = torch.optim.AdamW([value], lr=2e-4)
        return value, optimizer, trainer.build_training_scheduler(optimizer, config)

    def step(value, optimizer, scheduler):
        optimizer.zero_grad()
        value.square().sum().backward()
        assert torch.isfinite(value.grad).all()
        optimizer.step()
        scheduler.step()
        return optimizer.param_groups[0]["lr"]

    value, optimizer, scheduler = setup(cfg)
    assert optimizer.param_groups[0]["lr"] == 2e-4
    lrs = [step(value, optimizer, scheduler) for _ in range(43)]
    path = tmp_path / "resume.pt"
    trainer.save_checkpoint(
        path, {"model": value.detach(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
    )
    resumed_value, resumed_optimizer, resumed_scheduler = setup(cfg)
    state = trainer.load_checkpoint(path, torch.device("cpu"))
    resumed_value.data.copy_(state["model"])
    resumed_optimizer.load_state_dict(state["optimizer"])
    trainer.restore_training_scheduler(resumed_scheduler, state)
    assert scheduler.get_last_lr() == resumed_scheduler.get_last_lr()
    for _ in range(57):
        lr = step(value, optimizer, scheduler)
        resumed_lr = step(resumed_value, resumed_optimizer, resumed_scheduler)
        assert lr == resumed_lr
        lrs.append(lr)
    assert all(a > b for a, b in zip([2e-4, *lrs], lrs))
    assert lrs[-1] == pytest.approx(1e-6, abs=1e-15)
    assert torch.equal(value, resumed_value)

    _, legacy_optimizer, legacy_scheduler = setup({"scheduler": {"type": "cosine", "eta_min": 1e-6}})
    assert legacy_optimizer.param_groups[0]["lr"] == 2e-4
    assert legacy_scheduler.T_max == scheduler.T_max
    assert legacy_scheduler.eta_min == scheduler.eta_min


@pytest.mark.parametrize("mode", ["teachers", "student"])
@pytest.mark.parametrize("use_cosine", [False, True])
def test_training_entry_logs_lr_and_saves_schedule(tmp_path, monkeypatch, mode, use_cosine):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    batch = {
        "input": torch.rand(1, 3, 32, 32),
        "target": torch.rand(1, 3, 32, 32),
        "clear_identity": torch.tensor([False]),
        "subset": ["Mixed"],
        "name": ["unit"],
    }
    monkeypatch.setattr(trainer, "_loaders", lambda _: ([batch], [batch]))
    output = tmp_path / "run"
    config = {
        "mode": mode,
        "active_teachers": [],
        "teachers": {"base_dim": 8, "depths": [1, 1, 1, 1]},
        "student": {"base_dim": 8, "depths": [1, 1, 1, 1]},
        "training": {
            "teacher_selection": ["rgb"], "epochs": 2, "seed": 42,
            "learning_rate": 2e-4, "output_dir": str(output),
        },
    }
    if use_cosine:
        config["training"].update(scheduler="cosine", min_lr=1e-6)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    trainer.run_training(config_file)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    final = trainer.load_checkpoint(output / "checkpoints" / "last.pt", torch.device("cpu"))
    assert final["step"] == 2
    assert rows[0]["learning_rate"] == 2e-4
    if use_cosine:
        assert rows[1]["learning_rate"] == pytest.approx(0.0001005)
        assert rows[1]["next_learning_rate"] == pytest.approx(1e-6)
        assert final["scheduler"]["last_epoch"] == 2
    else:
        assert rows[1]["learning_rate"] == 2e-4
        assert "next_learning_rate" not in rows[1]
        assert "scheduler" not in final


def test_zero_hold_preserves_cosine_step_for_step():
    plain = torch.nn.Parameter(torch.ones(1))
    configured = torch.nn.Parameter(plain.detach().clone())
    plain_opt = torch.optim.AdamW([plain], lr=2e-4)
    configured_opt = torch.optim.AdamW([configured], lr=2e-4)
    reference = torch.optim.lr_scheduler.CosineAnnealingLR(plain_opt, 100, 1e-6)
    candidate = trainer.build_training_scheduler(
        configured_opt, {"scheduler": "cosine", "hold_epochs": 0}
    )
    for _ in range(100):
        assert reference.get_last_lr() == candidate.get_last_lr()
        for parameter, optimizer, scheduler in (
            (plain, plain_opt, reference), (configured, configured_opt, candidate)
        ):
            parameter.grad = parameter.detach().clone()
            optimizer.step()
            scheduler.step()
    assert reference.state_dict() == candidate.state_dict()
    assert torch.equal(plain, configured)


@pytest.mark.parametrize("interruption", [45, 80, 93])
def test_hold80_tail_and_resume(tmp_path, interruption):
    config = {"scheduler": "cosine", "hold_epochs": 80, "epochs": 100, "min_lr": 1e-6}

    def setup():
        parameter = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
        optimizer = torch.optim.AdamW([parameter], lr=2e-4)
        return parameter, optimizer, trainer.build_training_scheduler(optimizer, config)

    def step(parameter, optimizer, scheduler):
        optimizer.zero_grad()
        parameter.square().sum().backward()
        assert torch.isfinite(parameter.grad).all()
        optimizer.step()
        scheduler.step()

    original = setup()
    used = []
    after = []
    for _ in range(interruption):
        used.extend(original[2].get_last_lr())
        step(*original)
        after.extend(original[2].get_last_lr())
    path = tmp_path / "hold_resume.pt"
    trainer.save_checkpoint(path, {
        "model": original[0].detach(), "optimizer": original[1].state_dict(),
        "scheduler": original[2].state_dict(),
    })
    state = trainer.load_checkpoint(path, torch.device("cpu"))
    resumed = setup()
    with torch.no_grad():
        resumed[0].copy_(state["model"])
    resumed[1].load_state_dict(state["optimizer"])
    trainer.restore_training_scheduler(resumed[2], state)
    for _ in range(interruption, 100):
        assert original[2].get_last_lr() == resumed[2].get_last_lr()
        used.extend(original[2].get_last_lr())
        step(*original)
        step(*resumed)
        after.extend(original[2].get_last_lr())
    assert used[:80] == [2e-4] * 80
    assert after[:80] == [2e-4] * 80
    assert all(a > b for a, b in zip(after[79:-1], after[80:]))
    assert after[-1] == 1e-6
    assert sum(used) / (100 * 2e-4) == pytest.approx(0.905475)
    assert original[2].state_dict() == resumed[2].state_dict()
    assert torch.equal(original[0], resumed[0])


@pytest.mark.parametrize("hold_epochs", [-1, 100, True, 12.5])
def test_invalid_hold_epochs(hold_epochs):
    value = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([value], lr=2e-4)
    with pytest.raises(ValueError, match="hold_epochs"):
        trainer.build_training_scheduler(
            optimizer, {"scheduler": "cosine", "hold_epochs": hold_epochs}
        )
