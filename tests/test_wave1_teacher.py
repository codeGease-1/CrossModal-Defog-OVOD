import torch
from torch import nn

from pphd.engine.trainer import StudentDistillationTrainer
from pphd.paired_veil import PairedVeil


def test_zero_only_affects_the_frozen_teacher():
    class Teacher(nn.Module):
        def forward(self, rgb, guide, return_features):
            self.seen = guide
            return rgb + guide, {}

    class Student(nn.Conv2d):
        def forward(self, rgb, return_features):
            return super().forward(rgb), {}

    class Loss(nn.Module):
        def forward(self, pred, target, guidance, **kwargs):
            self.seen = guidance
            return {"total": (pred - kwargs["privileged_output"]).square().mean()}

    for flags, expected in (({}, 1), ({"zero_teacher_veil": True}, 0)):
        net, teacher, criterion = Student(3, 3, 1), Teacher(), Loss()
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        step = StudentDistillationTrainer(net, criterion, PairedVeil(1), {"privileged": teacher},
                                          opt, dict(use_h_guidance=True, **flags), torch.device("cpu"))
        x = torch.ones(2, 3, 16, 16)
        step.train_step(dict(input=x, target=torch.zeros_like(x), clear_identity=[False, False]))
        assert (teacher.seen == expected).all() and (criterion.seen == 1).all()
        assert torch.isfinite(net.weight.grad).all()
