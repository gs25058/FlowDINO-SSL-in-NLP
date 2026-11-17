"""Numerical target-mixture, centering, teacher-detach and context exclusion checks."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from src.context_word import ContextWordTarget, context_ids
from src.loss import DINOLoss


def test_probability_mixture_gradient_and_previous_center():
    solo = torch.tensor([[2., -1., 0.], [0., 2., 1.]], requires_grad=True)
    ctx = torch.tensor([[-1., 3., 1.], [2., -1., 0.]], requires_grad=True)
    student = torch.tensor([[1., 0., 2.], [0., 1., -1.]], requires_grad=True)
    loss = DINOLoss(3, 0.8)
    loss.center.copy_(torch.tensor([0.2, -0.1, 0.3]))
    previous = loss.center.clone()
    rng = torch.random.get_rng_state().clone()
    actual, diag = loss(solo, [student], 0.7, 1.2, context_logits=ctx, context_alpha=0.25)
    target = 0.75 * F.softmax((solo.detach()-previous)/0.7, -1) + 0.25 * F.softmax((ctx.detach()-previous)/0.7, -1)
    expected = -(target * F.log_softmax(student/1.2, -1)).sum(-1).mean()
    expected_grad = (F.softmax(student.detach()/1.2, -1)-target)/1.2/len(student)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    torch.testing.assert_close(student.grad, expected_grad)
    assert solo.grad is None and ctx.grad is None
    torch.testing.assert_close(loss.center, 0.8*previous+0.2*(0.75*solo.detach()+0.25*ctx.detach()).mean(0))
    torch.testing.assert_close(diag['H_pt'], -(target*target.clamp_min(1e-12).log()).sum(-1).mean())
    assert torch.equal(rng, torch.random.get_rng_state())


def test_zero_alpha_is_bit_identical_to_frozen_c2_loss():
    # The frozen vocab_proto C2 source (main checkout results, reached through the data symlink).
    root = (Path(__file__).resolve().parents[1] / 'data').resolve().parent
    old_path = root / 'results/experiments/vocab_proto_20261116/source/src/loss.py'
    spec = importlib.util.spec_from_file_location('legacy_word_loss', old_path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    a, b = DINOLoss(7, 0.93), old.DINOLoss(7, 0.93)
    torch.manual_seed(8)
    for _ in range(3):
        teacher = torch.randn(4, 7)
        students = [torch.randn(4, 7, requires_grad=True) for _ in range(3)]
        x, dx = a(teacher, students, 0.7, 1.1)
        y, dy = b(teacher, students, 0.7, 1.1)
        assert torch.equal(x, y) and torch.equal(a.center, b.center)
        assert dx.keys() == dy.keys() and all(torch.equal(dx[k], dy[k]) for k in dx)
        gx = torch.autograd.grad(x, students, retain_graph=True)
        gy = torch.autograd.grad(y, students)
        assert all(torch.equal(i, j) for i, j in zip(gx, gy))


def test_context_only_excludes_center_and_matches_control_lengths():
    row = dict(center_ids=[99, 98], left_ids=[1, 2], right_ids=[3],
               unrelated_left_ids=[4, 5], unrelated_right_ids=[6])
    real = context_ids(row, 'real', 101, 102)
    unrelated = context_ids(row, 'unrelated', 101, 102)
    assert real == [101, 1, 2, 3, 102]
    assert unrelated == [101, 4, 5, 6, 102]
    assert len(real) == len(unrelated) and not set(row['center_ids']) & set(real+unrelated)


@pytest.mark.parametrize('alpha', [-0.01, 1.01, float('nan')])
def test_invalid_mixture_rejected(alpha):
    with pytest.raises(ValueError):
        DINOLoss(3, 0.9)(torch.zeros(2, 3), [torch.zeros(2, 3)], 1., 1., context_alpha=alpha)


def test_missing_context_cannot_silently_use_solo_target():
    with pytest.raises(ValueError):
        DINOLoss(3, 0.9)(torch.zeros(2, 3), [torch.zeros(2, 3)], 1., 1., context_alpha=0.2)


