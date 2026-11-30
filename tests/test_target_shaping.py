"""Teacher target shaping: entropy controller, prototype mask, Sinkhorn-Knopp."""

import math

import pytest
import torch
from torch.nn import functional as F

from src.loss import DINOLoss, DINOObjective, TeacherEntropyController, sinkhorn_targets

BASE = {"center_momentum": 0.9, "cov_ema_momentum": 0.9, "cov_iso_mean_lambda": 0.5,
        "cov_iso_cov_lambda": 1.0, "cov_iso_start_step": 0, "student_temp": 1.0,
        "warmup_teacher_temp": 0.5}


def normalized_entropy(p, k):
    return (-(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean() / math.log(k)).item()


def test_defaults_add_no_state_and_keep_the_plain_target():
    obj = DINOObjective(BASE, 8, 40)
    assert list(obj.dino.state_dict()) == ["center"]
    assert obj.dino.entropy_controller is None and obj.dino.target_mask is None
    torch.manual_seed(0)
    t, s = torch.randn(4, 40), [torch.randn(4, 40)]
    loss, _ = obj.dino(t, s, 0.3, 1.0, update_center=False)
    p_t = F.softmax(t / 0.3, dim=-1)
    assert torch.equal(loss, -(p_t * F.log_softmax(s[0], dim=-1)).sum(-1).mean())


def test_mask_gives_zero_target_and_normalizes_entropy_over_allowed():
    dino = DINOLoss(10, 0.9)
    allowed = torch.tensor([True] * 6 + [False] * 4)
    dino.set_target_mask(allowed)
    t = torch.zeros(3, 10)
    t[:, 8] = 50.0  # a masked prototype that would dominate
    _, diag = dino(t, [torch.zeros(3, 10)], 1.0, 1.0)
    p_t = dino._targets(t, 1.0)
    assert torch.all(p_t[:, ~allowed] == 0)
    assert torch.allclose(p_t.sum(-1), torch.ones(3))
    assert diag["H_pt_norm_eff"].item() == pytest.approx(1.0, abs=1e-6)  # uniform over the 6 allowed
    with pytest.raises(ValueError):
        dino.set_target_mask(torch.zeros(10, dtype=torch.bool))


@pytest.mark.parametrize("target", [0.05, 0.2, 0.4])
def test_entropy_controller_converges_to_target(target):
    torch.manual_seed(1)
    controller = TeacherEntropyController(target, lr=0.2, ema=0.5, initial_temp=0.05,
                                          min_temp=1e-3, max_temp=100.0)
    dino = DINOLoss(200, 0.0, controller)
    logits = torch.randn(32, 200) * 4
    for _ in range(400):
        dino(logits, [torch.zeros(32, 200)], controller.temperature, 1.0, update_center=False)
        dino.entropy_controller.update(
            normalized_entropy(F.softmax(logits / controller.temperature, -1), 200))
    p = F.softmax(logits / controller.temperature, dim=-1)
    assert normalized_entropy(p, 200) == pytest.approx(target, abs=0.01)


def test_entropy_controller_direction_and_clamp():
    sharp = TeacherEntropyController(0.3, 0.1, 0.0, 0.5, 0.01, 0.6)
    sharp.update(0.01)  # too sharp → hotter
    assert sharp.temperature > 0.5
    for _ in range(100):
        sharp.update(0.0)
    assert sharp.temperature == pytest.approx(0.6)  # clamped at max
    soft = TeacherEntropyController(0.3, 0.1, 0.0, 0.5, 0.01, 10.0)
    soft.update(0.9)  # too soft → colder
    assert soft.temperature < 0.5
    with pytest.raises(ValueError):
        TeacherEntropyController(1.5, 0.1, 0.9, 0.5, 0.01, 10.0)


def test_controller_state_is_checkpointed_and_updates_once_per_step():
    cfg = {**BASE, "teacher_entropy_target": 0.2, "teacher_entropy_lr": 0.1, "teacher_entropy_ema": 0.0}
    obj = DINOObjective(cfg, 8, 40)
    assert {"entropy_controller.log_temp", "entropy_controller.entropy_ema"} <= set(obj.dino.state_dict())
    before = obj.dino.entropy_controller.temperature
    obj.dino(torch.randn(4, 40) * 5, [torch.randn(4, 40)], before, 1.0, update_center=False)
    assert obj.dino.entropy_controller.temperature == before  # no update without the step update
    obj.dino(torch.randn(4, 40) * 5, [torch.randn(4, 40)], before, 1.0)
    assert obj.dino.entropy_controller.temperature != before


@pytest.mark.parametrize("extra", [{"teacher_temp_late_ratio": 0.9}, {"sinkhorn_iterations": 3}])
def test_controller_rejects_competing_temperature_mechanisms(extra):
    with pytest.raises(ValueError):
        DINOObjective({**BASE, "teacher_entropy_target": 0.2, **extra}, 8, 40)


def test_sinkhorn_balances_prototypes():
    torch.manual_seed(2)
    q = sinkhorn_targets(torch.randn(64, 16) * 3, 50)
    assert torch.allclose(q.sum(-1), torch.ones(64), atol=1e-5)
    assert torch.allclose(q.sum(0), torch.full((16,), 64 / 16), rtol=1e-2)


def test_sinkhorn_survives_very_sharp_logits():
    torch.manual_seed(3)
    q = sinkhorn_targets(torch.randn(64, 16) * 300, 3)  # exp would underflow whole columns
    assert torch.isfinite(q).all() and (q.sum(0) > 0).all()
    assert torch.allclose(q.sum(-1), torch.ones(64), atol=1e-5)


def test_sinkhorn_queue_is_fifo_and_targets_respect_the_mask():
    dino = DINOLoss(6, 0.9, sinkhorn_iterations=3, sinkhorn_queue=5)
    allowed = torch.tensor([True, True, True, False, True, True])
    dino.set_target_mask(allowed)
    active = []
    for step in range(4):
        t = torch.randn(2, 6) + step
        _, diag = dino(t, [torch.zeros(2, 6)], 0.5, 1.0)
        active.append(diag["sinkhorn_active"].item())
        p_t = dino._targets(t, 0.5)
        assert torch.all(p_t[:, 3] == 0) and torch.allclose(p_t.sum(-1), torch.ones(2), atol=1e-5)
    # Centered targets until the 5-row queue is full (after step 2), then Sinkhorn.
    assert active == [0.0, 0.0, 0.0, 1.0] and dino.queue_filled == 5
    assert "queue" not in dino.state_dict()


def test_sinkhorn_queue_keeps_newest_rows_last():
    dino = DINOLoss(6, 0.9, sinkhorn_iterations=3, sinkhorn_queue=5)
    for step in range(3):
        dino(torch.full((2, 6), float(step)), [torch.zeros(2, 6)], 0.5, 1.0)
    assert dino.queue[:, 0].tolist() == [0.0, 1.0, 1.0, 2.0, 2.0]


def test_prototype_mask_categories_on_bert_vocab():
    from transformers import AutoTokenizer
    from src.vocab_proto import prototype_mask

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    allowed, info = prototype_mask(tok, ["special", "subword", "punct", "stopword"])
    ids = dict(zip(["dog", "the", "##ing", ",", "[CLS]", "[unused5]", "guitar", "2010"],
                   tok.convert_tokens_to_ids(["dog", "the", "##ing", ",", "[CLS]", "[unused5]", "guitar", "2010"])))
    assert allowed[ids["dog"]] and allowed[ids["guitar"]] and allowed[ids["2010"]]
    for word in ("the", "##ing", ",", "[CLS]", "[unused5]"):
        assert not allowed[ids[word]], word
    assert info["total"] == 30522 and info["allowed"] == int(allowed.sum())
    with pytest.raises(ValueError):
        prototype_mask(tok, ["nouns"])
