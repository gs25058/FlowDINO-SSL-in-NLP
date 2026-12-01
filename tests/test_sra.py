"""Self-recoverable augmentation: eligibility, counts, exact change rate, selection rules, RNG isolation."""

import pytest
import torch
from transformers import AutoTokenizer

from src.augment import FlowNoiseAug
from src.sra import SelfRecoverableAug, settings


@pytest.fixture(scope="module")
def sra():
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    return SelfRecoverableAug({"enabled": True, "augmenter": "external"}, tok, "cpu", 101)


def batch(sra, sentences):
    enc = sra.tokenizer(sentences, padding=True, return_special_tokens_mask=True, return_tensors="pt")
    special = enc["special_tokens_mask"].bool() | ~enc["attention_mask"].bool()
    return enc["input_ids"], enc["attention_mask"], special


def test_settings_defaults_and_validation():
    assert settings({})["enabled"] is False and settings({})["rho"] == 0.15
    for bad in ({"select": "best"}, {"augmenter": "teacher"}, {"rho": 0.9}, {"typo": 1}):
        with pytest.raises(ValueError):
            settings(bad)


def test_eligible_excludes_specials_padding_and_wordpiece_parts(sra):
    ids, attention, special = batch(sra, ["the embeddings are great", "a cat"])
    words = sra.tokenizer.convert_ids_to_tokens(ids[0].tolist())
    eligible = sra.eligible(ids, special)[0]
    # "embeddings" → em ##bed ##ding ##s: every piece and the head before a piece are excluded.
    for token, ok in zip(words, eligible.tolist()):
        if token in ("[CLS]", "[SEP]", "[PAD]") or token.startswith("##") or token == "em":
            assert not ok, token
    assert [w for w, ok in zip(words, eligible.tolist()) if ok] == ["the", "are", "great"]
    assert not sra.eligible(ids, special)[1][attention[1] == 0].any()


def test_counts_follow_the_specification(sra):
    assert sra.counts(2) == (0, 0)
    assert sra.counts(3) == (1, 2)
    assert sra.counts(20) == (3, 6)
    assert sra.counts(5) == (1, 2)


@pytest.mark.parametrize("rule", ["recoverable", "random", "surprising"])
def test_change_rate_is_exact_and_fills_are_valid(sra, rule):
    ids, attention, special = batch(sra, ["a man is playing a guitar on the stage tonight",
                                          "the stock market fell sharply after the news broke today",
                                          "hi there"])
    views, stats = sra.augment(None, ids, attention, special, 2, select=rule)
    eligible = sra.eligible(ids, special)
    for v, out in enumerate(views):
        for row in range(ids.shape[0]):
            n_e = int(eligible[row].sum())
            changed = (out[row] != ids[row])
            assert int(changed.sum()) == sra.counts(n_e)[0]
            assert not (changed & ~eligible[row]).any()
            new = out[row][changed]
            assert not sra.banned[new].any()
    expected = 2 * sum(sra.counts(int(eligible[row].sum()))[0] for row in range(ids.shape[0]))
    assert stats["n_changed"] == expected == 8  # 10 eligible words → 2 per sentence; "hi there" (2) → 0
    summary = sra.summarize(stats)
    assert summary["sra_change_rate"] == pytest.approx(stats["n_changed"] / stats["n_eligible"])


def test_recoverable_picks_lower_surprisal_than_surprising(sra):
    sentences = ["the quick brown fox jumps over the lazy dog near the river bank"] * 4
    ids, attention, special = batch(sra, sentences)
    _, low = sra.augment(None, ids, attention, special, 1, select="recoverable",
                         cpu_gen=torch.Generator().manual_seed(0), dev_gen=torch.Generator().manual_seed(0))
    _, high = sra.augment(None, ids, attention, special, 1, select="surprising",
                          cpu_gen=torch.Generator().manual_seed(0), dev_gen=torch.Generator().manual_seed(0))
    assert low["s_cand"] == high["s_cand"]  # same candidates under the same generator
    assert sum(low["s_sel"]) < sum(high["s_sel"])


def test_sra_does_not_touch_the_global_rng(sra):
    ids, attention, special = batch(sra, ["a man is playing a guitar on the stage tonight"])
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    sra.augment(None, ids, attention, special, 3)
    assert torch.equal(torch.rand(3), expected)


def test_flow_noise_student_tokens_keep_draws_and_default_path():
    aug = FlowNoiseAug(torch.zeros(4), torch.ones(4), num_student_views=2, t_lo=0.2, t_start=0.3, t_max=0.6,
                       warmup_steps=10)
    base = torch.randn(2, 5, 4)
    other = [torch.randn(2, 5, 4) for _ in range(2)]
    special = torch.zeros(2, 5, dtype=torch.bool)
    special[:, 0] = True
    torch.manual_seed(1)
    plain = aug(base, special, 3)
    torch.manual_seed(1)
    plain_again = aug(base, special, 3)
    assert all(torch.equal(a, b) for a, b in zip(plain.student_embeds, plain_again.student_embeds))
    torch.manual_seed(1)
    swapped = aug(base, special, 3, student_tokens=other)
    for v in range(2):
        t = swapped.t[v].view(2, 1, 1)
        assert torch.equal(swapped.t[v], plain.t[v])  # same draws
        # Undo the shared noise: plain − (1−t)·base == swapped − (1−t)·other on non-special positions.
        lhs = plain.student_embeds[v] - (1 - t) * base
        rhs = swapped.student_embeds[v] - (1 - t) * other[v]
        assert torch.allclose(lhs[:, 1:], rhs[:, 1:], atol=1e-6)
        assert torch.equal(swapped.student_embeds[v][:, 0], other[v][:, 0])
