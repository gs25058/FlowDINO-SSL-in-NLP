"""v2 campaign logic with fake training: lockstep budgets, U paired to R, A tuned alone,
late-dev selection frozen before confirmation and test, sharpening switch encoding, verdicts."""

import json
import threading

import pytest
import yaml

from scripts import run_context_word_v2 as v2
from src.provenance import write_json


class FakeChildren:
    def __init__(self):
        self.stopping = threading.Event()

    def stop(self):
        self.stopping.set()


@pytest.fixture
def base():
    return yaml.safe_load(open("configs/context_word_v2/base.yaml"))


def test_configure_matches_v1_parameterization_and_encodes_the_switch(base):
    anchor = v2.anchors(base)
    r = v2.configure(base, anchor["R"][0], "R")
    assert r["context_target"] == {"mode": "real", "alpha": 0.25}
    assert r["intervention"] == {"kind": "sharpen_off", "from_step": 1000}
    a_never = v2.configure(base, anchor["A"][1], "A")
    assert "intervention" not in a_never and a_never["context_target"] == {"mode": "none", "alpha": 0.0}
    # Multipliers of 1 and the base ratio reproduce v1's arithmetic exactly (same expression order).
    ratio = base["loss"]["teacher_temp"] / base["loss"]["student_temp"]
    assert a_never["loss"]["teacher_temp"] == base["loss"]["student_temp"] * ratio
    u = v2.configure(base, anchor["R"][0], "U")
    for key in ("train", "loss", "augment", "data", "model", "intervention"):
        assert r[key] == u[key]
    with pytest.raises(ValueError):
        v2.configure(base, {**anchor["R"][0], "sharpen_off_step": 1100}, "R")
    with pytest.raises(ValueError):
        v2.configure(base, {**anchor["R"][0], "context_alpha": 0.9}, "R")


def test_campaign_logic_selection_by_late_dev_frozen_before_confirmation(tmp_path, monkeypatch, base):
    campaign = tmp_path / "cwv2"
    (campaign / "results/analysis").mkdir(parents=True)
    write_json(campaign / "source_manifest.json", {"report": str(tmp_path / "report.md"), "gpus": ["a", "b"]})
    write_json(campaign / "state.json", {"stage": "prepared"})
    monkeypatch.setattr(v2, "ROUNDS", 6)
    calls, lock = [], threading.Lock()

    def fake_train(campaign_, manifest, children, gpu, base_, params, arm, label, seed, smoke=False):
        cfg = v2.configure(base_, params, arm)
        if label == "confirm":
            sel = json.loads((campaign_ / "selection.json").read_text())
            assert sel["test_scores_seen"] is False
            assert params == (sel["A_params"] if arm == "A" else sel["R_params"])
        n = int(label[1:]) if label.startswith("r") else 0
        with lock:
            calls.append((label, arm, seed, params))
        # R's late dev rises with alpha and with an early switch; best is high regardless (early peak).
        late = 0.74 + (0.1 * params.get("context_alpha", 0) if arm == "R" else 0) + (
            0.01 if "intervention" in cfg else 0) + 0.001 * n
        return {"run_name": f"{label}_{arm}_s{seed}", "arm": arm, "label": label, "seed": seed, "params": params,
                "best": 0.78, "best_step": 500, "last": late, "late": late, "at1000": 0.75,
                "backbone": f"b{seed}", "student": f"s{seed}", "first_views": {"v": seed}, "order": f"o{seed}"}

    monkeypatch.setattr(v2, "train", fake_train)
    monkeypatch.setattr(v2, "port_check", lambda *a, **k: None)
    records = []
    manifest = {"gpus": ["a", "b"]}
    rounds = v2.search(campaign, manifest, FakeChildren(), base, records)
    assert len(rounds) == 6 and len([c for c in calls if c[0].startswith("r")]) == 18
    for r in rounds:  # U always uses R's parameters; A has no alpha
        assert r["runs"]["U"]["params"] == r["runs"]["R"]["params"]
        assert "context_alpha" not in r["params"]["A"]
    assert rounds[0]["params"]["R"]["context_alpha"] == 0.25 and rounds[1]["params"]["R"]["context_alpha"] == 0.10
    assert rounds[1]["params"]["A"]["sharpen_off_step"] == v2.NEVER
    final = v2.confirm(campaign, manifest, FakeChildren(), base, records, rounds)
    sel = json.loads((campaign / "selection.json").read_text())
    best_r = max(rounds, key=lambda r: (r["runs"]["R"]["late"], -r["round"]))
    assert sel["R_round"] == best_r["round"] and sel["primary_test_checkpoint"] == "last"
    assert sorted({c[2] for c in calls if c[0] == "confirm"}) == [43, 44]
    assert all(set(final[a]) == {"42", "43", "44"} for a in v2.ARMS)
    # Fake test scores → verdicts.
    for arm, value in (("R", 0.70), ("U", 0.69), ("A", 0.70)):
        for s in v2.FINAL_SEEDS:
            for w in ("last", "best"):
                write_json(campaign / "results/analysis" / f"{arm}_s{s}_{w}.json",
                           {"runs": {"x": {"avg_7task": value + 0.0001 * s}},
                            "experiment": {"arm": arm, "seed": s, "which": w}})
    write_json(campaign / "state.json", {"stage": "complete"})
    v2.render(campaign)
    text = (campaign / "report.md").read_text()
    assert "H1 R − U (실제 문맥의 내용 효과): 성립" in text
    assert "H2 R − A (각자 튜닝된 문맥 없음 대비): 기각" in text
    assert "H3" in text


def test_guard_cap_defaults_to_two_and_is_raised_only_by_the_explicit_variable(monkeypatch):
    import importlib

    from scripts import gpu_guard
    monkeypatch.delenv("FLOWDINO_MAX_GPU_PROCESSES", raising=False)
    assert importlib.reload(gpu_guard).MAX_PROCESSES == 2
    gpus = {str(i): {"uuid": f"u{i}", "util": 0, "free": 48000} for i in range(4)}
    mine = [{"uuid": "u0", "pid": 1, "owner": "me"}, {"uuid": "u1", "pid": 2, "owner": "me"}]
    assert "limit (2)" in gpu_guard.admission_reason("2", gpus, mine, [], "me")
    monkeypatch.setenv("FLOWDINO_MAX_GPU_PROCESSES", "6")
    guard = importlib.reload(gpu_guard)
    assert guard.admission_reason("2", gpus, mine, [], "me") is None
    blocked = mine + [{"uuid": "u3", "pid": 3, "owner": "gs25049"}]
    assert "blocked owner" in guard.admission_reason("3", gpus, blocked, [], "me")
    assert "already has a process" in guard.admission_reason("1", gpus, mine, [], "me")
    monkeypatch.delenv("FLOWDINO_MAX_GPU_PROCESSES")
    importlib.reload(gpu_guard)


@pytest.mark.parametrize("diffs,fresh,expected", [
    ([0.01, 0.01, -0.001], [0.01, -0.001], "판정불가"),  # a fresh seed is not positive
    ([0.01, 0.01, 0.002], [0.01, 0.002], "성립"),
    ([-0.01, -0.01, 0.002], [-0.01, 0.002], "기각"),
])
def test_verdict_requires_both_fresh_seeds_for_success(diffs, fresh, expected):
    assert v2.verdict(diffs, fresh) == expected
