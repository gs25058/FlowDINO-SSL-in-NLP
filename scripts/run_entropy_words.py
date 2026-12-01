"""Entropy-targeted teacher temperature (effective words W*) with the subword-only mask, on the
C2 t35 base, seed 101, full 4000-step runs; see docs/experiments/entropy_words/OPTUNA_SPEC.md.

Each step the teacher temperature is the bisection solution of batch-mean target entropy
= ln W* (log-EMA smoothed, τ_t ≤ τ_s), replacing the warmup ramp and the late relaxation.
The teacher freeze (19%) is kept or removed per condition. A 60-step reproduction of the
unchanged C2 seed-101 base gates the campaign.
"""

import argparse
import copy
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_vocab_proto as vproto  # noqa: E402
from scripts.run_coviso_optuna import Children, parallel_jobs  # noqa: E402
from scripts.run_sinkhorn_prior import HUB_WINDOW, base_config, compare_logs, original_log  # noqa: E402
from scripts.run_target_shaping import LATE_SCHEDULE, LATE_TEMPERATURE_KEYS, late_window  # noqa: E402
from src.provenance import prepare, read_json, read_records, verify_source, write_json  # noqa: E402

CONDITION, SEED = "C2", 101
CONDITIONS = {
    "ew2_freeze": (2.0, True), "ew2_nofreeze": (2.0, False),
    "ew4_freeze": (4.0, True), "ew4_nofreeze": (4.0, False),
    "ew8_freeze": (8.0, True), "ew8_nofreeze": (8.0, False),
    "ew16_nofreeze": (16.0, False),
}


def condition_config(base, words, freeze):
    cfg = copy.deepcopy(base)
    loss = cfg["loss"]
    loss["hub_window"] = HUB_WINDOW
    loss["teacher_prototype_mask"] = ["subword"]
    for key in LATE_TEMPERATURE_KEYS:
        loss.pop(key, None)
    loss["teacher_entropy_words"] = words
    loss["teacher_entropy_beta"] = 0.9
    loss["teacher_entropy_warmup_steps"] = 50
    if not freeze:
        cfg["train"].pop("teacher_freeze_frac", None)
    return cfg


def run(campaign, manifest):
    verify_source(campaign, manifest)
    data_root = manifest["data_root"]
    env = dict(os.environ, PYTHONPATH=str(campaign / "source"), PYTHONDONTWRITEBYTECODE="1")
    children = Children(campaign, env)
    signal.signal(signal.SIGTERM, children.stop)
    signal.signal(signal.SIGINT, children.stop)
    base = base_config(data_root, CONDITION, SEED)

    write_json(campaign / "state.json", {"stage": "reproduction", "updated_unix": time.time()})
    cfg = copy.deepcopy(base)
    cfg["loss"]["hub_window"] = HUB_WINDOW
    record = vproto.train(campaign, manifest, children, manifest["gpus"][0], cfg, f"ew_{CONDITION}_gate", SEED, smoke=True)
    mismatch = compare_logs(original_log(data_root, CONDITION, SEED), campaign / "results/logs" / record["run_name"], below=59)
    if mismatch:
        raise RuntimeError(f"{CONDITION} seed-{SEED} base does not reproduce its confirm run: {mismatch}")
    write_json(campaign / "reproduction.json", {f"{CONDITION}_gate_60": "identical"})

    write_json(campaign / "state.json", {"stage": "train", "updated_unix": time.time()})
    results = read_json(campaign / "results.json") if (campaign / "results.json").exists() else {}

    def train(gpu, name):
        words, freeze = CONDITIONS[name]
        label = f"ew_{CONDITION}_{name}"
        record = vproto.train(campaign, manifest, children, gpu, condition_config(base, words, freeze), label, SEED)
        out = campaign / "results/analysis" / f"{label}_s{SEED}_last.json"
        if not out.exists():
            children.run(gpu, f"eval_{label}_s{SEED}", [sys.executable, "scripts/eval_sts7.py", "--runs",
                                                         record["run_name"], "--which", "last", "--device", "cuda",
                                                         "--tf32", "--out", str(out)])
        comps = [r for r in read_records(campaign / "results/logs" / record["run_name"] / "components.jsonl")
                 if r["loop_step"] >= 3000]

        def mean(key):
            values = [r[key] for r in comps if key in r]
            return sum(values) / len(values) if values else None

        return {"run_name": record["run_name"], "variant": name, "words_target": words, "teacher_freeze": freeze,
                "sts7_last": read_json(out)["runs"][record["run_name"]]["avg_7task"],
                "late_hub_top20_share": mean("hub_top20_share"), "late_effective_words": mean("effective_words"),
                **late_window(campaign, record["run_name"])}

    def store(name, row):
        results[name] = row
        write_json(campaign / "results.json", results)

    parallel_jobs([n for n in CONDITIONS if n not in results], manifest["gpus"], children, train, store)
    write_json(campaign / "state.json", {"stage": "complete", "updated_unix": time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.execute:
        run(campaign, read_json(campaign / "source_manifest.json"))
        return
    data_root = (ROOT / "data").resolve().parent
    if read_json(data_root / LATE_SCHEDULE / "state.json")["stage"] != "complete":
        raise RuntimeError("late_schedule must be complete")
    manifest = prepare(campaign, ROOT, ["auto"] * args.slots, ROOT / "docs/experiments/entropy_words/report.md",
                       experiment_dir="entropy_words")
    manifest.update(protocol="entropy_words", data_root=str(data_root), launch_argv=sys.argv)
    write_json(campaign / "source_manifest.json", manifest)
    os.execv(sys.executable, [sys.executable, str(campaign / "source/scripts/run_entropy_words.py"),
                              "--campaign", str(campaign), "--execute"])


if __name__ == "__main__":
    main()
