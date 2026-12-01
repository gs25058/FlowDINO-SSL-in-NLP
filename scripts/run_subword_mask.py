"""Subword-only prototype mask ablation on the word head: C1 t30 / C2 t35, seeds 101–103.

Base and the full mask (special, subword, punct, stopword, number) come from the paired
sinkhorn_prior_20261201 campaign (same code path and seeds); this campaign adds only the
subword-only mask. See docs/experiments/subword_mask/OPTUNA_SPEC.md.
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
from scripts.run_sinkhorn_prior import HUB_WINDOW, SEEDS, base_config, compare_logs, original_log  # noqa: E402
from scripts.run_target_shaping import BASES, LATE_SCHEDULE, late_window  # noqa: E402
from src.provenance import prepare, read_json, read_records, verify_source, write_json  # noqa: E402

MASK = ["subword"]


def subword_config(base):
    cfg = copy.deepcopy(base)
    cfg["loss"]["hub_window"] = HUB_WINDOW
    cfg["loss"]["teacher_prototype_mask"] = list(MASK)
    return cfg


def run(campaign, manifest):
    verify_source(campaign, manifest)
    data_root = manifest["data_root"]
    env = dict(os.environ, PYTHONPATH=str(campaign / "source"), PYTHONDONTWRITEBYTECODE="1")
    children = Children(campaign, env)
    signal.signal(signal.SIGTERM, children.stop)
    signal.signal(signal.SIGINT, children.stop)
    bases = {(c, s): base_config(data_root, c, s) for c in BASES for s in SEEDS}

    write_json(campaign / "state.json", {"stage": "reproduction", "updated_unix": time.time()})
    reproduction = {}

    def gate(gpu, condition):
        cfg = copy.deepcopy(bases[(condition, 101)])
        cfg["loss"]["hub_window"] = HUB_WINDOW
        record = vproto.train(campaign, manifest, children, gpu, cfg, f"sw_{condition}_gate", 101, smoke=True)
        mismatch = compare_logs(original_log(data_root, condition, 101), campaign / "results/logs" / record["run_name"],
                                below=59)
        if mismatch:
            raise RuntimeError(f"{condition} seed-101 base does not reproduce its confirm run: {mismatch}")
        reproduction[f"{condition}_gate_60"] = "identical"

    parallel_jobs(list(BASES), manifest["gpus"], children, gate, lambda *_: None)
    write_json(campaign / "reproduction.json", reproduction)

    write_json(campaign / "state.json", {"stage": "train", "updated_unix": time.time()})
    results = read_json(campaign / "results.json") if (campaign / "results.json").exists() else {}
    jobs = [(c, s) for s in SEEDS for c in BASES]

    def train(gpu, job):
        condition, seed = job
        label = f"sw_{condition}_mask_subword"
        record = vproto.train(campaign, manifest, children, gpu, subword_config(bases[(condition, seed)]), label, seed)
        out = campaign / "results/analysis" / f"{label}_s{seed}_last.json"
        if not out.exists():
            children.run(gpu, f"eval_{label}_s{seed}", [sys.executable, "scripts/eval_sts7.py", "--runs",
                                                         record["run_name"], "--which", "last", "--device", "cuda",
                                                         "--tf32", "--out", str(out)])
        comps = [r for r in read_records(campaign / "results/logs" / record["run_name"] / "components.jsonl")
                 if r["loop_step"] >= 3000]
        hub = [r["hub_top20_share"] for r in comps if "hub_top20_share" in r]
        return {"run_name": record["run_name"], "condition": condition, "variant": "mask_subword", "seed": seed,
                "sts7_last": read_json(out)["runs"][record["run_name"]]["avg_7task"],
                "late_hub_top20_share": sum(hub) / len(hub) if hub else None,
                **late_window(campaign, record["run_name"])}

    def store(job, row):
        results[f"{job[0]}_mask_subword_s{job[1]}"] = row
        write_json(campaign / "results.json", results)

    parallel_jobs([j for j in jobs if f"{j[0]}_mask_subword_s{j[1]}" not in results], manifest["gpus"], children,
                  train, store)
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
    manifest = prepare(campaign, ROOT, ["auto"] * args.slots, ROOT / "docs/experiments/subword_mask/report.md",
                       experiment_dir="subword_mask")
    manifest.update(protocol="subword_mask", data_root=str(data_root), launch_argv=sys.argv)
    write_json(campaign / "source_manifest.json", manifest)
    os.execv(sys.executable, [sys.executable, str(campaign / "source/scripts/run_subword_mask.py"),
                              "--campaign", str(campaign), "--execute"])


if __name__ == "__main__":
    main()
