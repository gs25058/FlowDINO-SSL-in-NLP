"""Teacher target shaping on the word head: entropy-targeted temperature, prototype mask,
Sinkhorn-Knopp. One seed (101) paired with the late_schedule confirm runs; see
docs/experiments/target_shaping/OPTUNA_SPEC.md.

Every variant edits only loss config keys of the frozen C1 t30 / C2 t35 confirm configs.
Before any full run, both unchanged bases must reproduce their original confirm run
record for record over 60 steps under this source.
"""

import argparse
import copy
import os
import signal
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_vocab_proto as vproto  # noqa: E402
from scripts.run_coviso_optuna import Children, parallel_jobs  # noqa: E402
from src.provenance import prepare, read_json, read_records, verify_source, write_json  # noqa: E402
from src.train import load_config  # noqa: E402

LATE_SCHEDULE = "results/experiments/late_schedule_20261117"
BASES = {"C1": "confirm_C1_t30", "C2": "confirm_C2_t35"}
SEED = 101
LATE = (3500, 3750, 3999)
ENTROPY_TARGETS = (0.05, 0.1, 0.2, 0.4)
MASK = ["special", "subword", "punct", "stopword"]
LATE_TEMPERATURE_KEYS = ("teacher_temp_late_ratio", "teacher_temp_late_start_frac", "teacher_temp_late_frac")


def variants():
    out = {f"ent{t}": {"teacher_entropy_target": t, "teacher_entropy_lr": 0.05, "teacher_entropy_ema": 0.9}
           for t in ENTROPY_TARGETS}
    out["mask"] = {"teacher_prototype_mask": MASK}
    out["sinkhorn"] = {"sinkhorn_iterations": 3, "sinkhorn_queue": 2048}
    return out


def variant_config(base, name, change):
    cfg = copy.deepcopy(base)
    cfg.pop("experiment", None)
    if "teacher_entropy_target" in change:
        # The controller replaces the warmup ramp and the late relaxation; teacher freeze stays.
        for key in LATE_TEMPERATURE_KEYS:
            cfg["loss"].pop(key, None)
    cfg["loss"].update(change)
    return cfg


def base_config(data_root, condition):
    cfg = load_config(Path(data_root) / LATE_SCHEDULE / "configs" / f"{BASES[condition]}_s{SEED}.yaml")
    cfg.pop("experiment", None)
    return cfg


def check_reproduction(campaign, data_root, condition, record):
    """Shared keys of every 60-step record must equal the original confirm run exactly."""
    original = Path(data_root) / LATE_SCHEDULE / "results/logs" / vproto.run_name(
        Path(LATE_SCHEDULE), BASES[condition], SEED)
    mine = campaign / "results/logs" / record["run_name"]
    for name in ("components.jsonl", "evaluations.jsonl"):
        reference = {r["loop_step"]: r for r in read_records(original / name)}
        rows = [r for r in read_records(mine / name) if r["loop_step"] < 59]
        if not rows:
            raise RuntimeError(f"no records to compare in {name}")
        for row in rows:
            ref = reference[row["loop_step"]]
            shared = [k for k in row if k in ref]
            if any(row[k] != ref[k] for k in shared):
                raise RuntimeError(f"{condition} base does not reproduce {original.name}: {name} step {row['loop_step']}")
    return {"reference": str(original), "compared_files": ["components.jsonl", "evaluations.jsonl"]}


def late_window(campaign, run_name):
    log = campaign / "results/logs" / run_name
    evals = {r["loop_step"]: r for r in read_records(log / "evaluations.jsonl")}
    comps = [r for r in read_records(log / "components.jsonl") if r["loop_step"] >= 3000]

    def mean(key):
        values = [r[key] for r in comps if key in r]
        return statistics.mean(values) if values else None

    return {
        "late_dev": statistics.mean(evals[s]["sts_b_dev"] for s in LATE),
        "best_dev": max(r["sts_b_dev"] for r in evals.values()),
        "late_batch_KL": mean("batch_KL"),
        "late_H_pt_norm": mean("H_pt_norm"),
        "late_H_pt_norm_eff": mean("H_pt_norm_eff"),
        "late_teacher_temp": mean("teacher_temp"),
    }


def run(campaign, manifest):
    verify_source(campaign, manifest)
    data_root = manifest["data_root"]
    env = dict(os.environ, PYTHONPATH=str(campaign / "source"), PYTHONDONTWRITEBYTECODE="1")
    children = Children(campaign, env)
    signal.signal(signal.SIGTERM, children.stop)
    signal.signal(signal.SIGINT, children.stop)
    bases = {c: base_config(data_root, c) for c in BASES}

    write_json(campaign / "state.json", {"stage": "reproduction", "updated_unix": time.time()})
    reproduction = {}

    def smoke(gpu, condition):
        record = vproto.train(campaign, manifest, children, gpu, bases[condition], f"ts_{condition}_base", SEED,
                              smoke=True)
        reproduction[condition] = check_reproduction(campaign, data_root, condition, record)

    parallel_jobs(list(BASES), manifest["gpus"], children, smoke, lambda *_: None)
    write_json(campaign / "reproduction.json", reproduction)

    write_json(campaign / "state.json", {"stage": "train", "updated_unix": time.time()})
    jobs = [(c, v) for v in variants() for c in BASES]
    results = read_json(campaign / "results.json") if (campaign / "results.json").exists() else {}

    def train(gpu, job):
        condition, name = job
        cfg = variant_config(bases[condition], name, variants()[name])
        label = f"ts_{condition}_{name}"
        record = vproto.train(campaign, manifest, children, gpu, cfg, label, SEED)
        out = campaign / "results/analysis" / f"{label}_last.json"
        if not out.exists():
            children.run(gpu, f"eval_{label}", [sys.executable, "scripts/eval_sts7.py", "--runs", record["run_name"],
                                                "--which", "last", "--device", "cuda", "--tf32", "--out", str(out)])
        sts7 = read_json(out)["runs"][record["run_name"]]["avg_7task"]
        return {"run_name": record["run_name"], "condition": condition, "variant": name,
                "change": variants()[name], "sts7_last": sts7, **late_window(campaign, record["run_name"])}

    def store(job, row):
        results[f"{job[0]}_{job[1]}"] = row
        write_json(campaign / "results.json", results)

    parallel_jobs([j for j in jobs if f"{j[0]}_{j[1]}" not in results], manifest["gpus"], children, train, store)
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
    manifest = prepare(campaign, ROOT, ["auto"] * args.slots, ROOT / "docs/experiments/target_shaping/report.md",
                       experiment_dir="target_shaping")
    manifest.update(protocol="target_shaping", data_root=str(data_root), launch_argv=sys.argv)
    write_json(campaign / "source_manifest.json", manifest)
    os.execv(sys.executable, [sys.executable, str(campaign / "source/scripts/run_target_shaping.py"),
                              "--campaign", str(campaign), "--execute"])


if __name__ == "__main__":
    main()
