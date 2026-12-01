"""Self-recoverable augmentation (SRA) on the C1 word head; see docs/experiments/self_aug/OPTUNA_SPEC.md.

One campaign directory per phase (``--phase 0|1|2``):
- Phase 0: 300-step identity gate with SRA disabled (vs the original C1 t30 s101 confirm run),
  then the step-0 probe (augmenter MLM accuracy, rule statistics, examples, step time).
- Phase 1: S1 (recoverable + self, no flow noise) over ρ × τ_fill on seed 42 (the Phase B search seed),
  objective late dev; collapse guard within 500 steps.
- Phase 2: S1–S5 on seeds 101–103 with the Phase 1 (ρ, τ_fill); STS7 (raw and post-processed) on last
  and best. A0 reuses the late_schedule C1 t30 confirm runs (same harness and seeds).
"""

import argparse
import copy
import json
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
from scripts.run_sinkhorn_prior import compare_logs  # noqa: E402
from src.provenance import prepare, read_json, read_records, verify_source, write_json  # noqa: E402
from src.train import load_config  # noqa: E402

LATE_SCHEDULE = "results/experiments/late_schedule_20261117"
LATE = (3500, 3750, 3999)
GRID = [(rho, tau) for rho in (0.10, 0.15, 0.25) for tau in (0.7, 1.0)]
SEARCH_SEED, SEEDS = 42, (101, 102, 103)
EARLY_STOP = {"until_step": 500, "h_norm_max": 0.99, "batch_kl_min": 0.01}
ARMS = {
    "S1": {"select": "recoverable", "augmenter": "self", "with_flow_noise": False},
    "S2": {"select": "random", "augmenter": "self", "with_flow_noise": False},
    "S3": {"select": "recoverable", "augmenter": "external", "with_flow_noise": False},
    "S4": {"select": "surprising", "augmenter": "self", "with_flow_noise": False},
    "S5": {"select": "recoverable", "augmenter": "self", "with_flow_noise": True},
}


def c1_config(data_root, seed):
    name = f"search_C1_t30_s{seed}" if seed == SEARCH_SEED else f"confirm_C1_t30_s{seed}"
    cfg = load_config(Path(data_root) / LATE_SCHEDULE / "configs" / f"{name}.yaml")
    cfg.pop("experiment", None)
    return cfg


def with_sra(cfg, **sra):
    cfg = copy.deepcopy(cfg)
    cfg["sra"] = {"enabled": True, "topk": 20, **sra}
    return cfg


def late_dev(campaign, run_name):
    rows = {r["loop_step"]: r["sts_b_dev"] for r in read_records(campaign / "results/logs" / run_name / "evaluations.jsonl")}
    return statistics.mean(rows[s] for s in LATE) if all(s in rows for s in LATE) else None


def train_run(campaign, manifest, children, gpu, cfg, label, seed, stop_after=None):
    """Like run_vocab_proto.train, but tolerant of early-stopped and gate runs."""
    cfg = copy.deepcopy(cfg)
    cfg.update(seed=seed, run_name=vproto.run_name(campaign, label, seed))
    cfg["experiment"] = {"source_manifest": str(campaign / "source_manifest.json"), "protocol": "self_aug",
                         "label": label, "spec_sha256": manifest["spec_sha256"]}
    import yaml

    path = campaign / "configs" / f"{label}_s{seed}.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != cfg:
        raise RuntimeError(f"preserving changed config: {path}")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = campaign / "results/logs" / cfg["run_name"]
    if not (log / "completion.json").exists():
        verify_source(campaign, manifest)
        command = [sys.executable, "-m", "src.train", "--config", str(path), "--device", "cuda"]
        if stop_after:
            command += ["--stop-after-steps", str(stop_after)]
        children.run(gpu, f"train_{label}_s{seed}", command, evaluation_path=log / "evaluations.jsonl")
    return cfg["run_name"], read_json(log / "completion.json")


def phase0(campaign, manifest, children):
    data_root = manifest["data_root"]
    cfg = c1_config(data_root, 101)
    cfg["sra"] = {"enabled": False}
    run_name, completion = train_run(campaign, manifest, children, manifest["gpus"][0], cfg, "p0_gate", 101, stop_after=300)
    original = Path(data_root) / LATE_SCHEDULE / "results/logs" / vproto.run_name(Path(LATE_SCHEDULE), "confirm_C1_t30", 101)
    mismatch = compare_logs(original, campaign / "results/logs" / run_name, below=299)
    write_json(campaign / "gate.json", {"compared_below_step": 299, "reference": str(original),
                                        "completed_steps": completion["completed_steps"],
                                        "result": mismatch or "identical"})
    if mismatch:
        raise RuntimeError(f"SRA-disabled run differs from the confirm run: {mismatch}")
    out = campaign / "results/analysis"
    if not (out / "phase0_probe.json").exists():
        children.run(manifest["gpus"][0], "phase0_probe",
                     [sys.executable, "scripts/sra_phase0_probe.py", "--config",
                      str(Path(data_root) / LATE_SCHEDULE / "configs/confirm_C1_t30_s101.yaml"), "--out-dir", str(out)])
    probe = read_json(out / "phase0_probe.json")
    if not all(probe["checks"].values()):
        raise RuntimeError(f"Phase 0 check failed: {probe['checks']}")


def phase1(campaign, manifest, children):
    base = c1_config(manifest["data_root"], SEARCH_SEED)
    results = read_json(campaign / "results.json") if (campaign / "results.json").exists() else {}

    def run(gpu, point):
        rho, tau = point
        label = f"p1_S1_rho{rho}_tau{tau}"
        cfg = with_sra(base, rho=rho, tau_fill=tau, **ARMS["S1"], early_stop=EARLY_STOP)
        run_name, completion = train_run(campaign, manifest, children, gpu, cfg, label, SEARCH_SEED)
        return {"rho": rho, "tau_fill": tau, "run_name": run_name, "status": completion["status"],
                "late_dev": late_dev(campaign, run_name), "best_dev": completion["best_sts"]}

    def store(point, row):
        results[f"rho{point[0]}_tau{point[1]}"] = row
        write_json(campaign / "results.json", results)

    parallel_jobs([p for p in GRID if f"rho{p[0]}_tau{p[1]}" not in results], manifest["gpus"], children, run, store)
    complete = {k: v for k, v in results.items() if v["status"] == "complete" and v["late_dev"] is not None}
    if not complete:
        raise RuntimeError("every Phase 1 run stopped early")
    best = max(complete.values(), key=lambda v: (v["late_dev"], -v["rho"], v["tau_fill"]))
    write_json(campaign / "selection.json", {"rho": best["rho"], "tau_fill": best["tau_fill"],
                                             "late_dev": best["late_dev"], "rule": "max late dev on seed 42"})


def evaluate(campaign, children, gpu, run_name, which, data_root):
    out = campaign / "results/analysis" / f"{run_name}_{which}.json"
    if not out.exists():
        children.run(gpu, f"eval_{run_name}_{which}", [
            sys.executable, "scripts/eval_sts7.py", "--runs", run_name, "--which", which, "--device", "cuda",
            "--tf32", "--diagnose-bottleneck", "--out", str(out),
            "--postprocess-corpus", str(Path(data_root) / "data/sentences.jsonl")])
    return read_json(out)


def phase2(campaign, manifest, children, selection):
    data_root = manifest["data_root"]
    results = read_json(campaign / "results.json") if (campaign / "results.json").exists() else {}
    jobs = [(arm, seed) for seed in SEEDS for arm in ARMS]

    def run(gpu, job):
        arm, seed = job
        cfg = with_sra(c1_config(data_root, seed), rho=selection["rho"], tau_fill=selection["tau_fill"], **ARMS[arm])
        run_name, completion = train_run(campaign, manifest, children, gpu, cfg, f"p2_{arm}", seed)
        if completion["status"] != "complete":
            raise RuntimeError(f"{arm} seed {seed} did not complete: {completion['status']}")
        return {"arm": arm, "seed": seed, "run_name": run_name, "late_dev": late_dev(campaign, run_name),
                "best_dev": completion["best_sts"], "best_step": completion["best_loop_step"],
                "last": evaluate(campaign, children, gpu, run_name, "last", data_root),
                "best": evaluate(campaign, children, gpu, run_name, "best", data_root)}

    def store(job, row):
        results[f"{job[0]}_s{job[1]}"] = row
        write_json(campaign / "results.json", results)

    parallel_jobs([j for j in jobs if f"{j[0]}_s{j[1]}" not in results], manifest["gpus"], children, run, store)


def run(campaign, manifest):
    verify_source(campaign, manifest)
    env = dict(os.environ, PYTHONPATH=str(campaign / "source"), PYTHONDONTWRITEBYTECODE="1")
    children = Children(campaign, env)
    signal.signal(signal.SIGTERM, children.stop)
    signal.signal(signal.SIGINT, children.stop)
    phase = manifest["phase"]
    write_json(campaign / "state.json", {"stage": f"phase{phase}", "updated_unix": time.time()})
    try:
        if phase == 0:
            phase0(campaign, manifest, children)
        elif phase == 1:
            phase1(campaign, manifest, children)
        else:
            phase2(campaign, manifest, children, read_json(Path(manifest["phase1_campaign"]) / "selection.json"))
    except BaseException as exc:
        write_json(campaign / "state.json", {"stage": "failed", "error": str(exc), "updated_unix": time.time()})
        raise
    write_json(campaign / "state.json", {"stage": "complete", "updated_unix": time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--phase", type=int, choices=(0, 1, 2))
    parser.add_argument("--phase1-campaign", type=Path, help="Phase 2: campaign holding selection.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.execute:
        run(campaign, read_json(campaign / "source_manifest.json"))
        return
    if args.phase is None or (args.phase == 2 and not args.phase1_campaign):
        parser.error("--phase is required; Phase 2 also needs --phase1-campaign")
    data_root = (ROOT / "data").resolve().parent
    manifest = prepare(campaign, ROOT, ["auto"] * args.slots, ROOT / "docs/experiments/self_aug/report.md",
                       experiment_dir="self_aug")
    manifest.update(protocol="self_aug", phase=args.phase, data_root=str(data_root), launch_argv=sys.argv,
                    phase1_campaign=str(args.phase1_campaign.resolve()) if args.phase1_campaign else None)
    write_json(campaign / "source_manifest.json", manifest)
    os.execv(sys.executable, [sys.executable, str(campaign / "source/scripts/run_self_aug.py"),
                              "--campaign", str(campaign), "--execute"])


if __name__ == "__main__":
    main()
