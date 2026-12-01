"""Sinkhorn-Knopp teacher targets with a prototype mask, a teacher queue, and a column prior
(count^α) on the word head. Full 4000-step runs, seeds 101–103, C1 t30 and C2 t35 bases;
see docs/experiments/sinkhorn_prior/OPTUNA_SPEC.md.

Every condition edits only config keys of the frozen late_schedule confirm configs. A 60-step
reproduction of both seed-101 bases gates the campaign; the full base reruns are compared record
for record with the original confirm runs of every seed.
"""

import argparse
import copy
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_vocab_proto as vproto  # noqa: E402
from scripts.run_coviso_optuna import Children, parallel_jobs  # noqa: E402
from scripts.run_target_shaping import BASES, LATE_SCHEDULE, LATE_TEMPERATURE_KEYS, late_window  # noqa: E402
from src.provenance import prepare, read_json, read_records, sha256_file, verify_source, write_json  # noqa: E402
from src.train import load_config  # noqa: E402

SEEDS = (101, 102, 103)
HUB_WINDOW = 2048
MASK = ["special", "subword", "punct", "stopword", "number"]
ALPHA = 0.5
CONDITIONS = ("base", "mask", "sk_uniform_4096", "sk_prior_4096", "sk_prior_8192", "sk_prior_4096_off")


def condition_config(base, name, counts_path):
    cfg = copy.deepcopy(base)
    loss = cfg["loss"]
    loss["hub_window"] = HUB_WINDOW  # diagnostics only; the target path is unchanged
    if name == "base":
        return cfg
    loss["teacher_prototype_mask"] = list(MASK)
    if name == "mask":
        return cfg
    loss["sinkhorn_iterations"] = 3
    loss["sinkhorn_queue"] = 8192 if name == "sk_prior_8192" else 4096
    if name.startswith("sk_prior"):
        loss["sinkhorn_prior_alpha"] = ALPHA
        loss["sinkhorn_prior_counts_path"] = str(counts_path)
    if name.endswith("_off"):
        # Late stabilization off: no sharpening relaxation, no teacher freeze.
        for key in LATE_TEMPERATURE_KEYS:
            loss.pop(key, None)
        cfg["train"].pop("teacher_freeze_frac", None)
    return cfg


def base_config(data_root, condition, seed):
    cfg = load_config(Path(data_root) / LATE_SCHEDULE / "configs" / f"{BASES[condition]}_s{seed}.yaml")
    cfg.pop("experiment", None)
    return cfg


def original_log(data_root, condition, seed):
    return Path(data_root) / LATE_SCHEDULE / "results/logs" / vproto.run_name(Path(LATE_SCHEDULE), BASES[condition], seed)


def compare_logs(original, mine, below=None):
    """Return the first mismatch over shared keys, or None."""
    for name in ("components.jsonl", "evaluations.jsonl"):
        reference = {r["loop_step"]: r for r in read_records(original / name)}
        rows = [r for r in read_records(mine / name) if below is None or r["loop_step"] < below]
        if not rows:
            return f"{name}: no records"
        for row in rows:
            ref = reference.get(row["loop_step"])
            if ref is None or any(row[k] != ref[k] for k in row if k in ref):
                return f"{name}: step {row['loop_step']}"
    return None


def token_counts(campaign, data_root, tokenizer_name):
    """Corpus token counts over the training sentences (no special tokens), cached per campaign."""
    path = campaign / "token_counts.pt"
    if path.exists():
        return path
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    sentences = [json.loads(line)["text"] for line in (Path(data_root) / "data/sentences.jsonl").open()]
    counts = torch.zeros(len(tokenizer), dtype=torch.float64)
    for start in range(0, len(sentences), 4096):
        ids = tokenizer(sentences[start:start + 4096], add_special_tokens=False)["input_ids"]
        flat = torch.tensor([i for row in ids for i in row], dtype=torch.long)
        counts += torch.bincount(flat, minlength=len(tokenizer)).double()
    torch.save(counts, path)
    write_json(campaign / "token_counts.json", {"sentences": len(sentences), "tokens": int(counts.sum()),
                                                "sha256": sha256_file(path)})
    return path


def run(campaign, manifest):
    verify_source(campaign, manifest)
    data_root = manifest["data_root"]
    env = dict(os.environ, PYTHONPATH=str(campaign / "source"), PYTHONDONTWRITEBYTECODE="1")
    children = Children(campaign, env)
    signal.signal(signal.SIGTERM, children.stop)
    signal.signal(signal.SIGINT, children.stop)
    bases = {(c, s): base_config(data_root, c, s) for c in BASES for s in SEEDS}
    counts_path = token_counts(campaign, data_root, bases[("C2", SEEDS[0])]["model"]["backbone"])

    write_json(campaign / "state.json", {"stage": "reproduction", "updated_unix": time.time()})
    reproduction = read_json(campaign / "reproduction.json") if (campaign / "reproduction.json").exists() else {}

    def smoke(gpu, condition):
        cfg = condition_config(bases[(condition, 101)], "base", counts_path)
        record = vproto.train(campaign, manifest, children, gpu, cfg, f"sk_{condition}_gate", 101, smoke=True)
        mismatch = compare_logs(original_log(data_root, condition, 101), campaign / "results/logs" / record["run_name"],
                                below=59)
        if mismatch:
            raise RuntimeError(f"{condition} seed-101 base does not reproduce its confirm run: {mismatch}")
        reproduction[f"{condition}_gate_60"] = "identical"

    parallel_jobs(list(BASES), manifest["gpus"], children, smoke, lambda *_: None)
    write_json(campaign / "reproduction.json", reproduction)

    write_json(campaign / "state.json", {"stage": "train", "updated_unix": time.time()})
    results = read_json(campaign / "results.json") if (campaign / "results.json").exists() else {}
    jobs = [(c, n, s) for s in SEEDS for n in CONDITIONS for c in BASES]

    def train(gpu, job):
        condition, name, seed = job
        cfg = condition_config(bases[(condition, seed)], name, counts_path)
        label = f"sk_{condition}_{name}"
        record = vproto.train(campaign, manifest, children, gpu, cfg, label, seed)
        log = campaign / "results/logs" / record["run_name"]
        if name == "base":
            mismatch = compare_logs(original_log(data_root, condition, seed), log)
            reproduction[f"{condition}_base_s{seed}_full"] = mismatch or "identical"
            write_json(campaign / "reproduction.json", reproduction)
        out = campaign / "results/analysis" / f"{label}_s{seed}_last.json"
        if not out.exists():
            children.run(gpu, f"eval_{label}_s{seed}", [sys.executable, "scripts/eval_sts7.py", "--runs",
                                                         record["run_name"], "--which", "last", "--device", "cuda",
                                                         "--tf32", "--out", str(out)])
        comps = [r for r in read_records(log / "components.jsonl") if r["loop_step"] >= 3000]
        hub = [r["hub_top20_share"] for r in comps if "hub_top20_share" in r]
        return {"run_name": record["run_name"], "condition": condition, "variant": name, "seed": seed,
                "sts7_last": read_json(out)["runs"][record["run_name"]]["avg_7task"],
                "late_hub_top20_share": sum(hub) / len(hub) if hub else None,
                **late_window(campaign, record["run_name"])}

    def store(job, row):
        results[f"{job[0]}_{job[1]}_s{job[2]}"] = row
        write_json(campaign / "results.json", results)

    pending = [j for j in jobs if f"{j[0]}_{j[1]}_s{j[2]}" not in results]
    parallel_jobs(pending, manifest["gpus"], children, train, store)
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
    manifest = prepare(campaign, ROOT, ["auto"] * args.slots, ROOT / "docs/experiments/sinkhorn_prior/report.md",
                       experiment_dir="sinkhorn_prior")
    manifest.update(protocol="sinkhorn_prior", data_root=str(data_root), launch_argv=sys.argv)
    write_json(campaign / "source_manifest.json", manifest)
    os.execv(sys.executable, [sys.executable, str(campaign / "source/scripts/run_sinkhorn_prior.py"),
                              "--campaign", str(campaign), "--execute"])


if __name__ == "__main__":
    main()
