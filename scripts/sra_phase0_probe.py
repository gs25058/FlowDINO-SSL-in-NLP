"""SRA Phase 0 probe at step 0 (no training): augmenter MLM accuracy, rule statistics,
fixed examples, and step time with and without SRA. See docs/experiments/self_aug/OPTUNA_SPEC.md.
"""

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sra import SELECT  # noqa: E402
from src.train import Trainer, load_config  # noqa: E402


class NullWriter:
    def add_scalar(self, *args, **kwargs):
        pass


def trainer_for(cfg, device, name):
    cfg = copy.deepcopy(cfg)
    cfg["run_name"] = name
    torch.manual_seed(cfg["seed"])
    return Trainer(cfg, device, logging.getLogger(name), NullWriter())


def step_seconds(trainer, steps=30, skip=5):
    times = []
    for step in range(steps):
        sentences = [trainer.sentences[i] for i in range(step * 32, step * 32 + 32)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        trainer.optimize(trainer.training_step(sentences, step), step)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return sum(times[skip:]) / len(times[skip:])


@torch.no_grad()
def rule_statistics(sra, teacher, sentences, rule):
    totals = {"n_eligible": 0, "n_changed": 0, "stop": 0, "s_sel": [], "s_cand": [], "rows_exact": 0, "rows": 0}
    gen_cpu = torch.Generator().manual_seed(11)
    gen_dev = torch.Generator(device=sra.device).manual_seed(11)
    for start in range(0, len(sentences), 64):
        enc = sra.tokenizer(sentences[start:start + 64], padding=True, truncation=True, max_length=128,
                            return_special_tokens_mask=True, return_tensors="pt")
        ids, attention = enc["input_ids"].to(sra.device), enc["attention_mask"].to(sra.device)
        special = enc["special_tokens_mask"].bool().to(sra.device) | ~attention.bool()
        (aug,), stats = sra.augment(teacher, ids, attention, special, 1, select=rule, cpu_gen=gen_cpu, dev_gen=gen_dev)
        eligible = sra.eligible(ids, special)
        for row in range(ids.shape[0]):
            n_e = int(eligible[row].sum())
            if n_e >= 3:
                totals["rows"] += 1
                totals["rows_exact"] += int(int((aug[row] != ids[row]).sum()) == sra.counts(n_e)[0])
        for key in ("n_eligible", "n_changed", "stop"):
            totals[key] += stats[key]
        totals["s_sel"] += stats["s_sel"]
        totals["s_cand"] += stats["s_cand"]
    return {"stopword_frac": totals["stop"] / totals["n_changed"],
            "mean_s_selected": sum(totals["s_sel"]) / len(totals["s_sel"]),
            "mean_s_candidates": sum(totals["s_cand"]) / len(totals["s_cand"]),
            "change_rate": totals["n_changed"] / totals["n_eligible"],
            "rows_with_exact_n_rep": f"{totals['rows_exact']}/{totals['rows']}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="C1 base config (SRA keys are added here)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    base = load_config(args.config)
    base.pop("experiment", None)
    sra_cfg = copy.deepcopy(base)
    sra_cfg["sra"] = {"enabled": True, "rho": 0.15, "select": "recoverable", "augmenter": "self",
                      "tau_fill": 1.0, "topk": 20, "with_flow_noise": False}
    trainer = trainer_for(sra_cfg, device, "sra_phase0_probe")
    sra, teacher = trainer.sra, trainer.teacher.model
    sentences = trainer.sra_sentences["d1"]
    result = {"config": str(args.config), "sentences": len(sentences)}
    acc_self = sra.mlm_accuracy(teacher, sentences, augmenter="self")
    acc_ext = sra.mlm_accuracy(teacher, sentences, augmenter="external")
    result["mlm_accuracy"] = {"self": acc_self, "external": acc_ext, "diff_pp": (acc_self - acc_ext) * 100}
    result["rules"] = {rule: rule_statistics(sra, teacher, sentences, rule) for rule in SELECT}
    (args.out_dir / "examples_step0.md").write_text(
        "# SRA examples at step 0 (self augmenter, ρ 0.15, τ_fill 1.0; changed tokens in bold)\n\n"
        + sra.examples(teacher, trainer.sra_sentences["examples"]))
    with_sra = step_seconds(trainer)
    del trainer
    torch.cuda.empty_cache()
    plain = trainer_for(base, device, "sra_phase0_plain")
    without = step_seconds(plain)
    result["step_seconds"] = {"with_sra": with_sra, "without_sra": without, "ratio": with_sra / without}
    rules = result["rules"]
    order_ok = rules["recoverable"]["stopword_frac"] > rules["random"]["stopword_frac"] > rules["surprising"]["stopword_frac"]
    result["checks"] = {"mlm_within_0.5pp": abs(result["mlm_accuracy"]["diff_pp"]) <= 0.5,
                        "stopword_order_recoverable_gt_random_gt_surprising": order_ok,
                        "change_rate_exact": all(r["rows_with_exact_n_rep"].split("/")[0] == r["rows_with_exact_n_rep"].split("/")[1]
                                                 for r in rules.values())}
    (args.out_dir / "phase0_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
