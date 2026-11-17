"""Context word targets, v2: late-dev objective, tuned sharpening switch, independently tuned A,
paired U control, frozen selection, then STS7 test. See docs/experiments/context_word_v2/OPTUNA_SPEC.md.

Round n asks R-study trial n and A-study trial n, runs R_n, U_n (R_n's parameters) and A_n on at most
two guarded GPUs, then tells both studies. GPU completion order never changes the TPE sequence.
"""

import argparse
import copy
import hashlib
import math
import os
import signal
import statistics
import sys
import time
from pathlib import Path

import optuna
import yaml
from optuna.trial import TrialState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_coviso_optuna import Children, parallel_jobs  # noqa: E402
from src.provenance import prepare, read_json, read_records, verify_source, write_json  # noqa: E402

ARMS = {"A": "none", "R": "real", "U": "unrelated"}
SEARCH_SEED, CONFIRM_SEEDS, FINAL_SEEDS = 42, (43, 44), (42, 43, 44)
ROUNDS = 10
SAMPLER_SEED = 20261118
# Amendment 1 (user, urgent): the account's 2-process cap is lifted. Two rounds run as one batch
# (6 runs at once); TPE uses a constant liar for the pending trial and studies are told in round order.
BATCH_ROUNDS = 2
SLOTS = 6
LATE = (3500, 3750, 3999)
NEVER = 4000  # sharpening switch at 4000 = never (the run's last loop step is 3999)
DATA_KEYS = ("sentences_path", "rank_eval_path", "embed_stats_path", "context_manifest_path", "context_heldout_path")
OLD = "results/experiments/context_word_20261117"  # v1 campaign; its trial 0 anchors the port check
SHARED = {
    "lr_mult": (0.5, 1.5, True),
    "student_temp_mult": (0.75, 1.25, True),
    "teacher_ratio": (0.4, 0.9, False),
    "mean_mult": (0.5, 2.0, True),
    "cov_mult": (0.5, 2.0, True),
}
ALPHA = (0.05, 0.6, True)
SHARPEN = (500, NEVER, 250)  # int range with step


def suggest(trial, with_alpha):
    params = {k: trial.suggest_float(k, lo, hi, log=log) for k, (lo, hi, log) in SHARED.items()}
    params["sharpen_off_step"] = trial.suggest_int("sharpen_off_step", SHARPEN[0], SHARPEN[1], step=SHARPEN[2])
    if with_alpha:
        params["context_alpha"] = trial.suggest_float("context_alpha", *ALPHA[:2], log=ALPHA[2])
    return params


def configure(base, params, arm):
    """v1 parameterization (multipliers around C2 trial 3) plus the sharpening switch."""
    cfg = copy.deepcopy(base)
    for key, (lo, hi, _) in SHARED.items():
        if not lo <= params[key] <= hi:
            raise ValueError(f"{key} outside the declared range")
    cfg["train"]["lr"] *= params["lr_mult"]
    cfg["train"]["head_lr"] = cfg["train"]["lr"]
    cfg["loss"]["student_temp"] *= params["student_temp_mult"]
    warmup_ratio = base["loss"]["warmup_teacher_temp"] / base["loss"]["teacher_temp"]
    cfg["loss"]["teacher_temp"] = cfg["loss"]["student_temp"] * params["teacher_ratio"]
    cfg["loss"]["warmup_teacher_temp"] = cfg["loss"]["teacher_temp"] * warmup_ratio
    cfg["loss"]["cov_iso_mean_lambda"] *= params["mean_mult"]
    cfg["loss"]["cov_iso_cov_lambda"] *= params["cov_mult"]
    if arm == "A":
        cfg["context_target"] = {"mode": "none", "alpha": 0.0}
    else:
        if not ALPHA[0] <= params["context_alpha"] <= ALPHA[1]:
            raise ValueError("context_alpha outside the declared range")
        cfg["context_target"] = {"mode": ARMS[arm], "alpha": params["context_alpha"]}
    step = int(params["sharpen_off_step"])
    if not SHARPEN[0] <= step <= SHARPEN[1] or step % SHARPEN[2]:
        raise ValueError("sharpen_off_step outside the declared grid")
    if step < NEVER:  # 'never' omits the key, so the run takes the unmodified path
        cfg["intervention"] = {"kind": "sharpen_off", "from_step": step}
    return cfg


def anchors(base):
    ratio = base["loss"]["teacher_temp"] / base["loss"]["student_temp"]
    point = {"lr_mult": 1.0, "student_temp_mult": 1.0, "teacher_ratio": ratio, "mean_mult": 1.0, "cov_mult": 1.0}
    return {"R": [{**point, "context_alpha": 0.25, "sharpen_off_step": 1000},
                  {**point, "context_alpha": 0.10, "sharpen_off_step": 1000}],
            "A": [{**point, "sharpen_off_step": 1000}, {**point, "sharpen_off_step": NEVER}]}


def run_name(campaign, label, arm, seed):
    return f"cwv2_{campaign.name}_{label}_{arm}_s{seed}"


def train(campaign, manifest, children, gpu, base, params, arm, label, seed, smoke=False):
    cfg = configure(base, params, arm)
    cfg.update(seed=seed, run_name=run_name(campaign, label, arm, seed))
    for key in DATA_KEYS:
        cfg["data"][key] = str(Path(manifest["data_root"]) / cfg["data"][key])
    cfg["experiment"] = {"source_manifest": str(campaign / "source_manifest.json"), "protocol": "context_word_v2",
                         "label": f"{label}_{arm}", "spec_sha256": manifest["spec_sha256"],
                         "fresh_pretrained_start": True}
    path = campaign / "configs" / f"{label}_{arm}_s{seed}.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != cfg:
        raise RuntimeError(f"preserving changed config: {path}")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = campaign / "results/logs" / cfg["run_name"]
    if not (log / "completion.json").exists():
        verify_source(campaign, manifest)
        command = [sys.executable, "-m", "src.train", "--config", str(path), "--device", "cuda"]
        if smoke:
            command += ["--stop-after-steps", "60"]
        children.run(gpu, f"train_{label}_{arm}_s{seed}", command, evaluation_path=log / "evaluations.jsonl")
    done = read_json(log / "completion.json")
    expected = 60 if smoke else 4000
    if done["completed_steps"] != expected or not all(math.isfinite(done[k]) for k in ("best_sts", "last_sts")):
        raise RuntimeError(f"partial or nonfinite run: {cfg['run_name']}")
    ev = read_records(log / "evaluations.jsonl")
    provenance = read_json(log / "provenance.json")
    return {"run_name": cfg["run_name"], "arm": arm, "label": label, "seed": seed, "params": params,
            "best": done["best_sts"], "best_step": done["best_loop_step"], "last": done["last_sts"],
            "late": statistics.mean(r["sts_b_dev"] for r in ev if r["loop_step"] in LATE) if not smoke else None,
            "at1000": next((r["sts_b_dev"] for r in ev if r["loop_step"] == 1000), None),
            "backbone": provenance["initial_backbone_sha256"], "student": provenance["initial_student_sha256"],
            "first_views": read_json(log / "first_views.json"), "order": read_json(log / "batch_order.json")["sha256"]}


def audit(campaign, records):
    """Same initialization, data order and first noisy views for every run of a seed (noise is not tuned)."""
    seen = {}
    for r in records:
        key = (r["seed"], r["label"] == "smoke")
        identity = {k: r[k] for k in ("backbone", "student", "first_views", "order")}
        if seen.setdefault(key, identity) != identity:
            raise RuntimeError(f"paired audit failed for {r['run_name']}")
    write_json(campaign / "comparability_audit.json", {"runs": len(records), "groups": len(seen), "passed": True})


def port_check(campaign, manifest, record, old_label, upto):
    """Rows before `upto` must equal the v1 campaign's run bit for bit (v1 code, same configuration)."""
    old = Path(manifest["data_root"]) / OLD / "results/logs" / f"context_word_20261117_{old_label}"
    mine = campaign / "results/logs" / record["run_name"]
    for name in ("components.jsonl", "evaluations.jsonl"):
        a = [r for r in read_records(old / name) if r["loop_step"] < upto]
        b = [r for r in read_records(mine / name) if r["loop_step"] < upto]
        if not a or a != b:
            raise RuntimeError(f"port check failed: {record['run_name']} {name} differs from v1 {old_label}")
    checks = read_json(campaign / "port_check.json") if (campaign / "port_check.json").exists() else {}
    checks[record["run_name"]] = {"v1_run": old_label, "identical_before_step": upto}
    write_json(campaign / "port_check.json", checks)


def stage(campaign, name, **extra):
    write_json(campaign / "state.json", {"stage": name, "updated_unix": time.time(), **extra})
    render(campaign)


def search(campaign, manifest, children, base, records):
    storage = f"sqlite:///{campaign / 'studies.db'}"
    studies = {}
    for study in ("R", "A"):
        studies[study] = optuna.create_study(
            study_name=f"{campaign.name}_{study}", storage=storage, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=4, multivariate=True,
                                               constant_liar=True))
        for point in anchors(base)[study]:
            studies[study].enqueue_trial(point)
    rounds = []
    for first in range(0, ROUNDS, BATCH_ROUNDS):
        batch = list(range(first, min(first + BATCH_ROUNDS, ROUNDS)))
        stage(campaign, "search", rounds_in_batch=batch, rounds=ROUNDS)
        trials, params = {}, {}
        for n in batch:  # fixed ask order: R_n, A_n, R_n+1, A_n+1
            trials[n] = {s: studies[s].ask() for s in ("R", "A")}
            params[n] = {"R": suggest(trials[n]["R"], True), "A": suggest(trials[n]["A"], False)}
        jobs = [(n, arm, params[n]["A" if arm == "A" else "R"]) for n in batch for arm in ("R", "U", "A")]
        out = {n: {} for n in batch}
        try:
            parallel_jobs(jobs, manifest["gpus"], children,
                          lambda gpu, job: train(campaign, manifest, children, gpu, base, job[2], job[1],
                                                 f"r{job[0]}", SEARCH_SEED),
                          lambda job, r: out[job[0]].update({job[1]: r}))
        except BaseException:
            for n in batch:
                for s in ("R", "A"):
                    studies[s].tell(trials[n][s], state=TrialState.FAIL)
            raise
        for n in batch:
            if n == 0:  # same configuration as v1 trial 0 until the sharpening switch at step 1000
                for arm in ARMS:
                    port_check(campaign, manifest, out[n][arm], f"trial0_{arm}_s42", 1000)
            if n == 1:  # A anchor 2 is v1 trial 0's A exactly, for the whole run
                port_check(campaign, manifest, out[n]["A"], "trial0_A_s42", 4000)
            records.extend(out[n].values())
            audit(campaign, records)
            studies["R"].tell(trials[n]["R"], out[n]["R"]["late"])
            studies["A"].tell(trials[n]["A"], out[n]["A"]["late"])
            rounds.append({"round": n, "params": params[n], "runs": out[n]})
            write_json(campaign / "search.json", rounds)
    return rounds


def confirm(campaign, manifest, children, base, records, rounds):
    pick = {s: max(rounds, key=lambda r: (r["runs"][s]["late"], -r["round"])) for s in ("R", "A")}
    selection = {"R_round": pick["R"]["round"], "R_params": pick["R"]["params"]["R"],
                 "A_round": pick["A"]["round"], "A_params": pick["A"]["params"]["A"],
                 "rule": "seed-42 late dev (mean of steps 3500/3750/3999); U uses R's parameters",
                 "primary_test_checkpoint": "last", "test_scores_seen": False, "frozen_unix": time.time()}
    write_json(campaign / "selection.json", selection)
    final = {arm: {"42": pick["A" if arm == "A" else "R"]["runs"][arm]} for arm in ARMS}
    jobs = [(arm, seed) for seed in CONFIRM_SEEDS for arm in ("R", "U", "A")]

    def execute(gpu, job):
        arm, seed = job
        params = selection["A_params"] if arm == "A" else selection["R_params"]
        return train(campaign, manifest, children, gpu, base, params, arm, "confirm", seed)

    def saved(job, r):
        final[job[0]][str(job[1])] = r
        records.append(r)
        audit(campaign, records)
        write_json(campaign / "final_runs.json", final)
        stage(campaign, "confirmation")

    parallel_jobs(jobs, manifest["gpus"], children, execute, saved)
    return final


def evaluate(campaign, manifest, children, final):
    if not (campaign / "selection.json").exists():
        raise RuntimeError("test requires a frozen selection")
    jobs = [(arm, seed, which) for arm in ARMS for seed in FINAL_SEEDS for which in ("last", "best")]

    def execute(gpu, job):
        arm, seed, which = job
        out = campaign / "results/analysis" / f"{arm}_s{seed}_{which}.json"
        if out.exists():
            return
        children.run(gpu, f"eval_{arm}_s{seed}_{which}",
                     [sys.executable, "scripts/eval_sts7.py", "--runs", final[arm][str(seed)]["run_name"],
                      "--which", which, "--device", "cuda", "--tf32", "--out", str(out)])
        doc = read_json(out)
        doc["experiment"] = {"arm": arm, "seed": seed, "which": which, "selection_frozen_before_test": True}
        write_json(out, doc)

    parallel_jobs(jobs, manifest["gpus"], children, execute, lambda *_: stage(campaign, "test_evaluation"))


def verdict(diffs, fresh):
    if len(diffs) != 3:
        return "판정불가(미실행)"
    mean = statistics.mean(diffs)
    if mean >= 0.003 and sum(d > 0 for d in diffs) >= 2 and all(d > 0 for d in fresh):
        return "성립"
    if mean <= 0 and sum(d <= 0 for d in diffs) >= 2:
        return "기각"
    return "판정불가"


def render(campaign):
    state = read_json(campaign / "state.json")
    lines = ["# 문맥 단어 분포 예측 v2", "", f"Stage: {state['stage']}", "",
             "목적함수·선택: seed 42 후반 dev(step 3500/3750/3999 평균). 주 판정: STS7 test, last checkpoint.",
             "R과 A는 독립 study(같은 예산), U는 R과 같은 설정의 짝 대조군. 값은 Spearman ×100.", ""]
    if (campaign / "search.json").exists():
        lines += ["| round | α | sharpen off | R late / last | U late / last | A late / last (A sharpen off) |",
                  "|---|---|---|---|---|---|"]
        for r in read_json(campaign / "search.json"):
            p, runs = r["params"], r["runs"]
            cell = lambda a: "%.2f / %.2f" % (runs[a]["late"] * 100, runs[a]["last"] * 100)
            lines.append(f"| {r['round']} | {p['R']['context_alpha']:.3f} | {p['R']['sharpen_off_step']} | {cell('R')} | "
                         f"{cell('U')} | {cell('A')} ({p['A']['sharpen_off_step']}) |")
        lines.append("")
    if (campaign / "selection.json").exists():
        sel = read_json(campaign / "selection.json")
        lines.append(f"선택(test 이전 동결): R/U round {sel['R_round']} (α {sel['R_params']['context_alpha']:.3f}, "
                     f"sharpen off {sel['R_params']['sharpen_off_step']}), A round {sel['A_round']} "
                     f"(sharpen off {sel['A_params']['sharpen_off_step']}).")
        lines.append("")
    final = read_json(campaign / "final_runs.json") if (campaign / "final_runs.json").exists() else {}
    if final and all(len(final[a]) == 3 for a in ARMS):
        lines += ["| arm | dev late 시드별 | dev last − dev@1000 시드별 |", "|---|---|---|"]
        for arm in ARMS:
            rows = [final[arm][str(s)] for s in FINAL_SEEDS]
            late = " / ".join("%.2f" % (r["late"] * 100) for r in rows)
            rise = " / ".join("%+.2f" % ((r["last"] - r["at1000"]) * 100) for r in rows)
            lines.append(f"| {arm} | {late} | {rise} |")
        lines.append("")
    test = {}
    for file in (campaign / "results/analysis").glob("*.json"):
        doc = read_json(file)
        if "experiment" in doc:
            e = doc["experiment"]
            test[(e["arm"], e["seed"], e["which"])] = next(iter(doc["runs"].values()))["avg_7task"]
    if test:
        lines += ["| arm | STS7 last 시드별 | last 평균 | STS7 best 평균 |", "|---|---|---|---|"]
        for arm in ARMS:
            last = [test.get((arm, s, "last")) for s in FINAL_SEEDS]
            best = [test.get((arm, s, "best")) for s in FINAL_SEEDS]
            show = lambda v: " / ".join("—" if x is None else f"{x*100:.2f}" for x in v)
            mean = lambda v: "—" if None in v else f"{statistics.mean(v)*100:.2f}"
            lines.append(f"| {arm} | {show(last)} | {mean(last)} | {mean(best)} |")
        lines += ["", "## 사전 등록 판정 (STS7 last, seed 42/43/44 짝 차이; 성립에는 새 시드 43·44 모두 양수 필요)", ""]
        for name, other in (("H1 R − U (실제 문맥의 내용 효과)", "U"), ("H2 R − A (각자 튜닝된 문맥 없음 대비)", "A")):
            if all((a, s, "last") in test for a in ("R", other) for s in FINAL_SEEDS):
                d = [test[("R", s, "last")] - test[(other, s, "last")] for s in FINAL_SEEDS]
                fresh = d[1:]
                lines.append(f"- **{name}: {verdict(d, fresh)}**; Δ {', '.join(f'{x*100:+.2f}' for x in d)}, "
                             f"평균 {statistics.mean(d)*100:+.2f}pp.")
        if final and all(len(final[a]) == 3 for a in ARMS):
            rise = [final["R"][str(s)]["last"] - final["R"][str(s)]["at1000"] for s in FINAL_SEEDS]
            h3 = "성립" if sum(x > 0 for x in rise) >= 2 else "기각"
            lines.append(f"- **H3 R의 지속 개선 (dev last > dev@1000, 2/3 이상): {h3}**; "
                         f"{', '.join(f'{x*100:+.2f}' for x in rise)}.")
        lines.append("")
    lines += ["미실행 단계는 추정하지 않는다. 3시드로 통계적 유의성을 주장하지 않는다. "
              "C0 t13(67.10)은 학습 데이터가 달라(wiki1m) 짝 비교 대상이 아니다."]
    if state.get("error"):
        lines.append("Error: " + state["error"])
    text = "\n".join(lines) + "\n"
    (campaign / "report.md").write_text(text)
    Path(read_json(campaign / "source_manifest.json")["report"]).write_text(text)


def run(campaign, manifest):
    verify_source(campaign, manifest)
    base = yaml.safe_load((campaign / "source/configs/context_word_v2/base.yaml").read_text())
    env = dict(os.environ, PYTHONPATH=str(campaign / "source"), PYTHONDONTWRITEBYTECODE="1",
               FLOWDINO_MAX_GPU_PROCESSES=str(len(manifest["gpus"])))
    children = Children(campaign, env)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True
        children.stop()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    records = []
    try:
        stage(campaign, "smoke")
        smoke = {}
        point = anchors(base)["R"][0]
        parallel_jobs(list(ARMS), manifest["gpus"], children,
                      lambda gpu, arm: train(campaign, manifest, children, gpu, base, point, arm, "smoke",
                                             SEARCH_SEED, smoke=True),
                      lambda arm, r: smoke.update({arm: r}))
        audit(campaign, list(smoke.values()))
        write_json(campaign / "smoke.json", smoke)
        rounds = search(campaign, manifest, children, base, records)
        stage(campaign, "confirmation")
        final = confirm(campaign, manifest, children, base, records, rounds)
        stage(campaign, "test_evaluation")
        evaluate(campaign, manifest, children, final)
        stage(campaign, "complete")
    except BaseException as exc:
        children.stop()
        stage(campaign, "stopped_by_user" if stopped else "failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.execute:
        run(campaign, read_json(campaign / "source_manifest.json"))
        return
    data_root = (ROOT / "data").resolve().parent
    manifest = prepare(campaign, ROOT, ["auto"] * SLOTS, ROOT / "docs/experiments/context_word_v2/report.md",
                       experiment_dir="context_word_v2")
    manifest.update(protocol="context_word_v2", data_root=str(data_root), launch_argv=sys.argv,
                    base_sha256=hashlib.sha256((ROOT / "configs/context_word_v2/base.yaml").read_bytes()).hexdigest())
    write_json(campaign / "source_manifest.json", manifest)
    os.execv(sys.executable, [sys.executable, str(campaign / "source/scripts/run_context_word_v2.py"),
                              "--campaign", str(campaign), "--execute"])


if __name__ == "__main__":
    main()
