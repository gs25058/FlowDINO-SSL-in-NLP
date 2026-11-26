"""STS error diagnostics for FlowDINO C2 vs SimCSE (analysis only, no training).

1. Cluster-internal error: split STS pairs by whether the C2 *teacher*'s top DINO
   prototype (argmax(teacher_logits - center), the training target's mode) agrees
   for both sentences; compare rank errors within gold-score quintiles.
2. Lexical overlap: correlate signed rank error with word Jaccard; look at
   low-overlap paraphrases and high-overlap non-paraphrases.
3. Norm use: STS with cosine / dot / -L2 / -L1 on raw pooled vectors; the
   similarity is chosen on STS-B dev, then STS7 test is reported.

Per-pair rank error (per dataset): rank(pred)/n - rank(gold)/n; + = over-estimate.
Datasets are the project's STS7 test splits (src/evaluate.STS_SUITE) and STS-B dev.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_senteval import Encoder  # noqa: E402
from src.evaluate import STS_SUITE  # noqa: E402

SIMS = ("cosine", "dot", "neg_l2", "neg_l1")


def load_pairs():
    data = {}
    for task, path in STS_SUITE.items():
        ds = load_dataset(path, split="test")
        data[task] = (list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"], float))
    ds = load_dataset("sentence-transformers/stsb", split="validation")
    data["STSB_dev"] = (list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"], float))
    return data


class C2Teacher:
    """Teacher backbone + frozen vocab head, exactly as in the C2 snapshot model."""

    def __init__(self, path, device):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        name = ckpt["model_cfg"]["backbone"]
        config = AutoConfig.from_pretrained(name)
        self.backbone = AutoModel.from_config(config)
        t = ckpt["teacher_state_dict"]
        self.backbone.load_state_dict({k[9:]: v for k, v in t.items() if k.startswith("backbone.")}, strict=True)
        self.head = {k[5:]: v.to(device) for k, v in t.items() if k.startswith("head.")}
        self.center = ckpt["dino_state_dict"]["center"].to(device)
        self.eps = config.layer_norm_eps
        self.backbone.to(device).eval()
        self.device = device

    @torch.no_grad()
    def topk(self, tokenizer, sentences, k=5, batch=128):
        out = []
        for i in range(0, len(sentences), batch):
            enc = tokenizer(sentences[i:i + batch], padding=True, truncation=True, max_length=512,
                            return_tensors="pt").to(self.device)
            h = self.backbone(inputs_embeds=self.backbone.get_input_embeddings()(enc["input_ids"]),
                              attention_mask=enc["attention_mask"]).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            x = F.gelu(F.linear(pooled, self.head["transform.0.weight"], self.head["transform.0.bias"]))
            x = F.layer_norm(x, (x.shape[-1],), self.head["transform.2.weight"], self.head["transform.2.bias"], self.eps)
            logits = F.linear(x, self.head["decoder.weight"], self.head["decoder.bias"])
            out.append((logits - self.center).topk(k, dim=-1).indices.cpu())
        return torch.cat(out).numpy()


def encode(encoder, sentences, batch=128):
    return torch.cat([encoder(sentences[i:i + batch]).float() for i in range(0, len(sentences), batch)])


def similarity(a, b, kind):
    if kind == "cosine":
        return F.cosine_similarity(a, b, dim=-1)
    if kind == "dot":
        return (a * b).sum(-1)
    if kind == "neg_l2":
        return -(a - b).norm(dim=-1)
    return -(a - b).abs().sum(-1)


def rank_error(pred, gold):
    n = len(gold)
    return rankdata(pred) / n - rankdata(gold) / n


def words(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def jaccard(a, b):
    wa, wb = words(a), words(b)
    return len(wa & wb) / max(len(wa | wb), 1)


def quintile_controlled(abs_err, gold_pct, mask):
    """Mean abs error (group - rest), averaged over gold quintiles with both groups present."""
    diffs, weights = [], []
    bins = np.minimum((gold_pct * 5).astype(int), 4)
    for q in range(5):
        a, b = (bins == q) & mask, (bins == q) & ~mask
        if a.sum() >= 10 and b.sum() >= 10:
            diffs.append(abs_err[a].mean() - abs_err[b].mean())
            weights.append(a.sum())
    return float(np.average(diffs, weights=weights)) if diffs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME=KIND:PATH (eval_senteval kinds)")
    ap.add_argument("--teacher", required=True, help="C2 checkpoint whose teacher defines prototypes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_pairs()
    tasks = list(STS_SUITE)

    # Pair-level properties shared by all models: teacher prototypes and lexical overlap.
    teacher = C2Teacher(args.teacher, args.device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    pairs = {}
    for task, (s1, s2, gold) in data.items():
        t1, t2 = teacher.topk(tok, s1), teacher.topk(tok, s2)
        pairs[task] = {
            "same_top1": t1[:, 0] == t2[:, 0],
            "top5_overlap": np.array([len(set(a) & set(b)) for a, b in zip(t1, t2)]),
            "jaccard": np.array([jaccard(a, b) for a, b in zip(s1, s2)]),
            "gold_pct": rankdata(gold) / len(gold),
            "top1_tokens": [tok.convert_ids_to_tokens(int(x)) for x in t1[:, 0]],
        }
    del teacher
    torch.cuda.empty_cache()
    np.savez(args.out_dir / "pair_properties.npz",
             **{f"{t}__{k}": np.array(v) for t, d in pairs.items() for k, v in d.items()})

    summary = {"pairs": {t: {"n": int(len(d["same_top1"])), "same_top1_frac": float(d["same_top1"].mean()),
                             "top1_vocab_size": len(set(d["top1_tokens"])),
                             "top1_most_common": sorted({x: d["top1_tokens"].count(x) for x in set(d["top1_tokens"])}.items(),
                                                        key=lambda kv: -kv[1])[:10]}
                         for t, d in pairs.items()},
               "models": {}}

    for spec in args.model:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        encoder = Encoder(kind, path, args.device)
        res = {"sims": {}, "cluster": {}, "lexical": {}}
        per_pair = {}
        for task, (s1, s2, gold) in data.items():
            a, b = encode(encoder, s1), encode(encoder, s2)
            preds = {k: similarity(a, b, k).numpy() for k in SIMS}
            res["sims"][task] = {k: float(spearmanr(v, gold)[0]) for k, v in preds.items()}
            res["sims"][task]["norm_gold_spearman"] = float(spearmanr((a.norm(dim=-1) * b.norm(dim=-1)).numpy(), gold)[0])
            per_pair[task] = rank_error(preds["cosine"], gold)
        for k in SIMS:
            res["sims"].setdefault("STS7_avg", {})[k] = float(np.mean([res["sims"][t][k] for t in tasks]))
        dev = res["sims"]["STSB_dev"]
        res["sims"]["dev_selected"] = max(SIMS, key=lambda k: dev[k])

        # 1. cluster-internal error (cosine, the reported metric)
        for task in tasks:
            err, d = per_pair[task], pairs[task]
            ae = np.abs(err)
            same = d["same_top1"]
            res["cluster"][task] = {
                "n_same": int(same.sum()), "n_diff": int((~same).sum()),
                "abs_err_same": float(ae[same].mean()) if same.any() else None,
                "abs_err_diff": float(ae[~same].mean()),
                "signed_err_same": float(err[same].mean()) if same.any() else None,
                "signed_err_diff": float(err[~same].mean()),
                "gold_pct_same": float(d["gold_pct"][same].mean()) if same.any() else None,
                "abs_err_same_minus_diff_quintile_ctrl": quintile_controlled(ae, d["gold_pct"], same),
                "abs_err_top5ov_ge2_minus_rest_quintile_ctrl": quintile_controlled(ae, d["gold_pct"], d["top5_overlap"] >= 2),
            }
        # 2. lexical overlap
        for task in tasks:
            err, d = per_pair[task], pairs[task]
            jac, gp = d["jaccard"], d["gold_pct"]
            med = np.median(jac)
            lo_para = (gp >= 0.75) & (jac < med)
            hi_para = (gp >= 0.75) & (jac >= med)
            hi_nonpara = (gp <= 0.25) & (jac >= med)
            lo_nonpara = (gp <= 0.25) & (jac < med)
            res["lexical"][task] = {
                "spearman_jaccard_signed_err": float(spearmanr(jac, err)[0]),
                "spearman_jaccard_pred": float(spearmanr(jac, rankdata(err + gp))[0]),
                "spearman_jaccard_gold": float(spearmanr(jac, gp)[0]),
                "signed_err_lowoverlap_paraphrase": float(err[lo_para].mean()),
                "signed_err_highoverlap_paraphrase": float(err[hi_para].mean()),
                "signed_err_highoverlap_nonparaphrase": float(err[hi_nonpara].mean()),
                "signed_err_lowoverlap_nonparaphrase": float(err[lo_nonpara].mean()),
                "counts": [int(lo_para.sum()), int(hi_para.sum()), int(hi_nonpara.sum()), int(lo_nonpara.sum())],
            }
        np.savez(args.out_dir / f"{name}_rank_errors.npz", **per_pair)
        summary["models"][name] = res
        s = res["sims"]
        print(f"[sts-err] {name}: STS7 " + " ".join(f"{k}={100 * s['STS7_avg'][k]:.2f}" for k in SIMS)
              + f" dev_selected={s['dev_selected']}", flush=True)
        del encoder
        torch.cuda.empty_cache()

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
