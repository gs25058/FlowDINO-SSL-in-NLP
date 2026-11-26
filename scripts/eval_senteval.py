"""SentEval (SimCSE protocol) for FlowDINO / local SimCSE / HF SimCSE checkpoints.

Mirrors SimCSE's evaluation.py: SentEval engine, `test` mode (kfold 10, adam,
tenacity 5, epoch_size 4) or `fasttest`, STS12-16 report the "all" Spearman,
STS-B/SICK-R the test-split Spearman, transfer tasks the test accuracy.
No truncation beyond BERT's 512 limit, fp32, raw (unnormalized) pooled vectors,
exactly as SimCSE feeds SentEval.

Model specs (repeatable --model NAME=KIND:PATH):
  flowdino:<ckpt.pt>   DinoTextModel, masked mean of last layer ("avg" pooler)
  flowdino_backbone:<ckpt.pt>  backbone-only masked mean (heads this branch cannot build)
  simcse:<ckpt.pt>     train_simcse_baseline.py checkpoint, CLS before MLP
                       ("cls_before_pooler", unsupervised SimCSE eval)
  hf:<name_or_path>    transformers AutoModel, cls_before_pooler
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import DinoTextModel  # noqa: E402

STS = ["STS12", "STS13", "STS14", "STS15", "STS16", "STSBenchmark", "SICKRelatedness"]
TRANSFER = ["MR", "CR", "SUBJ", "MPQA", "SST2", "TREC", "MRPC"]


class Encoder:
    def __init__(self, kind, path, device):
        self.kind, self.device = kind, device
        if kind == "flowdino":
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            cfg = ckpt["model_cfg"]
            extra = {"pooling_policy": cfg["pooling_policy"]} if "pooling_policy" in cfg else {}
            self.model = DinoTextModel(
                cfg["backbone"], cfg["head"]["bottleneck_dim"], cfg["head"]["logit_dim"], **extra
            )
            self.model.load_state_dict(ckpt["state_dict"], strict=True)
            backbone = cfg["backbone"]
        elif kind in ("simcse", "flowdino_backbone"):
            # flowdino_backbone: FlowDINO variants whose head this branch cannot build
            # (e.g. vocab head); the embedding is backbone-only masked mean.
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            backbone = ckpt["model_cfg"]["backbone"]
            if kind == "flowdino_backbone" and (
                ckpt["model_cfg"].get("pooling", "mean") != "mean"
                or ckpt["model_cfg"].get("pooling_policy", "all") != "all"
            ):
                raise ValueError(f"unsupported pooling in {ckpt['model_cfg']}")
            self.model = AutoModel.from_pretrained(backbone, config=AutoConfig.from_pretrained(backbone))
            state = {k[len("backbone."):]: v for k, v in ckpt["state_dict"].items()
                     if k.startswith("backbone.")}
            self.model.load_state_dict(state, strict=True)
        elif kind == "hf":
            # torch<2.6 cannot use transformers' .bin loader; load the tensors directly.
            from huggingface_hub import hf_hub_download

            self.model = AutoModel.from_config(AutoConfig.from_pretrained(path))
            state = torch.load(hf_hub_download(path, "pytorch_model.bin"),
                               map_location="cpu", weights_only=True)
            state = {k.removeprefix("bert."): v for k, v in state.items()}
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if missing or set(unexpected) - {"embeddings.position_ids"}:
                raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
            backbone = path
        else:
            raise ValueError(kind)
        self.tokenizer = AutoTokenizer.from_pretrained(backbone)
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, sentences):
        content = getattr(self.model, "pooling_policy", "all") == "content"
        enc = self.tokenizer(sentences, padding=True, truncation=True, max_length=512,
                             return_tensors="pt", return_special_tokens_mask=content).to(self.device)
        if self.kind == "flowdino":
            pool = ({"pooling_mask": enc["attention_mask"].bool() & ~enc["special_tokens_mask"].bool()}
                    if content else {})
            out = self.model(inputs_embeds=self.model.get_input_embeddings()(enc["input_ids"]),
                             attention_mask=enc["attention_mask"], **pool)
            return out.pooled.cpu()
        if self.kind == "flowdino_backbone":
            # Same call as DinoTextModel.forward (inputs_embeds, no token_type_ids).
            hidden = self.model(inputs_embeds=self.model.get_input_embeddings()(enc["input_ids"]),
                                attention_mask=enc["attention_mask"]).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            return ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu()
        hidden = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                            token_type_ids=enc["token_type_ids"]).last_hidden_state
        return hidden[:, 0].cpu()


def summarize(results):
    row = {}
    for task in STS:
        if task in results:
            r = results[task]
            row[task] = 100 * (r["all"]["spearman"]["all"] if task.startswith("STS1")
                               else r["test"]["spearman"][0])
    if all(t in row for t in STS):
        row["STS_avg"] = float(np.mean([row[t] for t in STS]))
    for task in TRANSFER:
        if task in results:
            row[task] = float(results[task]["acc"])
    if all(t in row for t in TRANSFER):
        row["transfer_avg"] = float(np.mean([row[t] for t in TRANSFER]))
    return {k: float(v) for k, v in row.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME=KIND:PATH")
    ap.add_argument("--senteval-root", default="/src/gs25058/.vscode-server/SimCSE/SentEval")
    ap.add_argument("--data", default="/src/gs25058/scratch/senteval_data")
    ap.add_argument("--task-set", choices=("sts", "transfer", "full"), default="full")
    ap.add_argument("--mode", choices=("test", "fasttest"), default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.senteval_root)
    import inspect

    if not hasattr(inspect, "getargspec"):  # removed in Python 3.11; SentEval reads [0] only
        inspect.getargspec = inspect.getfullargspec
    import senteval  # noqa: E402

    logging.basicConfig(format="%(asctime)s : %(message)s", level=logging.INFO)
    tasks = {"sts": STS, "transfer": TRANSFER, "full": STS + TRANSFER}[args.task_set]
    if args.mode == "test":
        params = {"task_path": args.data, "usepytorch": True, "kfold": 10,
                  "classifier": {"nhid": 0, "optim": "adam", "batch_size": 64,
                                 "tenacity": 5, "epoch_size": 4}}
    else:
        params = {"task_path": args.data, "usepytorch": True, "kfold": 5,
                  "classifier": {"nhid": 0, "optim": "rmsprop", "batch_size": 128,
                                 "tenacity": 3, "epoch_size": 2}}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for spec in args.model:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        start = time.time()
        encoder = Encoder(kind, path, args.device)

        def batcher(_params, batch):
            if batch and batch[0] and isinstance(batch[0][0], bytes):
                batch = [[w.decode("utf-8") for w in s] for s in batch]
            return encoder([" ".join(s) for s in batch])

        raw = {}
        for task in tasks:
            raw[task] = senteval.engine.SE(params, batcher, lambda p, s: None).eval(task)
        row = summarize(raw)
        record = {"name": name, "kind": kind, "path": path, "mode": args.mode,
                  "task_set": args.task_set, "seconds": time.time() - start, "scores": row}
        (args.out_dir / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"[senteval] {name}: " + " ".join(f"{k}={v:.2f}" for k, v in row.items()), flush=True)
        del encoder
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
