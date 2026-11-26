"""MTEB Clustering + PairClassification for FlowDINO / SimCSE checkpoints.

Run with the separate mteb environment (/src/gs25058/scratch/mteb_env, same
torch/transformers pins as the project); the project venv is left untouched.
Encoding reuses scripts/eval_senteval.Encoder, i.e. each model's native pooling
(FlowDINO masked mean, SimCSE CLS before MLP). `--variant norm` L2-normalizes
the vectors (primary: both models are trained with cosine geometry);
`--variant raw` passes them unnormalized (k-means/euclidean sensitivity check).

Model specs (repeatable --model NAME=KIND:PATH), as in eval_senteval.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mteb
import numpy as np
import torch
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_senteval import Encoder  # noqa: E402

CLUSTERING = ["RedditClustering", "StackExchangeClustering", "TwentyNewsgroupsClustering",
              "ArxivClusteringS2S"]
PAIR = ["SprintDuplicateQuestions", "TwitterSemEval2015", "TwitterURLCorpus"]


class MTEBWrapper(AbsEncoder):
    def __init__(self, name, encoder, normalize, batch_size):
        self.model, self.normalize, self.batch_size = encoder, normalize, batch_size
        self.mteb_model_meta = ModelMeta.create_empty(
            {"name": f"local/{name}", "revision": "local",
             "similarity_fn_name": ScoringFunction.COSINE,  # model_copy skips validation
             "embed_dim": 768, "framework": ["PyTorch"]})

    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        texts = [t for batch in inputs for t in batch["text"]]
        chunks = []
        for i in range(0, len(texts), self.batch_size):
            z = self.model(texts[i:i + self.batch_size]).float()
            chunks.append(torch.nn.functional.normalize(z, dim=-1) if self.normalize else z)
        return torch.cat(chunks).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME=KIND:PATH")
    ap.add_argument("--variant", choices=("norm", "raw"), action="append", required=True)
    ap.add_argument("--tasks", nargs="+", default=CLUSTERING + PAIR)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = mteb.get_tasks(tasks=args.tasks)

    for spec in args.model:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        encoder = Encoder(kind, path, args.device)
        for variant in args.variant:
            start = time.time()
            wrapper = MTEBWrapper(f"{name}_{variant}", encoder, variant == "norm", args.batch_size)
            result = mteb.evaluate(wrapper, tasks, cache=None, show_progress_bar=False)
            scores, details = {}, {}
            for tr in result.task_results:
                split = tr.scores["test"]
                scores[tr.task_name] = 100 * float(np.mean([s["main_score"] for s in split]))
                details[tr.task_name] = split
            for group, members in (("clustering_avg", CLUSTERING), ("pair_avg", PAIR)):
                if all(t in scores for t in members):
                    scores[group] = float(np.mean([scores[t] for t in members]))
            record = {"name": name, "kind": kind, "path": path, "variant": variant,
                      "mteb_version": mteb.__version__, "seconds": time.time() - start,
                      "scores": scores, "details": details}
            (args.out_dir / f"{name}_{variant}.json").write_text(
                json.dumps(record, indent=2, default=str) + "\n")
            print(f"[mteb] {name}/{variant}: " + " ".join(f"{k}={v:.2f}" for k, v in scores.items()),
                  flush=True)
        del encoder
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
