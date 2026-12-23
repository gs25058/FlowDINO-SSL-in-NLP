"""Table-1 blank cells: 7-task STS (pooling="last") for checkpoints and pretrained BERT.

usage: python scripts/eval_sts7_table1.py --device cpu --item name=pretrained|path/to/last.pt ... --out file.json
Does not modify src/evaluate.py; loads models like scripts/rescore_checkpoints.py.
"""
import argparse, json, sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rescore_checkpoints import load_checkpoint_entities  # noqa: E402
from src.evaluate import sts_suite_spearman  # noqa: E402
from src.model import DinoTextModel  # noqa: E402

BERT = "bert-base-uncased"


def build(item, device):
    if item == "pretrained":
        model = DinoTextModel(BERT, 256, 8192)
    else:
        ents = load_checkpoint_entities(Path(item))
        _, sd, backbone, bdim, ldim = ents[0]  # student
        model = DinoTextModel(backbone, bdim, ldim)
        model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", action="append", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BERT)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for it in a.item:
        name, _, src = it.partition("=")
        model = build(src, a.device)
        with torch.no_grad():
            res[name] = sts_suite_spearman(model, tok, a.device)
        res[name]["source"] = src
        a.out.write_text(json.dumps(res, indent=2))
        print(name, f"avg_7task={res[name]['avg_7task']*100:.2f}", flush=True)


if __name__ == "__main__":
    main()
