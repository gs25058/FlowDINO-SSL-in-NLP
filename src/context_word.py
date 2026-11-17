"""Clean EMA context-only word targets; students always encode the original solo B."""
import json
from pathlib import Path

import torch

from src.context_data import validate_row
from src.provenance import sha256_file


def context_ids(row, mode, cls_id, sep_id):
    if mode not in ("real", "unrelated"):
        raise ValueError("context-only input requires real or unrelated mode")
    prefix = "" if mode == "real" else "unrelated_"
    # Same A+C concatenation as the probe: B is absent, no truncation is needed.
    return [cls_id] + row[prefix + "left_ids"] + row[prefix + "right_ids"] + [sep_id]


class ContextWordTarget:
    def __init__(self, cfg, tokenizer, device, root):
        spec = cfg["context_target"]
        self.mode, self.alpha = spec["mode"], float(spec["alpha"])
        self.tokenizer, self.device = tokenizer, device
        if self.mode not in ("none", "real", "unrelated"):
            raise ValueError("invalid context target mode")
        if not 0 <= self.alpha <= 1 or (self.mode == "none") != (self.alpha == 0):
            raise ValueError("none requires alpha=0; context requires alpha>0")
        if cfg["train"].get("teacher_input") != "ema":
            raise ValueError("context-word targets require clean full EMA teacher inputs")
        head = cfg["model"]["head"]
        if head.get("head_type") != "vocab" or not head.get("head_freeze"):
            raise ValueError("this experiment requires the C2 frozen word head")
        path = root / cfg["data"]["sentences_path"]
        manifest = json.loads((root / cfg["data"]["context_manifest_path"]).read_text())
        if sha256_file(path) != manifest["files"][path.name]:
            raise ValueError("training cache fingerprint mismatch")
        self.rows = [json.loads(line) for line in path.open()]
        if {r["doc_id"] for r in self.rows} != set(manifest["document_ids"]["train"]):
            raise ValueError("training document split mismatch")
        for row in self.rows:
            validate_row(row, side_budget=160)

    @torch.no_grad()
    def logits(self, teacher, rows):
        if self.mode == "none":
            return None
        sequences = [context_ids(r, self.mode, self.tokenizer.cls_token_id,
                                 self.tokenizer.sep_token_id) for r in rows]
        length = max(map(len, sequences))
        if length > 322:
            raise ValueError("context-only token budget exceeded")
        ids = torch.full((len(rows), length), self.tokenizer.pad_token_id,
                         dtype=torch.long, device=self.device)
        mask = torch.zeros_like(ids)
        for i, sequence in enumerate(sequences):
            ids[i, :len(sequence)] = torch.tensor(sequence, device=self.device)
            mask[i, :len(sequence)] = 1
        embeds = teacher.model.get_input_embeddings()(ids)
        return teacher(inputs_embeds=embeds, attention_mask=mask).logits
