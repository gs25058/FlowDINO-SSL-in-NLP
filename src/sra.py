"""Self-recoverable augmentation (SRA): the model chooses where and what to replace.

Per student view and sentence, candidate positions are drawn from the eligible ones
(no special tokens, padding, or WordPiece pieces), masked together, and scored by an
MLM-shaped augmenter: the EMA teacher backbone + teacher vocab head (``self``) or the
frozen pretrained bert-base-uncased MLM (``external``). Raw logits are used: no DINO
centering and no teacher temperature. The selection rule keeps n_rep positions by
surprisal s_i = −log p(x_i) (recoverable: lowest, surprising: highest, random), and each
is refilled by sampling softmax(logit/τ_fill) over the top-k allowed words (not the
original, special, "##", or [unused*]). All randomness uses dedicated generators, so the
training RNG stream (flow noise, batch order) is the same with or without SRA.
"""

import math

import torch
from torch.nn import functional as F

from src.vocab_proto import STOPWORDS

DEFAULTS = {"enabled": False, "rho": 0.15, "select": "recoverable", "augmenter": "self",
            "tau_fill": 1.0, "topk": 20, "with_flow_noise": False}
SELECT = ("recoverable", "random", "surprising")
AUGMENTERS = ("self", "external")


def settings(cfg):
    sra = {**DEFAULTS, **(cfg or {})}
    unknown = set(cfg or {}) - set(DEFAULTS) - {"early_stop", "diagnostics"}
    if unknown:
        raise ValueError(f"unknown sra keys: {sorted(unknown)}")
    if sra["select"] not in SELECT or sra["augmenter"] not in AUGMENTERS:
        raise ValueError("sra.select or sra.augmenter has an invalid value")
    if not 0 < sra["rho"] <= 0.5 or sra["tau_fill"] <= 0 or sra["topk"] < 1:
        raise ValueError("sra.rho, sra.tau_fill or sra.topk out of range")
    return sra


def vocab_tables(tokenizer, device):
    words = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    special = set(tokenizer.all_special_tokens)
    piece = torch.tensor([w.startswith("##") for w in words], device=device)
    banned = torch.tensor([w in special or w.startswith("##") or (w.startswith("[unused") and w.endswith("]"))
                           for w in words], device=device)
    stop = torch.tensor([w in STOPWORDS for w in words], device=device)
    return piece, banned, stop


class SelfRecoverableAug:
    def __init__(self, cfg, tokenizer, device, seed):
        self.cfg = settings(cfg)
        self.tokenizer, self.device = tokenizer, device
        self.mask_id = tokenizer.mask_token_id
        self.piece, self.banned, self.stop = vocab_tables(tokenizer, device)
        self.seed = seed
        self.cpu_gen = torch.Generator().manual_seed(seed + 7919)
        self.dev_gen = torch.Generator(device=device).manual_seed(seed + 7919)
        from transformers import BertForMaskedLM

        # Frozen pretrained MLM: the external augmenter and the D2 external encoder.
        self.external = BertForMaskedLM.from_pretrained("bert-base-uncased").to(device).eval().requires_grad_(False)
        self.last_stats = {}

    # ------------------------------------------------------------------ positions
    def eligible(self, ids, special):
        """Not special/padding, not a "##" piece, and not followed by a "##" piece."""
        is_piece = self.piece[ids]
        next_piece = torch.zeros_like(is_piece)
        next_piece[:, :-1] = is_piece[:, 1:]
        return ~special & ~is_piece & ~next_piece

    def counts(self, n_e):
        if n_e < 3:
            return 0, 0
        n_rep = max(1, round(self.cfg["rho"] * n_e))
        return n_rep, min(n_e, 2 * n_rep)

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def position_logits(self, teacher_model, ids, attention, rows, cols, augmenter=None):
        """Raw vocabulary logits at (rows, cols) for already masked ``ids``."""
        augmenter = augmenter or self.cfg["augmenter"]
        if augmenter == "self":
            hidden = teacher_model.backbone(inputs_embeds=teacher_model.get_input_embeddings()(ids),
                                            attention_mask=attention).last_hidden_state
            head = teacher_model.head
            return head.decoder(head.transform(hidden[rows, cols])).float()
        hidden = self.external.bert(input_ids=ids, attention_mask=attention).last_hidden_state
        return self.external.cls(hidden[rows, cols]).float()

    # ------------------------------------------------------------------ augmentation
    @torch.no_grad()
    def augment(self, teacher_model, ids, attention, special, views, select=None, augmenter=None,
                cpu_gen=None, dev_gen=None):
        """Return one augmented id tensor per view and statistics over all views."""
        select = select or self.cfg["select"]
        cpu_gen = cpu_gen or self.cpu_gen
        dev_gen = dev_gen or self.dev_gen
        batch = ids.shape[0]
        stacked = ids.repeat(views, 1)
        masked = stacked.clone()
        allowed = self.eligible(ids, special).cpu()
        plan = []  # (row, eligible positions, candidate positions, n_rep)
        for row in range(views * batch):
            positions = allowed[row % batch].nonzero().flatten()
            n_rep, n_cand = self.counts(len(positions))
            if n_rep == 0:
                plan.append((row, positions, positions[:0], 0))
                continue
            cand = positions[torch.randperm(len(positions), generator=cpu_gen)[:n_cand]]
            plan.append((row, positions, cand, n_rep))
        rows = torch.tensor([r for r, _, c, _ in plan for _ in c], dtype=torch.long)
        cols = torch.cat([c for _, _, c, _ in plan]) if len(rows) else torch.zeros(0, dtype=torch.long)
        out = stacked.clone()
        stats = {"n_eligible": sum(len(p) for _, p, _, _ in plan), "n_changed": 0, "s_cand": [], "s_sel": [],
                 "stop": 0, "rates": []}
        if len(rows):
            rows_d, cols_d = rows.to(self.device), cols.to(self.device)
            masked[rows_d, cols_d] = self.mask_id
            logits = self.position_logits(teacher_model, masked, attention.repeat(views, 1), rows_d, cols_d, augmenter)
            original = stacked[rows_d, cols_d]
            surprisal = -F.log_softmax(logits, dim=-1).gather(1, original[:, None]).squeeze(1)
            chosen, offset = [], 0
            for row, positions, cand, n_rep in plan:
                k = len(cand)
                if n_rep:
                    s = surprisal[offset:offset + k]
                    if select == "recoverable":
                        keep = torch.topk(-s, n_rep).indices
                    elif select == "surprising":
                        keep = torch.topk(s, n_rep).indices
                    else:
                        keep = torch.randperm(k, generator=cpu_gen)[:n_rep].to(self.device)
                    chosen.append(keep + offset)
                    stats["rates"].append(n_rep / len(positions))
                offset += k
            chosen = torch.cat(chosen)
            fill = logits[chosen].masked_fill(self.banned[None, :], float("-inf"))
            fill.scatter_(1, original[chosen][:, None], float("-inf"))
            values, indices = fill.topk(self.cfg["topk"], dim=-1)
            draw = torch.multinomial(F.softmax(values / self.cfg["tau_fill"], dim=-1), 1, generator=dev_gen)
            out[rows_d[chosen], cols_d[chosen]] = indices.gather(1, draw).squeeze(1)
            stats.update(n_changed=len(chosen), s_cand=surprisal.tolist(), s_sel=surprisal[chosen].tolist(),
                         stop=int(self.stop[original[chosen]].sum()))
        changed = out != stacked
        if int(changed.sum()) != stats["n_changed"]:
            raise RuntimeError("SRA replaced a different number of tokens than planned")
        return list(out.chunk(views, dim=0)), stats

    @staticmethod
    def summarize(stats):
        def mean(xs):
            return sum(xs) / len(xs) if xs else float("nan")

        return {"sra_mean_s_selected": mean(stats["s_sel"]), "sra_mean_s_cand": mean(stats["s_cand"]),
                "sra_stopword_frac": stats["stop"] / stats["n_changed"] if stats["n_changed"] else float("nan"),
                "sra_change_rate": stats["n_changed"] / stats["n_eligible"] if stats["n_eligible"] else float("nan"),
                "sra_rate_mean_planned": mean(stats["rates"])}

    # ------------------------------------------------------------------ diagnostics
    @torch.no_grad()
    def mlm_accuracy(self, teacher_model, sentences, augmenter=None, rate=0.15, seed=0, batch_size=64):
        """D1: token-level top-1 MLM accuracy with a fixed 15% random mask over non-special tokens."""
        gen = torch.Generator().manual_seed(seed)
        correct = total = 0
        for start in range(0, len(sentences), batch_size):
            enc = self.tokenizer(sentences[start:start + batch_size], padding=True, truncation=True, max_length=128,
                                 return_special_tokens_mask=True, return_tensors="pt")
            ids, attention = enc["input_ids"], enc["attention_mask"]
            candidates = (~enc["special_tokens_mask"].bool()) & attention.bool()
            pick = (torch.rand(ids.shape, generator=gen) < rate) & candidates
            rows, cols = pick.nonzero(as_tuple=True)
            if not len(rows):
                continue
            masked = ids.clone()
            masked[rows, cols] = self.mask_id
            logits = self.position_logits(teacher_model, masked.to(self.device), attention.to(self.device),
                                          rows.to(self.device), cols.to(self.device), augmenter)
            correct += int((logits.argmax(-1).cpu() == ids[rows, cols]).sum())
            total += len(rows)
        return correct / total

    @torch.no_grad()
    def encode_mean(self, model, sentences_ids, attention, external=False):
        if external:
            hidden = self.external.bert(input_ids=sentences_ids, attention_mask=attention).last_hidden_state
        else:
            hidden = model.backbone(inputs_embeds=model.get_input_embeddings()(sentences_ids),
                                    attention_mask=attention).last_hidden_state
        m = attention.unsqueeze(-1).float()
        return F.normalize((hidden * m).sum(1) / m.sum(1).clamp_min(1e-9), dim=-1)

    @torch.no_grad()
    def semantic_shift(self, teacher_model, sentences, seed=0, batch_size=64):
        """D2: cos(original, augmented) under the teacher embedding and external BERT mean pooling."""
        cpu_gen = torch.Generator().manual_seed(seed + 1)
        dev_gen = torch.Generator(device=self.device).manual_seed(seed + 1)
        cos_t, cos_e = [], []
        for start in range(0, len(sentences), batch_size):
            enc = self.tokenizer(sentences[start:start + batch_size], padding=True, truncation=True, max_length=128,
                                 return_special_tokens_mask=True, return_tensors="pt")
            ids, attention = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            special = enc["special_tokens_mask"].bool().to(self.device) | ~attention.bool()
            (aug,), _ = self.augment(teacher_model, ids, attention, special, 1, cpu_gen=cpu_gen, dev_gen=dev_gen)
            for external, bucket in ((False, cos_t), (True, cos_e)):
                a = self.encode_mean(teacher_model, ids, attention, external)
                b = self.encode_mean(teacher_model, aug, attention, external)
                bucket.extend((a * b).sum(-1).tolist())
        return {"d2_cos_teacher": sum(cos_t) / len(cos_t), "d2_cos_external": sum(cos_e) / len(cos_e)}

    @torch.no_grad()
    def examples(self, teacher_model, sentences, seed=0):
        """Markdown rows: original and each selection rule's augmentation (fixed generators)."""
        enc = self.tokenizer(sentences, padding=True, truncation=True, max_length=128,
                             return_special_tokens_mask=True, return_tensors="pt")
        ids, attention = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        special = enc["special_tokens_mask"].bool().to(self.device) | ~attention.bool()
        lines = []
        outs = {}
        for rule in SELECT:
            (aug,), _ = self.augment(teacher_model, ids, attention, special, 1, select=rule,
                                     cpu_gen=torch.Generator().manual_seed(seed + 2),
                                     dev_gen=torch.Generator(device=self.device).manual_seed(seed + 2))
            outs[rule] = aug
        for i, sentence in enumerate(sentences):
            lines.append(f"### {i + 1}\n\n- original: {sentence}")
            for rule in SELECT:
                tokens = self.tokenizer.convert_ids_to_tokens(outs[rule][i][attention[i].bool()].tolist())
                marked = [f"**{t}**" if t != o else t for t, o in
                          zip(tokens, self.tokenizer.convert_ids_to_tokens(ids[i][attention[i].bool()].tolist()))]
                text = " ".join(t for t in marked if t not in ("[CLS]", "[SEP]")).replace(" ##", "")
                lines.append(f"- {rule}: {text}")
            lines.append("")
        return "\n".join(lines) + "\n"
