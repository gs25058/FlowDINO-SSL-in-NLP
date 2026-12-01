"""Teacher-prototype cross entropy and independently weighted distribution penalties."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class TeacherEntropyController(nn.Module):
    """Adjust the teacher temperature so the per-sentence target entropy tracks a goal.

    log τ ← clamp(log τ + lr·(H* − H_ema)), H normalized by ln K_eff (allowed prototypes).
    Too sharp (H_ema < H*) raises τ; too soft lowers it. This is the per-sentence entropy
    only; the batch-marginal spread stays with centering. The value used at step s comes
    from updates through step s−1, like the center. No RNG is consumed.
    """

    def __init__(self, target, lr, ema, initial_temp, min_temp, max_temp):
        super().__init__()
        if not 0.0 < target < 1.0:
            raise ValueError("teacher_entropy_target is H*/ln K and must be in (0, 1)")
        if not (lr > 0 and 0.0 <= ema < 1.0 and 0.0 < min_temp <= initial_temp <= max_temp):
            raise ValueError("invalid teacher entropy controller settings")
        self.target, self.lr, self.ema = float(target), float(lr), float(ema)
        self.log_min, self.log_max = math.log(min_temp), math.log(max_temp)
        self.register_buffer("log_temp", torch.tensor(math.log(initial_temp), dtype=torch.float64))
        self.register_buffer("entropy_ema", torch.tensor(float("nan"), dtype=torch.float64))

    @property
    def temperature(self):
        return math.exp(self.log_temp.item())

    @torch.no_grad()
    def update(self, normalized_entropy):
        h = torch.as_tensor(normalized_entropy, dtype=torch.float64, device=self.log_temp.device)
        if torch.isnan(self.entropy_ema):
            self.entropy_ema.copy_(h)
        else:
            self.entropy_ema.mul_(self.ema).add_(h, alpha=1 - self.ema)
        self.log_temp.add_(self.lr * (self.target - self.entropy_ema)).clamp_(self.log_min, self.log_max)


class EntropyWordsTemperature(nn.Module):
    """Teacher temperature whose targets spread over about W* words: batch-mean H = ln W*.

    Each step solves H̄(τ) = ln W* for the centered (and masked) teacher scores by log-domain
    bisection on [τ_min, τ_max]; the entropy is increasing in τ. The used τ is a log-domain EMA
    of the solutions. τ_max defaults to the student temperature so the teacher never gets softer
    than the student. No RNG is consumed.
    """

    def __init__(self, words, min_temp, max_temp, beta=0.9, iterations=8):
        super().__init__()
        if not words > 1.0 or not 0.0 < min_temp < max_temp or not 0.0 <= beta < 1.0 or iterations < 1:
            raise ValueError("invalid entropy-words temperature settings")
        self.target = math.log(words)
        self.log_min, self.log_max = math.log(min_temp), math.log(max_temp)
        self.beta, self.iterations = float(beta), int(iterations)
        self.register_buffer("log_temp", torch.tensor(float("nan"), dtype=torch.float64))

    @torch.no_grad()
    def solve(self, scores):
        """Bisection τ (float) for already centered/masked scores (masked entries are −inf)."""
        lo, hi = self.log_min, self.log_max
        for _ in range(self.iterations):
            mid = (lo + hi) / 2
            log_p = F.log_softmax(scores / math.exp(mid), dim=-1)
            entropy = -(log_p.exp() * log_p.nan_to_num(neginf=0.0)).sum(dim=-1).mean()
            if entropy < self.target:
                lo = mid  # too sharp → hotter
            else:
                hi = mid
        return (lo + hi) / 2

    @torch.no_grad()
    def __call__(self, scores):
        solved = self.solve(scores)
        if torch.isnan(self.log_temp):
            self.log_temp.fill_(solved)
        else:
            self.log_temp.mul_(self.beta).add_(solved * (1 - self.beta))
        return math.exp(self.log_temp.item())


@torch.no_grad()
def sinkhorn_targets(scores, iterations, log_column_prior=None):
    """Sinkhorn-Knopp (DINOv2/SwAV): rows are sentences, columns allowed prototypes.

    Alternately give every prototype its target total mass and every row unit mass;
    returns row-stochastic targets. ``scores`` are logits already divided by τ.
    Column targets are uniform (1/K) unless ``log_column_prior`` (log-probabilities over
    the columns, summing to 1) is given. Log-domain, so sharp word logits never underflow
    a prototype column to zero.
    """
    n, k = scores.shape
    log_q = scores.double() - torch.logsumexp(scores.double().flatten(), dim=0)
    if log_column_prior is not None:
        log_c = log_column_prior.double().reshape(1, k)
    for _ in range(iterations):
        if log_column_prior is None:
            log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) - math.log(k)
        else:
            log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) + log_c
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True) - math.log(n)
    return torch.exp(log_q + math.log(n)).to(scores.dtype)


class DINOLoss(nn.Module):
    """CE(softmax((teacher−center)/τt), softmax(student/τs)), averaged over views.

    Targets use the previous center. Update it once, after forming the targets;
    neither the teacher nor the stored center receives gradients.

    Optional target shaping (all off unless configured; off is bit-identical):
    - ``set_target_mask``: prototypes outside the mask get zero target probability.
    - ``entropy_controller``: the teacher temperature follows a target entropy.
    - ``sinkhorn``: Sinkhorn-Knopp targets over [queue; batch] replace centering.
    - ``set_column_prior``: Sinkhorn column masses ∝ count^α instead of uniform.
    - ``hub_window``: logs how concentrated the recent target top-1 words are.
    """

    def __init__(self, logit_dim, center_momentum, entropy_controller=None,
                 sinkhorn_iterations=0, sinkhorn_queue=0, hub_window=0, entropy_words=None):
        super().__init__()
        self.center_momentum = center_momentum
        # Per-step bisection temperature (EntropyWordsTemperature); the trainer calls it.
        self.entropy_words = entropy_words
        self.register_buffer("center", torch.zeros(logit_dim))
        # None buffers are absent from state_dict until a mask or prior is set.
        self.register_buffer("target_mask", None)
        self.register_buffer("column_log_weight", None)
        self.entropy_controller = entropy_controller
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        if self.sinkhorn_iterations < 0 or sinkhorn_queue < 0 or hub_window < 0:
            raise ValueError("Sinkhorn iterations, queue size and hub window must be nonnegative")
        if self.sinkhorn_iterations:
            # Stale teacher logits, not checkpointed (size × K floats).
            self.register_buffer("queue", torch.zeros(int(sinkhorn_queue), logit_dim), persistent=False)
            self.queue_filled = 0
        self.hub_window = int(hub_window)
        if self.hub_window:
            # Ring buffer of recent target top-1 prototype ids (−1 = empty); diagnostics only.
            self.register_buffer("hub_ids", torch.full((self.hub_window,), -1, dtype=torch.long), persistent=False)
            self.hub_position = 0

    def set_column_prior(self, counts, alpha):
        """Sinkhorn column masses ∝ (count + 1)^α over allowed prototypes (α = 0 is uniform)."""
        if not self.sinkhorn_iterations:
            raise ValueError("a column prior needs Sinkhorn targets")
        counts = torch.as_tensor(counts, dtype=torch.float64, device=self.center.device)
        if counts.shape != self.center.shape or (counts < 0).any() or not 0.0 <= alpha <= 1.0:
            raise ValueError("column prior needs one nonnegative count per prototype and α in [0, 1]")
        self.column_log_weight = alpha * torch.log(counts + 1.0)

    def _log_column_prior(self, columns):
        if self.column_log_weight is None:
            return None
        weight = self.column_log_weight[columns]
        return weight - torch.logsumexp(weight, dim=0)

    @property
    def k_eff(self):
        return int(self.target_mask.sum()) if self.target_mask is not None else self.center.numel()

    def set_target_mask(self, allowed):
        allowed = torch.as_tensor(allowed, dtype=torch.bool, device=self.center.device)
        if allowed.shape != self.center.shape or not allowed.any():
            raise ValueError("target mask must cover every prototype and allow at least one")
        self.target_mask = allowed

    @property
    def sinkhorn_ready(self):
        # With few rows the equal-mass constraint spreads every sentence over K/N prototypes,
        # so centered targets are used until the queue is full.
        return bool(self.sinkhorn_iterations) and self.queue_filled >= self.queue.shape[0]

    @torch.no_grad()
    def _targets(self, teacher_logits, teacher_temp):
        if not self.sinkhorn_ready:
            scores = (teacher_logits - self.center) / teacher_temp
            if self.target_mask is not None:
                scores = scores.masked_fill(~self.target_mask, float("-inf"))
            return F.softmax(scores, dim=-1)
        columns = self.target_mask if self.target_mask is not None else torch.ones_like(self.center, dtype=torch.bool)
        # The newest rows sit at the end of the FIFO queue.
        stale = self.queue[self.queue.shape[0] - self.queue_filled:]
        stacked = torch.cat([stale, teacher_logits], dim=0)
        q = sinkhorn_targets(stacked[:, columns] / teacher_temp, self.sinkhorn_iterations,
                             self._log_column_prior(columns))[-len(teacher_logits):]
        p_t = torch.zeros_like(teacher_logits)
        p_t[:, columns] = q
        return p_t

    @torch.no_grad()
    def _push(self, teacher_logits):
        size = self.queue.shape[0]
        if size == 0:
            return
        rows = teacher_logits[-size:]
        self.queue.copy_(torch.cat([self.queue[len(rows):], rows], dim=0))
        self.queue_filled = min(size, self.queue_filled + len(rows))

    @torch.no_grad()
    def target_scores(self, teacher_logits):
        """Centered teacher scores with masked prototypes at −inf (the softmax target's input × τ)."""
        scores = teacher_logits.detach() - self.center
        if self.target_mask is not None:
            scores = scores.masked_fill(~self.target_mask, float("-inf"))
        return scores

    @torch.no_grad()
    def _record_hubs(self, p_t):
        ids = p_t.argmax(dim=-1)[-self.hub_window:]
        slots = (self.hub_position + torch.arange(len(ids), device=ids.device)) % self.hub_window
        self.hub_ids[slots] = ids
        self.hub_position = (self.hub_position + len(ids)) % self.hub_window

    @torch.no_grad()
    def hub_scalars(self, top=20):
        """Share of the recent target top-1 words taken by the `top` most frequent ones."""
        ids = self.hub_ids[self.hub_ids >= 0]
        counts = torch.bincount(ids, minlength=self.center.numel())
        return {"hub_top20_share": counts.topk(min(top, len(counts))).values.sum() / max(len(ids), 1),
                "hub_distinct_top1": (counts > 0).sum().float(),
                "hub_window_filled": torch.tensor(float(len(ids)))}

    def forward(
        self,
        teacher_logits,
        student_logits,
        teacher_temp,
        student_temp,
        update_center=True,
        view_weights=None,
    ):
        used_sinkhorn = self.sinkhorn_ready  # before this step pushes into the queue
        if (self.target_mask is None and self.entropy_controller is None
                and not self.sinkhorn_iterations):
            p_t = F.softmax((teacher_logits.detach() - self.center) / teacher_temp, dim=-1)
        else:
            p_t = self._targets(teacher_logits.detach(), teacher_temp)
        h_pt = -(p_t * torch.log(p_t.clamp_min(1e-12))).sum(dim=-1).mean()
        p_bar = p_t.mean(dim=0)
        h_p_bar = -(p_bar * torch.log(p_bar.clamp_min(1e-12))).sum()
        ce = [
            -(p_t * F.log_softmax(logits / student_temp, dim=-1)).sum(dim=-1).mean()
            for logits in student_logits
        ]
        if view_weights is None:
            loss = torch.stack(ce).mean()
        else:
            weights = torch.as_tensor(view_weights, device=ce[0].device, dtype=ce[0].dtype)
            if len(weights) != len(ce) or not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
                raise ValueError("invalid DINO view weights")
            loss = (torch.stack(ce) * weights).sum() / weights.sum()
        if update_center:
            with torch.no_grad():
                self.center.mul_(self.center_momentum).add_(
                    teacher_logits.mean(dim=0), alpha=1 - self.center_momentum
                )
                # Shaping state advances with the center: once per step, after the targets.
                if self.sinkhorn_iterations:
                    self._push(teacher_logits.detach())
                if self.entropy_controller is not None:
                    self.entropy_controller.update(h_pt / math.log(self.k_eff))
                if self.hub_window:
                    self._record_hubs(p_t)
        diagnostics = {
            "H_pt": h_pt.detach(),
            "KL_pt_ps": loss.detach() - h_pt.detach(),
            "H_p_bar_t": h_p_bar.detach(),
        }
        if self.target_mask is not None or self.entropy_controller is not None or self.sinkhorn_iterations:
            diagnostics["H_pt_norm_eff"] = h_pt.detach() / math.log(self.k_eff)
        if self.entropy_controller is not None:
            diagnostics["teacher_entropy_ema_norm"] = self.entropy_controller.entropy_ema.float()
        if self.entropy_words is not None:
            diagnostics["effective_words"] = h_pt.detach().exp()
        if self.sinkhorn_iterations:
            diagnostics["sinkhorn_active"] = torch.tensor(float(used_sinkhorn))
        if self.hub_window:
            diagnostics.update(self.hub_scalars())
        if view_weights is not None:
            diagnostics.update({f"L_DINO_view_{i+1}": value.detach() for i, value in enumerate(ce)})
        return loss, diagnostics


@dataclass
class CovarianceTerms:
    total: torch.Tensor
    mean: torch.Tensor
    cov: torch.Tensor


class CovIsoPenalty(nn.Module):
    """||μ||² + ||C/tr(C)−I/D||²_F on normalized student representations.

    Blend detached *previous* EMA with this view's differentiable moments,
    then update the buffers. Three views mean three sequential updates, also
    before the regularizer is activated. No extra factor D in the covariance.
    """

    def __init__(self, embed_dim, momentum):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("mu_ema", torch.zeros(embed_dim))
        self.register_buffer("m2_ema", torch.eye(embed_dim) / embed_dim)

    def forward(self, z) -> CovarianceTerms:
        dim, momentum = z.shape[-1], self.momentum
        batch_mu = z.mean(dim=0)
        batch_m2 = (z.t() @ z) / z.shape[0]
        mu = momentum * self.mu_ema.detach() + (1.0 - momentum) * batch_mu
        second = momentum * self.m2_ema.detach() + (1.0 - momentum) * batch_m2
        covariance = second - torch.outer(mu, mu)
        normalized = covariance / covariance.trace().clamp_min(1e-8)
        mean = mu.pow(2).sum()
        cov = (normalized - torch.eye(dim, device=z.device, dtype=z.dtype) / dim).pow(2).sum()
        self._update_ema(batch_mu.detach(), batch_m2.detach())
        return CovarianceTerms(mean + cov, mean, cov)

    @torch.no_grad()
    def _update_ema(self, batch_mu, batch_m2):
        self.mu_ema.mul_(self.momentum).add_(batch_mu, alpha=1.0 - self.momentum)
        self.m2_ema.mul_(self.momentum).add_(batch_m2, alpha=1.0 - self.momentum)


def combine_coviso(terms, lambda_mean, lambda_cov):
    # Keep λ·mean(mean_i+cov_i), including its rounding, for the equal-weight control.
    if lambda_mean == lambda_cov:
        return lambda_mean * torch.stack([t.total for t in terms]).mean()
    return (
        lambda_mean * torch.stack([t.mean for t in terms]).mean()
        + lambda_cov * torch.stack([t.cov for t in terms]).mean()
    )


def bottleneck_cosine_loss(teacher, students):
    """Mean across views and sentences; vectors are already normalized by the head."""
    target = teacher.detach()
    return torch.stack([(1 - (student * target).sum(dim=-1)).mean() for student in students]).mean()


@dataclass
class LossTerms:
    total: torch.Tensor
    dino: torch.Tensor
    mean: torch.Tensor
    cov: torch.Tensor
    lambda_mean: float
    lambda_cov: float
    active: bool
    diagnostics: dict
    bneck: torch.Tensor | None = None
    lambda_bneck: float = 0.0
    bneck_iso: CovarianceTerms | None = None
    lambda_bneck_iso: float = 0.0

    def scalars(self):
        mean, cov = self.mean.item(), self.cov.item()
        result = {
            "loss": self.total.item(),
            **{k: v.item() for k, v in self.diagnostics.items()},
            "L_DINO": self.dino.item(),
            "L_mean": mean,
            "L_cov": cov,
            "lambda_mean": self.lambda_mean,
            "lambda_cov": self.lambda_cov,
            "weighted_mean": self.lambda_mean * mean if self.active else 0.0,
            "weighted_cov": self.lambda_cov * cov if self.active else 0.0,
        }
        if self.bneck is not None:
            result.update(
                L_bneck=self.bneck.item(),
                bneck_cosine=1 - self.bneck.item(),
                lambda_bneck=self.lambda_bneck,
                weighted_bneck=self.lambda_bneck * self.bneck.item(),
            )
        if self.bneck_iso is not None:
            result["lambda_bneck_iso"] = self.lambda_bneck_iso
            for name in ("mean", "cov"):
                value = getattr(self.bneck_iso, name).item()
                result[f"L_bneck_iso_{name}"] = value
                result[f"weighted_bneck_iso_{name}"] = (
                    self.lambda_bneck_iso * value if self.active else 0.0
                )
        return result


class DINOObjective(nn.Module):
    """DINO + sentence iso, with optional cosine and independent bottleneck iso."""

    def __init__(self, cfg, embed_dim, logit_dim, bottleneck_dim=None):
        super().__init__()
        controller = None
        if "teacher_entropy_target" in cfg:
            # The controller owns τ_t: it replaces the warmup ramp and any late schedule.
            if "teacher_temp_late_ratio" in cfg or cfg.get("sinkhorn_iterations", 0):
                raise ValueError("teacher_entropy_target excludes the late temperature schedule and Sinkhorn")
            controller = TeacherEntropyController(
                cfg["teacher_entropy_target"],
                cfg.get("teacher_entropy_lr", 0.05),
                cfg.get("teacher_entropy_ema", 0.9),
                cfg.get("teacher_entropy_initial_temp", cfg["warmup_teacher_temp"]),
                cfg.get("teacher_temp_min", 0.01),
                cfg.get("teacher_temp_max", 10.0),
            )
        if "sinkhorn_prior_alpha" in cfg and not cfg.get("sinkhorn_iterations", 0):
            raise ValueError("sinkhorn_prior_alpha needs sinkhorn_iterations")
        words = None
        if "teacher_entropy_words" in cfg:
            # The solved temperature owns τ_t: no ramp, late schedule, feedback controller or Sinkhorn.
            if ("teacher_temp_late_ratio" in cfg or controller is not None
                    or cfg.get("sinkhorn_iterations", 0)):
                raise ValueError("teacher_entropy_words excludes other teacher-temperature mechanisms")
            words = EntropyWordsTemperature(
                cfg["teacher_entropy_words"],
                cfg.get("teacher_temp_min", 0.01),
                cfg.get("teacher_temp_max", cfg["student_temp"]),
                cfg.get("teacher_entropy_beta", 0.9),
            )
        self.dino = DINOLoss(
            logit_dim, cfg["center_momentum"], controller,
            cfg.get("sinkhorn_iterations", 0), cfg.get("sinkhorn_queue", 0), cfg.get("hub_window", 0),
            words,
        )
        self.covariance_space = cfg.get("cov_iso_space", "embedding")
        if self.covariance_space not in ("embedding", "bottleneck"):
            raise ValueError("cov_iso_space must be embedding or bottleneck")
        if self.covariance_space == "bottleneck" and bottleneck_dim is None:
            raise ValueError("bottleneck_dim is required for bottleneck covariance")
        covariance_dim = bottleneck_dim if self.covariance_space == "bottleneck" else embed_dim
        self.covariance = CovIsoPenalty(covariance_dim, cfg["cov_ema_momentum"])
        self.mean_weight, self.cov_weight = (
            float(cfg[f"cov_iso_{name}_lambda"]) for name in ("mean", "cov")
        )
        if any(not math.isfinite(v) or v < 0 for v in (self.mean_weight, self.cov_weight)):
            raise ValueError("component weights must be finite and nonnegative")
        self.start_step, self.student_temp = (
            cfg["cov_iso_start_step"],
            cfg["student_temp"],
        )
        self.view_weights = cfg.get("view_weights")
        self.covariance_view = cfg.get("cov_iso_view")
        if self.covariance_view is not None and self.covariance_view != 0:
            raise ValueError("single-view covariance is restricted to solo B view 0")
        self.bneck_weight = float(cfg.get("bneck_cosine_lambda", 0.0))
        if not math.isfinite(self.bneck_weight) or self.bneck_weight < 0:
            raise ValueError("bneck_cosine_lambda must be finite and nonnegative")
        self.record_bneck = "bneck_cosine_lambda" in cfg
        self.bneck_iso_weight = float(cfg.get("bneck_iso_lambda", 0.0))
        if not math.isfinite(self.bneck_iso_weight) or self.bneck_iso_weight < 0:
            raise ValueError("bneck_iso_lambda must be finite and nonnegative")
        if self.bneck_iso_weight > 0 and bottleneck_dim is None:
            raise ValueError("bottleneck_dim is required for bottleneck isotropy")
        # Independent moments; share the baseline's momentum and activation step.
        # At zero, do not allocate buffers or touch the existing computation graph.
        self.bneck_covariance = (
            CovIsoPenalty(bottleneck_dim, cfg["cov_ema_momentum"])
            if self.bneck_iso_weight > 0
            else None
        )

    def forward(
        self,
        teacher_logits,
        student_embeddings,
        student_logits,
        step,
        teacher_temp,
        *,
        teacher_bottleneck=None,
        student_bottlenecks=None,
    ) -> LossTerms:
        regularized = (
            student_bottlenecks if self.covariance_space == "bottleneck" else student_embeddings
        )
        if regularized is None:
            raise ValueError("bottleneck covariance requires cached student bottlenecks")
        if self.covariance_view is not None:
            regularized = regularized[:1]
        terms = [self.covariance(z) for z in regularized]
        dino, diagnostics = self.dino(
            teacher_logits, student_logits, teacher_temp, self.student_temp,
            **({"view_weights": self.view_weights} if self.view_weights is not None else {})
        )
        mean = torch.stack([t.mean for t in terms]).mean()
        cov = torch.stack([t.cov for t in terms]).mean()
        active = step >= self.start_step
        total = dino + combine_coviso(terms, self.mean_weight, self.cov_weight) if active else dino
        bneck = None
        if self.record_bneck:
            if teacher_bottleneck is None or student_bottlenecks is None:
                raise ValueError(
                    "bottleneck experiment requires cached teacher and student bottlenecks"
                )
            if self.bneck_weight > 0:
                bneck = bottleneck_cosine_loss(teacher_bottleneck, student_bottlenecks)
                total = total + self.bneck_weight * bneck
            else:
                with torch.no_grad():
                    bneck = bottleneck_cosine_loss(teacher_bottleneck, student_bottlenecks)
        bneck_iso = None
        if self.bneck_covariance is not None:
            if student_bottlenecks is None:
                raise ValueError("bottleneck isotropy requires cached student bottlenecks")
            iso_terms = [self.bneck_covariance(b) for b in student_bottlenecks]
            bneck_iso = CovarianceTerms(
                **{
                    name: torch.stack([getattr(t, name) for t in iso_terms]).mean()
                    for name in ("total", "mean", "cov")
                }
            )
            if active:
                total = total + self.bneck_iso_weight * bneck_iso.total
        return LossTerms(
            total,
            dino,
            mean,
            cov,
            self.mean_weight,
            self.cov_weight,
            active,
            diagnostics,
            bneck,
            self.bneck_weight,
            bneck_iso,
            self.bneck_iso_weight,
        )


def backbone_grad_norm(loss, parameters):
    """Read a norm without changing .grad, optimizer state, RNG, or EMA."""
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    squares = [g.detach().float().square().sum() for g in grads if g is not None]
    return torch.stack(squares).sum().sqrt().item() if squares else 0.0


def batch_kl_diagnostic(student_logits, student_temp, n_pairs=256):
    """Random symmetric-KL pairs. Call at the fixed logging cadence: it consumes RNG."""
    probs = F.softmax(torch.cat(student_logits, dim=0) / student_temp, dim=-1)
    log_probs = torch.log(probs.clamp_min(1e-12))
    n = probs.shape[0]
    i = torch.randint(0, n, (n_pairs,), device=probs.device)
    j = torch.randint(0, n, (n_pairs,), device=probs.device)
    kl_ij = (probs[i] * (log_probs[i] - log_probs[j])).sum(dim=-1)
    kl_ji = (probs[j] * (log_probs[j] - log_probs[i])).sum(dim=-1)
    return ((kl_ij + kl_ji) / 2).mean()
