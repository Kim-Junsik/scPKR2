"""One stage. Flow matching in observable space, on training combinations only.

    source   p0 = Phi(x_ctrl + sum_a w_a)      the additive move is already done
    target   p1 = Phi(x_S)                     real cells of the condition
    couple   minibatch UOT(p0, p1)             in observable space
    field    v(p) = B_S p                      linear AND autonomous
    endpoint exp(B_S) p0                       exact, one matrix_exp, whole batch

WHAT IS TRAINED ON: TRAINING COMBINATIONS ONLY. A single perturbation's prediction is
the additive component, which is closed form and has nothing to learn, so single
conditions enter only through the ridge fit. That is not a limitation to work around -
it is why the single block cannot be damaged, and it is the block where both published
models lose to a closed-form fit (over 5 folds of Norman's combination holdout, ridge
1.416 against scDFM's 1.619 and scPKFM's 1.754).

THE FIELD IS AUTONOMOUS. Flow matching is unchanged - same interpolant, same coupling -
but one operator has to work at every point on the path, which is what makes this an ODE
rather than a field fitted to an interpolant. The endpoint is then closed form, so it can
be a statement about the WHOLE BATCH: scPKFM needed RK4 and could only afford a single
mean point, and its own plan recorded the batch version as the one untried item with a
measured bound of 0.20-0.26.

FOUR TERMS, and what each is for:

  fm            the field along the path. Shapes the operator's direction.
  endpoint      exp(B_S) p0 against p1, in OBSERVABLE space. The flow map, exactly.
  gene_endpoint the decoded prediction's mean against the condition's mean, in GENE
                space. THIS TERM IS THE REPORTED METRIC, so it is the one loss that
                cannot be mismatched with what is scored - scPKFM's endpoint lived in a
                latent space and the mismatch was measured, with the conditions it
                supervised most directly coming out worst.
  head          the likelihood of the real cells under the predicted distribution.
                Trains the gate and the dispersion; it cannot move the mean, because the
                head is mean-preserving by construction.

READING `residual_cos` AS AN EXPECTED L2. If the predicted residual has cosine rho with
the true one and norm ratio k, the remaining error is

    L2 = ||r|| * sqrt(1 - 2 k rho + k^2)

which is minimised at k = rho and gives ||r|| * sqrt(1 - rho^2). Since ||r|| IS the
additive baseline's L2 - its error is exactly the residual it leaves - that turns a
diagnostic into a prediction, and it sets the requirement exactly: passing scDFM on
Table 3 needs sqrt(1 - rho^2) <= 1.6567 / 1.8577, i.e. rho >= 0.4525.

A 12-epoch cpu smoke run reached rho = 0.5484 with k = 0.154, so L2 1.8577 -> 1.7761
where optimal scaling of the SAME residual would have given 1.5536. The direction is
therefore already better than required and the SCALE is what is missing - and the reason
is visible in the loss trace: fm sat at 1.67 and endpoint at 1.51 without moving, because
both ask a single shared linear operator to carry one cell to one other cell, which it
cannot do. They saturate and dominate the gradient while the term that owns the mean
displacement is outweighed.

THE WEIGHTS ARE THEREFORE NOT SETTLED, and they must not be settled on the numbers above:
those are TEST conditions, measured to check that the machinery runs. Selecting weights
against them is exactly what scPKFM did for three weeks. They belong to
scripts/dev_queue.py and the pre-registered rule in scripts/dev_score.py.

GENE-SPACE LOSSES USE EVERY MODELLED GENE, never scdfm_eval_genes. That function reads
the TEST cells to choose its 1,000 - that is scDFM's protocol and reproducing it is right
for scoring - so training on those genes would be a leak.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..eval.scdfm_metrics import median_sigmas, mmd2_unbiased_multi_sigma
from .coupling import sample_pairs
from .virtual import VirtualSets


def trainable_conditions(data, stats, train_conditions: list[str],
                         additive_weights: np.ndarray, pert_index: dict) -> list[str]:
    """Training COMBINATIONS with cells and a usable additive source.

    A combination whose perturbations the ridge could not cover has an all-zero w_a, so
    its additive source is the control cell unshifted and the operator would be asked to
    produce the whole displacement for that one condition alone. Excluded rather than
    trained on, and counted so the log says how many.
    """
    naming = data.naming
    out = []
    for condition in train_conditions:
        if not naming.is_double(condition) or condition not in data.rows:
            continue
        if not stats.has(condition):
            continue
        indices = [pert_index[g] for g in naming.genes(condition)]
        if not all(np.abs(additive_weights[i]).sum() > 0 for i in indices):
            continue
        out.append(condition)
    return out


def train_conditions_used(data, stats, train_conditions: list[str]) -> list[str]:
    """The conditions train() steps through, in the order it holds them."""
    return [c for c in train_conditions
            if stats.has(c) and c != data.control_condition]


def appearance_counts(data, conditions: list[str]) -> dict[int, int]:
    """perturbation index -> how many of `conditions` it appears in. The shrinkage's n_a."""
    counts: dict[int, int] = {}
    for condition in conditions:
        for pert in {data.pert_index[g] for g in data.naming.genes(condition)}:
            counts[pert] = counts.get(pert, 0) + 1
    return counts


@torch.no_grad()
def condition_means(data, stats, conditions: list[str], device: str) -> dict:
    """m_S per condition, on the device. Constants: cached once, never refitted."""
    return {c: torch.as_tensor(stats.mean[c], dtype=torch.float32, device=device)
            for c in conditions}


def bridge_interpolant(p0: torch.Tensor, p1: torch.Tensor, sigma: float
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """(p_t, u_t): a point on the path from p0 to p1 and the velocity FM regresses on.

    docs/DESIGN_HYBRID.md 2. sigma = 0 is the straight path with t ~ U(0, 1), drawn
    exactly as before. sigma > 0 is a Brownian bridge - the interpolant and conditional
    velocity of Tong et al.'s SB-CFM - with t kept off the ends, where the bridge's
    velocity term divides by sqrt(t(1 - t)):

        p_t = (1 - t) p0 + t p1 + sigma sqrt(t(1 - t)) eps
        u_t = (p1 - p0) + sigma (1 - 2t) / (2 sqrt(t(1 - t))) eps

    A control cell and a perturbed cell are different cells, so p1 - p0 is mostly their
    individual difference. The bridge makes that difference noise to be averaged over
    instead of a target to be fitted (FINDINGS 18: the deterministic loss sat at 1.79).
    """
    t = torch.rand(p0.shape[0], 1, device=p0.device, dtype=p0.dtype)
    if sigma <= 0:
        return (1.0 - t) * p0 + t * p1, p1 - p0
    t = 0.01 + 0.98 * t
    eps = torch.randn_like(p0)
    root = torch.sqrt(t * (1.0 - t))
    p_t = (1.0 - t) * p0 + t * p1 + sigma * root * eps
    return p_t, (p1 - p0) + sigma * (1.0 - 2.0 * t) / (2.0 * root) * eps


class MetricTargets:
    """The constants the pearson and discrim terms compare a predicted mean against.

    Built once from the training conditions' means. `scale` is their mean squared
    (centred) effect, so a weight on either term is on gene_endpoint_weight's scale.
    """

    def __init__(self, data, stats, means: dict, tau: float, device: str):
        self.names = list(means)
        self.row = {c: i for i, c in enumerate(self.names)}
        self.targets = torch.stack([means[c] for c in self.names])            # [C, G]
        self.control = torch.as_tensor(stats.control, dtype=torch.float32,
                                       device=device)
        effects = self.targets - self.control
        self.raw_effects = effects
        centred = effects - effects.mean(dim=1, keepdim=True)
        self.effects = centred
        self.scale = float(centred.square().sum(dim=1).mean())
        # cell-eval's DS leaves the perturbed genes themselves out of the distance:
        # a CRISPRa target moves by several log units and would decide every ranking.
        column = {str(g): j for j, g in enumerate(data.gene_names)}
        self.keep = {}
        for c in self.names:
            mask = torch.ones(self.targets.shape[1], dtype=torch.bool, device=device)
            for g in data.naming.genes(c):
                if g in column:
                    mask[column[g]] = False
            self.keep[c] = mask
        # The sigmoid's width, fixed once: a share of the typical distance between two
        # training conditions, so the term neither saturates nor goes flat as it trains.
        with torch.no_grad():
            distances = torch.cdist(self.targets, self.targets, p=1) / self.targets.shape[1]
            off = distances[~torch.eye(len(self.names), dtype=torch.bool, device=device)]
            self.width = max(float(off.median()) * tau, 1e-8)

    def pearson(self, mu_hat: torch.Tensor, condition: str) -> torch.Tensor:
        """1 - Pearson(mu_hat - m_ctrl, m_S - m_ctrl), over every modelled gene."""
        delta = mu_hat - self.control
        delta = delta - delta.mean()
        target = self.effects[self.row[condition]]
        cosine = (delta * target).sum() / (delta.norm() * target.norm()).clamp_min(1e-12)
        return 1.0 - cosine

    def size(self, mu_hat: torch.Tensor, condition: str) -> torch.Tensor:
        """(log ||mu_hat - m_ctrl|| - log ||m_S - m_ctrl||)^2, the perturbed genes left
        out (a CRISPRa target moves by several log units and would be the whole norm).

        Only the size of the effect, never its direction: zero for any prediction of the
        right norm. The squared error the gene term charges is smallest, when the
        direction is uncertain, for an effect SHORTER than the real one, so on its own it
        compresses; this term charges a factor of two too small what it charges a factor
        of two too large.
        """
        keep, row = self.keep[condition], self.row[condition]
        predicted = (mu_hat - self.control)[keep].norm()
        real = self.raw_effects[row][keep].norm()
        floor = 1e-6 * max(self.scale, 1e-12) ** 0.5
        return (torch.log(predicted + floor) - torch.log(real + floor)).square()

    def discrim(self, mu_hat: torch.Tensor, condition: str) -> torch.Tensor:
        """Soft rank of the true condition among the training conditions, 0 = best."""
        keep, row = self.keep[condition], self.row[condition]
        distance = (mu_hat[keep] - self.targets[:, keep]).abs().mean(dim=1)   # [C]
        others = torch.cat([distance[:row], distance[row + 1:]])
        return torch.sigmoid((distance[row] - others) / self.width).mean()


def train(model, data, stats, train_conditions: list[str], config: dict,
          device: str, rng: np.random.Generator, log, run_dir: str | None = None) -> dict:
    """The whole of training. Returns the last epoch's loss parts."""
    train_cfg = config["train"]
    # EVERY condition is trainable now. v2 had to skip a combination whose perturbation
    # the ridge could not cover, because its prediction would then be missing a term it
    # could not supply. Here a perturbation's embedding is learned from whatever
    # conditions contain it, so there is nothing to be uncovered BY.
    conditions = train_conditions_used(data, stats, train_conditions)
    if not conditions:
        raise SystemExit("no trainable condition in this fold")
    skipped = sum(1 for c in train_conditions
                  if data.naming.is_double(c) and c not in conditions)
    log(f"  training on {len(conditions)} combinations"
        + (f" ({skipped} skipped: a perturbation the ridge does not cover)"
           if skipped else ""))

    means = condition_means(data, stats, conditions, device)
    control = data.cells(data.control_condition)
    batch = int(train_cfg["batch_size"])
    fm_weight = float(train_cfg["fm_weight"])
    endpoint_weight = float(train_cfg["endpoint_weight"])
    fm_sigma = float(train_cfg.get("fm_sigma", 0.0))
    gene_weight = float(train_cfg["gene_endpoint_weight"])
    mmd_weight = float(train_cfg["mmd_weight"])
    # docs/DESIGN_PRIOR.md: what the dense branch beside a KEGG backbone pays per unit of
    # squared weight. Zero, and skipped, for every model without that branch.
    residual_weight = (float(config["model"].get("generator_residual_penalty", 0.0))
                       if getattr(model.modulation, "residual", None) is not None else 0.0)
    if mmd_weight > 0:
        log("  [warn] mmd_weight > 0: scPKFM measured its MMD estimate at NOISE LEVEL "
            "at weight 10. It has to earn this on the validation folds.")
    pearson_weight = float(train_cfg.get("pearson_weight", 0.0))
    discrim_weight = float(train_cfg.get("discrim_weight", 0.0))
    size_weight = float(train_cfg.get("size_weight", 0.0))
    metric = None
    if pearson_weight > 0 or discrim_weight > 0 or size_weight > 0:
        if len(means) < 2 and discrim_weight > 0:
            raise SystemExit("discrim_weight needs at least two training conditions")
        metric = MetricTargets(data, stats, means, float(train_cfg.get("discrim_tau", 0.1)),
                               device)
        log(f"  metric terms: pearson {pearson_weight:g}, discrim {discrim_weight:g}, "
            f"size {size_weight:g} "
            f"(x mean squared effect {metric.scale:.4f}; discrim width {metric.width:.5f} "
            f"over {len(metric.names)} training conditions)")

    # config.py: false is every run to date; true pairs the hurdle with the OT draw.
    head_on_pairs = bool(train_cfg.get("head_on_pairs", False))
    if head_on_pairs:
        log("  hurdle likelihood on the OT pairs (train.head_on_pairs)")

    shrink_weight = float(train_cfg.get("shrink_weight", 0.0))
    shrink_counts = shrink_members = None
    if shrink_weight > 0:
        if not model.has_generators:
            raise SystemExit("train.shrink_weight needs model.response=generator: it "
                             "shrinks the generators")
        shrink_counts = appearance_counts(data, conditions)
        shrink_members = sorted(shrink_counts)
        once = sum(1 for n in shrink_counts.values() if n == 1)
        log(f"  shrink: weight {shrink_weight:g} over {len(shrink_members)} perturbations "
            f"({once} in one training condition only)")

    virtual_weight = float(train_cfg.get("virtual_weight", 0.0))
    virtual = None
    if virtual_weight > 0:
        virtual = VirtualSets(data, stats, conditions, config, device, log)

    optimiser = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]),
                                  weight_decay=float(train_cfg["weight_decay"]))
    # The average of the weights along the trajectory, not of their gradients. None
    # turns it off and the run behaves exactly as before.
    ema_decay = train_cfg["ema_decay"]
    ema = None
    if ema_decay is not None:
        ema_decay = float(ema_decay)
        ema = {name: parameter.detach().clone()
               for name, parameter in model.named_parameters()}

    scheduler = None
    if train_cfg["lr_cosine"]:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=int(train_cfg["epochs"]),
            eta_min=float(train_cfg["lr_min"]))
        log(f"  lr schedule: cosine {train_cfg['lr']:g} -> {train_cfg['lr_min']:g} "
            f"over {train_cfg['epochs']} epochs")

    coupling_stats: dict = {}
    parts: dict = {}
    started = time.time()
    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        order = rng.permutation(len(conditions))
        if train_cfg["max_steps_per_epoch"]:
            order = order[:int(train_cfg["max_steps_per_epoch"])]
        totals = {k: [] for k in ("loss", "fm", "endpoint", "gene", "head", "mmd",
                                  "residual", "pearson", "discrim", "size", "shrink",
                                  "virtual")}
        # Once per epoch: the average moves slowly, and it is held fixed (detached) anyway.
        centre = (model.modulation.mean_generator(shrink_members)
                  if shrink_weight > 0 else None)

        for index in order:
            condition = conditions[index]
            perturbations = [data.pert_index[g]
                             for g in data.naming.genes(condition)]
            target_cells = data.cells(condition)
            source = control[rng.choice(control.shape[0],
                                        size=min(batch, control.shape[0]),
                                        replace=False)]
            target = target_cells[rng.choice(target_cells.shape[0],
                                             size=min(batch, target_cells.shape[0]),
                                             replace=False)]
            x_source = torch.as_tensor(source, device=device)
            x_target = torch.as_tensor(target, device=device)

            p0 = model.source_observables(x_source, perturbations)
            p1 = model.observables(x_target)
            # Indices, not rows: the pair is needed in observable space for the field and
            # in gene space for the head, and re-deriving one from the other is how the
            # two drift apart.
            rows, columns = sample_pairs(p0, p1, train_cfg["coupling"],
                                         float(train_cfg["uot_reg"]),
                                         float(train_cfg["uot_reg_marginal"]),
                                         rng, stats=coupling_stats,
                                         stop_thr=float(train_cfg["uot_stop_thr"]))
            p0c, p1c = p0[rows], p1[columns]
            x_target_c = x_target[columns]
            # With learned coordinates FM and the endpoint act on [Phi; z]; the pairing
            # above stays on Phi alone, so it is not chasing an encoder that moves while
            # it trains (docs/DESIGN_HYBRID.md 1).
            if getattr(model, "latent", None) is not None and model.has_generators and (
                    fm_weight > 0 or endpoint_weight > 0):
                p0c = model.coordinates(x_source)[rows]
                p1c = model.coordinates(x_target)[columns]

            loss = torch.zeros((), device=device)

            # The observable-space terms supervise the generators, and stage 1 has
            # none. Running them against a model without generators is not a cheaper
            # version of training - there is nothing on the other end of the gradient.
            # With generators they are what makes the operator path a statement about
            # the observables' dynamics rather than a bottleneck feature.
            if fm_weight > 0 and model.has_generators:
                # One t PER SAMPLE. A single scalar for the batch gives the time axis one
                # sample per step, so [0, 1] is covered sparsely; scPKFM measured the
                # consequence as a predicted displacement 72 % of the true one.
                p_t, target = bridge_interpolant(p0c, p1c, fm_sigma)
                fm = torch.nn.functional.mse_loss(
                    model.modulation.velocity(p_t, perturbations), target)
                loss = loss + fm_weight * fm
                totals["fm"].append(float(fm))

            if endpoint_weight > 0 and model.has_generators:
                end = torch.nn.functional.mse_loss(
                    model.modulation.flow(p0c, perturbations), p1c)
                loss = loss + endpoint_weight * end
                totals["endpoint"].append(float(end))

            # The prediction. One call: the head's parameters and the mean come from
            # the same forward pass, where v2 recomputed the head from the mean.
            params = model(x_source, perturbations)
            predicted_mean = params["mean"]

            if gene_weight > 0:
                # SQUARED NORM, not a per-gene mean. The reported metric is
                # ||mu_hat - mu||_2, so its loss is the squared norm; dividing by the
                # 5,000 genes made this term 5e-4 against the observable-space terms'
                # 1.6, i.e. three orders down, and the one loss that IS the metric had
                # no influence on the gradient at all. Measured that way in the first
                # smoke run: residual_cos reached +0.31 while L2 moved +0.0018, because
                # nothing was asking the residual to have the right SCALE.
                #
                # Every modelled gene, never scdfm_eval_genes - that function reads the
                # test cells to pick its 1,000.
                gene = (predicted_mean.mean(dim=0) - means[condition]).square().sum()
                loss = loss + gene_weight * gene
                totals["gene"].append(float(gene))

            if metric is not None:
                mu_hat = predicted_mean.mean(dim=0)
                if pearson_weight > 0:
                    pearson = metric.pearson(mu_hat, condition)
                    loss = loss + pearson_weight * metric.scale * pearson
                    totals["pearson"].append(float(pearson))
                if discrim_weight > 0:
                    discrim = metric.discrim(mu_hat, condition)
                    loss = loss + discrim_weight * metric.scale * discrim
                    totals["discrim"].append(float(discrim))
                if size_weight > 0:
                    size = metric.size(mu_hat, condition)
                    loss = loss + size_weight * metric.scale * size
                    totals["size"].append(float(size))

            # The model is per cell (no batch statistics), so the prediction for the
            # paired control cells is a row selection of the one already made.
            head_params = params
            if head_on_pairs:
                head_params = {k: v[rows] if torch.is_tensor(v) and v.dim() > 0
                               and v.shape[0] == x_source.shape[0] else v
                               for k, v in params.items()}
            head_loss, head_parts = model.head.loss(head_params, x_target_c)
            loss = loss + head_loss
            totals["head"].append(float(head_loss))

            if virtual is not None:
                # The same control cells, a set nobody measured, its composed target.
                # On gene_endpoint_weight's scale, so 1 charges an unseen set what a
                # training condition's mean is charged.
                members, composed = virtual.draw()
                unseen = model(x_source, members)["mean"].mean(dim=0)
                unseen = (unseen - composed).square().sum()
                loss = loss + virtual_weight * gene_weight * unseen
                totals["virtual"].append(float(unseen))

            if residual_weight > 0:
                penalty = model.modulation.residual_penalty(perturbations)
                loss = loss + residual_weight * penalty
                totals["residual"].append(float(penalty))

            if shrink_weight > 0:
                shrink = model.modulation.shrink_penalty(perturbations, centre,
                                                         shrink_counts)
                loss = loss + shrink_weight * shrink
                totals["shrink"].append(float(shrink))

            if mmd_weight > 0:
                realised = model.head.point_estimate(params)
                sigmas = median_sigmas(x_target_c, scales=(0.5, 1.0, 2.0, 4.0))
                mmd = mmd2_unbiased_multi_sigma(realised, x_target_c, sigmas)
                loss = loss + mmd_weight * mmd
                totals["mmd"].append(float(mmd))

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            if train_cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               float(train_cfg["grad_clip"]))
            optimiser.step()
            totals["loss"].append(float(loss))
            if ema is not None:
                # One step of the average, after the parameters have moved. SGD with a
                # stochastic coupling does not converge to a point, it wanders in a
                # region, and which point in that region a run stops at is most of the
                # variance measured here: ComboSciPlex's spread across seeds is 0.306,
                # of which the initialisation explains 39 % and the batch order and the
                # OT plan the rest. Averaging over the trajectory is aimed at that 61 %.
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        ema[name].mul_(ema_decay).add_(parameter.detach(),
                                                       alpha=1.0 - ema_decay)

        if scheduler is not None:
            scheduler.step()

        # The fallback is counted, not silent. scPKFM's used to be, and a reg too small
        # for the cost scale made it fire on every batch (600/600 without cost
        # normalisation at reg 0.1) while the run looked healthy.
        plans = max(coupling_stats.get("plans", 0), 1)
        share = coupling_stats.get("fallbacks", 0) / plans
        parts = {k: float(np.mean(v)) for k, v in totals.items() if v}
        if (epoch + 1) % max(1, int(train_cfg["epochs"]) // 40) == 0 or epoch == 0:
            extra = "".join(f"  {k} {parts[k]:.5f}" for k in
                            ("fm", "endpoint", "gene", "head", "mmd", "residual",
                             "pearson", "discrim", "size", "shrink", "virtual")
                            if k in parts)
            log(f"  epoch {epoch + 1:4d}/{train_cfg['epochs']}  "
                f"loss {parts.get('loss', float('nan')):.5f}{extra}  "
                f"| {_scale_report(model, perturbations)}"
                f"  fallback {share:.1%}")
        if share > float(train_cfg["coupling_fallback_max"]):
            raise SystemExit(
                f"coupling fell back to random pairing on {share:.1%} of batches, over "
                f"train.coupling_fallback_max={train_cfg['coupling_fallback_max']}. The "
                f"plan is degenerate - usually uot_reg too small for the cost scale - and "
                f"training on random pairs is the one thing this method must not do.")

        if run_dir and train_cfg["save_every"] and (epoch + 1) % int(train_cfg["save_every"]) == 0:
            import os
            # ONE FILE PER EPOCH, not one file overwritten. How long to train is a
            # hyperparameter and it has to be chosen on validation, not assumed: at 400
            # epochs ComboSciPlex scores 1.9101 and norman 1.4955, and at 2,500 they are
            # 1.4900 and 1.7041 - the two datasets move in OPPOSITE directions. Keeping
            # every checkpoint turns one validation run into the whole epoch curve
            # instead of one point on it.
            torch.save({"model": model.state_dict(), "config": config,
                        "epoch": epoch + 1},
                       os.path.join(run_dir, f"checkpoint_e{epoch + 1:05d}.pt"))

    if ema is not None:
        # The averaged weights REPLACE the final ones, so everything downstream - the
        # checkpoint, the evaluation, the export - sees one model and there is no
        # question of which was reported.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(ema[name])
        log(f"  weights replaced by their EMA (decay {ema_decay})")

    log(f"  trained in {time.time() - started:.1f}s")
    return parts


def _scale_report(model, perturbations: list[int]) -> str:
    """What to watch while this trains. Each response module knows its own."""
    return model.modulation.report(perturbations)
