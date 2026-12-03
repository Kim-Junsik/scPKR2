"""The learned additive component: mu(x, S) = x * exp(u) + softplus(v).

WHAT THIS REPLACES. v2 predicted `x + sum_a w_a`, where w_a was a free gene-space vector
fitted in closed form by ridge and added to EVERY cell identically. Two measured defects
came out of that one choice.

  The learned part had nothing to do where it mattered most. The closed form carried
  88 % of the signal, and on Table 2 Single - the block where v2 scored best - the
  learned residual contributed exactly 0.000, because an interaction term is defined on
  pairs and a single perturbation has none.

  A population-level shift added to a cell where the gene is already zero goes negative,
  and 41 % of entries are exactly zero. 33.8 % of ComboSciPlex's per-cell predictions
  came out negative. Expression cannot be negative, so no non-negative realisation can
  reproduce them: flooring the predictions at zero and averaging scores 2.4226 against
  1.6220 for the mean itself, so non-negativity alone costs 0.80 there.

WHY THIS FORM. The two terms do different jobs and neither can produce a negative.

  x * exp(u)     modulates what is already expressed. exp is positive, so a gene at zero
                 stays at zero - the move that generated every negative in v2 is not
                 representable here.
  softplus(v)    turns a gene on. Positive by construction.

mu >= 0 holds by construction, so there is no clamp, no cap, and no post-hoc correction -
the three devices v2 needed and that each cost accuracy.

WHY ADDITIVITY SURVIVES, IN THE EMBEDDING. Dropping the additive structure entirely is a
measured failure path, not a hypothetical one: scDFM (1.7043) and CellFlow (1.7064) learn
the whole response and both lose to closed-form ridge (1.6690). The inductive bias is
right; only its location moves. e_S = sum_a e_a adds in the embedding, and what that sum
does to a cell is then computed jointly, which `w_A + w_B` could not do.

WHERE THIS CAN LOSE. ridge fits a free 5,000-dimensional vector per perturbation and does
it optimally. An embedding through a decoder is less expressive than that, so this wins
only if seeing the cell is worth more than the expressiveness it gives up. It is a
hypothesis; docs/DESIGN.md C1 is where it gets settled.
"""
import numpy as np
import torch
from torch import nn


def rescale_effect(params: dict, x: torch.Tensor, scale: float,
                   bound_mean: bool, shift: torch.Tensor | None = None) -> dict:
    """The same prediction with its change from the control cell multiplied by `scale`,
    plus `shift` ([G], the same for every cell) when given.

    mean -> x + scale (mean - x) + shift, clipped at 0, and at the ceiling when the model
    bounds its mean. q and the magnitude are then rebuilt the way assemble_output builds
    them, so q still covers mean / ceiling and every gate realises a cell whose mean is the
    new one.
    """
    ceiling = params["ceiling"]
    mean = x + scale * (params["mean"] - x)
    if shift is not None:
        mean = mean + shift
    mean = mean.clamp(min=0.0)
    if bound_mean:
        mean = torch.minimum(mean, ceiling)
    q = torch.maximum(params["q"], (mean / ceiling).clamp(max=1.0 - 1e-6))
    return {**params, "mean": mean, "q": q, "magnitude": mean / q}


def assemble_output(x: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                    logit_q: torch.Tensor, ceiling: torch.Tensor, bound_mean: bool,
                    log_scale: torch.Tensor, log_factor_max: float) -> dict:
    """(u, v, logit_q) -> mu = x exp(u) + softplus(v), and everything read off it.

    ONE function for both ways of producing u and v - stage 1's decoder and stage 2's
    generators - so the output form the two are compared on cannot drift apart.
    """
    # Bounded, because exp is not. At 3.0 the factor runs over [0.05, 20], which covers
    # anything log1p expression does; unbounded, one bad step puts exp(u) at 1e9 and the
    # run is lost rather than merely wrong.
    u = u.clamp(-log_factor_max, log_factor_max)
    mean = x * torch.exp(u) + torch.nn.functional.softplus(v)
    if bound_mean:
        mean = torch.minimum(mean, ceiling.expand_as(mean))
    q = torch.sigmoid(logit_q).clamp(1e-3, 1.0 - 1e-6)
    # mu / q <= ceiling, enforced on q so the mean survives it.
    q = torch.maximum(q, (mean / ceiling).clamp(max=1.0 - 1e-6))
    return {"mean": mean, "q": q, "magnitude": mean / q,
            "ceiling": ceiling.expand_as(mean),
            "log_scale": log_scale.expand_as(mean).clamp(-6.0, 2.0),
            "u": u}


class PerturbationModulation(nn.Module):
    """e_S -> (u, v, logit_q) -> mu = x exp(u) + softplus(v), and a per-cell q."""

    def __init__(self, config: dict, observable_dim: int, n_genes: int,
                 n_perturbations: int, detection: torch.Tensor | None = None,
                 dispersion: torch.Tensor | None = None,
                 ceiling: torch.Tensor | None = None,
                 log_ratio=None):
        super().__init__()
        cfg = config["model"]
        width = int(cfg["decoder_width"])
        self.n_genes = int(n_genes)
        self.log_factor_max = float(cfg["log_factor_max"])

        self.embedding = nn.Embedding(int(n_perturbations), int(cfg["embed_dim"]))
        nn.init.normal_(self.embedding.weight, std=0.02)

        # A GENE-SPACE TERM PER PERTURBATION, summed over the set exactly as the embedding
        # is. Without it every perturbation's effect has to pass through embed_dim
        # numbers and a shared decoder, while ridge gives each one 5,000 free parameters
        # and solves for them exactly. That bottleneck is what docs/DESIGN.md 2.3 said
        # this design could lose on, and the first readings say it does: against ridge,
        # -0.0518 on norman fold 0 but +0.0524 on combosciplex, which has seven
        # conditions and thirteen of seventeen perturbations never seen alone.
        #
        # It is NOT ridge coming back. It is learned by gradient descent rather than
        # solved, it sits inside exp() so it cannot drive a cell negative, and U h adds
        # the cell-conditional part ridge has no way to express. What it restores is the
        # capacity, not the closed form.
        #
        # Zero-initialised, so the untrained model is unchanged and every claim in
        # verify_premise still holds.
        # .get with False, so a checkpoint written before this existed rebuilds as the
        # model it was. Reading it as cfg["..."] would raise, and defaulting it to True
        # would add two parameters load_state_dict cannot find - the same failure the
        # whitener buffer caused in v2 and turn_on_init caused here an hour ago.
        # mu <= the gene's training maximum, per cell. Read with .get(False) so a run
        # trained before this existed rebuilds as it was; eval.bound_mean can still
        # switch it on for such a run when it is scored.
        #
        # WHY. Every norman export was refused by cell-eval: min 0.0000, max 16.51 to
        # 29.77 against a limit of 15. x * exp(u) cannot move a cell that sits at zero,
        # so to raise a gene's MEAN it multiplies the cells already expressing it, up to
        # exp(log_factor_max) = 20: VIM at 31.07 where it tops out at 4.95, AVP at 71.91
        # against 6.17. The mean is right and those cells are not cells. A cell's
        # expected expression cannot exceed the largest value its gene ever takes, so the
        # bound is a statement about the data and one number per gene, not a tuned cap.
        #
        # THE WHOLE MEAN, not only the multiplicative term. Stopping x * exp(u) alone
        # still left 9.10 to 14.55, because softplus(v) carries means above the range
        # too, and 14.55 is one unlucky seed from the limit.
        #
        # It is NOT free, and the cost is measured rather than assumed: stopping the
        # multiplicative term alone moves L2 by -0.010 to +0.023 across the five folds,
        # +0.007 on average.
        self.bound_mean = bool(cfg.get("bound_mean", False))
        self.direct = bool(cfg.get("direct_gene_term", False))
        if self.direct:
            self.u_direct = nn.Parameter(torch.zeros(int(n_perturbations), n_genes))
            self.v_direct = nn.Parameter(torch.zeros(int(n_perturbations), n_genes))
            if log_ratio is not None:
                # The untrained model becomes the control scaled by measured fold
                # changes rather than the control itself. It is a starting point, and
                # the term stays learnable from there.
                with torch.no_grad():
                    self.u_direct.copy_(torch.as_tensor(log_ratio, dtype=torch.float32))

        self.trunk = nn.Sequential(
            nn.Linear(observable_dim + int(cfg["embed_dim"]), width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU())
        self.to_u = nn.Linear(width, n_genes)
        self.to_v = nn.Linear(width, n_genes)
        self.to_q = nn.Linear(width, n_genes)

        # ZERO weights on the three output maps, so at initialisation every output IS its
        # bias and the biases alone decide where training starts. Without this the start
        # is a random gene-space field, which is neither Control nor anything else that
        # can be named in a table.
        for layer in (self.to_u, self.to_v, self.to_q):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.to_u.bias)
        # The same number sets where the turn-on term starts AND how large a gradient can
        # reach it, since d/dv softplus(v) = sigmoid(v). src/config.py carries the
        # trade-off and the measurements.
        # .get, not [], and -10.0 is not a guess: it is the value hardcoded here before
        # this became a setting, so a run trained before the key existed rebuilds as the
        # model it actually was. A checkpoint cannot carry a key that did not exist when
        # it was written, and v2 lost a day to exactly this with its whitener buffer.
        nn.init.constant_(self.to_v.bias, float(cfg.get("turn_on_init", -10.0)))

        # FROM THE DATA, like v2's intercept: each gene's observed detection rate. The
        # alternative, a constant, makes q wrong for every gene at once in a quantity that
        # divides the magnitude.
        rate = (torch.full((n_genes,), 0.5) if detection is None
                else detection.clamp(1e-3, 1.0 - 1e-3))
        with torch.no_grad():
            self.to_q.bias.copy_(torch.log(rate / (1.0 - rate)))

        # The largest value each gene reaches in the TRAINING cells, used as a floor on q
        # rather than as a cap on the magnitude.
        #
        # WHY A FLOOR ON q AND NOT A CAP. The hurdle says E[x] = q m, where m is the value
        # a cell takes WHEN THE GENE IS DETECTED. m cannot exceed what that gene has ever
        # been observed at. Imposing that through q - q >= mu / ceiling - bounds m by
        # construction and leaves the mean exactly alone, since q (mu/q) = mu for any q.
        # Capping m instead throws the excess away and takes the mean down with it, which
        # is what v2 did: its capped realisation lost 0.80 of L2 on ComboSciPlex.
        #
        # IT IS NEEDED BECAUSE mu AND q DO NOT SEE EACH OTHER. They are separate outputs,
        # and the trained model happily emits mu = 6.16 with q = 0.001 on the same entry -
        # a gene with mean 6.16 detected in one cell in a thousand, which is not a
        # statement about anything. mu/q then reaches 342 and cell-eval refuses the
        # export at 59.11 against its threshold of 15.
        #
        # Not persistent: build_model recomputes it from the training rows on every load,
        # so a checkpoint written before it existed still loads.
        self.register_buffer("ceiling",
                             torch.full((n_genes,), float("inf")) if ceiling is None
                             else ceiling.clamp(min=1e-3).clone(), persistent=False)

        # The magnitude's spread, per gene, from the data as v2 did it.
        self.log_scale = nn.Parameter(
            torch.zeros(n_genes) if dispersion is None
            else torch.log(dispersion.clamp(min=1e-3)))

    def embed(self, perturbations: list[int]) -> torch.Tensor:
        """e_S = sum_a e_a, [D]. Zero for the control, so mu = x there.

        THE SUM IS THE WHOLE INDUCTIVE BIAS. It is also what makes the model indifferent
        to the order of a combination, which a simultaneous perturbation requires and
        which no training signal would otherwise impose.
        """
        if not perturbations:
            return torch.zeros(self.embedding.embedding_dim,
                               device=self.embedding.weight.device,
                               dtype=self.embedding.weight.dtype)
        # SORTED, because float addition is not associative and summing the same
        # embeddings in two orders differs in the last bits. Order invariance is a
        # property this model is supposed to HAVE, not to have approximately: a
        # simultaneous perturbation has no order, and nothing in the data would impose
        # it. Sorting makes the sum exact rather than close.
        index = torch.as_tensor(sorted(perturbations), dtype=torch.long,
                                device=self.embedding.weight.device)
        return self.embedding(index).sum(dim=0)

    def forward(self, x: torch.Tensor, phi: torch.Tensor,
                perturbations: list[int]) -> dict[str, torch.Tensor]:
        """`x` is the control cell [B, G]; `phi` is its observable coordinates [B, K]."""
        e = self.embed(perturbations).expand(phi.shape[0], -1)
        h = self.trunk(torch.cat([phi, e], dim=1))
        u_add = v_add = 0.0
        if self.direct and perturbations:
            index = torch.as_tensor(sorted(perturbations), dtype=torch.long,
                                    device=self.u_direct.device)
            u_add = self.u_direct[index].sum(dim=0)
            v_add = self.v_direct[index].sum(dim=0)
        return assemble_output(
            x, self.to_u(h) + u_add, self.to_v(h) + v_add, self.to_q(h),
            self.ceiling, self.bound_mean, self.log_scale, self.log_factor_max)

    # ------------------------------------------------------------ bookkeeping

    def turn_on_offset(self) -> float:
        """softplus of v's bias: what an untrained model adds to the control cell."""
        return float(torch.nn.functional.softplus(self.to_v.bias[0].detach()))

    @property
    def starts_from_ridge(self) -> bool:
        return bool(self.direct and float(self.u_direct.detach().abs().max()) > 0)

    def report(self, perturbations: list[int]) -> str:
        """What to watch while this trains.

        The WEIGHTS, not the bias. to_v starts at zero weight, so all of the turn-on
        term's learning shows up there while the bias barely moves - reading the bias
        alone made the term look dead when it was not.
        """
        with torch.no_grad():
            embedding = float(self.embed(perturbations).abs().max())
            u_weight = float(self.to_u.weight.abs().max())
            v_weight = float(self.to_v.weight.abs().max())
        return f"|e| {embedding:.4f}  |Wu| {u_weight:.4f}  |Wv| {v_weight:.4f}"
