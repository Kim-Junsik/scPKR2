"""scPKR2: a learned, cell-conditional perturbation response.

    mu(x, S) = x * exp(u) + softplus(v),   (u, v, logit_q) = g(Phi(x), sum_{a in S} e_a)

    cells ~ Bernoulli(q) * (mu / q),  whose mean is mu for any q

WHAT CHANGED FROM v2, AND WHY. v2 predicted `x + sum_a w_a + W (exp(B_S) - I) Phi(x)`,
where the first term was closed-form ridge, added identically to every cell. Both of its
measured defects come from that one term.

  THE LEARNED PART HAD NOTHING TO DO WHERE IT MATTERED. Closed-form ridge carried 88 % of
  the signal. On Table 2 Single - v2's best block - the learned residual contributed
  exactly 0.000, because the interaction is defined on pairs and a single perturbation
  has none. That was a theorem, and it was also the sentence a reviewer writes.

  A POPULATION SHIFT ADDED TO EVERY CELL GOES NEGATIVE. 41 % of entries are exactly zero,
  and a negative w_a drives those below zero: 33.8 % of ComboSciPlex's per-cell
  predictions came out negative. Flooring the predictions at zero and averaging scores
  2.4226 against 1.6220 for the mean itself, so non-negativity alone costs 0.80 - and no
  non-negative realisation can do better than that floor.

Here the dominant term is learned, it sees the cell, and mu >= 0 holds by construction.
There is no clamp, no cap and no post-hoc correction; v2 needed all three and each cost
accuracy.

WHAT IS KEPT. The sum over e_a. Dropping additivity altogether is a measured failure, not
a hypothetical one - scDFM (1.7043) and CellFlow (1.7064) learn the whole response and
both lose to ridge (1.6690). The bias is right; only its location moves.

WHAT IS NOT HERE YET. The Koopman operators and their anticommutator. The decoder already
sees the summed embedding and can represent an interaction, so running both would let two
terms explain one quantity - the coupling that broke scPKFM. docs/DESIGN.md stage 2 turns
them on only if C5 says they earn their place.

THE STARTING POINT IS NOT PROTECTED ANY MORE, and that is the risk this file takes on.
With the output maps at zero and v's bias at -10, the untrained model is mu = x, which is
Control: 3.9937. v2 started at ridge, 1.6690, and could only improve. scDFM and CellFlow
also start at Control and both finish behind ridge. The bet is that a non-negative
parameterisation and a decoder that sees the cell are worth what they did not have.
"""
import numpy as np
import torch
from torch import nn

from .generator import GeneratorResponse
from .latent import LatentEncoder
from .modulation import PerturbationModulation, rescale_effect
from .realise import HurdleRealisation


class PathwayModulation(nn.Module):
    """`observables` is fixed; everything else is learned."""

    def __init__(self, config: dict, observables, n_perturbations: int,
                 detection: torch.Tensor | None = None,
                 dispersion: torch.Tensor | None = None,
                 ceiling: torch.Tensor | None = None,
                 log_ratio=None,
                 graph_mask: torch.Tensor | None = None,
                 graph_summary: dict | None = None,
                 knowledge=None, knowledge_summary: dict | None = None,
                 coexpression=None, coexpression_summary: dict | None = None,
                 context=None, context_summary: dict | None = None,
                 drug=None, drug_summary: dict | None = None):
        super().__init__()
        self.observables = observables
        self.n_genes = len(observables.gene_names)
        self.n_perturbations = int(n_perturbations)
        # What produces the log-gain and the turn-on. `mlp` is stage 1, a decoder over
        # the summed embedding. `generator` is stage 2, docs/DESIGN_STAGE2.md: one linear
        # generator per perturbation on the observables, exponentiated. Read with
        # .get("mlp") so every run trained before the key existed rebuilds as stage 1.
        self.response = str(config["model"].get("response", "mlp"))
        # Learned coordinates beside the fixed ones - docs/DESIGN_HYBRID.md. The
        # generator acts on [Phi(x); z(x); 1]; the decoder still reads only how far that
        # moved, so nothing has to be reconstructed from z.
        latent_dim = int(config["model"].get("latent_dim", 0))
        if latent_dim and self.response != "generator":
            raise ValueError("model.latent_dim adds coordinates for generators to act on; "
                             f"model.response={self.response!r} has none")
        if latent_dim and str(config["model"].get("generator_mask", "none")) != "none":
            raise ValueError("model.latent_dim with a generator mask is not defined: the "
                             "mask names KEGG coordinates and z has none")
        self.latent = (LatentEncoder(self.n_genes, int(config["model"].get("latent_hidden",
                                                                          256)), latent_dim)
                       if latent_dim else None)
        self.coordinate_dim = observables.dim + latent_dim
        # The generator's graph, docs/DESIGN_GRAPH.md. Built from the data in build_model
        # and passed in, because the correlation control reads training control cells.
        self.graph_summary = graph_summary
        self.knowledge_summary = knowledge_summary
        self.coexpression_summary = coexpression_summary
        self.context_summary = context_summary
        self.drug_summary = drug_summary
        if self.response == "generator":
            self.modulation = GeneratorResponse(
                config, self.coordinate_dim, self.n_genes, n_perturbations,
                detection=detection, dispersion=dispersion, ceiling=ceiling,
                graph_mask=graph_mask, knowledge=knowledge, coexpression=coexpression,
                context=context, drug=drug)
        elif (drug is not None or str(config["model"].get("drug_encoder", "none")) != "none"
              or bool(config["model"].get("drug_interaction", False))):
            raise ValueError("model.drug_encoder builds generators, and "
                             f"model.response={self.response!r} has none")
        elif context is not None or int(config["model"].get("context_dim", 0)):
            raise ValueError("model.context_dim corrects the generators' readout, and "
                             f"model.response={self.response!r} has none")
        elif coexpression is not None or int(config["model"].get("coexpression_k", 0)):
            raise ValueError("model.coexpression_k builds generators, and "
                             f"model.response={self.response!r} has none")
        elif str(config["model"].get("perturbation_knowledge", "none")) != "none":
            raise ValueError("model.perturbation_knowledge builds generators, and "
                             f"model.response={self.response!r} has none")
        elif str(config["model"].get("generator_mask", "none")) != "none":
            raise ValueError("model.generator_mask restricts generators, and "
                             f"model.response={self.response!r} has none")
        elif self.response == "mlp":
            self.modulation = PerturbationModulation(
                config, observables.dim, self.n_genes, n_perturbations,
                detection=detection, dispersion=dispersion, ceiling=ceiling,
                log_ratio=log_ratio)
        else:
            raise ValueError(f"unknown model.response {self.response!r} "
                             f"(mlp | generator)")
        # True when there are generators for the observable-space losses to supervise.
        self.has_generators = self.response == "generator"
        self.head = HurdleRealisation(config)

        # Stage 2. Off here, and the training loop skips its observable-space terms when
        # it is - with no operators there is nothing for them to supervise.
        self.interaction = bool(config["model"].get("interaction", False))
        self.operators = None
        self.readout = None

        # Carried from v2 unchanged. It multiplies the INTERACTION term, which stage 1
        # does not have, so it is inert here and every scale gives the same prediction.
        # It is kept rather than deleted so that stage 2 does not have to rebuild the
        # calibration machinery and the scripts that drive it.
        self.residual_scale = float(config["eval"].get("residual_scale", 1.0))
        coefficient = config["eval"].get("residual_coefficient")
        self.residual_coefficient = None if coefficient is None else float(coefficient)
        self.residual_power = float(config["eval"].get("residual_power", 0.0))
        self.residual_scale_max = float(config["eval"].get("residual_scale_max", 4.0))
        # Inference only - src/config.py eval.effect_scale. 1 leaves predict() as trained.
        self.effect_scale = float(config["eval"].get("effect_scale", 1.0))
        # Inference only - eval.closed_form. The ridge itself is attached by load_run
        # (attach_closed_form), which has the training conditions; predict() refuses to
        # run with beta > 0 and nothing attached.
        self.closed_form_weight = float(config["eval"].get("closed_form", 0.0) or 0.0)
        self.closed_form_effects = None
        self.closed_form_known = None
        if self.residual_coefficient is not None:
            self.residual_scale = 1.0

    # ------------------------------------------------------------------ pieces

    def source_observables(self, x: torch.Tensor,
                           perturbations: list[int]) -> torch.Tensor:
        """Phi(x), [B, K]. Where the OT coupling measures distance.

        v2 used Phi(x + sum_a w_a) - the state after the additive move - so that the
        transport the coupling had to estimate was only the residual's part. There is no
        additive move to apply first here, so this is Phi of the control cell itself.

        It stays in observable space rather than gene space because a 418-dimensional
        cost matrix is what makes the plan affordable per batch, and because that space
        is standardised while raw log1p counts are not.
        """
        return self.observables(x)

    def mean(self, x: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        """mu(x, S), [B, G]. Non-negative by construction."""
        return self(x, perturbations)["mean"]

    def residual(self, x: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        """The interaction term in gene space. Identically zero in stage 1."""
        return torch.zeros_like(x)

    # The decomposition v2's diagnostics report on - an additive part and a residual on
    # top of it - DOES NOT EXIST HERE. The whole response is mu, and there is no seam to
    # read it apart at. These return zeros so the existing diagnostics run, and every
    # column derived from them (resid_R2, residual_cos, the observable displacement) is
    # therefore MEANINGLESS in stage 1 and must not be quoted. L2 is computed from
    # predict_cells and is unaffected.

    def additive(self, perturbations: list[int]) -> torch.Tensor:
        """Not a quantity in this model. See the note above."""
        reference = next(self.parameters())
        return torch.zeros(self.n_genes, device=reference.device, dtype=reference.dtype)

    def observable_displacement(self, x: torch.Tensor,
                                perturbations: list[int]) -> torch.Tensor:
        """Not a quantity in this model. See the note above."""
        return torch.zeros(x.shape[0], self.observables.dim,
                           device=x.device, dtype=x.dtype)

    def condition_scale(self, residual_mean: torch.Tensor) -> float:
        """s for one condition. Inert while there is no interaction term to scale."""
        if self.residual_coefficient is None:
            return self.residual_scale
        norm = float(torch.linalg.norm(residual_mean))
        if norm <= 1e-12:
            return 0.0
        return float(min(max(self.residual_coefficient * norm ** (-self.residual_power),
                             0.0), self.residual_scale_max))

    # ------------------------------------------------------------------ forward

    def forward(self, x: torch.Tensor,
                perturbations: list[int]) -> dict[str, torch.Tensor]:
        """Head parameters for the predicted population. `mean` is the prediction."""
        return self.modulation(x, self.coordinates(x), perturbations)

    def coordinates(self, x: torch.Tensor) -> torch.Tensor:
        """What the generators act on: Phi(x), or [Phi(x); z(x)] with learned ones."""
        phi = self.observables(x)
        return phi if self.latent is None else torch.cat([phi, self.latent(x)], dim=1)

    def predict(self, x: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        """Realised cells, [B, G]. soft returns mu exactly; sample draws around it.

        With eval.effect_scale s != 1 the mean is x + s (mu - x) first (rescale_effect).
        Not for the control: it has no perturbation, and its prediction is x already.
        """
        params = self(x, perturbations)
        if not perturbations:
            return self.head.point_estimate(params)
        scale, shift = self.effect_scale, None
        beta = self.closed_form_weight
        if beta:
            if self.closed_form_effects is None:
                raise RuntimeError("eval.closed_form > 0 but no closed form is attached "
                                   "(src/eval/diagnostics.load_run attaches it)")
            # Only where the ridge knows every perturbation; elsewhere the model alone.
            if bool(self.closed_form_known[perturbations].all()):
                shift = scale * beta * self.closed_form_shift(
                    x, self.closed_form_effects[perturbations].sum(dim=0))
                scale = scale * (1.0 - beta)
        if scale != 1.0 or shift is not None:
            params = rescale_effect(params, x, scale,
                                    bool(getattr(self.modulation, "bound_mean", False)),
                                    shift)
        return self.head.point_estimate(params)

    def closed_form_shift(self, x: torch.Tensor, effect: torch.Tensor) -> torch.Tensor:
        """The closed form's population change `effect` ([G]) as a change of each cell
        ([B, G]), in the readout's own form mu = x e^u + softplus(v): a RISE is an added
        amount, the same for every cell; a FALL is a factor on x, 1 + effect / control mean,
        so a cell that does not express the gene loses nothing. Added as a constant, a fall
        is clipped at zero in every such cell and about a third of the closed form's change
        never reaches the mean (ComboSciPlex test, 1,000 genes). Here the mean of the cells
        moves by `effect` exactly when the sources' mean is the control mean (matched
        sources), short only where a fall exceeds the control mean itself."""
        factor = (effect / self.closed_form_control.clamp(min=1e-6)).clamp(min=-1.0)
        return torch.where(effect < 0, x * factor, effect.expand_as(x))

    def attach_closed_form(self, effects: torch.Tensor, known: torch.Tensor,
                           control: torch.Tensor) -> None:
        """The closed form's w_a per perturbation index ([P, G]), whether it has one ([P]
        bool), and the control mean ([G]) its falls are taken relative to. Buffers outside
        the state dict, so they follow .to() and never enter a checkpoint."""
        reference = next(self.parameters())
        for name in ("closed_form_effects", "closed_form_known", "closed_form_control"):
            if hasattr(self, name):
                delattr(self, name)
        self.register_buffer("closed_form_effects",
                             effects.to(reference.device, reference.dtype), persistent=False)
        self.register_buffer("closed_form_known", known.to(reference.device, torch.bool),
                             persistent=False)
        self.register_buffer("closed_form_control",
                             control.to(reference.device, reference.dtype), persistent=False)

    def predict_scaled(self, x: torch.Tensor, perturbations: list[int],
                       scale: float) -> torch.Tensor:
        """predict() with an explicit interaction scale. Identical to predict() here."""
        return self.predict(x, perturbations)

    # ------------------------------------------------------------- bookkeeping

    def learned_parameters(self) -> dict[str, int]:
        # Grouped by the module's own top-level names, so stage 1 reports its embedding
        # and decoder and stage 2 its operators and readouts without this function
        # knowing which it is looking at.
        counts: dict[str, int] = {}
        for name, parameter in self.modulation.named_parameters():
            group = name.split(".")[0]
            counts[group] = counts.get(group, 0) + int(parameter.numel())
        if self.latent is not None:
            counts["latent"] = sum(p.numel() for p in self.latent.parameters())
        counts["head"] = sum(p.numel() for p in self.head.parameters())
        counts["total"] = sum(counts.values())
        return counts

    def extra_repr(self) -> str:
        return (f"n_genes={self.n_genes}, n_perturbations={self.n_perturbations}, "
                f"K={self.observables.dim}, interaction={self.interaction}")


# v2's name, so that a stale import fails loudly instead of resolving to a model with
# different semantics.
PathwayKoopmanResidual = None
