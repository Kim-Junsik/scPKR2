"""Stage 2: a perturbation is a generator on the observables. docs/DESIGN_STAGE2.md.

    p    = [Phi(x); 1]                      the observables and one constant coordinate
    A_a  = U diag(c_a) V + P_a Q_a          one generator per perturbation, last row zero
                                            (c_a gains M z_a, the co-expression encoder,
                                            under model.coexpression_k: coexpression.py;
                                            M_d z_a, the drug's fingerprint, under
                                            model.drug_encoder: drugs.py)
    B_S  = sum_{a in S} A_a                 simultaneous perturbations superpose
                                            (w_a A_a under model.generator_dominance;
                                            + U diag(e_S) V under model.drug_interaction)
    dp   = (exp(B_S) - I) p                 exact; one matrix exponential per condition
    u    = W_u dp,   v = v0 + W_v dp        log-gain and turn-on, read out per gene
                                            (u gains r_S, the gene-level transformer,
                                            under model.context_dim: context.py)
    mu   = x exp(u) + softplus(v)           the same output form as stage 1

WHAT THIS REPLACES. Stage 1 produced u and v with an MLP over [Phi(x), sum_a e_a]. It
scores well - ahead of scDFM on four of six Table 1 columns under the published protocol
- and it is not a method: nothing in it says what a perturbation IS. Here a perturbation
is a linear generator on the observable space, its effect is that generator's
exponential, and the readout turns the movement of the observables into a fold change.

THE INTERACTION IS NOT A TERM. Summing two generators and exponentiating gives

    exp(A + B) - I = [exp(A) - I] + [exp(B) - I] + (AB + BA)/2 + O(3)

so what separates a double from the sum of its singles begins with the anticommutator -
the object v2 constructed by hand - and it is symmetric under exchange, which is what a
simultaneous perturbation has to be. Because u is a LOG-gain, a double whose displacement
is the sum of its singles' gives u_S = u_a + u_b: fold changes multiply, the null model
genetic-interaction work measures epistasis against. That holds exactly when AB = BA = 0,
NOT merely when the generators commute - commuting gives exp(A+B) = exp(A) exp(B), i.e.
both at once equals one after the other, and the cross term (exp(A)-I)(exp(B)-I) p
remains. Arm C (generator_linear) imposes the multiplicative null everywhere.

THE CONSTANT COORDINATE IS NOT OPTIONAL. Phi is standardised to zero mean over the
training cells, so without it the average cell has p = 0 and therefore dp = 0: no
perturbation could have a mean effect at all. v2 never met this because ridge carried
the mean. With a last row of zeros the constant stays 1 under the flow and exp(B_S)
acts on Phi(x) as an affine map, whose offset is the mean effect and whose linear part
is how the effect depends on the cell.

THE CONTROL IS EXACT, at every point in training and not only at the start: with no
perturbation B = 0 and dp = 0, and neither readout carries a bias, so u = 0 and
mu = x + softplus(v0). Stage 1 only had this for an untrained model.

WHY SHARED MODES. Giving every perturbation free parameters of its own halved the
training loss in stage 1 and took test L2 from 1.68 to 2.49. Most of each generator
therefore lives in modes all perturbations share.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .drugs import DrugInteraction
from .modulation import assemble_output
from .operator import KoopmanOperators


class GeneratorResponse(nn.Module):
    """A_a -> B_S -> dp -> (u, v, logit_q) -> mu. Same outputs as stage 1's module."""

    # d_b's range. At 6 a partner keeps e^-6 = 0.25 % of its generator, which is off; at
    # -0.5 it keeps up to e^0.5 = 1.65 times it, so mild synergy can be said but a
    # combination cannot blow its members up.
    DOMINANCE_RANGE = (-0.5, 6.0)

    def __init__(self, config: dict, observable_dim: int, n_genes: int,
                 n_perturbations: int, detection: torch.Tensor | None = None,
                 dispersion: torch.Tensor | None = None,
                 ceiling: torch.Tensor | None = None,
                 graph_mask: torch.Tensor | None = None,
                 knowledge=None, coexpression=None, context=None, drug=None):
        super().__init__()
        cfg = config["model"]
        self.n_genes = int(n_genes)
        # model.context_dim: a per-gene correction to u read off the condition's whole
        # predicted response (models/context.py). None = every run before it.
        if context is not None:
            if context.n_genes != self.n_genes:
                raise ValueError(f"the context module has {context.n_genes} genes, the "
                                 f"readout {self.n_genes}")
            if context.n_perturbations != int(n_perturbations):
                raise ValueError(f"the context module maps {context.n_perturbations} "
                                 f"perturbations, the model has {n_perturbations}")
            if context.reference.shape[0] != int(observable_dim):
                raise ValueError(f"the context module's reference has "
                                 f"{context.reference.shape[0]} coordinates, the "
                                 f"generators act on {observable_dim}")
        self.context = context
        self.observable_dim = int(observable_dim)
        self.log_factor_max = float(cfg["log_factor_max"])
        self.bound_mean = bool(cfg.get("bound_mean", False))
        # The three arms of the ablation in docs/DESIGN_STAGE2.md section 7 that change
        # this module rather than its inputs.
        self.constant = bool(cfg.get("generator_constant", True))      # G: off
        self.linear = bool(cfg.get("generator_linear", False))         # C: on
        explicit = bool(cfg.get("generator_explicit_interaction", False))  # F: on
        self.dim = self.observable_dim + int(self.constant)

        # The parameterisation v2 already had - shared modes plus a small private part -
        # on one more coordinate. Composition is done here, so it is told `sum` and its
        # own pairwise forms are never used.
        self.operators = KoopmanOperators(
            {"model": {**cfg, "composition": "sum"}}, n_perturbations, self.dim,
            knowledge=knowledge, coexpression=coexpression, drug=drug)
        # docs/DESIGN_ENCODER.md 1: the probability, per perturbation per training step,
        # that its private parameters are switched off. Without it they would always be
        # there to fit the data, and the knowledge path - all an unseen perturbation
        # has - would never be asked to stand alone.
        self.dropout = (float(cfg.get("perturbation_dropout", 0.0))
                        if self.operators.has_knowledge else 0.0)
        # An explicit weight on the anticommutator, beyond what the exponential already
        # supplies. ZERO at the start, so this arm begins as the plain model and the
        # comparison is nested rather than between two initialisations.
        self.kappa = nn.Parameter(torch.zeros(())) if explicit else None

        # THE DOMINANCE GATE (model.generator_dominance). B_S = sum_a w_a(S) A_a with
        #
        #     w_a(S) = exp(-sum_{b in S, b != a} d_b),   d_b = delta + m_b
        #
        # WHY. A plain sum says a combination does what both members do. ComboSciPlex
        # often does what ONE member does: Panobinostat + Alvespimycin is Panobinostat
        # alone, while Alvespimycin + Pirarubicin is Alvespimycin. Under the sum the
        # only way to fit the first is to make Alvespimycin's own generator weak, and
        # the test conditions that need it - Alvespimycin alone and with SRT2104 - are
        # where Table 3's MSE and PD are lost (predicted changes at cosine 0.26 and 0.16
        # with the real ones). With the gate, a large d_Panobinostat
        # switches its partner off in that combination, and A_Alvespimycin is free to be
        # what Alvespimycin does. Norman's doubles are sub-additive on average; the
        # shared delta is that, learned, where the ridge V once supplied it.
        #
        # WHAT IT KEEPS. A single has no partner, so w = 1: every single is exactly what
        # it was. Both parameters start at zero, so w = 1 everywhere and the untrained
        # model is the plain sum - the comparison is nested, as kappa's is. It is one
        # number per perturbation and one shared, never one per pair (G4), so a test
        # combination of two seen drugs has its weights from what each drug did in
        # training; a drug never trained in a combination keeps m = 0.
        #
        # THE SHARED delta IS SEPARABLE (model.generator_dominance_shared). It is a prior
        # that every combination is sub-additive, and where only some drugs mask it learns
        # a compromise and spreads it to pairs that are additive: on a synthetic world
        # where one drug of six masks, delta settled at 0.28 and an additive held-out
        # pair lost 53 %. Off, it is a zero buffer and only the m_b move.
        if not bool(cfg.get("generator_dominance", False)):
            self.dominance = None
            self.dominance_shared = None
        else:
            self.dominance = nn.Parameter(torch.zeros(int(n_perturbations)))
            if bool(cfg.get("generator_dominance_shared", True)):
                self.dominance_shared = nn.Parameter(torch.zeros(()))
            else:
                self.register_buffer("dominance_shared", torch.zeros(()), persistent=False)

        # model.drug_interaction (models/drugs.py): attention over a combination's drugs
        # adds shared-mode coefficients to B_S, read from their fingerprints. Zero for a
        # single and, with its output at zero, zero everywhere at the start.
        self.interaction = None
        if bool(cfg.get("drug_interaction", False)):
            if drug is None:
                raise ValueError("model.drug_interaction reads the drugs' fingerprint "
                                 "embeddings and needs model.drug_encoder")
            if self.dominance is not None:
                raise ValueError("model.drug_interaction with model.generator_dominance "
                                 "is not defined: both reshape a combination")
            self.interaction = DrugInteraction(drug.dim, self.operators.shared_rank,
                                               int(cfg.get("drug_interaction_dim", 32)))

        mask = torch.ones(self.dim, self.dim)
        if self.constant:
            mask[-1, :] = 0.0
        self.register_buffer("row_mask", mask, persistent=False)

        # Which coordinate pairs a generator may couple - docs/DESIGN_GRAPH.md, built by
        # models/graph.py. All ones unless a graph is asked for, and asking for one
        # without supplying it is an error rather than a silent dense model. PERSISTENT,
        # so a scored run uses the graph it was trained on - the permuted control's
        # shuffle included - rather than one rebuilt and hoped to match.
        kind = str(cfg.get("generator_mask", "none"))
        if graph_mask is None:
            if kind != "none":
                raise ValueError(f"model.generator_mask={kind} but no graph was built; "
                                 f"construct the model through build_model")
            graph_mask = torch.ones(self.dim, self.dim)
        if tuple(graph_mask.shape) != (self.dim, self.dim):
            raise ValueError(f"graph mask is {tuple(graph_mask.shape)}, the generator "
                             f"is {(self.dim, self.dim)}")
        self.register_buffer("graph_mask", graph_mask.clone().float(), persistent=True)

        # A dense branch beside the masked one - docs/DESIGN_PRIOR.md. Its own shared modes
        # and private parts, the same ranks, and NO mask: what it adds outside the graph is
        # what the data needed that the graph did not give, and the training loop charges
        # it lambda * ||A_W||^2. No separate alpha: a learned scale on this branch would
        # let it take everything and leave the backbone meaningless.
        self.residual = None
        if bool(cfg.get("generator_residual", False)):
            if kind == "none":
                raise ValueError("model.generator_residual needs model.generator_mask: "
                                 "a residual with no backbone is a dense model twice "
                                 "the size")
            self.residual = KoopmanOperators(
                {"model": {**cfg, "composition": "sum"}}, n_perturbations, self.dim)
            # EXACTLY ZERO at the start, by zeroing one factor of each product - LoRA's
            # initialisation. Small random values, like the backbone's, put a dense layer
            # of noise outside the graph before any data is seen: the off-graph share read
            # 0.91 after one epoch, and H2 would have been measuring initialisation. With
            # one factor zero, A_W = 0 but dL/dV = (U c)^T dL/dA is not, so the branch
            # grows only where the data asks for it - and the model starts as the hard
            # mask.
            with torch.no_grad():
                if self.residual.shared_rank:
                    self.residual.basis_v.zero_()
                if self.residual.private_rank:
                    self.residual.private_v.zero_()

        # NO BIAS on u or v. A bias is an effect that does not depend on dp, so the
        # control would receive it too, and "no perturbation changes nothing" would stop
        # being true the first time it moved.
        self.to_u = nn.Linear(self.dim, n_genes, bias=False)
        self.to_v = nn.Linear(self.dim, n_genes, bias=False)
        self.to_q = nn.Linear(self.dim, n_genes)
        # ZERO readouts, so an untrained model is the control. The generators must NOT
        # start at zero as well: dL/dW is proportional to dp, and with every generator
        # at zero dp is zero and nothing would ever move.
        for layer in (self.to_u, self.to_v, self.to_q):
            nn.init.zeros_(layer.weight)
        self.register_buffer(
            "turn_on", torch.tensor(float(cfg.get("turn_on_init", -10.0))),
            persistent=False)

        rate = (torch.full((n_genes,), 0.5) if detection is None
                else detection.clamp(1e-3, 1.0 - 1e-3))
        with torch.no_grad():
            self.to_q.bias.copy_(torch.log(rate / (1.0 - rate)))

        self.register_buffer("ceiling",
                             torch.full((n_genes,), float("inf")) if ceiling is None
                             else ceiling.clamp(min=1e-3).clone(), persistent=False)
        self.log_scale = nn.Parameter(
            torch.zeros(n_genes) if dispersion is None
            else torch.log(dispersion.clamp(min=1e-3)))

    # ------------------------------------------------------------- generators

    def augment(self, phi: torch.Tensor) -> torch.Tensor:
        """[Phi(x); 1], or Phi(x) itself in the arm without the constant."""
        if not self.constant:
            return phi
        return torch.cat([phi, torch.ones_like(phi[:, :1])], dim=1)

    def generator(self, pert: int) -> torch.Tensor:
        """A_a, [D, D]: the backbone on its graph, plus the residual if there is one."""
        private = True
        if self.operators.has_knowledge:
            if not bool(self.operators.seen[pert]):
                private = False          # nothing has trained its private parameters
            elif (self.training and self.dropout > 0
                  and float(torch.rand(())) < self.dropout):
                private = False
        return self._masked(pert, private)

    def _masked(self, pert: int, private: bool = True) -> torch.Tensor:
        """A_a with the masks applied and no dropout: what generator() returns in eval."""
        out = self.operators.matrix(pert, private=private) * self.graph_mask
        if self.residual is not None:
            out = out + self.residual.matrix(pert)
        return out * self.row_mask

    @torch.no_grad()
    def mean_generator(self, members: list[int]) -> torch.Tensor:
        """A_bar, [D, D]: the average generator over `members`, the training perturbations.

        Detached. It is the point the shrinkage pulls toward, not something the
        shrinkage moves: with gradient through A_bar a step that penalises only one
        condition's perturbations would also drag the average toward them.
        """
        total = torch.zeros(self.dim, self.dim, device=self.row_mask.device,
                            dtype=self.row_mask.dtype)
        for pert in members:
            total += self._masked(pert)
        return total / max(len(members), 1)

    def shrink_penalty(self, perturbations: list[int], centre: torch.Tensor,
                       counts: dict[int, int]) -> torch.Tensor:
        """sum_a ||A_a - A_bar||_F^2 / n_a over one condition's perturbations.

        n_a is the number of training conditions perturbation a appears in. A step
        visits one condition, so over an epoch each perturbation is charged ONCE,
        whether it appears in one condition or ten. Charged per appearance instead, a
        drug in two conditions would cost twice as much to move as a drug in one, and the
        drug seen once would be the one that takes up a shared combination.

        On the whole generator, not on c_a: U diag(c) V is unchanged by U -> kU,
        c -> c/k, so a penalty on c alone could be paid off by growing U.
        """
        if not perturbations:
            return torch.zeros((), device=self.row_mask.device, dtype=self.row_mask.dtype)
        return sum((self._masked(pert) - centre).square().sum() / counts[pert]
                   for pert in sorted(set(perturbations)))

    def offgraph_share(self, perturbations: list[int]) -> float:
        """sum_a ||(1 - G) * A_a||^2 / sum_a ||A_a||^2 on the K x K block.

        docs/DESIGN_PRIOR.md H2. The constant's column is left out: it is open in every
        graph, so it would count the same for a backbone and its shuffle.
        """
        k = self.observable_dim
        outside = (1.0 - self.graph_mask)[:k, :k]
        off = total = 0.0
        for pert in sorted(set(perturbations)):
            a = self.generator(pert)[:k, :k]
            off += float((a * outside).square().sum())
            total += float(a.square().sum())
        return off / total if total > 0 else float("nan")

    def residual_penalty(self, perturbations: list[int]) -> torch.Tensor:
        """sum_a ||A_a^W||_F^2 over the perturbations given; zero without a residual."""
        if self.residual is None or not perturbations:
            return torch.zeros((), device=self.row_mask.device, dtype=self.row_mask.dtype)
        return sum((self.residual.matrix(pert) * self.row_mask).square().sum()
                   for pert in sorted(perturbations))

    def compose(self, perturbations: list[int]) -> torch.Tensor:
        """B_S, [D, D]. The zero matrix for the control.

        SORTED before summing. Float addition is not associative, so the same generators
        in two orders differ in the last bits, and order invariance is meant to be a
        property this model has rather than one it has approximately.
        """
        device, dtype = self.row_mask.device, self.row_mask.dtype
        if not perturbations:
            return torch.zeros(self.dim, self.dim, device=device, dtype=dtype)
        ordered = sorted(perturbations)
        generators = [self.generator(pert) for pert in ordered]
        if self.dominance is not None and len(ordered) > 1:
            weights = self.composition_weights(ordered)
            # kappa's anticommutator below is formed from the weighted generators, so a
            # member switched off takes its interaction with it.
            generators = [weights[i] * g for i, g in enumerate(generators)]
        total = generators[0]
        for generator in generators[1:]:
            total = total + generator
        if self.interaction is not None and len(ordered) > 1:
            total = total + self.interaction_generator(ordered)
        if self.kappa is not None:
            for i in range(len(generators)):
                for j in range(i + 1, len(generators)):
                    a, b = generators[i], generators[j]
                    total = total + self.kappa * (a @ b + b @ a)
        return total

    def interaction_generator(self, perturbations: list[int]) -> torch.Tensor:
        """U diag(e_S) V under the same masks as every generator, [D, D]: what
        model.drug_interaction adds to B_S. Zero for fewer than two drugs."""
        device, dtype = self.row_mask.device, self.row_mask.dtype
        if self.interaction is None or len(perturbations) < 2:
            return torch.zeros(self.dim, self.dim, device=device, dtype=dtype)
        z = self.operators.drug.embed(sorted(perturbations))
        e = self.interaction(z)
        out = (self.operators.basis_u * e) @ self.operators.basis_v
        return out * self.graph_mask * self.row_mask

    def composition_weights(self, perturbations: list[int]) -> torch.Tensor:
        """w_a(S) for the members of S in sorted order, [|S|]. All ones without the gate
        and for a single."""
        device, dtype = self.row_mask.device, self.row_mask.dtype
        ordered = sorted(perturbations)
        if self.dominance is None or len(ordered) < 2:
            return torch.ones(len(ordered), device=device, dtype=dtype)
        index = torch.as_tensor(ordered, dtype=torch.long, device=device)
        d = (self.dominance_shared + self.dominance[index]).clamp(*self.DOMINANCE_RANGE)
        return torch.exp(-(d.sum() - d))

    def displacement(self, phi: torch.Tensor,
                     perturbations: list[int]) -> torch.Tensor:
        """dp = (exp(B_S) - I) p, [B, D]. Exactly zero for the control."""
        p = self.augment(phi)
        if not perturbations:
            return torch.zeros_like(p)
        return p @ self.propagator(self.compose(perturbations)).T

    def propagator(self, generator: torch.Tensor) -> torch.Tensor:
        """exp(B) - I, [D, D]: what dp = (exp(B) - I) p applies."""
        if self.linear:
            # First order only: the model with the exponential's higher terms removed,
            # which is what the interaction claim is measured against.
            return generator
        identity = torch.eye(self.dim, device=generator.device, dtype=generator.dtype)
        return torch.matrix_exp(generator) - identity

    def velocity(self, phi: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        """B_S p restricted to the observables, [B, K]: the field flow matching fits."""
        return (self.augment(phi) @ self.compose(perturbations).T)[
            :, :self.observable_dim]

    def flow(self, phi: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        """Where the observables end up, [B, K]: what the endpoint loss compares."""
        return phi + self.displacement(phi, perturbations)[:, :self.observable_dim]

    # ---------------------------------------------------------------- forward

    def forward(self, x: torch.Tensor, phi: torch.Tensor,
                perturbations: list[int]) -> dict[str, torch.Tensor]:
        if self.context is None or not self.context.active(perturbations):
            dp = self.displacement(phi, perturbations)
            u = self.to_u(dp)
        else:
            # ONE composition for the cells and the reference point, so both see the
            # same generator - perturbation dropout draws once per compose().
            move = self.propagator(self.compose(perturbations))
            dp = self.augment(phi) @ move.T
            u = self.to_u(dp) + self._context_shift(move, perturbations)
        return assemble_output(
            x, u, self.turn_on + self.to_v(dp), self.to_q(dp),
            self.ceiling, self.bound_mean, self.log_scale, self.log_factor_max)

    def _context_shift(self, move: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        """r_S, [G], from the propagator exp(B_S) - I already formed."""
        reference = self.augment(self.context.reference.to(move.dtype).unsqueeze(0))
        dp_bar = reference @ move.T
        u_bar = self.to_u(dp_bar)[0]
        softplus = torch.nn.functional.softplus
        s_bar = (softplus(self.turn_on + self.to_v(dp_bar)) - softplus(self.turn_on))[0]
        return self.context(u_bar, s_bar, perturbations)

    def context_shift(self, perturbations: list[int]) -> torch.Tensor:
        """r_S, [G]: the transformer's correction for S. Zero without the module, for
        the control, and for a single under scope=combinations."""
        if self.context is None or not self.context.active(perturbations):
            return torch.zeros(self.n_genes, device=self.row_mask.device,
                               dtype=self.row_mask.dtype)
        return self._context_shift(self.propagator(self.compose(perturbations)),
                                   perturbations)

    # ------------------------------------------------------------ bookkeeping

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """All ones for checkpoints written before the graph existed.

        Every stage 2 run so far was trained with no mask, and all ones is exactly that,
        so this reproduces the saved model rather than approximating it. Same hook, same
        reason, as the whitener's in models/observables.py.
        """
        key = prefix + "graph_mask"
        if key not in state_dict:
            state_dict[key] = torch.ones_like(self.graph_mask)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def turn_on_offset(self) -> float:
        """softplus(v0): what an untrained model, and the control always, adds to x."""
        return float(torch.nn.functional.softplus(self.turn_on))

    @property
    def starts_from_ridge(self) -> bool:
        return False

    def report(self, perturbations: list[int]) -> str:
        """What to watch while this trains: the generator and both readouts."""
        with torch.no_grad():
            generator = float(self.compose(perturbations).abs().max())
            u_weight = float(self.to_u.weight.abs().max())
            v_weight = float(self.to_v.weight.abs().max())
        text = f"|B| {generator:.4f}  |Wu| {u_weight:.4f}  |Wv| {v_weight:.4f}"
        if self.residual is not None:
            with torch.no_grad():
                share = self.offgraph_share(perturbations)
            text += f"  offgraph {share:.3f}"
        if self.kappa is not None:
            text += f"  kappa {float(self.kappa):+.4f}"
        if self.dominance is not None:
            with torch.no_grad():
                weights = self.composition_weights(perturbations)
            text += (f"  delta {float(self.dominance_shared):+.3f}  w "
                     + "/".join(f"{float(w):.2f}" for w in weights))
        if self.interaction is not None:
            with torch.no_grad():
                extra = float(self.interaction_generator(perturbations).abs().max())
            text += (f"  |B_x| {extra:.4f}"
                     f"  |M_x| {float(self.interaction.out.weight.abs().max()):.4f}")
        if self.operators.drug is not None:
            text += f"  |M_d| {float(self.operators.drug_map.abs().max()):.4f}"
        if self.context is not None:
            with torch.no_grad():
                shift = self.context_shift(perturbations)
            text += (f"  |r| {float(shift.abs().max()):.4f}"
                     f"  |w_r| {float(self.context.out.weight.abs().max()):.4f}")
        return text
